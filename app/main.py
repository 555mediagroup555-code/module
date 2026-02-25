import os
import time
import threading
from typing import List, Literal, Optional, Dict, Any, Tuple

import numpy as np
import ccxt
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------
# Config (environment)
# ---------------------------
BINANCE_SYMBOLS_LIMIT = int(os.getenv("BINANCE_SYMBOLS_LIMIT", "200"))
TIMEFRAME = os.getenv("TIMEFRAME", "15m")
RANGE_BARS = int(os.getenv("RANGE_BARS", "48"))
MIN_ATR_PCT = float(os.getenv("MIN_ATR_PCT", "0.8"))
MIN_QUOTE_VOLUME_USD = float(os.getenv("MIN_QUOTE_VOLUME_USD", "20000000"))
TOP_N = int(os.getenv("TOP_N", "25"))

# Cache / refresh
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "60"))          # how long /scan can serve cached data
REFRESH_EVERY_SECONDS = int(os.getenv("REFRESH_EVERY_SECONDS", "60"))  # how often background refresh runs

# ---------------------------
# Models
# ---------------------------
SignalSide = Literal["LONG", "SHORT", "NO_TRADE"]

class Plan(BaseModel):
    entry_zone: List[float]
    stop_loss: float
    take_profit: List[float]
    invalidation: str

class Explanation(BaseModel):
    summary: str
    why: List[str]
    confirmation: List[str]
    risks: List[str]

class SignalOut(BaseModel):
    id: str
    symbol: str
    timeframe: str
    timestamp_ms: int
    signal: SignalSide
    score: int = Field(ge=0, le=100)
    price: float
    plan: Optional[Plan]
    facts: Dict[str, Any]
    explanation: Explanation

# ---------------------------
# Helpers
# ---------------------------
def ema(arr: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1.0)
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out

def atr_pct(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    atr = ema(tr, period)
    last_atr = float(atr[-1])
    last_close = float(close[-1]) if close[-1] != 0 else 1.0
    return (last_atr / last_close) * 100.0

def round_price(x: float) -> float:
    return float(np.round(x, 6))

def get_quote_volume_usd(ticker: Dict[str, Any]) -> float:
    """
    Futures tickers can vary. Try quoteVolume; fallback to baseVolume*last.
    """
    qv = ticker.get("quoteVolume", None)
    if qv is not None:
        try:
            return float(qv)
        except Exception:
            pass
    bv = ticker.get("baseVolume", None)
    last = ticker.get("last", None)
    try:
        if bv is not None and last is not None:
            return float(bv) * float(last)
    except Exception:
        pass
    return 0.0

def compute_breakout_features(close: np.ndarray, volume: np.ndarray) -> Dict[str, Any]:
    last_close = float(close[-1])
    last_volume = float(volume[-1])

    # Range excluding current candle
    window = close[-(RANGE_BARS + 1):-1]
    range_high = float(np.max(window))
    range_low = float(np.min(window))

    vol_ma20 = float(np.mean(volume[-21:-1])) if len(volume) >= 21 else float(np.mean(volume))
    vol_ratio = (last_volume / vol_ma20) if vol_ma20 > 0 else 0.0

    # Breakouts (0.1% buffer)
    up = last_close > range_high * 1.001
    down = last_close < range_low * 0.999

    up_gap_pct = ((last_close - range_high) / range_high) * 100.0 if range_high > 0 else 0.0
    down_gap_pct = ((range_low - last_close) / range_low) * 100.0 if range_low > 0 else 0.0

    return {
        "range_high": range_high,
        "range_low": range_low,
        "breakout_up": up,
        "breakout_down": down,
        "breakout_up_gap_pct": up_gap_pct,
        "breakout_down_gap_pct": down_gap_pct,
        "vol_ratio": vol_ratio,
    }

def score_setup(atrp: float, breakout_gap_pct: float, vol_ratio: float, breakout: bool) -> int:
    score = 0
    # movement potential
    score += min(40, int(20 + atrp))  # ~20..40
    # breakout strength
    score += min(35, int(breakout_gap_pct * 50)) if breakout else 0
    # volume confirmation
    score += min(25, int((vol_ratio - 1.0) * 40)) if vol_ratio > 1.0 else 0
    return int(min(100, max(0, score)))

def build_plan(price: float, facts: Dict[str, Any], side: SignalSide) -> Plan:
    atr_price = price * (facts["atr_pct"] / 100.0)

    if side == "LONG":
        entry_low = facts["range_high"]
        entry_high = facts["range_high"] + 0.2 * atr_price
        sl = entry_low - 1.2 * atr_price
        r = entry_low - sl
        tp1 = entry_low + 1.0 * r
        tp2 = entry_low + 2.0 * r
        invalid = f"15m close below {round_price(facts['range_high'])}"
        entry_zone = [entry_low, entry_high]
    else:
        entry_high = facts["range_low"]
        entry_low = facts["range_low"] - 0.2 * atr_price
        sl = entry_high + 1.2 * atr_price
        r = sl - entry_high
        tp1 = entry_high - 1.0 * r
        tp2 = entry_high - 2.0 * r
        invalid = f"15m close above {round_price(facts['range_low'])}"
        entry_zone = [entry_low, entry_high]

    return Plan(
        entry_zone=[round_price(entry_zone[0]), round_price(entry_zone[1])],
        stop_loss=round_price(sl),
        take_profit=[round_price(tp1), round_price(tp2)],
        invalidation=invalid
    )

def make_explanation(symbol: str, facts: Dict[str, Any], score: int, signal: SignalSide) -> Explanation:
    if signal == "NO_TRADE":
        why = []
        if facts.get("atr_pct", 0) < MIN_ATR_PCT:
            why.append(f"Volatility is too low (ATR% {facts['atr_pct']:.2f} < {MIN_ATR_PCT}).")
        if not (facts.get("breakout_up") or facts.get("breakout_down")):
            why.append("No clean breakout beyond the recent range.")
        if facts.get("vol_ratio", 0) < 1.05:
            why.append(f"Volume is not confirming (vol {facts['vol_ratio']:.2f}× vs MA20).")

        return Explanation(
            summary=f"No trade setup right now (score {score}/100).",
            why=why[:6] if why else ["Conditions for a high-momentum move are not met yet."],
            confirmation=[
                "Wait for a 15m breakout beyond range with volume confirmation.",
                "Re-check ATR% and volume."
            ],
            risks=["Entering early can lead to chop inside the range."]
        )

    direction = "upside" if signal == "LONG" else "downside"
    gap_key = "breakout_up_gap_pct" if signal == "LONG" else "breakout_down_gap_pct"

    return Explanation(
        summary=f"{symbol}: potential {direction} breakout with volatility + volume support (score {score}/100).",
        why=[
            f"Range boundary broken: {'range high' if signal=='LONG' else 'range low'}.",
            f"Breakout distance is {facts[gap_key]:.2f}%.",
            f"Volume is {facts['vol_ratio']:.2f}× of its 20-period average.",
            f"ATR% is {facts['atr_pct']:.2f}% (movement potential)."
        ],
        confirmation=[
            "Next 15m candle holds beyond the breakout boundary.",
            "Volume stays at/above its average."
        ],
        risks=[
            "Failed breakout (price snaps back inside the range).",
            "Volume fades quickly after breakout (low follow-through)."
        ]
    )

# ---------------------------
# Exchange (Binance USDT-M Futures)
# ---------------------------
exchange = ccxt.binanceusdm({"enableRateLimit": True})
exchange.load_markets()

def list_top_usdt_perp_symbols(limit: int) -> List[str]:
    syms: List[str] = []
    for m in exchange.markets.values():
        try:
            if not m.get("active", True):
                continue
            if not m.get("swap", False):
                continue
            if m.get("quote") != "USDT":
                continue
            syms.append(m["symbol"])
        except Exception:
            continue

    # Rank by volume (tickers)
    tickers = exchange.fetch_tickers(syms)
    ranked: List[Tuple[str, float]] = []
    for sym in syms:
        t = tickers.get(sym, {})
        qv = get_quote_volume_usd(t)
        if qv <= 0:
            continue
        ranked.append((sym, qv))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return [x[0] for x in ranked[:limit]]

def fetch_ohlcv(symbol: str, timeframe: str, limit: int = 220):
    return exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

def compute_signal_for_symbol(symbol: str) -> SignalOut:
    candles = fetch_ohlcv(symbol, TIMEFRAME, limit=220)
    if len(candles) < max(60, RANGE_BARS + 5):
        raise ValueError("Not enough candles")

    arr = np.array(candles, dtype=float)
    ts = arr[:, 0].astype(np.int64)
    h = arr[:, 2]
    l = arr[:, 3]
    c = arr[:, 4]
    v = arr[:, 5]

    last_price = float(c[-1])
    atrp = atr_pct(h, l, c, period=14)
    b = compute_breakout_features(c, v)

    facts = {
        "atr_pct": float(atrp),
        "range_high": float(b["range_high"]),
        "range_low": float(b["range_low"]),
        "breakout_up": bool(b["breakout_up"]),
        "breakout_down": bool(b["breakout_down"]),
        "breakout_up_gap_pct": float(b["breakout_up_gap_pct"]),
        "breakout_down_gap_pct": float(b["breakout_down_gap_pct"]),
        "vol_ratio": float(b["vol_ratio"]),
    }

    if facts["atr_pct"] < MIN_ATR_PCT:
        score = int(max(0, 40 * (facts["atr_pct"] / MIN_ATR_PCT)))
        signal: SignalSide = "NO_TRADE"
        plan = None
    else:
        long_score = score_setup(facts["atr_pct"], facts["breakout_up_gap_pct"], facts["vol_ratio"], facts["breakout_up"])
        short_score = score_setup(facts["atr_pct"], facts["breakout_down_gap_pct"], facts["vol_ratio"], facts["breakout_down"])

        vol_ok = facts["vol_ratio"] >= 1.05

        if facts["breakout_up"] and vol_ok and long_score >= short_score:
            signal = "LONG"
            score = long_score
            plan = build_plan(last_price, facts, signal)
        elif facts["breakout_down"] and vol_ok and short_score > long_score:
            signal = "SHORT"
            score = short_score
            plan = build_plan(last_price, facts, signal)
        else:
            signal = "NO_TRADE"
            score = max(long_score, short_score)
            plan = None

    expl = make_explanation(symbol, facts, int(score), signal)
    return SignalOut(
        id=f"{symbol.replace('/','_')}_{TIMEFRAME}_{int(time.time())}",
        symbol=symbol,
        timeframe=TIMEFRAME,
        timestamp_ms=int(ts[-1]),
        signal=signal,
        score=int(score),
        price=round_price(last_price),
        plan=plan,
        facts=facts,
        explanation=expl
    )

# ---------------------------
# Cache (background refresh)
# ---------------------------
_cache_lock = threading.Lock()
_cache_data: List[SignalOut] = []
_cache_ts: float = 0.0
_last_error: str = ""
_refresh_in_progress: bool = False

def _refresh_cache() -> None:
    global _cache_data, _cache_ts, _last_error, _refresh_in_progress
    if _refresh_in_progress:
        return

    _refresh_in_progress = True
    try:
        symbols = list_top_usdt_perp_symbols(BINANCE_SYMBOLS_LIMIT)
        results: List[SignalOut] = []

        for sym in symbols:
            try:
                t = exchange.fetch_ticker(sym)
                qv = get_quote_volume_usd(t)
                if qv < MIN_QUOTE_VOLUME_USD:
                    continue
                s = compute_signal_for_symbol(sym)
                results.append(s)
            except Exception:
                continue

        results.sort(key=lambda x: (x.signal != "NO_TRADE", x.score), reverse=True)
        results = results[:TOP_N]

        with _cache_lock:
            _cache_data = results
            _cache_ts = time.time()
            _last_error = ""
    except Exception as e:
        with _cache_lock:
            _last_error = str(e)
    finally:
        _refresh_in_progress = False

def _background_loop() -> None:
    # initial run
    _refresh_cache()
    while True:
        time.sleep(REFRESH_EVERY_SECONDS)
        _refresh_cache()

# ---------------------------
# API
# ---------------------------
app = FastAPI(title="Crypto Futures Signals MVP", version="1.1.0")

@app.on_event("startup")
def _on_startup():
    t = threading.Thread(target=_background_loop, daemon=True)
    t.start()

@app.get("/health")
def health():
    with _cache_lock:
        age = int(time.time() - _cache_ts) if _cache_ts else None
        err = _last_error
    return {
        "ok": True,
        "market": "binance_usdtm_futures",
        "cache_age_seconds": age,
        "last_error": err
    }

@app.get("/scan", response_model=List[SignalOut])
def scan():
    # Serve cached results quickly; refresh if cache is empty or expired
    with _cache_lock:
        data = list(_cache_data)
        ts = _cache_ts

    if (not data) or (time.time() - ts > CACHE_TTL_SECONDS):
        _refresh_cache()
        with _cache_lock:
            data = list(_cache_data)

    return data