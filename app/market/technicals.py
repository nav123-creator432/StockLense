"""
technicals.py

Technical indicators from daily price history, implemented directly in
pandas (no TA-library dependency): 50/200 DMA, RSI(14), MACD(12,26,9),
Bollinger Bands(20,2), 52-week range, returns and volume trend - plus a
rule-based plain-English summary of what they show.

These are descriptive signals, not trading recommendations.
"""

import math
import pandas as pd

from app.market.fetch import get_raw


def _r(v, nd=2):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), nd)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss
    rsi = 100 - 100 / (1 + rs)
    return rsi.where(loss != 0, 100.0)


def compute_technicals(raw: dict) -> dict:
    h = raw.get("history") or {}
    if not h.get("close"):
        return {"available": False, "signals": [], "series": {}}

    df = pd.DataFrame(h).dropna(subset=["close"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    close = df["close"]

    df["sma50"] = close.rolling(50).mean()
    df["sma200"] = close.rolling(200).mean()
    df["rsi14"] = _rsi(close)
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    mid, sd = close.rolling(20).mean(), close.rolling(20).std()
    df["bb_upper"], df["bb_lower"] = mid + 2 * sd, mid - 2 * sd

    last = df.iloc[-1]
    price = last["close"]
    last_year = df[df.index >= df.index[-1] - pd.Timedelta(days=365)]
    hi52, lo52 = last_year["high"].max(), last_year["low"].min()

    def ret(days):
        past = df[df.index <= df.index[-1] - pd.Timedelta(days=days)]
        if past.empty:
            return None
        return (price / past["close"].iloc[-1] - 1) * 100

    vol20 = df["volume"].tail(20).mean()
    vol90 = df["volume"].tail(90).mean()

    # crossover in the last 20 sessions
    cross = None
    both = df[["sma50", "sma200"]].dropna()
    if len(both) > 21:
        diff = (both["sma50"] - both["sma200"]).tail(21)
        sign = diff.apply(lambda x: 1 if x > 0 else -1)
        if (sign.diff().fillna(0) > 0).any():
            cross = "golden"
        elif (sign.diff().fillna(0) < 0).any():
            cross = "death"

    signals = []
    if not math.isnan(last["sma200"]):
        above = price > last["sma200"]
        signals.append({
            "name": "Long-term trend",
            "value": f"Price {'above' if above else 'below'} 200-DMA (₹{last['sma200']:,.0f})",
            "tone": "positive" if above else "negative",
        })
    if not math.isnan(last["sma50"]):
        above = price > last["sma50"]
        signals.append({
            "name": "Short-term trend",
            "value": f"Price {'above' if above else 'below'} 50-DMA (₹{last['sma50']:,.0f})",
            "tone": "positive" if above else "negative",
        })
    if cross:
        signals.append({
            "name": "Moving-average crossover",
            "value": "Golden cross (50-DMA crossed above 200-DMA) in the last month" if cross == "golden"
                     else "Death cross (50-DMA crossed below 200-DMA) in the last month",
            "tone": "positive" if cross == "golden" else "negative",
        })
    if not math.isnan(last["rsi14"]):
        rsi = last["rsi14"]
        zone = "overbought (>70)" if rsi > 70 else "oversold (<30)" if rsi < 30 else "neutral (30–70)"
        signals.append({"name": "RSI (14)", "value": f"{rsi:.1f} — {zone}",
                        "tone": "negative" if rsi > 70 else "positive" if rsi < 30 else "neutral"})
    if not math.isnan(last["macd"]):
        bull = last["macd"] > last["macd_signal"]
        signals.append({"name": "MACD", "value": f"MACD {'above' if bull else 'below'} signal line "
                        f"({'bullish' if bull else 'bearish'} momentum)",
                        "tone": "positive" if bull else "negative"})
    if hi52 and lo52 and hi52 > lo52:
        pos = (price - lo52) / (hi52 - lo52) * 100
        signals.append({"name": "52-week range", "value": f"₹{lo52:,.0f} – ₹{hi52:,.0f}; price at {pos:.0f}% of range",
                        "tone": "neutral"})
    if vol20 and vol90:
        chg = (vol20 / vol90 - 1) * 100
        signals.append({"name": "Volume trend", "value": f"20-day avg volume {chg:+.0f}% vs 90-day avg",
                        "tone": "neutral"})

    # last 1 year of series for the chart (keeps payload small)
    chart = df.tail(260)

    def col(name):
        return [_r(x) for x in chart[name]]

    return {
        "available": True,
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "price": _r(price),
        "sma50": _r(last["sma50"]),
        "sma200": _r(last["sma200"]),
        "rsi14": _r(last["rsi14"], 1),
        "macd": _r(last["macd"]),
        "macd_signal": _r(last["macd_signal"]),
        "high_52w": _r(hi52),
        "low_52w": _r(lo52),
        "returns": {"1m": _r(ret(30), 1), "3m": _r(ret(91), 1), "6m": _r(ret(182), 1), "1y": _r(ret(365), 1)},
        "signals": signals,
        "series": {
            "date": [d.strftime("%Y-%m-%d") for d in chart.index],
            "open": col("open"), "high": col("high"), "low": col("low"), "close": col("close"),
            "volume": [_r(x, 0) for x in chart["volume"]],
            "sma50": col("sma50"), "sma200": col("sma200"), "rsi14": col("rsi14"),
            "macd": col("macd"), "macd_signal": col("macd_signal"),
        },
    }


def get_technicals(ticker: str) -> dict:
    return compute_technicals(get_raw(ticker))
