"""
fetch.py

Pulls raw market data for one stock from Yahoo Finance (yfinance) and
caches it on disk as JSON, so:
  - the dashboard / report don't hit Yahoo on every request, and
  - a demo still works if Yahoo is slow or rate-limits you (the last good
    fetch is reused, even if it's older than the TTL).

Everything downstream (fundamentals.py, technicals.py, news.py) works on
the plain-dict "raw" structure returned here, never on yfinance objects.
That keeps the maths testable without network access.
"""

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import STOCKS, MARKET_CACHE_DIR, MARKET_CACHE_TTL_HOURS, PRICE_HISTORY_PERIOD


def _clean(v):
    """NaN/inf -> None so the JSON is valid for browsers."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):          # numpy scalar
        try:
            return _clean(v.item())
        except Exception:
            return None
    return v


def _statement_to_dict(df) -> dict:
    """
    yfinance statement DataFrame (rows = line items, columns = period end dates)
    -> {"2026-03-31": {"Total Revenue": 123.0, ...}, ...}
    """
    if df is None or getattr(df, "empty", True):
        return {}
    out = {}
    for col in df.columns:
        key = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)
        out[key] = {str(row): _clean(df.at[row, col]) for row in df.index}
    return out


def _history_to_dict(df) -> dict:
    if df is None or getattr(df, "empty", True):
        return {}
    return {
        "date": [d.strftime("%Y-%m-%d") for d in df.index],
        "open": [_clean(float(x)) for x in df["Open"]],
        "high": [_clean(float(x)) for x in df["High"]],
        "low": [_clean(float(x)) for x in df["Low"]],
        "close": [_clean(float(x)) for x in df["Close"]],
        "volume": [_clean(float(x)) for x in df["Volume"]],
    }


def _news_to_list(items) -> list[dict]:
    """yfinance has changed its news format; handle old flat and new nested shapes."""
    out = []
    for it in items or []:
        c = it.get("content", it) if isinstance(it, dict) else {}
        title = c.get("title")
        if not title:
            continue
        provider = c.get("provider") or {}
        url = (c.get("canonicalUrl") or {}).get("url") or c.get("link")
        published = c.get("pubDate") or c.get("displayTime")
        if not published and c.get("providerPublishTime"):
            published = datetime.fromtimestamp(c["providerPublishTime"], tz=timezone.utc).isoformat()
        out.append({
            "title": title,
            "publisher": provider.get("displayName") if isinstance(provider, dict) else c.get("publisher"),
            "url": url,
            "published": published,
            "summary": c.get("summary") or "",
        })
    return out


def _fetch_from_yahoo(ticker: str) -> dict:
    import yfinance as yf   # imported lazily so tests don't need it

    t = yf.Ticker(STOCKS[ticker]["yf"])

    def safe(fn, default):
        try:
            return fn()
        except Exception as e:
            print(f"[market.fetch] {ticker}: {fn.__name__ if hasattr(fn, '__name__') else 'call'} failed: {e}")
            return default

    info = safe(lambda: t.info, {}) or {}
    info = {k: _clean(v) for k, v in info.items() if isinstance(v, (int, float, str, bool)) or v is None}

    return {
        "ticker": ticker,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "info": info,
        "income_annual": _statement_to_dict(safe(lambda: t.income_stmt, None)),
        "income_quarterly": _statement_to_dict(safe(lambda: t.quarterly_income_stmt, None)),
        "balance_annual": _statement_to_dict(safe(lambda: t.balance_sheet, None)),
        "cashflow_annual": _statement_to_dict(safe(lambda: t.cashflow, None)),
        "history": _history_to_dict(safe(lambda: t.history(period=PRICE_HISTORY_PERIOD, auto_adjust=False), None)),
        "news": _news_to_list(safe(lambda: t.news, [])),
    }


def _cache_path(ticker: str) -> Path:
    return Path(MARKET_CACHE_DIR) / f"{ticker}.json"


def _is_fresh(raw: dict) -> bool:
    try:
        fetched = datetime.fromisoformat(raw["fetched_at"])
    except Exception:
        return False
    age_h = (datetime.now(timezone.utc) - fetched).total_seconds() / 3600
    return age_h < MARKET_CACHE_TTL_HOURS


_memory: dict[str, dict] = {}


def get_raw(ticker: str, force_refresh: bool = False) -> dict:
    """
    Returns raw market data for `ticker` (a key of config.STOCKS).
    Order: in-memory -> fresh disk cache -> Yahoo -> stale disk cache.
    """
    ticker = ticker.upper()
    if ticker not in STOCKS:
        raise KeyError(f"Unknown ticker {ticker}. Configure it in app/config.py STOCKS.")

    if not force_refresh and ticker in _memory and _is_fresh(_memory[ticker]):
        return _memory[ticker]

    path = _cache_path(ticker)
    cached = None
    if path.exists():
        try:
            cached = json.loads(path.read_text())
        except Exception:
            cached = None

    if cached and not force_refresh and _is_fresh(cached):
        _memory[ticker] = cached
        return cached

    try:
        start = time.perf_counter()
        raw = _fetch_from_yahoo(ticker)
        print(f"[market.fetch] {ticker}: fetched from Yahoo in {time.perf_counter() - start:.1f}s")
        if raw["history"] or raw["income_annual"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw))
            _memory[ticker] = raw
            return raw
        print(f"[market.fetch] {ticker}: Yahoo returned no data")
    except Exception as e:
        print(f"[market.fetch] {ticker}: Yahoo fetch failed: {e}")

    if cached:
        print(f"[market.fetch] {ticker}: using stale cache from {cached.get('fetched_at')}")
        _memory[ticker] = cached
        return cached

    # Nothing at all - return an empty shell so the UI can still render.
    return {"ticker": ticker, "fetched_at": None, "info": {}, "income_annual": {},
            "income_quarterly": {}, "balance_annual": {}, "cashflow_annual": {},
            "history": {}, "news": []}
