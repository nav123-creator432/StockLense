"""
snapshot.py

Two views over the same market data:

  - build_market_context(ticker): a compact TEXT block of computed numbers.
    It is injected into the RAG context as one more citable source, so the
    LLM can explain WHAT changed (numbers) alongside WHY (filings), and the
    grounding check verifies the numbers too.

  - get_dashboard(ticker): a JSON payload for the dashboard UI.
"""

from app.config import STOCKS
from app.market.fetch import get_raw
from app.market.fundamentals import compute_fundamentals
from app.market.technicals import compute_technicals

MARKET_SOURCE_NAME = "Market data (Yahoo Finance) - computed by StockLense"

RATIO_LABELS = {
    "pe": ("P/E (TTM)", "x"),
    "pb": ("P/B", "x"),
    "ev_ebitda": ("EV/EBITDA", "x"),
    "dividend_yield": ("Dividend yield", "%"),
    "roe": ("ROE", "%"),
    "roce": ("ROCE", "%"),
    "ebitda_margin": ("EBITDA margin", "%"),
    "operating_margin": ("Operating margin", "%"),
    "net_margin": ("Net profit margin", "%"),
    "debt_to_equity": ("Debt / Equity", "x"),
    "interest_coverage": ("Interest coverage", "x"),
    "current_ratio": ("Current ratio", "x"),
    "revenue_growth_yoy": ("Revenue growth (YoY, FY)", "%"),
    "profit_growth_yoy": ("Net profit growth (YoY, FY)", "%"),
    "revenue_cagr_3y": ("Revenue CAGR (3Y)", "%"),
    "cfo_to_pat": ("Operating cash flow / Net profit", "x"),
}


def fmt(v, unit="", nd=1):
    if v is None:
        return "n/a"
    if unit == "%":
        return f"{v:,.{nd}f}%"
    if unit == "x":
        return f"{v:,.2f}x"
    if unit == "cr":
        return f"₹{v:,.0f} cr"
    if unit == "₹":
        return f"₹{v:,.2f}"
    return f"{v:,.{nd}f}"


def build_market_context(ticker: str) -> str | None:
    raw = get_raw(ticker)
    if not raw.get("fetched_at"):
        return None
    f = compute_fundamentals(raw)
    t = compute_technicals(raw)
    name = STOCKS[ticker]["name"]

    lines = [f"Computed market data for {name} (NSE: {ticker}), fetched {str(raw['fetched_at'])[:10]}.",
             f"Share price: {fmt(f['price'], '₹')}; market cap: {fmt(f['market_cap_cr'], 'cr')}.",
             f"Ratios (latest financial year {f['latest_fy'] or 'n/a'}, consolidated):"]
    for key, (label, unit) in RATIO_LABELS.items():
        v = f["ratios"].get(key)
        if key == "dividend_yield" and v is not None and v < 1:   # yfinance sometimes gives a fraction
            v = v * 100
        if v is not None:
            lines.append(f"- {label}: {fmt(v, unit)}")

    if f["quarterly"]:
        lines.append("Quarterly results (₹ crore): period | revenue | EBITDA | net profit | net margin")
        for q in f["quarterly"]:
            lines.append(f"- {q['period']} | {fmt(q['revenue_cr'], nd=0)} | {fmt(q['ebitda_cr'], nd=0)} | "
                         f"{fmt(q['net_income_cr'], nd=0)} | {fmt(q['net_margin'], '%')}")
        lq = f["latest_quarter"]
        lines.append(f"Latest quarter {lq.get('period')}: revenue {fmt(lq.get('revenue_yoy'), '%')} YoY, "
                     f"{fmt(lq.get('revenue_qoq'), '%')} QoQ; net profit {fmt(lq.get('profit_yoy'), '%')} YoY, "
                     f"{fmt(lq.get('profit_qoq'), '%')} QoQ.")

    if f["annual"]:
        lines.append("Annual results (₹ crore): year | revenue | net profit | net margin")
        for a in f["annual"]:
            lines.append(f"- {a['period']} | {fmt(a['revenue_cr'], nd=0)} | {fmt(a['net_income_cr'], nd=0)} | "
                         f"{fmt(a['net_margin'], '%')}")

    if t.get("available"):
        r = t["returns"]
        lines.append(f"Technicals as of {t['as_of']}: price {fmt(t['price'], '₹')}, 50-DMA {fmt(t['sma50'], '₹')}, "
                     f"200-DMA {fmt(t['sma200'], '₹')}, RSI(14) {fmt(t['rsi14'])}, "
                     f"52-week range {fmt(t['low_52w'], '₹')}–{fmt(t['high_52w'], '₹')}.")
        lines.append(f"Price returns: 1M {fmt(r['1m'], '%')}, 3M {fmt(r['3m'], '%')}, "
                     f"6M {fmt(r['6m'], '%')}, 1Y {fmt(r['1y'], '%')}.")
        for s in t["signals"]:
            lines.append(f"- {s['name']}: {s['value']}")

    lines.append("Note: Yahoo Finance figures can differ slightly from company filings because of "
                 "classification differences; filings take precedence.")
    return "\n".join(lines)


def get_dashboard(ticker: str) -> dict:
    raw = get_raw(ticker)
    f = compute_fundamentals(raw)
    t = compute_technicals(raw)
    ratios = []
    for key, (label, unit) in RATIO_LABELS.items():
        v = f["ratios"].get(key)
        if key == "dividend_yield" and v is not None and v < 1:
            v = v * 100
        ratios.append({"key": key, "label": label, "unit": unit, "value": v, "display": fmt(v, unit)})
    return {
        "ticker": ticker,
        "name": STOCKS[ticker]["name"],
        "sector": STOCKS[ticker].get("sector"),
        "fetched_at": raw.get("fetched_at"),
        "fundamentals": f,
        "ratios": ratios,
        "technicals": t,
    }
