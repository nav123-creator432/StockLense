"""
fundamentals.py

Computes fundamental and valuation ratios from raw statement data
(see fetch.py). The LLM never does this arithmetic - it only explains
the numbers produced here.

All money values are converted to ₹ crore (1 crore = 1e7) for display,
because that's how Indian financial statements report them.
"""

from app.market.fetch import get_raw

CRORE = 1e7

# yfinance row names vary slightly between companies/versions; try in order.
ROWS = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "net_income": ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "ebit": ["EBIT", "Operating Income"],
    "operating_income": ["Operating Income", "EBIT"],
    "interest": ["Interest Expense", "Interest Expense Non Operating"],
    "pretax": ["Pretax Income"],
    "eps": ["Diluted EPS", "Basic EPS"],
    "equity": ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"],
    "total_debt": ["Total Debt"],
    "current_assets": ["Current Assets"],
    "current_liabilities": ["Current Liabilities"],
    "total_assets": ["Total Assets"],
    "cash": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
    "shares": ["Ordinary Shares Number", "Share Issued"],
    "cfo": ["Operating Cash Flow"],
    "fcf": ["Free Cash Flow"],
    "capex": ["Capital Expenditure"],
}


def _periods(stmt: dict) -> list[str]:
    """Period keys, newest first."""
    return sorted(stmt.keys(), reverse=True)


def _val(stmt: dict, period: str, field: str):
    row = stmt.get(period, {})
    for name in ROWS[field]:
        v = row.get(name)
        if v is not None:
            return float(v)
    return None


def _series(stmt: dict, field: str) -> list[tuple[str, float | None]]:
    return [(p, _val(stmt, p, field)) for p in _periods(stmt)]


def _div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def _pct(a, b):
    r = _div(a, b)
    return None if r is None else r * 100


def _growth(new, old):
    if new is None or old is None or old == 0:
        return None
    return (new - old) / abs(old) * 100


def _cagr(new, old, years):
    if not new or not old or new <= 0 or old <= 0 or years <= 0:
        return None
    return ((new / old) ** (1 / years) - 1) * 100


def _cr(v):
    return None if v is None else v / CRORE


def _fy_label(period: str) -> str:
    """'2026-03-31' -> 'FY26' (Indian FY ends in March)."""
    y, m = int(period[:4]), int(period[5:7])
    fy = y if m <= 3 else y + 1
    return f"FY{str(fy)[2:]}"


def _q_label(period: str) -> str:
    """'2026-09-30' -> 'Q2 FY27'."""
    y, m = int(period[:4]), int(period[5:7])
    fy = y + 1 if m >= 4 else y
    q = {6: 1, 9: 2, 12: 3, 3: 4}.get(m, (m - 4) % 12 // 3 + 1)
    return f"Q{q} FY{str(fy)[2:]}"


def compute_fundamentals(raw: dict) -> dict:
    info = raw.get("info", {})
    inc, bal, cf = raw.get("income_annual", {}), raw.get("balance_annual", {}), raw.get("cashflow_annual", {})
    incq = raw.get("income_quarterly", {})

    ip, bp, cp = _periods(inc), _periods(bal), _periods(cf)
    p0 = ip[0] if ip else None
    p1 = ip[1] if len(ip) > 1 else None
    b0 = bp[0] if bp else None
    b1 = bp[1] if len(bp) > 1 else None
    c0 = cp[0] if cp else None

    g = lambda stmt, p, f: _val(stmt, p, f) if p else None

    revenue, revenue_prev = g(inc, p0, "revenue"), g(inc, p1, "revenue")
    ni, ni_prev = g(inc, p0, "net_income"), g(inc, p1, "net_income")
    ebitda, ebit = g(inc, p0, "ebitda"), g(inc, p0, "ebit")
    op_inc = g(inc, p0, "operating_income")
    interest = g(inc, p0, "interest")
    equity, equity_prev = g(bal, b0, "equity"), g(bal, b1, "equity")
    debt, cash = g(bal, b0, "total_debt"), g(bal, b0, "cash")
    ca, cl, ta = g(bal, b0, "current_assets"), g(bal, b0, "current_liabilities"), g(bal, b0, "total_assets")
    shares = g(bal, b0, "shares") or info.get("sharesOutstanding")
    cfo, fcf = g(cf, c0, "cfo"), g(cf, c0, "fcf")

    price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    hist_close = raw.get("history", {}).get("close") or []
    if not price and hist_close:
        price = hist_close[-1]

    mcap = info.get("marketCap") or (price * shares if price and shares else None)

    # TTM figures from the last 4 quarters, when available
    qp = _periods(incq)
    ttm_ni = None
    ttm_rev = None
    if len(qp) >= 4:
        nis = [_val(incq, p, "net_income") for p in qp[:4]]
        revs = [_val(incq, p, "revenue") for p in qp[:4]]
        if all(v is not None for v in nis):
            ttm_ni = sum(nis)
        if all(v is not None for v in revs):
            ttm_rev = sum(revs)

    eps_ttm = _div(ttm_ni if ttm_ni is not None else ni, shares)
    avg_equity = (equity + equity_prev) / 2 if equity and equity_prev else equity
    capital_employed = (ta - cl) if ta is not None and cl is not None else None
    ev = (mcap + (debt or 0) - (cash or 0)) if mcap else None

    pe = _div(price, eps_ttm) if eps_ttm and eps_ttm > 0 else None
    if pe is None and info.get("trailingPE"):
        pe = info.get("trailingPE")

    rev_series = [v for _, v in _series(inc, "revenue")]
    rev_cagr_3y = _cagr(rev_series[0], rev_series[3], 3) if len(rev_series) >= 4 else None

    ratios = {
        # valuation
        "pe": pe,
        "pb": _div(mcap, equity) or info.get("priceToBook"),
        "ev_ebitda": _div(ev, ebitda) if ebitda and ebitda > 0 else info.get("enterpriseToEbitda"),
        "dividend_yield": info.get("dividendYield"),
        # returns
        "roe": _pct(ni, avg_equity),
        "roce": _pct(ebit, capital_employed),
        # margins
        "ebitda_margin": _pct(ebitda, revenue),
        "operating_margin": _pct(op_inc, revenue),
        "net_margin": _pct(ni, revenue),
        # leverage / liquidity
        "debt_to_equity": _div(debt, equity),
        "interest_coverage": _div(ebit, abs(interest)) if interest else None,
        "current_ratio": _div(ca, cl),
        # growth
        "revenue_growth_yoy": _growth(revenue, revenue_prev),
        "profit_growth_yoy": _growth(ni, ni_prev),
        "revenue_cagr_3y": rev_cagr_3y,
        # cash quality
        "cfo_to_pat": _div(cfo, ni) if ni and ni > 0 else None,
    }

    annual = []
    for p in ip[:4]:
        annual.append({
            "period": _fy_label(p),
            "period_end": p,
            "revenue_cr": _cr(_val(inc, p, "revenue")),
            "ebitda_cr": _cr(_val(inc, p, "ebitda")),
            "net_income_cr": _cr(_val(inc, p, "net_income")),
            "eps": _val(inc, p, "eps"),
            "net_margin": _pct(_val(inc, p, "net_income"), _val(inc, p, "revenue")),
        })

    quarterly = []
    for p in qp[:6]:
        rev_q = _val(incq, p, "revenue")
        quarterly.append({
            "period": _q_label(p),
            "period_end": p,
            "revenue_cr": _cr(rev_q),
            "ebitda_cr": _cr(_val(incq, p, "ebitda")),
            "net_income_cr": _cr(_val(incq, p, "net_income")),
            "net_margin": _pct(_val(incq, p, "net_income"), rev_q),
        })

    # Latest-quarter changes (YoY = same quarter last year = index 4)
    latest_q = {}
    if quarterly:
        q0 = quarterly[0]
        qoq = quarterly[1] if len(quarterly) > 1 else None
        yoy = quarterly[4] if len(quarterly) > 4 else None
        latest_q = {
            "period": q0["period"],
            "revenue_qoq": _growth(q0["revenue_cr"], qoq and qoq["revenue_cr"]),
            "profit_qoq": _growth(q0["net_income_cr"], qoq and qoq["net_income_cr"]),
            "revenue_yoy": _growth(q0["revenue_cr"], yoy and yoy["revenue_cr"]),
            "profit_yoy": _growth(q0["net_income_cr"], yoy and yoy["net_income_cr"]),
        }

    return {
        "price": price,
        "market_cap_cr": _cr(mcap),
        "enterprise_value_cr": _cr(ev),
        "latest_fy": _fy_label(p0) if p0 else None,
        "ttm_revenue_cr": _cr(ttm_rev),
        "ttm_net_income_cr": _cr(ttm_ni),
        "eps_ttm": eps_ttm,
        "total_debt_cr": _cr(debt),
        "cash_cr": _cr(cash),
        "cfo_cr": _cr(cfo),
        "fcf_cr": _cr(fcf),
        "ratios": ratios,
        "annual": annual,
        "quarterly": quarterly,
        "latest_quarter": latest_q,
        "profile": {
            "name": info.get("longName") or info.get("shortName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "summary": info.get("longBusinessSummary"),
            "website": info.get("website"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
        },
    }


def get_fundamentals(ticker: str) -> dict:
    return compute_fundamentals(get_raw(ticker))
