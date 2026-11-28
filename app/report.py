"""
report.py

Generates a structured stock research report with source references.

  - Numbers sections (snapshot, ratios, quarterly trend, technicals) come
    straight from app/market - computed, not written by the LLM.
  - Narrative sections are produced by running fixed research questions
    through the same LangGraph pipeline as the chatbot, so every paragraph
    is retrieved, cited and grounding-checked.
  - News is summarised separately from headlines.

Output: a self-contained HTML page (print it to PDF from the browser) plus
a JSON copy, saved under data/reports/.
"""

import html
import json
import re
import time
from datetime import datetime
from pathlib import Path

from app.config import STOCKS, REPORTS_DIR, REPORT_SECTION_DELAY_SECONDS
from app.market.snapshot import get_dashboard, fmt
from app.market.news import get_news, summarize_news

SECTIONS = [
    ("business", "Business overview",
     "Give a concise business overview of {name}: what it does, its main business segments, "
     "products and key markets."),
    ("performance", "Financial performance & profit drivers",
     "How did {name} perform in the latest reported quarter compared with the previous year and the "
     "previous quarter? Explain what drove the change in revenue, margins and net profit."),
    ("risks", "Key risks",
     "What are the major risks and headwinds facing {name}, as described in its filings and management "
     "commentary?"),
    ("developments", "Recent corporate announcements & developments",
     "Summarise the recent corporate announcements and developments for {name}, such as dividends, "
     "acquisitions, restructuring, board decisions, capacity or product launches."),
    ("outlook", "Management outlook",
     "What is management's outlook, guidance and strategic priority for {name} going forward?"),
]

DISCLAIMER = ("This report is generated automatically by StockLense for research and educational purposes. "
              "It is not investment advice or a recommendation to buy, sell or hold any security. Figures "
              "from Yahoo Finance may differ from company filings; verify against the cited sources before "
              "making decisions.")


def _run_question(graph, question: str, ticker: str, retries: int = 2) -> dict:
    for attempt in range(retries + 1):
        try:
            r = graph.invoke({"query": question, "ticker": ticker})
            return {"answer": r.get("answer", ""), "citations": r.get("citations", []), "path": r.get("path")}
        except Exception as e:
            msg = str(e)
            print(f"[report] question failed (attempt {attempt + 1}): {msg[:200]}")
            if attempt < retries:
                time.sleep(20 if "rate" in msg.lower() or "429" in msg else 3)
    return {"answer": "_This section could not be generated (LLM error). Try regenerating the report._",
            "citations": [], "path": "error"}


def generate_report(ticker: str, graph=None) -> dict:
    ticker = ticker.upper()
    if graph is None:
        from main import app as graph

    name = STOCKS[ticker]["name"]
    started = time.perf_counter()
    dash = get_dashboard(ticker)

    sections = []
    for i, (key, title, q) in enumerate(SECTIONS):
        if i:
            time.sleep(REPORT_SECTION_DELAY_SECONDS)
        print(f"[report] {ticker}: {title}")
        res = _run_question(graph, q.format(name=name), ticker)
        sections.append({"key": key, "title": title, "question": q.format(name=name), **res})

    news = get_news(ticker, limit=8)
    digest = summarize_news(ticker, news)

    report = {
        "ticker": ticker,
        "name": name,
        "sector": STOCKS[ticker].get("sector"),
        "generated_at": datetime.now().strftime("%d %b %Y, %H:%M"),
        "generation_seconds": round(time.perf_counter() - started, 1),
        "dashboard": dash,
        "sections": sections,
        "news": news,
        "news_digest": digest,
        "disclaimer": DISCLAIMER,
    }
    report["html"] = render_html(report)

    out = Path(REPORTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{ticker}_latest.html").write_text(report["html"], encoding="utf-8")
    (out / f"{ticker}_latest.json").write_text(json.dumps({k: v for k, v in report.items() if k != "html"},
                                                         default=str), encoding="utf-8")
    return report


def load_latest_report(ticker: str) -> str | None:
    p = Path(REPORTS_DIR) / f"{ticker.upper()}_latest.html"
    return p.read_text(encoding="utf-8") if p.exists() else None


# ── HTML rendering ──────────────────────────────────────────────

def _md_to_html(text: str) -> str:
    """Small, safe markdown subset: paragraphs, bullets, **bold**, [n] citations."""
    text = re.sub(r"^\s*\**\s*Sources:?\s*\**.*$", "", text or "", flags=re.MULTILINE | re.IGNORECASE).strip()
    out, in_list = [], False
    for line in text.splitlines():
        s = html.escape(line.strip())
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<em>\1</em>", s)
        s = re.sub(r"\[(\d+)\]", r'<sup class="cite">[\1]</sup>', s)
        if re.match(r"^([-*•]|\d+\.)\s+", s):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append("<li>" + re.sub(r"^([-*•]|\d+\.)\s+", "", s) + "</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            if s.startswith("#"):
                out.append(f"<h4>{s.lstrip('#').strip()}</h4>")
            elif s:
                out.append(f"<p>{s}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def _sources_html(citations: list[dict]) -> str:
    if not citations:
        return ""
    items = []
    for c in citations:
        page = f", p. {c['page']}" if c.get("page") not in (None, "") else ""
        label = f" — {html.escape(str(c['doc_type']))}" if c.get("doc_type") else ""
        items.append(f"<li>[{c['id']}] {html.escape(str(c.get('source_file')))}{page}{label}</li>")
    return f'<div class="sources"><span>Sources</span><ul>{"".join(items)}</ul></div>'


def render_html(r: dict) -> str:
    d = r["dashboard"]
    f, t = d["fundamentals"], d["technicals"]
    lq = f.get("latest_quarter") or {}
    e = html.escape

    kpis = [
        ("Price", fmt(f.get("price"), "₹")),
        ("Market cap", fmt(f.get("market_cap_cr"), "cr")),
        ("P/E (TTM)", next((x["display"] for x in d["ratios"] if x["key"] == "pe"), "n/a")),
        ("ROE", next((x["display"] for x in d["ratios"] if x["key"] == "roe"), "n/a")),
        ("Debt / Equity", next((x["display"] for x in d["ratios"] if x["key"] == "debt_to_equity"), "n/a")),
        (f"Profit YoY ({lq.get('period', 'latest Q')})", fmt(lq.get("profit_yoy"), "%")),
    ]
    kpi_html = "".join(f'<div class="kpi"><div class="k">{e(k)}</div><div class="v">{e(v)}</div></div>'
                       for k, v in kpis)

    ratio_rows = "".join(f"<tr><td>{e(x['label'])}</td><td>{e(x['display'])}</td></tr>" for x in d["ratios"])

    q_rows = "".join(
        f"<tr><td>{e(q['period'])}</td><td>{fmt(q['revenue_cr'], nd=0)}</td><td>{fmt(q['ebitda_cr'], nd=0)}</td>"
        f"<td>{fmt(q['net_income_cr'], nd=0)}</td><td>{fmt(q['net_margin'], '%')}</td></tr>"
        for q in f.get("quarterly", [])
    ) or '<tr><td colspan="5">Quarterly data unavailable</td></tr>'

    a_rows = "".join(
        f"<tr><td>{e(a['period'])}</td><td>{fmt(a['revenue_cr'], nd=0)}</td><td>{fmt(a['ebitda_cr'], nd=0)}</td>"
        f"<td>{fmt(a['net_income_cr'], nd=0)}</td><td>{fmt(a['net_margin'], '%')}</td></tr>"
        for a in f.get("annual", [])
    ) or '<tr><td colspan="5">Annual data unavailable</td></tr>'

    if t.get("available"):
        rets = t["returns"]
        tech_html = (
            f"<p>As of {e(t['as_of'])}: price {fmt(t['price'], '₹')}, 50-DMA {fmt(t['sma50'], '₹')}, "
            f"200-DMA {fmt(t['sma200'], '₹')}, RSI(14) {fmt(t['rsi14'])}. Returns: 1M {fmt(rets['1m'], '%')}, "
            f"3M {fmt(rets['3m'], '%')}, 6M {fmt(rets['6m'], '%')}, 1Y {fmt(rets['1y'], '%')}.</p><ul>"
            + "".join(f"<li><strong>{e(s['name'])}:</strong> {e(s['value'])}</li>" for s in t["signals"])
            + "</ul>"
        )
    else:
        tech_html = "<p>Price history unavailable.</p>"

    sec_html = "".join(
        f'<section><h2>{i + 3}. {e(s["title"])}</h2>{_md_to_html(s["answer"])}{_sources_html(s["citations"])}</section>'
        for i, s in enumerate(r["sections"])
    )

    nd = r["news_digest"]
    news_items = "".join(
        f'<li><a href="{e(n.get("url") or "#")}">{e(n["title"])}</a> '
        f'<span class="muted">— {e(n.get("publisher") or "")} {e(str(n.get("published") or "")[:10])}</span></li>'
        for n in r["news"]
    ) or "<li>No recent headlines available.</li>"
    themes = ", ".join(nd.get("key_themes") or [])
    n_sec = len(r["sections"]) + 3

    profile = f.get("profile") or {}
    summary = profile.get("summary") or ""
    if len(summary) > 700:
        summary = summary[:700].rsplit(" ", 1)[0] + "…"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(r['name'])} ({e(r['ticker'])}) — StockLense Research Report</title>
<style>
  :root {{ --ink:#191919; --muted:#666; --line:#e7e7e7; --accent:#1757ac; --bg:#fff; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family: Georgia, 'Times New Roman', serif; color:var(--ink); background:#f4f4f2; margin:0; }}
  .page {{ max-width: 860px; margin: 24px auto; background: var(--bg); padding: 48px 56px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  header {{ border-bottom: 3px solid var(--ink); padding-bottom: 14px; margin-bottom: 20px; }}
  .brand {{ font: 600 12px/1 system-ui, sans-serif; letter-spacing: .12em; text-transform: uppercase; color: var(--accent); }}
  h1 {{ font-size: 30px; margin: 8px 0 4px; }}
  .meta {{ font: 13px system-ui, sans-serif; color: var(--muted); }}
  h2 {{ font-size: 19px; border-bottom: 1px solid var(--line); padding-bottom: 6px; margin-top: 30px; }}
  h4 {{ font-size: 15px; margin: 14px 0 4px; }}
  p, li {{ font-size: 14.5px; line-height: 1.6; }}
  .kpis {{ display:grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 14px 0; }}
  .kpi {{ border:1px solid var(--line); border-radius: 6px; padding: 10px 12px; }}
  .kpi .k {{ font: 12px system-ui, sans-serif; color: var(--muted); }}
  .kpi .v {{ font: 600 19px system-ui, sans-serif; margin-top: 3px; font-variant-numeric: tabular-nums; }}
  table {{ width:100%; border-collapse: collapse; font: 13.5px system-ui, sans-serif; margin: 8px 0 4px; }}
  th, td {{ text-align:right; padding: 6px 8px; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .two {{ display:grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  sup.cite {{ color: var(--accent); font: 600 10px system-ui, sans-serif; }}
  .sources {{ background:#f7f7f5; border-radius:6px; padding:8px 12px; margin-top:10px; font: 12px system-ui, sans-serif; color:var(--muted); }}
  .sources span {{ font-weight:600; text-transform:uppercase; letter-spacing:.06em; font-size:11px; }}
  .sources ul {{ margin: 4px 0 0; padding-left: 18px; }}
  .sources li {{ font-size: 12px; line-height:1.5; }}
  .muted {{ color: var(--muted); font-size: 12.5px; }}
  .disclaimer {{ margin-top: 34px; padding-top: 12px; border-top: 1px solid var(--line); font: 11.5px/1.5 system-ui, sans-serif; color: var(--muted); }}
  @media print {{ body {{ background:#fff; }} .page {{ box-shadow:none; margin:0; padding: 0 8px; max-width:none; }} section {{ break-inside: avoid-page; }} }}
  @media (max-width: 700px) {{ .page {{ padding: 24px; }} .kpis, .two {{ grid-template-columns: 1fr 1fr; }} }}
</style></head>
<body><div class="page">
<header>
  <div class="brand">StockLense · AI Equity Research</div>
  <h1>{e(r['name'])}</h1>
  <div class="meta">NSE: {e(r['ticker'])} · {e(r.get('sector') or '')} · Generated {e(r['generated_at'])} ·
  Market data as of {e(str(d.get('fetched_at') or 'n/a')[:10])}</div>
</header>

<section><h2>1. Snapshot</h2>
<div class="kpis">{kpi_html}</div>
<p>{e(summary)}</p>
</section>

<section><h2>2. Financials, valuation &amp; technicals <span class="muted">(computed from Yahoo Finance data)</span></h2>
<div class="two">
<div><h4>Key ratios ({e(f.get('latest_fy') or 'latest FY')})</h4><table><tr><th>Ratio</th><th>Value</th></tr>{ratio_rows}</table></div>
<div><h4>Quarterly results (₹ crore)</h4>
<table><tr><th>Quarter</th><th>Revenue</th><th>EBITDA</th><th>Net profit</th><th>Margin</th></tr>{q_rows}</table>
<h4>Annual results (₹ crore)</h4>
<table><tr><th>Year</th><th>Revenue</th><th>EBITDA</th><th>Net profit</th><th>Margin</th></tr>{a_rows}</table>
<h4>Technical picture</h4>{tech_html}</div>
</div>
</section>

{sec_html}

<section><h2>{n_sec}. News digest</h2>
<p><strong>Tone of coverage: {e(nd.get('sentiment', 'n/a'))}.</strong> {e(nd.get('summary', ''))}</p>
{f'<p class="muted">Themes: {e(themes)}</p>' if themes else ''}
<ul>{news_items}</ul>
</section>

<div class="disclaimer">{e(r['disclaimer'])} Narrative sections were generated from the company's filings by a
retrieval-augmented LLM and checked against the retrieved text; numbered citations refer to the sources listed
under each section. Report generated in {r['generation_seconds']}s.</div>
</div></body></html>"""
