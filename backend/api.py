"""
api.py - StockLense backend.

Run from the project root:
    uvicorn backend.api:app --reload
Then open http://127.0.0.1:8000  (the web UI is served from ui/web).

Endpoints (all JSON unless noted):
    GET  /api/stocks                         configured stocks + indexed documents
    POST /api/ask                            {query, ticker} -> cited answer
    GET  /api/stock/{ticker}/dashboard       ratios, quarterly/annual results, technicals, chart series
    GET  /api/stock/{ticker}/news            recent headlines
    POST /api/stock/{ticker}/report          generate a research report (slow: runs ~5 RAG questions)
    GET  /api/stock/{ticker}/report          latest generated report (HTML)
    POST /api/stock/{ticker}/refresh         force re-fetch of market data from Yahoo
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import STOCKS, DEFAULT_TICKER
from app.ingestion.loader import list_documents
from app.market.fetch import get_raw
from app.market.snapshot import get_dashboard
from app.market.news import get_news
from main import ask_with_sources, app as graph

app = FastAPI(title="StockLense API", description="AI-powered stock research assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check(ticker: str) -> str:
    t = ticker.upper()
    if t not in STOCKS:
        raise HTTPException(404, f"Unknown ticker '{ticker}'. Available: {', '.join(STOCKS)}")
    return t


class AskRequest(BaseModel):
    query: str
    ticker: str = DEFAULT_TICKER


@app.get("/api/stocks")
def stocks():
    docs = list_documents()
    return {
        "default": DEFAULT_TICKER,
        "stocks": [
            {"ticker": t, **meta, "documents": [d for d in docs if d["ticker"] == t]}
            for t, meta in STOCKS.items()
        ],
    }


@app.post("/api/ask")
def ask(request: AskRequest):
    return ask_with_sources(request.query, _check(request.ticker))


# Backwards-compatible route used by the original PolicyLense UI.
@app.post("/ask")
def ask_legacy(request: AskRequest):
    return ask(request)


@app.get("/api/stock/{ticker}/dashboard")
def dashboard(ticker: str):
    return get_dashboard(_check(ticker))


@app.get("/api/stock/{ticker}/news")
def news(ticker: str, limit: int = 10):
    return {"ticker": ticker.upper(), "items": get_news(_check(ticker), limit)}


@app.post("/api/stock/{ticker}/refresh")
def refresh(ticker: str):
    t = _check(ticker)
    raw = get_raw(t, force_refresh=True)
    return {"ticker": t, "fetched_at": raw.get("fetched_at")}


@app.post("/api/stock/{ticker}/report")
def create_report(ticker: str):
    from app.report import generate_report
    r = generate_report(_check(ticker), graph=graph)
    return {"ticker": r["ticker"], "generated_at": r["generated_at"],
            "generation_seconds": r["generation_seconds"], "html": r["html"]}


@app.get("/api/stock/{ticker}/report", response_class=HTMLResponse)
def latest_report(ticker: str, download: bool = False):
    from app.report import load_latest_report
    t = _check(ticker)
    page = load_latest_report(t)
    if page is None:
        raise HTTPException(404, "No report generated yet for this stock.")
    if download:
        return Response(page, media_type="text/html",
                        headers={"Content-Disposition": f'attachment; filename="{t}_StockLense_report.html"'})
    return HTMLResponse(page)


# Serve the web UI at "/" (mounted last so /api routes take priority).
_web = Path(__file__).resolve().parent.parent / "ui" / "web"
app.mount("/", StaticFiles(directory=_web, html=True), name="web")
