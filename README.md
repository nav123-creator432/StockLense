# StockLense — AI-Powered Stock Research Assistant

**Project 3 POC for Arihant Plus.** StockLense helps retail investors research Indian listed companies in one place. It answers natural-language questions ("Why did this company's profit decline?", "What are the major risks?") from the company's own filings, calculates fundamental, valuation and technical indicators, and produces a structured research report with source references.

Deliverables in this repo:

| Deliverable | Where |
|---|---|
| **Chatbot** with cited, fact-checked answers | Web UI → *Chat* tab · `POST /api/ask` |
| **Research dashboard**: ratios, quarterly trends, price chart with DMAs, RSI, technical signals, news | Web UI → *Dashboard* tab · `GET /api/stock/{ticker}/dashboard` |
| **Report generation**: structured report with citations, downloadable and printable to PDF | Web UI → *Report* tab · `POST /api/stock/{ticker}/report` |

> StockLense provides research and analysis, **not investment advice**. It never gives buy/sell/hold calls or price targets, because a broker-integrated tool would otherwise fall under SEBI's Research Analyst rules.

---

## How requirements map to the build

| # | Requirement | Implementation |
|---|---|---|
| 1 | LLM + RAG architecture | LangGraph agentic RAG: query classification → hybrid BM25 + dense retrieval → cross-encoder rerank → confidence gate → generation → LLM grounding check (`app/graph.py`) |
| 2 | Analyse financial statements, annual reports, quarterly results | Company PDFs indexed per ticker with document-type metadata (`app/ingestion/`); retrieval is filtered to the selected company |
| 3 | Fundamental and valuation ratios | `app/market/fundamentals.py`: P/E, P/B, EV/EBITDA, dividend yield, ROE, ROCE, EBITDA/operating/net margin, D/E, interest coverage, current ratio, revenue and profit growth, 3Y revenue CAGR, CFO/PAT, plus quarterly YoY/QoQ. **Calculated in Python, not by the LLM.** |
| 4 | Technical indicators and price trends | `app/market/technicals.py`: 50/200 DMA, crossovers, RSI(14), MACD, 52-week range, returns, volume trend, with plain-English signals |
| 5 | Corporate announcements and news | Announcement PDFs (`*_ANN_*.pdf`) are retrievable in chat and the report; `app/market/news.py` pulls headlines (Yahoo Finance + Google News RSS) and produces an LLM digest with sentiment |
| 6 | Structured research reports with source references | `app/report.py`: snapshot, computed financials, 5 cited narrative sections (business, performance drivers, risks, developments, outlook), news digest |
| 7 | Natural-language Q&A | Chat answers combine **what changed** (computed numbers, injected as a citable source) with **why** (management commentary from filings) |

### The key design idea

The LLM **never does the maths and never answers from memory.**

- Numbers come from `app/market/`. They're added to the LLM context as one extra numbered source (`Market data (Yahoo Finance)`), so they're cited like any document **and** checked by the grounding step.
- Explanations come from retrieved filing text, cited to file and page.
- A second LLM pass fact-checks every answer against that context. If the answer can't be verified, it isn't shown.

```text
question + selected ticker
        │
        ▼
load_market_context ── ratios, quarterly results, technicals (cached, from Yahoo Finance)
        │
        ▼
classify_query ──► specific_ref ─► retrieve_direct ─┐   (BM25 + dense, filtered to ticker)
              ├──► conceptual  ─► HyDE ─► retrieve ─┤
              └──► multi_hop   ─► sub-questions ────┤
                                                     ▼
                              rerank (cross-encoder) → confidence gate
                                                     ▼
                         generate (filings + market data, cited)  →  grounding check  →  answer
```

---

## Stocks covered in the POC

| Ticker | Company | Why it's included |
|---|---|---|
| `TMPV` | Tata Motors Passenger Vehicles | Swung to a loss in Q2 FY27 because of exceptional charges: the demo for "Why did profit decline?" |
| `TCS` | Tata Consultancy Services | Clean IT-services financials |
| `HINDUNILVR` | Hindustan Unilever | FMCG, a third sector |

Banks are left out on purpose: ratios like EBITDA and current ratio don't apply to them and would need separate logic.

**Add a stock:** add it to `STOCKS` in `app/config.py`, put its PDFs in `data/raw_pdfs/<TICKER>/`, and rebuild the indexes.

---

## Documents

Put PDFs in `data/raw_pdfs/<TICKER>/`, named `{TICKER}_{TYPE}_{PERIOD}.pdf`:

| TYPE | Document |
|---|---|
| `AR` | Annual report |
| `RESULTS` | Filed financial results |
| `PRESS` | Results press release |
| `PPT` | Investor presentation |
| `CONCALL` | Earnings call transcript |
| `ANN` | Stock-exchange announcement |

Example: `data/raw_pdfs/TCS/TCS_CONCALL_Q2FY27.pdf`. The loader reads ticker, type and period from the name and shows them on every citation.

---

## Setup and running

Requires Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

Create a file named `.env` in the project root containing your Groq API key (get one at https://console.groq.com/keys):

```
GROQ_API_KEY=your_key_here
```

The search indexes for the included PDFs are already in the repo (`data/chroma_db/`, `data/bm25_index.pkl`), so you can start the app directly:

```bash
uvicorn backend.api:app --reload
```

Rebuild the indexes only after adding or changing PDFs:

```bash
python -m app.ingestion.build_vectorstore
```

Open **http://127.0.0.1:8000**, pick a stock, and use the Chat, Dashboard and Report tabs.

- The first dashboard load for a stock fetches from Yahoo Finance (a few seconds) and caches it in `data/market_cache/` for 12 hours. If Yahoo is unreachable, the last cached copy is used.
- Report generation runs 5 research questions through the full pipeline and takes 1–3 minutes on the Groq free tier. The latest report is saved in `data/reports/`. *Save as PDF* uses the browser's print dialog.
- The first server start downloads the embedding and reranker models (about 180 MB in total), so it takes a minute or two longer.
- Interactive API docs: http://127.0.0.1:8000/docs

### API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/stocks` | Configured stocks and their indexed documents |
| POST | `/api/ask` | `{"query": "...", "ticker": "TMPV"}` → answer, citations, query type, path |
| GET | `/api/stock/{ticker}/dashboard` | Ratios, quarterly/annual results, technicals, chart series |
| GET | `/api/stock/{ticker}/news` | Recent headlines |
| POST | `/api/stock/{ticker}/refresh` | Force a fresh Yahoo Finance fetch |
| POST | `/api/stock/{ticker}/report` | Generate a research report (returns HTML) |
| GET | `/api/stock/{ticker}/report` | Latest report (`?download=true` to download) |

These endpoints are how an app like Arihant Plus would integrate StockLense: the web UI is just one client.

---

## Project structure

```text
app/
  config.py            stocks, models, thresholds - every setting in one place
  graph.py             LangGraph pipeline wiring
  state.py, schemas.py shared pipeline state and structured-output models
  nodes/               pipeline steps: classify, retrieve (direct / HyDE / multi-hop), rerank,
                       confidence gate, generate, grounding check, format
  ingestion/           PDF loading with ticker/type metadata, chunking, index building
  market/              Yahoo Finance fetch + cache, ratios, technical indicators, news
  report.py            research report generation
backend/api.py         FastAPI endpoints; also serves the web UI
ui/web/                Chat, Dashboard and Report tabs (HTML, CSS, JavaScript, Plotly)
data/raw_pdfs/         company filings, one folder per ticker
main.py                builds the graph; runs sample questions from the command line
```

---

## Tech stack

LangGraph · LangChain · Groq (`openai/gpt-oss-120b`) · ChromaDB · BM25 · `all-MiniLM-L6-v2` embeddings · `ms-marco-MiniLM` cross-encoder · yfinance · pandas · FastAPI · vanilla JS + Plotly.js

## Limitations and next steps

- Yahoo Finance figures can differ slightly from company filings (classification differences). The prompt tells the model that filings take precedence.
- One-time items (e.g. Tata Motors PV's demerger gain in FY26) distort ratios such as ROE and net margin on reported figures. The chatbot can explain them from the filings, but the ratios themselves are not adjusted.
- Banks and NBFCs need sector-specific metrics (NIM, GNPA, CASA) and are not covered yet.
- Natural next steps: sector peer comparison, and automatic ingestion of new BSE/NSE filings instead of manual PDF downloads.
