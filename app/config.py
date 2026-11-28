"""
Every tunable constant in the pipeline lives here. When you want to change
a model name, a threshold, or chunk size, you should only ever need to
edit this one file — never hunt through node files.

Fields are grouped by the section that introduces them. Right now only
the classification section's constants are filled in; later sections
will add their own group below.
"""

import os
from dotenv import load_dotenv

import re

def bm25_tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

load_dotenv()

def _get_secret(key: str) -> str:
    """Reads from st.secrets when deployed, falls back to .env locally."""
    try:
        import streamlit as st          # optional: only needed on Streamlit Cloud
        return st.secrets[key]
    except Exception:
        return os.getenv(key)

GOOGLE_API_KEY = _get_secret("GOOGLE_API_KEY")

GROQ_API_KEY = _get_secret("GROQ_API_KEY")

CLASSIFIER_MODEL = "openai/gpt-oss-120b"
CLASSIFIER_TEMPERATURE = 0

HYDE_MODEL = "openai/gpt-oss-120b"
HYDE_TEMPERATURE = 0.3

# ── Ingestion (loader.py, chunker.py, build_vectorstore.py) ────
RAW_PDFS_DIR = "data/raw_pdfs"
CHROMA_DIR = "data/chroma_db"
 
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Retrieval (added in the retrieval section) ─────────────────
TOP_K_PER_RETRIEVER = 10

# ── Reranking (added later) ─────────────────────────────────────
RERANK_TOP_K = 5
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MULTIHOP_MAX_CHUNKS = 6 


# ── Confidence gate (added later) ───────────────────────────────
CONFIDENCE_THRESHOLD = 0.4
MULTIHOP_CONFIDENCE_THRESHOLD = 0.25


# ── Generation (added later) ────────────────────────────────────
GENERATION_MODEL = "openai/gpt-oss-120b"
GENERATION_TEMPERATURE = 0.1


BM25_INDEX_PATH = "data/bm25_index.pkl"


# ── Stock universe (StockLense) ─────────────────────────────────
# Key = folder name under data/raw_pdfs/ and filename prefix of each PDF.
# yf  = Yahoo Finance symbol used by app/market/.
# Add a stock: add an entry here + a folder of PDFs, then rebuild indexes.
STOCKS = {
    "TMPV": {"name": "Tata Motors Passenger Vehicles", "yf": "TMPV.NS", "sector": "Automobiles"},
    "TCS": {"name": "Tata Consultancy Services", "yf": "TCS.NS", "sector": "IT Services"},
    "HINDUNILVR": {"name": "Hindustan Unilever", "yf": "HINDUNILVR.NS", "sector": "FMCG"},
}
DEFAULT_TICKER = "TMPV"

# Document types parsed from filenames: {TICKER}_{TYPE}_{PERIOD}.pdf
DOC_TYPES = {
    "AR": "Annual Report",
    "RESULTS": "Financial Results",
    "PRESS": "Press Release",
    "PPT": "Investor Presentation",
    "CONCALL": "Earnings Call Transcript",
    "ANN": "Corporate Announcement",
}

# ── Market data (app/market/) ───────────────────────────────────
MARKET_CACHE_DIR = "data/market_cache"
MARKET_CACHE_TTL_HOURS = 12        # re-fetch from Yahoo after this
PRICE_HISTORY_PERIOD = "2y"

# ── Reports (app/report.py) ─────────────────────────────────────
REPORTS_DIR = "data/reports"
REPORT_SECTION_DELAY_SECONDS = 4   # spacing between LLM-heavy sections (Groq rate limits)


