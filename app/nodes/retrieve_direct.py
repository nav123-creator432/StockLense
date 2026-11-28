"""
retrieve_direct.py

Hybrid retrieval: BM25 (keyword) + dense (embeddings) merged with weighted
reciprocal rank fusion. Used directly for specific_ref and (after HyDE)
conceptual queries, and per sub-question by multi-hop retrieval.

StockLense change: retrieval is FILTERED TO ONE COMPANY (state["ticker"]),
so an answer about TCS can never cite a Hindustan Unilever filing.
  - dense: Chroma metadata filter {"ticker": ...}
  - BM25: one small BM25 index per ticker, built at startup from the
          pickled full index (no re-ingestion needed)

Retrievers are built at MODULE IMPORT TIME to avoid first-query latency.
"""

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from app.config import TOP_K_PER_RETRIEVER, GROQ_API_KEY, CLASSIFIER_MODEL, STOCKS, bm25_tokenize
from app.state import GraphState
from app.ingestion.build_vectorstore import load_vectorstore, load_bm25_index


# ── Eager, module-level construction ────────────────────────
_bm25_all = load_bm25_index()
_bm25_all.k = TOP_K_PER_RETRIEVER

_bm25_by_ticker: dict[str, BM25Retriever] = {}
for _t in STOCKS:
    _docs = [d for d in _bm25_all.docs if d.metadata.get("ticker") == _t]
    if _docs:
        r = BM25Retriever.from_documents(_docs, preprocess_func=bm25_tokenize)
        r.k = TOP_K_PER_RETRIEVER
        _bm25_by_ticker[_t] = r
print(f"[retrieve_direct] BM25 indexes per ticker: "
      f"{ {t: len(r.docs) for t, r in _bm25_by_ticker.items()} }")

_vectorstore = load_vectorstore()

# Only used for its weighted_reciprocal_rank() helper.
_fuser = EnsembleRetriever(
    retrievers=[_bm25_all, _vectorstore.as_retriever()],
    weights=[0.5, 0.5],
)


def _dense(ticker: str | None):
    kwargs = {"k": TOP_K_PER_RETRIEVER}
    if ticker:
        kwargs["filter"] = {"ticker": ticker}
    return _vectorstore.as_retriever(search_kwargs=kwargs)


def _bm25(ticker: str | None):
    if ticker:
        return _bm25_by_ticker.get(ticker)
    return _bm25_all


def retrieve_direct(query: str, semantic_query: str | None = None, ticker: str | None = None) -> list[Document]:
    bm25 = _bm25(ticker)
    bm25_docs = bm25.invoke(query) if bm25 else []
    dense_docs = _dense(ticker).invoke(semantic_query or query)
    if not bm25_docs:
        return dense_docs
    return _fuser.weighted_reciprocal_rank([bm25_docs, dense_docs])


rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """Rewrite the user's question as a search query over a listed Indian
company's filings: annual report, quarterly financial results, press releases,
investor presentations, earnings call transcripts and stock-exchange announcements.

Rules:
- Use the terms those documents use instead of casual words. Examples:
  "why did profit fall" -> "decline in net profit, profit after tax, reasons,
  exceptional items, margin pressure, input costs, management commentary";
  "risks" -> "key risks, risk factors, risk management, headwinds, uncertainties";
  "future plans" -> "outlook, guidance, strategy, capex, expansion".
- Include the company name given below.
- Keep every specific detail from the question (periods, segments, numbers).
- Do NOT answer the question and do NOT add facts.
- Output only the rewritten query on one line, nothing else."""),
    ("human", "Company: {company}\nQuestion: {query}"),
])

rewrite_chain = rewrite_prompt | ChatGroq(
    model=CLASSIFIER_MODEL,
    temperature=0,
    api_key=GROQ_API_KEY,
) | StrOutputParser()


def company_name(ticker: str | None) -> str:
    return STOCKS.get(ticker or "", {}).get("name", ticker or "the company")


def rewrite_query(query: str, ticker: str | None = None) -> str:
    try:
        rewritten = rewrite_chain.invoke({"query": query, "company": company_name(ticker)}).strip()
    except Exception as e:
        print(f"[rewrite_query] failed, using original query: {e}")
        return query
    return rewritten or query


def retrieve_direct_node(state: GraphState) -> GraphState:
    ticker = state.get("ticker")
    search_query = rewrite_query(state["query"], ticker)
    print(f"[retrieve_direct_node] ({ticker}) search query: {search_query}")

    chunks = retrieve_direct(
        search_query,
        semantic_query=state.get("hyde_passage"),
        ticker=ticker,
    )
    return {**state, "retrieved_chunks": chunks, "search_query": search_query}
