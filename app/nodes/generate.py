"""
generate.py

Produces the final answer from the top reranked chunks. This is where
the LLM finally sees retrieved context and writes a response - every
prior node existed to get good chunks to this point.
"""
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from app.config import GROQ_API_KEY, GENERATION_MODEL, GENERATION_TEMPERATURE
from app.state import GraphState

def _display_page(chunk: Document):
    """PyPDFLoader's 'page' is 0-based; show the 1-based page a PDF viewer uses."""
    page = chunk.metadata.get("page")
    return page + 1 if isinstance(page, int) else page


def _format_context(chunks: list[Document]) -> str:
    """
    Turns a list of chunks into a single numbered context block, so the
    LLM can cite which chunk supports which part of its answer.
    """
    return "\n\n".join(
        f"[{i+1}] (Source: {chunk.metadata.get('source_file')}, "
        f"Page: {_display_page(chunk)})\n{chunk.page_content}"
        for i, chunk in enumerate(chunks)
    )

def _build_citation_map(chunks: list[Document]) -> list[dict]:
    """
    Maps each citation number to its original document metadata.
    Citation numbering must match _format_context().
    """
    return [
        {
            "id": i + 1,
            "source_file": chunk.metadata.get("source_file"),
            "page": _display_page(chunk),
            "doc_type": chunk.metadata.get("doc_type_label") or chunk.metadata.get("doc_type"),
            "period": chunk.metadata.get("period"),
            "snippet": chunk.page_content[:300],
        }
        for i, chunk in enumerate(chunks)
    ]


def context_chunks(state: GraphState) -> list[Document]:
    """
    The chunks the LLM sees: reranked filing chunks + (if available) one
    extra 'document' holding computed market data. Shared by generate and
    grounding_check so numbering and fact-checking stay identical.
    """
    chunks = list(state.get("reranked_chunks") or [])
    if state.get("market_context"):
        from app.market.snapshot import MARKET_SOURCE_NAME
        chunks.append(Document(
            page_content=state["market_context"],
            metadata={"source_file": MARKET_SOURCE_NAME, "page": None,
                      "doc_type": "MARKET", "doc_type_label": "Computed market data"},
        ))
    return chunks

_llm = ChatGroq(
    model=GENERATION_MODEL,
    temperature=GENERATION_TEMPERATURE,
    api_key=GROQ_API_KEY,
)

_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are StockLense, an equity research assistant for retail investors.
You answer questions about {company} using ONLY the provided context: excerpts
from the company's filings (annual report, quarterly results, press releases,
investor presentations, earnings call transcripts, exchange announcements) and,
possibly, one block of computed market data (ratios, quarterly figures,
technical indicators). Every sentence will be fact-checked against the context;
any claim not found there causes the whole answer to be rejected.

Rules:
1. Use ONLY the context. No outside knowledge, even if common or obviously true.
2. Never invent numbers, dates, periods, segment names, guidance or reasons.
   Quote figures exactly as the context gives them, with units (₹ crore, %, x).
   Do not do new arithmetic beyond simple comparisons the context supports.
3. For "why" questions: first state WHAT changed (figures), then WHY, using
   management commentary or the filings. If the context gives no reason,
   say the documents do not explain it.
4. If the context only partly answers the question, answer that part and say
   plainly which part is not covered.
5. Do NOT give buy/sell/hold recommendations, price targets or personal
   investment advice. If asked, say StockLense provides analysis only.
6. Cite the source number(s) after each claim in this EXACT format: [1] or [1][3].
   Only plain square brackets with numbers - never 【1】 or 【1†L1-L5】.
7. Use short paragraphs or bullet points. End with one line listing every
   source you cited, in this format: Sources: [1][3]

Context:
{context}"""),
    ("human", "{query}"),
])

_generation_chain = _prompt | _llm | StrOutputParser()



_DAGGER_CITATION = re.compile(r"【(\d+)(?:†[^】]*)?】")


def generate_answer(query: str, chunks: list[Document], company: str = "the company") -> str:
    """
    Generates a grounded answer from the query and its context chunks.
    """
    context = _format_context(chunks)
    answer = _generation_chain.invoke({"query": query, "context": context, "company": company})
    return _DAGGER_CITATION.sub(r"[\1]", answer)


def cited_numbers(answer: str) -> set[int]:
    """'... [1][3] ... Sources: [1][3]'  ->  {1, 3}"""
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def generate_node(state: GraphState) -> GraphState:
    from app.nodes.retrieve_direct import company_name
    chunks = context_chunks(state)
    answer = generate_answer(state["query"], chunks, company_name(state.get("ticker")))

    all_citations = _build_citation_map(chunks)
    cited = cited_numbers(answer)

    citations = [c for c in all_citations if c["id"] in cited] or all_citations
    
    return {**state, 
            "answer": answer,
            "grounded": None,
            "citations": citations
            }

"""
Why "grounded": None here
Setting it to None here (rather than defaulting to True) is a deliberate signal: "not yet verified," so nothing downstream 
could mistake an unverified answer for a confirmed one if the graph wiring ever skipped the grounding step by mistake.
"""

