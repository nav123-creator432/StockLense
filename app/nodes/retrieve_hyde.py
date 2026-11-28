# This next file is where a conceptual query (like your attention-mechanisms example above) 
# gets turned into a fabricated "hypothetical answer" passage — which then gets embedded 
# instead of the raw question. The intuition: a short question like "explain attention mechanisms"
#  and a real answer chunk from a paper don't sit close together in embedding space, but two answer-shaped passages do. 
# So we fake an answer first, embed that, and search with it.


from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, HYDE_MODEL, HYDE_TEMPERATURE
from app.state import GraphState



_prompt = ChatPromptTemplate.from_messages([
    ("system", """Write a short, confident passage (3-5 sentences) that plausibly
answers the user's question about the company named below, as if it were an
excerpt from that company's annual report (MD&A or risk section), quarterly
results press release, investor presentation or earnings call transcript.
Use the language those documents use (e.g. "revenue from operations",
"EBITDA margin", "profit after tax", "exceptional items", "headwinds",
"management expects", "on a year-on-year basis").
It does not need to be factually correct - it only needs to read like a real
excerpt covering the right concepts. Do not mention that this is
hypothetical. Do not add a preamble."""),
    ("human", "Company: {company}\nQuestion: {query}"),
])

_llm = ChatGroq(
    model=HYDE_MODEL,
    temperature=HYDE_TEMPERATURE,
    api_key=GROQ_API_KEY,
)

_hyde_chain = _prompt | _llm | StrOutputParser()


def generate_hyde_passage(query: str, ticker: str | None = None) -> str:
    """
    Takes a conceptual query, returns a fabricated passage for embedding.
    Pure function - no state dict, no graph involved.
    """
    from app.nodes.retrieve_direct import company_name
    return _hyde_chain.invoke({"query": query, "company": company_name(ticker)})


def retrieve_hyde_node(state: GraphState) -> GraphState:
    """
    LangGraph node. Only reached when query_type == 'conceptual' (routing
    logic for this lives in app/graph.py, built later).
    Reads state['query'], writes state['hyde_passage'].
    """
    passage = generate_hyde_passage(state["query"], state.get("ticker"))
    print(f"[retrieve_hyde_node] generated passage ({len(passage)} chars)")
    return {**state, "hyde_passage": passage}