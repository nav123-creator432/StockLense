# Why import retrieve_direct here? Once a multi-hop question is broken into sub-questions,
#  each sub-question is really just a specific_ref-style lookup. 
# No reason to build a second hybrid-retrieval function



"""
retrieve_multihop.py

Retrieval for multi_hop queries - questions that require connecting
information across multiple sections/parts of a document (e.g. "how does
the KYC policy align with the grievance redressal process?"). A single
retrieval call over the raw query usually only surfaces chunks matching
one side of the question, so we decompose into sub-queries first.
"""

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.config import GROQ_API_KEY, CLASSIFIER_MODEL, CLASSIFIER_TEMPERATURE, MULTIHOP_MAX_CHUNKS
from app.state import GraphState
from app.nodes.retrieve_direct import retrieve_direct


from app.nodes.rerank import rerank

class SubQueries(BaseModel):
    sub_queries: list[str] = Field(
        description="2-4 independent, self-contained questions that together answer the original query"

    )



_llm = ChatGroq(
    model=CLASSIFIER_MODEL,
    temperature=CLASSIFIER_TEMPERATURE,
    api_key=GROQ_API_KEY,
).with_structured_output(SubQueries)    #This is called structured output parsing....when calling an LLM we can pass a 
                            # pydantic class and the output structure from LLM will be same as our passed pydantic class
                            # Normally we get an object with content and meta data... we do result.content to get our answer
                            # Here we can directly use all the methods in our passed pydantic class on the output.... 

_decompose_prompt = ChatPromptTemplate.from_messages([
    ("system", """Break the user's question into 2-4 independent sub-questions
that, together, cover everything needed to answer it fully. Each sub-question
must be self-contained, name the company explicitly, and be answerable on its
own from the company's filings (annual report, quarterly results, earnings call
transcript, investor presentation or exchange announcements)."""),
    ("human", "Company: {company}\nQuestion: {query}"),
])

_decompose_chain = _decompose_prompt | _llm   



def retrieve_multihop(query: str, ticker: str | None = None) -> tuple [list[Document], list[float], list[float]]:
    from app.nodes.retrieve_direct import company_name
    sub_queries = _decompose_chain.invoke({"query": query, "company": company_name(ticker)}).sub_queries

    
    for i, sq in enumerate(sub_queries, start=1):
        print(f"Subquery {i}: {sq}")


    results_by_subquery = [rerank(q, retrieve_direct(q, ticker=ticker)) for q in sub_queries]

    best_by_key: dict = {}          # chunk key -> (chunk, best score)
    subquery_top_scores = []

    for chunks, scores in results_by_subquery:
        
        subquery_top_scores.append(max(scores) if scores else 0.0)

        for chunk, score in zip(chunks, scores):
            key = (chunk.metadata.get("source_file"), chunk.metadata.get("chunk_id"))
            if key not in best_by_key or score > best_by_key[key][1]:
                best_by_key[key] = (chunk, score)

    
    merged = sorted(best_by_key.values(), key=lambda pair: pair[1], reverse=True)
    merged = merged[:MULTIHOP_MAX_CHUNKS]

    all_chunks = [chunk for chunk, _ in merged]
    all_scores = [score for _, score in merged]
    return all_chunks, all_scores, subquery_top_scores


def retrieve_multihop_node(state: GraphState) -> GraphState:
    chunks, scores, subquery_top_scores = retrieve_multihop(state["query"], state.get("ticker"))
    return {
        **state, "retrieved_chunks": chunks, 
            "reranked_chunks": chunks, 
            "rerank_scores": scores,
            "subquery_top_scores": subquery_top_scores
            }