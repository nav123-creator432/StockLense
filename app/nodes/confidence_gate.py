"""
confidence_gate.py

Routing function (not a content-producing node) that inspects the top
reranked chunk's score and decides: proceed to generation, or abstain.
Prevents the bot from confidently answering when nothing relevant was
actually found - critical for a policy bot where a wrong answer about
compliance/KYC rules is worse than no answer.
"""

from app.config import CONFIDENCE_THRESHOLD, MULTIHOP_CONFIDENCE_THRESHOLD
from app.state import GraphState


def route_by_confidence(state: GraphState) -> str:
    """
    LangGraph conditional-edge function. Returns the name of the next
    node based on the top reranked chunk's score.
    """
    if state["query_type"] == "multi_hop":
        scores = state.get("subquery_top_scores") or []


        if not scores:
            return "generate" if state.get("market_context") else "abstain"

        confidence = sum(scores)/len(scores)
        threshold = MULTIHOP_CONFIDENCE_THRESHOLD
    else:
        scores = state.get("rerank_scores") or []

        if not scores:
            return "generate" if state.get("market_context") else "abstain"

        confidence = scores[0]
        threshold = CONFIDENCE_THRESHOLD 
    if confidence >= threshold:
        return "generate"
    # StockLense: computed market data is always relevant to the selected stock,
    # so numeric questions ("what is the P/E?") can still be answered even when
    # no filing chunk scores well. The grounding check still verifies the answer.
    if state.get("market_context"):
        print(f"[confidence_gate] low filing confidence ({confidence:.2f}), answering with market data")
        return "generate"
    return "abstain"


# Notice route_by_confidence doesn't return GraphState and doesn't do {**state, ...} — it returns a plain string 
# ("generate" or "abstain"). This is a conditional edge function,


def abstain_node(state: GraphState) -> GraphState:
    """
    Terminal node when confidence is too low to generate. Produces a
    clear refusal instead of letting the LLM guess.
    """
    return {
        **state,
        "answer": (
            "I couldn't find a confident answer to this in the available "
            "company filings. Try rephrasing the question, or check that the "
            "relevant documents (results, transcript, annual report) are indexed."
        ),
        "grounded": False,
        "path": "abstained_low_confidence",
    }

