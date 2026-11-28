"""
format_response.py

Final node in the graph. Takes whatever state the query ended up in
(successful generation + grounded, generation but ungrounded, or abstained)
and produces one consistent, user-facing response shape.
"""



from app.state import GraphState

def format_response(state: GraphState) -> str:
    
    if state["path"] == "abstained_ungrounded":
        return (
            "I found related information, but I couldn't verify every part of "
            "the answer against the source documents, so I'm not showing it. "
            "Please rephrase the question or make it more specific."
        )
    
    return state["answer"]


def format_response_node(state: GraphState) -> GraphState:
    update = {**state, "answer": format_response(state)}

    if state["path"] == "abstained_ungrounded":
        update["citations"] = []

    return update