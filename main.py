"""
main.py

Entry point. Compiles the graph and runs a query through it end-to-end.
"""
import time
from app.graph import build_graph

app = build_graph()


from app.config import DEFAULT_TICKER


def ask(query: str, ticker: str = DEFAULT_TICKER) -> str:
    result = app.invoke({"query": query, "ticker": ticker})
    return result["answer"]


def ask_with_sources(query: str, ticker: str = DEFAULT_TICKER) -> dict:
    result = app.invoke({"query": query, "ticker": ticker})

    return {
        "answer": result["answer"],
        "citations": result.get("citations", []),
        "query_type": result.get("query_type"),
        "path": result.get("path"),
    }

if __name__ == "__main__":
    test_queries = [
        "What is the current P/E and ROE?",                                  # specific_ref
        "What are the major risks for the company?",                         # conceptual
        "Why did the company's profit decline in the latest quarter?",       # multi_hop
    ]

    for i,q in enumerate(test_queries):
        print(f"\n{'='*60}\nQuery: {q}\n{'='*60}")
        print(ask(q))
        if i < len(test_queries) - 1:
            time.sleep(30)