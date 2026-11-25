"""Independent hybrid search probe. Does not start FastAPI, LangGraph, or an LLM."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.rag.hybrid_search import combine_rrf
from app.services.rag.keyword_search import search_keyword_chunks
from app.services.rag.vector_search import search_vector_chunks

QUERIES = [
    "Safe Driver",
    "Is Safe Driver included in my insurance?",
    "Responsible Payment Discount",
    "What reward do I receive for maintaining a good payment history?",
    "What is my collision coverage?",
]


def _preview(text: str, limit: int = 240) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1] + "…"


def run_query(query: str) -> dict:
    vector_hits = search_vector_chunks(query, top_k=20)
    keyword_hits = search_keyword_chunks(query, top_k=20)
    combined = combine_rrf(vector_hits, keyword_hits)
    final = combined[:5]
    return {
        "query": query,
        "vector_hits": vector_hits,
        "keyword_hits": keyword_hits,
        "combined": combined,
        "final": final,
    }


def print_report(result: dict) -> None:
    print("=" * 80)
    print(f"Query: {result['query']}")
    print(f"Number of vector results: {len(result['vector_hits'])}")
    print(f"Number of keyword results: {len(result['keyword_hits'])}")
    print(f"Number of unique combined results: {len(result['combined'])}")
    print("Final ranked chunks:")
    if not result["final"]:
        print("  (none)")
        return
    for index, chunk in enumerate(result["final"], start=1):
        print(f"  [{index}] source={chunk['source']}")
        print(f"      chunk_index={chunk['chunk_index']}")
        print(f"      vector_rank={chunk['vector_rank']}")
        print(f"      keyword_rank_position={chunk['keyword_rank_position']}")
        print(f"      rrf_score={chunk['rrf_score']:.6f}")
        print(f"      content={_preview(chunk['content'])}")


def main() -> int:
    for query in QUERIES:
        print_report(run_query(query))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Hybrid search test failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
