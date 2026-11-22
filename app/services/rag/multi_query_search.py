"""Run hybrid search for several queries and fuse the ranked lists with RRF."""

from app.services.rag.hybrid_search import (
    DEFAULT_FINAL_TOP_K,
    RRF_K,
    search_hybrid,
)


def _chunk_key(item: dict) -> tuple:
    return (item.get("source"), item.get("chunk_index"))


def _base_record(item: dict) -> dict:
    return {
        "source": item.get("source"),
        "chunk_index": item.get("chunk_index"),
        "content": item.get("content"),
        "metadata": item.get("metadata") or {},
        "similarity": item.get("similarity"),
        "distance": item.get("distance"),
    }


def fuse_query_lists(
    ranked_lists: list[list[dict]],
    rrf_k: int = RRF_K,
    final_top_k: int = DEFAULT_FINAL_TOP_K,
) -> list[dict]:
    """Second-stage RRF across independent hybrid-search result lists."""
    scores: dict[tuple, float] = {}
    records: dict[tuple, dict] = {}
    for hits in ranked_lists or []:
        for rank, item in enumerate(hits or [], start=1):
            key = _chunk_key(item)
            if key[0] is None or key[1] is None:
                continue
            record = records.setdefault(key, _base_record(item))
            if not record.get("content") and item.get("content"):
                record["content"] = item.get("content")
                record["metadata"] = item.get("metadata") or {}
            scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
    combined = []
    for key, record in records.items():
        record["rrf_score"] = scores.get(key, 0.0)
        combined.append(record)
    combined.sort(
        key=lambda item: (
            -item["rrf_score"],
            item["source"] or "",
            item["chunk_index"] if item["chunk_index"] is not None else -1,
        )
    )
    limit = final_top_k if isinstance(final_top_k, int) and final_top_k > 0 else DEFAULT_FINAL_TOP_K
    return combined[:limit]


def search_multi_query(
    queries: list[str],
    final_top_k: int = DEFAULT_FINAL_TOP_K,
) -> list[dict]:
    """Hybrid-search each query independently, then RRF-fuse to final_top_k chunks."""
    ranked_lists = []
    for query in queries or []:
        question = (query or "").strip() if isinstance(query, str) else ""
        if not question:
            continue
        try:
            ranked_lists.append(search_hybrid(question))
        except Exception:
            ranked_lists.append([])
    return fuse_query_lists(ranked_lists, rrf_k=RRF_K, final_top_k=final_top_k)
