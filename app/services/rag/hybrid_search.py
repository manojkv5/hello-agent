"""Hybrid retrieval: vector search + keyword search fused with RRF."""

from app.services.rag.keyword_search import search_keyword_chunks
from app.services.rag.rag_repository import MAX_TOP_K, RagRepositoryError
from app.services.rag.vector_search import search_vector_chunks

RRF_K = 60
DEFAULT_VECTOR_TOP_K = 10
DEFAULT_KEYWORD_TOP_K = 10
DEFAULT_FINAL_TOP_K = 5


def _normalize_top_k(value, default: int, name: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise RagRepositoryError(f"{name} must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RagRepositoryError(f"{name} must be a positive integer.") from exc
    if parsed < 1:
        raise RagRepositoryError(f"{name} must be a positive integer.")
    return min(parsed, MAX_TOP_K)


def _chunk_key(item: dict) -> tuple:
    return (item.get("source"), item.get("chunk_index"))


def _base_record(item: dict) -> dict:
    return {
        "source": item.get("source"),
        "chunk_index": item.get("chunk_index"),
        "content": item.get("content"),
        "metadata": item.get("metadata") or {},
        "vector_rank": None,
        "keyword_rank_position": None,
        "rrf_score": 0.0,
    }


def combine_rrf(
    vector_hits: list[dict],
    keyword_hits: list[dict],
    rrf_k: int = RRF_K,
) -> list[dict]:
    """Fuse two ranked lists with Reciprocal Rank Fusion. Rank positions start at 1."""
    scores: dict[tuple, float] = {}
    records: dict[tuple, dict] = {}

    for rank, item in enumerate(vector_hits or [], start=1):
        key = _chunk_key(item)
        if key[0] is None or key[1] is None:
            continue
        record = records.setdefault(key, _base_record(item))
        record["vector_rank"] = rank
        if not record.get("content"):
            record["content"] = item.get("content")
            record["metadata"] = item.get("metadata") or {}
        scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

    for rank, item in enumerate(keyword_hits or [], start=1):
        key = _chunk_key(item)
        if key[0] is None or key[1] is None:
            continue
        record = records.setdefault(key, _base_record(item))
        record["keyword_rank_position"] = rank
        if not record.get("content"):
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
    return combined


def search_hybrid(
    query: str,
    vector_top_k: int = DEFAULT_VECTOR_TOP_K,
    keyword_top_k: int = DEFAULT_KEYWORD_TOP_K,
    final_top_k: int = DEFAULT_FINAL_TOP_K,
    rrf_k: int = RRF_K,
) -> list[dict]:
    """Run vector and keyword retrieval, then return RRF-fused final_top_k chunks."""
    question = (query or "").strip() if isinstance(query, str) else ""
    if not question:
        raise RagRepositoryError("Search query must be a non-empty string.")
    vector_limit = _normalize_top_k(vector_top_k, DEFAULT_VECTOR_TOP_K, "vector_top_k")
    keyword_limit = _normalize_top_k(
        keyword_top_k, DEFAULT_KEYWORD_TOP_K, "keyword_top_k"
    )
    final_limit = _normalize_top_k(final_top_k, DEFAULT_FINAL_TOP_K, "final_top_k")

    try:
        vector_hits = search_vector_chunks(question, top_k=vector_limit)
    except Exception:
        vector_hits = []
    try:
        keyword_hits = search_keyword_chunks(question, top_k=keyword_limit)
    except Exception:
        keyword_hits = []

    combined = combine_rrf(vector_hits, keyword_hits, rrf_k=rrf_k)
    return combined[:final_limit]
