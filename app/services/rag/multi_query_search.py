"""Run hybrid search for several queries and fuse the ranked lists with RRF."""

import logging
import time

from app.observability.chat_metrics import (
    elapsed_ms,
    log_hybrid_metrics,
    log_metric,
    record_rrf_merge,
)
from app.services.rag.hybrid_search import (
    DEFAULT_FINAL_TOP_K,
    DEFAULT_RRF_CANDIDATE_K,
    RRF_K,
    search_hybrid,
)
from app.services.rag.reranker import is_enabled as is_reranker_enabled
from app.services.rag.reranker import rerank_chunks, scored_candidates
from app.services.rag.retrieval_pack import serialize_chunks, store_pack
from app.services.rag.retrieval_diagnostics import (
    log_final_chunks,
    log_rrf_candidates,
    log_watch_chunk_outcome,
)

logger = logging.getLogger(__name__)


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


def _remember_pack(rrf_candidates: list, ranked: list, final: list) -> None:
    store_pack(
        {
            "rrf_candidates": serialize_chunks(rrf_candidates),
            "cross_encoder_ranked": serialize_chunks(ranked),
            "final_chunks": serialize_chunks(final),
        }
    )


def search_multi_query(
    queries: list[str],
    final_top_k: int = DEFAULT_FINAL_TOP_K,
    rerank_query: str | None = None,
) -> list[dict]:
    """Hybrid-search each query independently, then RRF-fuse to final_top_k chunks."""
    reranker_on = is_reranker_enabled()
    candidate_k = DEFAULT_RRF_CANDIDATE_K if reranker_on else final_top_k
    ranked_lists = []
    for query in queries or []:
        question = (query or "").strip() if isinstance(query, str) else ""
        if not question:
            continue
        try:
            ranked_lists.append(
                search_hybrid(
                    question,
                    final_top_k=candidate_k,
                    apply_rerank=False,
                )
            )
        except Exception:
            ranked_lists.append([])
    fuse_started = time.perf_counter()
    fused = fuse_query_lists(ranked_lists, rrf_k=RRF_K, final_top_k=candidate_k)
    record_rrf_merge(len(fused), elapsed_ms(fuse_started))
    log_hybrid_metrics()
    log_rrf_candidates(fused)
    if not reranker_on:
        final = fused[:final_top_k]
        log_metric(
            "cross_encoder",
            log=logger,
            enabled=False,
            candidates_in=len(fused),
            candidates_out=len(final),
            model=None,
            latency_ms=0.0,
        )
        log_final_chunks(final)
        log_watch_chunk_outcome(
            rrf_candidates=fused,
            final_chunks=final,
            reranked=False,
        )
        _remember_pack(fused, fused, final)
        return final
    original = (rerank_query or "").strip() if isinstance(rerank_query, str) else ""
    if not original:
        for query in queries or []:
            text = (query or "").strip() if isinstance(query, str) else ""
            if text:
                original = text
                break
    try:
        final = rerank_chunks(original, fused, top_k=final_top_k)
        ranked = scored_candidates() or final
        _remember_pack(fused, ranked, final)
        return final
    except Exception:
        logger.exception(
            "cross-encoder rerank failed; falling back to RRF ranking candidates=%s",
            len(fused),
        )
        final = fused[:final_top_k]
        log_final_chunks(final)
        log_watch_chunk_outcome(
            rrf_candidates=fused,
            final_chunks=final,
            reranked=False,
        )
        _remember_pack(fused, fused, final)
        return final
