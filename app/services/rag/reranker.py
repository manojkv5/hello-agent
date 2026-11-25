"""Cross-encoder reranking of hybrid RRF candidates."""

from __future__ import annotations

import logging
import os
import threading
import time

from app.observability.chat_metrics import elapsed_ms, log_metric
from app.services.rag.retrieval_diagnostics import (
    log_cross_encoder_scores,
    log_final_chunks,
    log_watch_chunk_outcome,
)

logger = logging.getLogger(__name__)

_last_scored_chunks: list[dict] = []

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K = 5

_model = None
_model_lock = threading.Lock()


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_enabled() -> bool:
    return _env_flag("RERANKER_ENABLED", False)


def get_cross_encoder():
    """Load the MiniLM cross-encoder once and reuse it for later calls."""
    global _model
    if _model is not None:
        return _model
    from sentence_transformers import CrossEncoder

    with _model_lock:
        if _model is None:
            loaded = CrossEncoder(MODEL_NAME)
            _model = loaded
            logger.info("loaded cross-encoder model=%s", MODEL_NAME)
    return _model


def reset_cross_encoder() -> None:
    """Drop the cached model. Tests use this; production does not."""
    global _model
    with _model_lock:
        _model = None


def _normalize_top_k(top_k, default: int = DEFAULT_TOP_K) -> int:
    if top_k is None:
        return default
    try:
        value = int(top_k)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _has_content(item: dict) -> bool:
    content = item.get("content") if isinstance(item, dict) else None
    return isinstance(content, str) and bool(content.strip())


def _as_score_list(raw_scores) -> list:
    if raw_scores is None:
        return []
    if hasattr(raw_scores, "tolist"):
        converted = raw_scores.tolist()
        if isinstance(converted, list):
            return converted
        return [converted]
    if isinstance(raw_scores, (list, tuple)):
        return list(raw_scores)
    return [raw_scores]


def scored_candidates() -> list[dict]:
    """Most recent fully scored Cross-Encoder list (not truncated to top_k)."""
    return [dict(item) for item in _last_scored_chunks]


def _set_scored(items: list[dict] | None) -> None:
    global _last_scored_chunks
    _last_scored_chunks = [dict(item) for item in items or []]


def rerank_chunks(query: str, chunks: list[dict], top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Score query-chunk pairs and return the top_k chunks by reranker_score."""
    candidates = list(chunks or [])
    limit = _normalize_top_k(top_k)
    question = (query or "").strip() if isinstance(query, str) else ""
    started = time.perf_counter()
    if not candidates:
        _set_scored([])
        log_cross_encoder_scores([])
        log_final_chunks([])
        log_watch_chunk_outcome(
            rrf_candidates=[],
            ce_scored=[],
            final_chunks=[],
            reranked=True,
        )
        log_metric(
            "cross_encoder",
            log=logger,
            enabled=True,
            candidates_in=0,
            candidates_out=0,
            model=MODEL_NAME,
            latency_ms=elapsed_ms(started),
        )
        return []
    if not question:
        ranked = candidates[:limit]
        _set_scored(candidates)
        logger.warning("cross-encoder rerank skipped empty query; returning RRF order")
        log_final_chunks(ranked)
        log_watch_chunk_outcome(
            rrf_candidates=candidates,
            final_chunks=ranked,
            reranked=False,
        )
        log_metric(
            "cross_encoder",
            log=logger,
            enabled=True,
            candidates_in=len(candidates),
            candidates_out=len(ranked),
            model=MODEL_NAME,
            latency_ms=elapsed_ms(started),
        )
        return ranked

    valid = [item for item in candidates if _has_content(item)]
    if not valid:
        _set_scored([])
        log_cross_encoder_scores([])
        log_final_chunks([])
        log_watch_chunk_outcome(
            rrf_candidates=candidates,
            ce_scored=[],
            final_chunks=[],
            reranked=True,
        )
        log_metric(
            "cross_encoder",
            log=logger,
            enabled=True,
            candidates_in=len(candidates),
            candidates_out=0,
            model=MODEL_NAME,
            latency_ms=elapsed_ms(started),
        )
        return []

    model = get_cross_encoder()
    pairs = [(question, item.get("content") or "") for item in valid]
    raw_scores = model.predict(pairs)
    scores = _as_score_list(raw_scores)
    if len(scores) != len(valid):
        raise ValueError(
            f"cross-encoder score count {len(scores)} does not match "
            f"candidate count {len(valid)}"
        )
    scored = []
    for item, score in zip(valid, scores):
        record = dict(item)
        try:
            record["reranker_score"] = float(score)
        except (TypeError, ValueError):
            record["reranker_score"] = 0.0
        scored.append(record)
    scored.sort(
        key=lambda item: (
            -item["reranker_score"],
            item.get("source") or "",
            item["chunk_index"] if item.get("chunk_index") is not None else -1,
        )
    )
    ranked = scored[:limit]
    _set_scored(scored)
    log_cross_encoder_scores(scored)
    log_final_chunks(ranked)
    log_watch_chunk_outcome(
        rrf_candidates=candidates,
        ce_scored=scored,
        final_chunks=ranked,
        reranked=True,
    )
    log_metric(
        "cross_encoder",
        log=logger,
        enabled=True,
        candidates_in=len(candidates),
        candidates_out=len(ranked),
        model=MODEL_NAME,
        latency_ms=elapsed_ms(started),
    )
    return ranked
