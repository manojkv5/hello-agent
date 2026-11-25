"""Atomic Valkey counters for semantic-cache performance. Fail-open always."""

from __future__ import annotations

import logging
import os

from app.cache.valkey_client import get_client

logger = logging.getLogger(__name__)

METRICS_PREFIX = "hello-agent:semantic-cache:metrics"
LOOKUPS_KEY = f"{METRICS_PREFIX}:lookups"
HITS_KEY = f"{METRICS_PREFIX}:hits"
MISSES_KEY = f"{METRICS_PREFIX}:misses"
RAG_AVOIDED_KEY = f"{METRICS_PREFIX}:rag_calls_avoided"
ANSWER_LLM_AVOIDED_KEY = f"{METRICS_PREFIX}:answer_llm_calls_avoided"
DEFAULT_LOG_EVERY = 10


def metrics_log_every() -> int:
    raw = os.getenv("SEMANTIC_CACHE_METRICS_LOG_EVERY", str(DEFAULT_LOG_EVERY))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_LOG_EVERY
    return max(1, value)


def _incr(client, key: str) -> int | None:
    try:
        return int(client.incr(key))
    except Exception as exc:
        logger.warning(
            "semantic cache metrics incr failed (%s) key=%s",
            exc.__class__.__name__,
            key,
        )
        return None


def _read_int(client, key: str) -> int:
    try:
        raw = client.get(key)
        if raw is None:
            return 0
        return int(raw)
    except Exception:
        return 0


def read_metrics(client=None) -> dict[str, int]:
    """Snapshot of durable counters. Zeros if Valkey is unavailable."""
    if client is None:
        client = get_client()
    if client is None:
        return {
            "lookups": 0,
            "hits": 0,
            "misses": 0,
            "rag_calls_avoided": 0,
            "answer_llm_calls_avoided": 0,
        }
    return {
        "lookups": _read_int(client, LOOKUPS_KEY),
        "hits": _read_int(client, HITS_KEY),
        "misses": _read_int(client, MISSES_KEY),
        "rag_calls_avoided": _read_int(client, RAG_AVOIDED_KEY),
        "answer_llm_calls_avoided": _read_int(client, ANSWER_LLM_AVOIDED_KEY),
    }


def hit_rate_percent(lookups: int, hits: int) -> float:
    if lookups <= 0:
        return 0.0
    return 100.0 * hits / lookups


def log_metrics_summary(client=None) -> None:
    stats = read_metrics(client)
    logger.info(
        "semantic cache metrics lookups=%s hits=%s misses=%s hit_rate=%.1f%% "
        "rag_calls_avoided=%s answer_llm_calls_avoided=%s",
        stats["lookups"],
        stats["hits"],
        stats["misses"],
        hit_rate_percent(stats["lookups"], stats["hits"]),
        stats["rag_calls_avoided"],
        stats["answer_llm_calls_avoided"],
    )


def record_lookup(
    client,
    *,
    hit: bool,
    similarity: float | None = None,
    entry_hit_count: str | int | None = None,
) -> None:
    """Count one completed cache lookup. Never raises."""
    if client is None:
        return
    try:
        lookups = _incr(client, LOOKUPS_KEY)
        if hit:
            _incr(client, HITS_KEY)
        else:
            _incr(client, MISSES_KEY)
        if lookups is not None and lookups % metrics_log_every() == 0:
            log_metrics_summary(client)
    except Exception as exc:
        logger.warning(
            "semantic cache metrics record_lookup failed (%s)",
            exc.__class__.__name__,
        )


def record_avoided_generation(client=None) -> None:
    """Count one skipped RAG retrieval and one skipped answer-generation LLM call."""
    if client is None:
        client = get_client()
    if client is None:
        return
    try:
        _incr(client, RAG_AVOIDED_KEY)
        _incr(client, ANSWER_LLM_AVOIDED_KEY)
    except Exception as exc:
        logger.warning(
            "semantic cache metrics avoided-generation failed (%s)",
            exc.__class__.__name__,
        )
