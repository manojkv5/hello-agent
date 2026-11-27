"""Cosine-similarity RAG response cache using SCAN (no Valkey Search)."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import time
import uuid
from typing import Any

from app.cache.metrics import record_lookup
from app.observability.chat_metrics import elapsed_ms, log_metric
from app.cache.valkey_client import get_client, reset_client
from app.services.rag.embedding_service import (
    EMBEDDING_DIMENSIONS,
    MODEL_NAME,
    embed_query,
    last_model_load_ms,
)

logger = logging.getLogger(__name__)

DEFAULT_KNOWLEDGE_BASE = "local-pgvector"
DEFAULT_SIMILARITY_THRESHOLD = 0.88
DEFAULT_TTL_SECONDS = 86400
KEY_PREFIX = "hello-agent:semantic-cache"
HITS_SUFFIX = ":hits"
SCAN_COUNT = 100
QUESTION_LOG_CHARS = 80

_SAFE_TOKEN = re.compile(r"[^a-zA-Z0-9_-]+")


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_enabled() -> bool:
    return _env_flag("SEMANTIC_CACHE_ENABLED", True)


def similarity_threshold() -> float:
    raw = os.getenv("SEMANTIC_CACHE_SIMILARITY_THRESHOLD", str(DEFAULT_SIMILARITY_THRESHOLD))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SIMILARITY_THRESHOLD
    if not 0.0 <= value <= 1.0:
        return DEFAULT_SIMILARITY_THRESHOLD
    return value


def ttl_seconds() -> int:
    raw = os.getenv("SEMANTIC_CACHE_TTL_SECONDS", str(DEFAULT_TTL_SECONDS))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_TTL_SECONDS
    return max(1, value)


def knowledge_base_id() -> str:
    raw = os.getenv("SEMANTIC_CACHE_KNOWLEDGE_BASE", DEFAULT_KNOWLEDGE_BASE).strip()
    return _token(raw or DEFAULT_KNOWLEDGE_BASE)


def embedding_model_name() -> str:
    return os.getenv("SEMANTIC_CACHE_EMBEDDING_MODEL", MODEL_NAME).strip() or MODEL_NAME


def embedding_dimensions() -> int:
    raw = os.getenv("SEMANTIC_CACHE_EMBEDDING_DIMENSIONS")
    if raw is None or not raw.strip():
        return EMBEDDING_DIMENSIONS
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return EMBEDDING_DIMENSIONS
    return value if value > 0 else EMBEDDING_DIMENSIONS


def _token(value: str) -> str:
    cleaned = _SAFE_TOKEN.sub("-", (value or "").strip())
    return cleaned or "unknown"


def _preview(question: str) -> str:
    text = " ".join((question or "").split())
    if len(text) <= QUESTION_LOG_CHARS:
        return text
    return text[: QUESTION_LOG_CHARS - 1] + "…"


def _cache_scope(knowledge_base: str | None = None) -> str:
    kb = _token(knowledge_base or knowledge_base_id())
    return f"{KEY_PREFIX}:{kb}"


def _entry_key(scope: str) -> str:
    return f"{scope}:{uuid.uuid4().hex}"


def _hits_key(entry_key: str) -> str:
    return f"{entry_key}{HITS_SUFFIX}"


def _initialize_hit_count(client, entry_key: str) -> None:
    try:
        client.set(_hits_key(entry_key), 0)
    except Exception as exc:
        logger.warning(
            "semantic cache hit_count init failed (%s) key=%s",
            exc.__class__.__name__,
            entry_key,
        )


def _increment_hit_count(client, entry_key: str) -> None:
    try:
        client.incr(_hits_key(entry_key))
    except Exception as exc:
        logger.warning(
            "semantic cache hit_count increment failed (%s) key=%s",
            exc.__class__.__name__,
            entry_key,
        )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Cosine similarity; MiniLM embeddings are L2-normalized, so this is a dot product."""
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        joined = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in value
        )
        cleaned = joined.strip()
        return cleaned or None
    cleaned = str(value).strip()
    return cleaned or None


def _normalize_chunk(chunk: Any) -> dict | None:
    if not isinstance(chunk, dict):
        return None
    source = _text(chunk.get("source"))
    content = _text(chunk.get("content"))
    if not source or not content:
        return None
    normalized = {
        "source": source,
        "chunk_index": chunk.get("chunk_index"),
        "content": content,
        "metadata": chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {},
    }
    if "similarity" in chunk:
        normalized["similarity"] = chunk.get("similarity")
    if "distance" in chunk:
        normalized["distance"] = chunk.get("distance")
    return normalized


def _normalize_rag_response(response: Any, question: str) -> dict | None:
    """Require a successful RAG payload with at least one cited chunk."""
    if not isinstance(response, dict):
        return None
    if response.get("success") is not True:
        return None
    if response.get("error_code"):
        return None
    chunks = response.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        return None
    normalized_chunks = []
    for chunk in chunks:
        item = _normalize_chunk(chunk)
        if item is None:
            return None
        normalized_chunks.append(item)
    query = _text(response.get("query")) or question
    payload = {
        "success": True,
        "query": query,
        "rewritten_query": _text(response.get("rewritten_query")) or query,
        "search_queries": [
            text
            for item in (response.get("search_queries") or [])
            if (text := _text(item))
        ]
        or [query],
        "chunk_count": len(normalized_chunks),
        "chunks": normalized_chunks,
    }
    message = _text(response.get("message"))
    if message:
        payload["message"] = message
    answer = _text(response.get("answer"))
    if "answer" in response:
        if answer is None:
            return None
        payload["answer"] = answer
    metadata = response.get("metadata")
    if isinstance(metadata, dict) and metadata:
        payload["metadata"] = copy.deepcopy(metadata)
    return payload


def _embeddings_compatible(entry: dict) -> bool:
    model = entry.get("embedding_model")
    dimensions = entry.get("embedding_dimensions")
    vector = entry.get("embedding") or []
    if model != embedding_model_name():
        return False
    if dimensions != embedding_dimensions():
        return False
    if len(vector) != embedding_dimensions():
        return False
    return True


def _load_entry(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    embedding = payload.get("embedding")
    if not isinstance(embedding, list) or not embedding:
        return None
    try:
        vector = [float(value) for value in embedding]
    except (TypeError, ValueError):
        return None
    question = _text(payload.get("question"))
    response = _normalize_rag_response(payload.get("response"), question or "")
    if not question or response is None:
        return None
    return {
        "question": question,
        "embedding": vector,
        "embedding_model": payload.get("embedding_model"),
        "embedding_dimensions": payload.get("embedding_dimensions"),
        "response": response,
    }


def _scan_entries(client, scope: str) -> list[tuple[str, dict]]:
    pattern = f"{scope}:*"
    found: list[tuple[str, dict]] = []
    for key in client.scan_iter(match=pattern, count=SCAN_COUNT):
        if str(key).endswith(HITS_SUFFIX):
            continue
        try:
            raw = client.get(key)
        except Exception:
            continue
        entry = _load_entry(raw)
        if entry is not None:
            found.append((key, entry))
    return found


def get_cached_response(
    question: str,
    *,
    knowledge_base: str | None = None,
    threshold: float | None = None,
) -> dict | None:
    """Return a cached RAG payload when cosine similarity exceeds the threshold."""
    text = (question or "").strip()
    started = time.perf_counter()
    connection_ms = 0.0
    embedding_ms = 0.0
    scan_ms = 0.0
    similarity_ms = 0.0
    result_ms = 0.0
    model_load_ms = None
    entries_scanned = 0

    def _log_cache(*, status: str, similarity=None, skipped: bool, hit_count=None) -> None:
        fields = {
            "status": status,
            "similarity": similarity,
            "lookup_ms": elapsed_ms(started),
            "connection_ms": connection_ms,
            "embedding_ms": embedding_ms,
            "embedding_model_load_ms": model_load_ms,
            "scan_ms": scan_ms,
            "similarity_ms": similarity_ms,
            "result_ms": result_ms,
            "entries_scanned": entries_scanned,
            "skipped_retrieval": skipped,
            "skipped_llm_generation": skipped,
        }
        if hit_count is not None:
            fields["hit_count"] = hit_count
        log_metric("cache", log=logger, **fields)

    if not is_enabled():
        _log_cache(status="BYPASS", skipped=False)
        return None
    if not text:
        _log_cache(status="BYPASS", skipped=False)
        return None
    connect_started = time.perf_counter()
    client = get_client()
    connection_ms = elapsed_ms(connect_started)
    if client is None:
        _log_cache(status="BYPASS", skipped=False)
        return None
    try:
        embed_started = time.perf_counter()
        query_embedding = embed_query(text)
        embedding_ms = elapsed_ms(embed_started)
        model_load_ms = last_model_load_ms()
        scan_started = time.perf_counter()
        entries = _scan_entries(client, _cache_scope(knowledge_base))
        scan_ms = elapsed_ms(scan_started)
        entries_scanned = len(entries)
    except Exception as exc:
        logger.warning(
            "semantic cache bypass (lookup error=%s)",
            exc.__class__.__name__,
        )
        _log_cache(status="BYPASS", skipped=False)
        reset_client()
        return None

    cutoff = similarity_threshold() if threshold is None else threshold
    comparable = 0
    skipped_incompatible = 0
    best_score = -1.0
    best_key = None
    best_response = None
    similarity_started = time.perf_counter()
    for key, entry in entries:
        if not _embeddings_compatible(entry):
            skipped_incompatible += 1
            continue
        comparable += 1
        score = cosine_similarity(query_embedding, entry["embedding"])
        if score > best_score:
            best_score = score
            best_key = key
            best_response = entry["response"]
    similarity_ms = elapsed_ms(similarity_started)
    result_started = time.perf_counter()

    if skipped_incompatible:
        logger.info(
            "semantic cache bypassed %s incompatible embedding entries question=%r",
            skipped_incompatible,
            _preview(text),
        )
    if best_response is None:
        result_ms = elapsed_ms(result_started)
        _log_cache(status="MISS", similarity=None, skipped=False)
        record_lookup(client, hit=False)
        return None
    if best_score < cutoff:
        result_ms = elapsed_ms(result_started)
        _log_cache(status="MISS", similarity=best_score, skipped=False)
        record_lookup(client, hit=False, similarity=best_score)
        return None
    hit_count_label = "unknown"
    if best_key:
        _increment_hit_count(client, best_key)
        try:
            raw = client.get(_hits_key(best_key))
            if raw is not None:
                hit_count_label = str(int(raw))
        except Exception:
            hit_count_label = "unknown"
    result_ms = elapsed_ms(result_started)
    _log_cache(
        status="HIT",
        similarity=best_score,
        skipped=True,
        hit_count=hit_count_label,
    )
    record_lookup(
        client,
        hit=True,
        similarity=best_score,
        entry_hit_count=hit_count_label,
    )
    return copy.deepcopy(best_response)


def _best_compatible_key(
    query_embedding: list[float],
    entries: list[tuple[str, dict]],
    cutoff: float,
) -> tuple[str | None, float, int]:
    """Return the SCAN key of the closest compatible entry at or above the threshold."""
    best_key = None
    best_score = -1.0
    skipped_incompatible = 0
    for key, entry in entries:
        if not _embeddings_compatible(entry):
            skipped_incompatible += 1
            continue
        score = cosine_similarity(query_embedding, entry["embedding"])
        if score > best_score:
            best_score = score
            best_key = key
    if best_key is None or best_score < cutoff:
        return None, best_score, skipped_incompatible
    return best_key, best_score, skipped_incompatible


def store_cached_response(
    question: str,
    response: Any,
    *,
    knowledge_base: str | None = None,
) -> bool:
    """Persist a complete successful RAG payload. Never stores failed or empty replies."""
    text = (question or "").strip()
    if not is_enabled():
        logger.info("semantic cache store bypass (disabled) question=%r", _preview(text))
        return False
    payload = _normalize_rag_response(response, text)
    if not text or payload is None:
        logger.info(
            "semantic cache store bypass (incomplete or failed response) question=%r",
            _preview(text),
        )
        return False
    client = get_client()
    if client is None:
        logger.info("semantic cache store bypass (valkey unavailable) question=%r", _preview(text))
        return False
    try:
        embedding = embed_query(text)
        scope = _cache_scope(knowledge_base)
        entries = _scan_entries(client, scope)
        cutoff = similarity_threshold()
        existing_key, best_score, skipped_incompatible = _best_compatible_key(
            embedding, entries, cutoff
        )
        if skipped_incompatible:
            logger.info(
                "semantic cache store skipped %s incompatible embedding entries question=%r",
                skipped_incompatible,
                _preview(text),
            )
        if existing_key:
            logger.info(
                "semantic cache store reused existing entry similarity=%.4f "
                "threshold=%.4f question=%r (not updated)",
                best_score,
                cutoff,
                _preview(text),
            )
            return True
        key = _entry_key(scope)
        client.set(
            key,
            json.dumps(
                {
                    "question": text,
                    "embedding": embedding,
                    "embedding_model": embedding_model_name(),
                    "embedding_dimensions": embedding_dimensions(),
                    "response": payload,
                }
            ),
            ex=ttl_seconds(),
        )
        _initialize_hit_count(client, key)
    except Exception as exc:
        logger.warning(
            "semantic cache store bypass (error=%s) question=%r",
            exc.__class__.__name__,
            _preview(text),
        )
        reset_client()
        return False
    logger.info(
        "semantic cache store created new Valkey entry chunks=%s question=%r",
        payload["chunk_count"],
        _preview(text),
    )
    return True
