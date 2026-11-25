"""In-process retrieval pack: RRF candidates and Cross-Encoder ranks for recovery."""

from __future__ import annotations

_CHUNK_FIELDS = (
    "source",
    "chunk_index",
    "content",
    "metadata",
    "similarity",
    "distance",
    "rrf_score",
    "reranker_score",
    "vector_rank",
    "keyword_rank_position",
)

_pack: dict | None = None


def serialize_chunk(item: dict | None) -> dict:
    raw = item if isinstance(item, dict) else {}
    payload = {}
    for key in _CHUNK_FIELDS:
        if key in raw:
            payload[key] = raw[key]
    payload.setdefault("source", raw.get("source"))
    payload.setdefault("chunk_index", raw.get("chunk_index"))
    payload.setdefault("content", raw.get("content") or "")
    payload.setdefault("metadata", raw.get("metadata") or {})
    return payload


def serialize_chunks(items: list | None) -> list[dict]:
    return [serialize_chunk(item) for item in items or [] if isinstance(item, dict)]


def clear_pack() -> None:
    global _pack
    _pack = None


def store_pack(pack: dict | None) -> None:
    global _pack
    _pack = dict(pack or {})


def take_pack() -> dict:
    global _pack
    pack = dict(_pack or {})
    _pack = None
    return pack
