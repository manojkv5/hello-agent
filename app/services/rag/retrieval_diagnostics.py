"""Structured ranking diagnostics. Does not change retrieval order or counts."""

from __future__ import annotations

import logging

from app.observability.chat_metrics import current

logger = logging.getLogger(__name__)

DASH = "-" * 60
WATCH_CHUNK_INDEX = 7


def _emit(lines: list[str]) -> None:
    text = "\n".join(lines)
    logger.info(text)
    if current() is not None:
        print(text, flush=True)


def _fmt_score(value) -> str:
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return "n/a"


def _rank_of(items: list[dict] | None, chunk_index) -> tuple[int | None, dict | None]:
    for rank, item in enumerate(items or [], start=1):
        if isinstance(item, dict) and item.get("chunk_index") == chunk_index:
            return rank, item
    return None, None


def _row(rank: int, item: dict, score_key: str) -> str:
    return (
        f"rank={rank} source={item.get('source')} "
        f"chunk_index={item.get('chunk_index')} "
        f"{score_key}={_fmt_score(item.get(score_key))}"
    )


def log_rrf_candidates(candidates: list[dict] | None) -> None:
    items = list(candidates or [])
    lines = ["", "RRF CANDIDATES (pre-rerank)", DASH]
    lines.append(f"count: {len(items)}")
    for rank, item in enumerate(items, start=1):
        lines.append(_row(rank, item, "rrf_score"))
    rank, item = _rank_of(items, WATCH_CHUNK_INDEX)
    if rank is None:
        lines.append(
            f"watch chunk_index={WATCH_CHUNK_INDEX}: absent "
            "(excluded during RRF candidate selection)"
        )
    else:
        lines.append(
            f"watch chunk_index={WATCH_CHUNK_INDEX}: present "
            f"rrf_rank={rank} rrf_score={_fmt_score(item.get('rrf_score'))}"
        )
    _emit(lines)


def log_cross_encoder_scores(scored: list[dict] | None) -> None:
    items = list(scored or [])
    lines = ["", "CROSS-ENCODER SCORES (all scored candidates)", DASH]
    lines.append(f"count: {len(items)}")
    for rank, item in enumerate(items, start=1):
        lines.append(_row(rank, item, "reranker_score"))
    rank, item = _rank_of(items, WATCH_CHUNK_INDEX)
    if rank is None:
        lines.append(
            f"watch chunk_index={WATCH_CHUNK_INDEX}: not scored "
            "(missing from RRF candidates or empty content)"
        )
    else:
        lines.append(
            f"watch chunk_index={WATCH_CHUNK_INDEX}: present "
            f"ce_rank={rank} ce_score={_fmt_score(item.get('reranker_score'))}"
        )
    _emit(lines)


def log_final_chunks(selected: list[dict] | None) -> None:
    items = list(selected or [])
    lines = ["", "FINAL CHUNKS", DASH]
    lines.append(f"count: {len(items)}")
    for rank, item in enumerate(items, start=1):
        score_key = "reranker_score" if "reranker_score" in item else "rrf_score"
        lines.append(_row(rank, item, score_key))
    rank, _item = _rank_of(items, WATCH_CHUNK_INDEX)
    if rank is None:
        lines.append(f"watch chunk_index={WATCH_CHUNK_INDEX}: not in final five")
    else:
        lines.append(
            f"watch chunk_index={WATCH_CHUNK_INDEX}: selected final_rank={rank}"
        )
    _emit(lines)


def log_watch_chunk_outcome(
    *,
    rrf_candidates: list[dict] | None,
    ce_scored: list[dict] | None = None,
    final_chunks: list[dict] | None = None,
    reranked: bool = False,
) -> None:
    """One-line verdict for whether chunk 7 dropped at RRF or Cross-Encoder."""
    rrf_rank, _rrf_item = _rank_of(rrf_candidates, WATCH_CHUNK_INDEX)
    ce_rank, _ce_item = _rank_of(ce_scored, WATCH_CHUNK_INDEX)
    final_rank, _final_item = _rank_of(final_chunks, WATCH_CHUNK_INDEX)
    if rrf_rank is None:
        verdict = (
            f"watch chunk_index={WATCH_CHUNK_INDEX}: "
            "EXCLUDED during RRF candidate selection "
            "(not in the fused RRF candidate list passed to rerank)"
        )
    elif final_rank is not None:
        verdict = (
            f"watch chunk_index={WATCH_CHUNK_INDEX}: "
            f"SELECTED final_rank={final_rank} rrf_rank={rrf_rank}"
            + (f" ce_rank={ce_rank}" if ce_rank is not None else "")
        )
    elif reranked and ce_rank is not None:
        verdict = (
            f"watch chunk_index={WATCH_CHUNK_INDEX}: "
            "DROPPED by Cross-Encoder "
            f"(in RRF candidates rrf_rank={rrf_rank}, "
            f"ce_rank={ce_rank}, outside final five)"
        )
    elif reranked:
        verdict = (
            f"watch chunk_index={WATCH_CHUNK_INDEX}: "
            "in RRF candidates "
            f"rrf_rank={rrf_rank} but not scored by Cross-Encoder"
        )
    else:
        verdict = (
            f"watch chunk_index={WATCH_CHUNK_INDEX}: "
            "in RRF candidates "
            f"rrf_rank={rrf_rank} but outside the truncated final list"
        )
    _emit(["", "WATCH CHUNK", DASH, verdict])
