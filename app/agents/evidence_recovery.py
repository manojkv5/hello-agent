"""Select additional already-retrieved chunks without running search again."""

from __future__ import annotations

import json
import logging
import time

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END

from app.agents.answer_judge import SAFE_FALLBACK, evidence_chunk_indices
from app.agents.document_question import last_user_question
from app.agents.document_retrieval import public_kb_payload
from app.observability.chat_metrics import elapsed_ms, log_metric, record_answer_quality
from app.services.rag.retrieval_diagnostics import WATCH_CHUNK_INDEX
from app.services.rag.retrieval_pack import serialize_chunk, serialize_chunks

logger = logging.getLogger(__name__)

RECOVERY_TOOL_CALL_ID = "recovery-search-knowledge-base"
# Next unused Cross-Encoder ranks after the initial top 5. 8 reaches rank 11
# (chunk 7 in the observed home-liability run) without sending all 20.
RECOVERY_LIMIT = 8


def chunk_key(item: dict | None) -> tuple:
    raw = item if isinstance(item, dict) else {}
    return (raw.get("source"), raw.get("chunk_index"))


def select_additional_chunks(
    ranked: list | None,
    already_used: list | None,
    limit: int = RECOVERY_LIMIT,
) -> list[dict]:
    """Take the next unused Cross-Encoder (or RRF) ranks, preserving order."""
    extra, _ranks = select_additional_chunks_with_ranks(ranked, already_used, limit)
    return extra


def select_additional_chunks_with_ranks(
    ranked: list | None,
    already_used: list | None,
    limit: int = RECOVERY_LIMIT,
) -> tuple[list[dict], list[int]]:
    used = {chunk_key(item) for item in already_used or [] if isinstance(item, dict)}
    extra = []
    ranks = []
    for rank, item in enumerate(ranked or [], start=1):
        if not isinstance(item, dict):
            continue
        if chunk_key(item) in used:
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        extra.append(serialize_chunk(item))
        ranks.append(rank)
        if len(extra) >= max(1, int(limit)):
            break
    return extra, ranks


def count_unused_candidates(
    ranked: list | None,
    already_used: list | None,
) -> int:
    extra, _ranks = select_additional_chunks_with_ranks(
        ranked, already_used, limit=max(len(ranked or []), 1)
    )
    return len(extra)


def recovery_observability(
    ranked: list | None,
    already_used: list | None,
    extra: list | None,
    ranks: list | None,
    *,
    limit: int = RECOVERY_LIMIT,
    watch_index: int = WATCH_CHUNK_INDEX,
) -> dict:
    """Index-only recovery report. Does not include passage text."""
    original = evidence_chunk_indices(already_used)
    recovered = evidence_chunk_indices(extra)
    final = [*original, *recovered]
    used_keys = {chunk_key(item) for item in already_used or [] if isinstance(item, dict)}
    recovered_keys = {chunk_key(item) for item in extra or [] if isinstance(item, dict)}
    watch_rank = None
    watch_item = None
    for rank, item in enumerate(ranked or [], start=1):
        if isinstance(item, dict) and item.get("chunk_index") == watch_index:
            watch_rank = rank
            watch_item = item
            break
    if watch_rank is None:
        watch_status = "absent_from_ranked_candidates"
        watch_reason = f"chunk_index={watch_index} was not in the Cross-Encoder ranked list"
    elif chunk_key(watch_item) in used_keys:
        watch_status = "already_in_original_evidence"
        watch_reason = f"chunk_index={watch_index} was already in the original evidence"
    elif chunk_key(watch_item) in recovered_keys:
        watch_status = "recovered"
        watch_reason = f"chunk_index={watch_index} was added during recovery"
    else:
        unused_before = 0
        for rank, item in enumerate(ranked or [], start=1):
            if not isinstance(item, dict):
                continue
            if chunk_key(item) in used_keys:
                continue
            if rank >= watch_rank:
                break
            unused_before += 1
        unused_offset = unused_before + 1
        if unused_offset > int(limit):
            watch_status = "beyond_recovery_limit"
            watch_reason = (
                f"chunk_index={watch_index} ce_rank={watch_rank} was unused but "
                f"outside the recovery window (next {limit} unused Cross-Encoder "
                f"ranks after the original evidence; unused_offset={unused_offset})"
            )
        else:
            watch_status = "not_recovered"
            watch_reason = (
                f"chunk_index={watch_index} ce_rank={watch_rank} was not selected"
            )
    unused_remaining = count_unused_candidates(
        ranked, [*(already_used or []), *(extra or [])]
    )
    return {
        "original_chunk_indices": original,
        "recovered_chunk_indices": recovered,
        "final_evidence_chunk_indices": final,
        "recovery_candidate_ranks": list(ranks or []),
        "watch_chunk_index": watch_index,
        "watch_ce_rank": watch_rank,
        "watch_status": watch_status,
        "watch_reason": watch_reason,
        "unused_remaining": unused_remaining,
    }


def _latest_kb_payload(messages: list) -> dict:
    for message in reversed(messages or []):
        if getattr(message, "type", "") != "tool":
            continue
        if getattr(message, "name", "") != "search_knowledge_base":
            continue
        try:
            payload = json.loads(getattr(message, "content", "") or "")
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            return dict(payload)
    return {"success": True}


def route_after_recover(state: dict) -> str:
    if str(state.get("judge_decision") or "").upper() == "FAIL":
        return END
    return "document_answer"


def recover_evidence(state: dict) -> dict:
    started = time.perf_counter()
    ranked = state.get("cross_encoder_ranked") or state.get("rrf_candidates") or []
    used = state.get("evidence_chunks") or []
    extra, ranks = select_additional_chunks_with_ranks(
        ranked, used, limit=RECOVERY_LIMIT
    )
    observed = recovery_observability(ranked, used, extra, ranks)
    latency = elapsed_ms(started)
    if not extra:
        logger.info("evidence recovery skipped additional_chunks=0")
        print("evidence recovery additional_chunks=0 -> FAIL", flush=True)
        print(
            f"evidence recovery original_chunk_indices={observed['original_chunk_indices']} "
            f"recovered_chunk_indices=[] "
            f"final_evidence_chunk_indices={observed['original_chunk_indices']} "
            f"watch {observed['watch_reason']}",
            flush=True,
        )
        log_metric(
            "recovery",
            log=logger,
            additional_chunks=0,
            original_chunk_indices=observed["original_chunk_indices"],
            recovered_chunk_indices=[],
            final_evidence_chunk_indices=observed["original_chunk_indices"],
            recovery_candidate_ranks=[],
            watch_chunk_index=observed["watch_chunk_index"],
            watch_ce_rank=observed["watch_ce_rank"],
            watch_status=observed["watch_status"],
            watch_reason=observed["watch_reason"],
            retry_count=int(state.get("judge_retry_count") or 0),
            latency_ms=latency,
            outcome="no_candidates",
        )
        record_answer_quality("FAIL")
        return {
            "messages": [AIMessage(content=SAFE_FALLBACK)],
            "judge_decision": "FAIL",
            "judge_validated": False,
        }

    combined = [*serialize_chunks(used), *extra]
    question = last_user_question(state.get("messages") or [])
    payload = _latest_kb_payload(state.get("messages") or [])
    payload["success"] = True
    payload["chunks"] = combined
    payload["chunk_count"] = len(combined)
    payload["recovery"] = True
    payload = public_kb_payload(payload)
    indexes = observed["recovered_chunk_indices"]
    logger.info(
        "evidence recovery additional_chunks=%s original=%s recovered=%s final=%s watch=%s",
        len(extra),
        observed["original_chunk_indices"],
        indexes,
        observed["final_evidence_chunk_indices"],
        observed["watch_reason"],
    )
    print(
        f"evidence recovery additional_chunks={len(extra)} "
        f"original_chunk_indices={observed['original_chunk_indices']} "
        f"recovered_chunk_indices={indexes} "
        f"final_evidence_chunk_indices={observed['final_evidence_chunk_indices']} "
        f"recovery_candidate_ranks={ranks} "
        f"watch {observed['watch_reason']}",
        flush=True,
    )
    log_metric(
        "recovery",
        log=logger,
        additional_chunks=len(extra),
        original_chunk_indices=observed["original_chunk_indices"],
        recovered_chunk_indices=indexes,
        final_evidence_chunk_indices=observed["final_evidence_chunk_indices"],
        recovery_candidate_ranks=ranks,
        watch_chunk_index=observed["watch_chunk_index"],
        watch_ce_rank=observed["watch_ce_rank"],
        watch_status=observed["watch_status"],
        watch_reason=observed["watch_reason"],
        unused_remaining=observed["unused_remaining"],
        retry_count=1,
        latency_ms=latency,
        outcome="expanded",
    )
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge_base",
                        "args": {"query": question, "recovery": True},
                        "id": RECOVERY_TOOL_CALL_ID,
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(
                content=json.dumps(payload),
                name="search_knowledge_base",
                tool_call_id=RECOVERY_TOOL_CALL_ID,
            ),
        ],
        "evidence_chunks": combined,
        "judge_retry_count": 1,
        "judge_decision": "RETRY",
        "judge_validated": False,
    }
