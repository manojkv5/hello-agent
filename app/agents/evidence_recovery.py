"""Select additional already-retrieved chunks without running search again."""

from __future__ import annotations

import json
import logging
import time

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END

from app.agents.answer_judge import SAFE_FALLBACK
from app.agents.document_question import last_user_question
from app.agents.document_retrieval import public_kb_payload
from app.observability.chat_metrics import elapsed_ms, log_metric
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
    latency = elapsed_ms(started)
    if not extra:
        logger.info("evidence recovery skipped additional_chunks=0")
        print("evidence recovery additional_chunks=0 -> FAIL", flush=True)
        log_metric(
            "recovery",
            log=logger,
            additional_chunks=0,
            recovery_candidate_ranks=[],
            recovered_chunk_indices=[],
            retry_count=int(state.get("judge_retry_count") or 0),
            latency_ms=latency,
            outcome="no_candidates",
        )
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
    indexes = [item.get("chunk_index") for item in extra]
    logger.info(
        "evidence recovery additional_chunks=%s ranks=%s chunk_index=%s",
        len(extra),
        ranks,
        indexes,
    )
    print(
        f"evidence recovery additional_chunks={len(extra)} "
        f"recovery_candidate_ranks={ranks} recovered_chunk_indices={indexes}",
        flush=True,
    )
    log_metric(
        "recovery",
        log=logger,
        additional_chunks=len(extra),
        recovery_candidate_ranks=ranks,
        recovered_chunk_indices=indexes,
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
