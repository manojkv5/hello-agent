"""Mandatory one-shot knowledge-base retrieval for document-specific questions."""

from __future__ import annotations

import json
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.document_question import last_user_question
from app.tools.rag_tools import search_knowledge_base

logger = logging.getLogger(__name__)

MANDATORY_TOOL_CALL_ID = "mandatory-search-knowledge-base"
INTERNAL_CANDIDATE_KEYS = ("rrf_candidates", "cross_encoder_ranked")

DOCUMENT_ANSWER_HINT = SystemMessage(
    content=(
        "The search_knowledge_base tool has already been run for this question. "
        "Answer using only the retrieved passages in the tool result. "
        "Do not use earlier conversation turns as evidence for document facts. "
        "Do not call search_knowledge_base. "
        "Do not invent coverage limits, deductibles, premiums, discounts, or "
        "other policy values. "
        "If the tool result is unsuccessful, empty, or does not contain the "
        "answer, say that the available documents do not provide enough "
        "information."
    )
)


def _failed_payload(message: str, error_code: str = "SEARCH_ERROR") -> str:
    return json.dumps(
        {
            "success": False,
            "error_code": error_code,
            "message": message,
            "chunks": [],
            "chunk_count": 0,
        }
    )


def parse_kb_payload(raw) -> dict:
    if isinstance(raw, dict):
        return dict(raw)
    try:
        payload = json.loads(raw or "")
    except (TypeError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, dict) else {}


def public_kb_payload(payload: dict | None) -> dict:
    """Tool JSON for the answer LLM: selected chunks only, no recovery lists."""
    public = dict(payload or {})
    for key in INTERNAL_CANDIDATE_KEYS:
        public.pop(key, None)
    return public


def public_kb_tool_content(raw) -> str:
    payload = parse_kb_payload(raw)
    if not payload:
        return raw if isinstance(raw, str) else json.dumps({"success": False, "chunks": []})
    return json.dumps(public_kb_payload(payload))


def invoke_knowledge_base(question: str) -> str:
    """Call the existing RAG tool once. Always returns a JSON string."""
    query = (question or "").strip()
    if not query:
        return _failed_payload(
            "Search query must be a non-empty question.",
            error_code="INVALID_QUERY",
        )
    try:
        result = search_knowledge_base.invoke({"query": query})
    except Exception as exc:
        logger.exception("mandatory document retrieval failed")
        return _failed_payload(str(exc) or "Knowledge base search failed.")
    if isinstance(result, str) and result.strip():
        return result
    return _failed_payload("Knowledge base search returned an empty result.")


def retrieve_document_bundle(question: str) -> dict:
    """Mandatory retrieval messages plus internal candidate lists for recovery."""
    logger.info("document retrieval mode=mandatory question_chars=%s", len(question or ""))
    print("document retrieval mode=mandatory")
    full = parse_kb_payload(invoke_knowledge_base(question))
    public = public_kb_payload(full)
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_knowledge_base",
                    "args": {"query": question},
                    "id": MANDATORY_TOOL_CALL_ID,
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=json.dumps(public),
            name="search_knowledge_base",
            tool_call_id=MANDATORY_TOOL_CALL_ID,
        ),
    ]
    chunks = full.get("chunks") or []
    ranked = full.get("cross_encoder_ranked") or full.get("rrf_candidates") or chunks
    rrf = full.get("rrf_candidates") or ranked
    return {
        "messages": messages,
        "rrf_candidates": rrf,
        "cross_encoder_ranked": ranked,
        "evidence_chunks": chunks,
        "judge_retry_count": 0,
        "judge_decision": "",
        "judge_validated": False,
    }


def retrieve_document_messages(question: str) -> list:
    """Return AI + tool messages compatible with _rag_payload_from_turn()."""
    return retrieve_document_bundle(question)["messages"]


CONVERSATION_CONTEXT_HINT = SystemMessage(
    content=(
        "Prior conversation is only for resolving references such as "
        "'that coverage'. It is not evidence. Use only the retrieved "
        "passages in the tool result for document facts."
    )
)


def build_document_answer_messages(
    messages: list,
    conversation_context: str = "",
) -> list:
    """Prompt for answer generation: current question + this turn's retrieval only."""
    question = last_user_question(messages)
    tool_msg = None
    ai_msg = None
    for message in reversed(messages or []):
        kind = getattr(message, "type", "")
        if (
            tool_msg is None
            and kind == "tool"
            and getattr(message, "name", "") == "search_knowledge_base"
        ):
            tool_msg = message
            continue
        if tool_msg is not None and kind == "ai":
            ai_msg = message
            break
    prompt = [DOCUMENT_ANSWER_HINT]
    context = (conversation_context or "").strip()
    if context:
        prompt.append(CONVERSATION_CONTEXT_HINT)
        prompt.append(HumanMessage(content=f"Prior conversation:\n{context}"))
    if question:
        prompt.append(HumanMessage(content=question))
    if ai_msg is not None:
        prompt.append(ai_msg)
    if tool_msg is not None:
        prompt.append(
            ToolMessage(
                content=public_kb_tool_content(getattr(tool_msg, "content", "")),
                name=getattr(tool_msg, "name", "search_knowledge_base"),
                tool_call_id=getattr(tool_msg, "tool_call_id", "") or MANDATORY_TOOL_CALL_ID,
            )
        )
    return prompt
