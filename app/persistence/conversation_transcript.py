"""Authoritative visible conversation history, separate from agent LangGraph checkpoints.

Items live on hello-agent-conversations with PK TRANSCRIPT#{thread_id} so they
never collide with USER# registry rows or CHECKPOINT_ / po-approval: graph state.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError
from langchain_core.messages import AIMessage, HumanMessage

logger = logging.getLogger(__name__)

CONVERSATIONS_TABLE = "hello-agent-conversations"
AWS_REGION = "us-east-1"
PK_PREFIX = "TRANSCRIPT#"
TURN_SK_PREFIX = "TURN#"
AGENT_PREFIXES = ("rag-agent:", "po-agent:")

dynamodb = boto3.resource("dynamodb", region_name=AWS_REGION)
conversations_table = dynamodb.Table(CONVERSATIONS_TABLE)


def canonical_thread_id(thread_id: str) -> str:
    """Map agent checkpoint ids back to the conversation UUID."""
    value = (thread_id or "").strip()
    for prefix in AGENT_PREFIXES:
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


def _pk(thread_id: str) -> str:
    return f"{PK_PREFIX}{canonical_thread_id(thread_id)}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_turn(
    thread_id: str,
    question: str,
    answer: str,
    source: str = "",
) -> None:
    """Persist one visible user/assistant exchange. Never stores tool or RAG internals."""
    cid = canonical_thread_id(thread_id)
    question_text = (question or "").strip()
    answer_text = (answer or "").strip()
    if not cid or not question_text or not answer_text:
        return
    created_at = _utc_now()
    sk = f"{TURN_SK_PREFIX}{created_at}#{uuid.uuid4()}"
    item = {
        "PK": _pk(cid),
        "SK": sk,
        "thread_id": cid,
        "question": question_text,
        "answer": answer_text,
        "created_at": created_at,
    }
    if source:
        item["source"] = source
    try:
        conversations_table.put_item(Item=item)
    except (ClientError, OSError, RuntimeError) as exc:
        logger.warning(
            "conversation transcript append skipped: %s",
            exc.__class__.__name__,
        )


def list_turns(thread_id: str) -> list[dict]:
    """Return stored turns oldest-first: {question, answer, created_at, source}."""
    cid = canonical_thread_id(thread_id)
    if not cid:
        return []
    try:
        items: list[dict] = []
        query_kwargs = {
            "KeyConditionExpression": Key("PK").eq(_pk(cid))
            & Key("SK").begins_with(TURN_SK_PREFIX),
        }
        while True:
            response = conversations_table.query(**query_kwargs)
            items.extend(response.get("Items") or [])
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key
    except (ClientError, OSError, RuntimeError) as exc:
        logger.warning(
            "conversation transcript list skipped: %s",
            exc.__class__.__name__,
        )
        return []
    turns = []
    for item in items:
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not question or not answer:
            continue
        turns.append(
            {
                "question": question,
                "answer": answer,
                "created_at": item.get("created_at"),
                "source": item.get("source") or "",
            }
        )
    return turns


def list_visible_messages(thread_id: str) -> list[dict]:
    """UI-shaped messages: {role, text} for each stored question and answer."""
    messages = []
    for turn in list_turns(thread_id):
        messages.append({"role": "user", "text": turn["question"]})
        messages.append({"role": "assistant", "text": turn["answer"]})
    return messages


def recent_visible_text(thread_id: str, limit: int = 6) -> list[str]:
    """Short 'role: text' lines for supervisor routing, oldest-first."""
    messages = list_visible_messages(thread_id)
    if limit <= 0:
        return []
    selected = messages[-limit:]
    lines = []
    for message in selected:
        text = " ".join(str(message.get("text") or "").split())
        if not text:
            continue
        lines.append(f"{message['role']}: {text[:240]}")
    return lines


def prior_conversation_text(thread_id: str, limit: int = 6) -> str:
    return "\n".join(recent_visible_text(thread_id, limit=limit))


def _graph_visible_keys(graph_messages: list) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for message in graph_messages or []:
        kind = getattr(message, "type", "")
        if kind not in {"human", "ai"}:
            continue
        if getattr(message, "tool_calls", None):
            continue
        content = getattr(message, "content", "")
        if isinstance(content, list):
            text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        else:
            text = str(content or "")
        text = text.strip()
        if not text:
            continue
        role = "user" if kind == "human" else "assistant"
        keys.add((role, text))
    return keys


def prior_visible_langchain_messages(
    thread_id: str,
    graph_messages: list | None = None,
) -> list:
    """Visible transcript turns not already present in this agent's graph state."""
    existing = _graph_visible_keys(graph_messages or [])
    extra = []
    for message in list_visible_messages(thread_id):
        role = message["role"]
        text = str(message.get("text") or "").strip()
        if not text or (role, text) in existing:
            continue
        if role == "user":
            extra.append(HumanMessage(content=text))
        else:
            extra.append(AIMessage(content=text))
    return extra


def delete_transcript(thread_id: str) -> None:
    """Delete all transcript items for a conversation UUID. Does not touch checkpoints."""
    cid = canonical_thread_id(thread_id)
    if not cid:
        return
    pk = _pk(cid)
    try:
        items: list[dict] = []
        query_kwargs = {
            "KeyConditionExpression": Key("PK").eq(pk),
            "ProjectionExpression": "PK, SK",
        }
        while True:
            response = conversations_table.query(**query_kwargs)
            items.extend(response.get("Items") or [])
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key
        if not items:
            return
        with conversations_table.batch_writer() as batch:
            for item in items:
                batch.delete_item(Key={"PK": item["PK"], "SK": item["SK"]})
    except (ClientError, OSError, RuntimeError) as exc:
        logger.warning(
            "conversation transcript delete skipped: %s",
            exc.__class__.__name__,
        )
        raise
