"""Read-only admin inventory of chat, PO-agent, and approval threads."""

from datetime import datetime
from uuid import UUID

import boto3
from boto3.dynamodb.conditions import Attr, Key
from langgraph_checkpoint_aws import DynamoDBSaver
from psycopg import Error as PsycopgError
from psycopg.rows import dict_row

from app.db import get_connection
from app.services.ui.checkpoint_inspection_service import list_checkpoint_snapshots

AWS_REGION = "us-east-1"
CONVERSATIONS_TABLE = "hello-agent-conversations"
CHECKPOINT_TABLE = "hello-agent-checkpoints"
CHECKPOINT_PK_PREFIX = "CHECKPOINT_"
PO_THREAD_PREFIX = "po-agent:"
RAG_THREAD_PREFIX = "rag-agent:"
APPROVAL_THREAD_PREFIX = "po-approval:"
PENDING_NOT_STARTED = "Pending / Not Started"

dynamodb = boto3.resource("dynamodb", region_name=AWS_REGION)
conversations_table = dynamodb.Table(CONVERSATIONS_TABLE)
checkpoints_table = dynamodb.Table(CHECKPOINT_TABLE)
_checkpointer = DynamoDBSaver(
    table_name=CHECKPOINT_TABLE,
    region_name=AWS_REGION,
)

APPROVAL_INVENTORY_SQL = """
SELECT
    ar.approval_id,
    ar.order_id,
    ar.employee_user_id,
    ar.conversation_id,
    ar.thread_id,
    ar.status,
    ar.requested_at,
    po.status AS order_status
FROM approval_requests ar
JOIN purchase_orders po ON po.order_id = ar.order_id
ORDER BY ar.requested_at DESC
"""


class ThreadNotFound(Exception):
    """Raised when a thread is not in conversations, approvals, or checkpoints."""


def classify_agent(thread_id: str) -> str:
    if thread_id.startswith(APPROVAL_THREAD_PREFIX):
        return "approval"
    if thread_id.startswith(PO_THREAD_PREFIX):
        return "purchase_order"
    if thread_id.startswith(RAG_THREAD_PREFIX):
        return "rag"
    return "chat"


def po_agent_thread_id(conversation_thread_id: str) -> str:
    if conversation_thread_id.startswith(PO_THREAD_PREFIX):
        return conversation_thread_id
    return f"{PO_THREAD_PREFIX}{conversation_thread_id}"


def _user_id_from_pk(pk: str) -> str:
    if isinstance(pk, str) and pk.startswith("USER#"):
        return pk[5:]
    return pk or ""


def _json_value(value):
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _json_safe(value, depth: int = 0):
    if depth > 6:
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {
            str(key): safe
            for key, item in value.items()
            if (safe := _json_safe(item, depth + 1)) is not None
            or item is None
        }
    if isinstance(value, (list, tuple)):
        return [
            item
            for item in (_json_safe(entry, depth + 1) for entry in value)
            if item is not None
        ]
    return str(value)


def _serialize_message(message) -> dict:
    role_by_type = {
        "human": "user",
        "ai": "assistant",
        "system": "system",
        "tool": "tool",
    }
    kind = getattr(message, "type", "")
    content = getattr(message, "content", "")
    if isinstance(content, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    else:
        text = str(content)
    item = {
        "role": role_by_type.get(kind, "assistant"),
        "type": kind or "ai",
        "text": text,
    }
    name = getattr(message, "name", None)
    if name:
        item["name"] = name
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        item["tool_calls"] = [
            {
                "name": call.get("name") if isinstance(call, dict) else getattr(call, "name", ""),
                "args": _json_safe(
                    call.get("args") if isinstance(call, dict) else getattr(call, "args", {}) or {}
                )
                or {},
            }
            for call in tool_calls
        ]
    return item


def _scan_conversations() -> list[dict]:
    items: list[dict] = []
    scan_kwargs = {"FilterExpression": Attr("PK").begins_with("USER#")}
    while True:
        response = conversations_table.scan(**scan_kwargs)
        items.extend(response.get("Items", []))
        last_key = response.get("LastEvaluatedKey")
        if not last_key:
            break
        scan_kwargs["ExclusiveStartKey"] = last_key
    return items


def _load_approvals() -> list[dict]:
    try:
        with get_connection() as connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(APPROVAL_INVENTORY_SQL)
                return [
                    {key: _json_value(value) for key, value in row.items()}
                    for row in cursor.fetchall()
                ]
    except (PsycopgError, OSError, RuntimeError, FileNotFoundError):
        return []


def checkpoint_exists(thread_id: str) -> bool:
    response = checkpoints_table.query(
        KeyConditionExpression=Key("PK").eq(f"{CHECKPOINT_PK_PREFIX}{thread_id}"),
        Limit=1,
        ProjectionExpression="PK",
    )
    return bool(response.get("Items"))


def _matches_filters(row: dict, user_id: str | None, agent_type: str | None, status: str | None, q: str | None) -> bool:
    if user_id and (row.get("user_id") or "").lower() != user_id.strip().lower():
        return False
    if agent_type and row.get("agent_type") != agent_type:
        return False
    if status and status.strip().lower() not in (row.get("status") or "").lower():
        return False
    if q:
        needle = q.strip().lower()
        haystack = " ".join(
            str(row.get(key) or "")
            for key in (
                "thread_id",
                "conversation_id",
                "order_id",
                "approval_id",
                "user_id",
                "status",
            )
        ).lower()
        if needle not in haystack:
            return False
    return True


def _conversation_id_for_thread(thread_id: str) -> str:
    if thread_id.startswith(PO_THREAD_PREFIX):
        return thread_id[len(PO_THREAD_PREFIX) :]
    if thread_id.startswith(APPROVAL_THREAD_PREFIX):
        return ""
    return thread_id


def _owner_from_conversation(item: dict | None) -> str | None:
    if not item:
        return None
    return item.get("user_id") or _user_id_from_pk(item.get("PK", "")) or None


def _conversations_by_id() -> dict[str, dict]:
    index: dict[str, dict] = {}
    for item in _scan_conversations():
        conversation_id = item.get("thread_id")
        if conversation_id:
            index[conversation_id] = item
    return index


def _checkpoint_candidates(conversations: dict[str, dict], approvals: list[dict]) -> set[str]:
    """PK-query candidates only. Display rows are added after existence checks."""
    candidates: set[str] = set()
    for conversation_id in conversations:
        candidates.add(conversation_id)
        candidates.add(po_agent_thread_id(conversation_id))
    for approval in approvals:
        thread_id = approval.get("thread_id")
        if thread_id:
            candidates.add(thread_id)
    return candidates


def _existing_checkpoint_thread_ids(candidates: set[str]) -> set[str]:
    return {thread_id for thread_id in candidates if checkpoint_exists(thread_id)}


def _approval_row(approval: dict, has_checkpoint: bool) -> dict:
    if approval["status"] == "PENDING" and not has_checkpoint:
        display_status = PENDING_NOT_STARTED
    elif has_checkpoint:
        display_status = (
            approval["status"].title() if approval["status"] != "PENDING" else "Pending"
        )
    else:
        display_status = approval["status"].title()
    return {
        "user_id": approval["employee_user_id"],
        "agent_type": "approval",
        "thread_id": approval["thread_id"],
        "conversation_id": approval["conversation_id"],
        "order_id": approval["order_id"],
        "approval_id": str(approval["approval_id"]),
        "status": display_status,
        "last_activity": approval["requested_at"],
        "has_checkpoint": has_checkpoint,
    }


def list_threads(
    user_id: str | None = None,
    agent_type: str | None = None,
    status: str | None = None,
    q: str | None = None,
) -> list[dict]:
    """List actual agent threads from checkpoints, plus Postgres approval workflows."""
    rows: list[dict] = []
    seen: set[str] = set()
    conversations = _conversations_by_id()
    approvals = _load_approvals()
    checkpoint_ids = _existing_checkpoint_thread_ids(
        _checkpoint_candidates(conversations, approvals)
    )

    for thread_id in checkpoint_ids:
        agent = classify_agent(thread_id)
        if agent == "approval":
            continue
        conversation_id = _conversation_id_for_thread(thread_id)
        conv = conversations.get(conversation_id)
        rows.append(
            {
                "user_id": _owner_from_conversation(conv),
                "agent_type": agent,
                "thread_id": thread_id,
                "conversation_id": conversation_id or None,
                "order_id": None,
                "approval_id": None,
                "status": "Active",
                "last_activity": (conv or {}).get("last_activity"),
                "has_checkpoint": True,
            }
        )
        seen.add(thread_id)

    for approval in approvals:
        thread_id = approval["thread_id"]
        row = _approval_row(approval, thread_id in checkpoint_ids)
        if thread_id in seen:
            rows = [item for item in rows if item["thread_id"] != thread_id]
        rows.append(row)
        seen.add(thread_id)

    filtered = [
        row
        for row in rows
        if _matches_filters(row, user_id, agent_type, status, q)
    ]
    return sorted(
        filtered,
        key=lambda item: item.get("last_activity") or "",
        reverse=True,
    )


def _checkpoint_summaries(thread_id: str) -> list[dict]:
    summaries = []
    for item in _checkpointer.list(
        {"configurable": {"thread_id": thread_id}},
        limit=50,
    ):
        config = item.config.get("configurable") or {}
        checkpoint = item.checkpoint or {}
        metadata = _json_safe(item.metadata) or {}
        messages = (checkpoint.get("channel_values") or {}).get("messages") or []
        summaries.append(
            {
                "checkpoint_id": config.get("checkpoint_id"),
                "timestamp": checkpoint.get("ts"),
                "metadata": metadata,
                "message_count": len(messages),
            }
        )
    return summaries


def _latest_messages(thread_id: str) -> tuple[str | None, list[dict]]:
    checkpoint_tuple = _checkpointer.get_tuple(
        {"configurable": {"thread_id": thread_id}}
    )
    if checkpoint_tuple is None:
        return None, []
    checkpoint_id = checkpoint_tuple.config.get("configurable", {}).get("checkpoint_id")
    messages = (checkpoint_tuple.checkpoint.get("channel_values") or {}).get("messages") or []
    return checkpoint_id, [_serialize_message(message) for message in messages]


def _approval_for_thread(thread_id: str) -> dict | None:
    for approval in _load_approvals():
        if approval["thread_id"] == thread_id:
            return approval
    return None


def get_thread(thread_id: str) -> dict:
    """Load decoded checkpoint history. Pending approvals without checkpoints are not errors."""
    requested_id = (thread_id or "").strip()
    if not requested_id:
        raise ThreadNotFound(thread_id)

    agent_type = classify_agent(requested_id)
    approval = _approval_for_thread(requested_id)
    has_checkpoint = checkpoint_exists(requested_id)
    if has_checkpoint:
        try:
            history = list_checkpoint_snapshots(requested_id, agent_type)
            checkpoint_id, messages = _latest_messages(requested_id)
        except Exception:
            history, checkpoint_id, messages = [], None, []
    else:
        history, checkpoint_id, messages = [], None, []

    if not has_checkpoint and approval is None:
        raise ThreadNotFound(requested_id)

    conversation_id = (approval or {}).get("conversation_id") or _conversation_id_for_thread(
        requested_id
    )
    conv = _conversations_by_id().get(conversation_id) if conversation_id else None

    if approval and approval["status"] == "PENDING" and not has_checkpoint:
        checkpoint_status = "not_started"
        display_status = PENDING_NOT_STARTED
    elif has_checkpoint:
        checkpoint_status = "ready"
        if agent_type == "approval":
            raw_status = (approval or {}).get("status") or "PENDING"
            display_status = "Pending" if raw_status == "PENDING" else raw_status.title()
        else:
            display_status = "Active"
    else:
        checkpoint_status = "missing"
        display_status = (approval or {}).get("status", "Not Started")
        if isinstance(display_status, str):
            display_status = display_status.title()

    return {
        "thread_id": requested_id,
        "agent_type": agent_type,
        "status": display_status if isinstance(display_status, str) else str(display_status),
        "checkpoint_status": checkpoint_status,
        "checkpoint_id": checkpoint_id,
        "conversation_id": conversation_id or None,
        "order_id": (approval or {}).get("order_id"),
        "approval_id": str(approval["approval_id"]) if approval else None,
        "user_id": (approval or {}).get("employee_user_id")
        or _owner_from_conversation(conv),
        "checkpoints": history,
        "messages": messages,
    }
