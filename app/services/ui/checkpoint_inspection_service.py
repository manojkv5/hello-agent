"""Read-only LangGraph checkpoint inspection for the admin thread explorer."""

from datetime import datetime
from uuid import UUID

from app.agents import chat_agent, purchase_order_agent, rag_agent
from app.workflows import approval_workflow

HISTORY_LIMIT = 50
REDACTED = "[redacted]"
SECRET_KEY_MARKERS = (
    "password",
    "secret",
    "api_key",
    "apikey",
    "token",
    "authorization",
    "credential",
    "private_key",
    "access_key",
)


def _is_secret_key(key) -> bool:
    lowered = str(key).lower().replace("-", "_")
    return any(marker in lowered for marker in SECRET_KEY_MARKERS)


def _json_safe(value, depth: int = 0):
    if depth > 8:
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "type") and hasattr(value, "content"):
        return _serialize_message(value)
    if isinstance(value, dict):
        serialized = {}
        for key, item in value.items():
            name = str(key)
            if _is_secret_key(name):
                serialized[name] = REDACTED
            else:
                serialized[name] = _json_safe(item, depth + 1)
        return serialized
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(entry, depth + 1) for entry in value]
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
                ),
            }
            for call in tool_calls
        ]
    additional = getattr(message, "additional_kwargs", None) or {}
    if additional:
        item["additional_kwargs"] = _json_safe(additional)
    return item


def _graph_for_agent(agent_type: str):
    if agent_type == "purchase_order":
        return purchase_order_agent._require_graph()
    if agent_type == "approval":
        return approval_workflow._require_graph()
    if agent_type == "rag":
        return rag_agent._require_graph()
    return chat_agent._require_graph()


def _serialize_interrupt(item) -> dict:
    if item is None:
        return {}
    if isinstance(item, dict):
        return _json_safe(item) or {}
    return {
        "id": getattr(item, "id", None),
        "value": _json_safe(getattr(item, "value", None)),
    }


def _serialize_task(task) -> dict:
    if task is None:
        return {}
    if isinstance(task, dict):
        interrupts = task.get("interrupts") or []
        return {
            "id": task.get("id"),
            "name": task.get("name"),
            "error": task.get("error"),
            "interrupts": [_serialize_interrupt(item) for item in interrupts],
            "result": _json_safe(task.get("result")),
        }
    interrupts = getattr(task, "interrupts", None) or ()
    return {
        "id": getattr(task, "id", None),
        "name": getattr(task, "name", None),
        "error": getattr(task, "error", None),
        "interrupts": [_serialize_interrupt(item) for item in interrupts],
        "result": _json_safe(getattr(task, "result", None)),
    }


def _parent_checkpoint(snapshot) -> dict | None:
    parent = getattr(snapshot, "parent_config", None)
    if not parent:
        return None
    return _json_safe(parent)


def serialize_snapshot(snapshot) -> dict:
    """Convert a LangGraph StateSnapshot into JSON-safe admin payload."""
    config = getattr(snapshot, "config", None) or {}
    configurable = config.get("configurable") if isinstance(config, dict) else {}
    values = _json_safe(getattr(snapshot, "values", None)) or {}
    messages = values.get("messages") if isinstance(values, dict) else None
    message_count = len(messages) if isinstance(messages, list) else 0
    tasks = [_serialize_task(task) for task in (getattr(snapshot, "tasks", None) or ())]
    interrupts = [
        _serialize_interrupt(item)
        for item in (getattr(snapshot, "interrupts", None) or ())
    ]
    next_nodes = list(getattr(snapshot, "next", None) or ())
    return {
        "checkpoint_id": (configurable or {}).get("checkpoint_id"),
        "timestamp": getattr(snapshot, "created_at", None),
        "values": values,
        "metadata": _json_safe(getattr(snapshot, "metadata", None)) or {},
        "next": next_nodes,
        "tasks": tasks,
        "interrupts": interrupts,
        "parent_config": _parent_checkpoint(snapshot),
        "message_count": message_count,
    }


def list_checkpoint_snapshots(thread_id: str, agent_type: str) -> list[dict]:
    """Return historical graph snapshots for a thread without mutating state."""
    requested_id = (thread_id or "").strip()
    if not requested_id:
        return []
    try:
        graph = _graph_for_agent(agent_type)
        history = graph.get_state_history(
            {"configurable": {"thread_id": requested_id}},
            limit=HISTORY_LIMIT,
        )
        snapshots = []
        for snapshot in history or []:
            try:
                snapshots.append(serialize_snapshot(snapshot))
            except Exception:
                continue
        return snapshots
    except Exception:
        return []
