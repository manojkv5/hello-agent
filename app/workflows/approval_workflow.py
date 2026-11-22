"""Human-in-the-loop purchase-order approval workflow."""

from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langgraph_checkpoint_aws import DynamoDBSaver

from app.services.ui.approval_service import (
    DECISION_STATUSES,
    ApprovalAlreadyDecided,
    InvalidApprovalDecision,
    load_approval_request,
    record_approval_decision,
)

CHECKPOINT_TABLE = "hello-agent-checkpoints"
CHECKPOINT_REGION = "us-east-1"
THREAD_ID_PREFIX = "po-approval:"

_checkpointer = DynamoDBSaver(
    table_name=CHECKPOINT_TABLE,
    region_name=CHECKPOINT_REGION,
)
_graph = None


class ApprovalState(TypedDict):
    approval_id: str
    thread_id: str
    order_id: NotRequired[str]
    approval_status: NotRequired[str]
    decision: NotRequired[str]
    approver_user_id: NotRequired[str]
    comment: NotRequired[str | None]
    decided_at: NotRequired[str]


class WorkflowNotInitialized(RuntimeError):
    """Raised when start() or resume() is called before initialize()."""


class WorkflowNotFound(RuntimeError):
    """Raised when no approval workflow checkpoint exists for the thread."""


class WorkflowNotPaused(RuntimeError):
    """Raised when resume() is called but the workflow is not waiting for a decision."""


class WorkflowIdentityMismatch(ValueError):
    """Raised when approval_id or thread_id does not match the approval record."""


def approval_thread_id(approval_id: str) -> str:
    requested = str(approval_id or "").strip()
    if requested.startswith(THREAD_ID_PREFIX):
        return requested
    return f"{THREAD_ID_PREFIX}{requested}"


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _require_graph():
    if _graph is None:
        raise WorkflowNotInitialized(
            "The approval workflow has not been initialized. "
            "Call initialize() before start() or resume()."
        )
    return _graph


def _normalize_decision(decision) -> str:
    status = (decision or "").strip().upper() if isinstance(decision, str) else ""
    if status not in DECISION_STATUSES:
        raise InvalidApprovalDecision(decision)
    return status


def load_approval(state: ApprovalState) -> dict:
    row = load_approval_request(state["approval_id"])
    if row["status"] != "PENDING":
        raise ApprovalAlreadyDecided(state["approval_id"])
    return {
        "order_id": row["order_id"],
        "approval_status": row["status"],
        "thread_id": row.get("thread_id") or state["thread_id"],
    }


def wait_for_decision(state: ApprovalState) -> dict:
    """Pause until resume() supplies a human decision. No database writes."""
    payload = interrupt(
        {
            "type": "approval_decision",
            "approval_id": state["approval_id"],
            "order_id": state.get("order_id"),
            "status": "PENDING",
        }
    )
    if not isinstance(payload, dict):
        raise InvalidApprovalDecision(payload)
    decision = _normalize_decision(payload.get("decision"))
    approver_user_id = (payload.get("approver_user_id") or "").strip()
    if not approver_user_id:
        raise InvalidApprovalDecision(payload.get("approver_user_id"))
    comment = payload.get("comment")
    return {
        "decision": decision,
        "approver_user_id": approver_user_id,
        "comment": (comment.strip() if isinstance(comment, str) else comment) or None,
    }


def save_decision(state: ApprovalState) -> dict:
    result = record_approval_decision(
        state["approval_id"],
        state["decision"],
        state["approver_user_id"],
        state.get("comment"),
    )
    return {
        "approval_status": result["status"],
        "order_id": result["order_id"],
        "approver_user_id": result["approver_user_id"],
        "decided_at": result["decided_at"],
        "decision": result["status"],
    }


def _build_graph():
    builder = StateGraph(ApprovalState)
    builder.add_node("load_approval", load_approval)
    builder.add_node("wait_for_decision", wait_for_decision)
    builder.add_node("save_decision", save_decision)
    builder.add_edge(START, "load_approval")
    builder.add_edge("load_approval", "wait_for_decision")
    builder.add_edge("wait_for_decision", "save_decision")
    builder.add_edge("save_decision", END)
    return builder.compile(checkpointer=_checkpointer)


def get_status(thread_id: str) -> dict:
    return _snapshot_result(thread_id)


def is_started(thread_id: str) -> bool:
    """True when this thread has a checkpointed paused or completed approval run."""
    inspection = _inspect_snapshot(thread_id)
    if not inspection["approval_id"]:
        return False
    return inspection["paused"] or inspection["completed"]


def _inspect_snapshot(thread_id: str) -> dict:
    graph = _require_graph()
    snapshot = graph.get_state(_thread_config(thread_id))
    interrupts = []
    for task in snapshot.tasks or ():
        interrupts.extend(task.interrupts or ())
    next_nodes = list(snapshot.next or ())
    values = dict(snapshot.values or {})
    approval_id = values.get("approval_id")
    paused = bool(interrupts) or "wait_for_decision" in next_nodes
    status = values.get("approval_status") or values.get("decision")
    completed = bool(approval_id) and not paused and (
        status in DECISION_STATUSES or bool(values.get("decided_at"))
    )
    return {
        "approval_id": approval_id,
        "thread_id": thread_id,
        "order_id": values.get("order_id"),
        "paused": paused,
        "completed": completed,
        "status": status,
        "next": next_nodes,
        "values": values,
        "waiting_for_decision": paused and "wait_for_decision" in next_nodes,
    }


def _snapshot_result(thread_id: str) -> dict:
    inspection = _inspect_snapshot(thread_id)
    return {
        "approval_id": inspection["approval_id"],
        "thread_id": inspection["thread_id"],
        "order_id": inspection["order_id"],
        "paused": inspection["paused"],
        "status": inspection["status"],
        "next": inspection["next"],
        "values": inspection["values"],
    }


def _validate_identity(approval_id: str, thread_id: str, row: dict) -> None:
    stored_id = str(row.get("approval_id") or "").strip()
    stored_thread = str(row.get("thread_id") or "").strip()
    if stored_id and stored_id != approval_id:
        raise WorkflowIdentityMismatch(
            f"Approval {approval_id} does not match record {stored_id}."
        )
    if stored_thread and stored_thread != thread_id:
        raise WorkflowIdentityMismatch(
            f"Thread {thread_id} does not match approval record {stored_thread}."
        )


async def initialize() -> None:
    """Compile the approval workflow with the shared DynamoDB checkpointer."""
    global _graph
    _graph = _build_graph()


async def start(approval_id: str, thread_id: str) -> dict:
    """Load a pending approval and pause at wait_for_decision.

    If this thread already has a workflow execution, return its status instead
    of invoking the graph again.
    """
    graph = _require_graph()
    requested_id = str(approval_id or "").strip()
    checkpoint_thread = (thread_id or "").strip() or approval_thread_id(requested_id)
    row = load_approval_request(requested_id)
    _validate_identity(requested_id, checkpoint_thread, row)

    if is_started(checkpoint_thread):
        existing = _snapshot_result(checkpoint_thread)
        existing_id = str(existing.get("approval_id") or "").strip()
        if existing_id and existing_id != requested_id:
            raise WorkflowIdentityMismatch(
                f"Thread {checkpoint_thread} already belongs to approval {existing_id}."
            )
        return existing

    if row["status"] != "PENDING":
        raise ApprovalAlreadyDecided(requested_id)

    await graph.ainvoke(
        {"approval_id": requested_id, "thread_id": checkpoint_thread},
        _thread_config(checkpoint_thread),
    )
    return _snapshot_result(checkpoint_thread)


async def resume(
    thread_id: str,
    decision: str,
    approver_user_id: str,
    comment: str | None = None,
) -> dict:
    """Resume a paused approval with a human APPROVED or REJECTED decision."""
    graph = _require_graph()
    status = _normalize_decision(decision)
    reviewer_id = (approver_user_id or "").strip()
    if not reviewer_id:
        raise InvalidApprovalDecision(approver_user_id)
    checkpoint_thread = (thread_id or "").strip()
    inspection = _inspect_snapshot(checkpoint_thread)
    if not inspection["approval_id"]:
        raise WorkflowNotFound(checkpoint_thread)
    if not inspection["waiting_for_decision"]:
        raise WorkflowNotPaused(checkpoint_thread)

    row = load_approval_request(inspection["approval_id"])
    _validate_identity(str(inspection["approval_id"]), checkpoint_thread, row)
    if row["status"] != "PENDING":
        raise ApprovalAlreadyDecided(inspection["approval_id"])

    await graph.ainvoke(
        Command(
            resume={
                "decision": status,
                "approver_user_id": reviewer_id,
                "comment": comment,
            }
        ),
        _thread_config(checkpoint_thread),
    )
    return _snapshot_result(checkpoint_thread)
