"""Start the approval workflow after a purchase order is committed."""

import logging

from app.services.agent.purchase_order_service import create_purchase_order
from app.workflows import approval_workflow

logger = logging.getLogger(__name__)


async def ensure_approval_workflow_started(approval_id: str, thread_id: str) -> dict:
    """Start the HITL workflow once. Safe to retry if a previous start failed."""
    checkpoint_thread = (thread_id or "").strip() or approval_workflow.approval_thread_id(
        approval_id
    )
    if approval_workflow.is_started(checkpoint_thread):
        return approval_workflow.get_status(checkpoint_thread)
    return await approval_workflow.start(approval_id, checkpoint_thread)


async def retry_approval_workflow(approval_id: str, thread_id: str | None = None) -> dict:
    """Recovery path for a persisted PENDING approval whose workflow did not start."""
    return await ensure_approval_workflow_started(
        approval_id,
        thread_id or approval_workflow.approval_thread_id(approval_id),
    )


async def create_purchase_order_with_approval(description: str, amount) -> dict:
    """Commit the PO (and approval row if needed), then start HITL after success."""
    result = create_purchase_order(description, amount)
    approval = dict(result["approval"]) if result.get("approval") else None
    if not approval:
        return result

    approval_id = approval["approval_id"]
    thread_id = approval["thread_id"]
    try:
        workflow = await ensure_approval_workflow_started(approval_id, thread_id)
        approval["workflow"] = {
            "started": True,
            "paused": bool(workflow.get("paused")),
            "thread_id": workflow.get("thread_id") or thread_id,
        }
    except Exception:
        logger.exception(
            "Approval workflow failed to start for approval_id=%s thread_id=%s",
            approval_id,
            thread_id,
        )
        approval["workflow"] = {
            "started": False,
            "retryable": True,
            "thread_id": thread_id,
        }
    result["approval"] = approval
    return result
