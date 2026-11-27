from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app import identity
from app.security.conversation_access import ThreadAccessDenied
from app.services.service import (
    ConversationDeleteError,
    ConversationNotFound,
    delete_all_conversations,
    delete_conversation,
    get_conversation_messages,
    list_conversations,
)
from app.services.ui.approval_service import (
    ApprovalAlreadyDecided,
    ApprovalNotAuthorized,
    ApprovalNotFound,
    InvalidApprovalDecision,
    list_approval_history,
    list_employee_orders,
    list_pending_approvals,
    load_approval_request,
    require_reviewer,
)
from app.services.ui.conversation_deletion_service import ConversationProtected
from app.services.ui.thread_explorer_service import (
    ThreadNotFound,
    get_thread,
    list_threads,
)
from app.services.user_service import (
    UserInactive,
    UserNotFound,
    get_active_user,
    list_active_users,
)
from app.workflows import approval_workflow
from app.workflows.approval_workflow import (
    WorkflowIdentityMismatch,
    WorkflowNotFound,
    WorkflowNotPaused,
)

router = APIRouter()


class ApprovalDecisionRequest(BaseModel):
    user_id: str
    decision: str
    decision_comment: str | None = None


def _require_user(user_id: str) -> dict:
    try:
        return get_active_user(user_id)
    except (UserNotFound, UserInactive):
        raise HTTPException(status_code=403, detail="Unknown or inactive user")


@router.get("/users")
def users() -> list[dict]:
    return list_active_users()


@router.get("/approvals/pending")
def approvals_pending(user_id: str) -> list[dict]:
    _require_user(user_id)
    try:
        require_reviewer(user_id)
    except ApprovalNotAuthorized:
        raise HTTPException(
            status_code=403, detail="Only approvers can view pending approvals"
        )
    return list_pending_approvals()


@router.get("/approvals/history")
def approvals_history(user_id: str) -> list[dict]:
    _require_user(user_id)
    try:
        require_reviewer(user_id)
    except ApprovalNotAuthorized:
        raise HTTPException(
            status_code=403, detail="Only approvers can view approval history"
        )
    return list_approval_history()


@router.get("/approvals/my-orders")
def approvals_my_orders(user_id: str) -> list[dict]:
    _require_user(user_id)
    return list_employee_orders(user_id)


@router.post("/approvals/{approval_id}/decision")
async def approvals_decision(approval_id: str, request: ApprovalDecisionRequest) -> dict:
    _require_user(request.user_id)
    try:
        reviewer = require_reviewer(request.user_id)
        approval = load_approval_request(approval_id)
        thread_id = str(approval.get("thread_id") or "").strip()
        if not thread_id:
            raise WorkflowIdentityMismatch(
                "Approval record is missing a workflow thread ID."
            )
        return await approval_workflow.resume(
            thread_id,
            request.decision,
            reviewer["user_id"],
            request.decision_comment,
        )
    except (UserNotFound, UserInactive):
        raise HTTPException(status_code=403, detail="Unknown or inactive user")
    except ApprovalNotAuthorized:
        raise HTTPException(
            status_code=403, detail="Only approvers can decide purchase orders"
        )
    except InvalidApprovalDecision:
        raise HTTPException(status_code=400, detail="Decision must be APPROVED or REJECTED")
    except ApprovalNotFound:
        raise HTTPException(status_code=404, detail="Approval request not found")
    except ApprovalAlreadyDecided:
        raise HTTPException(
            status_code=409, detail="This approval request has already been decided"
        )
    except WorkflowNotFound:
        raise HTTPException(
            status_code=409,
            detail="No paused approval workflow was found for this request",
        )
    except WorkflowNotPaused:
        raise HTTPException(
            status_code=409,
            detail="This approval workflow is not waiting for a decision",
        )
    except WorkflowIdentityMismatch:
        raise HTTPException(
            status_code=409,
            detail="The approval workflow thread does not match this request",
        )


@router.get("/conversations")
def conversations(user_id: str) -> list[dict]:
    with identity.use_user(_require_user(user_id)):
        return list_conversations()


@router.get("/conversations/{thread_id}")
def conversation(thread_id: str, user_id: str) -> dict:
    with identity.use_user(_require_user(user_id)):
        try:
            messages = get_conversation_messages(thread_id)
        except (ConversationNotFound, ThreadAccessDenied):
            raise HTTPException(status_code=404, detail="Conversation not found")
    return {"thread_id": thread_id, "messages": messages}


@router.delete("/conversations/{thread_id}")
def remove_conversation(thread_id: str, user_id: str) -> dict:
    with identity.use_user(_require_user(user_id)):
        try:
            delete_conversation(thread_id)
        except (ConversationNotFound, ThreadAccessDenied):
            raise HTTPException(status_code=404, detail="Conversation not found")
        except ConversationProtected:
            raise HTTPException(
                status_code=409,
                detail="This conversation is protected because it has a pending approval",
            )
        except ConversationDeleteError:
            raise HTTPException(status_code=500, detail="Failed to delete conversation")
    return {"thread_id": thread_id, "deleted": True}


@router.delete("/conversations")
def remove_all_conversations(user_id: str) -> dict:
    with identity.use_user(_require_user(user_id)):
        try:
            return delete_all_conversations()
        except ConversationDeleteError:
            raise HTTPException(
                status_code=500, detail="Failed to delete conversation history"
            )


@router.get("/admin/threads")
def admin_threads(
    user_id: str | None = None,
    agent_type: str | None = None,
    status: str | None = None,
    q: str | None = None,
) -> list[dict]:
    return list_threads(
        user_id=user_id,
        agent_type=agent_type,
        status=status,
        q=q,
    )


@router.get("/admin/threads/{thread_id:path}")
def admin_thread(thread_id: str) -> dict:
    try:
        return get_thread(thread_id)
    except ThreadNotFound:
        raise HTTPException(status_code=404, detail="Thread not found")
