"""Safe chat-history deletion that preserves pending-approval LangGraph threads."""

from botocore.exceptions import ClientError
from psycopg import Error as PsycopgError
from psycopg.rows import dict_row

from app.db import get_connection
from app.persistence import conversation_transcript
from app.security.conversation_access import ThreadAccessDenied, require_owned_thread
from app.services import service as conversation_registry
from app.services.service import ConversationDeleteError, ConversationNotFound

PENDING_STATUS = "PENDING"
PROTECTED_REASON = "Pending human approval"

GET_APPROVAL_STATUS_SQL = """
SELECT status
FROM approval_requests
WHERE thread_id = %s
"""

LIST_APPROVAL_STATUSES_SQL = """
SELECT thread_id, status
FROM approval_requests
WHERE thread_id = ANY(%s)
"""


class ConversationProtected(Exception):
    """Raised when a conversation cannot be deleted because of a pending approval."""


class ApprovalStatusUnverified(Exception):
    """Raised when PostgreSQL cannot confirm approval status for a thread."""


def get_approval_status(thread_id: str) -> str | None:
    """Return approval_requests.status for a thread, or None if no row exists."""
    try:
        with get_connection() as connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(GET_APPROVAL_STATUS_SQL, (thread_id,))
                row = cursor.fetchone()
    except (PsycopgError, OSError, RuntimeError, FileNotFoundError) as exc:
        raise ApprovalStatusUnverified(thread_id) from exc
    if row is None:
        return None
    return row["status"]


def list_approval_statuses(thread_ids: list[str]) -> dict[str, str | None]:
    """Map thread_id -> status for the given IDs. Missing rows are omitted."""
    if not thread_ids:
        return {}
    try:
        with get_connection() as connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(LIST_APPROVAL_STATUSES_SQL, (thread_ids,))
                rows = cursor.fetchall()
    except (PsycopgError, OSError, RuntimeError, FileNotFoundError) as exc:
        raise ApprovalStatusUnverified("batch") from exc
    return {row["thread_id"]: row["status"] for row in rows}


def is_protected_thread(thread_id: str) -> bool:
    """True when the thread is PENDING or approval status cannot be verified."""
    try:
        status = get_approval_status(thread_id)
    except ApprovalStatusUnverified:
        return True
    return status == PENDING_STATUS


def _delete_checkpoints_and_registry(thread_id: str) -> None:
    """Delete LangGraph checkpoints/writes via DynamoDBSaver, then the registry row."""
    try:
        conversation_registry.chat_agent.delete_thread(thread_id)
        conversation_registry.rag_agent.delete_thread(thread_id)
        conversation_registry.purchase_order_agent.delete_thread(thread_id)
        conversation_transcript.delete_transcript(thread_id)
        conversation_registry.conversations_table.delete_item(
            Key={
                "PK": conversation_registry._user_pk(),
                "SK": conversation_registry._conversation_sk(thread_id),
            }
        )
    except ClientError as exc:
        raise ConversationDeleteError(
            "Failed to delete conversation."
        ) from exc


def delete_owned_conversation(thread_id: str) -> None:
    """Delete one conversation owned by the current registry user, if eligible."""
    try:
        require_owned_thread(thread_id)
    except ThreadAccessDenied as exc:
        raise ConversationNotFound(thread_id) from exc
    if is_protected_thread(thread_id):
        raise ConversationProtected(thread_id)
    _delete_checkpoints_and_registry(thread_id)


def delete_all_chat_history() -> dict:
    """Delete the current user's eligible chats. Preserve pending-approval threads."""
    conversations = conversation_registry.list_conversations()
    thread_ids = [item["thread_id"] for item in conversations]
    deleted_thread_ids: list[str] = []
    protected_thread_ids: list[str] = []

    try:
        statuses = list_approval_statuses(thread_ids)
        unverified = False
    except ApprovalStatusUnverified:
        statuses = {}
        unverified = True

    eligible: list[str] = []
    for thread_id in thread_ids:
        if unverified or statuses.get(thread_id) == PENDING_STATUS:
            protected_thread_ids.append(thread_id)
        else:
            eligible.append(thread_id)

    for thread_id in eligible:
        try:
            require_owned_thread(thread_id)
        except ThreadAccessDenied:
            continue
        if conversation_registry._get_conversation_item(thread_id) is None:
            continue
        if is_protected_thread(thread_id):
            protected_thread_ids.append(thread_id)
            continue
        _delete_checkpoints_and_registry(thread_id)
        deleted_thread_ids.append(thread_id)

    return {
        "deleted_count": len(deleted_thread_ids),
        "protected_count": len(protected_thread_ids),
        "protected_reason": PROTECTED_REASON,
        "deleted_thread_ids": deleted_thread_ids,
        "protected_thread_ids": protected_thread_ids,
    }
