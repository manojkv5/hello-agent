"""Conversation checkpoint access using the existing DynamoDB registry."""

import logging

from app import identity
from app.security.auth_logging import log_auth_event


class ThreadAccessDenied(PermissionError):
    """Raised when the caller does not own the conversation thread."""


_PUBLIC_DENIED = "Conversation access denied."


def normalize_user_id(value) -> str:
    return str(value or "").strip().lower()


def _deny_thread(*, requester: str, thread_id: str, reason: str, owner: str | None = None) -> None:
    fields = {
        "requester_user_id": requester,
        "thread_id": thread_id,
        "decision": "DENY",
        "reason": reason,
    }
    if owner:
        fields["owner_user_id"] = owner
    log_auth_event("THREAD_ACCESS_DENIED", logging.WARNING, **fields)


def require_owned_thread(thread_id: str) -> None:
    """Allow checkpoint access only when the current user owns the CONV# item."""
    raw_thread = str(thread_id or "").strip()
    requester = "-"
    try:
        user = identity.get_current_user()
        requester = normalize_user_id((user or {}).get("user_id")) or "-"
    except RuntimeError:
        pass

    log_auth_event(
        "THREAD_ACCESS_CHECK",
        requester_user_id=requester,
        thread_id=raw_thread or "-",
        decision="CHECK",
    )

    if not raw_thread:
        _deny_thread(requester=requester, thread_id="-", reason="missing_thread")
        raise ThreadAccessDenied(_PUBLIC_DENIED)
    if requester == "-":
        _deny_thread(requester=requester, thread_id=raw_thread, reason="missing_identity")
        raise ThreadAccessDenied(_PUBLIC_DENIED)

    from app.services.service import _get_conversation_item

    try:
        item = _get_conversation_item(raw_thread)
    except Exception:
        log_auth_event(
            "THREAD_LOOKUP_FAILED",
            logging.ERROR,
            requester_user_id=requester,
            thread_id=raw_thread,
            decision="FAIL_CLOSED",
            reason="dynamodb_unavailable",
        )
        raise ThreadAccessDenied(_PUBLIC_DENIED) from None
    if not item:
        _deny_thread(
            requester=requester,
            thread_id=raw_thread,
            reason="conversation_not_found",
        )
        raise ThreadAccessDenied(_PUBLIC_DENIED)

    owner = normalize_user_id(item.get("user_id"))
    if not owner:
        _deny_thread(requester=requester, thread_id=raw_thread, reason="missing_owner")
        raise ThreadAccessDenied(_PUBLIC_DENIED)
    if owner != requester:
        _deny_thread(
            requester=requester,
            thread_id=raw_thread,
            reason="owner_mismatch",
            owner=owner,
        )
        raise ThreadAccessDenied(_PUBLIC_DENIED)

    log_auth_event(
        "THREAD_ACCESS_ALLOWED",
        requester_user_id=requester,
        thread_id=raw_thread,
        owner_user_id=owner,
        decision="ALLOW",
    )
