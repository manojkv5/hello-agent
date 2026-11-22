"""Purchase-order approval queries and decisions against PostgreSQL."""

from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

from psycopg.rows import dict_row

from app.db import get_connection
from app.services.user_service import get_active_user

DECISION_STATUSES = frozenset({"APPROVED", "REJECTED"})
APPROVER_ROLES = frozenset({"APPROVER", "ADMIN"})

PENDING_SQL = """
SELECT
    ar.approval_id,
    ar.order_id,
    po.description,
    po.amount,
    ar.employee_user_id,
    emp.full_name AS employee_name,
    ar.status,
    ar.requested_at
FROM approval_requests ar
JOIN purchase_orders po ON po.order_id = ar.order_id
JOIN users emp ON emp.user_id = ar.employee_user_id
WHERE ar.status = 'PENDING'
ORDER BY ar.requested_at DESC
"""

HISTORY_SQL = """
SELECT
    ar.approval_id,
    ar.order_id,
    po.description,
    po.amount,
    ar.employee_user_id,
    emp.full_name AS employee_name,
    ar.approver_user_id,
    appr.full_name AS approver_name,
    ar.status,
    ar.requested_at,
    ar.decided_at,
    ar.decision_comment
FROM approval_requests ar
JOIN purchase_orders po ON po.order_id = ar.order_id
JOIN users emp ON emp.user_id = ar.employee_user_id
LEFT JOIN users appr ON appr.user_id = ar.approver_user_id
WHERE ar.status IN ('APPROVED', 'REJECTED')
ORDER BY ar.decided_at DESC NULLS LAST, ar.requested_at DESC
"""

MY_ORDERS_SQL = """
SELECT
    ar.approval_id,
    ar.order_id,
    po.description,
    po.amount,
    ar.employee_user_id,
    emp.full_name AS employee_name,
    ar.status,
    ar.requested_at,
    ar.decided_at
FROM approval_requests ar
JOIN purchase_orders po ON po.order_id = ar.order_id
JOIN users emp ON emp.user_id = ar.employee_user_id
WHERE ar.employee_user_id = %s
ORDER BY ar.requested_at DESC
"""

DECIDE_APPROVAL_SQL = """
UPDATE approval_requests
SET
    status = %s,
    approver_user_id = %s,
    decided_at = %s,
    decision_comment = %s
WHERE approval_id = %s AND status = 'PENDING'
RETURNING order_id
"""

UPDATE_ORDER_SQL = """
UPDATE purchase_orders
SET status = %s, updated_at = %s
WHERE order_id = %s
"""

GET_APPROVAL_SQL = """
SELECT approval_id, status
FROM approval_requests
WHERE approval_id = %s
FOR UPDATE
"""

LOAD_APPROVAL_SQL = """
SELECT
    ar.approval_id,
    ar.order_id,
    ar.status,
    ar.thread_id,
    ar.employee_user_id,
    po.description,
    po.amount,
    po.status AS order_status
FROM approval_requests ar
JOIN purchase_orders po ON po.order_id = ar.order_id
WHERE ar.approval_id = %s
"""


class ApprovalNotFound(Exception):
    """Raised when approval_id does not exist."""


class ApprovalAlreadyDecided(Exception):
    """Raised when a decision is attempted on a completed request."""


class ApprovalNotAuthorized(Exception):
    """Raised when the user is not allowed to decide approvals."""


class InvalidApprovalDecision(Exception):
    """Raised when decision is not APPROVED or REJECTED."""


def _json_value(value):
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _serialize(row: dict) -> dict:
    return {key: _json_value(value) for key, value in row.items()}


def _fetch_all(sql: str, params: tuple = ()) -> list[dict]:
    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, params)
            return [_serialize(row) for row in cursor.fetchall()]


def load_approval_request(approval_id: str) -> dict:
    """Load an approval request and its purchase order. Does not write."""
    requested_id = str(approval_id or "").strip()
    if not requested_id:
        raise ApprovalNotFound(approval_id)

    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(LOAD_APPROVAL_SQL, (requested_id,))
            row = cursor.fetchone()

    if row is None:
        raise ApprovalNotFound(requested_id)
    return _serialize(row)


def require_reviewer(user_id: str) -> dict:
    user = get_active_user(user_id)
    if user["role"] not in APPROVER_ROLES:
        raise ApprovalNotAuthorized(user_id)
    return user


def list_pending_approvals() -> list[dict]:
    return _fetch_all(PENDING_SQL)


def list_approval_history() -> list[dict]:
    return _fetch_all(HISTORY_SQL)


def list_employee_orders(user_id: str) -> list[dict]:
    get_active_user(user_id)
    return _fetch_all(MY_ORDERS_SQL, (user_id,))


def record_approval_decision(
    approval_id: str,
    decision: str,
    approver_user_id: str,
    decision_comment: str | None = None,
) -> dict:
    """Persist APPROVED/REJECTED transactionally. Does not check approver role."""
    status = (decision or "").strip().upper()
    if status not in DECISION_STATUSES:
        raise InvalidApprovalDecision(decision)
    reviewer_id = (approver_user_id or "").strip()
    if not reviewer_id:
        raise InvalidApprovalDecision(approver_user_id)

    decided_at = datetime.now(timezone.utc)
    comment = (decision_comment or "").strip() or None

    with get_connection() as connection:
        try:
            with connection:
                with connection.cursor(row_factory=dict_row) as cursor:
                    cursor.execute(GET_APPROVAL_SQL, (approval_id,))
                    existing = cursor.fetchone()
                    if existing is None:
                        raise ApprovalNotFound(approval_id)
                    if existing["status"] != "PENDING":
                        raise ApprovalAlreadyDecided(approval_id)

                    cursor.execute(
                        DECIDE_APPROVAL_SQL,
                        (status, reviewer_id, decided_at, comment, approval_id),
                    )
                    updated = cursor.fetchone()
                    if updated is None:
                        raise ApprovalAlreadyDecided(approval_id)

                    cursor.execute(
                        UPDATE_ORDER_SQL,
                        (status, decided_at, updated["order_id"]),
                    )
        except (
            ApprovalNotFound,
            ApprovalAlreadyDecided,
            InvalidApprovalDecision,
        ):
            raise

    return {
        "approval_id": str(approval_id),
        "order_id": updated["order_id"],
        "status": status,
        "approver_user_id": reviewer_id,
        "decided_at": decided_at.isoformat(),
    }


def decide_approval(
    approval_id: str,
    user_id: str,
    decision: str,
    decision_comment: str | None = None,
) -> dict:
    status = (decision or "").strip().upper()
    if status not in DECISION_STATUSES:
        raise InvalidApprovalDecision(decision)

    approver = require_reviewer(user_id)
    return record_approval_decision(
        approval_id,
        status,
        approver["user_id"],
        decision_comment,
    )
