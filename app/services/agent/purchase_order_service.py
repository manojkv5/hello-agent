"""Purchase-order lookup and creation against PostgreSQL."""

from decimal import Decimal, InvalidOperation
from uuid import uuid4

from psycopg.rows import dict_row

from app import identity
from app.db import get_connection
from app.services.user_service import get_active_user

AUTO_APPROVAL_THRESHOLD = Decimal("10000")
MAX_DESCRIPTION_LENGTH = 255
PO_NUMBER_PREFIX = "PO-"
SEQUENCE_START = 1006
SEQUENCE_FLOOR = SEQUENCE_START - 1

GET_PURCHASE_ORDER_SQL = """
SELECT order_id, description, amount, status
FROM purchase_orders
WHERE order_id = %s
"""

CREATE_ORDER_ID_SEQUENCE_SQL = """
CREATE SEQUENCE IF NOT EXISTS purchase_order_id_seq START WITH 1006
"""

MAX_EXISTING_PO_NUMBER_SQL = """
SELECT MAX(CAST(SUBSTRING(order_id FROM 4) AS INTEGER)) AS max_po
FROM purchase_orders
WHERE order_id ~ '^PO-[0-9]+$'
"""

SEQUENCE_STATE_SQL = """
SELECT last_value, is_called FROM purchase_order_id_seq
"""

SET_SEQUENCE_VALUE_SQL = """
SELECT setval('purchase_order_id_seq', %s)
"""

NEXT_ORDER_ID_SQL = """
SELECT 'PO-' || nextval('purchase_order_id_seq')::text AS order_id
"""

INSERT_PURCHASE_ORDER_SQL = """
INSERT INTO purchase_orders (order_id, description, amount, status)
VALUES (%s, %s, %s, %s)
"""

INSERT_APPROVAL_REQUEST_SQL = """
INSERT INTO approval_requests (
    approval_id, order_id, employee_user_id, conversation_id, thread_id, status
)
VALUES (%s, %s, %s, %s, %s, 'PENDING')
"""


class PurchaseOrderNotFound(Exception):
    """Raised when order_id is not in purchase_orders."""


class InvalidPurchaseOrderId(Exception):
    """Raised when order_id is empty or not a string."""


class InvalidPurchaseOrderDescription(Exception):
    """Raised when description is missing or too long."""


class InvalidPurchaseOrderAmount(Exception):
    """Raised when amount is missing, not a number, or not greater than zero."""


class EmployeeIdentityRequired(Exception):
    """Raised when no authenticated employee is available."""


def is_auto_approval_eligible(amount) -> bool:
    """Orders below $10,000 are eligible for automatic approval."""
    return Decimal(str(amount)) < AUTO_APPROVAL_THRESHOLD


def order_status_for_amount(amount) -> str:
    if is_auto_approval_eligible(amount):
        return "APPROVED"
    return "APPROVAL_REQUIRED"


def _serialize_order(row: dict) -> dict:
    amount = Decimal(str(row["amount"]))
    eligible = is_auto_approval_eligible(amount)
    return {
        "order_id": row["order_id"],
        "description": row["description"],
        "amount": float(amount),
        "status": row["status"],
        "auto_approval_eligible": eligible,
        "approval_path": "automatic" if eligible else "human",
    }


def _validate_description(description) -> str:
    if not isinstance(description, str):
        raise InvalidPurchaseOrderDescription(description)
    text = description.strip()
    if not text:
        raise InvalidPurchaseOrderDescription(description)
    if len(text) > MAX_DESCRIPTION_LENGTH:
        raise InvalidPurchaseOrderDescription(description)
    return text


def _validate_amount(amount) -> Decimal:
    if amount is None or isinstance(amount, bool):
        raise InvalidPurchaseOrderAmount(amount)
    try:
        value = Decimal(str(amount))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise InvalidPurchaseOrderAmount(amount) from exc
    if value <= 0:
        raise InvalidPurchaseOrderAmount(amount)
    return value.quantize(Decimal("0.01"))


def _require_employee() -> dict:
    try:
        current = identity.get_current_user()
    except RuntimeError as exc:
        raise EmployeeIdentityRequired("authenticated employee") from exc
    return get_active_user(current["user_id"])


def get_purchase_order(order_id: str) -> dict:
    requested_id = (order_id or "").strip() if isinstance(order_id, str) else ""
    if not requested_id:
        raise InvalidPurchaseOrderId(order_id)

    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(GET_PURCHASE_ORDER_SQL, (requested_id,))
            row = cursor.fetchone()

    if row is None:
        raise PurchaseOrderNotFound(requested_id)
    return _serialize_order(row)


def _row_value(row, name: str, index: int):
    if row is None:
        return None
    if isinstance(row, dict):
        return row[name]
    return row[index]


def sequence_sync_last_value(
    max_existing_po: int | None,
    last_value: int | None,
    is_called: bool,
) -> int:
    """Last sequence value such that the next nextval() is not behind existing POs.

    A never-called sequence (is_called is false) has not issued last_value yet, so
    its high-water mark is last_value - 1. That keeps setup from skipping the
    start value or moving an already-advanced sequence backwards.
    """
    existing = SEQUENCE_FLOOR if max_existing_po is None else int(max_existing_po)
    if last_value is None or not is_called:
        sequence_mark = SEQUENCE_FLOOR if last_value is None else int(last_value) - 1
    else:
        sequence_mark = int(last_value)
    return max(SEQUENCE_FLOOR, existing, sequence_mark)


def ensure_purchase_order_id_sequence(cursor) -> None:
    """Create the sequence if needed and advance it, never rewind it."""
    cursor.execute(CREATE_ORDER_ID_SEQUENCE_SQL)
    cursor.execute(MAX_EXISTING_PO_NUMBER_SQL)
    max_existing_po = _row_value(cursor.fetchone(), "max_po", 0)
    cursor.execute(SEQUENCE_STATE_SQL)
    state = cursor.fetchone()
    last_value = _row_value(state, "last_value", 0)
    is_called = bool(_row_value(state, "is_called", 1))
    cursor.execute(
        SET_SEQUENCE_VALUE_SQL,
        (sequence_sync_last_value(max_existing_po, last_value, is_called),),
    )


def _next_order_id(cursor) -> str:
    cursor.execute(NEXT_ORDER_ID_SQL)
    row = cursor.fetchone()
    return row["order_id"]


def create_purchase_order(description: str, amount) -> dict:
    """Insert a purchase order and, when required, a pending approval request."""
    employee = _require_employee()
    text = _validate_description(description)
    value = _validate_amount(amount)
    status = order_status_for_amount(value)
    conversation_id = identity.get_current_conversation_id()
    approval = None

    with get_connection() as connection:
        with connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                order_id = _next_order_id(cursor)
                cursor.execute(
                    INSERT_PURCHASE_ORDER_SQL,
                    (order_id, text, value, status),
                )
                if status == "APPROVAL_REQUIRED":
                    approval_id = str(uuid4())
                    approval_thread_id = f"po-approval:{approval_id}"
                    cursor.execute(
                        INSERT_APPROVAL_REQUEST_SQL,
                        (
                            approval_id,
                            order_id,
                            employee["user_id"],
                            conversation_id or f"po-create-{order_id}",
                            approval_thread_id,
                        ),
                    )
                    approval = {
                        "approval_id": approval_id,
                        "status": "PENDING",
                        "thread_id": approval_thread_id,
                    }

    result = _serialize_order(
        {
            "order_id": order_id,
            "description": text,
            "amount": value,
            "status": status,
        }
    )
    result["employee_user_id"] = employee["user_id"]
    if approval:
        result["approval"] = approval
    return result
