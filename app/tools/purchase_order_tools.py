"""LangChain tools for purchase-order lookup and creation."""

import json
import logging

from langchain.tools import tool
from psycopg import Error as PsycopgError

from app.services.agent.purchase_order_orchestration import (
    create_purchase_order_with_approval,
)
from app.services.agent.purchase_order_service import (
    EmployeeIdentityRequired,
    InvalidPurchaseOrderAmount,
    InvalidPurchaseOrderDescription,
    InvalidPurchaseOrderId,
    PurchaseOrderNotFound,
    get_purchase_order,
)
from app.services.user_service import UserInactive, UserNotFound

logger = logging.getLogger(__name__)


def _payload(**fields) -> str:
    return json.dumps(fields)


@tool
def get_purchase_order_details(order_id: str) -> str:
    """Look up a purchase order by order ID from PostgreSQL.

    Use this when the user asks about an existing purchase order, PO number,
    amount, description, status, or whether it can be auto-approved. Input is
    the order ID such as PO-1001. This tool does not create or update orders.
    """
    try:
        order = get_purchase_order(order_id)
    except InvalidPurchaseOrderId:
        return _payload(
            success=False,
            error_code="INVALID_INPUT",
            message="A purchase order ID is required.",
        )
    except PurchaseOrderNotFound:
        return _payload(
            success=False,
            error_code="ORDER_NOT_FOUND",
            message=f"No purchase order was found for {str(order_id).strip()}.",
        )
    except (PsycopgError, OSError, RuntimeError) as exc:
        logger.exception("Purchase order lookup failed for order_id=%s", order_id)
        return _payload(
            success=False,
            error_code="DATABASE_ERROR",
            message="The purchase order could not be retrieved because of a database error.",
            detail=str(exc.__class__.__name__),
        )

    return _payload(
        success=True,
        order=order,
        message=(
            "This order is eligible for automatic approval."
            if order["auto_approval_eligible"]
            else "This order requires human approval because the amount is $10,000 or more."
        ),
    )


@tool("create_purchase_order")
async def create_purchase_order_tool(description: str, amount: float) -> str:
    """Create a purchase order for the authenticated employee.

    Use this when the employee wants to submit a new purchase order and both
    description and amount are known. Do not invent a description or amount.
    The employee identity is taken from the backend request context, not from
    these arguments. Do not pass a user ID.
    """
    try:
        order = await create_purchase_order_with_approval(description, amount)
    except InvalidPurchaseOrderDescription:
        return _payload(
            success=False,
            error_code="INVALID_INPUT",
            message="A non-empty purchase order description is required.",
        )
    except InvalidPurchaseOrderAmount:
        return _payload(
            success=False,
            error_code="INVALID_INPUT",
            message="Amount must be a number greater than zero.",
        )
    except (EmployeeIdentityRequired, UserNotFound, UserInactive):
        return _payload(
            success=False,
            error_code="IDENTITY_ERROR",
            message="An authenticated employee is required to create a purchase order.",
        )
    except (PsycopgError, OSError, RuntimeError) as exc:
        logger.exception("Purchase order create failed")
        return _payload(
            success=False,
            error_code="DATABASE_ERROR",
            message="The purchase order could not be created because of a database error.",
            detail=str(exc.__class__.__name__),
        )

    if order["status"] == "APPROVED":
        message = (
            f"Purchase order {order['order_id']} was created and automatically approved."
        )
    else:
        message = (
            f"Purchase order {order['order_id']} was created and requires human approval."
        )
    return _payload(success=True, order=order, message=message)
