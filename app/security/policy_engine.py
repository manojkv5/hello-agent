"""Generic ALLOW/DENY evaluation from public.security_policies. Fail closed."""

from __future__ import annotations

import logging

from app.db import get_connection
from app.security.auth_logging import log_auth_event
from app.security.sql_errors import PolicyStoreUnavailable

logger = logging.getLogger(__name__)

LOAD_ACTIVE_POLICIES = """
SELECT role, resource, action, effect
FROM security_policies
WHERE is_active = TRUE
"""


def _norm(value) -> str:
    return str(value or "").strip()


def _norm_key(value) -> str:
    return _norm(value).casefold()


def _norm_effect(value) -> str:
    text = _norm(value).upper()
    if text in {"ALLOW", "DENY"}:
        return text
    return "DENY"


def load_active_policies() -> list[dict]:
    """Return active policy rows. Raises PolicyStoreUnavailable on database errors."""
    try:
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(LOAD_ACTIVE_POLICIES)
                columns = [column.name for column in cursor.description]
                rows = []
                for raw in cursor.fetchall() or []:
                    record = dict(zip(columns, raw))
                    rows.append(
                        {
                            "role": _norm(record.get("role")),
                            "resource": _norm(record.get("resource")),
                            "action": _norm(record.get("action")),
                            "effect": _norm_effect(record.get("effect")),
                        }
                    )
                return rows
    except PolicyStoreUnavailable:
        raise
    except Exception as exc:
        log_auth_event(
            "SQL_POLICY_STORE_UNAVAILABLE",
            logging.ERROR,
            error_category=exc.__class__.__name__,
            decision="DENY",
        )
        raise PolicyStoreUnavailable("Access denied.") from exc


def protected_resources(action: str = "read", policies: list[dict] | None = None) -> set[str]:
    """Resources that have at least one active policy for the action."""
    wanted = _norm_key(action)
    rows = policies if policies is not None else load_active_policies()
    found = set()
    for row in rows:
        if _norm_key(row.get("action")) != wanted:
            continue
        resource = _norm_key(row.get("resource"))
        if resource:
            found.add(resource)
    return found


def evaluate(
    role: str,
    resource: str,
    action: str = "read",
    *,
    policies: list[dict] | None = None,
) -> str:
    """Generic policy decision. Does not hardcode roles or column names."""
    return evaluate_policy(role, resource, action, policies=policies)


def evaluate_policy(
    role: str,
    resource: str,
    action: str = "read",
    *,
    policies: list[dict] | None = None,
) -> str:
    """Return ALLOW or DENY. Default DENY for protected resources with no matching row."""
    role_key = _norm_key(role)
    resource_key = _norm_key(resource)
    action_key = _norm_key(action)
    if not resource_key:
        return "DENY"
    try:
        rows = policies if policies is not None else load_active_policies()
    except PolicyStoreUnavailable:
        return "DENY"
    matching = [
        row
        for row in rows
        if _norm_key(row.get("role")) == role_key
        and _norm_key(row.get("resource")) == resource_key
        and _norm_key(row.get("action")) == action_key
    ]
    if matching:
        if any(row["effect"] == "DENY" for row in matching):
            return "DENY"
        if all(row["effect"] == "ALLOW" for row in matching):
            return "ALLOW"
        return "DENY"
    if resource_key in protected_resources(action, rows):
        return "DENY"
    return "ALLOW"


def column_is_allowed(
    role: str,
    table: str,
    column: str,
    action: str = "read",
    *,
    policies: list[dict] | None = None,
) -> bool:
    resource = f"{_norm(table).casefold()}.{_norm(column).casefold()}"
    return evaluate_policy(role, resource, action, policies=policies) == "ALLOW"
