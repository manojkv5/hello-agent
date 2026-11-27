"""Policy-aware SQLGlot rewrite. Does not execute SQL."""

from __future__ import annotations

import logging

from sqlglot import exp

from app.security.auth_logging import log_auth_event
from app.security.policy_engine import column_is_allowed, load_active_policies
from app.security.sql_errors import PolicyStoreUnavailable, SqlAccessDenied
from app.security.sql_validator import (
    APPROVED_COLUMNS,
    APPROVED_TABLE,
    DIALECT,
    is_star,
    referenced_columns,
    validate_select,
)

logger = logging.getLogger(__name__)

TRUSTED_USER_SENTINEL = "TRUSTED_USER_SENTINEL"
MAX_ROWS = 20
_NON_PROJECTION_ARGS = ("where", "group", "having", "order", "qualify", "joins")


def rewrite_sql(
    sql: str,
    *,
    role: str,
    user_id: str,
    max_rows: int = MAX_ROWS,
) -> tuple[str, tuple]:
    """Return parameterized SELECT SQL and bind values. Identity is not taken from SQL."""
    trusted_user = str(user_id or "").strip()
    if not trusted_user:
        raise SqlAccessDenied("Access denied.")
    select = validate_select(sql)
    try:
        policies = load_active_policies()
    except PolicyStoreUnavailable:
        raise SqlAccessDenied("Access denied.")
    select = _expand_stars(select)
    _reject_denied_non_projection(select, role, policies)
    select = _project_authorized_columns(select, role, policies)
    select = _strip_user_id_filters(select)
    select = _inject_row_filter(select)
    select = _cap_limit(select, max_rows)
    rendered = select.sql(dialect=DIALECT)
    if TRUSTED_USER_SENTINEL not in rendered:
        raise SqlAccessDenied("Access denied.")
    parameterized = rendered.replace(f"'{TRUSTED_USER_SENTINEL}'", "%s")
    if "%s" not in parameterized:
        raise SqlAccessDenied("Access denied.")
    return parameterized, (trusted_user,)


def _expand_stars(select: exp.Select) -> exp.Select:
    expressions = []
    changed = False
    for item in select.expressions or []:
        if is_star(item):
            changed = True
            for name in APPROVED_COLUMNS:
                expressions.append(exp.column(name))
        else:
            expressions.append(item)
    if not changed:
        return select
    return select.select(*expressions, append=False)


def _reject_denied_non_projection(select: exp.Select, role: str, policies: list[dict]) -> None:
    for key in _NON_PROJECTION_ARGS:
        node = select.args.get(key)
        if node is None:
            continue
        for column in referenced_columns(node):
            if not column_is_allowed(
                role, APPROVED_TABLE, column, policies=policies
            ):
                log_auth_event(
                    "SQL_COLUMN_DENIED",
                    logging.WARNING,
                    user_id="-",
                    role=role,
                    resource=f"{APPROVED_TABLE}.{column}",
                    action="read",
                    clause=key,
                    decision="DENY",
                )
                raise SqlAccessDenied("Access denied.")


def _project_authorized_columns(
    select: exp.Select, role: str, policies: list[dict]
) -> exp.Select:
    kept = []
    for item in select.expressions or []:
        columns = referenced_columns(item)
        if not columns:
            kept.append(item)
            continue
        denied = [
            column
            for column in columns
            if not column_is_allowed(role, APPROVED_TABLE, column, policies=policies)
        ]
        if denied:
            for column in denied:
                log_auth_event(
                    "SQL_COLUMN_DENIED",
                    logging.WARNING,
                    role=role,
                    resource=f"{APPROVED_TABLE}.{column}",
                    action="read",
                    clause="select",
                    decision="DENY",
                )
            continue
        for column in columns:
            log_auth_event(
                "SQL_COLUMN_ALLOWED",
                role=role,
                resource=f"{APPROVED_TABLE}.{column}",
                action="read",
                decision="ALLOW",
            )
        kept.append(item)
    if not kept:
        raise SqlAccessDenied("Access denied.")
    return select.select(*kept, append=False)


def _is_user_id_predicate(node: exp.Expression) -> bool:
    if not isinstance(node, (exp.EQ, exp.NEQ, exp.In, exp.Like, exp.ILike)):
        return False
    return any(
        str(column.name or "").casefold() == "user_id"
        for column in node.find_all(exp.Column)
    )


def _strip_user_id_filters(select: exp.Select) -> exp.Select:
    where = select.args.get("where")
    if where is None:
        return select

    def transformer(node):
        if _is_user_id_predicate(node):
            return exp.true()
        return node

    updated = where.transform(transformer)
    predicate = updated.this if isinstance(updated, exp.Where) else updated
    return _set_where(select, predicate)


def _set_where(select: exp.Select, predicate: exp.Expression | None) -> exp.Select:
    copy = select.copy()
    if predicate is None:
        copy.set("where", None)
        return copy
    if isinstance(predicate, exp.Where):
        copy.set("where", predicate)
        return copy
    copy.set("where", exp.Where(this=predicate))
    return copy


def _from_clause(select: exp.Select):
    return select.args.get("from_") or select.args.get("from")


def _from_alias(select: exp.Select) -> str | None:
    from_clause = _from_clause(select)
    if from_clause is None:
        return None
    source = from_clause.this
    alias = source.alias_or_name if source is not None else None
    text = str(alias or "").strip()
    return text or None


def _inject_row_filter(select: exp.Select) -> exp.Select:
    alias = _from_alias(select)
    column = exp.column("user_id", table=alias) if alias else exp.column("user_id")
    predicate = exp.EQ(
        this=column,
        expression=exp.Literal.string(TRUSTED_USER_SENTINEL),
    )
    existing = select.args.get("where")
    if existing is None:
        return select.where(predicate, copy=True)
    current = existing.this if isinstance(existing, exp.Where) else existing
    combined = exp.and_(current, predicate)
    return _set_where(select, combined)


def _cap_limit(select: exp.Select, max_rows: int) -> exp.Select:
    cap = max(1, int(max_rows))
    limit = select.args.get("limit")
    if limit is None:
        return select.limit(cap, copy=True)
    try:
        value = int(limit.expression.this)
    except Exception:
        return select.limit(cap, copy=True)
    if value > cap or value < 1:
        return select.limit(cap, copy=True)
    return select
