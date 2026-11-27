"""Policy-aware SQLGlot rewrite. Column names come from schema and policies, not literals."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlglot import exp

from app.security.auth_logging import log_auth_event
from app.security.policy_engine import column_is_allowed, load_active_policies
from app.security.schema_catalog import columns_for, load_approved_schema
from app.security.sql_errors import PolicyStoreUnavailable, SqlAccessDenied
from app.security.sql_validator import (
    APPROVED_TABLE,
    DIALECT,
    is_star,
    referenced_columns,
    validate_select,
)

logger = logging.getLogger(__name__)

TRUSTED_USER_SENTINEL = "TRUSTED_USER_SENTINEL"
MAX_ROWS = 20
_NON_PROJECTION_ARGS = (
    "where",
    "group",
    "group_",
    "having",
    "order",
    "qualify",
    "joins",
)
_ROW_IDENTITY_COLUMN = "user_id"


@dataclass
class RewriteResult:
    sql: str
    params: tuple
    allowed_columns: list[str] = field(default_factory=list)
    denied_columns: list[str] = field(default_factory=list)
    decisions: list[dict[str, str]] = field(default_factory=list)


def rewrite_sql(
    sql: str,
    *,
    role: str,
    user_id: str,
    max_rows: int = MAX_ROWS,
    schema: dict[str, tuple[str, ...]] | None = None,
) -> RewriteResult:
    """Return parameterized SELECT SQL, binds, and an audit record without cell values."""
    trusted_user = str(user_id or "").strip()
    if not trusted_user:
        raise SqlAccessDenied("Access denied.")
    catalog = schema if schema is not None else load_approved_schema()
    select = validate_select(sql, schema=catalog)
    try:
        policies = load_active_policies()
    except PolicyStoreUnavailable:
        raise SqlAccessDenied("Access denied.")
    table_columns = columns_for(APPROVED_TABLE, catalog)
    if not table_columns:
        raise SqlAccessDenied("Access denied.")
    select = _expand_stars(select, table_columns)
    decisions: list[dict[str, str]] = []
    _reject_denied_non_projection(
        select, role, policies, table_columns, decisions
    )
    select, allowed, denied = _project_authorized_columns(
        select, role, policies, table_columns, decisions
    )
    select = _strip_identity_filters(select)
    select = _inject_row_filter(select)
    select = _cap_limit(select, max_rows)
    rendered = select.sql(dialect=DIALECT)
    if TRUSTED_USER_SENTINEL not in rendered:
        raise SqlAccessDenied("Access denied.")
    parameterized = rendered.replace(f"'{TRUSTED_USER_SENTINEL}'", "%s")
    if "%s" not in parameterized:
        raise SqlAccessDenied("Access denied.")
    return RewriteResult(
        sql=parameterized,
        params=(trusted_user,),
        allowed_columns=sorted(allowed),
        denied_columns=sorted(set(denied)),
        decisions=decisions,
    )


def _expand_stars(select: exp.Select, table_columns: tuple[str, ...]) -> exp.Select:
    expressions = []
    changed = False
    for item in select.expressions or []:
        if is_star(item):
            changed = True
            for name in table_columns:
                expressions.append(exp.column(name))
        else:
            expressions.append(item)
    if not changed:
        return select
    return select.select(*expressions, append=False)


def _record(
    decisions: list[dict[str, str]],
    *,
    role: str,
    column: str,
    clause: str,
    decision: str,
) -> None:
    resource = f"{APPROVED_TABLE}.{column}"
    decisions.append(
        {
            "role": role,
            "resource": resource,
            "action": "read",
            "clause": clause,
            "decision": decision,
        }
    )
    log_auth_event(
        "SQL_COLUMN_DENIED" if decision == "DENY" else "SQL_COLUMN_ALLOWED",
        logging.WARNING if decision == "DENY" else logging.INFO,
        role=role,
        resource=resource,
        action="read",
        clause=clause,
        decision=decision,
    )


def _reject_denied_non_projection(
    select: exp.Select,
    role: str,
    policies: list[dict],
    table_columns: tuple[str, ...],
    decisions: list[dict[str, str]],
) -> None:
    for key in _NON_PROJECTION_ARGS:
        node = select.args.get(key)
        if node is None:
            continue
        for column in referenced_columns(node, table_columns=table_columns):
            if column_is_allowed(role, APPROVED_TABLE, column, policies=policies):
                continue
            _record(
                decisions,
                role=role,
                column=column,
                clause=key,
                decision="DENY",
            )
            raise SqlAccessDenied("Access denied.")


def _project_authorized_columns(
    select: exp.Select,
    role: str,
    policies: list[dict],
    table_columns: tuple[str, ...],
    decisions: list[dict[str, str]],
) -> tuple[exp.Select, list[str], list[str]]:
    kept = []
    allowed: list[str] = []
    denied: list[str] = []
    for item in select.expressions or []:
        columns = referenced_columns(item, table_columns=table_columns)
        if not columns:
            kept.append(item)
            continue
        blocked = [
            column
            for column in columns
            if not column_is_allowed(role, APPROVED_TABLE, column, policies=policies)
        ]
        if blocked:
            denied.extend(blocked)
            for column in blocked:
                _record(
                    decisions,
                    role=role,
                    column=column,
                    clause="select",
                    decision="DENY",
                )
            continue
        allowed.extend(columns)
        for column in columns:
            _record(
                decisions,
                role=role,
                column=column,
                clause="select",
                decision="ALLOW",
            )
        kept.append(item)
    if not kept:
        raise SqlAccessDenied("Access denied.")
    return select.select(*kept, append=False), allowed, denied


def _is_identity_predicate(node: exp.Expression) -> bool:
    if not isinstance(node, (exp.EQ, exp.NEQ, exp.In, exp.Like, exp.ILike)):
        return False
    return any(
        str(column.name or "").casefold() == _ROW_IDENTITY_COLUMN
        for column in node.find_all(exp.Column)
    )


def _strip_identity_filters(select: exp.Select) -> exp.Select:
    where = select.args.get("where")
    if where is None:
        return select

    def transformer(node):
        if _is_identity_predicate(node):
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
    column = (
        exp.column(_ROW_IDENTITY_COLUMN, table=alias)
        if alias
        else exp.column(_ROW_IDENTITY_COLUMN)
    )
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
