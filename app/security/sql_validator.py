"""SQLGlot validation for a single SELECT against public.users."""

from __future__ import annotations

import logging

import sqlglot
from sqlglot import exp

from app.security.schema_catalog import APPROVED_SCHEMA, APPROVED_TABLES, columns_for
from app.security.sql_errors import SqlAccessDenied, SqlValidationError

logger = logging.getLogger(__name__)

DIALECT = "postgres"
APPROVED_TABLE = APPROVED_TABLES[0]

def _exp_types(*names: str) -> tuple:
    found = []
    for name in names:
        cls = getattr(exp, name, None)
        if cls is not None:
            found.append(cls)
    return tuple(found)


_FORBIDDEN_ROOTS = _exp_types(
    "Delete",
    "Update",
    "Insert",
    "Drop",
    "Create",
    "Alter",
    "Merge",
    "Command",
    "Grant",
    "Transaction",
    "Set",
    "Copy",
    "Analyze",
    "Union",
    "Except",
    "Intersect",
    "Join",
    "Lateral",
    "TableSample",
    "Pivot",
    "Unpivot",
    "Into",
    "TruncateTable",
    "Truncate",
)
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_ls_dir",
        "pg_read_binary_file",
        "dblink",
        "lo_import",
        "lo_export",
        "lo_get",
        "pg_terminate_backend",
        "pg_reload_conf",
        "query_to_xml",
        "current_setting",
        "set_config",
    }
)
_OPERATOR_FUNCTIONS = frozenset(
    {
        "and",
        "or",
        "not",
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "is",
        "in",
        "like",
        "ilike",
        "between",
        "dot",
    }
)
_ALLOWED_FUNCTIONS = frozenset(
    {
        "lower",
        "upper",
        "trim",
        "btrim",
        "ltrim",
        "rtrim",
        "length",
        "char_length",
        "character_length",
        "substring",
        "substr",
        "concat",
        "concat_ws",
        "coalesce",
        "nullif",
        "left",
        "right",
        "replace",
        "greatest",
        "least",
        "cast",
        "now",
        "current_date",
        "current_timestamp",
        "date_trunc",
        "age",
        "round",
        "abs",
        "count",
        "min",
        "max",
        "avg",
        "sum",
    }
)


def parse_sql(sql: str) -> exp.Expression:
    text = (sql or "").strip()
    if not text:
        raise SqlValidationError("This query is not allowed.")
    try:
        statements = [
            item for item in sqlglot.parse(text, dialect=DIALECT) if item is not None
        ]
    except sqlglot.errors.ParseError as exc:
        logger.info("sql validation parse failed error=%s", exc.__class__.__name__)
        raise SqlValidationError("This query is not allowed.") from exc
    except Exception as exc:
        logger.info("sql validation failed error=%s", exc.__class__.__name__)
        raise SqlValidationError("This query is not allowed.") from exc
    if len(statements) != 1:
        raise SqlValidationError("This query is not allowed.")
    return statements[0]


def validate_select(
    sql: str,
    *,
    schema: dict[str, tuple[str, ...]] | None = None,
) -> exp.Select:
    """Parse and accept exactly one SELECT from an approved table. Never executes SQL."""
    tree = parse_sql(sql)
    if not isinstance(tree, exp.Select):
        raise SqlValidationError("This query is not allowed.")
    _reject_unsafe_nodes(tree)
    _reject_unapproved_tables(tree)
    _reject_unknown_columns(tree, schema)
    _reject_unsafe_functions(tree)
    _reject_user_id_uuid_casts(tree)
    if tree.find(exp.With) or tree.find(exp.Subquery) or tree.args.get("with") or tree.args.get("with_"):
        raise SqlValidationError("This query is not allowed.")
    if tree.args.get("from_") is None and tree.args.get("from") is None:
        raise SqlValidationError("This query is not allowed.")
    return tree


def table_name(node: exp.Table) -> str:
    return str(node.name or "").strip().casefold()


def table_schema(node: exp.Table) -> str:
    return str(node.db or "").strip().casefold()


def approved_table(node: exp.Table) -> bool:
    if table_name(node) != APPROVED_TABLE:
        return False
    schema = table_schema(node)
    return schema in {"", APPROVED_SCHEMA}


def is_star(expression: exp.Expression) -> bool:
    if isinstance(expression, exp.Star):
        return True
    if isinstance(expression, exp.Column) and isinstance(expression.this, exp.Star):
        return True
    return False


def referenced_columns(
    node: exp.Expression | None,
    *,
    table_columns: tuple[str, ...] | None = None,
) -> set[str]:
    found: set[str] = set()
    if node is None:
        return found
    star_columns = table_columns or ()
    if is_star(node) or node.find(exp.Star):
        found.update(star_columns)
    for column in node.find_all(exp.Column):
        if is_star(column):
            found.update(star_columns)
            continue
        name = str(column.name or "").strip().casefold()
        if name:
            found.add(name)
    return found


def _reject_unsafe_nodes(tree: exp.Expression) -> None:
    for cls in _FORBIDDEN_ROOTS:
        if tree.find(cls):
            raise SqlValidationError("This query is not allowed.")
    locking = getattr(exp, "LockingClause", None) or getattr(exp, "Lock", None)
    if locking is not None and tree.find(locking):
        raise SqlValidationError("This query is not allowed.")


def _reject_unapproved_tables(tree: exp.Expression) -> None:
    tables = list(tree.find_all(exp.Table))
    if not tables:
        raise SqlValidationError("This query is not allowed.")
    for table in tables:
        if not approved_table(table):
            raise SqlValidationError("This query is not allowed.")


def _reject_unknown_columns(
    tree: exp.Expression,
    schema: dict[str, tuple[str, ...]] | None,
) -> None:
    try:
        allowed = set()
        for table in APPROVED_TABLES:
            allowed.update(columns_for(table, schema))
    except SqlAccessDenied as exc:
        raise SqlValidationError("This query is not allowed.") from exc
    if not allowed:
        raise SqlValidationError("This query is not allowed.")
    for column in tree.find_all(exp.Column):
        if is_star(column):
            continue
        name = str(column.name or "").strip().casefold()
        if name and name not in allowed:
            raise SqlValidationError("This query is not allowed.")


def _function_name(func: exp.Func) -> str:
    if isinstance(func, exp.Anonymous):
        return str(func.this or "").strip().casefold()
    return str(func.sql_name() or "").strip().casefold()


def _reject_unsafe_functions(tree: exp.Expression) -> None:
    for func in tree.find_all(exp.Func):
        name = _function_name(func)
        if not name:
            raise SqlValidationError("This query is not allowed.")
        if name in _OPERATOR_FUNCTIONS:
            continue
        if name in _FORBIDDEN_FUNCTIONS or name not in _ALLOWED_FUNCTIONS:
            raise SqlValidationError("This query is not allowed.")


def _is_uuid_type(dtype) -> bool:
    if dtype is None:
        return False
    this = getattr(dtype, "this", dtype)
    text = str(getattr(this, "name", None) or this or "").casefold()
    return "uuid" in text


def _reject_user_id_uuid_casts(tree: exp.Expression) -> None:
    """user_id is VARCHAR. Identity must not be recast to UUID."""
    for cast in tree.find_all(exp.Cast):
        if not _is_uuid_type(cast.args.get("to")):
            continue
        for column in cast.find_all(exp.Column):
            if str(column.name or "").strip().casefold() == "user_id":
                raise SqlValidationError("This query is not allowed.")
