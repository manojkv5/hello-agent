"""Approved-table column metadata from information_schema. Not a policy table."""

from __future__ import annotations

from app.db import get_connection
from app.security.sql_errors import SqlAccessDenied

APPROVED_SCHEMA = "public"
APPROVED_TABLES = ("users",)
APPROVED_TABLE = APPROVED_TABLES[0]

def _list_approved_columns_sql() -> str:
    placeholders = ", ".join(["%s"] * len(APPROVED_TABLES))
    return f"""
SELECT table_name, column_name
FROM information_schema.columns
WHERE table_schema = %s
  AND table_name IN ({placeholders})
ORDER BY table_name, ordinal_position
"""


def load_approved_schema() -> dict[str, tuple[str, ...]]:
    """Return {table: ordered columns} for approved tables. Fail closed on errors."""
    try:
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    _list_approved_columns_sql(),
                    (APPROVED_SCHEMA, *APPROVED_TABLES),
                )
                grouped: dict[str, list[str]] = {name: [] for name in APPROVED_TABLES}
                for table_name, column_name in cursor.fetchall() or []:
                    table = str(table_name or "").strip().casefold()
                    column = str(column_name or "").strip().casefold()
                    if table in grouped and column and column not in grouped[table]:
                        grouped[table].append(column)
                schema = {
                    table: tuple(columns)
                    for table, columns in grouped.items()
                    if columns
                }
    except SqlAccessDenied:
        raise
    except Exception as exc:
        raise SqlAccessDenied("Access denied.") from exc
    if "users" not in schema:
        raise SqlAccessDenied("Access denied.")
    return schema


def columns_for(table: str, schema: dict[str, tuple[str, ...]] | None = None) -> tuple[str, ...]:
    catalog = schema if schema is not None else load_approved_schema()
    return catalog.get(str(table or "").strip().casefold(), ())
