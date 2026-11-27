"""Execute only rewritten, parameterized SELECT statements."""

from __future__ import annotations

import logging
import os

from app.db import connect
from app.observability.sql_trace import (
    log_execution_outcome,
    log_not_executed,
    log_sql_sent_to_database,
)
from app.security.auth_logging import log_auth_event
from app.security.sql_errors import (
    SqlAccessDenied,
    SqlExecutionError,
    SqlValidationError,
)
from app.security.sql_rewriter import MAX_ROWS
from app.security.sql_validator import validate_select

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_MS = 3000


def _timeout_ms() -> int:
    raw = os.getenv("SQL_QUERY_TIMEOUT_MS", str(DEFAULT_TIMEOUT_MS))
    try:
        return max(100, int(raw))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_MS


def _connect():
    readonly_user = os.getenv("DB_READONLY_USER", "").strip()
    if not readonly_user:
        return connect()
    from app.db import load_connection_settings

    settings = load_connection_settings()
    settings["user"] = readonly_user
    password = os.getenv("DB_READONLY_PASSWORD")
    if password:
        settings["password"] = password
    return connect(settings)


def execute_authorized_sql(
    sql: str,
    params: tuple,
    *,
    user_id: str,
    role: str,
    max_rows: int = MAX_ROWS,
) -> dict:
    """Run validated SQL with a trusted user_id bind parameter. Does not log row values."""
    if not str(user_id or "").strip():
        log_not_executed(
            error_category="SqlAccessDenied",
            reason="missing_trusted_identity",
        )
        raise SqlAccessDenied("Access denied.")
    if not isinstance(params, tuple) or "%s" not in (sql or ""):
        log_not_executed(
            error_category="SqlAccessDenied",
            reason="missing_parameter_placeholder",
        )
        raise SqlAccessDenied("Access denied.")
    try:
        validate_select(sql.replace("%s", "'x'"))
    except SqlValidationError:
        log_auth_event(
            "SQL_VALIDATION_DENIED",
            logging.WARNING,
            user_id=user_id,
            role=role,
            reason="rewritten_sql_invalid",
            decision="DENY",
        )
        log_not_executed(
            error_category="SqlValidationError",
            reason="rewritten_sql_invalid",
        )
        raise

    timeout_ms = _timeout_ms()
    limit = max(1, int(max_rows))
    columns: list[str] = []
    rows: list[dict] = []
    try:
        connection = _connect()
    except Exception as exc:
        log_auth_event(
            "SQL_EXECUTE_DENIED",
            logging.ERROR,
            user_id=user_id,
            role=role,
            error_category=exc.__class__.__name__,
            decision="DENY",
        )
        log_not_executed(
            error_category=exc.__class__.__name__,
            reason="database_connect_failed",
            outcome="FAILED",
        )
        raise SqlExecutionError("Access denied.") from exc
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                try:
                    cursor.execute("SET LOCAL default_transaction_read_only = on")
                except Exception:
                    pass
                log_sql_sent_to_database(sql, params)
                cursor.execute(sql, params)
                description = cursor.description or []
                columns = [str(item.name) for item in description]
                fetched = cursor.fetchmany(limit)
                for raw in fetched:
                    rows.append(dict(zip(columns, raw)))
    except SqlAccessDenied:
        raise
    except SqlValidationError:
        raise
    except SqlExecutionError:
        raise
    except Exception as exc:
        log_auth_event(
            "SQL_EXECUTE_DENIED",
            logging.ERROR,
            user_id=user_id,
            role=role,
            error_category=exc.__class__.__name__,
            decision="DENY",
        )
        log_execution_outcome(
            "FAILED",
            error_category=exc.__class__.__name__,
            reason="database_execute_failed",
        )
        raise SqlExecutionError("Access denied.") from exc
    finally:
        try:
            connection.close()
        except Exception:
            pass

    log_auth_event(
        "SQL_EXECUTED",
        user_id=user_id,
        role=role,
        columns=",".join(columns) or "-",
        row_count=len(rows),
        decision="ALLOW",
    )
    log_execution_outcome("SUCCESS", row_count=len(rows))
    logger.info(
        "sql executed user_id=%s role=%s columns=%s row_count=%s",
        user_id,
        role,
        ",".join(columns),
        len(rows),
    )
    return {"columns": columns, "rows": _public_rows(rows, columns)}


def _json_value(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _public_rows(rows: list[dict], columns: list[str]) -> list[dict]:
    """Return JSON-safe rows. Callers must not log this structure."""
    public = []
    for row in rows:
        item = {}
        for column in columns:
            key = str(column)
            item[key] = _json_value(row.get(key))
        public.append(item)
    return public
