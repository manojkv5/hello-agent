"""Coordinate Text-to-SQL: identity, generate, validate, rewrite, execute."""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app import identity
from app.security.auth_logging import log_auth_event
from app.security.schema_catalog import APPROVED_SCHEMA, APPROVED_TABLE, columns_for, load_approved_schema
from app.security.sql_errors import (
    PolicyStoreUnavailable,
    SqlAccessDenied,
    SqlExecutionError,
    SqlSecurityError,
    SqlValidationError,
)
from app.observability.sql_trace import (
    log_generated_sql,
    log_not_executed,
    log_rewritten_sql,
)
from app.security.sql_rewriter import rewrite_sql
from app.services.sql_execution_service import execute_authorized_sql

logger = logging.getLogger(__name__)

_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_SAFE_USER_ERROR = "Access denied."
_SAFE_VALIDATION_ERROR = "This query is not allowed."

_llm = None


def _model():
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    return _llm


def _schema_prompt(schema: dict[str, tuple[str, ...]] | None = None) -> str:
    catalog = schema if schema is not None else load_approved_schema()
    columns = columns_for(APPROVED_TABLE, catalog)
    if not columns:
        raise SqlAccessDenied("Access denied.")
    return (
        "You write PostgreSQL SELECT queries for a single approved table.\n"
        f"Table: {APPROVED_SCHEMA}.{APPROVED_TABLE}\n"
        "Columns: " + ", ".join(columns) + "\n"
        "user_id is VARCHAR text (for example john or mary), never a UUID.\n"
        "Return exactly one SELECT statement. "
        "Do not use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, "
        "JOIN, UNION, CTE, or multiple statements. "
        "Do not query any other table.\n"
        "Do not use current_setting(), set_config(), session variables, "
        "or PostgreSQL identity/session functions.\n"
        "Do not generate a user_id filter to establish who is authenticated. "
        "Do not compare user_id to current_setting, session values, or a UUID. "
        "Do not cast user_id to UUID.\n"
        "Backend Python independently enforces the authenticated user's "
        "row-level filter with a parameterized predicate. "
        "Do not implement authorization, row security, or identity in SQL.\n"
        "For a broad or complete profile request (for example: show my profile, "
        "show my profile data, display my complete profile, what information do "
        "you have about me), SELECT every column listed above. "
        "Do not omit a listed column from a complete-profile query because you "
        "believe it is sensitive. Column permissions are enforced after SQL is "
        "generated.\n"
        "For a specific field request (for example: what is my email?), SELECT "
        "only the requested column or columns.\n"
        "Reply with SQL only."
    )


def extract_sql(raw) -> str:
    text = raw if isinstance(raw, str) else str(raw or "")
    match = _SQL_BLOCK.search(text)
    if match:
        return match.group(1).strip().rstrip(";")
    stripped = text.strip()
    if stripped.casefold().startswith("select") or stripped.casefold().startswith("with"):
        return stripped.rstrip(";")
    raise SqlValidationError("This query is not allowed.")


async def generate_sql(question: str, llm=None) -> str:
    prompt = [
        SystemMessage(content=_schema_prompt()),
        HumanMessage(content=question or ""),
    ]
    response = await (llm or _model()).ainvoke(prompt)
    content = getattr(response, "content", "")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return extract_sql(content)


def run_authorized_sql(sql: str, user: dict | None = None) -> dict:
    """Validate, rewrite, and execute SQL for the trusted request user."""
    principal = user if user is not None else identity.get_current_user()
    user_id = str((principal or {}).get("user_id") or "").strip()
    role = str((principal or {}).get("role") or "").strip()
    if not user_id or not role:
        log_not_executed(
            error_category="SqlAccessDenied",
            reason="missing_trusted_identity",
        )
        raise SqlAccessDenied("Access denied.")
    try:
        rewritten = rewrite_sql(sql, role=role, user_id=user_id)
    except SqlValidationError:
        log_not_executed(
            error_category="SqlValidationError",
            reason="sql_validation",
        )
        raise
    except PolicyStoreUnavailable:
        log_not_executed(
            error_category="PolicyStoreUnavailable",
            reason="policy_store_unavailable",
        )
        raise
    except SqlAccessDenied:
        log_not_executed(
            error_category="SqlAccessDenied",
            reason="policy_denied",
        )
        raise
    log_rewritten_sql(rewritten.sql, rewritten.params)
    payload = execute_authorized_sql(
        rewritten.sql,
        rewritten.params,
        user_id=user_id,
        role=role,
    )
    return {
        "success": True,
        "columns": payload["columns"],
        "rows": payload["rows"],
        "audit": {
            "allowed_columns": rewritten.allowed_columns,
            "denied_columns": rewritten.denied_columns,
            "decisions": rewritten.decisions,
        },
    }


def _safe_error_payload(message: str) -> str:
    return json.dumps({"success": False, "error": message})


async def answer_profile_question(question: str, llm=None) -> str:
    """End-to-end Text-to-SQL for the current authenticated user."""
    generated_sql = None
    try:
        identity.get_current_user()
        generated_sql = await generate_sql(question, llm=llm)
        log_generated_sql(generated_sql)
        result = run_authorized_sql(generated_sql)
        return json.dumps(
            {
                "success": result["success"],
                "columns": result["columns"],
                "rows": result["rows"],
            },
            default=str,
        )
    except SqlValidationError:
        log_auth_event(
            "SQL_VALIDATION_DENIED",
            logging.WARNING,
            reason="generated_sql_invalid",
            decision="DENY",
        )
        if generated_sql is None:
            log_not_executed(
                error_category="SqlValidationError",
                reason="generated_sql_invalid",
            )
        logger.info("text-to-sql rejected error=SqlValidationError")
        return _safe_error_payload(_SAFE_VALIDATION_ERROR)
    except PolicyStoreUnavailable:
        logger.info("text-to-sql denied error=PolicyStoreUnavailable")
        return _safe_error_payload(_SAFE_USER_ERROR)
    except SqlAccessDenied:
        logger.info("text-to-sql denied error=SqlAccessDenied")
        return _safe_error_payload(_SAFE_USER_ERROR)
    except SqlExecutionError:
        logger.info("text-to-sql failed error=SqlExecutionError")
        return _safe_error_payload(_SAFE_USER_ERROR)
    except SqlSecurityError:
        if generated_sql is None:
            log_not_executed(
                error_category="SqlSecurityError",
                reason="sql_security",
            )
        logger.info("text-to-sql denied error=SqlSecurityError")
        return _safe_error_payload(_SAFE_USER_ERROR)
    except Exception:
        if generated_sql is None:
            log_not_executed(
                error_category="Exception",
                reason="unexpected_failure",
            )
        logger.exception("text-to-sql failed")
        return _safe_error_payload(_SAFE_USER_ERROR)
