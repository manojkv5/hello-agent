"""Coordinate Text-to-SQL: identity, generate, validate, rewrite, execute."""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app import identity
from app.security.sql_errors import SqlAccessDenied, SqlSecurityError, SqlValidationError
from app.security.sql_rewriter import rewrite_sql
from app.security.sql_validator import APPROVED_COLUMNS, APPROVED_SCHEMA, APPROVED_TABLE
from app.services.sql_execution_service import execute_authorized_sql

logger = logging.getLogger(__name__)

_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

_SCHEMA_PROMPT = (
    "You write PostgreSQL for a single approved table.\n"
    f"Table: {APPROVED_SCHEMA}.{APPROVED_TABLE}\n"
    "Columns: " + ", ".join(APPROVED_COLUMNS) + "\n"
    "Return exactly one SELECT statement. "
    "Do not use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, "
    "JOIN, UNION, CTE, or multiple statements. "
    "Do not query any other table. "
    "The application enforces which row the caller may see; do not try to "
    "select another person's row. "
    "Reply with SQL only."
)

_llm = None


def _model():
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    return _llm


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
        SystemMessage(content=_SCHEMA_PROMPT),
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
        raise SqlAccessDenied("Access denied.")
    rewritten, params = rewrite_sql(sql, role=role, user_id=user_id)
    payload = execute_authorized_sql(
        rewritten,
        params,
        user_id=user_id,
        role=role,
    )
    return {
        "success": True,
        "columns": payload["columns"],
        "rows": payload["rows"],
    }


async def answer_profile_question(question: str, llm=None) -> str:
    """End-to-end Text-to-SQL for the current authenticated user."""
    try:
        identity.get_current_user()
        sql = await generate_sql(question, llm=llm)
        result = run_authorized_sql(sql)
        return json.dumps(result, default=str)
    except SqlSecurityError:
        logger.info("text-to-sql denied error=SqlSecurityError")
        return json.dumps({"success": False, "error": "Access denied."})
    except Exception:
        logger.exception("text-to-sql failed")
        return json.dumps({"success": False, "error": "Access denied."})
