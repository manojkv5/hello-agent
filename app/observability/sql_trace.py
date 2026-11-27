"""Console/SQL audit traces for Text-to-SQL. Never logs row values or secrets."""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

DASH = "-" * 60

_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)\b(ssn|password|secret|token|authorization|credential|ssn_last_four)\s*=\s*'[^']*'"
)
_TOKENISH = re.compile(r"(?i)^(bearer\s+|sk-|ghp_|eyj)")


def sanitize_sql(sql: str) -> str:
    """Return SQL safe to print. Does not alter the executed statement."""
    text = str(sql or "")
    text = _SENSITIVE_ASSIGNMENT.sub(lambda match: f"{match.group(1)}=[REDACTED]", text)
    return _SSN.sub("[REDACTED]", text)


def mask_param(value) -> str:
    if value is None:
        return "NULL"
    text = str(value)
    if _SSN.search(text) or _TOKENISH.search(text):
        return "[REDACTED]"
    lowered = text.casefold()
    if any(marker in lowered for marker in ("password", "secret", "token", "bearer")):
        return "[REDACTED]"
    return text


def mask_params(params) -> str:
    if params is None:
        return "-"
    if not isinstance(params, (list, tuple)):
        return mask_param(params)
    if not params:
        return "()"
    masked = ", ".join(mask_param(item) for item in params)
    return f"({masked})"


def _emit(title: str, lines: list[str] | None = None) -> str:
    block = ["", title, DASH, *(lines or [])]
    text = "\n".join(block)
    logger.info(text)
    print(text, flush=True)
    return text


def log_generated_sql(sql: str) -> str:
    return _emit("LLM GENERATED SQL", [sanitize_sql(sql)])


def log_rewritten_sql(sql: str, params=None) -> str:
    return _emit(
        "SQL AFTER SECURITY REWRITE",
        [sanitize_sql(sql), f"params: {mask_params(params)}"],
    )


def log_sql_sent_to_database(sql: str, params=None) -> str:
    return _emit(
        "SQL SENT TO DATABASE",
        [sanitize_sql(sql), f"params: {mask_params(params)}"],
    )


def log_execution_outcome(
    status: str,
    *,
    row_count: int | None = None,
    error_category: str | None = None,
    reason: str | None = None,
) -> str:
    lines = [f"outcome: {status}"]
    if row_count is not None:
        lines.append(f"row_count: {row_count}")
    if error_category:
        lines.append(f"error_category: {error_category}")
    if reason:
        lines.append(f"reason: {reason}")
    return _emit("DATABASE EXECUTION", lines)


def log_not_executed(*, error_category: str, reason: str, outcome: str = "DENIED") -> str:
    return _emit(
        "DATABASE EXECUTION: NOT EXECUTED",
        [
            f"outcome: {outcome}",
            f"error_category: {error_category}",
            f"reason: {reason}",
        ],
    )
