"""Turn authorized query_user_profile JSON into user-facing text. No SQL."""

from __future__ import annotations

import json
import re

DENIED_MESSAGE = (
    "This profile request was denied or could not be completed. "
    "No account fields are available."
)
EMPTY_MESSAGE = "No profile fields were returned for this request."
INVALID_MESSAGE = "This profile request could not be completed."

_SQL_FENCE = re.compile(r"```(?:sql|postgresql|postgres)?\s*[\s\S]*?```", re.IGNORECASE)
_SELECT_BLOCK = re.compile(
    r"(?:^|\n)\s*SELECT\b[\s\S]*?(?:;|(?=\n\S)|\Z)",
    re.IGNORECASE,
)


def format_profile_tool_result(raw: str) -> str:
    """Render only authorized columns/values. Never include SQL or extra fields."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        return INVALID_MESSAGE
    if not isinstance(data, dict) or not data.get("success"):
        return DENIED_MESSAGE
    columns = [str(name) for name in (data.get("columns") or []) if str(name).strip()]
    rows = data.get("rows") or []
    if not columns or not isinstance(rows, list) or not rows:
        return EMPTY_MESSAGE
    lines = ["Account profile:"]
    for row in rows:
        if not isinstance(row, dict):
            continue
        for column in columns:
            if column not in row:
                continue
            value = row.get(column)
            lines.append(f"- {column}: {'' if value is None else value}")
    if len(lines) == 1:
        return EMPTY_MESSAGE
    return "\n".join(lines)


def strip_sql_from_user_text(text: str) -> str:
    """Remove SQL fences and SELECT statements from a user-facing answer."""
    cleaned = _SQL_FENCE.sub("", text or "")
    cleaned = _SELECT_BLOCK.sub("\n", cleaned)
    lines = [line.rstrip() for line in cleaned.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    compact = []
    blank = False
    for line in lines:
        if not line.strip():
            if not blank:
                compact.append("")
            blank = True
            continue
        compact.append(line)
        blank = False
    return "\n".join(compact).strip()
