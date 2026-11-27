"""Request-scoped, human-readable console layout for security events.

Structured `event=` lines stay on the Python logger. This module only formats
the terminal. State lives in a ContextVar so concurrent requests do not share
a buffer.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field

BAR = "=" * 60
DASH = "-" * 60
_LABEL_WIDTH = 22
_SKIP_FIELD_KEYS = frozenset(
    {"args", "arguments", "question", "content", "payload", "headers", "token"}
)
_TERMINAL_WITHOUT_CHAT_METRICS = frozenset(
    {
        "REQUEST_COMPLETE",
        "THREAD_ACCESS_ALLOWED",
        "THREAD_ACCESS_DENIED",
        "THREAD_LOOKUP_FAILED",
        "TOOL_EXECUTION",
        "TOOL_AUTH_DENIED",
        "AUTH_DATABASE_ERROR",
    }
)


@dataclass
class _RequestConsoleBuffer:
    correlation_id: str
    events: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    sections_printed: bool = False
    flushed: bool = False


_buffer: ContextVar[_RequestConsoleBuffer | None] = ContextVar(
    "security_console_buffer", default=None
)


def _row(label: str, value) -> str:
    text = "-" if value is None or value == "" else str(value)
    return f"{label:<{_LABEL_WIDTH}}{text}"


def _format_tool_list(value: str) -> str:
    text = str(value or "").strip()
    if not text or text in {"-", "empty"}:
        return text or "-"
    parts = []
    for item in text.split(","):
        item = item.strip()
        if ":" in item:
            name, source = item.split(":", 1)
            parts.append(f"{name} ({source})")
        else:
            parts.append(item)
    return ", ".join(parts) if parts else "-"


def _indicator(value: str) -> str:
    raw = str(value or "").strip()
    key = raw.upper().replace(" ", "_")
    mapping = {
        "ALLOW": "ALLOW",
        "ALLOW_PROFILE": "ALLOW",
        "SUCCESS": "SUCCESS",
        "TRUE": "ACTIVE",
        "HIT": "HIT",
        "DENY": "DENY",
        "DENY_ALL": "DENY",
        "FAIL_CLOSED": "FAILED",
        "FAILURE": "FAILED",
        "FAILED": "FAILED",
        "FALSE": "INACTIVE",
        "MISS": "MISS",
        "CHECK": "CHECK",
    }
    return mapping.get(key, raw or "-")


def _first(events: list[tuple[str, dict[str, str]]], name: str) -> dict[str, str] | None:
    for event, fields in events:
        if event == name:
            return fields
    return None


def _last(events: list[tuple[str, dict[str, str]]], name: str) -> dict[str, str] | None:
    found = None
    for event, fields in events:
        if event == name:
            found = fields
    return found


def _all(events: list[tuple[str, dict[str, str]]], names: set[str]) -> list[tuple[str, dict[str, str]]]:
    return [(event, fields) for event, fields in events if event in names]


def _field(fields: dict[str, str] | None, *keys: str, default: str = "-") -> str:
    if not fields:
        return default
    for key in keys:
        value = fields.get(key)
        if value not in (None, "", "-"):
            return str(value)
    return default


def tool_execution_status(events: list[tuple[str, dict[str, str]]]) -> str:
    """LLM did not request tools: NOT_REQUESTED. Never treat that as FAILED."""
    denied = _all(events, {"TOOL_AUTH_DENIED"})
    executions = _all(events, {"TOOL_EXECUTION"})
    if denied:
        return "DENIED"
    if executions:
        if any(
            _field(fields, "result").lower() in {"failure", "failed"}
            for _event, fields in executions
        ):
            return "FAILED"
        return "SUCCESS"
    return "NOT_REQUESTED"


def _auth_status(events: list[tuple[str, dict[str, str]]]) -> str:
    auth_user = _last(events, "AUTH_USER")
    if auth_user:
        return _indicator(_field(auth_user, "is_active"))
    _user, _role, _thread, active = _trusted_identity()
    return active or "-"


def _tool_authorization_status(events: list[tuple[str, dict[str, str]]]) -> str:
    if _last(events, "AUTH_DATABASE_ERROR") or _all(events, {"TOOL_AUTH_DENIED"}):
        return "DENY"
    perms = _last(events, "AUTH_PERMISSIONS")
    if not perms:
        return "-"
    return _indicator(_field(perms, "decision"))


def _ownership_status(events: list[tuple[str, dict[str, str]]]) -> str:
    if _last(events, "THREAD_LOOKUP_FAILED") or _last(events, "THREAD_ACCESS_DENIED"):
        return "DENY"
    if _last(events, "THREAD_ACCESS_ALLOWED"):
        return "ALLOW"
    return "-"


def _execution_status(events: list[tuple[str, dict[str, str]]]) -> str:
    complete = _last(events, "REQUEST_COMPLETE")
    tool_status = tool_execution_status(events)
    if (
        _last(events, "THREAD_ACCESS_DENIED")
        or _last(events, "THREAD_LOOKUP_FAILED")
        or _last(events, "AUTH_DATABASE_ERROR")
        or tool_status in {"DENIED", "FAILED"}
        or (complete and _field(complete, "result").lower() in {"failure", "failed"})
    ):
        return "FAILED"
    return "SUCCESS"


def _normalize_answer_quality(value: str | None) -> str:
    raw = str(value or "NOT_EVALUATED").strip().upper()
    if raw in {"PASS", "FAIL", "NOT_EVALUATED"}:
        return raw
    return "NOT_EVALUATED"


def _overall_status(
    events: list[tuple[str, dict[str, str]]],
    *,
    answer_quality: str = "NOT_EVALUATED",
) -> str:
    quality = _normalize_answer_quality(answer_quality)
    if quality == "FAIL" or _execution_status(events) == "FAILED":
        return "FAILED"
    return "SUCCESS"


def _trusted_identity() -> tuple[str, str, str, str]:
    """Identity from request ContextVars, never from a frontend query parameter."""
    try:
        from app import identity

        user = identity.current_user.get()
        thread_id = identity.get_current_thread_id()
    except Exception:
        return "-", "-", "-", ""
    if not isinstance(user, dict):
        return "-", "-", str(thread_id or "-") if thread_id else "-", ""
    user_id = str(user.get("user_id") or "").strip() or "-"
    role = str(user.get("role") or "").strip() or "-"
    active = user.get("is_active")
    if active is True:
        active_label = "ACTIVE"
    elif active is False:
        active_label = "INACTIVE"
    else:
        active_label = ""
    return user_id, role, str(thread_id or "").strip() or "-", active_label


def _identity_fields(events: list[tuple[str, dict[str, str]]]) -> tuple[str, str, str]:
    auth_user = _last(events, "AUTH_USER")
    auth_perms = _last(events, "AUTH_PERMISSIONS")
    complete = _last(events, "REQUEST_COMPLETE")
    thread_allowed = _last(events, "THREAD_ACCESS_ALLOWED")
    thread_denied = _last(events, "THREAD_ACCESS_DENIED")
    thread_check = _last(events, "THREAD_ACCESS_CHECK")
    trusted_user, trusted_role, trusted_thread, _active = _trusted_identity()
    user_id = _field(
        auth_user,
        "user_id",
        default=_field(
            complete,
            "user_id",
            default=_field(thread_check, "requester_user_id", default=trusted_user),
        ),
    )
    role = _field(auth_user, "role", default=_field(auth_perms, "role", default=trusted_role))
    thread_id = _field(
        thread_allowed,
        "thread_id",
        default=_field(
            thread_denied,
            "thread_id",
            default=_field(
                thread_check,
                "thread_id",
                default=_field(complete, "thread_id", default=trusted_thread),
            ),
        ),
    )
    return user_id, role, thread_id


def render_security_sections(
    correlation_id: str, events: list[tuple[str, dict[str, str]]]
) -> str:
    """Sections 1-5 only. REQUEST START and REQUEST SUMMARY are printed elsewhere."""
    auth_user = _last(events, "AUTH_USER")
    auth_perms = _last(events, "AUTH_PERMISSIONS")
    db_error = _last(events, "AUTH_DATABASE_ERROR")
    graph = _last(events, "GRAPH_PROFILE")
    thread_allowed = _last(events, "THREAD_ACCESS_ALLOWED")
    thread_denied = _last(events, "THREAD_ACCESS_DENIED")
    thread_lookup = _last(events, "THREAD_LOOKUP_FAILED")
    thread_check = _last(events, "THREAD_ACCESS_CHECK")
    tools = _all(events, {"TOOL_EXECUTION", "TOOL_AUTH_DENIED"})
    config_warnings = _all(events, {"AUTH_CONFIG_WARNING"})
    user_id, role, thread_id = _identity_fields(events)

    lines = ["", "1. USER AUTHENTICATION", DASH]
    if auth_user:
        lines.append(_row("User ID", _field(auth_user, "user_id", default=user_id)))
        lines.append(_row("Role", _field(auth_user, "role", default=role)))
        lines.append(_row("Active", _indicator(_field(auth_user, "is_active"))))
    else:
        lines.append(_row("Status", "-"))

    lines.extend(["", "2. TOOL PERMISSIONS", DASH])
    if db_error:
        lines.append(_row("Decision", _indicator(_field(db_error, "decision"))))
        lines.append(_row("Reason", _field(db_error, "error_category", "reason")))
    elif auth_perms:
        lines.append(
            _row("Permitted tools", _format_tool_list(_field(auth_perms, "permitted_tools")))
        )
        lines.append(_row("Decision", _indicator(_field(auth_perms, "decision"))))
        lines.append(_row("Role", _field(auth_perms, "role")))
    else:
        lines.append(_row("Status", "-"))
    for _event, warning in config_warnings:
        lines.append(
            _row(
                "Warning",
                f"{_field(warning, 'issue')} tool={_field(warning, 'tool', 'tool_name')}",
            )
        )

    lines.extend(["", "3. GRAPH PROFILE", DASH])
    if graph:
        lines.append(_row("Cache", _indicator(_field(graph, "graph_cache"))))
        lines.append(_row("Bound tools", _field(graph, "bound_tools")))
        lines.append(_row("Profile", _field(graph, "permission_profile")))
    else:
        lines.append(_row("Status", "-"))

    lines.extend(["", "4. CONVERSATION SECURITY", DASH])
    thread = thread_allowed or thread_denied or thread_lookup or thread_check
    if thread:
        lines.append(_row("Thread ID", thread_id))
        owner = _field(thread_allowed or thread_denied, "owner_user_id", default="")
        if owner:
            lines.append(_row("Owner", owner))
        if thread_lookup:
            lines.append(_row("Decision", _indicator(_field(thread_lookup, "decision"))))
            lines.append(_row("Reason", _field(thread_lookup, "reason")))
        elif thread_denied:
            lines.append(_row("Decision", _indicator(_field(thread_denied, "decision"))))
            lines.append(_row("Reason", _field(thread_denied, "reason")))
        elif thread_allowed:
            lines.append(_row("Decision", _indicator(_field(thread_allowed, "decision"))))
        else:
            lines.append(_row("Decision", _indicator(_field(thread_check, "decision"))))
    else:
        lines.append(_row("Status", "-"))

    lines.extend(["", "5. TOOL EXECUTION", DASH])
    lines.append(_row("Status", tool_execution_status(events)))
    if tools:
        for index, (event, fields) in enumerate(tools):
            if index:
                lines.append(DASH)
            lines.append(_row("Tool", _field(fields, "tool_name", "tool")))
            lines.append(_row("Source", _field(fields, "source")))
            lines.append(_row("Decision", _indicator(_field(fields, "decision"))))
            if event == "TOOL_EXECUTION":
                duration = _field(fields, "duration_ms")
                if duration != "-":
                    lines.append(_row("Duration", f"{duration} ms"))
                lines.append(_row("Result", _indicator(_field(fields, "result"))))
            else:
                lines.append(_row("Reason", _field(fields, "reason")))
    return "\n".join(lines)


def _rag_retrieval_status(kb_search_calls: int | None) -> str:
    count = int(kb_search_calls or 0)
    if count <= 0:
        return "NOT_REQUESTED"
    return f"SUCCESS ({count} search_knowledge_base)"


def render_request_summary(
    correlation_id: str,
    events: list[tuple[str, dict[str, str]]],
    *,
    total_ms: float | str | None = None,
    llm_calls: int | None = None,
    extra_rows: list[tuple[str, str]] | None = None,
    answer_quality: str | None = None,
    kb_search_calls: int | None = None,
) -> str:
    """Single end-of-request summary. total_ms is HTTP request duration, not agent time."""
    user_id, role, thread_id = _identity_fields(events)
    quality = _normalize_answer_quality(answer_quality)
    execution = _execution_status(events)
    lines = ["", "REQUEST SUMMARY", BAR]
    lines.append(_row("Request ID", correlation_id))
    lines.append(_row("User ID", user_id))
    lines.append(_row("Role", role))
    lines.append(_row("Thread ID", thread_id))
    lines.append(_row("Authentication", _auth_status(events)))
    lines.append(_row("Tool authorization", _tool_authorization_status(events)))
    lines.append(_row("Conversation ownership", _ownership_status(events)))
    lines.append(_row("Application tools", tool_execution_status(events)))
    lines.append(_row("RAG retrieval", _rag_retrieval_status(kb_search_calls)))
    lines.append(_row("search_knowledge_base", str(int(kb_search_calls or 0))))
    lines.append(_row("LLM calls", "-" if llm_calls is None else str(llm_calls)))
    if total_ms is None or total_ms == "":
        lines.append(_row("Total duration", "-"))
    else:
        try:
            lines.append(_row("Total duration", f"{float(total_ms):.1f} ms"))
        except (TypeError, ValueError):
            lines.append(_row("Total duration", f"{total_ms} ms"))
    lines.append(_row("Execution status", execution))
    lines.append(_row("Answer quality", quality))
    lines.append(
        _row("Overall status", _overall_status(events, answer_quality=quality))
    )
    for label, value in extra_rows or []:
        lines.append(_row(label, value))
    lines.append(BAR)
    return "\n".join(lines)


def render_console_report(
    correlation_id: str,
    events: list[tuple[str, dict[str, str]]],
    *,
    total_ms: float | str | None = None,
    llm_calls: int | None = None,
) -> str:
    """Sections 1-5 plus one REQUEST SUMMARY. Does not log or print."""
    return "\n".join(
        [
            render_security_sections(correlation_id, events),
            render_request_summary(
                correlation_id,
                events,
                total_ms=total_ms,
                llm_calls=llm_calls,
            ),
        ]
    )


def _ensure_buffer(correlation_id: str) -> _RequestConsoleBuffer:
    current = _buffer.get()
    if current is None or current.flushed or current.correlation_id != correlation_id:
        current = _RequestConsoleBuffer(correlation_id=correlation_id)
        _buffer.set(current)
    return current


def _print_sections(buf: _RequestConsoleBuffer) -> None:
    if buf.sections_printed or not buf.events:
        return
    buf.sections_printed = True
    print(render_security_sections(buf.correlation_id, buf.events), flush=True)


def finish_console_report(
    *,
    total_ms: float | None = None,
    llm_calls: int | None = None,
    extra_rows: list[tuple[str, str]] | None = None,
    request_id: str | None = None,
    answer_quality: str | None = None,
    kb_search_calls: int | None = None,
) -> None:
    """Print one REQUEST SUMMARY using HTTP request duration. Call from request timing."""
    buf = _buffer.get()
    events = buf.events if buf is not None else []
    correlation = (
        buf.correlation_id if buf is not None else (request_id or "-")
    )
    if buf is not None:
        _print_sections(buf)
    print(
        render_request_summary(
            correlation,
            events,
            total_ms=total_ms,
            llm_calls=llm_calls,
            extra_rows=extra_rows,
            answer_quality=answer_quality,
            kb_search_calls=kb_search_calls,
        ),
        flush=True,
    )
    if buf is not None:
        buf.flushed = True
    _buffer.set(None)


def record_console_event(event: str, fields: dict, correlation_id: str) -> None:
    """Append a structured event to this request's console buffer and flush if complete."""
    safe_fields = {
        key: value
        for key, value in fields.items()
        if key not in _SKIP_FIELD_KEYS
    }
    buf = _ensure_buffer(correlation_id)
    buf.events.append((event, safe_fields))

    try:
        from app.observability.chat_metrics import current as current_metrics

        in_chat_request = current_metrics() is not None
    except Exception:
        in_chat_request = False
    if in_chat_request:
        if event == "REQUEST_COMPLETE":
            _print_sections(buf)
        return
    if event in _TERMINAL_WITHOUT_CHAT_METRICS:
        _print_sections(buf)
        print(render_request_summary(buf.correlation_id, buf.events), flush=True)
        buf.flushed = True
        _buffer.set(None)
