"""Structured authorization logs using the existing Python logging module."""

from __future__ import annotations

import logging
import uuid
from contextvars import ContextVar

from app.observability.chat_metrics import current as current_metrics

logger = logging.getLogger("app.security.auth")

_correlation_id: ContextVar[str | None] = ContextVar(
    "auth_correlation_id", default=None
)


def _safe(value) -> str:
    if value is None or value == "":
        return "-"
    text = str(value).replace("\n", " ").replace("\r", " ")
    return text if text else "-"


def correlation_id() -> str:
    existing = _correlation_id.get()
    if existing:
        return existing
    metrics = current_metrics()
    if metrics is not None and metrics.request_id:
        _correlation_id.set(metrics.request_id)
        return metrics.request_id
    generated = uuid.uuid4().hex[:12]
    _correlation_id.set(generated)
    if metrics is not None and not metrics.request_id:
        metrics.request_id = generated
    return generated


def profile_id(tools) -> str:
    pairs = sorted(tools or [])
    if not pairs:
        return "empty"
    return ",".join(f"{name}:{source}" for name, source in pairs)


def log_auth_event(event: str, level: int = logging.INFO, **fields) -> None:
    cid = correlation_id()
    safe_fields = {key: _safe(value) for key, value in fields.items()}
    parts = [f"event={event}", f"correlation_id={cid}"]
    for key, value in safe_fields.items():
        parts.append(f"{key}={value}")
    logger.log(level, " ".join(parts))
    from app.security.console_log_formatter import record_console_event

    record_console_event(event, safe_fields, cid)
