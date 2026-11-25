"""Deterministic classifier for questions that require knowledge-base retrieval."""

from __future__ import annotations

DOCUMENT_KEYWORDS = (
    "allstate",
    "attorney review",
    "auto insurance",
    "car insurance",
    "closing cost",
    "collision",
    "coverage",
    "deductible",
    "discount",
    "dwelling",
    "homeowners",
    "homeowner",
    "ingested",
    "insurance",
    "knowledge base",
    "knowledge-base",
    "liability",
    "personal property",
    "policy",
    "premium",
    "quote",
    "safe driver",
    "uploaded",
)

_DOCUMENT_TERMS = tuple(term.casefold() for term in DOCUMENT_KEYWORDS)


def last_user_question(messages) -> str:
    """Return the most recent human/user text from a LangGraph message list."""
    for message in reversed(messages or []):
        kind = getattr(message, "type", "")
        if kind == "human":
            return _message_text(message)
        if isinstance(message, dict):
            role = str(message.get("role") or "").strip().lower()
            if role in {"user", "human"}:
                return str(message.get("content") or "").strip()
    return ""


def is_document_question(text: str) -> bool:
    """True when the question is about uploaded documents or insurance facts."""
    question = " ".join((text or "").casefold().split())
    if not question:
        return False
    return any(term in question for term in _DOCUMENT_TERMS)


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content or "").strip()
