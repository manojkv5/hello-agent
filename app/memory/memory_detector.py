"""Detect explicit remember/forget instructions without calling an LLM."""

from __future__ import annotations

import re
from typing import Literal

Intent = Literal["remember", "forget"]

_QUESTION_WORD = (
    r"what|which|who|whom|when|where|why|how|whether|"
    r"is|are|was|were|do|does|did|can|could|would|will|should"
)

# Recalling past chat is not a store/delete instruction.
_RECALL = re.compile(
    r"(?is)^\s*(?:"
    r"(?:do|did|can|could|would|will)\s+you\s+remember\s+"
    r"(?:what|when|where|why|how|if|whether|the|our|that\s+we|we)\b"
    r"|(?:do|did|can|could)\s+you\s+remember\s*\??\s*$"
    r"|remember\s+(?:what|when|where|why|how|if|whether)\s+"
    r"(?:we|i|you|the|our)\b"
    r"|remember\s+(?:when|what)\s+"
    r")"
)

_FORGET = re.compile(
    r"(?is)^\s*(?:please\s+)?"
    r"(?:"
    r"forget(?:\s+(?:that|about|my|the|this|previous))?\s+\S"
    r"|stop\s+remembering\b"
    r"|do\s+not\s+remember\s+\S"
    r"|don'?t\s+remember\s+\S"
    r"|delete\s+my\s+(?:memory|memories|preference|preferences)\b"
    r")"
)

_REMEMBER = re.compile(
    r"(?is)^\s*(?:please\s+)?"
    r"(?:"
    r"remember(?:\s+that)?\s+\S"
    r"|i\s+want\s+you\s+to\s+remember(?:\s+that)?\s+\S"
    r"|don'?t\s+forget(?:\s+that)?\s+\S"
    r"|do\s+not\s+forget(?:\s+that)?\s+\S"
    r"|my\s+preference\s+is\s+\S"
    r"|going\s+forward\s*[,:]?\s+(?!" + _QUESTION_WORD + r"\b)\S"
    r"|from\s+now\s+on\s*[,:]?\s+(?!" + _QUESTION_WORD + r"\b)\S"
    r")"
)


def detect_memory_intent(text: str) -> Intent | None:
    """Return remember/forget when the message is an explicit memory instruction."""
    if text is None:
        return None
    message = str(text).strip()
    if not message:
        return None
    if _RECALL.match(message):
        return None
    if _FORGET.match(message):
        return "forget"
    if _REMEMBER.match(message):
        return "remember"
    return None
