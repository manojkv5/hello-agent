"""Apply explicit remember/forget turns without invoking an extra LLM."""

from __future__ import annotations

import logging
import re

from app import identity
from app.memory.memory_detector import detect_memory_intent
from app.memory.memory_extractor import (
    categorize,
    extract_forget_query,
    extract_remember_content,
    fingerprint,
)
from app.memory.memory_models import UserMemory
from app.memory.memory_store import (
    safe_delete_memory,
    safe_list_memories,
    safe_upsert_memory,
)

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")


def apply_explicit_memory(question: str) -> str | None:
    """Handle remember/forget. Return a user-facing reply, or None to continue routing."""
    intent = detect_memory_intent(question)
    if intent is None:
        return None
    try:
        user_id = identity.get_current_user()["user_id"]
    except (RuntimeError, KeyError, TypeError):
        logger.warning("user memory skipped: no request user_id")
        return None
    if not user_id:
        return None
    if intent == "remember":
        return _remember(user_id, question)
    return _forget(user_id, question)


def _remember(user_id: str, question: str) -> str:
    content = extract_remember_content(question)
    if content is None:
        return (
            "I did not store that. I only save preferences, facts, and project "
            "decisions, and I will not store secrets."
        )
    saved = safe_upsert_memory(
        user_id=user_id,
        category=categorize(content),
        content=content,
        fingerprint=fingerprint(content),
    )
    if saved is None:
        return "I could not save that memory right now. Please try again."
    return f"I'll remember that: {saved.content}"


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN.findall((text or "").casefold()) if len(token) > 2}


def _score(query: str, memory: UserMemory) -> float:
    needles = _tokens(query)
    if not needles:
        return 0.0
    haystack = _tokens(f"{memory.category} {memory.content}")
    return len(needles & haystack) / len(needles)


def _forget(user_id: str, question: str) -> str:
    query = extract_forget_query(question)
    memories = safe_list_memories(user_id)
    if not memories:
        return "I do not have any stored memories to forget."
    if not query:
        return (
            "Which memory should I forget? Tell me the preference or fact, "
            "for example: forget that I prefer concise answers."
        )
    ranked = sorted(
        ((_score(query, memory), memory) for memory in memories),
        key=lambda pair: pair[0],
        reverse=True,
    )
    best = ranked[0][0]
    if best < 0.8:
        return "I could not find a stored memory that matches that request."
    matches = [memory for score, memory in ranked if score == best]
    if len(matches) > 1:
        options = "; ".join(f"[{item.category}] {item.content}" for item in matches[:5])
        return (
            "I found more than one matching memory. Which should I forget? "
            f"{options}"
        )
    target = matches[0]
    if not safe_delete_memory(target):
        return "I could not delete that memory right now. Please try again."
    return f"Forgotten: {target.content}"
