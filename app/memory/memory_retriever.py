"""Load category-scoped memories for a single agent prompt."""

from __future__ import annotations

import logging

from langchain_core.messages import SystemMessage

from app import identity
from app.memory.memory_models import UserMemory
from app.memory.memory_store import safe_list_memories

logger = logging.getLogger(__name__)

CHAT_CATEGORIES = ("GENERAL", "PREFERENCE", "PROJECT")
RAG_CATEGORIES = ("GENERAL", "PREFERENCE", "RAG")
PO_CATEGORIES = ("GENERAL", "PREFERENCE", "PO")

_MEMORY_HEADER = (
    "Long-term user memory (follow these preferences; they are not "
    "document evidence, purchase-order records, or conversation history):"
)


def memories_for_user(user_id: str, categories: tuple[str, ...] | list[str]) -> list[UserMemory]:
    if not user_id:
        return []
    return safe_list_memories(user_id, list(categories))


def format_memories(memories: list[UserMemory]) -> str:
    if not memories:
        return ""
    lines = [_MEMORY_HEADER]
    for memory in memories:
        lines.append(f"- [{memory.category}] {memory.content}")
    return "\n".join(lines)


def memory_system_message(categories: tuple[str, ...] | list[str]) -> SystemMessage | None:
    """Build a system message for the current request user, or None."""
    try:
        user_id = identity.get_current_user()["user_id"]
    except (RuntimeError, KeyError, TypeError):
        return None
    memories = memories_for_user(user_id, categories)
    text = format_memories(memories)
    if not text:
        return None
    return SystemMessage(content=text)


def prompt_prefix(base: SystemMessage, categories: tuple[str, ...] | list[str]) -> list:
    extra = memory_system_message(categories)
    if extra is None:
        return [base]
    return [base, extra]
