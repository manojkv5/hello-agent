"""Structured long-term memory records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

CATEGORIES = ("GENERAL", "PREFERENCE", "PROJECT", "RAG", "PO")
Category = Literal["GENERAL", "PREFERENCE", "PROJECT", "RAG", "PO"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class UserMemory:
    user_id: str
    memory_id: str
    category: Category
    content: str
    fingerprint: str
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def pk(self) -> str:
        return f"USER#{self.user_id}"

    def sk(self) -> str:
        return f"MEMORY#{self.category}#{self.memory_id}"

    def to_item(self) -> dict:
        return {
            "PK": self.pk(),
            "SK": self.sk(),
            "user_id": self.user_id,
            "memory_id": self.memory_id,
            "category": self.category,
            "content": self.content,
            "fingerprint": self.fingerprint,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_item(cls, item: dict) -> UserMemory:
        category = str(item.get("category") or "GENERAL")
        if category not in CATEGORIES:
            category = "GENERAL"
        return cls(
            user_id=str(item.get("user_id") or ""),
            memory_id=str(item.get("memory_id") or ""),
            category=category,  # type: ignore[arg-type]
            content=str(item.get("content") or "").strip(),
            fingerprint=str(item.get("fingerprint") or ""),
            created_at=str(item.get("created_at") or ""),
            updated_at=str(item.get("updated_at") or ""),
        )
