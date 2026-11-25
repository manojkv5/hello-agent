"""Turn explicit remember/forget wording into a clean memory payload."""

from __future__ import annotations

import hashlib
import re

from app.memory.memory_detector import detect_memory_intent
from app.memory.memory_models import CATEGORIES, Category

_SECRET = re.compile(
    r"(?i)\b("
    r"password|passwd|secret|api[_-]?key|access[_-]?key|private[_-]?key|"
    r"bearer\s+[a-z0-9._\-]+|sk-[a-z0-9]+|aws_secret"
    r")\b"
)

_STRIP_REMEMBER = re.compile(
    r"(?is)^\s*(?:please\s+)?"
    r"(?:remember(?:\s+that)?\s+|"
    r"going\s+forward[,:]?\s+|"
    r"from\s+now\s+on[,:]?\s+|"
    r"my\s+preference\s+is\s+|"
    r"i\s+want\s+you\s+to\s+remember\s+|"
    r"don'?t\s+forget(?:\s+that)?\s+)"
)

_STRIP_FORGET = re.compile(
    r"(?is)^\s*(?:please\s+)?"
    r"(?:forget(?:\s+(?:that|about|my))?\s+|"
    r"stop\s+remembering\s+|"
    r"do\s+not\s+remember\s+|"
    r"don'?t\s+remember\s+|"
    r"delete\s+my\s+(?:memory|memories|preference)s?\s*)"
)

_PO = re.compile(r"(?i)\b(purchase\s*order|\bpo\b|hitl|human\s+approval|po\s+submission)\b")
_RAG = re.compile(r"(?i)\b(rag|knowledge\s*base|retriev|rerank|document\s+evidence)\b")
_PROJECT = re.compile(r"(?i)\b(bedrock|this\s+project|langgraph|openai|model)\b")
_PREF = re.compile(
    r"(?i)\b(prefer|preference|concise|brief|short|verbose|explanation|tone)\b"
)


def fingerprint(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", (text or "").casefold())
    normalized = " ".join(normalized.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def contains_secret(text: str) -> bool:
    return bool(_SECRET.search(text or ""))


def categorize(content: str) -> Category:
    if _PO.search(content):
        return "PO"
    if _RAG.search(content):
        return "RAG"
    if _PREF.search(content):
        return "PREFERENCE"
    if _PROJECT.search(content):
        return "PROJECT"
    return "GENERAL"


def extract_remember_content(text: str) -> str | None:
    """Return the preference/fact only, or None if empty or secret."""
    if detect_memory_intent(text) != "remember":
        return None
    if contains_secret(text):
        return None
    cleaned = _STRIP_REMEMBER.sub("", text or "", count=1).strip()
    cleaned = cleaned.strip(" .")
    if not cleaned or len(cleaned) < 3:
        return None
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def extract_forget_query(text: str) -> str:
    if detect_memory_intent(text) != "forget":
        return (text or "").strip()
    cleaned = _STRIP_FORGET.sub("", text or "", count=1).strip()
    return cleaned.strip(" .")


def valid_category(value: str) -> bool:
    return value in CATEGORIES
