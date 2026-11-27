"""Deterministic detector for application account-profile questions."""

from __future__ import annotations

import re

_PROFILE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bmy\s+profile\b",
        r"\buser\s+profile\b",
        r"\baccount\s+profile\b",
        r"\bprofile\s+data\b",
        r"\bprofile\s+details\b",
        r"\bmy\s+email\b",
        r"\bmy\s+account\b",
        r"\baccount\s+details\b",
        r"\baccount\s+information\b",
        r"\babout\s+my\s+account\b",
        r"\bmy\s+role\b",
        r"\bmy\s+ssn\b",
        r"\bmy\s+user\s*id\b",
        r"\bmy\s+full\s+name\b",
        r"\bsigned[-\s]?in\s+user\b",
    )
)


def is_account_profile_question(question: str) -> bool:
    """True for application account fields on public.users, not insurance documents."""
    text = " ".join((question or "").split())
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PROFILE_PATTERNS)
