"""Request-scoped authenticated user. Role always comes from PostgreSQL."""

from contextlib import contextmanager
from contextvars import ContextVar

current_user: ContextVar[dict | None] = ContextVar("current_user", default=None)
current_thread_id: ContextVar[str | None] = ContextVar("current_thread_id", default=None)
current_conversation_id: ContextVar[str | None] = ContextVar(
    "current_conversation_id", default=None
)


def get_current_user() -> dict:
    user = current_user.get()
    if user is None:
        raise RuntimeError("No authenticated user is available for this request.")
    return user


@contextmanager
def use_user(user: dict):
    """Set trusted request identity and always reset it, including on errors."""
    token = current_user.set(user)
    try:
        yield user
    finally:
        current_user.reset(token)


@contextmanager
def use_thread(thread_id: str | None):
    """Set the employee conversation thread id from trusted request context."""
    token = current_thread_id.set(thread_id)
    try:
        yield thread_id
    finally:
        current_thread_id.reset(token)


def get_current_thread_id() -> str | None:
    return current_thread_id.get()


def get_current_conversation_id() -> str | None:
    """Employee conversation ID from trusted request context, not a checkpoint key."""
    conversation_id = current_conversation_id.get()
    if conversation_id:
        return conversation_id
    return current_thread_id.get()
