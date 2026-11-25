"""Shared redis-py client for the local Docker Valkey instance."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 6379
DEFAULT_DB = 0
CONNECT_TIMEOUT_SECONDS = 1.5
SOCKET_TIMEOUT_SECONDS = 2.0

_client = None


def _load_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env")


def _settings() -> dict:
    _load_env()
    password = os.getenv("VALKEY_PASSWORD", os.getenv("REDIS_PASSWORD", "")).strip()
    return {
        "host": os.getenv("VALKEY_HOST", os.getenv("REDIS_HOST", DEFAULT_HOST)).strip()
        or DEFAULT_HOST,
        "port": int(os.getenv("VALKEY_PORT", os.getenv("REDIS_PORT", str(DEFAULT_PORT)))),
        "db": int(os.getenv("VALKEY_DB", os.getenv("REDIS_DB", str(DEFAULT_DB)))),
        "password": password or None,
        "decode_responses": True,
        "socket_connect_timeout": CONNECT_TIMEOUT_SECONDS,
        "socket_timeout": SOCKET_TIMEOUT_SECONDS,
    }


def _connect():
    import redis

    settings = _settings()
    client = redis.Redis(**settings)
    client.ping()
    return client


def get_client():
    """Return a reused Valkey client, or None when the instance is unreachable."""
    global _client
    if _client is not None:
        return _client
    try:
        _client = _connect()
    except Exception as exc:
        logger.warning("Valkey is unavailable: %s", exc.__class__.__name__)
        _client = None
    return _client


def reset_client() -> None:
    """Drop the cached connection. Used by tests and after a failed command."""
    global _client
    client = _client
    _client = None
    if client is None:
        return
    try:
        client.close()
    except Exception:
        pass
