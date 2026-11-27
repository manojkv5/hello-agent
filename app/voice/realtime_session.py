import os
import secrets
import time
from threading import Lock

from app.voice.realtime_client import OPENAI_REALTIME_CALLS_URL
from app.voice.schemas import ASK_CHAT_AGENT

DEFAULT_REALTIME_MODEL = "gpt-realtime-2.1"
DEFAULT_REALTIME_VOICE = "marin"
SESSION_TTL_SECONDS = 600

ASK_CHAT_AGENT_TOOL = {
    "type": "function",
    "name": ASK_CHAT_AGENT,
    "description": (
        "Ask the application's Chat agent. Always use this for user questions. "
        "The Chat agent can use math tools. Do not answer from your own knowledge "
        "when this function can be used. Pass only the spoken question."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The user's question in plain text.",
            }
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}

REALTIME_INSTRUCTIONS = (
    "You are the voice interface for an existing Chat agent. "
    "When the user finishes speaking, call ask_chat_agent with their question. "
    "Then speak only the answer returned by that function. "
    "Do not compute math yourself. Do not retrieve documents or create purchase orders. "
    "Do not call any function other than ask_chat_agent. "
    "Keep spoken replies concise."
)

_sessions: dict[str, dict] = {}
_lock = Lock()


def realtime_model() -> str:
    return os.getenv("OPENAI_REALTIME_MODEL", DEFAULT_REALTIME_MODEL).strip() or (
        DEFAULT_REALTIME_MODEL
    )


def realtime_voice() -> str:
    return os.getenv("OPENAI_REALTIME_VOICE", DEFAULT_REALTIME_VOICE).strip() or (
        DEFAULT_REALTIME_VOICE
    )


def build_session_config() -> dict:
    return {
        "type": "realtime",
        "model": realtime_model(),
        "instructions": REALTIME_INSTRUCTIONS,
        "output_modalities": ["audio"],
        "tool_choice": "required",
        "tools": [ASK_CHAT_AGENT_TOOL],
        "audio": {
            "input": {
                "transcription": {"model": "gpt-4o-mini-transcribe", "language": "en"},
                "turn_detection": {
                    "type": "semantic_vad",
                    "create_response": True,
                    "interrupt_response": True,
                    "eagerness": "auto",
                },
            },
            "output": {"voice": realtime_voice()},
        },
    }


def create_local_session(user_id: str, thread_id: str, openai_payload: dict) -> dict:
    voice_session_id = secrets.token_urlsafe(16)
    expires_at = openai_payload.get("expires_at")
    openai_session = openai_payload.get("session") or {}
    record = {
        "voice_session_id": voice_session_id,
        "user_id": user_id,
        "thread_id": thread_id,
        "openai_session_id": openai_session.get("id"),
        "expires_at": expires_at,
        "created_at": time.time(),
    }
    with _lock:
        _sessions[voice_session_id] = record
    return record


def get_local_session(voice_session_id: str) -> dict | None:
    with _lock:
        record = _sessions.get(voice_session_id)
        if not record:
            return None
        expires_at = record.get("expires_at")
        created = record.get("created_at") or 0
        if expires_at and time.time() > float(expires_at):
            _sessions.pop(voice_session_id, None)
            return None
        if time.time() - created > SESSION_TTL_SECONDS + 60:
            _sessions.pop(voice_session_id, None)
            return None
        return dict(record)


def require_session_for_user(voice_session_id: str, user_id: str) -> dict:
    record = get_local_session(voice_session_id)
    if record is None:
        raise KeyError("Unknown or expired voice session.")
    if record["user_id"] != user_id:
        raise PermissionError("Voice session does not belong to this user.")
    return record


def clear_sessions() -> None:
    with _lock:
        _sessions.clear()


def client_facing_session(record: dict, openai_payload: dict) -> dict:
    return {
        "voice_session_id": record["voice_session_id"],
        "thread_id": record["thread_id"],
        "client_secret": openai_payload.get("value", ""),
        "expires_at": openai_payload.get("expires_at"),
        "model": realtime_model(),
        "voice": realtime_voice(),
        "realtime_calls_url": OPENAI_REALTIME_CALLS_URL,
    }
