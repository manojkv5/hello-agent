from fastapi import APIRouter, HTTPException

from app.services.user_service import UserInactive, UserNotFound, get_active_user
from app.voice.chat_bridge import ask_existing_chat_agent
from app.voice.function_handlers import VoiceFunctionError, validate_ask_chat_agent
from app.voice.realtime_client import (
    RealtimeAPIError,
    VoiceConfigurationError,
    create_ephemeral_client_secret,
)
from app.voice.realtime_session import (
    build_session_config,
    client_facing_session,
    create_local_session,
    require_session_for_user,
)
from app.voice.schemas import VoiceFunctionRequest, VoiceSessionRequest

router = APIRouter()


def _active_user(user_id: str) -> dict:
    try:
        return get_active_user(user_id)
    except (UserNotFound, UserInactive):
        raise HTTPException(status_code=403, detail="Unknown or inactive user") from None


@router.post("/voice/session")
async def create_voice_session(request: VoiceSessionRequest) -> dict:
    user = _active_user(request.user_id)
    thread_id = (request.thread_id or "").strip()
    if not thread_id:
        raise HTTPException(status_code=400, detail="thread_id is required")
    try:
        openai_payload = create_ephemeral_client_secret(
            build_session_config(),
            safety_identifier=user["user_id"],
        )
    except VoiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RealtimeAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    record = create_local_session(user["user_id"], thread_id, openai_payload)
    return client_facing_session(record, openai_payload)


@router.post("/voice/ask_chat_agent")
async def voice_ask_chat_agent(request: VoiceFunctionRequest) -> dict:
    user = _active_user(request.user_id)
    try:
        session = require_session_for_user(request.voice_session_id, user["user_id"])
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown or expired voice session") from None
    except PermissionError:
        raise HTTPException(status_code=403, detail="Voice session does not belong to this user") from None
    thread_id = session["thread_id"]
    try:
        question = validate_ask_chat_agent(request.name, request.arguments)
    except VoiceFunctionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        result = await ask_existing_chat_agent(question, thread_id, user)
    except Exception:
        return {
            "ok": False,
            "question": question,
            "answer": "",
            "thread_id": thread_id,
            "error": "The Chat agent could not answer. Please try again.",
        }
    return {
        "ok": True,
        "question": question,
        "answer": result["answer"],
        "thread_id": thread_id,
        "error": None,
    }
