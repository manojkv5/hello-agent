import json
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.observability.chat_metrics import (
    elapsed_ms,
    log_llm_metrics,
    log_request_metrics,
    record_question,
    start_chat_metrics,
)
from app.security.conversation_access import ThreadAccessDenied
from app.services.service import ask_agent, stream_chat_turn
from app.services.user_service import UserInactive, UserNotFound, get_active_user

router = APIRouter()


class ChatRequest(BaseModel):
    question: str
    thread_id: str
    user_id: str


@router.post("/chat")
async def chat(request: ChatRequest) -> dict:
    try:
        user = get_active_user(request.user_id)
    except (UserNotFound, UserInactive):
        raise HTTPException(status_code=403, detail="Unknown or inactive user")
    start_chat_metrics()
    record_question(request.question)
    started = time.perf_counter()
    try:
        result = await ask_agent(request.question, request.thread_id, user)
        cache_hit = False
        answer = result
        if isinstance(result, dict) and "answer" in result:
            answer = result["answer"]
            cache_hit = bool(result.get("cache_hit", False))
        return {
            "answer": answer,
            "user_id": user["user_id"],
            "role": user["role"],
            "cache_hit": cache_hit,
        }
    except ThreadAccessDenied:
        raise HTTPException(
            status_code=403, detail="Conversation access denied."
        )
    finally:
        log_llm_metrics()
        log_request_metrics(elapsed_ms(started))


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, http_request: Request):
    try:
        user = get_active_user(request.user_id)
    except (UserNotFound, UserInactive):
        raise HTTPException(status_code=403, detail="Unknown or inactive user")
    start_chat_metrics()
    record_question(request.question)
    started = time.perf_counter()

    async def generate():
        try:
            async for event in stream_chat_turn(
                request.question, request.thread_id, user
            ):
                if await http_request.is_disconnected():
                    break
                yield _sse(event)
        except Exception:
            yield _sse(
                {
                    "type": "error",
                    "message": "Something went wrong. Please try again.",
                    "thread_id": request.thread_id,
                }
            )
        finally:
            log_llm_metrics()
            log_request_metrics(elapsed_ms(started))

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
