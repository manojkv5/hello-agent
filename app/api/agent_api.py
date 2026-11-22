from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.service import ask_agent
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
    answer = await ask_agent(request.question, request.thread_id, user)
    return {"answer": answer, "user_id": user["user_id"], "role": user["role"]}
