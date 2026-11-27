from pydantic import BaseModel, Field

ASK_CHAT_AGENT = "ask_chat_agent"
MAX_QUESTION_LENGTH = 4000


class VoiceSessionRequest(BaseModel):
    thread_id: str
    user_id: str


class VoiceSessionResponse(BaseModel):
    voice_session_id: str
    thread_id: str
    client_secret: str
    expires_at: int | None = None
    model: str
    voice: str
    realtime_calls_url: str


class VoiceFunctionRequest(BaseModel):
    voice_session_id: str
    user_id: str
    name: str
    arguments: str | dict = Field(default_factory=dict)


class VoiceFunctionResponse(BaseModel):
    ok: bool
    question: str = ""
    answer: str = ""
    thread_id: str
    error: str | None = None
