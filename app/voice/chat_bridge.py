from app import identity
from app.agents import chat_agent
from app.services.service import record_conversation_activity


def _answer_text(result) -> str:
    if isinstance(result, dict) and "answer" in result:
        return str(result.get("answer") or "")
    return str(result or "")


async def ask_existing_chat_agent(
    question: str,
    thread_id: str,
    user: dict,
) -> dict:
    """Delegate to the compiled Chat LangGraph. Does not call supervisor, RAG, or PO."""
    with identity.use_user(user):
        record_conversation_activity(question, thread_id)
        result = await chat_agent.ask(question, thread_id)
        return {
            "answer": _answer_text(result),
            "thread_id": thread_id,
            "cache_hit": bool(result.get("cache_hit")) if isinstance(result, dict) else False,
        }
