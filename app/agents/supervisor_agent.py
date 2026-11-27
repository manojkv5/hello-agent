"""Route each chat request to the Chat, RAG, or Purchase Order agent."""

import time
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.agents import chat_agent, purchase_order_agent, rag_agent
from app.agents.account_profile_question import is_account_profile_question
from app.agents.document_question import is_document_question
from app.observability.chat_metrics import elapsed_ms, record_llm_call
from app.persistence.conversation_transcript import recent_visible_text

load_dotenv()

CHAT = "chat"
RAG = "rag"
PURCHASE_ORDER = "purchase_order"

_llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
_router = None
_ROUTE_HINT = SystemMessage(
    content=(
        "You route user requests to exactly one existing agent. "
        "You do not answer the user, create purchase orders, approve orders, "
        "or invent PO numbers.\n"
        "Choose rag for uploaded documents, knowledge-base searches, insurance "
        "quotes, insurance policies, proposals, coverage limits, deductibles, "
        "premiums, and questions that need evidence from indexed files. "
        "Do not choose rag for the signed-in user's application account "
        "profile in public.users.\n"
        "Choose chat for the signed-in user's application account profile "
        "(name, email, role, account status, and other public.users fields), "
        "general questions, math, MCP math tools, and ordinary conversation "
        "that does not need document evidence. Routing to chat does not grant "
        "access to restricted columns; Chat tools enforce that separately.\n"
        "Choose purchase_order only to look up an existing purchase order "
        "(for example PO-1001, amount, status, approval path) or to create "
        "or submit a new purchase order. Do not choose purchase_order merely "
        "because the user mentions purchase orders in a general question.\n"
        "Use the recent conversation, if provided, to interpret follow-ups."
    )
)


class AgentRoute(BaseModel):
    agent: Literal["chat", "rag", "purchase_order"] = Field(
        description="Destination agent for this user request."
    )


class SupervisorNotInitialized(RuntimeError):
    """Raised when ask() is called before initialize()."""


class SupervisorRoutingError(RuntimeError):
    """Raised when structured routing does not name a valid destination agent."""


def _require_router():
    if _router is None:
        raise SupervisorNotInitialized(
            "The supervisor has not been initialized. "
            "Call initialize() before asking questions."
        )
    return _router


def _destination_from_decision(decision) -> str:
    agent = getattr(decision, "agent", None)
    if agent is None and isinstance(decision, dict):
        agent = decision.get("agent")
    if agent in (CHAT, RAG, PURCHASE_ORDER):
        return agent
    raise SupervisorRoutingError(
        f"Supervisor routing returned an invalid destination: {agent!r}."
    )


def _conversation_context(thread_id: str) -> str:
    try:
        lines = recent_visible_text(thread_id, limit=6)
    except Exception:
        lines = []
    if lines:
        return "\n".join(lines)
    # Existing threads written before the shared transcript.
    fallback = []
    for source in (chat_agent.recent_visible_text, rag_agent.recent_visible_text):
        try:
            fallback.extend(source(thread_id))
        except Exception:
            continue
    if not fallback:
        return ""
    return "\n".join(fallback[-6:])


async def initialize() -> None:
    """Build the structured-output router. Worker agents are initialized separately."""
    global _router
    _router = _llm.with_structured_output(AgentRoute)


async def classify(question: str, thread_id: str | None = None) -> str:
    """Return chat, rag, or purchase_order using async structured output."""
    if is_document_question(question or ""):
        return RAG
    if is_account_profile_question(question or ""):
        return CHAT
    router = _require_router()
    started = time.perf_counter()
    content = question or ""
    context = _conversation_context(thread_id) if thread_id else ""
    if context:
        content = f"Recent conversation:\n{context}\n\nCurrent request:\n{content}"
    decision = await router.ainvoke(
        [_ROUTE_HINT, HumanMessage(content=content)]
    )
    record_llm_call(decision, elapsed_ms(started))
    return _destination_from_decision(decision)


async def ask(question: str, thread_id: str) -> str:
    """Classify intent, then return the selected agent's response."""
    if purchase_order_agent.has_pending_clarification(thread_id):
        destination = PURCHASE_ORDER
    else:
        destination = await classify(question, thread_id)
    print(f"Supervisor selected agent: {destination}")

    if destination == PURCHASE_ORDER:
        return await purchase_order_agent.ask(question, thread_id)
    if destination == RAG:
        return await rag_agent.ask(question, thread_id)
    return await chat_agent.ask(question, thread_id)
