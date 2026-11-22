"""Route each chat request to the Chat Agent or Purchase Order Agent."""

from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.agents import chat_agent, purchase_order_agent

load_dotenv()

CHAT = "chat"
PURCHASE_ORDER = "purchase_order"

_llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
_router = None
_ROUTE_HINT = SystemMessage(
    content=(
        "You route user requests to exactly one existing agent. "
        "You do not answer the user, create purchase orders, approve orders, "
        "or invent PO numbers.\n"
        "Choose chat for general questions, math, MCP math tools, "
        "knowledge-base document questions, NJ closing-cost documents, and "
        "anything that is not a purchase-order lookup or creation request.\n"
        "Choose purchase_order only to look up an existing purchase order "
        "(for example PO-1001, amount, status, approval path) or to create "
        "or submit a new purchase order."
    )
)


class AgentRoute(BaseModel):
    agent: Literal["chat", "purchase_order"] = Field(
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
    if agent in (CHAT, PURCHASE_ORDER):
        return agent
    raise SupervisorRoutingError(
        f"Supervisor routing returned an invalid destination: {agent!r}."
    )


async def initialize() -> None:
    """Build the structured-output router. Worker agents are initialized separately."""
    global _router
    _router = _llm.with_structured_output(AgentRoute)


async def classify(question: str) -> str:
    """Return chat or purchase_order using async structured output."""
    router = _require_router()
    decision = await router.ainvoke(
        [_ROUTE_HINT, HumanMessage(content=question or "")]
    )
    return _destination_from_decision(decision)


async def ask(question: str, thread_id: str) -> str:
    """Classify intent, then return the selected agent's response."""
    if purchase_order_agent.has_pending_clarification(thread_id):
        destination = PURCHASE_ORDER
    else:
        destination = await classify(question)
    print(f"Supervisor selected agent: {destination}")

    if destination == PURCHASE_ORDER:
        return await purchase_order_agent.ask(question, thread_id)

    return await chat_agent.ask(question, thread_id)