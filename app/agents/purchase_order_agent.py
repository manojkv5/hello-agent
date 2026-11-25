"""Independent LangGraph agent for purchase-order lookup and creation."""

import re

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph_checkpoint_aws import DynamoDBSaver

from app import identity
from app.memory.memory_retriever import PO_CATEGORIES, prompt_prefix
from app.persistence.conversation_transcript import (
    append_turn,
    prior_visible_langchain_messages,
)
from app.tools.purchase_order_tools import (
    create_purchase_order_tool,
    get_purchase_order_details,
)

load_dotenv()

CHECKPOINT_TABLE = "hello-agent-checkpoints"
CHECKPOINT_REGION = "us-east-1"
THREAD_ID_PREFIX = "po-agent:"

_llm = ChatOpenAI(model="gpt-4.1-mini")
_TOOLS = [get_purchase_order_details, create_purchase_order_tool]
_checkpointer = DynamoDBSaver(
    table_name=CHECKPOINT_TABLE,
    region_name=CHECKPOINT_REGION,
)
_graph = None
_TOOL_HINT = SystemMessage(
    content=(
        "You are a purchase-order assistant. "
        "You have get_purchase_order_details and create_purchase_order. "
        "Use get_purchase_order_details for questions about an existing PO number, "
        "amount, description, status, or approval path. "
        "Use create_purchase_order when an employee wants to submit a new "
        "purchase order and both description and amount are known. "
        "If description or amount is missing, ask for it. Do not invent either. "
        "Do not invent purchase orders, amounts, or PO numbers. "
        "Base answers only on tool results. "
        "Never claim a purchase order was created unless the create tool returns success. "
        "Report the generated PO number and the database status from the tool. "
        "Business rule: amount below $10,000 is automatically approved; "
        "amount equal to or above $10,000 requires human approval. "
        "Never claim that a pending human approval has already been approved. "
        "Never decide approval yourself and never pass a user ID to a tool."
    )
)


class AgentNotInitialized(RuntimeError):
    """Raised when ask() is called before initialize()."""


_ASKING_FOR_DETAILS = re.compile(
    r"(?is)(?:what|which|please|need|missing|provide|tell me|could you|can you"
    r"|required|still need).{0,80}(?:description|amount)"
    r"|(?:description|amount).{0,40}(?:need|missing|required|\?)"
)


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def _is_awaiting_create_details(messages: list) -> bool:
    """True when the last PO-agent turn asked for a missing create field."""
    if not messages:
        return False
    last = messages[-1]
    if getattr(last, "type", "") != "ai":
        return False
    if getattr(last, "tool_calls", None):
        return False
    text = _message_text(last)
    lowered = text.lower()
    if "was created" in lowered:
        return False
    return bool(_ASKING_FOR_DETAILS.search(text))


def has_pending_clarification(thread_id: str) -> bool:
    """Whether this conversation's PO thread is waiting for description or amount."""
    if _graph is None or not thread_id:
        return False
    snapshot = _graph.get_state(_thread_config(thread_id))
    values = snapshot.values if snapshot else None
    messages = (values or {}).get("messages") or []
    return _is_awaiting_create_details(messages)


def checkpoint_thread_id(thread_id: str) -> str:
    """Namespace PO-agent threads so they do not overlap chat conversations."""
    if thread_id.startswith(THREAD_ID_PREFIX):
        return thread_id
    return f"{THREAD_ID_PREFIX}{thread_id}"


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": checkpoint_thread_id(thread_id)}}


def _require_graph():
    if _graph is None:
        raise AgentNotInitialized(
            "The purchase order agent has not been initialized. "
            "Call initialize() before asking questions."
        )
    return _graph


def _build_graph(tools: list):
    llm_with_tools = _llm.bind_tools(tools)

    async def chatbot(state: MessagesState, config: RunnableConfig) -> dict:
        thread_id = config.get("configurable", {}).get("thread_id")
        extra = prior_visible_langchain_messages(
            thread_id,
            state.get("messages") or [],
        )
        response = await llm_with_tools.ainvoke(
            [*prompt_prefix(_TOOL_HINT, PO_CATEGORIES), *extra, *state["messages"]]
        )
        return {"messages": [response]}

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot")
    return graph_builder.compile(checkpointer=_checkpointer)


async def initialize() -> None:
    """Compile the purchase-order LangGraph agent with its lookup tool."""
    global _graph
    _graph = _build_graph(_TOOLS)


async def ask(question: str, thread_id: str) -> str:
    graph = _require_graph()
    original_conversation_id = (
        thread_id[len(THREAD_ID_PREFIX) :]
        if thread_id.startswith(THREAD_ID_PREFIX)
        else thread_id
    )
    token = identity.current_conversation_id.set(original_conversation_id)
    try:
        result = await graph.ainvoke(
            {"messages": [{"role": "user", "content": question}]},
            _thread_config(thread_id),
        )
    finally:
        identity.current_conversation_id.reset(token)
    answer = result["messages"][-1].content
    append_turn(original_conversation_id, question, str(answer or ""), source="purchase_order")
    return answer


def delete_thread(thread_id: str) -> None:
    """Delete PO-agent checkpoints from the shared DynamoDB table."""
    _checkpointer.delete_thread(checkpoint_thread_id(thread_id))
