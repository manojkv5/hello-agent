import json
import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph_checkpoint_aws import DynamoDBSaver

from app.memory.memory_retriever import CHAT_CATEGORIES, prompt_prefix
from app.observability.chat_metrics import elapsed_ms, record_llm_call
from app.persistence.conversation_transcript import (
    append_turn,
    prior_visible_langchain_messages,
)
from app.tools.math_tools import add, multiply

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATH_SERVER_PATH = PROJECT_ROOT / "mcp_server" / "math_server.py"

_llm = ChatOpenAI(model="gpt-4.1-mini")
_LOCAL_TOOLS = [multiply, add]
_checkpointer = DynamoDBSaver(
    table_name="hello-agent-checkpoints",
    region_name="us-east-1",
)
_graph = None
_TOOL_HINT = SystemMessage(
    content=(
        "You have tools add, multiply, subtract, and divide. "
        "Use add and multiply for arithmetic. "
        "Use the MCP subtract tool for subtraction. "
        "Use the MCP divide tool for division. "
        "Do not compute subtract or divide yourself and do not use multiply to "
        "approximate division. "
        "Document and insurance questions are handled by a separate agent; "
        "do not invent coverage limits or other policy values."
    )
)


class AgentNotInitialized(RuntimeError):
    """Raised when ask() or get_messages() is called before initialize()."""


def _tool_call_name(call) -> str:
    if isinstance(call, dict):
        return str(call.get("name", "unknown"))
    return str(getattr(call, "name", "unknown"))


def _tool_call_args(call) -> dict:
    if isinstance(call, dict):
        return call.get("args") or {}
    return getattr(call, "args", None) or {}


def _tool_result_preview(content) -> str:
    text = str(content or "")
    cleaned = " ".join(text.split())
    if len(cleaned) > 120:
        return cleaned[:119] + "…"
    return cleaned


def _print_trace(messages: list) -> None:
    """TRACE ONLY: print LLM requests and tool executions for this turn."""
    llm_calls = 0
    tool_calls = 0
    print("\n--- agent trace ---")
    for message in messages:
        kind = getattr(message, "type", "")
        if kind == "ai":
            llm_calls += 1
            requested = getattr(message, "tool_calls", None) or []
            if requested:
                details = ", ".join(
                    f"{_tool_call_name(call)}({_tool_call_args(call)})"
                    for call in requested
                )
                print(f"LLM call #{llm_calls} requested {len(requested)} tool(s): {details}")
            else:
                print(f"LLM call #{llm_calls} final answer (no tools)")
        elif kind == "tool":
            tool_calls += 1
            name = getattr(message, "name", "unknown")
            print(f"Tool call #{tool_calls} {name} -> {_tool_result_preview(message.content)}")
    print(f"Summary: {llm_calls} LLM call(s), {tool_calls} tool call(s)\n")


def _require_graph():
    if _graph is None:
        raise AgentNotInitialized(
            "The agent has not been initialized. Call initialize() before asking questions."
        )
    return _graph


def _build_graph(tools: list):
    llm_with_tools = _llm.bind_tools(tools)

    async def chatbot(state: MessagesState, config: RunnableConfig) -> dict:
        started = time.perf_counter()
        thread_id = config.get("configurable", {}).get("thread_id")
        extra = prior_visible_langchain_messages(
            thread_id,
            state.get("messages") or [],
        )
        prompt = [*prompt_prefix(_TOOL_HINT, CHAT_CATEGORIES), *extra, *state["messages"]]
        response = None
        async for chunk in llm_with_tools.astream(prompt):
            response = chunk if response is None else response + chunk
        if response is None:
            response = AIMessage(content="")
        record_llm_call(response, elapsed_ms(started), role="generation")
        return {"messages": [response]}

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot")
    return graph_builder.compile(checkpointer=_checkpointer)


async def _load_mcp_math_tools() -> list:
    client = MultiServerMCPClient(
        {
            "math": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(MATH_SERVER_PATH)],
                "cwd": str(PROJECT_ROOT),
            }
        }
    )
    return await client.get_tools()


async def initialize() -> None:
    """Load local and MCP tools, then compile the LangGraph chat agent."""
    global _graph
    mcp_tools = await _load_mcp_math_tools()
    all_tools = [*_LOCAL_TOOLS, *mcp_tools]
    print(  # TRACE ONLY
        "Bound tools:",
        [getattr(tool, "name", tool) for tool in all_tools],
    )
    _graph = _build_graph(all_tools)


def _raw_message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def _message_text(message) -> str:
    return _raw_message_text(message).strip()


def append_visible_turn(thread_id: str, question: str, answer: str) -> None:
    """Append a user/assistant pair for UI history (used by RAG cache/answer turns)."""
    if _graph is None or not question or not answer:
        return
    try:
        _graph.update_state(
            {"configurable": {"thread_id": thread_id}},
            {
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            },
        )
    except Exception as exc:
        print(f"chat visible-turn update skipped: {exc.__class__.__name__}")


def _visible_assistant_text(message) -> str:
    kind = getattr(message, "type", "")
    if kind in {"human", "tool", "system"}:
        return ""
    if getattr(message, "tool_calls", None) or getattr(
        message, "tool_call_chunks", None
    ):
        return ""
    return _raw_message_text(message)


def _unpack_messages_chunk(item):
    if isinstance(item, tuple) and len(item) == 2:
        return item[0], item[1] if isinstance(item[1], dict) else {}
    return item, {}


async def ask(question: str, thread_id: str) -> dict:
    graph = _require_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    prior_count = (
        len(snapshot.values.get("messages", [])) if snapshot.values else 0
    )
    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": question}]},
        config,
    )
    return _persist_turn(question, thread_id, result, prior_count=prior_count)


async def stream_ask(question: str, thread_id: str):
    """Yield visible assistant text from LangGraph messages streaming."""
    graph = _require_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    prior_count = (
        len(snapshot.values.get("messages", [])) if snapshot.values else 0
    )
    async for item in graph.astream(
        {"messages": [{"role": "user", "content": question}]},
        config,
        stream_mode="messages",
    ):
        message, _metadata = _unpack_messages_chunk(item)
        text = _visible_assistant_text(message)
        if text:
            yield text
    values = graph.get_state(config).values or {}
    _persist_turn(question, thread_id, values, prior_count=prior_count)


def _persist_turn(
    question: str,
    thread_id: str,
    values: dict,
    prior_count: int | None = None,
) -> dict:
    messages = values.get("messages") or []
    if prior_count is not None:
        _print_trace(messages[prior_count:])  # TRACE ONLY
    answer = _message_text(messages[-1]) if messages else ""
    append_turn(thread_id, question, answer, source="chat")
    return {"answer": answer, "cache_hit": False}


def get_messages(thread_id: str) -> list:
    graph = _require_graph()
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values:
        return []
    return snapshot.values.get("messages", [])


def recent_visible_text(thread_id: str, limit: int = 4) -> list[str]:
    lines = []
    try:
        messages = get_messages(thread_id)
    except AgentNotInitialized:
        return []
    for message in reversed(messages or []):
        kind = getattr(message, "type", "")
        if kind not in {"human", "ai"}:
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = _message_text(message)
        if not text:
            continue
        role = "user" if kind == "human" else "assistant"
        lines.append(f"{role}: {text[:240]}")
        if len(lines) >= limit:
            break
    lines.reverse()
    return lines


def delete_thread(thread_id: str) -> None:
    """Delete LangGraph checkpoints for a thread via DynamoDBSaver.delete_thread."""
    _checkpointer.delete_thread(thread_id)
