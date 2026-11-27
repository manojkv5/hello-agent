import json
import logging
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph_checkpoint_aws import DynamoDBSaver

from app.memory.memory_retriever import CHAT_CATEGORIES, prompt_prefix
from app.security.conversation_access import (
    ThreadAccessDenied,
    require_owned_thread,
)
from app.security.auth_logging import log_auth_event, profile_id
from app.security.tool_permissions import (
    PermissionProfile,
    UnauthorizedToolError,
    active_profile,
    enforce_tool_calls,
    filter_tools,
    guard_tool,
    register_initialized_tools,
    reset_request_profile,
    resolve_permission_profile,
    use_request_profile,
)
from app.observability.chat_metrics import elapsed_ms, record_llm_call
from app.persistence.conversation_transcript import (
    append_turn,
    prior_visible_langchain_messages,
)
from app.services.profile_result_formatter import strip_sql_from_user_text
from app.tools.math_tools import add, multiply
from app.tools.sql_tool import query_user_profile

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATH_SERVER_PATH = PROJECT_ROOT / "mcp_server" / "math_server.py"

_llm = ChatOpenAI(model="gpt-4.1-mini")
_LOCAL_TOOLS = [multiply, add, query_user_profile]
_checkpointer = DynamoDBSaver(
    table_name="hello-agent-checkpoints",
    region_name="us-east-1",
)
_graph = None
_tool_catalog: list = []
_graphs: dict[tuple[bool, frozenset[tuple[str, str]]], object] = {}
_graphs_lock = threading.Lock()
_TOOL_HINT = SystemMessage(
    content=(
        "You have tools add, multiply, subtract, divide, and query_user_profile. "
        "Use add and multiply for arithmetic. "
        "Use the MCP subtract tool for subtraction. "
        "Use the MCP divide tool for division. "
        "Do not compute subtract or divide yourself and do not use multiply to "
        "approximate division. "
        "Use query_user_profile for the signed-in user's account profile in the "
        "database. Do not pass a user id or role to that tool. "
        "For a broad or complete profile request (for example: show my profile, "
        "show my profile data, display my complete profile, what information do "
        "you have about me), pass that request through to query_user_profile. "
        "Do not narrow it to a single field. "
        "For a specific field request (for example: what is my email?), pass "
        "that specific question through. "
        "When query_user_profile succeeds, present every returned column and "
        "value in a clean readable format, including sensitive fields the tool "
        "actually returned. Do not hide a returned field because you believe "
        "it is restricted. Column permissions are enforced inside the tool. "
        "Never include SQL statements, SELECT queries, database queries, SQL "
        "parameters, table DDL, or internal execution details in the user-facing "
        "answer, including inside code blocks. "
        "Do not expose SSN or other restricted fields unless the tool actually "
        "returned them. Do not invent extra profile fields. "
        "When query_user_profile fails or is denied, say the profile could not "
        "be retrieved. Do not fabricate name, email, role, SSN, or other values. "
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


def _require_graph(profile: PermissionProfile | None = None):
    resolved = profile if profile is not None else resolve_permission_profile()
    if _tool_catalog or _graphs:
        return _graph_for_profile(resolved)
    if _graph is None:
        raise AgentNotInitialized(
            "The agent has not been initialized. Call initialize() before asking questions."
        )
    return _graph


def _checkpoint_graph(profile: PermissionProfile | None = None):
    if _tool_catalog or _graphs:
        return _graph_for_profile(profile or resolve_permission_profile())
    return _graph


def _log_graph_profile(profile: PermissionProfile, cache_status: str, bound_names) -> None:
    bound = ",".join(sorted(str(name) for name in bound_names if name)) or "-"
    log_auth_event(
        "GRAPH_PROFILE",
        user_id=profile.user_id,
        permission_profile=profile_id(profile.tools),
        graph_cache=cache_status,
        bound_tools=bound,
    )


def _graph_for_profile(profile: PermissionProfile):
    cache_key = profile.cache_key()
    cached = _graphs.get(cache_key)
    if cached is not None:
        _log_graph_profile(profile, "HIT", profile.names)
        return cached
    with _graphs_lock:
        cached = _graphs.get(cache_key)
        if cached is not None:
            _log_graph_profile(profile, "HIT", profile.names)
            return cached
        permitted = filter_tools(_tool_catalog, profile=profile)
        guarded = [guard_tool(tool, profile) for tool in permitted]
        graph = _build_graph(guarded, profile)
        _graphs[cache_key] = graph
        bound_names = [getattr(tool, "name", "") for tool in guarded]
        _log_graph_profile(profile, "MISS", bound_names)
        print(  # TRACE ONLY
            "Bound tools for permission profile:",
            sorted(profile.names),
        )
        return graph


def _allowed_tools_message(tool_names: frozenset[str]) -> SystemMessage:
    names = sorted(name for name in tool_names if name)
    allowed = ", ".join(names) if names else "none"
    return SystemMessage(
        content=(
            f"You may only call these tools: {allowed}. "
            "Do not call any other tool."
        )
    )


def _thread_config(thread_id: str) -> dict:
    require_owned_thread(thread_id)
    return {"configurable": {"thread_id": thread_id}}


def _build_graph(tools: list, profile: PermissionProfile):
    llm_with_tools = _llm.bind_tools(tools)
    tool_node = ToolNode(tools)
    bound_names = frozenset(getattr(tool, "name", "") for tool in tools)
    allowed_message = _allowed_tools_message(bound_names)

    async def chatbot(state: MessagesState, config: RunnableConfig) -> dict:
        started = time.perf_counter()
        profile_reply = _reply_from_profile_tool(state.get("messages") or [])
        if profile_reply is not None:
            return {"messages": [AIMessage(content=profile_reply)]}
        thread_id = config.get("configurable", {}).get("thread_id")
        extra = prior_visible_langchain_messages(
            thread_id,
            state.get("messages") or [],
        )
        prompt = [
            *prompt_prefix(_TOOL_HINT, CHAT_CATEGORIES),
            allowed_message,
            *extra,
            *state["messages"],
        ]
        response = None
        async for chunk in llm_with_tools.astream(prompt):
            response = chunk if response is None else response + chunk
        if response is None:
            response = AIMessage(content="")
        record_llm_call(response, elapsed_ms(started), role="generation")
        return {"messages": [response]}

    async def authorized_tools(state: MessagesState, config: RunnableConfig) -> dict:
        last = (state.get("messages") or [None])[-1]
        calls = getattr(last, "tool_calls", None) or []
        request_profile = active_profile(profile)
        enforce_tool_calls(calls, request_profile)
        for call in calls:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
            if name not in bound_names:
                log_auth_event(
                    "TOOL_AUTH_DENIED",
                    logging.WARNING,
                    user_id=request_profile.user_id,
                    role=request_profile.role,
                    tool_name=name or "-",
                    source="-",
                    decision="DENY",
                    reason="tool_not_bound",
                )
                raise UnauthorizedToolError("This action is not allowed.")
        return await tool_node.ainvoke(state, config)

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_node("tools", authorized_tools)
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


def register_tool_catalog(local_tools: list, mcp_tools: list | None = None) -> None:
    """Keep the full tool catalog and actual LOCAL/MCP source metadata."""
    global _graph, _tool_catalog, _graphs
    mcp_tools = list(mcp_tools or [])
    local_tools = list(local_tools or [])
    register_initialized_tools(local_tools, mcp_tools)
    _tool_catalog = [*local_tools, *mcp_tools]
    _graphs = {}
    _graph = None


async def initialize() -> None:
    """Load local and MCP tools. Permission graphs are compiled per request profile."""
    mcp_tools = await _load_mcp_math_tools()
    print(  # TRACE ONLY
        "Available tools:",
        [getattr(tool, "name", tool) for tool in [*_LOCAL_TOOLS, *mcp_tools]],
    )
    register_tool_catalog(_LOCAL_TOOLS, mcp_tools)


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
    graph = _checkpoint_graph()
    if graph is None or not question or not answer:
        return
    try:
        require_owned_thread(thread_id)
        graph.update_state(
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


def _reply_from_profile_tool(messages) -> str | None:
    """Use the authorized profile tool text as the final answer; skip a second LLM pass."""
    last = (messages or [None])[-1]
    if last is None:
        return None
    if getattr(last, "type", "") != "tool":
        return None
    if getattr(last, "name", "") != "query_user_profile":
        return None
    text = _raw_message_text(last).strip()
    return text or None


def _raw_visible_assistant_text(message) -> str:
    kind = getattr(message, "type", "")
    if kind in {"human", "tool", "system"}:
        return ""
    if getattr(message, "tool_calls", None) or getattr(
        message, "tool_call_chunks", None
    ):
        return ""
    return _raw_message_text(message)


def _visible_assistant_text(message) -> str:
    return strip_sql_from_user_text(_raw_visible_assistant_text(message))


def _has_tool_intent(message) -> bool:
    return bool(
        getattr(message, "tool_calls", None)
        or getattr(message, "tool_call_chunks", None)
    )


def _is_complete_ai_message(message) -> bool:
    return (
        getattr(message, "type", "") == "ai"
        and not isinstance(message, AIMessageChunk)
        and not _has_tool_intent(message)
    )


class _VisibleTokenGate:
    """Hold streamed tokens until a generation is finished.

    The first Chat LLM often emits SQL as content chunks *before* tool_call
    chunks. Those must not be sent to the UI. A later complete AIMessage
    (the profile tool result) is a new generation and is shown.
    """

    def __init__(self):
        self._key = None
        self._parts: list[str] = []
        self._dropped = False

    def _flush(self) -> list[str]:
        parts = self._parts
        dropped = self._dropped
        self._key = None
        self._parts = []
        self._dropped = False
        if dropped or not parts:
            return []
        joined = "".join(parts)
        cleaned = strip_sql_from_user_text(joined)
        if not cleaned:
            return []
        if cleaned == joined:
            return list(parts)
        return [cleaned]

    def push(self, message) -> list[str]:
        new_key = getattr(message, "id", None)
        emitted: list[str] = []
        switched = _is_complete_ai_message(message) or (
            self._key is not None
            and new_key is not None
            and new_key != self._key
        )
        if switched:
            emitted.extend(self._flush())
        if self._key is None:
            self._key = new_key if new_key is not None else object()
        if _has_tool_intent(message):
            self._dropped = True
            self._parts = []
            return emitted
        text = _raw_visible_assistant_text(message)
        if not text:
            return emitted
        if self._dropped:
            self._dropped = False
            self._parts = []
            self._key = new_key if new_key is not None else object()
        self._parts.append(text)
        return emitted

    def finish(self) -> list[str]:
        return self._flush()


def _unpack_messages_chunk(item):
    if isinstance(item, tuple) and len(item) == 2:
        return item[0], item[1] if isinstance(item[1], dict) else {}
    return item, {}


def _log_request_complete(
    profile: PermissionProfile | None,
    thread_id: str,
    started: float,
    success: bool,
) -> None:
    log_auth_event(
        "REQUEST_COMPLETE",
        user_id=profile.user_id if profile is not None else "-",
        thread_id=thread_id,
        result="success" if success else "failure",
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )


async def ask(question: str, thread_id: str) -> dict:
    started = time.perf_counter()
    success = True
    profile = None
    profile_token = None
    try:
        profile = resolve_permission_profile()
        profile_token = use_request_profile(profile)
        graph = _require_graph(profile)
        config = _thread_config(thread_id)
        snapshot = graph.get_state(config)
        prior_count = (
            len(snapshot.values.get("messages", [])) if snapshot.values else 0
        )
        result = await graph.ainvoke(
            {"messages": [{"role": "user", "content": question}]},
            config,
        )
        return _persist_turn(question, thread_id, result, prior_count=prior_count)
    except Exception:
        success = False
        raise
    finally:
        if profile_token is not None:
            reset_request_profile(profile_token)
        _log_request_complete(profile, thread_id, started, success)


async def stream_ask(question: str, thread_id: str):
    """Yield visible assistant text from LangGraph messages streaming."""
    started = time.perf_counter()
    success = True
    profile = None
    profile_token = None
    try:
        profile = resolve_permission_profile()
        profile_token = use_request_profile(profile)
        graph = _require_graph(profile)
        config = _thread_config(thread_id)
        snapshot = graph.get_state(config)
        prior_count = (
            len(snapshot.values.get("messages", [])) if snapshot.values else 0
        )
        gate = _VisibleTokenGate()
        async for item in graph.astream(
            {"messages": [{"role": "user", "content": question}]},
            config,
            stream_mode="messages",
        ):
            message, _metadata = _unpack_messages_chunk(item)
            for text in gate.push(message):
                if text:
                    yield text
        for text in gate.finish():
            if text:
                yield text
        values = graph.get_state(config).values or {}
        _persist_turn(question, thread_id, values, prior_count=prior_count)
    except Exception:
        success = False
        raise
    finally:
        if profile_token is not None:
            reset_request_profile(profile_token)
        _log_request_complete(profile, thread_id, started, success)


def _persist_turn(
    question: str,
    thread_id: str,
    values: dict,
    prior_count: int | None = None,
) -> dict:
    messages = values.get("messages") or []
    if prior_count is not None:
        _print_trace(messages[prior_count:])  # TRACE ONLY
    answer = strip_sql_from_user_text(
        _message_text(messages[-1]) if messages else ""
    )
    append_turn(thread_id, question, answer, source="chat")
    return {"answer": answer, "cache_hit": False}


def get_messages(thread_id: str) -> list:
    profile = resolve_permission_profile()
    graph = _require_graph(profile)
    snapshot = graph.get_state(_thread_config(thread_id))
    if not snapshot.values:
        return []
    return snapshot.values.get("messages", [])


def recent_visible_text(thread_id: str, limit: int = 4) -> list[str]:
    lines = []
    try:
        messages = get_messages(thread_id)
    except (AgentNotInitialized, ThreadAccessDenied):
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
    require_owned_thread(thread_id)
    _checkpointer.delete_thread(thread_id)
