"""Dedicated LangGraph agent for knowledge-base document questions."""

from __future__ import annotations

import json
import logging
import time
from typing import NotRequired

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph_checkpoint_aws import DynamoDBSaver

from app.agents.answer_judge import route_after_judge, run_answer_judge
from app.agents.document_question import last_user_question
from app.agents.document_retrieval import (
    build_document_answer_messages,
    retrieve_document_bundle,
)
from app.agents.evidence_recovery import recover_evidence, route_after_recover
from app.memory.memory_retriever import RAG_CATEGORIES, memory_system_message
from app.cache.metrics import record_avoided_generation
from app.cache.semantic_cache import get_cached_response, store_cached_response
from app.observability.chat_metrics import elapsed_ms, record_llm_call
from app.persistence.conversation_transcript import (
    append_turn,
    prior_conversation_text,
)

load_dotenv()

logger = logging.getLogger(__name__)

CHECKPOINT_TABLE = "hello-agent-checkpoints"
CHECKPOINT_REGION = "us-east-1"
THREAD_ID_PREFIX = "rag-agent:"

_llm = ChatOpenAI(model="gpt-4.1-mini")
_checkpointer = DynamoDBSaver(
    table_name=CHECKPOINT_TABLE,
    region_name=CHECKPOINT_REGION,
)
_graph = None


class RagGraphState(MessagesState):
    rrf_candidates: NotRequired[list]
    cross_encoder_ranked: NotRequired[list]
    evidence_chunks: NotRequired[list]
    judge_retry_count: NotRequired[int]
    judge_decision: NotRequired[str]
    judge_validated: NotRequired[bool]


class AgentNotInitialized(RuntimeError):
    """Raised when ask() or get_messages() is called before initialize()."""


def checkpoint_thread_id(thread_id: str) -> str:
    if thread_id.startswith(THREAD_ID_PREFIX):
        return thread_id
    return f"{THREAD_ID_PREFIX}{thread_id}"


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": checkpoint_thread_id(thread_id)}}


def _require_graph():
    if _graph is None:
        raise AgentNotInitialized(
            "The RAG agent has not been initialized. Call initialize() before asking questions."
        )
    return _graph


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "").strip()


def _cached_answer(response) -> str:
    if not isinstance(response, dict):
        return ""
    return str(response.get("answer") or "").strip()


def _latest_kb_payload(messages: list) -> dict:
    for message in reversed(messages or []):
        if getattr(message, "type", "") != "tool":
            continue
        if getattr(message, "name", "") != "search_knowledge_base":
            continue
        try:
            payload = json.loads(getattr(message, "content", "") or "")
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            return dict(payload)
    return {}


def _rag_payload_from_turn(question: str, messages: list) -> dict | None:
    answer = _message_text(messages[-1]) if messages else ""
    if not answer:
        return None
    payload = _latest_kb_payload(messages)
    if not payload:
        return None
    payload["answer"] = answer
    payload.setdefault("query", question)
    return payload


def _record_cached_turn(graph, config: dict, question: str, answer: str) -> None:
    try:
        graph.update_state(
            config,
            {
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            },
        )
    except Exception as exc:
        print(f"semantic cache checkpoint update skipped: {exc.__class__.__name__}")


def _print_trace(messages: list) -> None:
    llm_calls = 0
    tool_calls = 0
    print("\n--- rag agent trace ---")
    for message in messages:
        kind = getattr(message, "type", "")
        if kind == "ai":
            llm_calls += 1
            requested = getattr(message, "tool_calls", None) or []
            if requested:
                print(f"LLM call #{llm_calls} requested {len(requested)} tool(s)")
            else:
                print(f"LLM call #{llm_calls} final answer (no tools)")
        elif kind == "tool":
            tool_calls += 1
            name = getattr(message, "name", "unknown")
            print(f"Tool call #{tool_calls} {name}")
    print(f"Summary: {llm_calls} LLM call(s), {tool_calls} tool call(s)\n")


def _build_graph():
    document_llm = _llm

    def retrieve_documents(state: RagGraphState) -> dict:
        question = last_user_question(state.get("messages") or [])
        return retrieve_document_bundle(question)

    async def document_answer(state: RagGraphState, config: RunnableConfig) -> dict:
        retry_count = int(state.get("judge_retry_count") or 0)
        stage = "retry" if retry_count else "initial"
        print(f"answer generation stage={stage} retry_count={retry_count}", flush=True)
        started = time.perf_counter()
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        context = prior_conversation_text(thread_id) if thread_id else ""
        prompt = build_document_answer_messages(
            state.get("messages") or [],
            conversation_context=context,
        )
        memory = memory_system_message(RAG_CATEGORIES)
        if memory is not None:
            prompt.insert(1, memory)
        response = await document_llm.ainvoke(prompt)
        record_llm_call(response, elapsed_ms(started), role="generation")
        return {"messages": [response]}

    graph_builder = StateGraph(RagGraphState)
    graph_builder.add_node("retrieve_documents", retrieve_documents)
    graph_builder.add_node("document_answer", document_answer)
    graph_builder.add_node("answer_judge", run_answer_judge)
    graph_builder.add_node("recover_evidence", recover_evidence)
    graph_builder.add_edge(START, "retrieve_documents")
    graph_builder.add_edge("retrieve_documents", "document_answer")
    graph_builder.add_edge("document_answer", "answer_judge")
    graph_builder.add_conditional_edges(
        "answer_judge",
        route_after_judge,
        {
            "recover_evidence": "recover_evidence",
            END: END,
        },
    )
    graph_builder.add_conditional_edges(
        "recover_evidence",
        route_after_recover,
        {
            "document_answer": "document_answer",
            END: END,
        },
    )
    return graph_builder.compile(checkpointer=_checkpointer)


async def initialize() -> None:
    """Compile the RAG LangGraph agent."""
    global _graph
    _graph = _build_graph()
    print("RAG agent compiled")


async def ask(question: str, thread_id: str) -> dict:
    graph = _require_graph()
    config = _thread_config(thread_id)
    cached = get_cached_response(question)
    answer = _cached_answer(cached)
    if answer:
        record_avoided_generation()
        _record_cached_turn(graph, config, question, answer)
        append_turn(thread_id, question, answer, source="rag")
        return {"answer": answer, "cache_hit": True}

    snapshot = graph.get_state(config)
    prior_count = (
        len(snapshot.values.get("messages", [])) if snapshot.values else 0
    )
    result = await graph.ainvoke(
        {
            "messages": [{"role": "user", "content": question}],
            "rrf_candidates": [],
            "cross_encoder_ranked": [],
            "evidence_chunks": [],
            "judge_retry_count": 0,
            "judge_decision": "",
            "judge_validated": False,
        },
        config,
    )
    _print_trace(result["messages"][prior_count:])
    turn = result["messages"][prior_count:]
    answer = _message_text(result["messages"][-1])
    payload = _rag_payload_from_turn(question, turn)
    validated = bool(result.get("judge_validated"))
    if not validated:
        logger.info("semantic cache store skipped (unvalidated document answer)")
    elif payload:
        store_cached_response(question, payload)
    else:
        logger.info("semantic cache store skipped (no RAG payload this turn)")
    append_turn(thread_id, question, answer, source="rag")
    return {"answer": answer, "cache_hit": False}


def get_messages(thread_id: str) -> list:
    graph = _require_graph()
    snapshot = graph.get_state(_thread_config(thread_id))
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
    _checkpointer.delete_thread(checkpoint_thread_id(thread_id))
