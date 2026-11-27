"""Structured /chat performance metrics. Timing uses time.perf_counter()."""

from __future__ import annotations

import contextvars
import logging
import time
import uuid
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

BAR = "=" * 60
DASH = "-" * 60

SECTION_TITLES = {
    "cache": "1. SEMANTIC CACHE",
    "query_rewrite": "2. QUERY REWRITING",
    "hybrid": "3. HYBRID RETRIEVAL",
    "rrf": "4. RRF FUSION",
    "cross_encoder": "5. CROSS-ENCODER RERANKING",
    "llm": "6. LLM GENERATION",
    "judge": "8. ANSWER JUDGE",
    "recovery": "9. EVIDENCE RECOVERY",
}


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _fmt(key: str, value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if key == "similarity" or key.endswith("_score"):
            return f"{value:.4f}"
        if key.endswith("_ms"):
            return f"{value:.1f} ms"
        return f"{value:.1f}"
    return str(value)


def _emit(log: logging.Logger | None, lines: list[str]) -> None:
    text = "\n".join(lines)
    (log or logger).info(text)
    # Uvicorn does not show app INFO loggers; print so the console matches the section layout.
    if current() is not None:
        print(text, flush=True)


def log_request_start(request_id: str | None = None) -> None:
    lines = ["", BAR, "REQUEST START", BAR]
    if request_id:
        lines.append(f"request_id: {request_id}")
    _emit(None, lines)


def log_metric(event: str, log: logging.Logger | None = None, **fields) -> None:
    metrics = current()
    if metrics is not None and event == "cache":
        metrics.cache_status = str(fields.get("status") or "")
        metrics.skipped_retrieval = bool(fields.get("skipped_retrieval"))
        metrics.skipped_llm_generation = bool(fields.get("skipped_llm_generation"))
    if metrics is not None and event == "judge":
        record_answer_quality(str(fields.get("final_judge_decision") or ""))
    title = SECTION_TITLES.get(event, event)
    lines = ["", title, DASH]
    for key, value in fields.items():
        lines.append(f"{key}: {_fmt(key, value)}")
    _emit(log, lines)


@dataclass
class ChatRequestMetrics:
    request_id: str | None = None
    cache_status: str = ""
    skipped_retrieval: bool = False
    skipped_llm_generation: bool = False
    llm_calls: int = 0
    llm_ms: float = 0.0
    judge_calls: int = 0
    judge_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_seen: bool = False
    vector_hits: int = 0
    vector_ms: float = 0.0
    keyword_hits: int = 0
    keyword_ms: float = 0.0
    rrf_candidates: int | None = None
    rrf_ms: float = 0.0
    hybrid_calls: int = 0
    hybrid_logged: bool = False
    question: str = ""
    rewritten_query: str = ""
    search_queries: list[str] = field(default_factory=list)
    llm_chunks: list[dict] = field(default_factory=list)
    answer_quality: str = "NOT_EVALUATED"
    kb_search_calls: int = 0


_current: contextvars.ContextVar[ChatRequestMetrics | None] = contextvars.ContextVar(
    "chat_request_metrics",
    default=None,
)


def start_chat_metrics(request_id: str | None = None) -> ChatRequestMetrics:
    metrics = ChatRequestMetrics(request_id=request_id or uuid.uuid4().hex[:12])
    _current.set(metrics)
    log_request_start(metrics.request_id)
    return metrics


def current() -> ChatRequestMetrics | None:
    return _current.get()


def reset_chat_metrics() -> None:
    _current.set(None)


def record_answer_quality(decision: str) -> None:
    metrics = current()
    if metrics is None:
        return
    value = str(decision or "").strip().upper()
    if value in {"PASS", "FAIL"}:
        metrics.answer_quality = value
    elif value == "RETRY":
        metrics.answer_quality = "NOT_EVALUATED"


def record_kb_search() -> None:
    metrics = current()
    if metrics is None:
        return
    metrics.kb_search_calls += 1


def record_question(question: str) -> None:
    metrics = current()
    if metrics is None:
        return
    text = (question or "").strip() if isinstance(question, str) else ""
    if text:
        metrics.question = text


def record_llm_context(
    *,
    rewritten_query: str | None = None,
    search_queries: list[str] | None = None,
    chunks: list[dict] | None = None,
) -> None:
    metrics = current()
    if metrics is None:
        return
    if rewritten_query:
        metrics.rewritten_query = rewritten_query.strip()
    if search_queries:
        metrics.search_queries = [item for item in search_queries if item]
    recorded = []
    for item in chunks or []:
        if not isinstance(item, dict):
            continue
        recorded.append(
            {
                "source": item.get("source"),
                "chunk_index": item.get("chunk_index"),
                "content": item.get("content") or "",
            }
        )
    if recorded:
        metrics.llm_chunks = recorded


def log_llm_context() -> None:
    metrics = current()
    if metrics is None:
        return
    lines = ["", "7. LLM CONTEXT", DASH]
    lines.append(f"question: {metrics.question or 'n/a'}")
    if metrics.skipped_retrieval:
        lines.append("rewritten_query: skipped (cache HIT)")
        lines.append("chunks_sent: skipped (cache HIT)")
        _emit(None, lines)
        return
    lines.append(f"rewritten_query: {metrics.rewritten_query or 'n/a'}")
    if metrics.search_queries:
        lines.append("search_queries:")
        for query in metrics.search_queries:
            lines.append(f"  - {query}")
    else:
        lines.append("search_queries: n/a")
    if not metrics.llm_chunks:
        lines.append("chunks_sent: 0 (knowledge-base tool was not used)")
        _emit(None, lines)
        return
    lines.append(f"chunks_sent: {len(metrics.llm_chunks)}")
    for index, chunk in enumerate(metrics.llm_chunks, start=1):
        lines.append("")
        lines.append(
            f"[{index}] source={chunk.get('source')} "
            f"chunk_index={chunk.get('chunk_index')}"
        )
        lines.append(chunk.get("content") or "")
    _emit(None, lines)


def _usage_from_response(response) -> tuple[int | None, int | None, int | None]:
    meta = getattr(response, "usage_metadata", None)
    if not isinstance(meta, dict):
        resp_meta = getattr(response, "response_metadata", None) or {}
        if isinstance(resp_meta, dict):
            meta = (
                resp_meta.get("token_usage")
                or resp_meta.get("usage")
                or resp_meta.get("usage_metadata")
            )
    if not isinstance(meta, dict):
        return None, None, None
    prompt = meta.get("input_tokens", meta.get("prompt_tokens"))
    completion = meta.get("output_tokens", meta.get("completion_tokens"))
    total = meta.get("total_tokens")
    try:
        prompt_n = int(prompt) if prompt is not None else None
    except (TypeError, ValueError):
        prompt_n = None
    try:
        completion_n = int(completion) if completion is not None else None
    except (TypeError, ValueError):
        completion_n = None
    try:
        total_n = int(total) if total is not None else None
    except (TypeError, ValueError):
        total_n = None
    return prompt_n, completion_n, total_n


def record_llm_call(response=None, latency_ms: float = 0.0, *, role: str = "generation") -> None:
    metrics = current()
    if metrics is None:
        return
    latency = max(0.0, float(latency_ms))
    if role == "judge":
        metrics.judge_calls += 1
        metrics.judge_ms += latency
    else:
        metrics.llm_calls += 1
        metrics.llm_ms += latency
    prompt, completion, total = _usage_from_response(response)
    if prompt is None and completion is None and total is None:
        return
    metrics.tokens_seen = True
    if prompt is not None:
        metrics.prompt_tokens += prompt
    if completion is not None:
        metrics.completion_tokens += completion
    if total is not None:
        metrics.total_tokens += total
    elif prompt is not None or completion is not None:
        metrics.total_tokens += (prompt or 0) + (completion or 0)


def record_hybrid(
    *,
    vector_hits: int,
    vector_ms: float,
    keyword_hits: int,
    keyword_ms: float,
    rrf_candidates: int,
    rrf_ms: float,
) -> None:
    metrics = current()
    if metrics is None:
        log_metric(
            "hybrid",
            vector_hits=vector_hits,
            vector_ms=vector_ms,
            keyword_hits=keyword_hits,
            keyword_ms=keyword_ms,
        )
        log_metric(
            "rrf",
            rrf_candidates=rrf_candidates,
            rrf_ms=rrf_ms,
        )
        return
    metrics.hybrid_calls += 1
    metrics.vector_hits += vector_hits
    metrics.vector_ms += vector_ms
    metrics.keyword_hits += keyword_hits
    metrics.keyword_ms += keyword_ms
    metrics.rrf_ms += rrf_ms
    metrics.rrf_candidates = rrf_candidates


def record_rrf_merge(candidates: int, fuse_ms: float) -> None:
    metrics = current()
    if metrics is None:
        return
    metrics.rrf_candidates = candidates
    metrics.rrf_ms += max(0.0, float(fuse_ms))


def log_hybrid_metrics() -> None:
    metrics = current()
    if metrics is None or metrics.hybrid_calls == 0 or metrics.hybrid_logged:
        return
    log_metric(
        "hybrid",
        vector_hits=metrics.vector_hits,
        vector_ms=metrics.vector_ms,
        keyword_hits=metrics.keyword_hits,
        keyword_ms=metrics.keyword_ms,
    )
    log_metric(
        "rrf",
        rrf_candidates=metrics.rrf_candidates,
        rrf_ms=metrics.rrf_ms,
    )
    metrics.hybrid_logged = True


def log_llm_metrics() -> None:
    metrics = current()
    if metrics is None:
        return
    fields = {
        "calls": metrics.llm_calls,
        "latency_ms": metrics.llm_ms,
    }
    if metrics.skipped_llm_generation:
        fields["answer_generation"] = "skipped"
    if metrics.tokens_seen:
        fields["prompt_tokens"] = metrics.prompt_tokens
        fields["completion_tokens"] = metrics.completion_tokens
        fields["total_tokens"] = metrics.total_tokens
    else:
        fields["prompt_tokens"] = None
        fields["completion_tokens"] = None
        fields["total_tokens"] = None
    log_metric("llm", **fields)
    log_llm_context()


def log_request_metrics(total_ms: float) -> None:
    metrics = current()
    extra_rows: list[tuple[str, str]] = []
    if metrics and metrics.cache_status:
        extra_rows.append(("Cache", metrics.cache_status))
        if metrics.skipped_retrieval:
            extra_rows.append(("Retrieval", "skipped"))
        if metrics.skipped_llm_generation:
            extra_rows.append(("Answer generation", "skipped"))
    from app.security.console_log_formatter import finish_console_report

    finish_console_report(
        total_ms=total_ms,
        llm_calls=metrics.llm_calls if metrics else None,
        extra_rows=extra_rows or None,
        request_id=metrics.request_id if metrics else None,
        answer_quality=metrics.answer_quality if metrics else "NOT_EVALUATED",
        kb_search_calls=metrics.kb_search_calls if metrics else 0,
    )
    reset_chat_metrics()
