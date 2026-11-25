"""Generate alternative search queries from the original question and rewrite."""

import logging
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.observability.chat_metrics import elapsed_ms, record_llm_call

load_dotenv()

logger = logging.getLogger(__name__)

# Same model as the Chat Agent / query rewriter; uses existing OPENAI_API_KEY.
_llm = ChatOpenAI(model="gpt-4.1-mini")

_MULTI_QUERY_HINT = SystemMessage(
    content=(
        "You generate alternative search queries for a document knowledge base.\n"
        "You will receive the user's original question and one rewritten search "
        "query. Produce exactly two additional search queries.\n"
        "The alternatives must stay on the same information need, but use "
        "meaningfully different wording or search perspectives (for example "
        "keyword-style vs. natural-language, or a narrower vs. related-concept "
        "phrasing).\n"
        "Do not answer the question. "
        "Do not invent facts, amounts, names, or document content. "
        "Do not produce unrelated or overly broad queries. "
        "Do not repeat the rewritten query or each other.\n"
        "Return only the two queries, one per line, with no numbering or extra text."
    )
)


def _message_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def _normalize(text: str) -> str:
    return " ".join((text or "").strip().strip("\"'`").split())


def _dedupe(queries: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in queries:
        key = item.casefold()
        if not item or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def generate_alternative_queries(
    original_question: str,
    rewritten_query: str,
) -> list[str]:
    """Return up to two diverse alternatives, or [] if generation fails."""
    original = _normalize(original_question if isinstance(original_question, str) else "")
    rewritten = _normalize(rewritten_query if isinstance(rewritten_query, str) else "")
    if not original and not rewritten:
        return []
    prompt = (
        f"Original question: {original or rewritten}\n"
        f"Rewritten query: {rewritten or original}\n"
        "Write two alternative search queries."
    )
    started = time.perf_counter()
    try:
        response = _llm.invoke([_MULTI_QUERY_HINT, HumanMessage(content=prompt)])
        record_llm_call(response, elapsed_ms(started))
        lines = [
            _normalize(line.lstrip("0123456789.-) ").strip())
            for line in _message_text(response).splitlines()
        ]
        blocked = {value.casefold() for value in (original, rewritten) if value}
        alternatives = [
            line
            for line in _dedupe(lines)
            if line.casefold() not in blocked
        ]
        return alternatives[:2]
    except Exception as exc:
        record_llm_call(None, elapsed_ms(started))
        logger.warning(
            "Multi-query generation failed; using the rewritten query alone: %s",
            exc,
        )
        return []
