"""Rewrite user questions into search-friendly queries using the project LLM."""

import logging
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.observability.chat_metrics import elapsed_ms, record_llm_call

load_dotenv()

logger = logging.getLogger(__name__)

# Same model as the Chat Agent / supervisor; uses existing OPENAI_API_KEY.
_llm = ChatOpenAI(model="gpt-4.1-mini")

_REWRITE_HINT = SystemMessage(
    content=(
        "You rewrite a user's question into a focused search query for a "
        "document knowledge base.\n"
        "Understand the underlying information need. Identify important "
        "concepts and domain-specific terminology.\n"
        "Expand the question with relevant synonyms and alternative "
        "expressions that documents are likely to use.\n"
        "When the question is insurance-related, include applicable policy "
        "language such as discounts, premium, coverage, deductible, payment "
        "plans, and policy benefits. For questions about rewards or benefits "
        "for good, consistent, or on-time payment behavior, include natural "
        "document phrasing such as payment-related discounts, responsible "
        "payment, on-time payment discounts, payment history rewards, and "
        "discount amounts. Do not assert that any specific product, discount, "
        "or amount exists.\n"
        "Prefer a short, focused query over a long list of loosely related "
        "expansions.\n"
        "Do not answer the question. "
        "Do not invent facts, dollar amounts, names, dates, coverage values, "
        "policy details, or document content.\n"
        "Preserve the user's original intent. "
        "Return only the rewritten search query as a single line of text."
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


def rewrite_query(question: str) -> str:
    """Return a search-oriented rewrite, or the original question on failure."""
    original = (question or "").strip() if isinstance(question, str) else ""
    if not original:
        return original
    started = time.perf_counter()
    try:
        response = _llm.invoke([_REWRITE_HINT, HumanMessage(content=original)])
        record_llm_call(response, elapsed_ms(started))
        rewritten = _message_text(response).strip().strip("\"'`")
        rewritten = " ".join(rewritten.split())
        if not rewritten:
            return original
        return rewritten
    except Exception as exc:
        record_llm_call(None, elapsed_ms(started))
        logger.warning("Query rewrite failed; using the original question: %s", exc)
        return original
