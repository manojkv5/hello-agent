"""LangChain tools for local pgvector knowledge-base search."""

import json
import logging
import time

from langchain.tools import tool

from app.observability.chat_metrics import (
    elapsed_ms,
    log_metric,
    record_kb_search,
    record_llm_context,
)
from app.services.rag.embedding_service import EmbeddingError
from app.services.rag.multi_query_generator import generate_alternative_queries
from app.services.rag.multi_query_search import search_multi_query
from app.services.rag.query_rewriter import rewrite_query
from app.services.rag.rag_repository import RagRepositoryError
from app.services.rag.retrieval_pack import clear_pack, take_pack

logger = logging.getLogger(__name__)


def _search(query: str) -> dict:
    question = (query or "").strip()
    if not question:
        return {
            "success": False,
            "error_code": "INVALID_QUERY",
            "message": "Search query must be a non-empty question.",
            "chunks": [],
            "chunk_count": 0,
        }
    rewrite_started = time.perf_counter()
    rewritten = rewrite_query(question)
    search_query = rewritten or question
    alternatives = generate_alternative_queries(question, search_query)
    search_queries = [search_query]
    seen = {search_query.casefold()}
    for item in alternatives:
        text = (item or "").strip()
        if not text or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        search_queries.append(text)
    log_metric(
        "query_rewrite",
        log=logger,
        search_queries=len(search_queries),
        latency_ms=elapsed_ms(rewrite_started),
    )
    try:
        clear_pack()
        chunks = search_multi_query(search_queries, rerank_query=question)
        pack = take_pack()
    except EmbeddingError as exc:
        logger.error("Knowledge base embedding failed: %s", exc)
        return {
            "success": False,
            "error_code": "EMBEDDING_ERROR",
            "message": str(exc),
            "chunks": [],
            "chunk_count": 0,
        }
    except Exception as exc:
        logger.error("Knowledge base search failed: %s", exc)
        message = (
            str(exc)
            if isinstance(exc, RagRepositoryError)
            else "Knowledge base search failed."
        )
        return {
            "success": False,
            "error_code": "SEARCH_ERROR",
            "message": message,
            "chunks": [],
            "chunk_count": 0,
        }

    payload = {
        "success": True,
        "query": question,
        "rewritten_query": search_query,
        "search_queries": search_queries,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "source": item["source"],
                "chunk_index": item["chunk_index"],
                "content": item["content"],
                "metadata": item.get("metadata") or {},
                "similarity": item.get("similarity"),
                "distance": item.get("distance"),
            }
            for item in chunks
        ],
        "rrf_candidates": pack.get("rrf_candidates") or [],
        "cross_encoder_ranked": pack.get("cross_encoder_ranked") or [],
    }
    if not chunks:
        payload["message"] = (
            "The knowledge base is empty. No matching passages were found."
        )
    record_kb_search()
    record_llm_context(
        rewritten_query=search_query,
        search_queries=search_queries,
        chunks=payload["chunks"],
    )
    return payload


@tool
def search_knowledge_base(query: str) -> str:
    """Search the user's ingested documents and personal records for factual information.

    Use this tool whenever the user asks questions about information that may be
    contained in uploaded or ingested documents, including:

    - Insurance quotes, policies, coverage, premiums, deductibles, and discounts
    - Financial documents and account details
    - Purchase orders, invoices, and business documents
    - Contracts, agreements, and other uploaded files

    For example:
    - What car insurance quote do I have?
    - What is my collision coverage?
    - Is the Safe Driver discount included?
    - What is my insurance premium?

    Input must be a natural-language question. Returns relevant document
    passages with source filenames and retrieval scores.

    Do not answer document-specific questions from general knowledge when
    the answer may be available in the knowledge base."""
    return json.dumps(_search(query))
