"""PostgreSQL full-text keyword search over ingested RAG chunks."""

from psycopg.rows import dict_row

from app.db import get_connection
from app.services.rag.rag_repository import MAX_TOP_K, RagRepositoryError

DEFAULT_KEYWORD_TOP_K = 20

KEYWORD_SEARCH_SQL = """
SELECT
    source,
    chunk_index,
    content,
    metadata,
    ts_rank(to_tsvector('english', content), query) AS keyword_rank
FROM rag_document_chunks,
     websearch_to_tsquery('english', %s) AS query
WHERE query <> ''::tsquery
  AND to_tsvector('english', content) @@ query
ORDER BY keyword_rank DESC
LIMIT %s
"""


def _normalize_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise RagRepositoryError("Search query must be a non-empty string.")
    return query.strip()


def _normalize_top_k(top_k: int | None) -> int:
    if top_k is None:
        return DEFAULT_KEYWORD_TOP_K
    if isinstance(top_k, bool):
        raise RagRepositoryError("top_k must be a positive integer.")
    try:
        value = int(top_k)
    except (TypeError, ValueError) as exc:
        raise RagRepositoryError("top_k must be a positive integer.") from exc
    if value < 1:
        raise RagRepositoryError("top_k must be a positive integer.")
    return min(value, MAX_TOP_K)


def search_keyword_chunks(query: str, top_k: int = DEFAULT_KEYWORD_TOP_K) -> list[dict]:
    """Return chunks matching PostgreSQL English full-text search, ranked by ts_rank."""
    question = _normalize_query(query)
    limit = _normalize_top_k(top_k)
    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(KEYWORD_SEARCH_SQL, (question, limit))
            rows = cursor.fetchall()
    results = []
    for row in rows:
        results.append(
            {
                "source": row["source"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "metadata": row["metadata"] or {},
                "keyword_rank": float(row["keyword_rank"]),
            }
        )
    return results
