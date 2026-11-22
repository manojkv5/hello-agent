"""PostgreSQL pgvector persistence and cosine similarity search for RAG chunks."""

from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Json

from app.db import get_connection
from app.services.rag.embedding_service import EMBEDDING_DIMENSIONS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_FILE = PROJECT_ROOT / "scripts" / "sql" / "create_rag_document_chunks.sql"
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
DEFAULT_SIMILARITY_THRESHOLD = 0.45

CREATE_COSINE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_rag_document_chunks_embedding_cosine
ON rag_document_chunks
USING hnsw (embedding vector_cosine_ops)
"""

DELETE_SOURCE_SQL = """
DELETE FROM rag_document_chunks
WHERE source = %s
"""

INSERT_CHUNK_SQL = """
INSERT INTO rag_document_chunks (
    source, chunk_index, content, embedding, metadata
)
VALUES (%s, %s, %s, %s::vector, %s)
"""

COUNT_SOURCE_SQL = """
SELECT COUNT(*) AS chunk_count
FROM rag_document_chunks
WHERE source = %s
"""

SEARCH_SQL = """
SELECT
    source,
    chunk_index,
    content,
    metadata,
    embedding <=> %s::vector AS distance,
    1 - (embedding <=> %s::vector) AS similarity
FROM rag_document_chunks
WHERE 1 - (embedding <=> %s::vector) >= %s
ORDER BY embedding <=> %s::vector
LIMIT %s
"""

COUNT_ALL_SQL = """
SELECT COUNT(*) AS chunk_count
FROM rag_document_chunks
"""


class RagRepositoryError(RuntimeError):
    """Raised when RAG persistence or search fails."""


def _vector_literal(embedding: list[float]) -> str:
    if not embedding or len(embedding) != EMBEDDING_DIMENSIONS:
        raise RagRepositoryError(
            f"Embedding must have {EMBEDDING_DIMENSIONS} dimensions."
        )
    return "[" + ",".join(str(float(value)) for value in embedding) + "]"


def _normalize_top_k(top_k: int | None) -> int:
    if top_k is None:
        return DEFAULT_TOP_K
    try:
        value = int(top_k)
    except (TypeError, ValueError) as exc:
        raise RagRepositoryError("top_k must be a positive integer.") from exc
    if value < 1:
        raise RagRepositoryError("top_k must be a positive integer.")
    return min(value, MAX_TOP_K)


def _normalize_similarity_threshold(similarity_threshold) -> float:
    if similarity_threshold is None:
        return DEFAULT_SIMILARITY_THRESHOLD
    if isinstance(similarity_threshold, bool):
        raise RagRepositoryError(
            "similarity_threshold must be a number between -1.0 and 1.0."
        )
    try:
        value = float(similarity_threshold)
    except (TypeError, ValueError) as exc:
        raise RagRepositoryError(
            "similarity_threshold must be a number between -1.0 and 1.0."
        ) from exc
    if value < -1.0 or value > 1.0:
        raise RagRepositoryError(
            "similarity_threshold must be between -1.0 and 1.0."
        )
    return value


def _statements_from_schema_file() -> list[str]:
    text = SCHEMA_FILE.read_text(encoding="utf-8")
    statements = []
    for part in text.split(";"):
        sql = "\n".join(
            line for line in part.splitlines() if not line.strip().startswith("--")
        ).strip()
        if sql:
            statements.append(sql)
    return statements


def ensure_schema() -> None:
    """Create rag_document_chunks if needed. Does not touch rag_documents."""
    statements = _statements_from_schema_file()
    with get_connection() as connection:
        with connection:
            with connection.cursor() as cursor:
                for statement in statements:
                    cursor.execute(statement)
        try:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(CREATE_COSINE_INDEX_SQL)
        except Exception:
            # Older pgvector builds may not support HNSW; table search still works.
            pass


def replace_source_chunks(
    source: str,
    chunks: list[dict],
) -> int:
    """Replace all chunks for a source in one transaction."""
    source_name = (source or "").strip()
    if not source_name:
        raise RagRepositoryError("Document source is required.")
    if len(source_name) > 500:
        raise RagRepositoryError("Document source must be 500 characters or fewer.")

    with get_connection() as connection:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(DELETE_SOURCE_SQL, (source_name,))
                for chunk in chunks:
                    embedding = chunk["embedding"]
                    cursor.execute(
                        INSERT_CHUNK_SQL,
                        (
                            source_name,
                            int(chunk["chunk_index"]),
                            chunk["content"],
                            _vector_literal(embedding),
                            Json(chunk.get("metadata") or {}),
                        ),
                    )
    return len(chunks)


def count_chunks(source: str | None = None) -> int:
    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            if source:
                cursor.execute(COUNT_SOURCE_SQL, (source,))
            else:
                cursor.execute(COUNT_ALL_SQL)
            row = cursor.fetchone()
    return int((row or {}).get("chunk_count") or 0)


def search_similar_chunks(
    embedding: list[float],
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict]:
    """Return the closest chunks by pgvector cosine distance (`<=>`)."""
    vector = _vector_literal(embedding)
    limit = _normalize_top_k(top_k)
    threshold = _normalize_similarity_threshold(similarity_threshold)
    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                SEARCH_SQL,
                (vector, vector, vector, threshold, vector, limit),
            )
            rows = cursor.fetchall()
    results = []
    for row in rows:
        results.append(
            {
                "source": row["source"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "metadata": row["metadata"] or {},
                "distance": float(row["distance"]),
                "similarity": float(row["similarity"]),
            }
        )
    return results


def delete_source(source: str) -> None:
    source_name = (source or "").strip()
    if not source_name:
        return
    with get_connection() as connection:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(DELETE_SOURCE_SQL, (source_name,))
