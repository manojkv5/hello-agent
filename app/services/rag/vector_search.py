"""Query-facing wrapper around the existing pgvector cosine search."""

from app.services.rag import embedding_service, rag_repository
from app.services.rag.embedding_service import EmbeddingError
from app.services.rag.rag_repository import RagRepositoryError

DEFAULT_VECTOR_TOP_K = 10


def search_vector_chunks(
    query: str,
    top_k: int = DEFAULT_VECTOR_TOP_K,
    similarity_threshold: float | None = None,
) -> list[dict]:
    """Embed a question and return pgvector cosine-similarity hits.

    Reuses embedding_service and rag_repository.search_similar_chunks so the
    Chat Agent path is unchanged.
    """
    question = (query or "").strip() if isinstance(query, str) else ""
    if not question:
        raise RagRepositoryError("Search query must be a non-empty string.")
    try:
        embedding = embedding_service.embed_query(question)
    except EmbeddingError as exc:
        raise RagRepositoryError(str(exc)) from exc
    kwargs = {
    "top_k": top_k,
    "similarity_threshold": -1.0,
    }
    if similarity_threshold is not None:
        kwargs["similarity_threshold"] = similarity_threshold
    hits = rag_repository.search_similar_chunks(embedding, **kwargs)
    return [
        {
            "source": item["source"],
            "chunk_index": item["chunk_index"],
            "content": item["content"],
            "metadata": item.get("metadata") or {},
            "similarity": item.get("similarity"),
        }
        for item in hits
    ]
