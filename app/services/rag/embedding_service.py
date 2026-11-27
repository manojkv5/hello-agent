"""Local Sentence Transformers embeddings for RAG ingestion and search."""

from __future__ import annotations

import time

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
MAX_SEQUENCE_LENGTH = 256
TARGET_CHUNK_TOKENS = 180
CHUNK_OVERLAP_TOKENS = 40
ENCODE_BATCH_SIZE = 32

_model = None
_model_load_ms: float | None = None


class EmbeddingError(ValueError):
    """Raised when input text or generated embeddings are invalid."""


def last_model_load_ms() -> float | None:
    """Duration of the most recent cold model load, or None if already loaded."""
    return _model_load_ms


def get_model():
    """Load the MiniLM model once and reuse it for later calls."""
    global _model, _model_load_ms
    if _model is None:
        from sentence_transformers import SentenceTransformer

        started = time.perf_counter()
        model = SentenceTransformer(MODEL_NAME)
        model.max_seq_length = MAX_SEQUENCE_LENGTH
        _model = model
        _model_load_ms = (time.perf_counter() - started) * 1000.0
    else:
        _model_load_ms = None
    return _model


def get_tokenizer():
    return get_model().tokenizer


def count_tokens(text: str) -> int:
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text or "", add_special_tokens=False))


def _as_vectors(raw) -> list[list[float]]:
    import numpy as np

    vectors = np.asarray(raw, dtype=float)
    if vectors.size == 0:
        return []
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.shape[1] != EMBEDDING_DIMENSIONS:
        raise EmbeddingError(
            f"Expected {EMBEDDING_DIMENSIONS}-dimension embeddings, "
            f"got shape {tuple(vectors.shape)}."
        )
    return vectors.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of non-empty strings. Each vector has 384 dimensions."""
    if not isinstance(texts, list):
        raise EmbeddingError("texts must be a list of strings.")
    cleaned: list[str] = []
    for item in texts:
        if not isinstance(item, str) or not item.strip():
            raise EmbeddingError("Each embedding input must be a non-empty string.")
        cleaned.append(item.strip())
    if not cleaned:
        return []
    vectors = get_model().encode(
        cleaned,
        batch_size=ENCODE_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return _as_vectors(vectors)


def embed_query(text: str) -> list[float]:
    """Embed a single search question."""
    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError("Query text must be a non-empty string.")
    return embed_texts([text])[0]


def embed_text(text: str) -> list[float]:
    return embed_query(text)
