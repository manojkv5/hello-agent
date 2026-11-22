"""Load, chunk, embed, and store documents in pgvector."""

from __future__ import annotations

from pathlib import Path

from app.services.rag import embedding_service, rag_repository
from app.services.rag.embedding_service import (
    CHUNK_OVERLAP_TOKENS,
    MAX_SEQUENCE_LENGTH,
    TARGET_CHUNK_TOKENS,
)

SUPPORTED_SUFFIXES = {".pdf", ".txt"}


class DocumentIngestionError(RuntimeError):
    """Raised when a document cannot be loaded, chunked, or stored."""


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)
    raise DocumentIngestionError(f"Unsupported document type: {path.suffix}")


def split_text_into_chunks(text: str) -> list[str]:
    """Split text into tokenizer-verified MiniLM windows (~150–200 tokens)."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []

    tokenizer = embedding_service.get_tokenizer()
    original_limit = getattr(tokenizer, "model_max_length", None)
    tokenizer.model_max_length = 1_000_000
    try:
        token_ids = tokenizer.encode(
            cleaned,
            add_special_tokens=False,
            truncation=False,
        )
    finally:
        if original_limit is not None:
            tokenizer.model_max_length = original_limit
    if not token_ids:
        return []

    window = min(TARGET_CHUNK_TOKENS, MAX_SEQUENCE_LENGTH - 2)
    overlap = min(CHUNK_OVERLAP_TOKENS, window // 2)
    step = max(window - overlap, 1)
    chunks: list[str] = []
    start = 0
    while start < len(token_ids):
        piece = token_ids[start : start + window]
        decoded = tokenizer.decode(piece, skip_special_tokens=True).strip()
        if decoded:
            token_count = embedding_service.count_tokens(decoded)
            if token_count > MAX_SEQUENCE_LENGTH - 2:
                raise DocumentIngestionError(
                    f"Chunk exceeded the MiniLM token limit ({token_count} tokens)."
                )
            chunks.append(decoded)
        if start + window >= len(token_ids):
            break
        start += step
    return chunks


def ingest_document(path: str | Path) -> dict:
    """Replace stored chunks for one PDF or TXT file."""
    document_path = Path(path)
    if not document_path.is_file():
        raise DocumentIngestionError(f"Document not found: {document_path}")
    if document_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise DocumentIngestionError(
            f"Unsupported document type: {document_path.suffix}"
        )

    text = extract_text(document_path)
    chunks = split_text_into_chunks(text)
    if not chunks:
        raise DocumentIngestionError(
            f"No extractable text in document: {document_path.name}"
        )

    embeddings = embedding_service.embed_texts(chunks)
    records = [
        {
            "chunk_index": index,
            "content": content,
            "embedding": embedding,
            "metadata": {
                "filename": document_path.name,
                "suffix": document_path.suffix.lower(),
            },
        }
        for index, (content, embedding) in enumerate(zip(chunks, embeddings))
    ]
    stored = rag_repository.replace_source_chunks(document_path.name, records)
    return {
        "source": document_path.name,
        "chunk_count": stored,
        "embedding_dimensions": embedding_service.EMBEDDING_DIMENSIONS,
        "path": str(document_path),
    }


def ingest_folder(folder: str | Path) -> dict:
    """Ingest every supported PDF and TXT file in a folder."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise DocumentIngestionError(f"Document folder not found: {folder_path}")

    files = sorted(
        path
        for path in folder_path.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    results = []
    failures = []
    for path in files:
        try:
            results.append(ingest_document(path))
        except Exception as exc:
            failures.append({"path": str(path), "error": str(exc)})
    return {
        "folder": str(folder_path),
        "document_count": len(files),
        "ingested_count": len(results),
        "chunk_count": sum(item["chunk_count"] for item in results),
        "embedding_dimensions": embedding_service.EMBEDDING_DIMENSIONS,
        "documents": results,
        "failures": failures,
    }
