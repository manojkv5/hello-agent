-- Local embedding + pgvector storage for knowledge-base chunks.
-- Does not create or alter the experimental rag_documents table.
-- The pgvector extension is already enabled on this database.

CREATE TABLE IF NOT EXISTS rag_document_chunks (
    id BIGSERIAL PRIMARY KEY,
    source VARCHAR(500) NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT rag_document_chunks_source_chunk_key UNIQUE (source, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_rag_document_chunks_source
    ON rag_document_chunks (source);
