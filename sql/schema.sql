-- schema.sql

BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    document_name TEXT NOT NULL,
    document_title TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    last_modified TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('success', 'skipped', 'failed')),
    ready_for_chunking BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS indexed_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding VECTOR(1024) NOT NULL,
    chunk_order INTEGER NOT NULL,

    source_path TEXT NOT NULL,
    document_title TEXT NOT NULL,

    start_offset INTEGER NULL,
    end_offset INTEGER NULL,

    char_count INTEGER NOT NULL,
    token_count INTEGER NULL,

    content_hash TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_indexed_chunks_embedding_hnsw
ON indexed_chunks
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_indexed_chunks_chunk_text_bm25
ON indexed_chunks
USING bm25 (chunk_text)
WITH (text_config = 'russian');

COMMIT;
