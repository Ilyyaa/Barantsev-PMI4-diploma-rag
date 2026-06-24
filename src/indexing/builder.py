# src/indexing/builder.py

from __future__ import annotations

from datetime import datetime

from src.chunking.models import Chunk
from src.indexing.models import IndexedChunk


def build_indexed_chunks(
    *,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    content_hash: str,
    created_at: datetime,
    embedding_dimension: int,
) -> list[IndexedChunk]:
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks count and embeddings count mismatch: "
            f"{len(chunks)} != {len(embeddings)}"
        )

    indexed_chunks: list[IndexedChunk] = []

    for chunk, embedding in zip(chunks, embeddings):
        if len(embedding) != embedding_dimension:
            raise ValueError(
                f"embedding dimension mismatch for chunk {chunk.chunk_id!r}: "
                f"{len(embedding)} != {embedding_dimension}"
            )

        indexed_chunks.append(
            IndexedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                chunk_text=chunk.chunk_text,
                embedding=embedding,
                chunk_order=chunk.chunk_order,
                source_path=chunk.source_path,
                document_title=chunk.document_title,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                char_count=chunk.char_count,
                token_count=chunk.token_count,
                content_hash=content_hash,
                created_at=created_at,
            )
        )

    return indexed_chunks

