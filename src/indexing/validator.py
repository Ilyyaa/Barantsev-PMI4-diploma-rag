# src/indexing/validator.py

from __future__ import annotations

from src.chunking.models import Chunk, ChunkingResult


def get_indexable_chunks(
    chunking_result: ChunkingResult,
) -> tuple[list[Chunk], list[str] | None]:
    warnings: list[str] = []

    if chunking_result.status != "success":
        return [], [
            f"chunking_result status is {chunking_result.status!r}, expected 'success'"
        ]

    if chunking_result.ready_for_indexing is not True:
        return [], ["chunking_result is not ready for indexing"]

    chunked_document = chunking_result.chunked_document
    if chunked_document is None:
        return [], ["chunking_result.chunked_document is None"]

    chunks = chunked_document.chunks
    if not chunks:
        return [], ["chunked_document.chunks is empty"]

    chunk_ids: list[str] = []
    for chunk in chunks:
        if not chunk.chunk_id:
            raise ValueError("chunk_id must not be empty")
        chunk_ids.append(chunk.chunk_id)

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("duplicate chunk_id found")

    valid_chunks: list[Chunk] = []
    for chunk in chunks:
        if not chunk.chunk_text.strip():
            warnings.append(f"empty chunk_text: {chunk.chunk_id}")
            continue
        valid_chunks.append(chunk)

    return valid_chunks, warnings or None
