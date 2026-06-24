# src/chunking/pipeline.py

from __future__ import annotations

from datetime import datetime, timezone

from src.ingestion.models import NormalizedDocument

from .config import ChunkingConfig
from .models import Chunk, ChunkedDocument, ChunkingResult
from .splitters import split_text_fixed_size


class ChunkingPipeline:
    def __init__(self, config: ChunkingConfig) -> None:
        self.config = config

    def process(
        self,
        document: NormalizedDocument,
    ) -> ChunkingResult:
        started_at = datetime.now(timezone.utc)

        try:
            chunked_document, warnings = _build_chunked_document(
                document=document,
                config=self.config,
            )

            status = "success" if chunked_document.chunks else "skipped"

            return ChunkingResult(
                document_id=document.document_id,
                source_path=document.source_path,
                status=status,
                chunked_document=chunked_document,
                ready_for_indexing=status == "success",
                errors=None,
                warnings=warnings or None,
                processing_started_at=started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

        except Exception as error:
            return ChunkingResult(
                document_id=document.document_id,
                source_path=document.source_path,
                status="failed",
                chunked_document=None,
                ready_for_indexing=False,
                errors=[str(error)],
                warnings=None,
                processing_started_at=started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

def _build_chunked_document(
    *,
    document: NormalizedDocument,
    config: ChunkingConfig,
) -> tuple[ChunkedDocument, list[str]]:
    chunks, warnings = _build_chunks(
        document=document,
        config=config,
    )

    return (
        ChunkedDocument(
            document_id=document.document_id,
            source_path=document.source_path,
            document_title=document.document_title,
            content_hash=document.content_hash,
            chunks=chunks,
            chunk_count=len(chunks),
            total_char_count=sum(chunk.char_count for chunk in chunks),
            created_at=datetime.now(timezone.utc),
        ),
        warnings,
    )


def _build_chunks(
    *,
    document: NormalizedDocument,
    config: ChunkingConfig,
) -> tuple[list[Chunk], list[str]]:
    if document.normalized_text.strip() == "":
        return [], ["empty_normalized_text"]

    split_chunks = split_text_fixed_size(
        text=document.normalized_text,
        max_chunk_size=config.max_chunk_size,
        chunk_overlap=config.chunk_overlap,
        min_chunk_size=config.min_chunk_size,
    )

    chunks: list[Chunk] = []

    for chunk_order, split_chunk in enumerate(split_chunks):
        chunks.append(
            Chunk(
                chunk_id=_build_chunk_id(
                    document_id=document.document_id,
                    chunk_order=chunk_order,
                ),
                document_id=document.document_id,
                source_path=document.source_path,
                document_title=document.document_title,
                chunk_text=split_chunk.chunk_text,
                chunk_order=chunk_order,
                start_offset=split_chunk.start_offset,
                end_offset=split_chunk.end_offset,
                char_count=len(split_chunk.chunk_text),
                token_count=None,
            )
        )

    return chunks, []


def _build_chunk_id(*, document_id: str, chunk_order: int) -> str:
    return f"{document_id}::chunk::{chunk_order:03d}"

