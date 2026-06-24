# src/chunking/models.py

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    source_path: str
    document_title: str

    chunk_text: str

    chunk_order: int

    start_offset: int | None
    end_offset: int | None

    char_count: int
    token_count: int | None


@dataclass(slots=True)
class ChunkedDocument:
    document_id: str
    source_path: str
    document_title: str
    content_hash: str

    chunks: list[Chunk]

    chunk_count: int
    total_char_count: int

    created_at: datetime


@dataclass(slots=True)
class ChunkingResult:
    document_id: str
    source_path: str
    status: str

    chunked_document: ChunkedDocument | None

    ready_for_indexing: bool

    errors: list[str] | None
    warnings: list[str] | None

    processing_started_at: datetime | None
    processing_finished_at: datetime | None
