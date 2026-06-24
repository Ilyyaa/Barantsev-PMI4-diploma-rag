# src/indexing/models.py

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


INDEXING_STATUS_SUCCESS = "success"
INDEXING_STATUS_SKIPPED = "skipped"
INDEXING_STATUS_FAILED = "failed"


@dataclass(slots=True)
class IndexedChunk:
    chunk_id: str
    document_id: str

    chunk_text: str
    embedding: list[float]

    chunk_order: int

    source_path: str
    document_title: str

    start_offset: int | None
    end_offset: int | None

    char_count: int
    token_count: int | None

    content_hash: str

    created_at: datetime


@dataclass(slots=True)
class IndexingResult:
    document_id: str
    source_path: str
    status: str

    indexed_chunk_ids: list[str]
    indexed_chunk_count: int
    embedding_model: str
    embedding_dimension: int

    ready_for_retrieval: bool

    errors: list[str] | None
    warnings: list[str] | None

    processing_started_at: datetime | None
    processing_finished_at: datetime | None
