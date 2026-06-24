from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


RETRIEVAL_STATUS_SUCCESS = "success"
RETRIEVAL_STATUS_SKIPPED = "skipped"
RETRIEVAL_STATUS_FAILED = "failed"


@dataclass(slots=True)
class RetrievalQuery:
    query: str
    top_k: int

    search_mode: str
    rrf_k: int


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str

    chunk_text: str
    score: float

    source_path: str
    document_title: str

    chunk_order: int
    start_offset: int | None
    end_offset: int | None

    vector_score: float | None = None
    lexical_score: float | None = None
    rerank_score: float | None = None
    retrieval_method: str = "vector"


@dataclass(slots=True)
class RetrievalResult:
    query: str
    status: str

    results: list[RetrievedChunk]

    errors: list[str] | None
    warnings: list[str] | None

    processing_started_at: datetime | None
    processing_finished_at: datetime | None
