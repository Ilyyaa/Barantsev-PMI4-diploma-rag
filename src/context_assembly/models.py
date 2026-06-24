from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


CONTEXT_ASSEMBLY_STATUS_SUCCESS = "success"
CONTEXT_ASSEMBLY_STATUS_SKIPPED = "skipped"
CONTEXT_ASSEMBLY_STATUS_FAILED = "failed"


@dataclass(slots=True)
class ContextSource:
    chunk_id: str
    document_id: str
    source_path: str
    document_title: str
    chunk_order: int


@dataclass(slots=True)
class ContextAssemblyResult:
    query: str
    status: str

    context_text: str
    sources: list[ContextSource]

    total_char_count: int

    errors: list[str] | None
    warnings: list[str] | None

    processing_started_at: datetime | None
    processing_finished_at: datetime | None
