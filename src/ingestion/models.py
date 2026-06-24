from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal


IngestionStatus = Literal["success", "skipped", "failed"]


@dataclass(slots=True)
class RawDocument:
    source_path: str
    document_name: str
    raw_text: str
    last_modified: datetime
    file_size: int
    encoding: str | None = None
    read_error: str | None = None


@dataclass(slots=True)
class NormalizedDocument:
    document_id: str
    source_path: str
    document_name: str
    document_title: str
    normalized_text: str
    last_modified: datetime
    content_hash: str
    normalization_applied: bool
    file_size: int | None = None
    normalization_warnings: list[str] | None = None
    detected_title_from: str | None = None


@dataclass(slots=True)
class IngestionResult:
    status: IngestionStatus
    normalized_document: NormalizedDocument | None
    ready_for_chunking: bool
    errors: list[str] | None = None
    warnings: list[str] | None = None


__all__ = [
    "IngestionStatus",
    "RawDocument",
    "NormalizedDocument",
    "IngestionResult",
]
