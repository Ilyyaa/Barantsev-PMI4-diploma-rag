from __future__ import annotations

from dataclasses import dataclass

from src.chunking.models import ChunkingResult
from src.indexing.models import IndexingResult
from src.ingestion.models import IngestionResult


@dataclass(slots=True)
class DocumentIngestionResult:
    ingestion: IngestionResult
    chunking: ChunkingResult | None
    indexing: IndexingResult | None
