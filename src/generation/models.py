from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


GENERATION_STATUS_SUCCESS = "success"
GENERATION_STATUS_SKIPPED = "skipped"
GENERATION_STATUS_FAILED = "failed"


@dataclass(slots=True)
class PromptMessage:
    role: str
    content: str


@dataclass(slots=True)
class GenerationResponse:
    answer_text: str


@dataclass(slots=True)
class GenerationResult:
    query: str
    status: str

    answer_text: str

    errors: list[str] | None
    warnings: list[str] | None

    processing_started_at: datetime | None
    processing_finished_at: datetime | None
