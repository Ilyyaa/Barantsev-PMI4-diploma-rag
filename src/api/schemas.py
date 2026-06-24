from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.qa.models import QARunResult


class QARequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, gt=0)
    search_mode: Literal["vector", "lexical", "hybrid"] | None = None
    include_sources: bool = True
    include_context: bool = False
    include_status: bool = True


class SourceResponse(BaseModel):
    chunk_id: str
    document_id: str
    source_path: str
    document_title: str
    chunk_order: int


class StageStatusesResponse(BaseModel):
    retrieval: str
    context_assembly: str
    generation: str


class ProcessingTimestampsResponse(BaseModel):
    started_at: datetime | None
    finished_at: datetime | None


class QAResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What is geo-redundancy?",
                "status": "success",
                "answer": "Geo-redundancy ...",
                "sources": [],
                "context": None,
                "stage_statuses": {
                    "retrieval": "success",
                    "context_assembly": "success",
                    "generation": "success",
                },
                "errors": [],
                "warnings": [],
            }
        }
    )

    query: str
    status: str
    answer: str
    sources: list[SourceResponse] | None
    context: str | None
    stage_statuses: StageStatusesResponse | None
    errors: list[str]
    warnings: list[str]
    processing: ProcessingTimestampsResponse


class HealthResponse(BaseModel):
    status: str


class ReadinessResponse(BaseModel):
    status: str
    qa_service_initialized: bool


def qa_response_from_result(
    result: QARunResult,
    *,
    include_sources: bool,
    include_context: bool,
    include_status: bool,
) -> QAResponse:
    return QAResponse(
        query=result.query,
        status=result.status,
        answer=result.generation_result.answer_text,
        sources=(
            [
                SourceResponse(
                    chunk_id=source.chunk_id,
                    document_id=source.document_id,
                    source_path=source.source_path,
                    document_title=source.document_title,
                    chunk_order=source.chunk_order,
                )
                for source in result.context_assembly_result.sources
            ]
            if include_sources
            else None
        ),
        context=(
            result.context_assembly_result.context_text if include_context else None
        ),
        stage_statuses=(
            StageStatusesResponse(
                retrieval=result.retrieval_result.status,
                context_assembly=result.context_assembly_result.status,
                generation=result.generation_result.status,
            )
            if include_status
            else None
        ),
        errors=_collect_messages(
            result.retrieval_result.errors,
            result.context_assembly_result.errors,
            result.generation_result.errors,
        ),
        warnings=_collect_messages(
            result.retrieval_result.warnings,
            result.context_assembly_result.warnings,
            result.generation_result.warnings,
        ),
        processing=ProcessingTimestampsResponse(
            started_at=result.retrieval_result.processing_started_at,
            finished_at=result.generation_result.processing_finished_at,
        ),
    )


def _collect_messages(*message_groups: list[str] | None) -> list[str]:
    messages: list[str] = []
    for message_group in message_groups:
        if message_group:
            messages.extend(message_group)
    return messages
