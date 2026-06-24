from __future__ import annotations

from fastapi import APIRouter, Request

from src.api.schemas import HealthResponse, ReadinessResponse


router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadinessResponse)
def ready(request: Request) -> ReadinessResponse:
    qa_service_initialized = getattr(request.app.state, "qa_pipeline", None) is not None
    return ReadinessResponse(
        status="ready" if qa_service_initialized else "not_ready",
        qa_service_initialized=qa_service_initialized,
    )
