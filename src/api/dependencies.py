from __future__ import annotations

from fastapi import HTTPException, Request, status

from src.chunking.pipeline import ChunkingPipeline
from src.indexing.pipeline import IndexingPipeline
from src.ingestion.pipeline import IngestionPipeline
from src.qa.pipeline import QAPipeline


def get_qa_pipeline(request: Request) -> QAPipeline:
    qa_pipeline = getattr(request.app.state, "qa_pipeline", None)
    if qa_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="QA pipeline is not initialized",
        )

    return qa_pipeline


def get_ingestion_pipeline(request: Request) -> IngestionPipeline:
    ingestion_pipeline = getattr(request.app.state, "ingestion_pipeline", None)
    if ingestion_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion pipeline is not initialized",
        )

    return ingestion_pipeline


def get_chunking_pipeline(request: Request) -> ChunkingPipeline:
    chunking_pipeline = getattr(request.app.state, "chunking_pipeline", None)
    if chunking_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chunking pipeline is not initialized",
        )

    return chunking_pipeline


def get_indexing_pipeline(request: Request) -> IndexingPipeline:
    indexing_pipeline = getattr(request.app.state, "indexing_pipeline", None)
    if indexing_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Indexing pipeline is not initialized",
        )

    return indexing_pipeline
