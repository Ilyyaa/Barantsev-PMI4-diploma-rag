from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from src.api.dependencies import (
    get_chunking_pipeline,
    get_indexing_pipeline,
    get_ingestion_pipeline,
)
from src.chunking.pipeline import ChunkingPipeline
from src.corpus_ingestion.pipeline import run_single_document_ingestion
from src.indexing.pipeline import IndexingPipeline
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.reader import read_uploaded_document


router = APIRouter(tags=["documents"])


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    ingestion_pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    chunking_pipeline: ChunkingPipeline = Depends(get_chunking_pipeline),
    indexing_pipeline: IndexingPipeline = Depends(get_indexing_pipeline),
) -> dict[str, object]:
    document_bytes = await file.read()
    if not document_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="uploaded file must not be empty",
        )

    document_name = Path(file.filename or "").name
    if not document_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="file.filename must be provided",
        )

    try:
        raw_document = read_uploaded_document(
            document_bytes,
            source_path=document_name,
            document_name=document_name,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    result = run_single_document_ingestion(
        ingestion_pipeline=ingestion_pipeline,
        chunking_pipeline=chunking_pipeline,
        indexing_pipeline=indexing_pipeline,
        raw_document=raw_document,
    )

    return {
        "status": (
            "success"
            if result.indexing is not None and result.indexing.status == "success"
            else "skipped"
            if result.ingestion.status == "skipped"
            or (result.chunking is not None and result.chunking.status == "skipped")
            else "failed"
            if result.ingestion.status == "failed"
            or (result.chunking is not None and result.chunking.status == "failed")
            or (result.indexing is not None and result.indexing.status == "failed")
            else result.ingestion.status
        ),
        "document_id": (
            result.ingestion.normalized_document.document_id
            if result.ingestion.normalized_document is not None
            else None
        ),
        "chunk_count": (
            result.chunking.chunked_document.chunk_count
            if result.chunking is not None and result.chunking.chunked_document is not None
            else 0
        ),
        "indexed_chunk_count": (
            result.indexing.indexed_chunk_count if result.indexing is not None else 0
        ),
        "errors": [
            *(
                result.ingestion.errors
                if result.ingestion.errors is not None
                else []
            ),
            *(
                result.chunking.errors
                if result.chunking is not None and result.chunking.errors is not None
                else []
            ),
            *(
                result.indexing.errors
                if result.indexing is not None and result.indexing.errors is not None
                else []
            ),
        ],
        "warnings": [
            *(
                result.ingestion.warnings
                if result.ingestion.warnings is not None
                else []
            ),
            *(
                result.chunking.warnings
                if result.chunking is not None and result.chunking.warnings is not None
                else []
            ),
            *(
                result.indexing.warnings
                if result.indexing is not None and result.indexing.warnings is not None
                else []
            ),
        ],
    }
