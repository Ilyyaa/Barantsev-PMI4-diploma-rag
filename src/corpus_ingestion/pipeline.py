from __future__ import annotations

from src.chunking.models import ChunkingResult
from src.chunking.pipeline import ChunkingPipeline
from src.indexing.models import IndexingResult
from src.indexing.pipeline import IndexingPipeline
from src.ingestion.models import IngestionResult, RawDocument
from src.ingestion.pipeline import IngestionPipeline

from .models import DocumentIngestionResult


def run_corpus_ingestion(
    *,
    ingestion_pipeline: IngestionPipeline,
    chunking_pipeline: ChunkingPipeline,
    indexing_pipeline: IndexingPipeline,
) -> list[DocumentIngestionResult]:
    return [
        _process_ingestion_result(
            ingestion_result=ingestion_result,
            chunking_pipeline=chunking_pipeline,
            indexing_pipeline=indexing_pipeline,
        )
        for ingestion_result in ingestion_pipeline.run()
    ]


def run_single_document_ingestion(
    *,
    ingestion_pipeline: IngestionPipeline,
    chunking_pipeline: ChunkingPipeline,
    indexing_pipeline: IndexingPipeline,
    raw_document: RawDocument,
) -> DocumentIngestionResult:
    ingestion_result = ingestion_pipeline.process_raw_document(raw_document)
    return _process_ingestion_result(
        ingestion_result=ingestion_result,
        chunking_pipeline=chunking_pipeline,
        indexing_pipeline=indexing_pipeline,
    )


def _process_ingestion_result(
    *,
    ingestion_result: IngestionResult,
    chunking_pipeline: ChunkingPipeline,
    indexing_pipeline: IndexingPipeline,
) -> DocumentIngestionResult:
    chunking_result: ChunkingResult | None = None
    indexing_result: IndexingResult | None = None

    if ingestion_result.ready_for_chunking and ingestion_result.normalized_document is not None:
        chunking_result = chunking_pipeline.process(
            ingestion_result.normalized_document
        )

        if chunking_result.ready_for_indexing:
            indexing_result = indexing_pipeline.process(chunking_result)

    return DocumentIngestionResult(
        ingestion=ingestion_result,
        chunking=chunking_result,
        indexing=indexing_result,
    )


__all__ = ["run_corpus_ingestion", "run_single_document_ingestion"]
