# src/indexing/pipeline.py

from __future__ import annotations

from datetime import datetime, timezone

from src.chunking.models import ChunkingResult
from src.indexing.builder import build_indexed_chunks
from src.indexing.config import IndexingConfig, load_indexing_config
from src.indexing.embedder import BaseEmbedder, SentenceTransformerEmbedder
from src.indexing.models import (
    INDEXING_STATUS_FAILED,
    INDEXING_STATUS_SKIPPED,
    INDEXING_STATUS_SUCCESS,
    IndexingResult,
)
from src.indexing.repository import IndexingRepository, PostgresIndexingRepository
from src.indexing.validator import get_indexable_chunks


class IndexingPipeline:
    def __init__(
        self,
        config: IndexingConfig | None = None,
        embedder: BaseEmbedder | None = None,
        repository: IndexingRepository | None = None,
    ) -> None:
        self._config = load_indexing_config(config)

        self._embedder = embedder
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder(self._config)

        self._repository = repository
        if self._repository is None:
            self._repository = PostgresIndexingRepository(self._config.database)

    def process(self, chunking_result: ChunkingResult) -> IndexingResult:
        processing_started_at = datetime.now(timezone.utc)

        try:
            valid_chunks, warnings = get_indexable_chunks(chunking_result)
        except Exception as exc:
            return IndexingResult(
                document_id=chunking_result.document_id,
                source_path=chunking_result.source_path,
                status=INDEXING_STATUS_FAILED,
                indexed_chunk_ids=[],
                indexed_chunk_count=0,
                embedding_model="",
                embedding_dimension=0,
                ready_for_retrieval=False,
                errors=[str(exc)],
                warnings=None,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

        if not valid_chunks:
            return IndexingResult(
                document_id=chunking_result.document_id,
                source_path=chunking_result.source_path,
                status=INDEXING_STATUS_SKIPPED,
                indexed_chunk_ids=[],
                indexed_chunk_count=0,
                embedding_model="",
                embedding_dimension=0,
                ready_for_retrieval=False,
                errors=None,
                warnings=warnings,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

        try:
            chunked_document = chunking_result.chunked_document
            if chunked_document is None:
                raise ValueError("chunking_result.chunked_document is None")

            texts = [chunk.chunk_text for chunk in valid_chunks]

            embeddings = self._embedder.embed(texts)

            if len(valid_chunks) != len(embeddings):
                raise ValueError(
                    f"chunks count and embeddings count mismatch: "
                    f"{len(valid_chunks)} != {len(embeddings)}"
                )

            created_at = datetime.now(timezone.utc)

            indexed_chunks = build_indexed_chunks(
                chunks=valid_chunks,
                embeddings=embeddings,
                content_hash=chunked_document.content_hash,
                created_at=created_at,
                embedding_dimension=self._config.embedding_dimension,
            )

            self._repository.save_document_chunks(
                document_id=chunked_document.document_id,
                chunks=indexed_chunks,
            )

            indexed_chunk_ids = [chunk.chunk_id for chunk in indexed_chunks]

            return IndexingResult(
                document_id=chunking_result.document_id,
                source_path=chunking_result.source_path,
                status=INDEXING_STATUS_SUCCESS,
                indexed_chunk_ids=indexed_chunk_ids,
                indexed_chunk_count=len(indexed_chunk_ids),
                embedding_model=self._config.embedding_model_name,
                embedding_dimension=self._config.embedding_dimension,
                ready_for_retrieval=True,
                errors=None,
                warnings=warnings,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

        except Exception as exc:
            return IndexingResult(
                document_id=chunking_result.document_id,
                source_path=chunking_result.source_path,
                status=INDEXING_STATUS_FAILED,
                indexed_chunk_ids=[],
                indexed_chunk_count=0,
                embedding_model="",
                embedding_dimension=0,
                ready_for_retrieval=False,
                errors=[str(exc)],
                warnings=warnings,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )
