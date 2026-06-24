from __future__ import annotations

from .config import IngestionConfig
from .deduplicator import should_process_document
from .models import IngestionResult, NormalizedDocument, RawDocument
from .normalizer import normalize_document
from .reader import read_document
from .repository import PostgresRepository
from .selector import select_document_paths


class IngestionPipeline:
    def __init__(
        self,
        config: IngestionConfig,
        repository: PostgresRepository | None = None,
    ) -> None:
        self._config = config
        self._repository = repository or PostgresRepository(config)

    def run(self) -> list[IngestionResult]:
        document_paths = select_document_paths(self._config)
        results: list[IngestionResult] = []
        self._repository.connect()

        try:
            for relative_path in document_paths:
                results.append(self._process_document(relative_path))
            return results
        finally:
            self._repository.close()

    def process_raw_document(
        self,
        raw_document: RawDocument,
    ) -> IngestionResult:
        self._repository.connect()

        try:
            return self._process_raw_document(raw_document)
        finally:
            self._repository.close()

    def _process_document(self, relative_path: str) -> IngestionResult:
        try:
            raw_document = read_document(relative_path, self._config)
            return self._process_raw_document(raw_document)
        except Exception as exc:
            result = IngestionResult(
                status="failed",
                normalized_document=None,
                ready_for_chunking=False,
                errors=[f"{type(exc).__name__}: {exc}"],
            )
            self._repository.save_ingestion_result(result, source_path=relative_path)
            return result

    def _process_raw_document(
        self,
        raw_document: RawDocument,
    ) -> IngestionResult:
        normalized_document: NormalizedDocument | None = normalize_document(raw_document)

        if normalized_document is None:
            result = IngestionResult(
                status="skipped",
                normalized_document=None,
                ready_for_chunking=False,
                warnings=["Document is empty after normalization"],
            )
            self._repository.save_ingestion_result(
                result,
                source_path=raw_document.source_path,
            )
            return result

        existing_state = self._repository.get_document_state(
            normalized_document.document_id
        )
        should_process = should_process_document(
            normalized_document,
            existing_state,
        )

        if should_process:
            result = IngestionResult(
                status="success",
                normalized_document=normalized_document,
                ready_for_chunking=True,
            )
        else:
            result = IngestionResult(
                status="skipped",
                normalized_document=normalized_document,
                ready_for_chunking=False,
                warnings=["Document content hash did not change"],
            )

        self._repository.save_ingestion_result(
            result,
            source_path=raw_document.source_path,
        )
        return result


__all__ = ["IngestionPipeline"]
