from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import Connection

from .config import IngestionConfig
from .models import IngestionResult, NormalizedDocument


class RepositoryError(RuntimeError):
    """Storage-layer error for ingestion."""


class PostgresRepository:
    def __init__(self, config: IngestionConfig) -> None:
        self._config = config
        self._connection: Connection[Any] | None = None

    def connect(self) -> None:
        if self._connection is not None and not self._connection.closed:
            return

        try:
            self._connection = psycopg.connect(
                host=self._config.database.host,
                port=self._config.database.port,
                dbname=self._config.database.dbname,
                user=self._config.database.user,
                password=self._config.database.password,
                autocommit=True,
            )
        except psycopg.Error as exc:
            raise RepositoryError("Failed to connect to PostgreSQL") from exc

    def close(self) -> None:
        if self._connection is not None and not self._connection.closed:
            self._connection.close()
        self._connection = None

    @contextmanager
    def transaction(self):
        conn = self._require_connection()
        try:
            with conn.transaction():
                yield conn
        except psycopg.Error as exc:
            raise RepositoryError("PostgreSQL transaction failed") from exc

    def get_document_state(self, document_id: str) -> dict[str, str] | None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string")

        conn = self._require_connection()

        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT document_id, content_hash
                    FROM documents
                    WHERE document_id = %s
                    """,
                    (document_id,),
                )
                row = cursor.fetchone()
        except psycopg.Error as exc:
            raise RepositoryError(
                f"Failed to fetch document state for document_id={document_id!r}"
            ) from exc

        if row is None:
            return None

        return {
            "document_id": row[0],
            "content_hash": row[1],
        }

    def upsert_document(
        self,
        normalized_document: NormalizedDocument,
        *,
        status: str,
        ready_for_chunking: bool,
        conn: Connection[Any] | None = None,
    ) -> None:
        _validate_normalized_document(normalized_document)
        _validate_result_status(status)

        target_conn = conn or self._require_connection()

        try:
            with target_conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO documents (
                        document_id,
                        source_path,
                        document_name,
                        document_title,
                        normalized_text,
                        content_hash,
                        last_modified,
                        status,
                        ready_for_chunking
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id) DO UPDATE
                    SET
                        source_path = EXCLUDED.source_path,
                        document_name = EXCLUDED.document_name,
                        document_title = EXCLUDED.document_title,
                        normalized_text = EXCLUDED.normalized_text,
                        content_hash = EXCLUDED.content_hash,
                        last_modified = EXCLUDED.last_modified,
                        status = EXCLUDED.status,
                        ready_for_chunking = EXCLUDED.ready_for_chunking,
                        updated_at = NOW()
                    """,
                    (
                        normalized_document.document_id,
                        normalized_document.source_path,
                        normalized_document.document_name,
                        normalized_document.document_title,
                        normalized_document.normalized_text,
                        normalized_document.content_hash,
                        normalized_document.last_modified,
                        status,
                        ready_for_chunking,
                    ),
                )
        except psycopg.Error as exc:
            raise RepositoryError(
                f"Failed to upsert document document_id={normalized_document.document_id!r}"
            ) from exc

    def save_ingestion_result(
        self,
        result: IngestionResult,
        *,
        source_path: str,
    ) -> None:
        _validate_ingestion_result(result)

        with self.transaction() as conn:
            if result.status == "success" and result.normalized_document is not None:
                self.upsert_document(
                    result.normalized_document,
                    status=result.status,
                    ready_for_chunking=result.ready_for_chunking,
                    conn=conn,
                )

    def _require_connection(self) -> Connection[Any]:
        if self._connection is None or self._connection.closed:
            raise RepositoryError(
                "Repository is not connected. Call repository.connect() first."
            )
        return self._connection


def _validate_normalized_document(normalized_document: NormalizedDocument) -> None:
    if not isinstance(normalized_document, NormalizedDocument):
        raise TypeError("normalized_document must be an instance of NormalizedDocument")

    if not normalized_document.document_id.strip():
        raise ValueError("normalized_document.document_id must not be empty")
    if not normalized_document.source_path.strip():
        raise ValueError("normalized_document.source_path must not be empty")
    if not normalized_document.document_name.strip():
        raise ValueError("normalized_document.document_name must not be empty")
    if not normalized_document.content_hash.strip():
        raise ValueError("normalized_document.content_hash must not be empty")


def _validate_ingestion_result(result: IngestionResult) -> None:
    if not isinstance(result, IngestionResult):
        raise TypeError("result must be an instance of IngestionResult")

    _validate_result_status(result.status)


def _validate_result_status(status: str) -> None:
    allowed_statuses = {"success", "skipped", "failed"}
    if status not in allowed_statuses:
        allowed = ", ".join(sorted(allowed_statuses))
        raise ValueError(f"status must be one of: {allowed}")


__all__ = [
    "RepositoryError",
    "PostgresRepository",
]
