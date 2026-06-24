# src/indexing/repository.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import psycopg
from psycopg import Connection
from psycopg.rows import dict_row

from src.indexing.config import PostgresIndexingConfig
from src.indexing.models import IndexedChunk


class IndexingRepository(ABC):
    @abstractmethod
    def delete_document_chunks(self, document_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def insert_chunks(self, chunks: list[IndexedChunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def save_document_chunks(
        self,
        *,
        document_id: str,
        chunks: list[IndexedChunk],
    ) -> None:
        raise NotImplementedError


class PostgresIndexingRepository(IndexingRepository):
    def __init__(self, config: PostgresIndexingConfig) -> None:
        self._config = config

    def _connect(self) -> Connection[Any]:
        return psycopg.connect(
            host=self._config.host,
            port=self._config.port,
            dbname=self._config.dbname,
            user=self._config.user,
            password=self._config.password,
            row_factory=dict_row,
        )

    def delete_document_chunks(self, document_id: str) -> None:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM indexed_chunks WHERE document_id = %s;",
                    (document_id,),
                )
            connection.commit()

    def insert_chunks(self, chunks: list[IndexedChunk]) -> None:
        if not chunks:
            return

        with self._connect() as connection:
            self._insert_chunks_with_connection(connection, chunks)
            connection.commit()

    def save_document_chunks(
        self,
        *,
        document_id: str,
        chunks: list[IndexedChunk],
    ) -> None:
        with self._connect() as connection:
            try:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM indexed_chunks WHERE document_id = %s;",
                        (document_id,),
                    )

                self._insert_chunks_with_connection(connection, chunks)

                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def _insert_chunks_with_connection(
        self,
        connection: Connection[Any],
        chunks: list[IndexedChunk],
    ) -> None:
        if not chunks:
            return

        rows = [
            (
                chunk.chunk_id,
                chunk.document_id,
                chunk.chunk_text,
                _to_vector_literal(chunk.embedding),
                chunk.chunk_order,
                chunk.source_path,
                chunk.document_title,
                chunk.start_offset,
                chunk.end_offset,
                chunk.char_count,
                chunk.token_count,
                chunk.content_hash,
                chunk.created_at,
            )
            for chunk in chunks
        ]

        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO indexed_chunks (
                    chunk_id,
                    document_id,
                    chunk_text,
                    embedding,
                    chunk_order,
                    source_path,
                    document_title,
                    start_offset,
                    end_offset,
                    char_count,
                    token_count,
                    content_hash,
                    created_at
                )
                VALUES (
                    %s, %s, %s, %s::vector, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s
                );
                """,
                rows,
            )


def _to_vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(str(value) for value in embedding) + "]"
