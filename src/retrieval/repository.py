from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any

import psycopg
from psycopg import Connection
from psycopg.rows import dict_row

from src.indexing.config import PostgresIndexingConfig
from src.retrieval.models import RetrievedChunk

SCORE_EXPRESSION = "GREATEST(0.0, 1.0 - distance)"
BM25_INDEX_NAME = "idx_indexed_chunks_chunk_text_bm25"
HNSW_EF_SEARCH = 100


class RetrievalRepository(ABC):
    @abstractmethod
    def search_chunks(
        self,
        *,
        query_text: str,
        query_embedding: list[float],
        top_k: int,
        search_mode: str = "vector",
        rrf_k: int = 60,
        lexical_language: str = "simple",
    ) -> list[RetrievedChunk]:
        raise NotImplementedError


class PostgresRetrievalRepository(RetrievalRepository):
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

    def search_chunks(
        self,
        *,
        query_text: str,
        query_embedding: list[float],
        top_k: int,
        search_mode: str = "vector",
        rrf_k: int = 60,
        lexical_language: str = "simple",
    ) -> list[RetrievedChunk]:
        match search_mode:
            case "vector":
                return self._search_vector_chunks(
                    query_embedding=query_embedding,
                    top_k=top_k,
                )
            case "lexical":
                return self._search_lexical_chunks(
                    query_text=query_text,
                    top_k=top_k,
                )
            case "hybrid":
                return self._search_hybrid_chunks(
                    query_text=query_text,
                    query_embedding=query_embedding,
                    top_k=top_k,
                    rrf_k=rrf_k,
                )
            case _:
                raise ValueError("search_mode must be one of: hybrid, lexical, vector")

    def _search_vector_chunks(
        self,
        *,
        query_embedding: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not query_embedding:
            return []

        query_vector = _to_vector_literal(query_embedding)

        sql = f"""
            WITH candidate_chunks AS (
                SELECT
                    chunk_id,
                    document_id,
                    chunk_text,
                    embedding <=> %s::vector AS distance,
                    source_path,
                    document_title,
                    chunk_order,
                    start_offset,
                    end_offset
                FROM indexed_chunks
            ),
            scored_chunks AS (
                SELECT
                    chunk_id,
                    document_id,
                    chunk_text,
                    {SCORE_EXPRESSION} AS score,
                    distance,
                    source_path,
                    document_title,
                    chunk_order,
                    start_offset,
                    end_offset
                FROM candidate_chunks
            )
            SELECT
                chunk_id,
                document_id,
                chunk_text,
                score,
                source_path,
                document_title,
                chunk_order,
                start_offset,
                end_offset
            FROM scored_chunks
            ORDER BY distance ASC, chunk_order ASC, chunk_id ASC
            LIMIT %s;
        """

        rows = self._fetch_rows(
            sql,
            [query_vector, top_k],
            set_hnsw_ef_search=True,
        )

        return [
            _row_to_retrieved_chunk(row, retrieval_method="vector")
            for row in rows
        ]

    def _search_lexical_chunks(
        self,
        *,
        query_text: str,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not query_text.strip():
            return []

        sql = f"""
            SELECT
                chunk_id,
                document_id,
                chunk_text,
                -(chunk_text <@> to_bm25query(%s, %s)) AS score,
                source_path,
                document_title,
                chunk_order,
                start_offset,
                end_offset
            FROM indexed_chunks
            ORDER BY chunk_text <@> to_bm25query(%s, %s),
                     chunk_order ASC,
                     chunk_id ASC
            LIMIT %s;
        """
        rows = self._fetch_rows(
            sql,
            [query_text, BM25_INDEX_NAME, query_text, BM25_INDEX_NAME, top_k],
        )

        return [
            _row_to_retrieved_chunk(row, retrieval_method="lexical")
            for row in rows
        ]

    def _search_hybrid_chunks(
        self,
        *,
        query_text: str,
        query_embedding: list[float],
        top_k: int,
        rrf_k: int,
    ) -> list[RetrievedChunk]:
        candidate_limit = max(top_k * 3, top_k)
        vector_chunks = self._search_vector_chunks(
            query_embedding=query_embedding,
            top_k=candidate_limit,
        )
        lexical_chunks = self._search_lexical_chunks(
            query_text=query_text,
            top_k=candidate_limit,
        )

        chunks_by_id: dict[str, RetrievedChunk] = {}
        hybrid_scores: dict[str, float] = {}
        vector_scores: dict[str, float] = {}
        lexical_scores: dict[str, float] = {}

        for rank, chunk in enumerate(vector_chunks, start=1):
            chunks_by_id.setdefault(chunk.chunk_id, chunk)
            vector_scores[chunk.chunk_id] = chunk.score
            hybrid_scores[chunk.chunk_id] = hybrid_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

        for rank, chunk in enumerate(lexical_chunks, start=1):
            chunks_by_id.setdefault(chunk.chunk_id, chunk)
            lexical_scores[chunk.chunk_id] = chunk.score
            hybrid_scores[chunk.chunk_id] = hybrid_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

        ranked_chunks = [
            _replace_retrieval_scores(
                chunks_by_id[chunk_id],
                score=score,
                vector_score=vector_scores.get(chunk_id),
                lexical_score=lexical_scores.get(chunk_id),
                retrieval_method="hybrid",
            )
            for chunk_id, score in hybrid_scores.items()
        ]
        ranked_chunks.sort(key=lambda chunk: (-chunk.score, chunk.chunk_order, chunk.chunk_id))
        return ranked_chunks[:top_k]

    def _fetch_rows(
        self,
        sql: str,
        params: list[Any],
        *,
        set_hnsw_ef_search: bool = False,
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                if set_hnsw_ef_search:
                    cursor.execute(
                        "SELECT set_config('hnsw.ef_search', %s, true);",
                        (str(HNSW_EF_SEARCH),),
                    )
                cursor.execute(sql, params)
                return cursor.fetchall()


def _row_to_retrieved_chunk(
    row: dict[str, Any],
    *,
    retrieval_method: str,
) -> RetrievedChunk:
    score = float(row["score"])
    vector_score = score if retrieval_method == "vector" else None
    lexical_score = score if retrieval_method == "lexical" else None

    return RetrievedChunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        chunk_text=row["chunk_text"],
        score=score,
        source_path=row["source_path"],
        document_title=row["document_title"],
        chunk_order=row["chunk_order"],
        start_offset=row["start_offset"],
        end_offset=row["end_offset"],
        vector_score=vector_score,
        lexical_score=lexical_score,
        retrieval_method=retrieval_method,
    )


def _replace_retrieval_scores(
    chunk: RetrievedChunk,
    *,
    score: float,
    vector_score: float | None,
    lexical_score: float | None,
    retrieval_method: str,
) -> RetrievedChunk:
    return replace(
        chunk,
        score=score,
        vector_score=vector_score,
        lexical_score=lexical_score,
        retrieval_method=retrieval_method,
    )


def _to_vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(str(value) for value in embedding) + "]"
