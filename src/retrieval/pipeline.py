from __future__ import annotations

from datetime import datetime, timezone

from src.retrieval.config import (
    ALLOWED_SEARCH_MODES,
    RetrievalConfig,
    load_retrieval_config,
)
from src.retrieval.embedder import BaseEmbedder, SentenceTransformerEmbedder
from src.retrieval.models import RetrievedChunk
from src.retrieval.models import (
    RETRIEVAL_STATUS_FAILED,
    RETRIEVAL_STATUS_SKIPPED,
    RETRIEVAL_STATUS_SUCCESS,
    RetrievalQuery,
    RetrievalResult,
)
from src.retrieval.reranker import BaseReranker, CrossEncoderReranker
from src.retrieval.repository import PostgresRetrievalRepository, RetrievalRepository


LEXICAL_LANGUAGE = "russian"
RERANK_CANDIDATE_MULTIPLIER = 3


class RetrievalPipeline:
    def __init__(
        self,
        config: RetrievalConfig | None = None,
        embedder: BaseEmbedder | None = None,
        repository: RetrievalRepository | None = None,
        reranker: BaseReranker | None = None,
    ) -> None:
        self._config = load_retrieval_config(config)

        self._embedder = embedder
        self._reranker = reranker

        self._repository = repository
        if self._repository is None:
            self._repository = PostgresRetrievalRepository(self._config.database)

    def process(self, query: RetrievalQuery) -> RetrievalResult:
        processing_started_at = datetime.now(timezone.utc)

        errors = _validate_retrieval_query(query)
        if errors:
            return RetrievalResult(
                query=query.query,
                status=RETRIEVAL_STATUS_SKIPPED,
                results=[],
                errors=None,
                warnings=errors,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

        try:
            query_embedding = (
                []
                if query.search_mode == "lexical"
                else self._embed_query(query.query)
            )

            retrieval_top_k = _resolve_retrieval_top_k(
                top_k=query.top_k,
                reranking_enabled=self._config.reranking.enabled,
            )

            retrieved_chunks = self._repository.search_chunks(
                query_text=query.query.strip(),
                query_embedding=query_embedding,
                top_k=retrieval_top_k,
                search_mode=query.search_mode,
                rrf_k=query.rrf_k,
                lexical_language=LEXICAL_LANGUAGE,
            )

            result_chunks = self._rerank_chunks(
                query_text=query.query,
                chunks=retrieved_chunks,
                top_k=query.top_k,
            )

            return RetrievalResult(
                query=query.query,
                status=RETRIEVAL_STATUS_SUCCESS,
                results=result_chunks[:query.top_k],
                errors=None,
                warnings=None,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            return RetrievalResult(
                query=query.query,
                status=RETRIEVAL_STATUS_FAILED,
                results=[],
                errors=[str(exc)],
                warnings=None,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

    def _embed_query(self, query_text: str) -> list[float]:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder(self._config)

        embeddings = self._embedder.embed([query_text.strip()])

        if len(embeddings) != 1:
            raise ValueError(
                f"query embeddings count mismatch: expected 1, got {len(embeddings)}"
            )

        query_embedding = embeddings[0]
        if len(query_embedding) != self._config.embedding_dimension:
            raise ValueError(
                "query embedding dimension mismatch: "
                f"{len(query_embedding)} != {self._config.embedding_dimension}"
            )

        return query_embedding

    def _rerank_chunks(
        self,
        *,
        query_text: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not self._config.reranking.enabled:
            return chunks

        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self._config.reranking.model_name)

        return self._reranker.rerank(
            query_text=query_text,
            chunks=chunks,
        )[:top_k]


def build_retrieval_query(
    query: str,
    *,
    config: RetrievalConfig,
    top_k: int | None = None,
    search_mode: str | None = None,
    rrf_k: int | None = None,
) -> RetrievalQuery:
    return RetrievalQuery(
        query=query,
        top_k=top_k if top_k is not None else config.default_top_k,
        search_mode=(
            search_mode
            if search_mode is not None
            else config.default_search_mode
        ),
        rrf_k=rrf_k if rrf_k is not None else config.default_rrf_k,
    )


def _validate_retrieval_query(query: RetrievalQuery) -> list[str]:
    warnings: list[str] = []

    if not query.query.strip():
        warnings.append("query must not be empty")

    if query.top_k <= 0:
        warnings.append("top_k must be greater than 0")

    if query.search_mode not in ALLOWED_SEARCH_MODES:
        allowed_modes = ", ".join(sorted(ALLOWED_SEARCH_MODES))
        warnings.append(f"search_mode must be one of: {allowed_modes}")

    if query.rrf_k <= 0:
        warnings.append("rrf_k must be greater than 0")

    return warnings


def _resolve_retrieval_top_k(*, top_k: int, reranking_enabled: bool) -> int:
    if not reranking_enabled:
        return top_k

    return top_k * RERANK_CANDIDATE_MULTIPLIER
