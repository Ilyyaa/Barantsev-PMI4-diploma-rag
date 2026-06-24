from __future__ import annotations

from abc import ABC, abstractmethod
import os
from dataclasses import replace
from typing import Any

from src.retrieval.models import RetrievedChunk


class BaseReranker(ABC):
    @abstractmethod
    def rerank(
        self,
        *,
        query_text: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        raise NotImplementedError


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str, model: Any | None = None) -> None:
        if model is None:
            _enable_offline_model_loading()

            from sentence_transformers import CrossEncoder

            model = CrossEncoder(
                model_name,
                local_files_only=True,
            )

        self._model = model

    def rerank(
        self,
        *,
        query_text: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        normalized_query = query_text.strip()
        if not normalized_query:
            return list(chunks)

        pairs = [(normalized_query, chunk.chunk_text) for chunk in chunks]
        scores = list(self._model.predict(pairs))

        scored_chunks = [
            replace(chunk, rerank_score=float(score))
            for chunk, score in zip(chunks, scores)
        ]

        return sorted(
            scored_chunks,
            key=lambda chunk: (
                -(chunk.rerank_score or 0.0),
                -chunk.score,
                chunk.chunk_order,
                chunk.chunk_id,
            ),
        )


def _enable_offline_model_loading() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
