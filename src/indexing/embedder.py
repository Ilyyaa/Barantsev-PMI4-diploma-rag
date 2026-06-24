# src/indexing/embedder.py

from __future__ import annotations

from abc import ABC, abstractmethod
import os

from src.indexing.config import IndexingConfig


class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, config: IndexingConfig) -> None:
        _enable_offline_model_loading()

        from sentence_transformers import SentenceTransformer

        self._config = config
        self._model = SentenceTransformer(
            config.embedding_model_name,
            local_files_only=True,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings = self._model.encode(
            [
                _prepare_text_for_embedding(text, self._config.embedding_model_name)
                for text in texts
            ],
            batch_size=self._config.batch_size,
            convert_to_numpy=False,
            show_progress_bar=False,
        )

        return [
            [float(value) for value in embedding]
            for embedding in embeddings
        ]


def _enable_offline_model_loading() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _prepare_text_for_embedding(text: str, model_name: str) -> str:
    if not _is_e5_model(model_name) or _has_e5_prefix(text):
        return text
    return f"passage: {text}"


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


def _has_e5_prefix(text: str) -> bool:
    lowered = text.lstrip().lower()
    return lowered.startswith("query:") or lowered.startswith("passage:")


class FakeEmbedder(BaseEmbedder):
    def __init__(self, embedding_dimension: int = 384) -> None:
        self.embedding_dimension = embedding_dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        return [
            [0.0 for _ in range(self.embedding_dimension)]
            for _ in texts
        ]
