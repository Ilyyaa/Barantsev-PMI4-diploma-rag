from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.indexing.config import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL_NAME,
    PostgresIndexingConfig,
)


DEFAULT_TOP_K = 5
DEFAULT_SEARCH_MODE = "vector"
DEFAULT_RRF_K = 60
DEFAULT_RERANKING_ENABLED = False
DEFAULT_RERANKING_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
ALLOWED_SEARCH_MODES = {"vector", "lexical", "hybrid"}


@dataclass(slots=True)
class RerankingConfig:
    enabled: bool = DEFAULT_RERANKING_ENABLED
    model_name: str = DEFAULT_RERANKING_MODEL_NAME


@dataclass(slots=True)
class RetrievalConfig:
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME
    embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION

    default_top_k: int = DEFAULT_TOP_K
    default_search_mode: str = DEFAULT_SEARCH_MODE
    default_rrf_k: int = DEFAULT_RRF_K

    reranking: RerankingConfig = field(default_factory=RerankingConfig)
    database: PostgresIndexingConfig = field(default_factory=PostgresIndexingConfig)


def load_retrieval_config(
    config: RetrievalConfig | str | Path | None = None,
) -> RetrievalConfig:
    if config is None:
        config = RetrievalConfig()
    elif isinstance(config, (str, Path)):
        config = load_retrieval_config_from_path(config)

    validate_retrieval_config(config)

    return config


def load_retrieval_config_from_path(path: str | Path) -> RetrievalConfig:
    config_path = Path(path)
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    if not isinstance(raw_config, dict):
        raise ValueError("Root of retrieval config must be a mapping")

    return retrieval_config_from_dict(raw_config)


def retrieval_config_from_dict(raw_config: dict[str, Any]) -> RetrievalConfig:
    embedding_section = _get_section(raw_config, "embedding")
    retrieval_section = _get_section(raw_config, "retrieval")
    reranking_section = _get_section(raw_config, "reranking")
    database_section = _resolve_database_section(raw_config, retrieval_section)
    embedding_model_name = embedding_section.get(
        "model_name",
        retrieval_section.get(
            "embedding_model_name",
            DEFAULT_EMBEDDING_MODEL_NAME,
        ),
    )
    embedding_dimension = embedding_section.get(
        "dimension",
        retrieval_section.get(
            "embedding_dimension",
            DEFAULT_EMBEDDING_DIMENSION,
        ),
    )

    config = RetrievalConfig(
        embedding_model_name=embedding_model_name,
        embedding_dimension=embedding_dimension,
        default_top_k=retrieval_section.get(
            "default_top_k",
            DEFAULT_TOP_K,
        ),
        default_search_mode=retrieval_section.get(
            "default_search_mode",
            DEFAULT_SEARCH_MODE,
        ),
        default_rrf_k=retrieval_section.get(
            "default_rrf_k",
            DEFAULT_RRF_K,
        ),
        reranking=RerankingConfig(
            enabled=reranking_section.get(
                "enabled",
                DEFAULT_RERANKING_ENABLED,
            ),
            model_name=reranking_section.get(
                "model_name",
                DEFAULT_RERANKING_MODEL_NAME,
            ),
        ),
        database=PostgresIndexingConfig(
            host=database_section.get("host", "localhost"),
            port=database_section.get("port", 5432),
            dbname=database_section.get("dbname", "rag"),
            user=database_section.get("user", "postgres"),
            password=database_section.get("password", "postgres"),
        ),
    )

    validate_retrieval_config(config)
    return config


def validate_retrieval_config(config: RetrievalConfig) -> None:
    errors: list[str] = []

    if not config.embedding_model_name.strip():
        errors.append("embedding_model_name must not be empty")

    if config.embedding_dimension <= 0:
        errors.append("embedding_dimension must be greater than 0")

    if config.default_top_k <= 0:
        errors.append("default_top_k must be greater than 0")

    if config.default_search_mode not in ALLOWED_SEARCH_MODES:
        allowed_modes = ", ".join(sorted(ALLOWED_SEARCH_MODES))
        errors.append(f"default_search_mode must be one of: {allowed_modes}")

    if config.default_rrf_k <= 0:
        errors.append("default_rrf_k must be greater than 0")

    if not isinstance(config.reranking.enabled, bool):
        errors.append("reranking.enabled must be a boolean")

    if config.reranking.enabled and not config.reranking.model_name.strip():
        errors.append("reranking.model_name must not be empty when reranking is enabled")

    if not config.database.host.strip():
        errors.append("database.host must not be empty")

    if config.database.port <= 0:
        errors.append("database.port must be greater than 0")

    if not config.database.dbname.strip():
        errors.append("database.dbname must not be empty")

    if not config.database.user.strip():
        errors.append("database.user must not be empty")

    if errors:
        raise ValueError("; ".join(errors))


def _get_section(raw_config: dict[str, Any], section_name: str) -> dict[str, Any]:
    section = raw_config.get(section_name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Section '{section_name}' must be a mapping")
    return section


def _resolve_database_section(
    raw_config: dict[str, Any],
    parent_section: dict[str, Any],
) -> dict[str, Any]:
    database_section = parent_section.get("database")
    if database_section is None:
        database_section = raw_config.get("database", {})

    if not isinstance(database_section, dict):
        raise ValueError("database section must be a mapping")

    return database_section
