# src/indexing/config.py

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_BATCH_SIZE = 32


@dataclass(slots=True)
class PostgresIndexingConfig:
    host: str = "localhost"
    port: int = 5432
    dbname: str = "rag"
    user: str = "postgres"
    password: str = "postgres"


@dataclass(slots=True)
class IndexingConfig:
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME
    embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION
    batch_size: int = DEFAULT_BATCH_SIZE
    database: PostgresIndexingConfig = field(default_factory=PostgresIndexingConfig)


def load_indexing_config(
    config: IndexingConfig | str | Path | None = None,
) -> IndexingConfig:
    if config is None:
        config = IndexingConfig()
    elif isinstance(config, (str, Path)):
        config = load_indexing_config_from_path(config)

    validate_indexing_config(config)

    return config


def load_indexing_config_from_path(path: str | Path) -> IndexingConfig:
    config_path = Path(path)
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    if not isinstance(raw_config, dict):
        raise ValueError("Root of indexing config must be a mapping")

    return indexing_config_from_dict(raw_config)


def indexing_config_from_dict(raw_config: dict[str, Any]) -> IndexingConfig:
    embedding_section = _get_section(raw_config, "embedding")
    indexing_section = _get_section(raw_config, "indexing")
    database_section = _resolve_database_section(raw_config, indexing_section)
    embedding_model_name = embedding_section.get(
        "model_name",
        indexing_section.get(
            "embedding_model_name",
            DEFAULT_EMBEDDING_MODEL_NAME,
        ),
    )
    embedding_dimension = embedding_section.get(
        "dimension",
        indexing_section.get(
            "embedding_dimension",
            DEFAULT_EMBEDDING_DIMENSION,
        ),
    )

    config = IndexingConfig(
        embedding_model_name=embedding_model_name,
        embedding_dimension=embedding_dimension,
        batch_size=indexing_section.get(
            "batch_size",
            DEFAULT_BATCH_SIZE,
        ),
        database=PostgresIndexingConfig(
            host=database_section.get("host", "localhost"),
            port=database_section.get("port", 5432),
            dbname=database_section.get("dbname", "rag"),
            user=database_section.get("user", "postgres"),
            password=database_section.get("password", "postgres"),
        ),
    )

    validate_indexing_config(config)
    return config


def validate_indexing_config(config: IndexingConfig) -> None:
    errors: list[str] = []

    if not config.embedding_model_name.strip():
        errors.append("embedding_model_name must not be empty")

    if config.embedding_dimension <= 0:
        errors.append("embedding_dimension must be greater than 0")

    if config.batch_size <= 0:
        errors.append("batch_size must be greater than 0")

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
