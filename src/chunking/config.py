# src/chunking/config.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import yaml


DEFAULT_MAX_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_MIN_CHUNK_SIZE = 300


@dataclass(slots=True)
class ChunkingConfig:
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE


def load_chunking_config(config_path: str) -> ChunkingConfig:
    with open(config_path, "r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}

    chunking_config = raw_config.get("chunking", {})

    config = ChunkingConfig(
        max_chunk_size=chunking_config.get(
            "max_chunk_size",
            DEFAULT_MAX_CHUNK_SIZE,
        ),
        chunk_overlap=chunking_config.get(
            "chunk_overlap",
            DEFAULT_CHUNK_OVERLAP,
        ),
        min_chunk_size=chunking_config.get(
            "min_chunk_size",
            DEFAULT_MIN_CHUNK_SIZE,
        ),
    )

    validate_chunking_config(config)

    return config


def validate_chunking_config(config: ChunkingConfig) -> None:
    if config.max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than 0")

    if config.chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")

    if config.chunk_overlap >= config.max_chunk_size:
        raise ValueError("chunk_overlap must be less than max_chunk_size")

    if config.min_chunk_size <= 0:
        raise ValueError("min_chunk_size must be greater than 0")

    if config.min_chunk_size > config.max_chunk_size:
        raise ValueError("min_chunk_size must be less than or equal to max_chunk_size")


def chunking_config_from_dict(raw_config: dict[str, Any]) -> ChunkingConfig:
    chunking_config = raw_config.get("chunking", raw_config)

    config = ChunkingConfig(
        max_chunk_size=chunking_config.get(
            "max_chunk_size",
            DEFAULT_MAX_CHUNK_SIZE,
        ),
        chunk_overlap=chunking_config.get(
            "chunk_overlap",
            DEFAULT_CHUNK_OVERLAP,
        ),
        min_chunk_size=chunking_config.get(
            "min_chunk_size",
            DEFAULT_MIN_CHUNK_SIZE,
        ),
    )

    validate_chunking_config(config)

    return config
