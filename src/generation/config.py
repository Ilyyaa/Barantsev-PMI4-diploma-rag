from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "local-model"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_OUTPUT_TOKENS = 512
DEFAULT_TIMEOUT_SECONDS = 60


@dataclass(slots=True)
class GenerationConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS


def load_generation_config(
    config: GenerationConfig | str | Path | None = None,
) -> GenerationConfig:
    if config is None:
        config = GenerationConfig()
    elif isinstance(config, (str, Path)):
        config = load_generation_config_from_path(config)

    validate_generation_config(config)
    return config


def load_generation_config_from_path(path: str | Path) -> GenerationConfig:
    config_path = Path(path)
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    if not isinstance(raw_config, dict):
        raise ValueError("Root of generation config must be a mapping")

    return generation_config_from_dict(raw_config)


def generation_config_from_dict(raw_config: dict[str, Any]) -> GenerationConfig:
    generation_section = _get_section(raw_config, "generation")

    config = GenerationConfig(
        base_url=generation_section.get(
            "base_url",
            DEFAULT_BASE_URL,
        ),
        model=generation_section.get(
            "model",
            DEFAULT_MODEL,
        ),
        temperature=generation_section.get(
            "temperature",
            DEFAULT_TEMPERATURE,
        ),
        max_output_tokens=generation_section.get(
            "max_output_tokens",
            DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        timeout_seconds=generation_section.get(
            "timeout_seconds",
            DEFAULT_TIMEOUT_SECONDS,
        ),
    )

    validate_generation_config(config)
    return config


def validate_generation_config(config: GenerationConfig) -> None:
    errors: list[str] = []

    if not config.base_url.strip():
        errors.append("base_url must not be empty")

    if not config.model.strip():
        errors.append("model must not be empty")

    if config.temperature < 0:
        errors.append("temperature must be greater than or equal to 0")

    if config.max_output_tokens <= 0:
        errors.append("max_output_tokens must be greater than 0")

    if config.timeout_seconds <= 0:
        errors.append("timeout_seconds must be greater than 0")

    if errors:
        raise ValueError("; ".join(errors))


def _get_section(raw_config: dict[str, Any], section_name: str) -> dict[str, Any]:
    section = raw_config.get(section_name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Section '{section_name}' must be a mapping")
    return section
