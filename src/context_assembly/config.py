from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_MAX_CONTEXT_CHARS = 4000
DEFAULT_MAX_BLOCKS = 5


@dataclass(slots=True)
class ContextAssemblyConfig:
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    max_blocks: int = DEFAULT_MAX_BLOCKS


def load_context_assembly_config(
    config: ContextAssemblyConfig | str | Path | None = None,
) -> ContextAssemblyConfig:
    if config is None:
        config = ContextAssemblyConfig()
    elif isinstance(config, (str, Path)):
        config = load_context_assembly_config_from_path(config)

    validate_context_assembly_config(config)

    return config


def load_context_assembly_config_from_path(path: str | Path) -> ContextAssemblyConfig:
    config_path = Path(path)
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    if not isinstance(raw_config, dict):
        raise ValueError("Root of context assembly config must be a mapping")

    return context_assembly_config_from_dict(raw_config)


def context_assembly_config_from_dict(
    raw_config: dict[str, Any],
) -> ContextAssemblyConfig:
    context_section = _get_section(raw_config, "context_assembly")

    config = ContextAssemblyConfig(
        max_context_chars=context_section.get(
            "max_context_chars",
            DEFAULT_MAX_CONTEXT_CHARS,
        ),
        max_blocks=context_section.get(
            "max_blocks",
            DEFAULT_MAX_BLOCKS,
        ),
    )

    validate_context_assembly_config(config)
    return config


def validate_context_assembly_config(config: ContextAssemblyConfig) -> None:
    errors: list[str] = []

    if config.max_context_chars <= 0:
        errors.append("max_context_chars must be greater than 0")

    if config.max_blocks <= 0:
        errors.append("max_blocks must be greater than 0")

    if errors:
        raise ValueError("; ".join(errors))


def _get_section(raw_config: dict[str, Any], section_name: str) -> dict[str, Any]:
    section = raw_config.get(section_name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Section '{section_name}' must be a mapping")
    return section
