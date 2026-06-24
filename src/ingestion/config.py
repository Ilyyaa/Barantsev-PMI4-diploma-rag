from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("config/ingestion.yaml")


class ConfigError(ValueError):
    """Raised when the ingestion config file is missing or invalid."""


@dataclass(slots=True)
class DatabaseConfig:
    host: str = "localhost"
    port: int = 5432
    dbname: str = "rag"
    user: str = "postgres"
    password: str = "postgres"


@dataclass(slots=True)
class IngestionConfig:
    root_path: str = "data"
    database: DatabaseConfig = field(default_factory=DatabaseConfig)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> IngestionConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    if not config_path.is_file():
        raise ConfigError(f"Config path is not a file: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in config file: {config_path}") from exc
    except OSError as exc:
        raise ConfigError(f"Cannot read config file: {config_path}") from exc

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("Root of ingestion config must be a mapping")

    ingestion_section = _get_section(raw, "ingestion")
    if not ingestion_section and "source" in raw:
        ingestion_section = _get_section(raw, "source")

    root_path = _as_str(
        ingestion_section.get("root_path", "data"),
        "ingestion.root_path",
    )

    return IngestionConfig(
        root_path=root_path,
        database=_parse_database_config(_get_section(raw, "database")),
    )


def _get_section(raw: dict[str, Any], section_name: str) -> dict[str, Any]:
    section = raw.get(section_name, {})
    if not isinstance(section, dict):
        raise ConfigError(f"Section '{section_name}' must be a mapping")
    return section


def _parse_database_config(data: dict[str, Any]) -> DatabaseConfig:
    config = DatabaseConfig(
        host=_as_str(data.get("host", "localhost"), "database.host"),
        port=_as_int(data.get("port", 5432), "database.port"),
        dbname=_as_str(data.get("dbname", "rag"), "database.dbname"),
        user=_as_str(data.get("user", "postgres"), "database.user"),
        password=_as_str(data.get("password", "postgres"), "database.password"),
    )

    if config.port <= 0:
        raise ConfigError("database.port must be > 0")

    return config


def _as_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field_name} must be an integer")
    return value


def _as_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{field_name} must be a string")
    if not value.strip():
        raise ConfigError(f"{field_name} must not be empty")
    return value


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "ConfigError",
    "DatabaseConfig",
    "IngestionConfig",
    "load_config",
]
