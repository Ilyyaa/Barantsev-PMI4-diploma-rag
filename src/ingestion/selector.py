from __future__ import annotations

from pathlib import Path

from .config import IngestionConfig


SUPPORTED_DOCUMENT_SUFFIXES = {".docx", ".md"}


def select_document_paths(config: IngestionConfig) -> list[str]:
    root_path = Path(config.root_path)
    if not root_path.exists():
        raise FileNotFoundError(f"Source root path not found: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Source root path is not a directory: {root_path}")

    return sorted(
        file_path.relative_to(root_path).as_posix()
        for file_path in root_path.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_DOCUMENT_SUFFIXES
    )


__all__ = ["SUPPORTED_DOCUMENT_SUFFIXES", "select_document_paths"]
