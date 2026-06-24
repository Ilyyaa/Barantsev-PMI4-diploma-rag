from __future__ import annotations

from io import BytesIO
from datetime import datetime, timezone
from pathlib import Path

from .config import IngestionConfig
from .models import RawDocument
from .selector import SUPPORTED_DOCUMENT_SUFFIXES

from docx import Document



def read_document(relative_path: str, config: IngestionConfig) -> RawDocument:
    if not isinstance(relative_path, str):
        raise TypeError("relative_path must be a string")
    if not relative_path.strip():
        raise ValueError("relative_path must not be empty")

    root_path = Path(config.root_path).resolve()
    relative_path_obj = Path(relative_path)

    if relative_path_obj.is_absolute():
        raise ValueError("relative_path must be relative, not absolute")

    file_path = (root_path / relative_path_obj).resolve()

    try:
        file_path.relative_to(root_path)
    except ValueError as exc:
        raise ValueError(
            f"Document path escapes source root: {relative_path}"
        ) from exc

    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")
    if not file_path.is_file():
        raise IsADirectoryError(f"Document path is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_DOCUMENT_SUFFIXES))
        raise ValueError(f"Unsupported document extension {suffix!r}; expected one of: {supported}")

    stat = file_path.stat()
    raw_text = _read_document_text(file_path)

    return RawDocument(
        source_path=relative_path_obj.as_posix(),
        document_name=file_path.name,
        last_modified=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
        file_size=stat.st_size,
        raw_text=raw_text,
    )


def read_uploaded_document(
    document_bytes: bytes,
    *,
    source_path: str,
    document_name: str,
) -> RawDocument:
    if not isinstance(document_bytes, (bytes, bytearray)):
        raise TypeError("document_bytes must be bytes")
    if not document_name.strip():
        raise ValueError("document_name must not be empty")
    if not source_path.strip():
        raise ValueError("source_path must not be empty")

    suffix = Path(document_name).suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_DOCUMENT_SUFFIXES))
        raise ValueError(
            f"Unsupported document extension {suffix!r}; expected one of: {supported}"
        )

    raw_text = _read_document_text_from_bytes(bytes(document_bytes), suffix)

    return RawDocument(
        source_path=source_path,
        document_name=document_name,
        last_modified=datetime.now(timezone.utc),
        file_size=len(document_bytes),
        raw_text=raw_text,
    )


def _read_document_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".md":
        return file_path.read_text(encoding="utf-8")
    if suffix == ".docx":
        return _read_docx_text(file_path)

    supported = ", ".join(sorted(SUPPORTED_DOCUMENT_SUFFIXES))
    raise ValueError(f"Unsupported document extension {suffix!r}; expected one of: {supported}")


def _read_document_text_from_bytes(document_bytes: bytes, suffix: str) -> str:
    if suffix == ".md":
        return document_bytes.decode("utf-8")
    if suffix == ".docx":
        return _read_docx_text_from_bytes(document_bytes)

    supported = ", ".join(sorted(SUPPORTED_DOCUMENT_SUFFIXES))
    raise ValueError(f"Unsupported document extension {suffix!r}; expected one of: {supported}")


def _read_docx_text(file_path: Path) -> str:
    document = Document(file_path)

    paragraphs = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    return "\n\n".join(paragraphs)


def _read_docx_text_from_bytes(document_bytes: bytes) -> str:
    document = Document(BytesIO(document_bytes))

    paragraphs = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    return "\n\n".join(paragraphs)


__all__ = ["read_document", "read_uploaded_document"]
