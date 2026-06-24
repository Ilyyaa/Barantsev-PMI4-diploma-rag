from __future__ import annotations

import hashlib
from pathlib import Path

from .models import NormalizedDocument, RawDocument


def normalize_document(
    raw_document: RawDocument,
) -> NormalizedDocument | None:
    if not isinstance(raw_document, RawDocument):
        raise TypeError("raw_document must be an instance of RawDocument")

    normalized_text = _normalize_text(raw_document.raw_text)
    if not normalized_text.strip():
        return None

    document_id = _build_document_id(raw_document.source_path)
    document_title = _build_document_title(raw_document.document_name)

    return NormalizedDocument(
        document_id=document_id,
        source_path=raw_document.source_path,
        document_name=raw_document.document_name,
        document_title=document_title,
        normalized_text=normalized_text,
        last_modified=raw_document.last_modified,
        content_hash=_compute_content_hash(normalized_text),
        normalization_applied=True,
        file_size=raw_document.file_size,
        normalization_warnings=None,
        detected_title_from="filename",
    )


def _normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _strip_leading_and_trailing_blank_lines(normalized)


def _build_document_id(source_path: str) -> str:
    return source_path.replace("\\", "/").strip("/")


def _build_document_title(document_name: str) -> str:
    return Path(document_name).stem


def _compute_content_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def _strip_leading_and_trailing_blank_lines(text: str) -> str:
    lines = text.splitlines()

    while lines and not lines[0].strip():
        lines.pop(0)

    while lines and not lines[-1].strip():
        lines.pop()

    return "\n".join(lines)


__all__ = ["normalize_document"]
