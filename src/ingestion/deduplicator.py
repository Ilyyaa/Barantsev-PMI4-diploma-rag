from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .models import NormalizedDocument


def should_process_document(
    normalized_document: NormalizedDocument,
    existing_state: NormalizedDocument | Mapping[str, Any] | None = None,
) -> bool:
    if not isinstance(normalized_document, NormalizedDocument):
        raise TypeError("normalized_document must be an instance of NormalizedDocument")

    if not normalized_document.document_id.strip():
        raise ValueError("normalized_document.document_id must not be empty")
    if not normalized_document.content_hash.strip():
        raise ValueError("normalized_document.content_hash must not be empty")

    if existing_state is None:
        return True

    existing_document_id, existing_content_hash = _extract_existing_state(existing_state)
    if existing_document_id != normalized_document.document_id:
        raise ValueError(
            "existing_state.document_id does not match normalized_document.document_id"
        )

    return existing_content_hash != normalized_document.content_hash


def _extract_existing_state(
    existing_state: NormalizedDocument | Mapping[str, Any],
) -> tuple[str, str]:
    if isinstance(existing_state, NormalizedDocument):
        document_id = existing_state.document_id
        content_hash = existing_state.content_hash
    elif isinstance(existing_state, Mapping):
        document_id = existing_state.get("document_id")
        content_hash = existing_state.get("content_hash")
    else:
        raise TypeError("existing_state must be NormalizedDocument, mapping, or None")

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("existing_state.document_id must be a non-empty string")
    if not isinstance(content_hash, str) or not content_hash.strip():
        raise ValueError("existing_state.content_hash must be a non-empty string")

    return document_id, content_hash


__all__ = ["should_process_document"]
