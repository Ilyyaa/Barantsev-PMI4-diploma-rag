from __future__ import annotations

from datetime import datetime, timezone

from src.context_assembly.config import (
    ContextAssemblyConfig,
    load_context_assembly_config,
)
from src.context_assembly.models import (
    CONTEXT_ASSEMBLY_STATUS_FAILED,
    CONTEXT_ASSEMBLY_STATUS_SKIPPED,
    CONTEXT_ASSEMBLY_STATUS_SUCCESS,
    ContextAssemblyResult,
    ContextSource,
)
from src.retrieval.models import RETRIEVAL_STATUS_SUCCESS, RetrievalResult, RetrievedChunk


class ContextAssemblyPipeline:
    def __init__(self, config: ContextAssemblyConfig | None = None) -> None:
        self._config = load_context_assembly_config(config)

    def process(self, retrieval_result: RetrievalResult) -> ContextAssemblyResult:
        processing_started_at = datetime.now(timezone.utc)

        if retrieval_result.status != RETRIEVAL_STATUS_SUCCESS:
            return ContextAssemblyResult(
                query=retrieval_result.query,
                status=CONTEXT_ASSEMBLY_STATUS_SKIPPED,
                context_text="",
                sources=[],
                total_char_count=0,
                errors=None,
                warnings=[
                    f"retrieval_result status is {retrieval_result.status!r}, expected 'success'"
                ],
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

        try:
            unique_chunks = _deduplicate_chunks(retrieval_result.results)
            selected_chunks = _limit_chunks(
                unique_chunks,
                max_blocks=self._config.max_blocks,
            )
            assembled_chunks = _merge_adjacent_chunks(selected_chunks)

            sources: list[ContextSource] = []
            rendered_blocks: list[str] = []
            total_char_count = 0

            for chunk_group in assembled_chunks:
                block_sources = [_build_context_source(chunk) for chunk in chunk_group]
                rendered_block = _render_chunk_group(chunk_group)

                next_total = total_char_count + len(rendered_block)
                if rendered_blocks:
                    next_total += 2

                if next_total > self._config.max_context_chars:
                    if not rendered_blocks:
                        truncated_block = _truncate_text(
                            rendered_block,
                            max_chars=self._config.max_context_chars,
                        )
                        sources.extend(block_sources)
                        rendered_blocks.append(truncated_block)
                        total_char_count = len(truncated_block)
                    break

                sources.extend(block_sources)
                rendered_blocks.append(rendered_block)
                total_char_count = next_total

            context_text = "\n\n".join(rendered_blocks)

            return ContextAssemblyResult(
                query=retrieval_result.query,
                status=CONTEXT_ASSEMBLY_STATUS_SUCCESS,
                context_text=context_text,
                sources=sources,
                total_char_count=len(context_text),
                errors=None,
                warnings=None,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            return ContextAssemblyResult(
                query=retrieval_result.query,
                status=CONTEXT_ASSEMBLY_STATUS_FAILED,
                context_text="",
                sources=[],
                total_char_count=0,
                errors=[str(exc)],
                warnings=None,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )


def _deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen_chunk_ids: set[str] = set()
    unique_chunks: list[RetrievedChunk] = []

    for chunk in chunks:
        if chunk.chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk.chunk_id)
        unique_chunks.append(chunk)

    return unique_chunks


def _limit_chunks(
    chunks: list[RetrievedChunk],
    *,
    max_blocks: int,
) -> list[RetrievedChunk]:
    return chunks[:max_blocks]


def _merge_adjacent_chunks(
    chunks: list[RetrievedChunk],
) -> list[list[RetrievedChunk]]:
    if not chunks:
        return []

    merged_groups: list[list[RetrievedChunk]] = []
    current_group: list[RetrievedChunk] = [chunks[0]]

    for chunk in chunks[1:]:
        previous_chunk = current_group[-1]

        if _should_merge_chunks(previous_chunk, chunk):
            current_group.append(chunk)
            continue

        merged_groups.append(current_group)
        current_group = [chunk]

    merged_groups.append(current_group)
    return merged_groups


def _should_merge_chunks(
    previous_chunk: RetrievedChunk,
    current_chunk: RetrievedChunk,
) -> bool:
    return (
        previous_chunk.document_id == current_chunk.document_id
        and current_chunk.chunk_order == previous_chunk.chunk_order + 1
    )


def _build_context_source(chunk: RetrievedChunk) -> ContextSource:
    return ContextSource(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        source_path=chunk.source_path,
        document_title=chunk.document_title,
        chunk_order=chunk.chunk_order,
    )


def _render_chunk_group(chunks: list[RetrievedChunk]) -> str:
    first_chunk = chunks[0]
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    block_text = "\n\n".join(chunk.chunk_text for chunk in chunks)

    return (
        f"Source: {first_chunk.source_path}\n"
        f"Title: {first_chunk.document_title}\n"
        f"Chunk IDs: {', '.join(chunk_ids)}\n"
        f"Content:\n{block_text}"
    )


def _truncate_text(text: str, *, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text

    if max_chars <= 3:
        return text[:max_chars]

    return text[: max_chars - 3].rstrip() + "..."
