# src/chunking/splitters.py

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SplitChunk:
    chunk_text: str
    start_offset: int
    end_offset: int


def split_text_fixed_size(
    text: str,
    max_chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
) -> list[SplitChunk]:
    if not text:
        return []

    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")

    if chunk_overlap >= max_chunk_size:
        raise ValueError("chunk_overlap must be less than max_chunk_size")

    if min_chunk_size <= 0:
        raise ValueError("min_chunk_size must be greater than 0")

    if min_chunk_size > max_chunk_size:
        raise ValueError("min_chunk_size must be less than or equal to max_chunk_size")

    text_length = len(text)

    if text_length <= max_chunk_size:
        return [
            SplitChunk(
                chunk_text=text,
                start_offset=0,
                end_offset=text_length,
            )
        ]

    chunks: list[SplitChunk] = []
    step = max_chunk_size - chunk_overlap
    start_offset = 0

    while start_offset < text_length:
        end_offset = min(start_offset + max_chunk_size, text_length)
        chunk_text = text[start_offset:end_offset]

        chunks.append(
            SplitChunk(
                chunk_text=chunk_text,
                start_offset=start_offset,
                end_offset=end_offset,
            )
        )

        if end_offset == text_length:
            break

        start_offset += step

    if len(chunks) > 1 and len(chunks[-1].chunk_text) < min_chunk_size:
        last_chunk = chunks.pop()
        previous_chunk = chunks[-1]

        chunks[-1] = SplitChunk(
            chunk_text=text[previous_chunk.start_offset:last_chunk.end_offset],
            start_offset=previous_chunk.start_offset,
            end_offset=last_chunk.end_offset,
        )

    return chunks