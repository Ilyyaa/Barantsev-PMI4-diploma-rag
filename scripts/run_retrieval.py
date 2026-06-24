from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.config import load_retrieval_config
from src.retrieval.models import (
    RETRIEVAL_STATUS_FAILED,
    RetrievalResult,
    RetrievedChunk,
)
from src.retrieval.pipeline import RetrievalPipeline, build_retrieval_query


CONFIG_PATH = Path("config/ingestion.yaml")
OUTPUT_PATH = Path("exports/retrieval_result.txt")
QUERY = ""
CHUNK_TEXT_PREVIEW_CHARS = 1200


def main() -> int:
    try:
        result = run()
        write_result(result)
    except Exception as exc:
        print(f"failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {OUTPUT_PATH}")
    print(f"Status: {result.status}")
    print(f"Results: {len(result.results)}")

    return 1 if result.status == RETRIEVAL_STATUS_FAILED else 0


def run() -> RetrievalResult:
    config = load_retrieval_config(CONFIG_PATH)
    query = build_retrieval_query(
        QUERY,
        config=config,
    )
    return RetrievalPipeline(config=config).process(query)


def write_result(result: RetrievalResult) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(format_result(result), encoding="utf-8")


def format_result(result: RetrievalResult) -> str:
    lines = [result.query, ""]

    for index, chunk in enumerate(result.results, start=1):
        lines.extend(format_chunk(index, chunk))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_chunk(index: int, chunk: RetrievedChunk) -> list[str]:
    chunk_text = chunk.chunk_text.strip()
    if len(chunk_text) > CHUNK_TEXT_PREVIEW_CHARS:
        chunk_text = chunk_text[:CHUNK_TEXT_PREVIEW_CHARS].rstrip() + "..."

    return [
        f"{index}. {chunk.chunk_id}",
        chunk_text,
    ]


if __name__ == "__main__":
    raise SystemExit(main())
