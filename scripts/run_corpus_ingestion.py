from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking.config import load_chunking_config
from src.chunking.pipeline import ChunkingPipeline
from src.corpus_ingestion.models import DocumentIngestionResult
from src.corpus_ingestion.pipeline import run_corpus_ingestion
from src.indexing.config import load_indexing_config
from src.indexing.pipeline import IndexingPipeline
from src.ingestion.config import load_config
from src.ingestion.pipeline import IngestionPipeline


CONFIG_PATH = Path("config/ingestion.yaml")


def main() -> int:
    try:
        results = run()
    except Exception as exc:
        print(f"failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    success_count = 0
    skipped_count = 0
    failed_count = 0

    for result in results:
        print_result(result)

        if has_failed(result):
            failed_count += 1
        elif is_skipped(result):
            skipped_count += 1
        else:
            success_count += 1

    print()
    print(f"Total: {len(results)}")
    print(f"Success: {success_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Failed: {failed_count}")

    return 1 if failed_count else 0


def run() -> list[DocumentIngestionResult]:
    ingestion_config = load_config(CONFIG_PATH)
    chunking_config = load_chunking_config(str(CONFIG_PATH))
    indexing_config = load_indexing_config(CONFIG_PATH)

    return run_corpus_ingestion(
        ingestion_pipeline=IngestionPipeline(config=ingestion_config),
        chunking_pipeline=ChunkingPipeline(config=chunking_config),
        indexing_pipeline=IndexingPipeline(config=indexing_config),
    )


def print_result(result: DocumentIngestionResult) -> None:
    source_path = get_source_path(result)
    chunking_status = result.chunking.status if result.chunking is not None else "not_run"
    indexing_status = result.indexing.status if result.indexing is not None else "not_run"
    indexed_chunk_count = (
        result.indexing.indexed_chunk_count
        if result.indexing is not None
        else 0
    )

    print(
        f"{source_path}: "
        f"ingestion={result.ingestion.status} "
        f"chunking={chunking_status} "
        f"indexing={indexing_status} "
        f"chunks={indexed_chunk_count}"
    )

    print_messages("warning", result.ingestion.warnings)
    print_messages("error", result.ingestion.errors)

    if result.chunking is not None:
        print_messages("warning", result.chunking.warnings)
        print_messages("error", result.chunking.errors)

    if result.indexing is not None:
        print_messages("warning", result.indexing.warnings)
        print_messages("error", result.indexing.errors)


def get_source_path(result: DocumentIngestionResult) -> str:
    normalized_document = result.ingestion.normalized_document
    if normalized_document is None:
        return "<unknown>"
    return normalized_document.source_path


def print_messages(label: str, messages: list[str] | None) -> None:
    for message in messages or []:
        print(f"  {label}: {message}")


def has_failed(result: DocumentIngestionResult) -> bool:
    return (
        result.ingestion.status == "failed"
        or (result.chunking is not None and result.chunking.status == "failed")
        or (result.indexing is not None and result.indexing.status == "failed")
    )


def is_skipped(result: DocumentIngestionResult) -> bool:
    return (
        result.ingestion.status == "skipped"
        or (result.chunking is not None and result.chunking.status == "skipped")
        or (result.indexing is not None and result.indexing.status == "skipped")
    )


if __name__ == "__main__":
    raise SystemExit(main())
