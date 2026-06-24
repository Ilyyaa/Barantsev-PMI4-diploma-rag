from __future__ import annotations

from pathlib import Path

from src.context_assembly.config import load_context_assembly_config
from src.context_assembly.models import (
    CONTEXT_ASSEMBLY_STATUS_SUCCESS,
    ContextAssemblyResult,
)
from src.context_assembly.pipeline import ContextAssemblyPipeline
from src.generation.config import load_generation_config
from src.generation.models import (
    GENERATION_STATUS_SUCCESS,
    GenerationResult,
)
from src.generation.pipeline import GenerationPipeline
from src.qa.models import QA_STATUS_FAILED, QA_STATUS_SUCCESS, QARunResult
from src.retrieval.config import RetrievalConfig, load_retrieval_config
from src.retrieval.models import RETRIEVAL_STATUS_SUCCESS, RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline, build_retrieval_query


class QAPipeline:
    def __init__(
        self,
        *,
        retrieval_pipeline: RetrievalPipeline,
        context_assembly_pipeline: ContextAssemblyPipeline,
        generation_pipeline: GenerationPipeline,
        retrieval_config: RetrievalConfig,
    ) -> None:
        self._retrieval_pipeline = retrieval_pipeline
        self._context_assembly_pipeline = context_assembly_pipeline
        self._generation_pipeline = generation_pipeline
        self._retrieval_config = retrieval_config

    def process(
        self,
        *,
        query: str,
        top_k: int | None = None,
        search_mode: str | None = None,
    ) -> QARunResult:
        retrieval_query = build_retrieval_query(
            query,
            config=self._retrieval_config,
            top_k=top_k,
            search_mode=search_mode,
        )

        retrieval_result = self._retrieval_pipeline.process(retrieval_query)
        if retrieval_result.status != RETRIEVAL_STATUS_SUCCESS:
            return _failed_result(
                query=query,
                retrieval_result=retrieval_result,
            )

        context_result = self._context_assembly_pipeline.process(retrieval_result)
        if context_result.status != CONTEXT_ASSEMBLY_STATUS_SUCCESS:
            return _failed_result(
                query=query,
                retrieval_result=retrieval_result,
                context_assembly_result=context_result,
            )

        generation_result = self._generation_pipeline.process(
            user_query=query,
            context_result=context_result,
        )
        if generation_result.status != GENERATION_STATUS_SUCCESS:
            return _failed_result(
                query=query,
                retrieval_result=retrieval_result,
                context_assembly_result=context_result,
                generation_result=generation_result,
            )

        return QARunResult(
            query=query,
            status=QA_STATUS_SUCCESS,
            retrieval_result=retrieval_result,
            context_assembly_result=context_result,
            generation_result=generation_result,
        )


def build_qa_pipeline(config_path: str | Path = "config/ingestion.yaml") -> QAPipeline:
    resolved_config_path = Path(config_path)

    retrieval_config = load_retrieval_config(resolved_config_path)
    context_config = load_context_assembly_config(resolved_config_path)
    generation_config = load_generation_config(resolved_config_path)

    return QAPipeline(
        retrieval_pipeline=RetrievalPipeline(config=retrieval_config),
        context_assembly_pipeline=ContextAssemblyPipeline(config=context_config),
        generation_pipeline=GenerationPipeline(config=generation_config),
        retrieval_config=retrieval_config,
    )


def _failed_result(
    *,
    query: str,
    retrieval_result: RetrievalResult,
    context_assembly_result: ContextAssemblyResult | None = None,
    generation_result: GenerationResult | None = None,
) -> QARunResult:
    return QARunResult(
        query=query,
        status=QA_STATUS_FAILED,
        retrieval_result=retrieval_result,
        context_assembly_result=context_assembly_result or _empty_context_result(query),
        generation_result=generation_result or _empty_generation_result(query),
    )


def _empty_context_result(query: str) -> ContextAssemblyResult:
    return ContextAssemblyResult(
        query=query,
        status="skipped",
        context_text="",
        sources=[],
        total_char_count=0,
        errors=None,
        warnings=None,
        processing_started_at=None,
        processing_finished_at=None,
    )


def _empty_generation_result(query: str) -> GenerationResult:
    return GenerationResult(
        query=query,
        status="skipped",
        answer_text="",
        errors=None,
        warnings=None,
        processing_started_at=None,
        processing_finished_at=None,
    )
