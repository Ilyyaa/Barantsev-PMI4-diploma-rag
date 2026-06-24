from __future__ import annotations

from datetime import datetime, timezone

from src.context_assembly.models import (
    CONTEXT_ASSEMBLY_STATUS_SUCCESS,
    ContextAssemblyResult,
)
from src.generation.client import BaseGenerationClient, LocalGenerationClient
from src.generation.config import GenerationConfig, load_generation_config
from src.generation.models import (
    GENERATION_STATUS_FAILED,
    GENERATION_STATUS_SKIPPED,
    GENERATION_STATUS_SUCCESS,
    GenerationResult,
)
from src.generation.prompt import build_prompt_messages


class GenerationPipeline:
    def __init__(
        self,
        config: GenerationConfig | None = None,
        client: BaseGenerationClient | None = None,
    ) -> None:
        self._config = load_generation_config(config)

        self._client = client
        if self._client is None:
            self._client = LocalGenerationClient(self._config)

    def process(
        self,
        *,
        user_query: str,
        context_result: ContextAssemblyResult,
    ) -> GenerationResult:
        processing_started_at = datetime.now(timezone.utc)

        if context_result.status != CONTEXT_ASSEMBLY_STATUS_SUCCESS:
            return GenerationResult(
                query=user_query,
                status=GENERATION_STATUS_SKIPPED,
                answer_text="",
                errors=None,
                warnings=[
                    f"context_result status is {context_result.status!r}, expected 'success'"
                ],
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )

        try:
            messages = build_prompt_messages(
                user_query=user_query,
                context_text=context_result.context_text,
            )
            response = self._client.generate(messages)

            return GenerationResult(
                query=user_query,
                status=GENERATION_STATUS_SUCCESS,
                answer_text=response.answer_text,
                errors=None,
                warnings=None,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            return GenerationResult(
                query=user_query,
                status=GENERATION_STATUS_FAILED,
                answer_text="",
                errors=[str(exc)],
                warnings=None,
                processing_started_at=processing_started_at,
                processing_finished_at=datetime.now(timezone.utc),
            )
