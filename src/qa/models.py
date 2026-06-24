from __future__ import annotations

from dataclasses import dataclass

from src.context_assembly.models import ContextAssemblyResult
from src.generation.models import GenerationResult
from src.retrieval.models import RetrievalResult


QA_STATUS_SUCCESS = "success"
QA_STATUS_FAILED = "failed"


@dataclass(slots=True)
class QARunResult:
    query: str
    status: str

    retrieval_result: RetrievalResult
    context_assembly_result: ContextAssemblyResult
    generation_result: GenerationResult
