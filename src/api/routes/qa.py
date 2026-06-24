from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.dependencies import get_qa_pipeline
from src.api.schemas import QARequest, QAResponse, qa_response_from_result
from src.qa.pipeline import QAPipeline


router = APIRouter(tags=["qa"])


@router.post("/qa", response_model=QAResponse)
def answer_question(
    request: QARequest,
    qa_pipeline: QAPipeline = Depends(get_qa_pipeline),
) -> QAResponse:
    query = request.query.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="query must not be empty",
        )

    result = qa_pipeline.process(
        query=query,
        top_k=request.top_k,
        search_mode=request.search_mode,
    )
    return qa_response_from_result(
        result,
        include_sources=request.include_sources,
        include_context=request.include_context,
        include_status=request.include_status,
    )
