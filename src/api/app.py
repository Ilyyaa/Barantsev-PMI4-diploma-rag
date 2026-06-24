from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI

from src.api.routes.documents import router as documents_router
from src.api.routes.health import router as health_router
from src.api.routes.qa import router as qa_router
from src.chunking.config import load_chunking_config
from src.chunking.pipeline import ChunkingPipeline
from src.indexing.config import load_indexing_config
from src.indexing.pipeline import IndexingPipeline
from src.ingestion.config import load_config
from src.ingestion.pipeline import IngestionPipeline
from src.qa.pipeline import QAPipeline, build_qa_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if getattr(app.state, "qa_pipeline", None) is None:
        app.state.qa_pipeline = build_qa_pipeline(app.state.config_path)
    if getattr(app.state, "ingestion_pipeline", None) is None:
        app.state.ingestion_pipeline = IngestionPipeline(
            config=load_config(app.state.config_path)
        )
    if getattr(app.state, "chunking_pipeline", None) is None:
        app.state.chunking_pipeline = ChunkingPipeline(
            config=load_chunking_config(app.state.config_path)
        )
    if getattr(app.state, "indexing_pipeline", None) is None:
        app.state.indexing_pipeline = IndexingPipeline(
            config=load_indexing_config(app.state.config_path)
        )

    yield


def create_app(
    *,
    config_path: str | Path = "config/ingestion.yaml",
    qa_pipeline: QAPipeline | None = None,
) -> FastAPI:
    app = FastAPI(
        title="NewRag API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config_path = Path(config_path)
    if qa_pipeline is not None:
        app.state.qa_pipeline = qa_pipeline

    app.include_router(health_router)
    app.include_router(qa_router)
    app.include_router(documents_router)
    return app
