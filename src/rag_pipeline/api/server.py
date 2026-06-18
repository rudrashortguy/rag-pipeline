from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag_pipeline.api.routes import router, set_pipeline
from rag_pipeline.config import PipelineConfig
from rag_pipeline.pipeline import Pipeline


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    config = PipelineConfig.from_env()
    pipeline = Pipeline(config)
    await pipeline.initialize()
    set_pipeline(pipeline)
    yield
    await pipeline.clear()


app = FastAPI(
    title="RAG Pipeline API",
    description="Production-grade RAG pipeline with hybrid search",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
