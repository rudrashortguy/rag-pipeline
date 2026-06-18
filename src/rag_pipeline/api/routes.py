from __future__ import annotations

import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from rag_pipeline.api.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChoice,
    ChatMessage,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingData,
    GenerateRequest,
    GenerateResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
)
from rag_pipeline.exceptions import (
    IngestionError,
    RAGPipelineError,
    RetrievalError,
)
from rag_pipeline.pipeline import Pipeline

router = APIRouter()
pipeline: Optional[Pipeline] = None


def set_pipeline(p: Pipeline) -> None:
    global pipeline
    pipeline = p


def get_pipeline() -> Pipeline:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return pipeline


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    summary="OpenAI-compatible chat completion",
)
async def chat_completions(request: ChatCompletionRequest):
    p = get_pipeline()
    last_user_msg = next(
        (m.content for m in reversed(request.messages) if m.role == "user"),
        None,
    )
    if not last_user_msg:
        raise HTTPException(status_code=400, detail="No user message found")

    if request.stream:
        return await _stream_chat(p, request, last_user_msg)

    return await _non_stream_chat(p, request, last_user_msg)


async def _stream_chat(p: Pipeline, request: ChatCompletionRequest, query: str):
    async def event_generator():
        try:
            if request.use_rag:
                async for token in p.query_stream(query):
                    yield {
                        "event": "token",
                        "data": f'data: {{"choices":[{{"delta":{{"content":"{token}","role":"assistant"}},"index":0,"finish_reason":null}}]}}\n\n',
                    }
            else:
                yield {
                    "event": "error",
                    "data": 'data: {"error":"Direct chat without RAG not implemented"}\n\n',
                }

            yield {
                "event": "done",
                "data": 'data: [DONE]\n\n',
            }
        except Exception as e:
            yield {
                "event": "error",
                "data": f'data: {{"error":"{str(e)}"}}\n\n',
            }

    return EventSourceResponse(event_generator())


async def _non_stream_chat(
    p: Pipeline, request: ChatCompletionRequest, query: str
) -> ChatCompletionResponse:
    try:
        if request.use_rag:
            result = await p.query(query)
            content = result["response"]
        else:
            content = "Direct chat without RAG is not supported. Set use_rag=true."

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest a document into the pipeline",
)
async def ingest_document(request: IngestRequest):
    p = get_pipeline()

    try:
        result = await p.ingest(request.source, request.metadata or {})
        return IngestResponse(
            status="success",
            message=f"Ingested {result['num_documents']} documents from {request.source}",
            num_documents=result["num_documents"],
            num_chunks=result["num_chunks"],
        )
    except IngestionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the RAG pipeline",
)
async def query_pipeline(request: QueryRequest):
    p = get_pipeline()

    try:
        result = await p.query(
            request.query,
            top_k=request.top_k,
            metadata_filter=request.metadata_filter,
        )
        return QueryResponse(
            query=request.query,
            results=result.get("sources", []),
            total=len(result.get("sources", [])),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Search documents without generation",
)
async def search_documents(request: SearchRequest):
    p = get_pipeline()

    try:
        results = await p.search(
            request.query,
            top_k=request.top_k,
            metadata_filter=request.metadata_filter,
        )
        return SearchResponse(
            query=request.query,
            results=results,
            total=len(results),
        )
    except RetrievalError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Generate a response with RAG context",
)
async def generate_response(request: GenerateRequest):
    p = get_pipeline()

    if request.stream:
        return await _stream_generate(p, request)

    try:
        result = await p.query(request.query)
        return GenerateResponse(
            content=result["response"],
            sources=result.get("sources", []),
            metadata=result.get("metadata", {}),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def _stream_generate(p: Pipeline, request: GenerateRequest):
    async def event_generator():
        try:
            async for token in p.query_stream(request.query):
                yield {"event": "token", "data": token}
        except Exception as e:
            yield {"event": "error", "data": str(e)}

    return EventSourceResponse(event_generator())


@router.post(
    "/v1/embeddings",
    response_model=EmbeddingResponse,
    summary="OpenAI-compatible embeddings endpoint",
)
async def create_embeddings(request: EmbeddingRequest):
    p = get_pipeline()

    try:
        results = await p.embed(request.input)
        data = [
            EmbeddingData(index=i, embedding=emb)
            for i, emb in enumerate(results)
        ]
        return EmbeddingResponse(
            data=data,
            model=request.model or "default",
            usage={"prompt_tokens": 0, "total_tokens": 0},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", summary="Health check")
async def health_check():
    p = get_pipeline()
    return {
        "status": "healthy",
        "pipeline_initialized": pipeline is not None,
        "documents_indexed": len(p.indexed_chunks) if pipeline else 0,
    }


@router.post(
    "/reset",
    summary="Reset the pipeline index",
)
async def reset_pipeline():
    p = get_pipeline()
    await p.clear()
    return {"status": "success", "message": "Pipeline index cleared"}
