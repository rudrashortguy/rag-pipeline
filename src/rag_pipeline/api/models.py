from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role: system, user, or assistant")
    content: str = Field(..., description="Message content")


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="gpt-4o-mini", description="Model name")
    messages: List[ChatMessage] = Field(..., description="List of chat messages")
    temperature: Optional[float] = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=2048, ge=1)
    stream: Optional[bool] = Field(default=False, description="Whether to stream the response")
    use_rag: Optional[bool] = Field(default=True, description="Whether to use RAG")


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Optional[Dict[str, int]] = None


class IngestRequest(BaseModel):
    source: str = Field(..., description="Path to the document to ingest")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")


class IngestResponse(BaseModel):
    status: str
    message: str
    num_documents: int
    num_chunks: int


class QueryRequest(BaseModel):
    query: str = Field(..., description="Search query")
    top_k: Optional[int] = Field(default=10, ge=1, description="Number of results to return")
    metadata_filter: Optional[Dict[str, Any]] = Field(default=None, description="Metadata filter")


class QueryResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total: int


class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query")
    top_k: Optional[int] = Field(default=10, ge=1)
    metadata_filter: Optional[Dict[str, Any]] = None


class SearchResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total: int


class GenerateRequest(BaseModel):
    query: str = Field(..., description="User query")
    stream: Optional[bool] = Field(default=False, description="Enable streaming")


class GenerateResponse(BaseModel):
    content: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EmbeddingRequest(BaseModel):
    input: List[str] = Field(..., description="Texts to embed")
    model: Optional[str] = Field(default="text-embedding-3-small")


class EmbeddingData(BaseModel):
    object: str = "embedding"
    index: int
    embedding: List[float]


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingData]
    model: str
    usage: Dict[str, int]


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    status_code: int = 500
