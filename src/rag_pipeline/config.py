from __future__ import annotations

import os
from enum import Enum
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class ChunkStrategy(str, Enum):
    CHARACTER = "character"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    TOKEN_AWARE = "token_aware"


class EmbeddingProvider(str, Enum):
    SENTENCE_TRANSFORMER = "sentence_transformer"
    OPENAI = "openai"


class RetrievalStrategy(str, Enum):
    VECTOR = "vector"
    BM25 = "bm25"
    HYBRID = "hybrid"


class PipelineConfig(BaseSettings):
    model_config = {"env_prefix": "RAG_"}

    chunk_size: int = Field(default=512, ge=1, description="Maximum chunk size in characters")
    chunk_overlap: int = Field(default=64, ge=0, description="Overlap between chunks")
    chunk_strategy: ChunkStrategy = Field(default=ChunkStrategy.RECURSIVE, description="Chunking strategy")

    embedding_provider: EmbeddingProvider = Field(
        default=EmbeddingProvider.SENTENCE_TRANSFORMER, description="Embedding provider"
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2", description="Embedding model name or path"
    )
    embedding_dimensions: int = Field(default=384, ge=1, description="Embedding dimensions")
    openai_api_key: Optional[str] = Field(
        default=None, description="OpenAI API key for OpenAI embeddings"
    )
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model"
    )

    retrieval_strategy: RetrievalStrategy = Field(
        default=RetrievalStrategy.HYBRID, description="Retrieval strategy"
    )
    top_k: int = Field(default=10, ge=1, description="Number of documents to retrieve")
    hybrid_alpha: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Weight for dense vs sparse in hybrid search"
    )
    rerank_top_k: int = Field(default=5, ge=1, description="Top-k after re-ranking")
    rerank_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2", description="Re-ranker model"
    )
    enable_reranking: bool = Field(default=True, description="Enable cross-encoder re-ranking")

    llm_provider: str = Field(default="openai", description="LLM provider")
    llm_model: str = Field(default="gpt-4o-mini", description="LLM model for generation")
    llm_api_key: Optional[str] = Field(default=None, description="API key for LLM provider")
    llm_base_url: Optional[str] = Field(default=None, description="Base URL for LLM API")
    llm_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=2048, ge=1)
    llm_streaming: bool = Field(default=True, description="Enable streaming generation")

    api_host: str = Field(default="0.0.0.0", description="API server host")
    api_port: int = Field(default=8000, ge=1, le=65535, description="API server port")
    api_workers: int = Field(default=4, ge=1, description="Number of API workers")

    @classmethod
    def from_env(cls) -> PipelineConfig:
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            llm_api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
            llm_base_url=os.getenv("LLM_BASE_URL"),
        )

    def validate_config(self) -> None:
        from rag_pipeline.exceptions import ConfigurationError

        if self.embedding_provider == EmbeddingProvider.OPENAI and not self.openai_api_key:
            raise ConfigurationError("OpenAI API key is required for OpenAI embeddings")

        if self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError("Chunk overlap must be less than chunk size")

        if self.rerank_top_k > self.top_k:
            raise ConfigurationError("rerank_top_k must be less than or equal to top_k")
