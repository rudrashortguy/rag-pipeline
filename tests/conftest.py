from __future__ import annotations

import tempfile
from pathlib import Path
from typing import AsyncGenerator, Dict, Any

import pytest

from rag_pipeline.config import (
    ChunkStrategy,
    EmbeddingProvider,
    PipelineConfig,
    RetrievalStrategy,
)
from rag_pipeline.ingestion.base import Document
from rag_pipeline.ingestion.text_splitter import Chunk, TextSplitter
from rag_pipeline.pipeline import Pipeline


@pytest.fixture
def sample_text() -> str:
    return """RAG (Retrieval-Augmented Generation) is a technique that combines retrieval-based and generation-based approaches.
It enhances large language models by providing relevant context from external knowledge sources.
This improves accuracy and reduces hallucinations in AI-generated responses.
The retrieval component searches for relevant documents in a knowledge base.
The generation component uses the retrieved context to produce informed responses.
Hybrid search combines dense vector embeddings with sparse keyword matching."""


@pytest.fixture
def sample_document(sample_text: str) -> Document:
    return Document(
        content=sample_text,
        metadata={"source": "test.txt", "type": "text"},
        source="test.txt",
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            content="RAG combines retrieval-based and generation-based approaches.",
            metadata={"source": "doc1", "type": "text"},
            chunk_id="chunk_1",
        ),
        Chunk(
            content="It enhances LLMs by providing relevant context from external sources.",
            metadata={"source": "doc1", "type": "text"},
            chunk_id="chunk_2",
        ),
        Chunk(
            content="Hybrid search combines dense vectors with sparse keyword matching.",
            metadata={"source": "doc1", "type": "text"},
            chunk_id="chunk_3",
        ),
    ]


@pytest.fixture
def mock_pipeline_config() -> PipelineConfig:
    return PipelineConfig(
        chunk_size=256,
        chunk_overlap=32,
        chunk_strategy=ChunkStrategy.RECURSIVE,
        embedding_provider=EmbeddingProvider.SENTENCE_TRANSFORMER,
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimensions=384,
        retrieval_strategy=RetrievalStrategy.HYBRID,
        top_k=5,
        hybrid_alpha=0.5,
        rerank_top_k=3,
        enable_reranking=False,
        llm_api_key="test-key",
    )


@pytest.fixture
def text_splitter() -> TextSplitter:
    return TextSplitter(
        strategy=ChunkStrategy.RECURSIVE,
        chunk_size=100,
        chunk_overlap=20,
    )


@pytest.fixture
def temp_dir() -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def sample_markdown_file(temp_dir: Path) -> Path:
    filepath = temp_dir / "sample.md"
    content = """# Introduction

RAG is a powerful technique for AI applications.

# Architecture

The pipeline consists of ingestion, retrieval, and generation stages.

# Usage

Configure the pipeline and start querying your documents."""
    filepath.write_text(content)
    return filepath


@pytest.fixture
def sample_text_file(temp_dir: Path) -> Path:
    filepath = temp_dir / "sample.txt"
    content = """RAG (Retrieval-Augmented Generation) is a technique that combines retrieval-based and generation-based approaches.

It enhances large language models by providing relevant context from external knowledge sources.

This improves accuracy and reduces hallucinations in AI-generated responses."""
    filepath.write_text(content)
    return filepath


@pytest.fixture
def sample_code_file(temp_dir: Path) -> Path:
    filepath = temp_dir / "sample.py"
    content = """def hello():
    print("Hello, World!")

def add(a: int, b: int) -> int:
    return a + b

class Calculator:
    def multiply(self, a: int, b: int) -> int:
        return a * b
"""
    filepath.write_text(content)
    return filepath


@pytest.fixture
def sample_html_file(temp_dir: Path) -> Path:
    filepath = temp_dir / "sample.html"
    content = """<!DOCTYPE html>
<html>
<head><title>Test Page</title></head>
<body>
<article>
<h1>RAG Pipeline</h1>
<p>This is a test article about the RAG pipeline.</p>
</article>
</body>
</html>"""
    filepath.write_text(content)
    return filepath
