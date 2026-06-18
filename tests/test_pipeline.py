from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_pipeline.config import (
    ChunkStrategy,
    EmbeddingProvider,
    PipelineConfig,
    RetrievalStrategy,
)
from rag_pipeline.exceptions import ConfigurationError, IngestionError
from rag_pipeline.ingestion.base import Document
from rag_pipeline.pipeline import Pipeline

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class TestPipelineConfig:
    def test_default_config(self):
        config = PipelineConfig()
        assert config.chunk_size == 512
        assert config.chunk_overlap == 64
        assert config.chunk_strategy == ChunkStrategy.RECURSIVE
        assert config.top_k == 10
        assert config.hybrid_alpha == 0.5

    def test_validate_overlap_error(self):
        config = PipelineConfig(chunk_size=100, chunk_overlap=100)
        with pytest.raises(ConfigurationError):
            config.validate_config()

    def test_validate_overlap_ok(self):
        config = PipelineConfig(chunk_size=100, chunk_overlap=50)
        config.validate_config()

    def test_rerank_top_k_validation(self):
        config = PipelineConfig(top_k=3, rerank_top_k=5)
        with pytest.raises(ConfigurationError):
            config.validate_config()


class TestPipeline:
    @pytest.fixture
    def pipeline(self):
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            pytest.skip("sentence-transformers not installed")

        config = PipelineConfig(
            embedding_provider=EmbeddingProvider.SENTENCE_TRANSFORMER,
            embedding_model="all-MiniLM-L6-v2",
            retrieval_strategy=RetrievalStrategy.VECTOR,
            chunk_strategy=ChunkStrategy.CHARACTER,
            chunk_size=100,
            chunk_overlap=10,
            top_k=3,
            rerank_top_k=2,
            enable_reranking=False,
            llm_api_key="test-key",
        )
        return Pipeline(config)

    async def test_initialization(self, pipeline):
        await pipeline.initialize()
        assert pipeline._initialized is True
        assert pipeline._embedding_model is not None
        assert pipeline._retriever is not None
        assert pipeline._generator is not None

    async def test_ingest_text(self, pipeline):
        await pipeline.initialize()
        result = await pipeline.ingest_text(
            "RAG is a technique that combines retrieval and generation."
        )
        assert result["num_documents"] == 1
        assert result["num_chunks"] >= 1

    async def test_ingest_text_with_metadata(self, pipeline):
        await pipeline.initialize()
        result = await pipeline.ingest_text(
            "Test content", metadata={"source": "manual", "type": "test"}
        )
        assert result["num_documents"] == 1

    async def test_search_empty(self, pipeline):
        await pipeline.initialize()
        results = await pipeline.search("test query")
        assert results == []

    async def test_clear(self, pipeline):
        await pipeline.initialize()
        await pipeline.ingest_text("test content")
        await pipeline.clear()
        assert pipeline._documents == []
        assert pipeline._chunks == []
        assert pipeline._initialized is False

    async def test_embed(self, pipeline):
        await pipeline.initialize()
        with patch.object(pipeline._embedding_model, "embed", new=AsyncMock()) as mock_embed:
            mock_embed.return_value = [
                MagicMock(embedding=[0.1, 0.2, 0.3]),
                MagicMock(embedding=[0.4, 0.5, 0.6]),
            ]
            results = await pipeline.embed(["hello", "world"])
            assert len(results) == 2

    async def test_ingest_nonexistent_file(self, pipeline):
        await pipeline.initialize()
        with pytest.raises(IngestionError):
            await pipeline.ingest("/nonexistent/file.pdf")

    async def test_indexed_chunks_property(self, pipeline):
        await pipeline.initialize()
        assert pipeline.indexed_chunks == []
        await pipeline.ingest_text("test content")
        assert len(pipeline.indexed_chunks) >= 1

    async def test_multiple_ingest_calls(self, pipeline):
        await pipeline.initialize()
        await pipeline.ingest_text("First document")
        await pipeline.ingest_text("Second document")
        assert len(pipeline._documents) == 2

    async def test_double_initialization(self, pipeline):
        await pipeline.initialize()
        await pipeline.initialize()
        assert pipeline._initialized is True


class TestPipelineIntegration:
    @pytest.fixture
    def pipeline(self):
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            pytest.skip("sentence-transformers not installed")

        config = PipelineConfig(
            embedding_provider=EmbeddingProvider.SENTENCE_TRANSFORMER,
            embedding_model="all-MiniLM-L6-v2",
            retrieval_strategy=RetrievalStrategy.VECTOR,
            chunk_strategy=ChunkStrategy.RECURSIVE,
            chunk_size=200,
            chunk_overlap=20,
            top_k=5,
            rerank_top_k=3,
            hybrid_alpha=0.5,
            enable_reranking=False,
            llm_api_key="test-key",
        )
        return Pipeline(config)

    async def test_ingest_markdown_file(self, pipeline, sample_markdown_file):
        await pipeline.initialize()
        result = await pipeline.ingest(str(sample_markdown_file))
        assert result["num_documents"] > 0
        assert result["num_chunks"] > 0

    async def test_ingest_text_file(self, pipeline, sample_text_file):
        await pipeline.initialize()
        result = await pipeline.ingest(str(sample_text_file))
        assert result["num_documents"] > 0

    async def test_ingest_code_file(self, pipeline, sample_code_file):
        await pipeline.initialize()
        result = await pipeline.ingest(str(sample_code_file))
        assert result["num_documents"] > 0

    async def test_ingest_html_file(self, pipeline, sample_html_file):
        await pipeline.initialize()
        result = await pipeline.ingest(str(sample_html_file))
        assert result["num_documents"] > 0

    async def test_ingest_directory(self, pipeline, temp_dir):
        await pipeline.initialize()
        (temp_dir / "test1.txt").write_text("Content of first file.")
        (temp_dir / "test2.md").write_text("# Second file\n\nContent here.")
        result = await pipeline.ingest_directory(str(temp_dir))
        assert result["num_documents"] > 0
        assert len(result["sources"]) > 0
