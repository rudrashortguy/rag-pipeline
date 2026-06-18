from __future__ import annotations

import pytest

from rag_pipeline.embedding.base import BaseEmbedding, EmbeddingResult
from rag_pipeline.embedding.openai_embedding import OpenAIEmbedding
from rag_pipeline.embedding.sentence_transformer import SentenceTransformerEmbedding
from rag_pipeline.exceptions import EmbeddingError


class DummyEmbedding(BaseEmbedding):
    def __init__(self, dims: int = 4):
        self._dims = dims

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        return [
            EmbeddingResult(text=t, embedding=[0.1, 0.2, 0.3, 0.4], metadata={"index": i})
            for i, t in enumerate(texts)
        ]

    async def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3, 0.4]

    async def embed_single(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3, 0.4]

    @property
    def dimensions(self) -> int:
        return self._dims


class TestEmbeddingResult:
    def test_creation(self):
        result = EmbeddingResult(
            text="hello",
            embedding=[0.1, 0.2, 0.3],
            metadata={"index": 0},
        )
        assert result.text == "hello"
        assert len(result.embedding) == 3
        assert result.metadata == {"index": 0}


class TestBaseEmbedding:
    def test_abstract_methods(self):
        emb = DummyEmbedding()
        assert emb.dimensions == 4

    async def test_embed(self):
        emb = DummyEmbedding()
        results = await emb.embed(["hello", "world"])
        assert len(results) == 2
        assert results[0].text == "hello"

    async def test_embed_query(self):
        emb = DummyEmbedding()
        vec = await emb.embed_query("test")
        assert len(vec) == 4

    async def test_embed_single(self):
        emb = DummyEmbedding()
        vec = await emb.embed_single("test")
        assert len(vec) == 4


class TestOpenAIEmbedding:
    def test_no_api_key_raises(self):
        emb = OpenAIEmbedding(api_key=None)
        with pytest.raises(Exception):
            import asyncio
            asyncio.run(emb.embed(["test"]))

    def test_dimensions(self):
        emb = OpenAIEmbedding(api_key="test-key", dimensions=384)
        assert emb.dimensions == 384
        assert emb.model == "text-embedding-3-small"


class TestSentenceTransformerEmbedding:
    def test_initialization(self):
        emb = SentenceTransformerEmbedding(model_name="all-MiniLM-L6-v2")
        assert emb.model_name == "all-MiniLM-L6-v2"
        assert emb._model is None

    def test_dimensions_before_load(self):
        emb = SentenceTransformerEmbedding()
        with pytest.raises(EmbeddingError):
            _ = emb.dimensions
