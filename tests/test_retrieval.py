from __future__ import annotations

import numpy as np
import pytest

from rag_pipeline.ingestion.text_splitter import Chunk
from rag_pipeline.retrieval.base import RetrievedDocument
from rag_pipeline.retrieval.bm25_retriever import BM25Retriever
from rag_pipeline.retrieval.hybrid_retriever import HybridRetriever
from rag_pipeline.retrieval.re_ranker import CrossEncoderReranker
from rag_pipeline.retrieval.vector_retriever import VectorRetriever

from tests.test_embedding import DummyEmbedding


class TestRetrievedDocument:
    def test_creation(self):
        doc = RetrievedDocument(
            content="test content",
            metadata={"source": "doc1"},
            score=0.95,
            source="doc1",
            chunk_id="chunk1",
        )
        assert doc.content == "test content"
        assert doc.score == 0.95

    def test_to_dict(self):
        doc = RetrievedDocument(
            content="hello", metadata={"type": "text"}, score=0.8, source="doc.txt"
        )
        data = doc.to_dict()
        assert data["content"] == "hello"
        assert data["score"] == 0.8
        assert data["source"] == "doc.txt"


class TestVectorRetriever:
    @pytest.fixture
    def retriever(self):
        emb = DummyEmbedding()
        return VectorRetriever(emb)

    @pytest.fixture
    def sample_chunks(self):
        return [
            Chunk(content="RAG combines retrieval and generation.", metadata={"source": "doc1"}, chunk_id="c1"),
            Chunk(content="Embeddings convert text to vectors.", metadata={"source": "doc2"}, chunk_id="c2"),
            Chunk(content="Hybrid search uses both dense and sparse.", metadata={"source": "doc3"}, chunk_id="c3"),
        ]

    async def test_index_and_retrieve(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        results = await retriever.retrieve("RAG retrieval", top_k=2)
        assert len(results) <= 2

    async def test_retrieve_empty(self, retriever):
        results = await retriever.retrieve("test query")
        assert results == []

    async def test_clear(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        await retriever.clear()
        results = await retriever.retrieve("test")
        assert results == []

    async def test_metadata_filter(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        results = await retriever.retrieve("test", metadata_filter={"source": "nonexistent"})
        assert results == []

    async def test_index_empty_chunks(self, retriever):
        await retriever.index([])
        assert retriever._chunks == []


class TestBM25Retriever:
    @pytest.fixture
    def retriever(self):
        return BM25Retriever()

    @pytest.fixture
    def sample_chunks(self):
        return [
            Chunk(content="The cat sat on the mat.", metadata={"source": "doc1"}, chunk_id="c1"),
            Chunk(content="The dog played in the park.", metadata={"source": "doc2"}, chunk_id="c2"),
            Chunk(content="RAG is a retrieval augmented generation technique.", metadata={"source": "doc3"}, chunk_id="c3"),
        ]

    async def test_index_and_retrieve(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        results = await retriever.retrieve("cat mat", top_k=2)
        assert len(results) > 0

    async def test_retrieve_empty(self, retriever):
        results = await retriever.retrieve("test")
        assert results == []

    async def test_clear(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        await retriever.clear()
        results = await retriever.retrieve("test")
        assert results == []

    async def test_tokenize(self, retriever):
        tokens = retriever._tokenize("Hello World Test")
        assert len(tokens) == 3
        assert all(t.islower() for t in tokens)

    async def test_metadata_filter(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        results = await retriever.retrieve("cat", metadata_filter={"source": "nonexistent"})
        assert results == []


class TestHybridRetriever:
    @pytest.fixture
    def retriever(self):
        emb = DummyEmbedding()
        vector = VectorRetriever(emb)
        bm25 = BM25Retriever()
        return HybridRetriever(vector, bm25, alpha=0.5)

    @pytest.fixture
    def sample_chunks(self):
        return [
            Chunk(content="RAG combines retrieval and generation.", metadata={"source": "doc1"}, chunk_id="c1"),
            Chunk(content="Embeddings convert text to vectors.", metadata={"source": "doc2"}, chunk_id="c2"),
            Chunk(content="Hybrid search uses both dense and sparse.", metadata={"source": "doc3"}, chunk_id="c3"),
        ]

    async def test_index_and_retrieve(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        results = await retriever.retrieve("RAG retrieval", top_k=3)
        assert len(results) > 0

    async def test_retrieve_empty(self, retriever):
        results = await retriever.retrieve("test")
        assert results == []

    async def test_clear(self, retriever, sample_chunks):
        await retriever.index(sample_chunks)
        await retriever.clear()
        results = await retriever.retrieve("test")
        assert results == []


class TestCrossEncoderReranker:
    def test_initialization(self):
        reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert reranker.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert reranker._model is None

    async def test_rerank_empty(self):
        reranker = CrossEncoderReranker()
        results = await reranker.rerank("test query", [])
        assert results == []

    async def test_rerank_preserves_metadata(self):
        reranker = CrossEncoderReranker()
        docs = [
            RetrievedDocument(content="doc1", metadata={"idx": 1}, score=0.5),
            RetrievedDocument(content="doc2", metadata={"idx": 2}, score=0.3),
        ]
        try:
            results = await reranker.rerank("test", docs)
            assert len(results) == 2
        except ImportError:
            pytest.skip("sentence-transformers not installed")
