from __future__ import annotations

from typing import Any, AsyncGenerator, Dict, List, Optional

from rag_pipeline.config import (
    ChunkStrategy,
    EmbeddingProvider,
    PipelineConfig,
    RetrievalStrategy,
)
from rag_pipeline.embedding.base import BaseEmbedding
from rag_pipeline.embedding.openai_embedding import OpenAIEmbedding
from rag_pipeline.embedding.sentence_transformer import SentenceTransformerEmbedding
from rag_pipeline.exceptions import (
    ConfigurationError,
    IngestionError,
    RAGPipelineError,
)
from rag_pipeline.generation.base import BaseGenerator, GenerationResult
from rag_pipeline.generation.llm_generator import LLMGenerator
from rag_pipeline.ingestion.base import BaseIngestor, Document
from rag_pipeline.ingestion.code_ingestor import CodeIngestor
from rag_pipeline.ingestion.html_ingestor import HTMLIngestor
from rag_pipeline.ingestion.markdown_ingestor import MarkdownIngestor
from rag_pipeline.ingestion.pdf_ingestor import PDFIngestor
from rag_pipeline.ingestion.text_ingestor import TextIngestor
from rag_pipeline.ingestion.text_splitter import Chunk, TextSplitter
from rag_pipeline.retrieval.base import BaseRetriever, RetrievedDocument
from rag_pipeline.retrieval.bm25_retriever import BM25Retriever
from rag_pipeline.retrieval.hybrid_retriever import HybridRetriever
from rag_pipeline.retrieval.re_ranker import CrossEncoderReranker
from rag_pipeline.retrieval.vector_retriever import VectorRetriever


class Pipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig.from_env()
        self.config.validate_config()

        self._ingestors: List[BaseIngestor] = [
            PDFIngestor(),
            HTMLIngestor(),
            MarkdownIngestor(),
            CodeIngestor(),
            TextIngestor(),
        ]

        self._text_splitter = TextSplitter(
            strategy=self.config.chunk_strategy,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

        self._embedding_model: Optional[BaseEmbedding] = None
        self._retriever: Optional[BaseRetriever] = None
        self._generator: Optional[BaseGenerator] = None
        self._reranker: Optional[CrossEncoderReranker] = None

        self._documents: List[Document] = []
        self._chunks: List[Chunk] = []
        self._initialized = False

    @property
    def indexed_chunks(self) -> List[Chunk]:
        return self._chunks

    async def initialize(self) -> None:
        if self._initialized:
            return

        self._embedding_model = self._create_embedding_model()
        self._retriever = self._create_retriever()
        self._generator = self._create_generator()

        if self.config.enable_reranking:
            self._reranker = CrossEncoderReranker(model_name=self.config.rerank_model)

        self._initialized = True

    def _create_embedding_model(self) -> BaseEmbedding:
        if self.config.embedding_provider == EmbeddingProvider.OPENAI:
            return OpenAIEmbedding(
                api_key=self.config.openai_api_key,
                model=self.config.openai_embedding_model,
                dimensions=self.config.embedding_dimensions,
            )
        return SentenceTransformerEmbedding(model_name=self.config.embedding_model)

    def _create_retriever(self) -> BaseRetriever:
        if self._embedding_model is None:
            raise ConfigurationError("Embedding model must be initialized before retriever")

        if self.config.retrieval_strategy == RetrievalStrategy.VECTOR:
            return VectorRetriever(self._embedding_model)
        elif self.config.retrieval_strategy == RetrievalStrategy.BM25:
            return BM25Retriever()

        vector_retriever = VectorRetriever(self._embedding_model)
        bm25_retriever = BM25Retriever()
        return HybridRetriever(
            vector_retriever=vector_retriever,
            bm25_retriever=bm25_retriever,
            alpha=self.config.hybrid_alpha,
        )

    def _create_generator(self) -> BaseGenerator:
        return LLMGenerator(
            api_key=self.config.llm_api_key,
            model=self.config.llm_model,
            base_url=self.config.llm_base_url,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )

    async def ingest(self, source: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self._initialized:
            await self.initialize()

        ingestor = self._get_ingestor(source)
        if ingestor is None:
            raise IngestionError(f"No ingestor found for source: {source}")

        ingested_docs = await ingestor.ingest(source)

        for doc in ingested_docs:
            if metadata:
                doc.metadata.update(metadata)

        self._documents.extend(ingested_docs)

        chunks = self._text_splitter.split_documents(ingested_docs)
        self._chunks.extend(chunks)

        if self._retriever is not None:
            await self._retriever.index(self._chunks)

        return {
            "num_documents": len(ingested_docs),
            "num_chunks": len(chunks),
            "documents": ingested_docs,
            "chunks": chunks,
        }

    async def ingest_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self._initialized:
            await self.initialize()

        doc = Document(
            content=text,
            metadata=metadata or {},
            source="text_input",
        )

        self._documents.append(doc)
        chunks = self._text_splitter.split_documents([doc])
        self._chunks.extend(chunks)

        if self._retriever is not None:
            await self._retriever.index(self._chunks)

        return {
            "num_documents": 1,
            "num_chunks": len(chunks),
            "documents": [doc],
            "chunks": chunks,
        }

    async def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if not self._initialized:
            await self.initialize()

        if self._retriever is None:
            raise RAGPipelineError("Retriever not initialized")

        top_k = top_k or self.config.top_k
        results = await self._retriever.retrieve(
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

        if self._reranker and self.config.enable_reranking:
            results = await self._reranker.rerank(
                query,
                results,
                top_k=self.config.rerank_top_k,
            )

        return [r.to_dict() for r in results]

    async def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self._initialized:
            await self.initialize()

        if self._retriever is None:
            raise RAGPipelineError("Retriever not initialized")

        if self._generator is None:
            raise RAGPipelineError("Generator not initialized")

        top_k = top_k or self.config.top_k
        results = await self._retriever.retrieve(
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

        if self._reranker and self.config.enable_reranking:
            results = await self._reranker.rerank(
                query,
                results,
                top_k=self.config.rerank_top_k,
            )

        generation = await self._generator.generate(query, results)

        return {
            "response": generation.content,
            "sources": [r.to_dict() for r in results],
            "metadata": {
                "model": self.config.llm_model,
                "num_sources": len(results),
                "generation_metadata": generation.metadata,
                "config": {
                    "chunk_strategy": self.config.chunk_strategy.value,
                    "retrieval_strategy": self.config.retrieval_strategy.value,
                    "top_k": top_k,
                    "reranking": self.config.enable_reranking,
                },
            },
        }

    async def query_stream(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        if not self._initialized:
            await self.initialize()

        if self._retriever is None:
            raise RAGPipelineError("Retriever not initialized")

        if self._generator is None:
            raise RAGPipelineError("Generator not initialized")

        top_k = top_k or self.config.top_k
        results = await self._retriever.retrieve(
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

        if self._reranker and self.config.enable_reranking:
            results = await self._reranker.rerank(
                query,
                results,
                top_k=self.config.rerank_top_k,
            )

        async for token in self._generator.generate_stream(query, results):
            yield token

    async def embed(self, texts: List[str]) -> List[List[float]]:
        if not self._initialized:
            await self.initialize()

        if self._embedding_model is None:
            raise RAGPipelineError("Embedding model not initialized")

        results = await self._embedding_model.embed(texts)
        return [r.embedding for r in results]

    async def clear(self) -> None:
        self._documents = []
        self._chunks = []

        if self._retriever is not None:
            await self._retriever.clear()

        self._initialized = False

    def _get_ingestor(self, source: str) -> Optional[BaseIngestor]:
        for ingestor in self._ingestors:
            if ingestor.supports(source):
                return ingestor
        return None

    async def ingest_directory(
        self,
        directory_path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import os

        if not os.path.isdir(directory_path):
            raise IngestionError(f"Directory not found: {directory_path}")

        total_docs = 0
        total_chunks = 0
        ingested_sources: List[str] = []

        for root, _dirs, files in os.walk(directory_path):
            for filename in files:
                filepath = os.path.join(root, filename)
                ingestor = self._get_ingestor(filepath)
                if ingestor is not None:
                    try:
                        result = await self.ingest(filepath, metadata)
                        total_docs += result["num_documents"]
                        total_chunks += result["num_chunks"]
                        ingested_sources.append(filepath)
                    except Exception:
                        continue

        return {
            "num_documents": total_docs,
            "num_chunks": total_chunks,
            "sources": ingested_sources,
        }
