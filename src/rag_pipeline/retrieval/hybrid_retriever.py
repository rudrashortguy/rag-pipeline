from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag_pipeline.ingestion.text_splitter import Chunk
from rag_pipeline.retrieval.base import BaseRetriever, RetrievedDocument
from rag_pipeline.retrieval.bm25_retriever import BM25Retriever
from rag_pipeline.retrieval.vector_retriever import VectorRetriever


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.5,
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.alpha = alpha

    async def index(self, chunks: List[Chunk]) -> None:
        await self.vector_retriever.index(chunks)
        await self.bm25_retriever.index(chunks)

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[RetrievedDocument]:
        vector_results = await self.vector_retriever.retrieve(
            query, top_k=top_k * 2, metadata_filter=metadata_filter
        )
        bm25_results = await self.bm25_retriever.retrieve(
            query, top_k=top_k * 2, metadata_filter=metadata_filter
        )

        return self._fuse_results(vector_results, bm25_results, top_k)

    def _fuse_results(
        self,
        vector_results: List[RetrievedDocument],
        bm25_results: List[RetrievedDocument],
        top_k: int,
    ) -> List[RetrievedDocument]:
        combined: Dict[str, RetrievedDocument] = {}

        def _normalize_scores(results: List[RetrievedDocument]) -> None:
            if not results:
                return
            scores = [r.score for r in results]
            min_s, max_s = min(scores), max(scores)
            diff = max_s - min_s
            if diff > 0:
                for r in results:
                    r.score = (r.score - min_s) / diff

        _normalize_scores(vector_results)
        _normalize_scores(bm25_results)

        for doc in vector_results:
            doc.score = doc.score * self.alpha
            key = doc.content[:100]
            combined[key] = doc

        for doc in bm25_results:
            key = doc.content[:100]
            if key in combined:
                combined[key].score += doc.score * (1 - self.alpha)
            else:
                doc.score = doc.score * (1 - self.alpha)
                combined[key] = doc

        fused = sorted(combined.values(), key=lambda x: x.score, reverse=True)
        return fused[:top_k]

    async def clear(self) -> None:
        await self.vector_retriever.clear()
        await self.bm25_retriever.clear()
