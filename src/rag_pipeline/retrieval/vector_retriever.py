from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from rag_pipeline.embedding.base import BaseEmbedding
from rag_pipeline.ingestion.text_splitter import Chunk
from rag_pipeline.retrieval.base import BaseRetriever, RetrievedDocument


class VectorRetriever(BaseRetriever):
    def __init__(self, embedding_model: BaseEmbedding):
        self.embedding_model = embedding_model
        self._chunks: List[Chunk] = []
        self._embeddings: Optional[np.ndarray] = None

    async def index(self, chunks: List[Chunk]) -> None:
        self._chunks = chunks

        if not chunks:
            self._embeddings = np.array([])
            return

        texts = [chunk.content for chunk in chunks]
        results = await self.embedding_model.embed(texts)
        self._embeddings = np.array([r.embedding for r in results])

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[RetrievedDocument]:
        if not self._chunks or self._embeddings is None or self._embeddings.size == 0:
            return []

        query_embedding = await self.embedding_model.embed_query(query)
        query_vec = np.array([query_embedding])

        similarities = cosine_similarity(query_vec, self._embeddings)[0]

        indices = np.argsort(similarities)[::-1]

        results: List[RetrievedDocument] = []
        for idx in indices:
            chunk = self._chunks[idx]
            score = float(similarities[idx])

            if metadata_filter:
                if not self._matches_filter(chunk.metadata, metadata_filter):
                    continue

            results.append(
                RetrievedDocument(
                    content=chunk.content,
                    metadata=dict(chunk.metadata),
                    score=score,
                    source=chunk.metadata.get("source"),
                    chunk_id=chunk.chunk_id,
                )
            )

            if len(results) >= top_k:
                break

        return results

    async def clear(self) -> None:
        self._chunks = []
        self._embeddings = None

    def _matches_filter(self, metadata: Dict[str, Any], metadata_filter: Dict[str, Any]) -> bool:
        for key, value in metadata_filter.items():
            if key not in metadata:
                return False
            if isinstance(value, (list, tuple)):
                if metadata[key] not in value:
                    return False
            elif metadata[key] != value:
                return False
        return True
