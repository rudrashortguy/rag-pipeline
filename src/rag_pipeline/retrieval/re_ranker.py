from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag_pipeline.exceptions import RetrievalError
from rag_pipeline.retrieval.base import RetrievedDocument


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    async def _load_model(self):
        if self._model is not None:
            return

        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for re-ranking. Install with: pip install sentence-transformers"
            )

        try:
            self._model = CrossEncoder(self.model_name)
        except Exception as e:
            raise RetrievalError(f"Failed to load cross-encoder model '{self.model_name}': {e}")

    async def rerank(
        self,
        query: str,
        documents: List[RetrievedDocument],
        top_k: Optional[int] = None,
    ) -> List[RetrievedDocument]:
        if not documents:
            return []

        await self._load_model()

        pairs = [(query, doc.content) for doc in documents]

        try:
            scores = self._model.predict(pairs)
        except Exception as e:
            raise RetrievalError(f"Failed to compute relevance scores: {e}")

        scored_docs = []
        for i, doc in enumerate(documents):
            scored_docs.append(
                RetrievedDocument(
                    content=doc.content,
                    metadata=doc.metadata,
                    score=float(scores[i]),
                    source=doc.source,
                    chunk_id=doc.chunk_id,
                )
            )

        scored_docs.sort(key=lambda x: x.score, reverse=True)

        if top_k is not None:
            scored_docs = scored_docs[:top_k]

        return scored_docs
