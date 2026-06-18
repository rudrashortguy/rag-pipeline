from __future__ import annotations

from typing import List

import numpy as np

from rag_pipeline.embedding.base import BaseEmbedding, EmbeddingResult
from rag_pipeline.exceptions import EmbeddingError


class SentenceTransformerEmbedding(BaseEmbedding):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._dimensions: int = 0

    async def _load_model(self):
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required. Install with: pip install sentence-transformers"
            )

        try:
            self._model = SentenceTransformer(self.model_name)
            self._dimensions = self._model.get_sentence_embedding_dimension()
        except Exception as e:
            raise EmbeddingError(f"Failed to load SentenceTransformer model '{self.model_name}': {e}")

    async def embed(self, texts: List[str]) -> List[EmbeddingResult]:
        await self._load_model()

        try:
            embeddings = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            results = []
            for i, text in enumerate(texts):
                embedding = embeddings[i].tolist() if isinstance(embeddings, np.ndarray) else embeddings[i]
                results.append(
                    EmbeddingResult(
                        text=text,
                        embedding=embedding,
                        metadata={"model": self.model_name, "index": i},
                    )
                )
            return results
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}")

    async def embed_query(self, query: str) -> List[float]:
        await self._load_model()

        try:
            embedding = self._model.encode(query, convert_to_numpy=True, show_progress_bar=False)
            return embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
        except Exception as e:
            raise EmbeddingError(f"Failed to generate query embedding: {e}")

    async def embed_single(self, text: str) -> List[float]:
        return await self.embed_query(text)

    @property
    def dimensions(self) -> int:
        if self._dimensions == 0:
            raise EmbeddingError("Model not loaded yet. Call embed() first.")
        return self._dimensions
