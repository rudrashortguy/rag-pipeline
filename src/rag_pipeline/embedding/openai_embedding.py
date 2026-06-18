from __future__ import annotations

from typing import List, Optional

from rag_pipeline.embedding.base import BaseEmbedding, EmbeddingResult
from rag_pipeline.exceptions import EmbeddingError


class OpenAIEmbedding(BaseEmbedding):
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "text-embedding-3-small",
        dimensions: int = 384,
    ):
        self.api_key = api_key
        self.model = model
        self._dimensions = dimensions
        self._client = None

    async def _get_client(self):
        if self._client is not None:
            return self._client

        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError("openai is required. Install with: pip install openai")

        if not self.api_key:
            raise EmbeddingError("OpenAI API key is required")

        self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def embed(self, texts: List[str]) -> List[EmbeddingResult]:
        client = await self._get_client()

        try:
            response = await client.embeddings.create(
                model=self.model,
                input=texts,
                dimensions=self._dimensions,
            )

            results = []
            for i, data in enumerate(response.data):
                results.append(
                    EmbeddingResult(
                        text=texts[i],
                        embedding=data.embedding,
                        metadata={"model": self.model, "index": i},
                    )
                )
            return results
        except Exception as e:
            raise EmbeddingError(f"Failed to generate OpenAI embeddings: {e}")

    async def embed_query(self, query: str) -> List[float]:
        results = await self.embed([query])
        return results[0].embedding

    async def embed_single(self, text: str) -> List[float]:
        return await self.embed_query(text)

    @property
    def dimensions(self) -> int:
        return self._dimensions
