from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class EmbeddingResult:
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseEmbedding(ABC):
    @abstractmethod
    async def embed(self, texts: List[str]) -> List[EmbeddingResult]:
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, query: str) -> List[float]:
        raise NotImplementedError

    @abstractmethod
    async def embed_single(self, text: str) -> List[float]:
        raise NotImplementedError

    @property
    @abstractmethod
    def dimensions(self) -> int:
        raise NotImplementedError
