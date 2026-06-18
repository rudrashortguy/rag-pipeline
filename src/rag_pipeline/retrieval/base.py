from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag_pipeline.ingestion.text_splitter import Chunk


@dataclass
class RetrievedDocument:
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    source: Optional[str] = None
    chunk_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "metadata": self.metadata,
            "score": self.score,
            "source": self.source,
            "chunk_id": self.chunk_id,
        }


class BaseRetriever(ABC):
    @abstractmethod
    async def index(self, chunks: List[Chunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 10, **kwargs: Any) -> List[RetrievedDocument]:
        raise NotImplementedError

    @abstractmethod
    async def clear(self) -> None:
        raise NotImplementedError
