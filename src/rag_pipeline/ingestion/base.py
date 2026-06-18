from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Document:
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "metadata": self.metadata,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Document:
        return cls(
            content=data["content"],
            metadata=data.get("metadata", {}),
            source=data.get("source"),
        )


class BaseIngestor(ABC):
    @abstractmethod
    async def ingest(self, source: str, **kwargs: Any) -> List[Document]:
        raise NotImplementedError

    @abstractmethod
    def supports(self, source: str) -> bool:
        raise NotImplementedError
