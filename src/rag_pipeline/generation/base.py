from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional

from rag_pipeline.retrieval.base import RetrievedDocument


@dataclass
class GenerationResult:
    content: str
    sources: List[RetrievedDocument] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    finish_reason: Optional[str] = None


class BaseGenerator(ABC):
    @abstractmethod
    async def generate(
        self,
        query: str,
        context: List[RetrievedDocument],
        **kwargs: Any,
    ) -> GenerationResult:
        raise NotImplementedError

    @abstractmethod
    async def generate_stream(
        self,
        query: str,
        context: List[RetrievedDocument],
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        raise NotImplementedError
