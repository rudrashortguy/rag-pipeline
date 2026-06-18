from __future__ import annotations

from typing import Any, Dict, List

from rag_pipeline.exceptions import IngestionError
from rag_pipeline.ingestion.base import BaseIngestor, Document


class TextIngestor(BaseIngestor):
    def supports(self, source: str) -> bool:
        return source.lower().endswith(".txt")

    async def ingest(self, source: str, **kwargs: Any) -> List[Document]:
        return await self._extract(source)

    async def _extract(self, file_path: str) -> List[Document]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            raise IngestionError(f"Failed to read text file {file_path}: {e}")

        if not content.strip():
            raise IngestionError(f"No content extracted from text file: {file_path}")

        return [
            Document(
                content=content.strip(),
                metadata={
                    "source": file_path,
                    "type": "text",
                },
                source=file_path,
            )
        ]
