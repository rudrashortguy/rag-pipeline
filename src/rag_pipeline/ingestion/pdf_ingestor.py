from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag_pipeline.exceptions import IngestionError
from rag_pipeline.ingestion.base import BaseIngestor, Document


class PDFIngestor(BaseIngestor):
    async def ingest(self, source: str, **kwargs: Any) -> List[Document]:
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("pypdf is required for PDF ingestion. Install with: pip install pypdf")

        return await self._extract(source, **kwargs)

    def supports(self, source: str) -> bool:
        return source.lower().endswith(".pdf")

    async def _extract(self, file_path: str, **kwargs: Any) -> List[Document]:
        try:
            reader = PdfReader(file_path)
        except Exception as e:
            raise IngestionError(f"Failed to read PDF file {file_path}: {e}")

        documents: List[Document] = []
        metadata: Dict[str, Any] = {
            "source": file_path,
            "type": "pdf",
            "num_pages": len(reader.pages),
        }

        if reader.metadata:
            for key in reader.metadata:
                if reader.metadata[key] is not None:
                    metadata[key] = str(reader.metadata[key])

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text.strip():
                page_meta = dict(metadata)
                page_meta["page"] = page_num
                documents.append(
                    Document(
                        content=text.strip(),
                        metadata=page_meta,
                        source=file_path,
                    )
                )

        if not documents:
            raise IngestionError(f"No text content extracted from PDF: {file_path}")

        return documents
