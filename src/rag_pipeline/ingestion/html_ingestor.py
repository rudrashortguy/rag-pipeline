from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag_pipeline.exceptions import IngestionError
from rag_pipeline.ingestion.base import BaseIngestor, Document


class HTMLIngestor(BaseIngestor):
    CONTENT_TAGS = ["article", "main", "div", "section", "body"]

    async def ingest(self, source: str, **kwargs: Any) -> List[Document]:
        content_selector = kwargs.get("content_selector", None)
        return await self._extract(source, content_selector)

    def supports(self, source: str) -> bool:
        return source.lower().endswith((".html", ".htm", ".xhtml"))

    async def _extract(self, file_path: str, content_selector: Optional[str] = None) -> List[Document]:
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError(
                "beautifulsoup4 is required for HTML ingestion. Install with: pip install beautifulsoup4 lxml"
            )

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                html_content = f.read()
        except Exception as e:
            raise IngestionError(f"Failed to read HTML file {file_path}: {e}")

        try:
            soup = BeautifulSoup(html_content, "lxml")
        except Exception as e:
            raise IngestionError(f"Failed to parse HTML: {e}")

        if content_selector:
            elements = soup.select(content_selector)
            if not elements:
                raise IngestionError(f"No elements found for selector: {content_selector}")
        else:
            for tag in self.CONTENT_TAGS:
                elements = soup.find_all(tag)
                if elements:
                    break
            else:
                elements = [soup]

        documents: List[Document] = []
        base_metadata: Dict[str, Any] = {
            "source": file_path,
            "type": "html",
            "title": soup.title.string.strip() if soup.title and soup.title.string else None,
        }

        for element in elements:
            text = element.get_text(separator=" ", strip=True)
            if text:
                doc_meta = dict(base_metadata)
                if element.name:
                    doc_meta["tag"] = element.name
                if element.get("id"):
                    doc_meta["id"] = element["id"]
                if element.get("class"):
                    doc_meta["class"] = " ".join(element["class"])
                documents.append(
                    Document(
                        content=text,
                        metadata=doc_meta,
                        source=file_path,
                    )
                )

        if not documents:
            raise IngestionError(f"No text content extracted from HTML: {file_path}")

        return documents
