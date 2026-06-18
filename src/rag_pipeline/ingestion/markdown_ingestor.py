from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag_pipeline.exceptions import IngestionError
from rag_pipeline.ingestion.base import BaseIngestor, Document


class MarkdownIngestor(BaseIngestor):
    async def ingest(self, source: str, **kwargs: Any) -> List[Document]:
        return await self._extract(source)

    def supports(self, source: str) -> bool:
        return source.lower().endswith((".md", ".mdx", ".markdown"))

    async def _extract(self, file_path: str) -> List[Document]:
        try:
            import markdown as md_lib
        except ImportError:
            raise ImportError(
                "markdown is required for Markdown ingestion. Install with: pip install markdown"
            )

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            raise IngestionError(f"Failed to read Markdown file {file_path}: {e}")

        html = md_lib.markdown(content, extensions=["extra"])

        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError(
                "beautifulsoup4 is required for Markdown ingestion. Install with: pip install beautifulsoup4"
            )

        soup = BeautifulSoup(html, "lxml")

        sections = self._split_by_headings(content)

        documents: List[Document] = []
        base_metadata: Dict[str, Any] = {
            "source": file_path,
            "type": "markdown",
        }

        for heading, section_content in sections:
            text = f"{heading}\n\n{section_content}" if heading else section_content
            text = text.strip()
            if text:
                meta = dict(base_metadata)
                if heading:
                    meta["heading"] = heading.replace("#", "").strip()
                documents.append(
                    Document(
                        content=text,
                        metadata=meta,
                        source=file_path,
                    )
                )

        if not documents:
            plain_text = soup.get_text(separator=" ", strip=True)
            if plain_text:
                documents.append(
                    Document(
                        content=plain_text,
                        metadata=base_metadata,
                        source=file_path,
                    )
                )

        if not documents:
            raise IngestionError(f"No text content extracted from Markdown: {file_path}")

        return documents

    def _split_by_headings(self, content: str) -> List:
        import re

        lines = content.split("\n")
        sections: list = [("", "")]
        current_heading = ""

        for line in lines:
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if heading_match:
                sections.append((line, ""))
                current_heading = line
            else:
                sections[-1] = (sections[-1][0], sections[-1][1] + line + "\n")

        return [(h, c.strip()) for h, c in sections if c.strip()]
