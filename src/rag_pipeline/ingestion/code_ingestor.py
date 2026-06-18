from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Set

from rag_pipeline.exceptions import IngestionError
from rag_pipeline.ingestion.base import BaseIngestor, Document


class CodeIngestor(BaseIngestor):
    SUPPORTED_EXTENSIONS: Set[str] = {
        ".py",
        ".js",
        ".ts",
        ".jsx",
        ".tsx",
        ".java",
        ".cpp",
        ".c",
        ".h",
        ".hpp",
        ".cs",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".scala",
        ".r",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".yaml",
        ".yml",
        ".json",
        ".xml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".dockerfile",
        ".tf",
        ".vue",
        ".svelte",
    }

    LANGUAGE_MAP: Dict[str, str] = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".jsx": "javascript",
        ".tsx": "typescript",
        ".java": "java",
        ".cpp": "cpp",
        ".c": "c",
        ".h": "c",
        ".hpp": "cpp",
        ".cs": "csharp",
        ".go": "go",
        ".rs": "rust",
        ".rb": "ruby",
        ".php": "php",
        ".swift": "swift",
        ".kt": "kotlin",
        ".scala": "scala",
        ".r": "r",
        ".sh": "bash",
        ".bash": "bash",
        ".sql": "sql",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".json": "json",
    }

    def supports(self, source: str) -> bool:
        ext = os.path.splitext(source)[1].lower()
        return ext in self.SUPPORTED_EXTENSIONS

    async def ingest(self, source: str, **kwargs: Any) -> List[Document]:
        try:
            with open(source, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            raise IngestionError(f"Failed to read code file {source}: {e}")

        ext = os.path.splitext(source)[1].lower()
        language = self.LANGUAGE_MAP.get(ext, ext.lstrip("."))

        documents = self._split_code_into_sections(source, content, language, ext)

        if not documents:
            raise IngestionError(f"No content extracted from code file: {source}")

        return documents

    def _split_code_into_sections(
        self, source: str, content: str, language: str, ext: str
    ) -> List[Document]:
        documents: List[Document] = []
        base_metadata: Dict[str, Any] = {
            "source": source,
            "type": "code",
            "language": language,
            "extension": ext,
        }

        lines = content.split("\n")

        if len(lines) <= 200:
            doc = Document(
                content=content,
                metadata={**base_metadata, "lines": len(lines), "line_start": 1, "line_end": len(lines)},
                source=source,
            )
            documents.append(doc)
            return documents

        func_docs = self._extract_functions(content, language, base_metadata)
        documents.extend(func_docs)

        section_size = 100
        for i in range(0, len(lines), section_size):
            section_lines = lines[i : i + section_size]
            section_text = "\n".join(section_lines)
            doc = Document(
                content=section_text,
                metadata={
                    **base_metadata,
                    "lines": len(section_lines),
                    "line_start": i + 1,
                    "line_end": min(i + section_size, len(lines)),
                },
                source=source,
            )
            documents.append(doc)

        return documents

    def _extract_functions(
        self, content: str, language: str, base_metadata: Dict[str, Any]
    ) -> List[Document]:
        import re

        documents: List[Document] = []

        if language == "python":
            pattern = r"(def\s+\w+\s*\(.*?\)\s*(?:->\s*\w+\s*)?:)(.*?)(?=\n\S|\Z)"
        elif language in ("javascript", "typescript"):
            pattern = r"(function\s+\w+\s*\(.*?\)\s*\{)(.*?)(?=\}\n\S|\}\Z)"
        elif language == "go":
            pattern = r"(func\s+\w+\s*\(.*?\).*?\{)(.*?)(?=\}\n\S|\}\Z)"
        elif language == "rust":
            pattern = r"(fn\s+\w+\s*\(.*?\)\s*(?:->\s*\w+\s*)?\{)(.*?)(?=\}\n\S|\}\Z)"
        else:
            pattern = r""

        if pattern:
            matches = re.findall(pattern, content, re.DOTALL)
            for idx, (header, body) in enumerate(matches):
                func_text = header + body
                func_name = header.split("(")[0].split()[-1] if "(" in header else f"function_{idx}"
                doc = Document(
                    content=func_text.strip(),
                    metadata={
                        **base_metadata,
                        "function": func_name,
                        "extracted_from": "function",
                    },
                    source=base_metadata["source"],
                )
                documents.append(doc)

        return documents
