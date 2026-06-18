from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag_pipeline.config import ChunkStrategy
from rag_pipeline.ingestion.base import Document

SEPARATORS = [
    "\n\n\n",
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
]


@dataclass
class Chunk:
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_id: Optional[str] = None
    start_char: int = 0
    end_char: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "metadata": self.metadata,
            "chunk_id": self.chunk_id,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


class TextSplitter:
    def __init__(
        self,
        strategy: ChunkStrategy = ChunkStrategy.RECURSIVE,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_documents(self, documents: List[Document]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for doc in documents:
            doc_chunks = self._split_document(doc)
            chunks.extend(doc_chunks)
        return chunks

    def _split_document(self, document: Document) -> List[Chunk]:
        strategy_map = {
            ChunkStrategy.CHARACTER: self._character_split,
            ChunkStrategy.RECURSIVE: self._recursive_split,
            ChunkStrategy.SEMANTIC: self._semantic_split,
            ChunkStrategy.TOKEN_AWARE: self._token_aware_split,
        }

        splitter = strategy_map.get(self.strategy, self._recursive_split)
        return splitter(document)

    def _character_split(self, document: Document) -> List[Chunk]:
        content = document.content
        chunks: List[Chunk] = []

        if not content:
            return chunks

        start = 0
        chunk_idx = 0
        while start < len(content):
            end = min(start + self.chunk_size, len(content))
            chunk_content = content[start:end]
            chunks.append(
                Chunk(
                    content=chunk_content,
                    metadata=dict(document.metadata),
                    chunk_id=f"char_{chunk_idx}",
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_idx += 1
            start += self.chunk_size - self.chunk_overlap
            if start >= len(content):
                break

        return chunks

    def _recursive_split(self, document: Document) -> List[Chunk]:
        content = document.content
        chunks: List[Chunk] = []

        if not content:
            return chunks

        texts = self._recursive_split_text(content, self.chunk_size, SEPARATORS)

        chunk_idx = 0
        for i, text in enumerate(texts):
            if not text.strip():
                continue
            overlap = ""
            if i > 0 and self.chunk_overlap > 0:
                prev_text = texts[i - 1]
                if len(prev_text) > self.chunk_overlap:
                    overlap_text = prev_text[-self.chunk_overlap :]
                    text = overlap_text + text

            chunks.append(
                Chunk(
                    content=text.strip(),
                    metadata=dict(document.metadata),
                    chunk_id=f"rec_{chunk_idx}",
                    start_char=0,
                    end_char=0,
                )
            )
            chunk_idx += 1

        return chunks

    def _recursive_split_text(self, text: str, chunk_size: int, separators: List[str]) -> List[str]:
        if len(text) <= chunk_size:
            return [text]

        for sep in separators:
            if sep == "":
                splits = list(text)
                break
            if sep in text:
                splits = text.split(sep)
                break
        else:
            splits = list(text)

        chunks: List[str] = []
        current = ""
        for split in splits:
            if not current:
                current = split
            elif len(current) + len(sep) + len(split) <= chunk_size:
                current += sep + split
            else:
                chunks.append(current)
                current = split

        if current:
            chunks.append(current)

        if len(chunks) == 1 and len(chunks[0]) > chunk_size:
            return self._recursive_split_text(chunks[0], chunk_size, separators[1:])

        merged: List[str] = []
        buffer = ""
        for chunk in chunks:
            if not buffer:
                buffer = chunk
            elif len(buffer) + len(sep) + len(chunk) <= chunk_size:
                buffer += sep + chunk
            else:
                merged.append(buffer)
                buffer = chunk
        if buffer:
            merged.append(buffer)

        return merged

    def _semantic_split(self, document: Document) -> List[Chunk]:
        content = document.content
        chunks: List[Chunk] = []

        if not content:
            return chunks

        paragraphs = re.split(r"\n\s*\n", content)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        if not paragraphs:
            return chunks

        current_chunk = ""
        chunk_idx = 0

        for paragraph in paragraphs:
            if not current_chunk:
                current_chunk = paragraph
            elif len(current_chunk) + len(paragraph) + 2 <= self.chunk_size:
                current_chunk += "\n\n" + paragraph
            else:
                chunks.append(
                    Chunk(
                        content=current_chunk,
                        metadata=dict(document.metadata),
                        chunk_id=f"sem_{chunk_idx}",
                        start_char=0,
                        end_char=0,
                    )
                )
                chunk_idx += 1
                current_chunk = paragraph

        if current_chunk:
            chunks.append(
                Chunk(
                    content=current_chunk,
                    metadata=dict(document.metadata),
                    chunk_id=f"sem_{chunk_idx}",
                    start_char=0,
                    end_char=0,
                )
            )

        if self.chunk_overlap > 0:
            overlapped_chunks: List[Chunk] = []
            for i, chunk in enumerate(chunks):
                if i > 0:
                    prev_chunk = chunks[i - 1]
                    if len(prev_chunk.content) > self.chunk_overlap:
                        overlap_text = prev_chunk.content[-self.chunk_overlap :]
                        chunk.content = overlap_text + chunk.content
                overlapped_chunks.append(chunk)
            chunks = overlapped_chunks

        return chunks

    def _token_aware_split(self, document: Document) -> List[Chunk]:
        content = document.content
        chunks: List[Chunk] = []

        if not content:
            return chunks

        words = content.split()
        if not words:
            return chunks

        avg_token_ratio = 1.3
        token_size = int(self.chunk_size / avg_token_ratio)

        start = 0
        chunk_idx = 0
        while start < len(words):
            end = min(start + token_size, len(words))
            chunk_content = " ".join(words[start:end])
            chunks.append(
                Chunk(
                    content=chunk_content,
                    metadata=dict(document.metadata),
                    chunk_id=f"tok_{chunk_idx}",
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_idx += 1
            overlap_words = int(self.chunk_overlap / avg_token_ratio)
            start += token_size - overlap_words
            if start >= len(words):
                break

        return chunks
