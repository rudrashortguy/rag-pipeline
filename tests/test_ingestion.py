from __future__ import annotations

import pytest

from rag_pipeline.ingestion.base import Document
from rag_pipeline.ingestion.code_ingestor import CodeIngestor
from rag_pipeline.ingestion.html_ingestor import HTMLIngestor
from rag_pipeline.ingestion.markdown_ingestor import MarkdownIngestor
from rag_pipeline.ingestion.pdf_ingestor import PDFIngestor
from rag_pipeline.ingestion.text_splitter import ChunkStrategy, TextSplitter


class TestDocument:
    def test_document_creation(self):
        doc = Document(content="test", metadata={"key": "value"}, source="test.txt")
        assert doc.content == "test"
        assert doc.metadata == {"key": "value"}
        assert doc.source == "test.txt"

    def test_document_to_dict(self):
        doc = Document(content="hello", metadata={"type": "text"}, source="doc.txt")
        data = doc.to_dict()
        assert data["content"] == "hello"
        assert data["metadata"] == {"type": "text"}
        assert data["source"] == "doc.txt"

    def test_document_from_dict(self):
        data = {"content": "world", "metadata": {"type": "md"}, "source": "doc.md"}
        doc = Document.from_dict(data)
        assert doc.content == "world"
        assert doc.metadata == {"type": "md"}
        assert doc.source == "doc.md"

    def test_document_from_dict_defaults(self):
        data = {"content": "test"}
        doc = Document.from_dict(data)
        assert doc.content == "test"
        assert doc.metadata == {}
        assert doc.source is None


class TestPDFIngestor:
    def test_supports_pdf(self):
        ingestor = PDFIngestor()
        assert ingestor.supports("document.pdf") is True
        assert ingestor.supports("document.PDF") is True

    def test_not_supports_other(self):
        ingestor = PDFIngestor()
        assert ingestor.supports("document.txt") is False
        assert ingestor.supports("document.md") is False

    def test_ingest_nonexistent_pdf(self):
        ingestor = PDFIngestor()
        with pytest.raises(Exception):
            import asyncio
            asyncio.run(ingestor.ingest("/nonexistent/file.pdf"))


class TestHTMLIngestor:
    def test_supports_html(self):
        ingestor = HTMLIngestor()
        assert ingestor.supports("page.html") is True
        assert ingestor.supports("page.htm") is True
        assert ingestor.supports("page.xhtml") is True

    def test_not_supports_other(self):
        ingestor = HTMLIngestor()
        assert ingestor.supports("page.txt") is False

    def test_ingest_nonexistent_html(self):
        ingestor = HTMLIngestor()
        with pytest.raises(Exception):
            import asyncio
            asyncio.run(ingestor.ingest("/nonexistent/file.html"))


class TestMarkdownIngestor:
    def test_supports_markdown(self):
        ingestor = MarkdownIngestor()
        assert ingestor.supports("doc.md") is True
        assert ingestor.supports("doc.mdx") is True
        assert ingestor.supports("doc.markdown") is True

    def test_not_supports_other(self):
        ingestor = MarkdownIngestor()
        assert ingestor.supports("doc.txt") is False

    def test_ingest_nonexistent_markdown(self):
        ingestor = MarkdownIngestor()
        with pytest.raises(Exception):
            import asyncio
            asyncio.run(ingestor.ingest("/nonexistent/file.md"))


class TestCodeIngestor:
    def test_supports_code(self):
        ingestor = CodeIngestor()
        assert ingestor.supports("script.py") is True
        assert ingestor.supports("script.js") is True
        assert ingestor.supports("script.ts") is True

    def test_not_supports_other(self):
        ingestor = CodeIngestor()
        assert ingestor.supports("doc.txt") is False
        assert ingestor.supports("doc.md") is False

    def test_ingest_nonexistent_code(self):
        ingestor = CodeIngestor()
        with pytest.raises(Exception):
            import asyncio
            asyncio.run(ingestor.ingest("/nonexistent/file.py"))


class TestTextSplitter:
    def test_character_split(self, sample_document):
        splitter = TextSplitter(strategy=ChunkStrategy.CHARACTER, chunk_size=50, chunk_overlap=10)
        chunks = splitter.split_documents([sample_document])
        assert len(chunks) > 1
        assert all(isinstance(c.content, str) for c in chunks)

    def test_recursive_split(self, sample_document):
        splitter = TextSplitter(strategy=ChunkStrategy.RECURSIVE, chunk_size=50, chunk_overlap=10)
        chunks = splitter.split_documents([sample_document])
        assert len(chunks) > 1

    def test_semantic_split(self, sample_document):
        splitter = TextSplitter(strategy=ChunkStrategy.SEMANTIC, chunk_size=100, chunk_overlap=10)
        chunks = splitter.split_documents([sample_document])
        assert len(chunks) >= 1

    def test_token_aware_split(self, sample_document):
        splitter = TextSplitter(strategy=ChunkStrategy.TOKEN_AWARE, chunk_size=50, chunk_overlap=10)
        chunks = splitter.split_documents([sample_document])
        assert len(chunks) > 1

    def test_empty_document(self):
        splitter = TextSplitter()
        doc = Document(content="", metadata={})
        chunks = splitter.split_documents([doc])
        assert len(chunks) == 0

    def test_short_content(self):
        splitter = TextSplitter(chunk_size=1000, chunk_overlap=100)
        doc = Document(content="Short text", metadata={})
        chunks = splitter.split_documents([doc])
        assert len(chunks) == 1
        assert chunks[0].content == "Short text"

    def test_chunk_metadata_inheritance(self, sample_document):
        splitter = TextSplitter(strategy=ChunkStrategy.CHARACTER, chunk_size=50, chunk_overlap=0)
        chunks = splitter.split_documents([sample_document])
        for chunk in chunks:
            assert chunk.metadata.get("source") == "test.txt"
