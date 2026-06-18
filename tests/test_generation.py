from __future__ import annotations

import pytest

from rag_pipeline.exceptions import GenerationError
from rag_pipeline.generation.base import BaseGenerator, GenerationResult
from rag_pipeline.generation.llm_generator import LLMGenerator
from rag_pipeline.generation.streaming import StreamEvent, StreamingHandler
from rag_pipeline.retrieval.base import RetrievedDocument


class TestGenerationResult:
    def test_creation(self):
        result = GenerationResult(
            content="Generated response",
            sources=[],
            metadata={"model": "gpt-4"},
            finish_reason="stop",
        )
        assert result.content == "Generated response"
        assert result.finish_reason == "stop"


class TestLLMGenerator:
    def test_initialization(self):
        gen = LLMGenerator(api_key="test-key", model="gpt-4")
        assert gen.model == "gpt-4"
        assert gen.api_key == "test-key"

    def test_format_context(self):
        gen = LLMGenerator(api_key="test-key")
        docs = [
            RetrievedDocument(content="Doc 1 content", metadata={"source": "file1.txt"}, source="file1.txt"),
            RetrievedDocument(content="Doc 2 content", metadata={"source": "file2.txt"}, source="file2.txt"),
        ]
        context = gen._format_context(docs)
        assert "Doc 1 content" in context
        assert "Doc 2 content" in context
        assert "file1.txt" in context

    def test_build_messages(self):
        gen = LLMGenerator(api_key="test-key")
        docs = [RetrievedDocument(content="Context here", source="doc.txt")]
        messages = gen._build_messages("What is RAG?", docs)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "What is RAG?" in messages[1]["content"]

    def test_generate_no_api_key(self):
        gen = LLMGenerator(api_key=None)
        docs = [RetrievedDocument(content="test", source="doc.txt")]
        with pytest.raises(Exception):
            import asyncio
            asyncio.run(gen.generate("query", docs))


class TestStreamingHandler:
    def test_initialization(self):
        handler = StreamingHandler()
        assert handler.buffer == []
        assert handler.metadata == {}

    def test_format_event(self):
        handler = StreamingHandler()
        event = handler._format_event(StreamEvent.TOKEN, {"token": "hello"})
        assert "token" in event
        assert "hello" in event
        assert event.startswith("data: ")

    def test_get_full_content(self):
        handler = StreamingHandler()
        handler.buffer = ["hello", " ", "world"]
        assert handler.get_full_content() == "hello world"

    def test_reset(self):
        handler = StreamingHandler()
        handler.buffer = ["test"]
        handler.metadata = {"key": "value"}
        handler.reset()
        assert handler.buffer == []
        assert handler.metadata == {}
