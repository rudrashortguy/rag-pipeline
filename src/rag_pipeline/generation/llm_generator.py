from __future__ import annotations

import json
from typing import Any, AsyncGenerator, Dict, List, Optional

from rag_pipeline.exceptions import GenerationError
from rag_pipeline.generation.base import BaseGenerator, GenerationResult
from rag_pipeline.retrieval.base import RetrievedDocument

DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant. Answer the user's question based on the provided context.

Instructions:
- Use only the information from the provided context to answer.
- If the context does not contain enough information to answer, say so clearly.
- Cite your sources when possible.
- Be concise and accurate."""


class LLMGenerator(BaseGenerator):
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self._client = None

    async def _get_client(self):
        if self._client is not None:
            return self._client

        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError("openai is required. Install with: pip install openai")

        client_kwargs: Dict[str, Any] = {}
        if self.api_key:
            client_kwargs["api_key"] = self.api_key
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self._client = AsyncOpenAI(**client_kwargs)
        return self._client

    def _build_messages(
        self,
        query: str,
        context: List[RetrievedDocument],
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        context_text = self._format_context(context)

        system = system_prompt or self.system_prompt

        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {query}",
            },
        ]

        return messages

    def _format_context(self, context: List[RetrievedDocument]) -> str:
        parts = []
        for i, doc in enumerate(context, start=1):
            source = doc.source or doc.metadata.get("source", "unknown")
            parts.append(f"[Source {i}: {source}]\n{doc.content}")
        return "\n\n".join(parts)

    async def generate(
        self,
        query: str,
        context: List[RetrievedDocument],
        **kwargs: Any,
    ) -> GenerationResult:
        client = await self._get_client()
        messages = self._build_messages(
            query,
            context,
            system_prompt=kwargs.get("system_prompt"),
        )

        try:
            response = await client.chat.completions.create(
                model=kwargs.get("model", self.model),
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=False,
            )

            choice = response.choices[0]
            return GenerationResult(
                content=choice.message.content or "",
                sources=context,
                metadata={
                    "model": self.model,
                    "finish_reason": choice.finish_reason,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                        "total_tokens": response.usage.total_tokens if response.usage else 0,
                    },
                },
                finish_reason=choice.finish_reason,
            )

        except Exception as e:
            raise GenerationError(f"Failed to generate response: {e}")

    async def generate_stream(
        self,
        query: str,
        context: List[RetrievedDocument],
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        client = await self._get_client()
        messages = self._build_messages(
            query,
            context,
            system_prompt=kwargs.get("system_prompt"),
        )

        try:
            stream = await client.chat.completions.create(
                model=kwargs.get("model", self.model),
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True,
            )

            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    yield delta.content

        except Exception as e:
            raise GenerationError(f"Failed to stream response: {e}")
