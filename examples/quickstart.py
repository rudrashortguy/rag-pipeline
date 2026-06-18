from __future__ import annotations

import asyncio
import os

from rag_pipeline.config import PipelineConfig
from rag_pipeline.pipeline import Pipeline


async def main():
    config = PipelineConfig(
        embedding_provider="sentence_transformer",
        embedding_model="all-MiniLM-L6-v2",
        retrieval_strategy="hybrid",
        chunk_strategy="recursive",
        chunk_size=256,
        chunk_overlap=32,
        top_k=5,
        hybrid_alpha=0.5,
        enable_reranking=False,
        llm_api_key=os.getenv("OPENAI_API_KEY", "your-api-key"),
    )

    pipeline = Pipeline(config)
    await pipeline.initialize()

    await pipeline.ingest_text(
        "RAG (Retrieval-Augmented Generation) combines retrieval-based and "
        "generation-based approaches. It enhances LLMs by providing relevant "
        "context from external knowledge sources, improving accuracy and "
        "reducing hallucinations. Hybrid search combines dense vector "
        "embeddings with sparse keyword matching for better results."
    )

    result = await pipeline.query("What is RAG and how does hybrid search work?")
    print(f"Query: What is RAG and how does hybrid search work?\n")
    print(f"Response: {result['response']}\n")
    print(f"Sources used: {len(result['sources'])}")
    print(f"Metadata: {result['metadata']}")


if __name__ == "__main__":
    asyncio.run(main())
