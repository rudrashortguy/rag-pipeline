from __future__ import annotations

import asyncio

from rag_pipeline.config import ChunkStrategy, EmbeddingProvider, PipelineConfig, RetrievalStrategy
from rag_pipeline.pipeline import Pipeline


async def custom_pipeline_example():
    config = PipelineConfig(
        chunk_size=512,
        chunk_overlap=64,
        chunk_strategy=ChunkStrategy.SEMANTIC,
        embedding_provider=EmbeddingProvider.SENTENCE_TRANSFORMER,
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimensions=384,
        retrieval_strategy=RetrievalStrategy.HYBRID,
        top_k=10,
        hybrid_alpha=0.7,
        rerank_top_k=5,
        enable_reranking=True,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        llm_model="gpt-4o-mini",
        llm_temperature=0.2,
        llm_max_tokens=4096,
        llm_streaming=True,
    )

    pipeline = Pipeline(config)
    await pipeline.initialize()

    result = await pipeline.ingest("sample_docs/sample.md")
    print(f"Ingested: {result['num_documents']} documents, {result['num_chunks']} chunks")

    result = await pipeline.ingest("sample_docs/sample.txt")
    print(f"Ingested: {result['num_documents']} documents, {result['num_chunks']} chunks")

    search_results = await pipeline.search("What is RAG?")
    print(f"\nSearch results: {len(search_results)}")
    for r in search_results[:2]:
        print(f"  - Score: {r['score']:.4f} | {r['content'][:80]}...")

    print("\n--- Streaming generation ---")
    async for token in pipeline.query_stream("Explain RAG components"):
        print(token, end="", flush=True)
    print()

    result = await pipeline.query("Explain the benefits of RAG")
    print(f"\nResponse: {result['response'][:200]}...")
    print(f"Sources: {len(result['sources'])}")


if __name__ == "__main__":
    asyncio.run(custom_pipeline_example())
