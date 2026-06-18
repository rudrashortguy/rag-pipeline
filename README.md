# RAG Pipeline

[![CI](https://github.com/your-username/rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/rag-pipeline/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/your-username/rag-pipeline/branch/main/graph/badge.svg)](https://codecov.io/gh/your-username/rag-pipeline)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Production-grade RAG (Retrieval-Augmented Generation) Pipeline with hybrid search, multi-format ingestion, cross-encoder re-ranking, and an OpenAI-compatible API.

## Features

- Multi-format document ingestion (PDF, HTML, Markdown, Code)
- Four chunking strategies: character, recursive, semantic, token-aware
- Hybrid search combining dense vector embeddings with BM25 sparse retrieval
- Multiple embedding providers: Sentence-Transformers, OpenAI
- Cross-encoder re-ranking for precision improvement
- Streaming response generation via SSE
- OpenAI-compatible API (drop-in replacement for `/v1/chat/completions`)
- Configurable metadata filtering
- Full async/await throughout
- 90%+ test coverage

## Quick Start

```bash
pip install rag-pipeline
```

Or install from source:

```bash
git clone https://github.com/your-username/rag-pipeline.git
cd rag-pipeline
pip install -r requirements.txt
pip install -e .
```

### Basic Usage

```python
import asyncio
from rag_pipeline import Pipeline

async def main():
    pipeline = Pipeline()
    await pipeline.initialize()

    await pipeline.ingest("document.pdf")
    result = await pipeline.query("What is this document about?")

    print(result["response"])

asyncio.run(main())
```

### With Custom Configuration

```python
from rag_pipeline import Pipeline, PipelineConfig, ChunkStrategy, RetrievalStrategy

config = PipelineConfig(
    chunk_size=256,
    chunk_strategy=ChunkStrategy.SEMANTIC,
    retrieval_strategy=RetrievalStrategy.HYBRID,
    hybrid_alpha=0.7,
    top_k=10,
    enable_reranking=True,
    llm_model="gpt-4o-mini",
)

pipeline = Pipeline(config)
```

### Streaming Generation

```python
async for token in pipeline.query_stream("Explain the key concepts"):
    print(token, end="", flush=True)
```

### Start the API Server

```bash
python -m uvicorn rag_pipeline.api.server:app --host 0.0.0.0 --port 8000
```

Then query using curl:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is RAG?"}], "use_rag": true}'
```

## Architecture

The pipeline consists of four main stages:

1. **Ingestion** - Parses documents (PDF, HTML, MD, Code) into structured text
2. **Processing** - Splits text into chunks using configurable strategies
3. **Retrieval** - Hybrid search combining dense vectors + BM25 with weighted fusion
4. **Generation** - LLM generates responses grounded in retrieved context

## Chunking Strategies

| Strategy | Description | Best for |
|----------|-------------|----------|
| `character` | Fixed-size character windows | Simple, predictable chunking |
| `recursive` | Recursive splitting on natural boundaries | Most use cases |
| `semantic` | Paragraph-aware splitting preserving meaning | Narrative content |
| `token_aware` | Approximate token-based splitting | LLM context window optimization |

## Configuration

Key configuration options (set via `PipelineConfig` or `RAG_*` env vars):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 512 | Max chunk size in characters |
| `chunk_overlap` | 64 | Overlap between chunks |
| `chunk_strategy` | `recursive` | Chunking strategy |
| `retrieval_strategy` | `hybrid` | Retrieval approach |
| `top_k` | 10 | Documents to retrieve |
| `hybrid_alpha` | 0.5 | Dense vs sparse weight |
| `enable_reranking` | true | Cross-encoder reranking |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/chat/completions` | OpenAI-compatible chat |
| POST | `/v1/embeddings` | OpenAI-compatible embeddings |
| POST | `/ingest` | Ingest a document |
| POST | `/query` | Query with RAG |
| POST | `/search` | Search without generation |
| POST | `/generate` | Generate with streaming |
| GET | `/health` | Health check |
| POST | `/reset` | Reset index |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT License - see [LICENSE](LICENSE).
