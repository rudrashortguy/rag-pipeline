# API Reference

## OpenAI-Compatible Endpoints

### POST /v1/chat/completions

OpenAI-compatible chat completion endpoint.

**Request body:**

```json
{
    "model": "gpt-4o-mini",
    "messages": [
        {"role": "user", "content": "What is RAG?"}
    ],
    "temperature": 0.3,
    "max_tokens": 2048,
    "stream": false,
    "use_rag": true
}
```

**Response:**

```json
{
    "id": "chatcmpl-abc123",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "RAG stands for..."
            },
            "finish_reason": "stop"
        }
    ]
}
```

### POST /v1/embeddings

OpenAI-compatible embeddings endpoint.

### POST /ingest

Ingest a document into the pipeline.

### POST /query

Query the RAG pipeline and get a response with sources.

### POST /search

Search documents without generating a response.

### POST /generate

Generate a response with RAG context (supports streaming).

### GET /health

Health check endpoint.

### POST /reset

Reset the pipeline index.

## Python SDK

### Pipeline

```python
from rag_pipeline import Pipeline

pipeline = Pipeline()
await pipeline.initialize()
await pipeline.ingest("document.pdf")
result = await pipeline.query("Your question")
```

### Configuration

```python
from rag_pipeline.config import PipelineConfig

config = PipelineConfig(
    chunk_size=512,
    chunk_strategy="recursive",
    retrieval_strategy="hybrid",
)
```
