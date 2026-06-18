# Configuration

## Environment Variables

All configuration options can be set via environment variables with the `RAG_` prefix:

| Variable | Description | Default |
|----------|-------------|---------|
| `RAG_CHUNK_SIZE` | Maximum chunk size in characters | `512` |
| `RAG_CHUNK_OVERLAP` | Overlap between chunks | `64` |
| `RAG_CHUNK_STRATEGY` | Chunking strategy | `recursive` |
| `RAG_EMBEDDING_PROVIDER` | Embedding provider | `sentence_transformer` |
| `RAG_EMBEDDING_MODEL` | Embedding model name | `all-MiniLM-L6-v2` |
| `RAG_EMBEDDING_DIMENSIONS` | Embedding dimensions | `384` |
| `RAG_OPENAI_API_KEY` | OpenAI API key | `None` |
| `RAG_OPENAI_EMBEDDING_MODEL` | OpenAI embedding model | `text-embedding-3-small` |
| `RAG_RETRIEVAL_STRATEGY` | Retrieval strategy | `hybrid` |
| `RAG_TOP_K` | Number of documents to retrieve | `10` |
| `RAG_HYBRID_ALPHA` | Dense/sparse weight | `0.5` |
| `RAG_RERANK_TOP_K` | Top-k after re-ranking | `5` |
| `RAG_ENABLE_RERANKING` | Enable cross-encoder re-ranking | `true` |
| `RAG_LLM_MODEL` | LLM model | `gpt-4o-mini` |
| `RAG_LLM_TEMPERATURE` | LLM temperature | `0.3` |
| `RAG_LLM_MAX_TOKENS` | Max tokens for generation | `2048` |
| `RAG_API_HOST` | API server host | `0.0.0.0` |
| `RAG_API_PORT` | API server port | `8000` |

## Chunking Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| `character` | Fixed-size character windows | Simple, predictable chunking |
| `recursive` | Recursive splitting on separators | Most use cases (default) |
| `semantic` | Paragraph-aware splitting | Narrative content |
| `token_aware` | Approximate token-based splitting | LLM context windows |

## Retrieval Strategies

| Strategy | Description |
|----------|-------------|
| `vector` | Dense vector similarity only |
| `bm25` | Sparse keyword matching only |
| `hybrid` | Weighted fusion of dense + sparse |
