# RAG Pipeline

## Overview

Retrieval-Augmented Generation (RAG) is a technique that enhances large language models by
retrieving relevant information from a knowledge base before generating a response.

## Key Components

### Ingestion

The ingestion pipeline processes documents in various formats:

- PDF files
- HTML pages
- Markdown documents
- Code files

### Retrieval

Hybrid search combines:

1. **Dense retrieval** using vector embeddings
2. **Sparse retrieval** using BM25 keyword matching
3. **Weighted fusion** to combine results

### Generation

The generation component uses retrieved context to produce informed responses.

## Configuration

The pipeline is highly configurable through environment variables or a config object.
