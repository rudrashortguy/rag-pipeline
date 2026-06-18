# Architecture

## Overview

rag-pipeline follows a modular architecture with four main stages:

```mermaid
flowchart LR
    A[Documents] --> B[Ingestion]
    B --> C[Text Splitter]
    C --> D[Embedding]
    C --> E[BM25 Index]
    D --> F[Vector Store]
    F --> G[Hybrid Retriever]
    E --> G
    G --> H[Re-ranker]
    H --> I[LLM Generator]
    I --> J[Response]
```

## Pipeline Stages

### 1. Ingestion Layer

Handles document parsing across multiple formats:

- **PDFIngestor** - Extracts text from PDF files using pypdf
- **HTMLIngestor** - Parses HTML documents with BeautifulSoup
- **MarkdownIngestor** - Processes Markdown with heading-aware splitting
- **CodeIngestor** - Handles code files with language detection

### 2. Processing Layer

The `TextSplitter` implements four chunking strategies:

- **Character** - Fixed-size character windows with overlap
- **Recursive** - Recursive splitting on natural boundaries
- **Semantic** - Paragraph-aware splitting preserving meaning
- **Token-Aware** - Approximate token-count-based splitting

### 3. Retrieval Layer

Three retrieval strategies:

- **VectorRetriever** - Dense retrieval using cosine similarity
- **BM25Retriever** - Sparse retrieval with BM25 scoring
- **HybridRetriever** - Weighted fusion of dense and sparse results

### 4. Generation Layer

- **LLMGenerator** - OpenAI-compatible chat completions
- **StreamingHandler** - SSE-based streaming responses
- **CrossEncoderReranker** - Precision re-ranking of results

## Key Design Decisions

1. **Async everywhere** - Full async/await for concurrent processing
2. **Plugin architecture** - Easy to add new ingestors or retrievers
3. **OpenAI compatibility** - Drop-in replacement for OpenAI API
4. **Configuration-driven** - All settings via Pydantic config
