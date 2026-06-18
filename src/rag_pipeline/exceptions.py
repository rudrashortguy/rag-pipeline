class RAGPipelineError(Exception):
    """Base exception for all RAG pipeline errors."""


class IngestionError(RAGPipelineError):
    """Raised when document ingestion fails."""


class UnsupportedFormatError(IngestionError):
    """Raised when a document format is not supported."""


class EmbeddingError(RAGPipelineError):
    """Raised when embedding generation fails."""


class RetrievalError(RAGPipelineError):
    """Raised when document retrieval fails."""


class GenerationError(RAGPipelineError):
    """Raised when response generation fails."""


class ConfigurationError(RAGPipelineError):
    """Raised when pipeline configuration is invalid."""


class ModelNotLoadedError(RAGPipelineError):
    """Raised when a required model is not loaded."""


class DocumentNotFoundError(RAGPipelineError):
    """Raised when a requested document is not found in the index."""


class MetadataFilterError(RAGPipelineError):
    """Raised when metadata filtering is configured incorrectly."""


class APIError(RAGPipelineError):
    """Raised when the API encounters an error."""
