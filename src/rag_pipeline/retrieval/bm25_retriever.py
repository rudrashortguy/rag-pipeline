from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from rag_pipeline.ingestion.text_splitter import Chunk
from rag_pipeline.retrieval.base import BaseRetriever, RetrievedDocument


class BM25Retriever(BaseRetriever):
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._chunks: List[Chunk] = []
        self._doc_freqs: List[Dict[str, int]] = []
        self._idf: Dict[str, float] = {}
        self._avg_doc_length: float = 0.0
        self._doc_lengths: List[int] = []

    async def index(self, chunks: List[Chunk]) -> None:
        self._chunks = chunks

        if not chunks:
            return

        self._doc_freqs = []
        self._doc_lengths = []

        for chunk in chunks:
            tokens = self._tokenize(chunk.content)
            freq: Dict[str, int] = {}
            for token in tokens:
                freq[token] = freq.get(token, 0) + 1
            self._doc_freqs.append(freq)
            self._doc_lengths.append(len(tokens))

        self._avg_doc_length = sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0

        doc_count = len(self._chunks)
        term_doc_counts: Dict[str, int] = {}
        for freq in self._doc_freqs:
            for term in freq:
                term_doc_counts[term] = term_doc_counts.get(term, 0) + 1

        self._idf = {}
        for term, df in term_doc_counts.items():
            self._idf[term] = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[RetrievedDocument]:
        if not self._chunks or not self._doc_freqs:
            return []

        query_tokens = self._tokenize(query)

        scores: List[float] = []
        for i, freq in enumerate(self._doc_freqs):
            score = 0.0
            doc_length = self._doc_lengths[i]

            for term in query_tokens:
                if term not in self._idf:
                    continue
                tf = freq.get(term, 0)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / self._avg_doc_length)
                score += self._idf[term] * (numerator / denominator)

            scores.append(score)

        scored_indices = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )

        results: List[RetrievedDocument] = []
        for idx, score in scored_indices:
            if score <= 0.0:
                continue

            chunk = self._chunks[idx]

            if metadata_filter:
                if not self._matches_filter(chunk.metadata, metadata_filter):
                    continue

            results.append(
                RetrievedDocument(
                    content=chunk.content,
                    metadata=dict(chunk.metadata),
                    score=score,
                    source=chunk.metadata.get("source"),
                    chunk_id=chunk.chunk_id,
                )
            )

            if len(results) >= top_k:
                break

        return results

    async def clear(self) -> None:
        self._chunks = []
        self._doc_freqs = []
        self._idf = {}
        self._avg_doc_length = 0.0
        self._doc_lengths = []

    def _tokenize(self, text: str) -> List[str]:
        import re
        tokens = re.findall(r"\b\w+\b", text.lower())
        return [t for t in tokens if len(t) > 1]

    def _matches_filter(self, metadata: Dict[str, Any], metadata_filter: Dict[str, Any]) -> bool:
        for key, value in metadata_filter.items():
            if key not in metadata:
                return False
            if isinstance(value, (list, tuple)):
                if metadata[key] not in value:
                    return False
            elif metadata[key] != value:
                return False
        return True
