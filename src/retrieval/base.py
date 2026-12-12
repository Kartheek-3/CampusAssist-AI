"""Shared data structures and helper utilities for retrieval engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from src.knowledge_base import FAQEntry


@dataclass(frozen=True)
class RetrievalCandidate:
    """Single deduplicated FAQ match returned by a retrieval engine."""

    faq: FAQEntry
    score: float
    matched_variant: str
    lexical_score: float | None = None
    semantic_score: float | None = None


@dataclass(frozen=True)
class RetrievalResponse:
    """Full retrieval output including timing, availability, and diagnostics."""

    method: str
    candidates: tuple[RetrievalCandidate, ...]
    query_lexical: str
    query_semantic: str
    retrieval_time_ms: float
    semantic_available: bool = True
    fallback_reason: str | None = None
    metadata: dict[str, str | float | bool] = field(default_factory=dict)


class BaseRetriever(Protocol):
    """Protocol implemented by all retrieval strategies."""

    name: str

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResponse:
        """Retrieve top_k distinct FAQ candidates for the given user query."""
        ...
