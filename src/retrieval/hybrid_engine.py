"""Model C: Hybrid lexical + semantic retrieval engine with explicit fallback reporting."""

from __future__ import annotations

import time

from src.config import AppConfig
from src.retrieval.base import RetrievalCandidate, RetrievalResponse
from src.retrieval.semantic_engine import SemanticModelUnavailableError, SemanticRetriever
from src.retrieval.tfidf_engine import TfidfRetriever


class HybridRetriever:
    """Combines TF-IDF lexical similarity and Sentence Transformer semantic similarity.

    Score fusion:
        hybrid_score = w_lex * norm(lexical_score) + w_sem * norm(semantic_score)

    Where cosine similarities from L2-normalized vectors are already bounded in [0, 1]
    (clipped identity normalization) or optionally min-max scaled across candidates.
    If the semantic model is unavailable, HybridRetriever explicitly falls back to
    TF-IDF-only mode and marks `semantic_available = False` + `fallback_reason` so the
    caller/UI never silently misrepresents TF-IDF results as semantic/hybrid.
    """

    name = "hybrid"

    def __init__(
        self,
        tfidf_retriever: TfidfRetriever,
        semantic_retriever: SemanticRetriever | None,
        config: AppConfig,
        lexical_weight: float | None = None,
        semantic_weight: float | None = None,
    ) -> None:
        self.tfidf = tfidf_retriever
        self.semantic = semantic_retriever
        self.config = config
        self.lexical_weight = (
            float(lexical_weight) if lexical_weight is not None else config.hybrid_lexical_weight
        )
        self.semantic_weight = (
            float(semantic_weight) if semantic_weight is not None else config.hybrid_semantic_weight
        )

    @property
    def semantic_available(self) -> bool:
        """Return True iff the underlying semantic retriever is loaded and ready."""
        return bool(self.semantic is not None and self.semantic.is_available)

    def _normalize_scores(self, scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        if self.config.hybrid_normalization == "minmax":
            vals = list(scores.values())
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-9:
                return {k: min(max(v, 0.0), 1.0) for k, v in scores.items()}
            return {k: (v - lo) / (hi - lo) for k, v in scores.items()}
        # Default: clipped_identity preserves absolute cosine scale for threshold comparability
        return {k: min(max(v, 0.0), 1.0) for k, v in scores.items()}

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResponse:
        """Retrieve top-k distinct FAQs by fusing lexical and semantic similarities."""
        k = top_k or self.config.top_k
        start = time.perf_counter()

        lex_map, q_lex, q_sem, _ = self.tfidf.score_all_faqs(query)

        if not self.semantic_available or self.semantic is None:
            reason = (
                self.semantic.load_error
                if self.semantic is not None and self.semantic.load_error
                else "Semantic model not loaded"
            )
            ranked = sorted(lex_map.values(), key=lambda c: c.score, reverse=True)[:k]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RetrievalResponse(
                method="tfidf_fallback",
                candidates=tuple(ranked),
                query_lexical=q_lex,
                query_semantic=q_sem,
                retrieval_time_ms=elapsed_ms,
                semantic_available=False,
                fallback_reason=f"Semantic retrieval unavailable ({reason}); running in explicit TF-IDF-only mode.",
            )

        try:
            sem_map, _, _, _ = self.semantic.score_all_faqs(query)
        except SemanticModelUnavailableError as exc:
            ranked = sorted(lex_map.values(), key=lambda c: c.score, reverse=True)[:k]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RetrievalResponse(
                method="tfidf_fallback",
                candidates=tuple(ranked),
                query_lexical=q_lex,
                query_semantic=q_sem,
                retrieval_time_ms=elapsed_ms,
                semantic_available=False,
                fallback_reason=f"Semantic retrieval unavailable ({exc}); running in explicit TF-IDF-only mode.",
            )

        lex_norm = self._normalize_scores({fid: cand.score for fid, cand in lex_map.items()})
        sem_norm = self._normalize_scores({fid: cand.score for fid, cand in sem_map.items()})

        all_ids = set(lex_map.keys()) | set(sem_map.keys())
        fused: list[RetrievalCandidate] = []
        for fid in all_ids:
            l_cand = lex_map.get(fid)
            s_cand = sem_map.get(fid)
            l_val = lex_norm.get(fid, 0.0)
            s_val = sem_norm.get(fid, 0.0)
            score = self.lexical_weight * l_val + self.semantic_weight * s_val

            faq = (s_cand or l_cand).faq  # type: ignore[union-attr]
            # Pick matched variant from whichever signal contributed higher weighted score
            if s_cand is not None and (
                l_cand is None or self.semantic_weight * s_val >= self.lexical_weight * l_val
            ):
                matched_variant = s_cand.matched_variant
            else:
                matched_variant = l_cand.matched_variant  # type: ignore[union-attr]

            fused.append(
                RetrievalCandidate(
                    faq=faq,
                    score=float(score),
                    matched_variant=matched_variant,
                    lexical_score=float(l_cand.score) if l_cand else 0.0,
                    semantic_score=float(s_cand.score) if s_cand else 0.0,
                )
            )

        fused.sort(key=lambda c: c.score, reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResponse(
            method=self.name,
            candidates=tuple(fused[:k]),
            query_lexical=q_lex,
            query_semantic=q_sem,
            retrieval_time_ms=elapsed_ms,
            semantic_available=True,
            metadata={
                "lexical_weight": self.lexical_weight,
                "semantic_weight": self.semantic_weight,
            },
        )
