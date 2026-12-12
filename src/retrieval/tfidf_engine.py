"""Model A: Lexical TF-IDF + cosine similarity retrieval engine."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import AppConfig
from src.knowledge_base import FAQEntry, KnowledgeBase
from src.preprocessing import TextPreprocessor
from src.retrieval.base import RetrievalCandidate, RetrievalResponse


@dataclass(frozen=True)
class _IndexedVariant:
    faq: FAQEntry
    raw_variant: str
    lexical_text: str


class TfidfRetriever:
    """Lexical baseline using dual word (1-2) and character (3-5) TF-IDF vectorizers.

    Fitted exclusively on the active knowledge base question variants.
    """

    name = "tfidf"

    def __init__(
        self,
        kb: KnowledgeBase,
        preprocessor: TextPreprocessor,
        config: AppConfig,
    ) -> None:
        self.kb = kb
        self.preprocessor = preprocessor
        self.config = config
        self.variants: list[_IndexedVariant] = []
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.build_time_ms: float = 0.0
        self.build_index()

    def build_index(self) -> None:
        """Fit word and character TF-IDF vectorizers solely on KB variants."""
        start = time.perf_counter()
        self.variants = []
        corpus: list[str] = []

        for entry in self.kb.entries:
            for variant in entry.all_question_variants():
                prep = self.preprocessor.preprocess(variant)
                text = prep.lexical_text or prep.semantic_text or variant.lower()
                self.variants.append(
                    _IndexedVariant(faq=entry, raw_variant=variant, lexical_text=text)
                )
                corpus.append(text)

        self.word_vectorizer = TfidfVectorizer(
            ngram_range=self.config.tfidf_word_ngram_range,
            sublinear_tf=self.config.tfidf_sublinear_tf,
            max_features=self.config.tfidf_max_features_word,
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.config.tfidf_char_ngram_range,
            sublinear_tf=self.config.tfidf_sublinear_tf,
            max_features=self.config.tfidf_max_features_char,
            lowercase=False,
        )

        word_mat = self.word_vectorizer.fit_transform(corpus)
        char_mat = self.char_vectorizer.fit_transform(corpus)

        # Weight word and character sub-matrices directly before row-wise cosine similarity
        w_wt = float(np.sqrt(max(self.config.tfidf_word_weight, 0.0)))
        c_wt = float(np.sqrt(max(self.config.tfidf_char_weight, 0.0)))
        self.matrix = hstack([word_mat * w_wt, char_mat * c_wt]).tocsr()
        self.build_time_ms = (time.perf_counter() - start) * 1000.0

    def score_all_faqs(self, query: str) -> tuple[dict[str, RetrievalCandidate], str, str, float]:
        """Compute max cosine similarity per distinct FAQ ID."""
        if self.word_vectorizer is None or self.char_vectorizer is None or self.matrix is None:
            raise RuntimeError("TF-IDF index has not been built")

        start = time.perf_counter()
        prep = self.preprocessor.preprocess(query)
        q_lex = prep.lexical_text or prep.semantic_text or query.lower()

        q_word = self.word_vectorizer.transform([q_lex])
        q_char = self.char_vectorizer.transform([q_lex])
        w_wt = float(np.sqrt(max(self.config.tfidf_word_weight, 0.0)))
        c_wt = float(np.sqrt(max(self.config.tfidf_char_weight, 0.0)))
        q_vec = hstack([q_word * w_wt, q_char * c_wt])

        sims = cosine_similarity(q_vec, self.matrix).ravel()
        sims = np.clip(sims, 0.0, 1.0)

        best_by_faq: dict[str, RetrievalCandidate] = {}
        for idx, sim in enumerate(sims):
            variant = self.variants[idx]
            faq_id = variant.faq.faq_id
            score = float(sim)
            existing = best_by_faq.get(faq_id)
            if existing is None or score > existing.score:
                best_by_faq[faq_id] = RetrievalCandidate(
                    faq=variant.faq,
                    score=score,
                    matched_variant=variant.raw_variant,
                    lexical_score=score,
                )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return best_by_faq, prep.lexical_text, prep.semantic_text, elapsed_ms

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResponse:
        """Return top-k distinct FAQ candidates ranked by TF-IDF cosine similarity."""
        k = top_k or self.config.top_k
        best_by_faq, q_lex, q_sem, elapsed_ms = self.score_all_faqs(query)
        ranked = sorted(best_by_faq.values(), key=lambda c: c.score, reverse=True)[:k]
        return RetrievalResponse(
            method=self.name,
            candidates=tuple(ranked),
            query_lexical=q_lex,
            query_semantic=q_sem,
            retrieval_time_ms=elapsed_ms,
            semantic_available=True,
            metadata={"index_build_ms": round(self.build_time_ms, 2)},
        )
