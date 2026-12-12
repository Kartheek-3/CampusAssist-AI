"""Model B: Pretrained Sentence Transformer semantic retrieval with cache invalidation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import AppConfig
from src.knowledge_base import FAQEntry, KnowledgeBase
from src.preprocessing import TextPreprocessor
from src.retrieval.base import RetrievalCandidate, RetrievalResponse


@dataclass(frozen=True)
class _SemanticVariant:
    faq: FAQEntry
    raw_variant: str
    semantic_text: str


class SemanticModelUnavailableError(RuntimeError):
    """Raised when the semantic embedding model cannot be loaded or queried."""


class SemanticRetriever:
    """Dense semantic retrieval using Sentence Transformers and cosine similarity.

    Caches encoded KB embeddings on disk under `config.cache_dir` keyed by:
    - KB content SHA-256 hash
    - Preprocessing & model configuration signature
    - Semantic model name

    If the model fails to load (e.g., offline environment with no cached weights),
    availability is explicitly surfaced (`is_available = False`, `load_error = ...`).
    """

    name = "semantic"

    def __init__(
        self,
        kb: KnowledgeBase,
        preprocessor: TextPreprocessor,
        config: AppConfig,
        model_override: Any | None = None,
        auto_load: bool = True,
    ) -> None:
        self.kb = kb
        self.preprocessor = preprocessor
        self.config = config
        self._model_override = model_override
        self._model: Any | None = model_override
        self.is_available: bool = False
        self.load_error: str | None = None
        self.cache_hit: bool = False
        self.model_load_time_ms: float = 0.0
        self.embedding_time_ms: float = 0.0

        self.variants: list[_SemanticVariant] = []
        self.embeddings: np.ndarray | None = None

        if auto_load:
            self.initialize()

    def _cache_key(self) -> str:
        raw = f"{self.kb.content_hash()}|{self.config.preprocessing_signature()}|{self.config.semantic_model_name}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _cache_paths(self) -> tuple[Path, Path]:
        key = self._cache_key()
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        return (
            self.config.cache_dir / f"kb_embeddings_{key}.npy",
            self.config.cache_dir / f"kb_embeddings_{key}.meta.json",
        )

    def _prepare_variants(self) -> list[_SemanticVariant]:
        variants: list[_SemanticVariant] = []
        for entry in self.kb.entries:
            for raw_var in entry.all_question_variants():
                prep = self.preprocessor.preprocess(raw_var)
                sem_text = prep.semantic_text or raw_var
                variants.append(
                    _SemanticVariant(faq=entry, raw_variant=raw_var, semantic_text=sem_text)
                )
        return variants

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        start = time.perf_counter()
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(
                    self.config.semantic_model_name,
                    device=self.config.semantic_device,
                    local_files_only=True,
                )
            except Exception:
                self._model = SentenceTransformer(
                    self.config.semantic_model_name,
                    device=self.config.semantic_device,
                )
            self.model_load_time_ms = (time.perf_counter() - start) * 1000.0
            return self._model
        except Exception as exc:
            self.model_load_time_ms = (time.perf_counter() - start) * 1000.0
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.is_available = False
            raise SemanticModelUnavailableError(
                f"Semantic model '{self.config.semantic_model_name}' unavailable: {self.load_error}"
            ) from exc

    def initialize(self) -> bool:
        """Load model and build/load cached KB embeddings. Returns True if available."""
        self.variants = self._prepare_variants()
        try:
            model = self._load_model()
        except SemanticModelUnavailableError:
            return False

        emb_path, meta_path = self._cache_paths()
        expected_texts = [v.semantic_text for v in self.variants]

        if emb_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("kb_hash") == self.kb.content_hash()
                    and meta.get("prep_sig") == self.config.preprocessing_signature()
                    and meta.get("model_name") == self.config.semantic_model_name
                    and meta.get("num_variants") == len(expected_texts)
                ):
                    loaded = np.load(emb_path)
                    if loaded.shape[0] == len(expected_texts):
                        self.embeddings = loaded.astype(np.float32, copy=False)
                        self.cache_hit = True
                        self.embedding_time_ms = 0.0
                        self.is_available = True
                        self.load_error = None
                        return True
            except Exception:
                # Corrupt or stale cache falls through to clean recomputation
                pass

        start = time.perf_counter()
        encoded = model.encode(
            expected_texts,
            batch_size=self.config.semantic_batch_size,
            normalize_embeddings=self.config.semantic_normalize_embeddings,
            show_progress_bar=False,
        )
        arr = np.asarray(encoded, dtype=np.float32)
        if not self.config.semantic_normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            arr = arr / norms
        self.embeddings = arr
        self.embedding_time_ms = (time.perf_counter() - start) * 1000.0
        self.cache_hit = False

        # Persist validated cache atomically
        np.save(emb_path, arr)
        meta_payload = {
            "kb_hash": self.kb.content_hash(),
            "prep_sig": self.config.preprocessing_signature(),
            "model_name": self.config.semantic_model_name,
            "num_variants": len(expected_texts),
            "embedding_dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        self.is_available = True
        self.load_error = None
        return True

    def rebuild(self, kb: KnowledgeBase | None = None) -> bool:
        """Rebuild embeddings after KB changes."""
        if kb is not None:
            self.kb = kb
        self.cache_hit = False
        return self.initialize()

    def score_all_faqs(self, query: str) -> tuple[dict[str, RetrievalCandidate], str, str, float]:
        """Compute max cosine similarity per distinct FAQ ID."""
        if not self.is_available or self.embeddings is None or self._model is None:
            raise SemanticModelUnavailableError(
                self.load_error or "Semantic retriever is not initialized"
            )

        start = time.perf_counter()
        prep = self.preprocessor.preprocess(query)
        q_sem = prep.semantic_text or query

        q_emb = self._model.encode(
            [q_sem],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_emb, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        sims = np.dot(self.embeddings, q_vec)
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
                    semantic_score=score,
                )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return best_by_faq, prep.lexical_text, prep.semantic_text, elapsed_ms

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResponse:
        """Return top-k distinct FAQ candidates ranked by semantic cosine similarity."""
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
            metadata={
                "cache_hit": self.cache_hit,
                "model_load_ms": round(self.model_load_time_ms, 2),
                "embedding_build_ms": round(self.embedding_time_ms, 2),
            },
        )
