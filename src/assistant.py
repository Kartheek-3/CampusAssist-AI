"""End-to-end CampusAssist AI Helpdesk Assistant orchestrator."""

from __future__ import annotations

import html
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import AppConfig, load_config
from src.confidence import ConfidenceDecisionLayer, validate_user_input
from src.knowledge_base import KnowledgeBase
from src.preprocessing import PreprocessedText, TextPreprocessor
from src.retrieval.base import RetrievalCandidate, RetrievalResponse
from src.retrieval.hybrid_engine import HybridRetriever
from src.retrieval.semantic_engine import SemanticModelUnavailableError, SemanticRetriever
from src.retrieval.tfidf_engine import TfidfRetriever
from src.spell_corrector import ControlledSpellCorrector


@dataclass(frozen=True)
class AssistantResponse:
    """Complete structured response returned by HelpdeskAssistant.answer()."""

    query: str
    decision: str  # "confident" | "ambiguous" | "unsupported" | "invalid"
    answer: str
    category: str | None
    score: float
    margin: float
    faq_id: str | None
    source_reference: str | None
    verification_status: str | None
    retrieval_method: str
    top_candidates: tuple[RetrievalCandidate, ...]
    semantic_available: bool
    fallback_reason: str | None
    response_time_ms: float
    preprocessing: PreprocessedText | None = None
    score_note: str = (
        "Matching score reflects cosine/hybrid similarity (0-1 scale), not a calibrated probability."
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def safe_answer_html(self) -> str:
        """Return HTML-escaped answer text safe for web rendering."""
        return html.escape(self.answer)


class HelpdeskAssistant:
    """Main orchestrator managing KB loading, preprocessing, retrieval, and confidence gating."""

    def __init__(
        self,
        config: AppConfig | None = None,
        kb: KnowledgeBase | None = None,
        enable_semantic: bool = True,
        semantic_model_override: Any | None = None,
    ) -> None:
        self.config = config or load_config()
        self.enable_semantic = enable_semantic
        self._semantic_model_override = semantic_model_override
        self.cold_start_ms: float = 0.0

        self.kb: KnowledgeBase
        self.spell_corrector: ControlledSpellCorrector
        self.preprocessor: TextPreprocessor
        self.tfidf: TfidfRetriever
        self.semantic: SemanticRetriever | None = None
        self.hybrid: HybridRetriever
        self.confidence: ConfidenceDecisionLayer

        self._initialize_pipeline(kb=kb)

    def _initialize_pipeline(self, kb: KnowledgeBase | None = None) -> None:
        start = time.perf_counter()
        self.kb = kb if kb is not None else KnowledgeBase.load(self.config.knowledge_base_path, self.config)

        vocab = self.kb.build_controlled_vocabulary()
        self.spell_corrector = ControlledSpellCorrector(
            vocabulary=vocab,
            max_edit_distance=self.config.spell_max_edit_distance,
            min_token_length=self.config.spell_min_token_length,
            similarity_threshold=self.config.spell_similarity_threshold,
        )
        self.preprocessor = TextPreprocessor(
            config=self.config,
            spell_corrector=self.spell_corrector,
        )
        self.tfidf = TfidfRetriever(
            kb=self.kb,
            preprocessor=self.preprocessor,
            config=self.config,
        )

        if self.enable_semantic or self._semantic_model_override is not None:
            self.semantic = SemanticRetriever(
                kb=self.kb,
                preprocessor=self.preprocessor,
                config=self.config,
                model_override=self._semantic_model_override,
                auto_load=True,
            )
        else:
            self.semantic = SemanticRetriever(
                kb=self.kb,
                preprocessor=self.preprocessor,
                config=self.config,
                auto_load=False,
            )
            self.semantic.load_error = "Semantic retrieval disabled by configuration"

        self.hybrid = HybridRetriever(
            tfidf_retriever=self.tfidf,
            semantic_retriever=self.semantic,
            config=self.config,
        )
        self.confidence = ConfidenceDecisionLayer(self.config)
        self.cold_start_ms = (time.perf_counter() - start) * 1000.0

    def reload_knowledge_base(self, kb_path: Path | str | None = None) -> KnowledgeBase:
        """Reload KB from disk and rebuild all retrieval indices without restarting."""
        target = Path(kb_path) if kb_path else (self.kb.source_path or self.config.knowledge_base_path)
        new_kb = KnowledgeBase.load(target, self.config)
        self._initialize_pipeline(kb=new_kb)
        return self.kb

    def rebuild_indices(self) -> None:
        """Rebuild spell corrector vocabulary and retrieval indices from current in-memory KB."""
        self._initialize_pipeline(kb=self.kb)

    def answer(
        self,
        query: str | None,
        strategy: str | None = None,
        top_k: int | None = None,
    ) -> AssistantResponse:
        """Process a user query end-to-end and return a structured AssistantResponse."""
        total_start = time.perf_counter()
        chosen_strategy = (strategy or self.config.default_strategy).lower()
        k = top_k or self.config.top_k

        check = validate_user_input(query, self.config)
        if not check.is_valid:
            elapsed = (time.perf_counter() - total_start) * 1000.0
            return AssistantResponse(
                query=query or "",
                decision="invalid",
                answer=check.error_message or self.config.invalid_input_messages["empty"],
                category=None,
                score=0.0,
                margin=0.0,
                faq_id=None,
                source_reference=None,
                verification_status=None,
                retrieval_method=chosen_strategy,
                top_candidates=(),
                semantic_available=self.hybrid.semantic_available,
                fallback_reason=None,
                response_time_ms=elapsed,
                metadata={"error_code": check.error_code},
            )

        prep = self.preprocessor.preprocess(check.sanitized_text)

        if check.is_prompt_injection:
            empty_ret = RetrievalResponse(
                method=chosen_strategy,
                candidates=(),
                query_lexical=prep.lexical_text,
                query_semantic=prep.semantic_text,
                retrieval_time_ms=0.0,
                semantic_available=self.hybrid.semantic_available,
            )
            decision = self.confidence.evaluate(empty_ret, is_prompt_injection=True)
            elapsed = (time.perf_counter() - total_start) * 1000.0
            return AssistantResponse(
                query=check.sanitized_text,
                decision=decision.decision,
                answer=decision.message,
                category=None,
                score=0.0,
                margin=0.0,
                faq_id=None,
                source_reference=None,
                verification_status=None,
                retrieval_method=chosen_strategy,
                top_candidates=(),
                semantic_available=self.hybrid.semantic_available,
                fallback_reason="Blocked potential prompt/instruction override attempt.",
                response_time_ms=elapsed,
                preprocessing=prep,
            )

        if chosen_strategy == "tfidf":
            retrieval = self.tfidf.retrieve(check.sanitized_text, top_k=k)
        elif chosen_strategy == "semantic":
            if self.semantic is not None and self.semantic.is_available:
                retrieval = self.semantic.retrieve(check.sanitized_text, top_k=k)
            else:
                reason = (
                    self.semantic.load_error
                    if self.semantic and self.semantic.load_error
                    else "Semantic model unavailable"
                )
                # Explicitly surface semantic unavailability while falling back safely
                lex_resp = self.tfidf.retrieve(check.sanitized_text, top_k=k)
                retrieval = RetrievalResponse(
                    method="tfidf_fallback",
                    candidates=lex_resp.candidates,
                    query_lexical=lex_resp.query_lexical,
                    query_semantic=lex_resp.query_semantic,
                    retrieval_time_ms=lex_resp.retrieval_time_ms,
                    semantic_available=False,
                    fallback_reason=f"Requested semantic retrieval unavailable ({reason}); using explicit TF-IDF-only mode.",
                )
        elif chosen_strategy == "hybrid":
            retrieval = self.hybrid.retrieve(check.sanitized_text, top_k=k)
        else:
            raise ValueError(f"Unsupported retrieval strategy: '{chosen_strategy}'")

        decision = self.confidence.evaluate(retrieval, is_prompt_injection=False)
        elapsed = (time.perf_counter() - total_start) * 1000.0

        best = decision.best_candidate
        if decision.decision == "confident" and best is not None:
            return AssistantResponse(
                query=check.sanitized_text,
                decision="confident",
                answer=decision.message,
                category=best.faq.category,
                score=round(decision.top_score, 4),
                margin=round(decision.margin, 4),
                faq_id=best.faq.faq_id,
                source_reference=best.faq.source_reference,
                verification_status=best.faq.verification_status,
                retrieval_method=retrieval.method,
                top_candidates=decision.clarification_candidates,
                semantic_available=retrieval.semantic_available,
                fallback_reason=retrieval.fallback_reason,
                response_time_ms=round(elapsed, 2),
                preprocessing=prep,
            )

        if decision.decision == "ambiguous":
            top_cat = (
                decision.clarification_candidates[0].faq.category
                if decision.clarification_candidates
                else None
            )
            return AssistantResponse(
                query=check.sanitized_text,
                decision="ambiguous",
                answer=decision.message,
                category=top_cat,
                score=round(decision.top_score, 4),
                margin=round(decision.margin, 4),
                faq_id=None,
                source_reference=None,
                verification_status=None,
                retrieval_method=retrieval.method,
                top_candidates=decision.clarification_candidates,
                semantic_available=retrieval.semantic_available,
                fallback_reason=retrieval.fallback_reason,
                response_time_ms=round(elapsed, 2),
                preprocessing=prep,
            )

        # Unsupported / out-of-domain: never display irrelevant FAQ suggestions
        return AssistantResponse(
            query=check.sanitized_text,
            decision="unsupported",
            answer=decision.message,
            category=None,
            score=round(decision.top_score, 4),
            margin=round(decision.margin, 4),
            faq_id=None,
            source_reference=None,
            verification_status=None,
            retrieval_method=retrieval.method,
            top_candidates=(),
            semantic_available=retrieval.semantic_available,
            fallback_reason=retrieval.fallback_reason,
            response_time_ms=round(elapsed, 2),
            preprocessing=prep,
        )
