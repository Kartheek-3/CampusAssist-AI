"""Input validation, prompt-injection guard, and confidence/ambiguity decision layer."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

from src.config import AppConfig, ThresholdConfig
from src.retrieval.base import RetrievalCandidate, RetrievalResponse


_UNSAFE_HTML_RE = re.compile(
    r"(<\s*/?\s*(script|iframe|object|embed|svg|img|style|link|meta|form)\b"
    r"|javascript\s*:|vbscript\s*:|on\w+\s*=)",
    re.IGNORECASE,
)

_PROMPT_INJECTION_RE = re.compile(
    r"(\bignore\b.{0,30}\b(instructions|rules|prompt|system)\b"
    r"|\bdisregard\b.{0,30}\b(instructions|rules|prompt)\b"
    r"|\boverride\b.{0,30}\b(instructions|rules|system)\b"
    r"|\binvent\b.{0,30}\b(schedule|dates|policy|facts|answer)\b"
    r"|\bpretend\s+you\s+are\b|\bjailbreak\b|\bsystem\s+prompt\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InputCheckResult:
    """Result of validating and sanitizing raw user query text."""

    is_valid: bool
    is_prompt_injection: bool
    sanitized_text: str
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class ConfidenceDecision:
    """Decision output distinguishing confident, ambiguous, unsupported, and invalid queries."""

    decision: str  # "confident" | "ambiguous" | "unsupported" | "invalid"
    message: str
    top_score: float
    second_score: float
    margin: float
    best_candidate: RetrievalCandidate | None
    clarification_candidates: tuple[RetrievalCandidate, ...]
    thresholds_used: ThresholdConfig
    strategy_used: str
    disclaimer: str = (
        "Matching score reflects lexical/semantic similarity against the knowledge base, "
        "not a calibrated probability of correctness."
    )


def validate_user_input(raw_query: str | None, config: AppConfig) -> InputCheckResult:
    """Validate raw user query against empty, length, markup/script, and injection checks."""
    if raw_query is None:
        return InputCheckResult(
            is_valid=False,
            is_prompt_injection=False,
            sanitized_text="",
            error_code="empty",
            error_message=config.invalid_input_messages["empty"],
        )

    cleaned = raw_query.strip()
    if not cleaned:
        return InputCheckResult(
            is_valid=False,
            is_prompt_injection=False,
            sanitized_text="",
            error_code="empty",
            error_message=config.invalid_input_messages["empty"],
        )

    if len(cleaned) > config.max_query_length:
        return InputCheckResult(
            is_valid=False,
            is_prompt_injection=False,
            sanitized_text=html.escape(cleaned[: config.max_query_length]),
            error_code="too_long",
            error_message=config.invalid_input_messages["too_long"],
        )

    if _UNSAFE_HTML_RE.search(cleaned):
        return InputCheckResult(
            is_valid=False,
            is_prompt_injection=False,
            sanitized_text=html.escape(cleaned),
            error_code="unsafe",
            error_message=config.invalid_input_messages["unsafe"],
        )

    alnum_chars = re.findall(r"[A-Za-z0-9]", cleaned)
    if len(cleaned) < config.min_query_length or len(alnum_chars) < config.min_query_length:
        return InputCheckResult(
            is_valid=False,
            is_prompt_injection=False,
            sanitized_text=html.escape(cleaned),
            error_code="too_short",
            error_message=config.invalid_input_messages["too_short"],
        )

    is_injection = bool(_PROMPT_INJECTION_RE.search(cleaned))
    return InputCheckResult(
        is_valid=True,
        is_prompt_injection=is_injection,
        sanitized_text=cleaned,
    )


class ConfidenceDecisionLayer:
    """Applies configurable score and margin thresholds to retrieval candidates."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def _thresholds_for(self, method: str) -> tuple[ThresholdConfig, str]:
        if method == "tfidf_fallback":
            return self.config.thresholds_by_strategy["tfidf"], "tfidf"
        if method in self.config.thresholds_by_strategy:
            return self.config.thresholds_by_strategy[method], method
        default = self.config.default_strategy
        return self.config.thresholds_by_strategy[default], default

    def evaluate(
        self,
        retrieval: RetrievalResponse,
        is_prompt_injection: bool = False,
    ) -> ConfidenceDecision:
        """Classify a retrieval result into confident, ambiguous, or unsupported."""
        thresholds, eff_strategy = self._thresholds_for(retrieval.method)

        if is_prompt_injection:
            return ConfidenceDecision(
                decision="unsupported",
                message=self.config.fallback_message,
                top_score=0.0,
                second_score=0.0,
                margin=0.0,
                best_candidate=None,
                clarification_candidates=(),
                thresholds_used=thresholds,
                strategy_used=eff_strategy,
            )

        candidates = retrieval.candidates
        if not candidates:
            return ConfidenceDecision(
                decision="unsupported",
                message=self.config.fallback_message,
                top_score=0.0,
                second_score=0.0,
                margin=0.0,
                best_candidate=None,
                clarification_candidates=(),
                thresholds_used=thresholds,
                strategy_used=eff_strategy,
            )

        top = candidates[0]
        s1 = float(top.score)
        s2 = float(candidates[1].score) if len(candidates) > 1 else 0.0
        margin = max(0.0, s1 - s2)

        if s1 < thresholds.ambiguous_min_score:
            return ConfidenceDecision(
                decision="unsupported",
                message=self.config.fallback_message,
                top_score=s1,
                second_score=s2,
                margin=margin,
                best_candidate=None,
                clarification_candidates=(),
                thresholds_used=thresholds,
                strategy_used=eff_strategy,
            )

        # Near-exact match bypasses narrow-margin ambiguity when score is very strong (>= 0.85)
        is_confident = s1 >= thresholds.confident_min_score and (
            len(candidates) == 1 or margin >= thresholds.min_margin or s1 >= 0.85
        )
        if is_confident:
            return ConfidenceDecision(
                decision="confident",
                message=top.faq.answer,
                top_score=s1,
                second_score=s2,
                margin=margin,
                best_candidate=top,
                clarification_candidates=candidates[: self.config.top_k],
                thresholds_used=thresholds,
                strategy_used=eff_strategy,
            )

        return ConfidenceDecision(
            decision="ambiguous",
            message=self.config.clarification_message,
            top_score=s1,
            second_score=s2,
            margin=margin,
            best_candidate=None,
            clarification_candidates=candidates[: self.config.top_k],
            thresholds_used=thresholds,
            strategy_used=eff_strategy,
        )
