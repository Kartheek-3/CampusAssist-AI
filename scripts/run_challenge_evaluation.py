"""Evaluate the frozen retrieval configuration on the independent challenge set."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import HelpdeskAssistant
from src.config import AppConfig, load_config
from src.evaluation import (
    EvaluationQuery,
    QueryPrediction,
    compute_metrics_from_predictions,
    evaluate_strategy,
    load_evaluation_queries,
)


def _is_incorrect(query: EvaluationQuery, prediction: QueryPrediction) -> bool:
    if query.expected_decision == "confident":
        return prediction.predicted_decision != "confident" or not prediction.top1_hit
    return prediction.predicted_decision != query.expected_decision


def _likely_reason(
    query: EvaluationQuery,
    prediction: QueryPrediction,
    candidates: tuple,
    assistant: HelpdeskAssistant,
) -> str:
    if query.expected_decision == "unsupported":
        return (
            "unsupported false acceptance"
            if prediction.predicted_decision == "confident"
            else "unsupported query not rejected"
        )
    if query.expected_decision == "ambiguous":
        if prediction.predicted_decision == "unsupported":
            return "insufficient context; ambiguous query rejected"
        if prediction.predicted_decision == "confident":
            return "close FAQs / insufficient context; ambiguity not detected"
    if prediction.predicted_decision == "unsupported":
        if candidates:
            top = candidates[0]
            if top.faq.faq_id in query.expected_faq_ids:
                return "false rejection; expected FAQ retrieved below confidence threshold"
            if query.query_type == "spelling_abbrev":
                return "false rejection; spelling or abbreviation retrieval failure"
            if top.faq.category == query.expected_category:
                return "false rejection; close FAQ ranking"
            return "false rejection; retrieval confusion"
        return "false rejection; no usable retrieval candidate"
    if query.query_type == "spelling_abbrev":
        return "spelling failure"
    if len(candidates) > 1:
        first, second = candidates[:2]
        gap = first.score - second.score
        threshold = assistant.config.thresholds_by_strategy["hybrid"]
        if gap < threshold.min_margin and first.score < 0.85:
            return "close FAQs / threshold issue"
        if first.faq.category == query.expected_category:
            return "close FAQs"
        lexical = assistant.hybrid.lexical_weight * (first.lexical_score or 0.0)
        semantic = assistant.hybrid.semantic_weight * (first.semantic_score or 0.0)
        return "semantic confusion" if semantic >= lexical else "lexical confusion"
    return "insufficient context"


def _hybrid_error_rows(
    assistant: HelpdeskAssistant,
    queries: list[EvaluationQuery],
    predictions: list[QueryPrediction],
) -> list[dict]:
    query_by_id = {query.query_id: query for query in queries}
    rows = []
    for prediction in predictions:
        query = query_by_id[prediction.query_id]
        if not _is_incorrect(query, prediction):
            continue
        retrieval = assistant.hybrid.retrieve(query.query_text, top_k=assistant.config.top_k)
        candidates = retrieval.candidates
        top1_score = candidates[0].score if candidates else 0.0
        top2_score = candidates[1].score if len(candidates) > 1 else 0.0
        rows.append(
            {
                "query_id": query.query_id,
                "query": query.query_text,
                "expected_state": query.expected_decision,
                "expected_faq_ids": "|".join(query.expected_faq_ids),
                "expected_category": query.expected_category,
                "predicted_state": prediction.predicted_decision,
                "predicted_faq_id": prediction.predicted_faq_id,
                "top1_score": round(top1_score, 4),
                "top2_score": round(top2_score, 4),
                "margin": round(max(0.0, top1_score - top2_score), 4),
                "likely_reason": _likely_reason(query, prediction, candidates, assistant),
            }
        )
    return rows


def _breakdown(
    predictions: list[QueryPrediction],
    queries: list[EvaluationQuery],
) -> dict:
    return compute_metrics_from_predictions(predictions, queries)


def run_challenge_evaluation(
    config: AppConfig,
    assistant: HelpdeskAssistant,
    output_dir: Path | None = None,
) -> dict:
    """Run reporting-only evaluation; this module deliberately has no tuning or config-write path."""
    if not assistant.semantic or not assistant.semantic.is_available:
        raise RuntimeError("Semantic retrieval is unavailable; challenge results would not cover all three strategies.")

    challenge_path = config.project_root / "data" / "independent_challenge_queries.csv"
    queries = load_evaluation_queries(challenge_path)
    if len(queries) != 40:
        raise ValueError(f"Expected exactly 40 challenge queries, found {len(queries)}.")

    strategies = ("tfidf", "semantic", "hybrid")
    results: dict[str, dict] = {}
    predictions_by_strategy: dict[str, list[QueryPrediction]] = {}
    for strategy in strategies:
        predictions, metrics = evaluate_strategy(assistant, queries, strategy=strategy)
        predictions_by_strategy[strategy] = predictions
        results[strategy] = metrics

    answerable = [query for query in queries if query.expected_decision == "confident"]
    ambiguous = [query for query in queries if query.expected_decision == "ambiguous"]
    unsupported = [query for query in queries if query.expected_decision == "unsupported"]
    typo_abbrev = [query for query in queries if query.query_type == "spelling_abbrev"]
    breakdown_queries = {
        "answerable_including_typos": answerable,
        "ambiguous": ambiguous,
        "unsupported": unsupported,
        "typo_abbreviation_answerable_subset": typo_abbrev,
    }
    for strategy in strategies:
        by_id = {p.query_id: p for p in predictions_by_strategy[strategy]}
        results[strategy]["challenge_breakdown"] = {
            label: _breakdown(
                [by_id[q.query_id] for q in subset],
                subset,
            )
            for label, subset in breakdown_queries.items()
        }

    hybrid_errors = _hybrid_error_rows(
        assistant, queries, predictions_by_strategy["hybrid"]
    )
    destination = output_dir or (config.results_dir / "challenge")
    destination.mkdir(parents=True, exist_ok=True)

    payload = {
        "evaluation_role": "independent challenge set; reporting only",
        "selected_model_source": "development (frozen before challenge evaluation)",
        "frozen_default_strategy": config.default_strategy,
        "frozen_configuration": {
            "semantic_model": config.semantic_model_name,
            "hybrid_lexical_weight": config.hybrid_lexical_weight,
            "hybrid_semantic_weight": config.hybrid_semantic_weight,
            "thresholds_by_strategy": {
                key: asdict(value) for key, value in config.thresholds_by_strategy.items()
            },
        },
        "dataset": {
            "path": str(challenge_path),
            "total_queries": len(queries),
            "answerable_including_typos": len(answerable),
            "ambiguous": len(ambiguous),
            "unsupported": len(unsupported),
            "typo_abbreviation_answerable_subset": len(typo_abbrev),
        },
        "models": results,
        "hybrid_error_count": len(hybrid_errors),
    }
    (destination / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    prediction_path = destination / "predictions_all_models.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = ["strategy", *asdict(next(iter(predictions_by_strategy.values()))[0]).keys()]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for strategy, predictions in predictions_by_strategy.items():
            for prediction in predictions:
                writer.writerow({"strategy": strategy, **asdict(prediction)})

    error_path = destination / "hybrid_error_analysis.csv"
    error_fields = [
        "query_id", "query", "expected_state", "expected_faq_ids", "expected_category",
        "predicted_state", "predicted_faq_id", "top1_score", "top2_score", "margin", "likely_reason",
    ]
    with error_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=error_fields)
        writer.writeheader()
        writer.writerows(hybrid_errors)

    return payload


def main() -> int:
    config = load_config()
    assistant = HelpdeskAssistant(config=config, enable_semantic=True)
    payload = run_challenge_evaluation(config, assistant)
    print(f"Frozen default: {payload['frozen_default_strategy']} (selected on development data)")
    print(f"Saved challenge-only outputs to {config.results_dir / 'challenge'}")
    for strategy, metrics in payload["models"].items():
        retrieval = metrics["retrieval"]
        confidence = metrics["confidence_and_fallback"]
        print(
            f"[{strategy}] Top1={retrieval['top1_accuracy']:.3f} | "
            f"Top3={retrieval['top3_accuracy']:.3f} | MRR={retrieval['mrr']:.3f} | "
            f"Decision={confidence['decision_accuracy']:.3f} | "
            f"UnsupportedRejection={confidence['unsupported_rejection_rate']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
