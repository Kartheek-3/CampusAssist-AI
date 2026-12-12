"""Reproducible evaluation, dev-split tuning, and metric calculation for CampusAssist AI."""

from __future__ import annotations

import csv
import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.assistant import HelpdeskAssistant
from src.config import AppConfig, ThresholdConfig, load_config
from src.confidence import ConfidenceDecisionLayer, validate_user_input
from src.knowledge_base import KnowledgeBase


@dataclass(frozen=True)
class EvaluationQuery:
    """Single row from development_queries.csv or test_queries.csv."""

    query_id: str
    query_text: str
    query_type: str
    expected_decision: str
    expected_faq_ids: tuple[str, ...]
    expected_category: str
    split: str


@dataclass(frozen=True)
class QueryPrediction:
    """Detailed prediction record for error analysis and CSV export."""

    query_id: str
    query_text: str
    query_type: str
    expected_decision: str
    predicted_decision: str
    expected_faq_ids: str
    predicted_faq_id: str
    top3_faq_ids: str
    expected_category: str
    predicted_category: str
    score: float
    margin: float
    retrieval_method: str
    top1_hit: bool
    top3_hit: bool
    reciprocal_rank: float
    category_hit: bool
    decision_hit: bool
    latency_ms: float


def load_evaluation_queries(csv_path: Path | str) -> list[EvaluationQuery]:
    """Load and parse evaluation queries CSV."""
    path = Path(csv_path)
    rows: list[EvaluationQuery] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_ids = (row.get("expected_faq_ids") or "").strip()
            faq_ids = tuple(x.strip() for x in raw_ids.split("|") if x.strip())
            rows.append(
                EvaluationQuery(
                    query_id=row["query_id"].strip(),
                    query_text=row["query_text"].strip(),
                    query_type=row["query_type"].strip(),
                    expected_decision=row["expected_decision"].strip(),
                    expected_faq_ids=faq_ids,
                    expected_category=(row.get("expected_category") or "").strip(),
                    split=row["split"].strip(),
                )
            )
    return rows


def compute_metrics_from_predictions(
    predictions: list[QueryPrediction],
    queries: list[EvaluationQuery],
    cold_start_ms: float = 0.0,
    index_build_ms: float = 0.0,
    embedding_build_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute retrieval, confidence/fallback, latency, and breakdown metrics."""
    q_by_id = {q.query_id: q for q in queries}

    # Answerable queries: expected_decision == "confident" (denominator documented explicitly)
    answerable = [p for p in predictions if p.expected_decision == "confident"]
    ambiguous = [p for p in predictions if p.expected_decision == "ambiguous"]
    unsupported = [p for p in predictions if p.expected_decision == "unsupported"]
    # Queries that have expected_faq_ids (confident + ambiguous) for Top-3 overlap tracking
    with_expected_faqs = [p for p in predictions if q_by_id[p.query_id].expected_faq_ids]

    n_ans = len(answerable)
    top1_acc = sum(1 for p in answerable if p.top1_hit) / n_ans if n_ans else 0.0
    top3_acc = sum(1 for p in answerable if p.top3_hit) / n_ans if n_ans else 0.0
    mrr = sum(p.reciprocal_rank for p in answerable) / n_ans if n_ans else 0.0

    cat_queries = [p for p in answerable if p.expected_category]
    cat_acc = (
        sum(1 for p in cat_queries if p.category_hit) / len(cat_queries)
        if cat_queries
        else 0.0
    )

    # Confidence & fallback metrics
    ans_acceptance_rate = (
        sum(1 for p in answerable if p.predicted_decision == "confident") / n_ans
        if n_ans
        else 0.0
    )
    accepted_answerable = [p for p in answerable if p.predicted_decision == "confident"]
    incorrect_rate_among_accepted = (
        sum(1 for p in accepted_answerable if not p.top1_hit) / len(accepted_answerable)
        if accepted_answerable
        else 0.0
    )

    n_unsup = len(unsupported)
    tp_unsup = sum(1 for p in unsupported if p.predicted_decision == "unsupported")
    fp_unsup = sum(
        1 for p in predictions if p.expected_decision != "unsupported" and p.predicted_decision == "unsupported"
    )
    fn_unsup = n_unsup - tp_unsup

    unsup_rejection_rate = tp_unsup / n_unsup if n_unsup else 0.0
    # False acceptance rate: unsupported queries incorrectly accepted as confident
    unsup_false_acceptance = (
        sum(1 for p in unsupported if p.predicted_decision == "confident") / n_unsup
        if n_unsup
        else 0.0
    )
    unsup_precision = tp_unsup / (tp_unsup + fp_unsup) if (tp_unsup + fp_unsup) else 0.0
    unsup_recall = tp_unsup / (tp_unsup + fn_unsup) if (tp_unsup + fn_unsup) else 0.0
    unsup_f1 = (
        2 * unsup_precision * unsup_recall / (unsup_precision + unsup_recall)
        if (unsup_precision + unsup_recall)
        else 0.0
    )

    ambiguous_handled_rate = (
        sum(1 for p in ambiguous if p.predicted_decision == "ambiguous") / len(ambiguous)
        if ambiguous
        else 0.0
    )
    ambiguous_top3_overlap = (
        sum(1 for p in ambiguous if p.top3_hit) / len(ambiguous)
        if ambiguous
        else 0.0
    )

    decision_accuracy = (
        sum(1 for p in predictions if p.decision_hit) / len(predictions)
        if predictions
        else 0.0
    )

    latencies = [p.latency_ms for p in predictions]
    avg_lat = float(statistics.mean(latencies)) if latencies else 0.0
    med_lat = float(statistics.median(latencies)) if latencies else 0.0
    p95_lat = float(np.percentile(latencies, 95)) if len(latencies) >= 2 else med_lat

    # Category-wise breakdown (on answerable queries)
    cat_breakdown: dict[str, dict[str, Any]] = {}
    for cat in sorted({p.expected_category for p in cat_queries}):
        sub = [p for p in cat_queries if p.expected_category == cat]
        cat_breakdown[cat] = {
            "count": len(sub),
            "top1_accuracy": round(sum(1 for p in sub if p.top1_hit) / len(sub), 4),
            "top3_accuracy": round(sum(1 for p in sub if p.top3_hit) / len(sub), 4),
            "mrr": round(sum(p.reciprocal_rank for p in sub) / len(sub), 4),
        }

    # Query-type breakdown
    type_breakdown: dict[str, dict[str, Any]] = {}
    for qtype in sorted({p.query_type for p in predictions}):
        sub = [p for p in predictions if p.query_type == qtype]
        entry: dict[str, Any] = {
            "count": len(sub),
            "decision_accuracy": round(sum(1 for p in sub if p.decision_hit) / len(sub), 4),
        }
        if qtype in {"ordinary", "paraphrase", "spelling_abbrev"}:
            entry["top1_accuracy"] = round(sum(1 for p in sub if p.top1_hit) / len(sub), 4)
            entry["top3_accuracy"] = round(sum(1 for p in sub if p.top3_hit) / len(sub), 4)
            entry["mrr"] = round(sum(p.reciprocal_rank for p in sub) / len(sub), 4)
        type_breakdown[qtype] = entry

    return {
        "counts": {
            "total_queries": len(predictions),
            "answerable_denominator": n_ans,
            "ambiguous_count": len(ambiguous),
            "unsupported_count": n_unsup,
            "with_expected_faqs_count": len(with_expected_faqs),
        },
        "retrieval": {
            "top1_accuracy": round(top1_acc, 4),
            "top3_accuracy": round(top3_acc, 4),
            "mrr": round(mrr, 4),
            "category_accuracy": round(cat_acc, 4),
        },
        "confidence_and_fallback": {
            "decision_accuracy": round(decision_accuracy, 4),
            "answerable_acceptance_rate": round(ans_acceptance_rate, 4),
            "incorrect_answer_rate_among_accepted": round(incorrect_rate_among_accepted, 4),
            "unsupported_rejection_rate": round(unsup_rejection_rate, 4),
            "unsupported_false_acceptance_rate": round(unsup_false_acceptance, 4),
            "unsupported_precision": round(unsup_precision, 4),
            "unsupported_recall": round(unsup_recall, 4),
            "unsupported_f1": round(unsup_f1, 4),
            "ambiguous_detection_rate": round(ambiguous_handled_rate, 4),
            "ambiguous_top3_overlap_rate": round(ambiguous_top3_overlap, 4),
        },
        "latency_ms": {
            "cold_start_ms": round(cold_start_ms, 2),
            "index_build_ms": round(index_build_ms, 2),
            "embedding_build_ms": round(embedding_build_ms, 2),
            "warm_avg_ms": round(avg_lat, 2),
            "warm_median_ms": round(med_lat, 2),
            "warm_p95_ms": round(p95_lat, 2),
        },
        "by_category": cat_breakdown,
        "by_query_type": type_breakdown,
    }


def evaluate_strategy(
    assistant: HelpdeskAssistant,
    queries: list[EvaluationQuery],
    strategy: str,
) -> tuple[list[QueryPrediction], dict[str, Any]]:
    """Run all queries through the assistant using a specified strategy and compute metrics."""
    # Warm up one dummy pass so JIT/caches do not contaminate warm-query latency
    _ = assistant.answer("admission process", strategy=strategy)

    predictions: list[QueryPrediction] = []
    for q in queries:
        resp = assistant.answer(q.query_text, strategy=strategy)
        top3_ids = [c.faq.faq_id for c in resp.top_candidates]
        # For raw retrieval evaluation even on ambiguous/unsupported, inspect candidates via retriever
        raw_top_ids = top3_ids
        if not raw_top_ids and q.expected_faq_ids:
            # Query the underlying retriever directly for diagnostic Top-3 tracking
            if strategy == "tfidf":
                raw_resp = assistant.tfidf.retrieve(q.query_text)
            elif strategy == "semantic" and assistant.semantic and assistant.semantic.is_available:
                raw_resp = assistant.semantic.retrieve(q.query_text)
            else:
                raw_resp = assistant.hybrid.retrieve(q.query_text)
            raw_top_ids = [c.faq.faq_id for c in raw_resp.candidates]

        expected_set = set(q.expected_faq_ids)
        pred_top1_id = raw_top_ids[0] if raw_top_ids else ""
        top1_hit = bool(expected_set and pred_top1_id in expected_set)
        top3_hit = bool(expected_set and any(fid in expected_set for fid in raw_top_ids[:3]))

        rr = 0.0
        for rank, fid in enumerate(raw_top_ids[:3], start=1):
            if fid in expected_set:
                rr = 1.0 / rank
                break

        pred_cat = resp.category or (
            resp.top_candidates[0].faq.category if resp.top_candidates else ""
        )
        cat_hit = bool(q.expected_category and pred_cat == q.expected_category)
        dec_hit = resp.decision == q.expected_decision

        predictions.append(
            QueryPrediction(
                query_id=q.query_id,
                query_text=q.query_text,
                query_type=q.query_type,
                expected_decision=q.expected_decision,
                predicted_decision=resp.decision,
                expected_faq_ids="|".join(q.expected_faq_ids),
                predicted_faq_id=resp.faq_id or pred_top1_id,
                top3_faq_ids="|".join(raw_top_ids[:3]),
                expected_category=q.expected_category,
                predicted_category=pred_cat,
                score=resp.score,
                margin=resp.margin,
                retrieval_method=resp.retrieval_method,
                top1_hit=top1_hit,
                top3_hit=top3_hit,
                reciprocal_rank=round(rr, 4),
                category_hit=cat_hit,
                decision_hit=dec_hit,
                latency_ms=resp.response_time_ms,
            )
        )

    emb_ms = (
        assistant.semantic.embedding_time_ms
        if assistant.semantic and assistant.semantic.is_available
        else 0.0
    )
    metrics = compute_metrics_from_predictions(
        predictions=predictions,
        queries=queries,
        cold_start_ms=assistant.cold_start_ms,
        index_build_ms=assistant.tfidf.build_time_ms,
        embedding_build_ms=emb_ms,
    )
    return predictions, metrics


def tune_thresholds_on_dev(
    assistant: HelpdeskAssistant,
    dev_queries: list[EvaluationQuery],
    strategy: str,
) -> tuple[ThresholdConfig, float]:
    """Grid-search (confident_min_score, ambiguous_min_score, min_margin) on dev queries."""
    # Precompute retrieval responses once per dev query
    cached: list[tuple[EvaluationQuery, Any, bool]] = []
    for q in dev_queries:
        chk = validate_user_input(q.query_text, assistant.config)
        if strategy == "tfidf":
            ret = assistant.tfidf.retrieve(q.query_text)
        elif strategy == "semantic" and assistant.semantic and assistant.semantic.is_available:
            ret = assistant.semantic.retrieve(q.query_text)
        else:
            ret = assistant.hybrid.retrieve(q.query_text)
        cached.append((q, ret, chk.is_prompt_injection))

    best_cfg = assistant.config.thresholds_by_strategy[strategy]
    best_obj = -1.0

    for c_min in [0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66]:
        for a_min in [0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46]:
            if a_min >= c_min - 0.06:
                continue
            for margin in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08]:
                t_cfg = ThresholdConfig(c_min, a_min, margin)
                # Temporarily evaluate decision accuracy + unsupported safety
                dec_hits = 0
                unsup_hits = 0
                unsup_total = 0
                ans_acc = 0
                ans_total = 0
                for q, ret, is_inj in cached:
                    temp_thresholds = dict(assistant.config.thresholds_by_strategy)
                    temp_thresholds[strategy] = t_cfg
                    # Evaluate using ConfidenceDecisionLayer logic directly
                    if is_inj or not ret.candidates:
                        pred_dec = "unsupported"
                    else:
                        s1 = float(ret.candidates[0].score)
                        s2 = float(ret.candidates[1].score) if len(ret.candidates) > 1 else 0.0
                        m = max(0.0, s1 - s2)
                        if s1 < a_min:
                            pred_dec = "unsupported"
                        elif s1 >= c_min and (len(ret.candidates) == 1 or m >= margin or s1 >= 0.85):
                            pred_dec = "confident"
                        else:
                            pred_dec = "ambiguous"
                    if pred_dec == q.expected_decision:
                        dec_hits += 1
                    if q.expected_decision == "unsupported":
                        unsup_total += 1
                        if pred_dec == "unsupported":
                            unsup_hits += 1
                    elif q.expected_decision == "confident":
                        ans_total += 1
                        if pred_dec == "confident":
                            ans_acc += 1

                dec_acc = dec_hits / len(cached)
                unsup_rate = unsup_hits / unsup_total if unsup_total else 1.0
                ans_rate = ans_acc / ans_total if ans_total else 1.0
                objective = 0.5 * dec_acc + 0.3 * unsup_rate + 0.2 * ans_rate
                if objective > best_obj:
                    best_obj = objective
                    best_cfg = t_cfg

    return best_cfg, round(best_obj, 4)


def tune_hybrid_weights_on_dev(
    assistant: HelpdeskAssistant,
    dev_queries: list[EvaluationQuery],
) -> tuple[float, float, dict[str, Any]]:
    """Evaluate candidate (lexical_weight, semantic_weight) pairs on dev answerable queries."""
    answerable = [q for q in dev_queries if q.expected_decision == "confident"]
    orig_lw = assistant.hybrid.lexical_weight
    orig_sw = assistant.hybrid.semantic_weight

    results: list[dict[str, Any]] = []
    best_lw, best_sw = orig_lw, orig_sw
    best_score = -1.0

    for lw in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        sw = round(1.0 - lw, 2)
        assistant.hybrid.lexical_weight = lw
        assistant.hybrid.semantic_weight = sw
        top1_hits = 0
        top3_hits = 0
        rr_sum = 0.0
        for q in answerable:
            ret = assistant.hybrid.retrieve(q.query_text, top_k=3)
            ids = [c.faq.faq_id for c in ret.candidates]
            exp = set(q.expected_faq_ids)
            if ids and ids[0] in exp:
                top1_hits += 1
            if any(fid in exp for fid in ids[:3]):
                top3_hits += 1
            for r, fid in enumerate(ids[:3], start=1):
                if fid in exp:
                    rr_sum += 1.0 / r
                    break
        n = len(answerable)
        t1 = top1_hits / n if n else 0.0
        t3 = top3_hits / n if n else 0.0
        mrr = rr_sum / n if n else 0.0
        combo = 0.6 * t1 + 0.25 * mrr + 0.15 * t3
        results.append(
            {
                "lexical_weight": lw,
                "semantic_weight": sw,
                "dev_top1_accuracy": round(t1, 4),
                "dev_top3_accuracy": round(t3, 4),
                "dev_mrr": round(mrr, 4),
            }
        )
        if combo > best_score:
            best_score = combo
            best_lw, best_sw = lw, sw

    assistant.hybrid.lexical_weight = orig_lw
    assistant.hybrid.semantic_weight = orig_sw
    return best_lw, best_sw, {"weight_sweep": results}


def environment_metadata() -> dict[str, Any]:
    """Capture hardware and Python execution environment details."""
    return {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor() or "unknown",
        "machine": platform.machine(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
