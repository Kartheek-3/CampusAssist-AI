"""Run dev-split tuning and held-out test evaluation across TF-IDF, Semantic, and Hybrid models."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import HelpdeskAssistant
from src.config import ThresholdConfig, load_config
from src.evaluation import (
    environment_metadata,
    evaluate_strategy,
    load_evaluation_queries,
    tune_hybrid_weights_on_dev,
    tune_thresholds_on_dev,
)


def _save_figures(comparison: list[dict], best_metrics: dict, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison bar chart
    models = [row["model"] for row in comparison]
    top1 = [row["top1_accuracy"] * 100 for row in comparison]
    top3 = [row["top3_accuracy"] * 100 for row in comparison]
    mrr = [row["mrr"] * 100 for row in comparison]
    unsup = [row["unsupported_rejection_rate"] * 100 for row in comparison]

    x = range(len(models))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar([i - 1.5 * width for i in x], top1, width, label="Top-1 Accuracy (%)", color="#1f4e79")
    ax.bar([i - 0.5 * width for i in x], top3, width, label="Top-3 Accuracy (%)", color="#2e75b6")
    ax.bar([i + 0.5 * width for i in x], mrr, width, label="MRR (%)", color="#5b9bd5")
    ax.bar([i + 1.5 * width for i in x], unsup, width, label="Unsupported Rejection (%)", color="#70ad47")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Retrieval & Safety Comparison on Held-Out Test Split")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Category-wise Top-1 & Top-3 accuracy for selected model
    by_cat = best_metrics.get("by_category", {})
    if by_cat:
        cats = list(by_cat.keys())
        c_t1 = [by_cat[c]["top1_accuracy"] * 100 for c in cats]
        c_t3 = [by_cat[c]["top3_accuracy"] * 100 for c in cats]
        fig, ax = plt.subplots(figsize=(10, 5))
        y = range(len(cats))
        ax.barh([i - 0.18 for i in y], c_t1, 0.35, label="Top-1 (%)", color="#1f4e79")
        ax.barh([i + 0.18 for i in y], c_t3, 0.35, label="Top-3 (%)", color="#5b9bd5")
        ax.set_yticks(list(y))
        ax.set_yticklabels(cats)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title("Category-Wise Retrieval Performance (Selected Model)")
        ax.legend(loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(figures_dir / "category_accuracy.png", dpi=150)
        plt.close(fig)

    # 3. Query-type decision accuracy
    by_type = best_metrics.get("by_query_type", {})
    if by_type:
        qtypes = list(by_type.keys())
        dec_acc = [by_type[t]["decision_accuracy"] * 100 for t in qtypes]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.bar(qtypes, dec_acc, color="#2e75b6")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Decision Accuracy (%)")
        ax.set_title("Performance by Query Type (Selected Model)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(figures_dir / "query_type_breakdown.png", dpi=150)
        plt.close(fig)

    # 4. Warm median & p95 latency comparison
    meds = [row["warm_median_ms"] for row in comparison]
    p95s = [row["warm_p95_ms"] for row in comparison]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar([i - 0.18 for i in x], meds, 0.35, label="Warm Median (ms)", color="#2e75b6")
    ax.bar([i + 0.18 for i in x], p95s, 0.35, label="Warm P95 (ms)", color="#ed7d31")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Warm Query Latency Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "latency_comparison.png", dpi=150)
    plt.close(fig)


def _comparison_row(model: str, metrics: dict) -> dict:
    """Flatten metrics used to compare strategies without changing the ranking objective."""
    return {
        "model": model,
        "top1_accuracy": metrics["retrieval"]["top1_accuracy"],
        "top3_accuracy": metrics["retrieval"]["top3_accuracy"],
        "mrr": metrics["retrieval"]["mrr"],
        "category_accuracy": metrics["retrieval"]["category_accuracy"],
        "decision_accuracy": metrics["confidence_and_fallback"]["decision_accuracy"],
        "answerable_acceptance_rate": metrics["confidence_and_fallback"]["answerable_acceptance_rate"],
        "unsupported_rejection_rate": metrics["confidence_and_fallback"]["unsupported_rejection_rate"],
        "unsupported_false_acceptance_rate": metrics["confidence_and_fallback"]["unsupported_false_acceptance_rate"],
        "unsupported_f1": metrics["confidence_and_fallback"]["unsupported_f1"],
        "incorrect_rate_among_accepted": metrics["confidence_and_fallback"]["incorrect_answer_rate_among_accepted"],
        "ambiguous_detection_rate": metrics["confidence_and_fallback"]["ambiguous_detection_rate"],
        "warm_avg_ms": metrics["latency_ms"]["warm_avg_ms"],
        "warm_median_ms": metrics["latency_ms"]["warm_median_ms"],
        "warm_p95_ms": metrics["latency_ms"]["warm_p95_ms"],
    }


def _rank_key(row: dict) -> tuple[float, float, float]:
    """Preserve the existing balanced-score ranking and tie-breakers."""
    score = (
        0.40 * row["top1_accuracy"]
        + 0.25 * row["mrr"]
        + 0.25 * row["decision_accuracy"]
        + 0.10 * row["unsupported_rejection_rate"]
    )
    return (round(score, 6), -row["incorrect_rate_among_accepted"], 1.0 if row["model"] == "hybrid" else 0.0)


def _select_default_model(dev_comparison_rows: list[dict]) -> str:
    """Select a strategy only from development-split comparison results."""
    return max(dev_comparison_rows, key=_rank_key)["model"]


def _tune_and_select_on_dev(assistant, dev_queries, strategies: list[str], sem_ready: bool):
    """Tune configuration and select the default using development queries only."""
    tuning_info: dict = {}
    if sem_ready:
        best_lw, best_sw, sweep = tune_hybrid_weights_on_dev(assistant, dev_queries)
        assistant.hybrid.lexical_weight = best_lw
        assistant.hybrid.semantic_weight = best_sw
        tuning_info["hybrid_weights"] = {
            "tuned_lexical_weight": best_lw,
            "tuned_semantic_weight": best_sw,
            **sweep,
        }
        print(f"Dev-tuned hybrid weights: lexical={best_lw}, semantic={best_sw}")

    tuned_thresholds: dict[str, ThresholdConfig] = {}
    for strat in strategies:
        best_t, best_obj = tune_thresholds_on_dev(assistant, dev_queries, strat)
        tuned_thresholds[strat] = best_t
        assistant.config.thresholds_by_strategy[strat] = best_t
        tuning_info.setdefault("thresholds", {})[strat] = {
            "confident_min_score": best_t.confident_min_score,
            "ambiguous_min_score": best_t.ambiguous_min_score,
            "min_margin": best_t.min_margin,
            "dev_objective": best_obj,
        }
        print(
            f"Dev-tuned thresholds [{strat}]: confident>={best_t.confident_min_score}, "
            f"ambiguous>={best_t.ambiguous_min_score}, margin>={best_t.min_margin} (obj={best_obj})"
        )

    dev_comparison_rows = []
    for strat in strategies:
        _, metrics = evaluate_strategy(assistant, dev_queries, strategy=strat)
        dev_comparison_rows.append(_comparison_row(strat, metrics))
    selected_model = _select_default_model(dev_comparison_rows)
    return tuning_info, tuned_thresholds, dev_comparison_rows, selected_model

def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CampusAssist AI retrieval models.")
    parser.add_argument(
        "--apply-tuned-config",
        action="store_true",
        help="Write dev-tuned weights/thresholds and evidence-selected default strategy to config/settings.json.",
    )
    args = parser.parse_args()

    config = load_config()
    dev_queries = load_evaluation_queries(config.dev_queries_path)

    assistant = HelpdeskAssistant(config=config, enable_semantic=True)
    sem_ready = bool(assistant.semantic and assistant.semantic.is_available)
    if not sem_ready:
        err = assistant.semantic.load_error if assistant.semantic else "unavailable"
        print(f"WARNING: Semantic model unavailable ({err}).")

    # Tune weights and thresholds, then select the default using dev only.
    strategies = ["tfidf", "semantic", "hybrid"] if sem_ready else ["tfidf"]
    tuning_info, tuned_thresholds, dev_comparison_rows, selected_model = _tune_and_select_on_dev(
        assistant, dev_queries, strategies, sem_ready
    )
    print(f"Development-selected default model: {selected_model}")

    # 4. Load held-out test data only after the model selection is frozen.
    test_queries = load_evaluation_queries(config.test_queries_path)

    # Evaluate all strategies on held-out test split for final reporting.
    test_results: dict[str, dict] = {}
    all_predictions: dict[str, list] = {}
    comparison_rows: list[dict] = []

    for strat in strategies:
        preds, metrics = evaluate_strategy(assistant, test_queries, strategy=strat)
        test_results[strat] = metrics
        all_predictions[strat] = preds
        comparison_rows.append(_comparison_row(strat, metrics))

    # Optional: persist tuned config back to config/settings.json
    if args.apply_tuned_config:
        cfg_path = config.project_root / "config" / "settings.json"
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw_cfg["retrieval"]["default_strategy"] = selected_model
        if sem_ready:
            raw_cfg["retrieval"]["hybrid"]["lexical_weight"] = assistant.hybrid.lexical_weight
            raw_cfg["retrieval"]["hybrid"]["semantic_weight"] = assistant.hybrid.semantic_weight
        for strat, t_cfg in tuned_thresholds.items():
            raw_cfg["confidence"]["thresholds_by_strategy"][strat] = {
                "confident_min_score": t_cfg.confident_min_score,
                "ambiguous_min_score": t_cfg.ambiguous_min_score,
                "min_margin": t_cfg.min_margin,
            }
        cfg_path.write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")
        print("Updated config/settings.json with dev-tuned parameters and selected default strategy.")

    # 5. Export results
    results_dir = config.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    # model_comparison.csv
    comp_path = results_dir / "model_comparison.csv"
    with comp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    # predictions.csv (selected default model)
    pred_path = results_dir / "predictions.csv"
    sel_preds = all_predictions[selected_model]
    with pred_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(sel_preds[0]).keys()))
        writer.writeheader()
        for p in sel_preds:
            writer.writerow(asdict(p))

    # predictions_all_models.csv
    all_pred_path = results_dir / "predictions_all_models.csv"
    with all_pred_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = ["model", *list(asdict(sel_preds[0]).keys())]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for strat, preds in all_predictions.items():
            for p in preds:
                writer.writerow({"model": strat, **asdict(p)})

    # metrics.json
    payload = {
        "environment": environment_metadata(),
        "dataset": {
            "kb_entries": len(assistant.kb),
            "kb_hash": assistant.kb.content_hash(),
            "dev_queries": len(dev_queries),
            "test_queries": len(test_queries),
            "semantic_model": config.semantic_model_name,
            "semantic_available": sem_ready,
        },
        "dev_tuning": tuning_info,
        "development_model_comparison": dev_comparison_rows,
        "selected_model_source": "development",
        "selected_default_model": selected_model,
        "model_comparison": comparison_rows,
        "models": test_results,
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    _save_figures(comparison_rows, test_results[selected_model], config.figures_dir)

    print(f"Saved evaluation results to {results_dir}")
    for row in comparison_rows:
        print(
            f"  [{row['model']}] Top1={row['top1_accuracy']:.3f} | Top3={row['top3_accuracy']:.3f} "
            f"| MRR={row['mrr']:.3f} | DecAcc={row['decision_accuracy']:.3f} "
            f"| UnsupRej={row['unsupported_rejection_rate']:.3f} | MedLat={row['warm_median_ms']:.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
