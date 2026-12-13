"""Tests for evaluation metrics, split integrity, and Streamlit app startup."""

from __future__ import annotations

import re
import unicodedata

from src.config import AppConfig
from src.evaluation import (
    EvaluationQuery,
    QueryPrediction,
    compute_metrics_from_predictions,
    load_evaluation_queries,
)
from src.knowledge_base import KnowledgeBase


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def test_evaluation_datasets_meet_size_and_leakage_rules(
    app_config: AppConfig, base_kb: KnowledgeBase
) -> None:
    dev = load_evaluation_queries(app_config.dev_queries_path)
    test = load_evaluation_queries(app_config.test_queries_path)
    assert len(dev) + len(test) >= 150
    assert len(test) >= 30

    kb_ids = {e.faq_id for e in base_kb.entries}
    canonical = {_norm(e.question) for e in base_kb.entries}
    dev_norms = {_norm(q.query_text) for q in dev}
    test_norms = {_norm(q.query_text) for q in test}

    assert len(dev_norms) == len(dev)
    assert len(test_norms) == len(test)
    assert not (dev_norms & test_norms)
    assert not (dev_norms & canonical)
    assert not (test_norms & canonical)

    for q in [*dev, *test]:
        for fid in q.expected_faq_ids:
            assert fid in kb_ids


def test_metric_calculation_exactness() -> None:
    queries = [
        EvaluationQuery("Q1", "q1", "ordinary", "confident", ("A1",), "Admissions", "test"),
        EvaluationQuery("Q2", "q2", "paraphrase", "confident", ("A2",), "Academics", "test"),
        EvaluationQuery("Q3", "q3", "ambiguous", "ambiguous", ("A1", "A2"), "", "test"),
        EvaluationQuery("Q4", "q4", "unsupported", "unsupported", (), "", "test"),
    ]
    preds = [
        QueryPrediction("Q1", "q1", "ordinary", "confident", "confident", "A1", "A1", "A1|A2|A3", "Admissions", "Admissions", 0.8, 0.2, "hybrid", True, True, 1.0, True, True, 5.0),
        QueryPrediction("Q2", "q2", "paraphrase", "confident", "confident", "A2", "A3", "A3|A2|A1", "Academics", "Academics", 0.6, 0.1, "hybrid", False, True, 0.5, True, True, 7.0),
        QueryPrediction("Q3", "q3", "ambiguous", "ambiguous", "ambiguous", "A1|A2", "A1", "A1|A2|A3", "", "Admissions", 0.4, 0.02, "hybrid", True, True, 1.0, False, True, 6.0),
        QueryPrediction("Q4", "q4", "unsupported", "unsupported", "unsupported", "", "", "", "", "", 0.1, 0.0, "hybrid", False, False, 0.0, False, True, 4.0),
    ]
    m = compute_metrics_from_predictions(preds, queries, cold_start_ms=100.0)
    assert m["counts"]["answerable_denominator"] == 2
    assert m["retrieval"]["top1_accuracy"] == 0.5
    assert m["retrieval"]["top3_accuracy"] == 1.0
    assert m["retrieval"]["mrr"] == 0.75
    assert m["confidence_and_fallback"]["unsupported_rejection_rate"] == 1.0
    assert m["confidence_and_fallback"]["incorrect_answer_rate_among_accepted"] == 0.5
    assert m["confidence_and_fallback"]["decision_accuracy"] == 1.0
    assert m["latency_ms"]["warm_median_ms"] == 5.5


def test_default_model_selection_uses_development_comparison_only() -> None:
    from scripts.run_evaluation import _select_default_model

    # Test-split metrics deliberately favor TF-IDF. The selected default is
    # computed from the separate development comparison rows.
    development_rows = [
        {
            "model": "tfidf",
            "top1_accuracy": 0.6,
            "mrr": 0.7,
            "decision_accuracy": 0.7,
            "unsupported_rejection_rate": 0.7,
            "incorrect_rate_among_accepted": 0.2,
        },
        {
            "model": "semantic",
            "top1_accuracy": 0.9,
            "mrr": 0.9,
            "decision_accuracy": 0.9,
            "unsupported_rejection_rate": 0.9,
            "incorrect_rate_among_accepted": 0.1,
        },
    ]
    test_rows = [
        {
            "model": "tfidf",
            "top1_accuracy": 1.0,
            "mrr": 1.0,
            "decision_accuracy": 1.0,
            "unsupported_rejection_rate": 1.0,
            "incorrect_rate_among_accepted": 0.0,
        },
        {
            "model": "semantic",
            "top1_accuracy": 0.1,
            "mrr": 0.1,
            "decision_accuracy": 0.1,
            "unsupported_rejection_rate": 0.1,
            "incorrect_rate_among_accepted": 1.0,
        },
    ]

    selected_model = _select_default_model(development_rows)

    assert _select_default_model(test_rows) == "tfidf"
    assert selected_model == "semantic"


def test_tuning_and_selection_receive_development_queries(monkeypatch) -> None:
    from types import SimpleNamespace

    import scripts.run_evaluation as evaluation_script
    from src.config import ThresholdConfig

    dev_queries = [object()]
    tuned_threshold = ThresholdConfig(0.5, 0.3, 0.04)
    assistant = SimpleNamespace(
        hybrid=SimpleNamespace(lexical_weight=0.5, semantic_weight=0.5),
        config=SimpleNamespace(thresholds_by_strategy={"tfidf": tuned_threshold}),
    )
    seen = []

    def tune_weights(received_assistant, queries):
        seen.append(("weights", queries))
        return 0.2, 0.8, {"selection_objective": 0.9}

    def tune_thresholds(received_assistant, queries, strategy):
        seen.append((f"thresholds:{strategy}", queries))
        return tuned_threshold, 0.75

    def evaluate(received_assistant, queries, strategy):
        seen.append((f"evaluate:{strategy}", queries))
        score = 0.9 if strategy == "hybrid" else 0.6
        metrics = {
            "retrieval": {
                "top1_accuracy": score,
                "top3_accuracy": score,
                "mrr": score,
                "category_accuracy": score,
            },
            "confidence_and_fallback": {
                "decision_accuracy": score,
                "answerable_acceptance_rate": score,
                "unsupported_rejection_rate": score,
                "unsupported_false_acceptance_rate": 1 - score,
                "unsupported_f1": score,
                "incorrect_answer_rate_among_accepted": 1 - score,
                "ambiguous_detection_rate": score,
            },
            "latency_ms": {"warm_avg_ms": 1, "warm_median_ms": 1, "warm_p95_ms": 1},
        }
        return [], metrics

    monkeypatch.setattr(evaluation_script, "tune_hybrid_weights_on_dev", tune_weights)
    monkeypatch.setattr(evaluation_script, "tune_thresholds_on_dev", tune_thresholds)
    monkeypatch.setattr(evaluation_script, "evaluate_strategy", evaluate)

    tuning, thresholds, dev_rows, selected = evaluation_script._tune_and_select_on_dev(
        assistant, dev_queries, ["tfidf", "semantic", "hybrid"], True
    )

    assert all(queries is dev_queries for _, queries in seen)
    assert [name for name, _ in seen] == [
        "weights",
        "thresholds:tfidf",
        "thresholds:semantic",
        "thresholds:hybrid",
        "evaluate:tfidf",
        "evaluate:semantic",
        "evaluate:hybrid",
    ]
    assert (assistant.hybrid.lexical_weight, assistant.hybrid.semantic_weight) == (0.2, 0.8)
    assert tuning["hybrid_weights"]["tuned_lexical_weight"] == 0.2
    assert thresholds == {"tfidf": tuned_threshold, "semantic": tuned_threshold, "hybrid": tuned_threshold}
    assert assistant.config.thresholds_by_strategy == thresholds
    assert len(dev_rows) == 3
    assert selected == "hybrid"


def test_independent_challenge_evaluation_is_read_only_and_separate(
    monkeypatch, tmp_path, app_config: AppConfig
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    import scripts.run_challenge_evaluation as challenge

    assistant = SimpleNamespace(
        semantic=SimpleNamespace(is_available=True),
        hybrid=SimpleNamespace(lexical_weight=0.3, semantic_weight=0.7),
    )
    config = replace(app_config, results_dir=tmp_path / "results")
    settings_path = app_config.project_root / "config" / "settings.json"
    settings_before = settings_path.read_bytes()
    evaluated = []

    def fake_evaluate(received_assistant, queries, strategy):
        evaluated.append(strategy)
        predictions = []
        for query in queries:
            expected_ids = "|".join(query.expected_faq_ids)
            first_id = query.expected_faq_ids[0] if query.expected_faq_ids else ""
            predictions.append(
                QueryPrediction(
                    query.query_id,
                    query.query_text,
                    query.query_type,
                    query.expected_decision,
                    query.expected_decision,
                    expected_ids,
                    first_id,
                    expected_ids,
                    query.expected_category,
                    query.expected_category,
                    0.8,
                    0.2,
                    strategy,
                    True,
                    True,
                    1.0,
                    True,
                    True,
                    1.0,
                )
            )
        return predictions, {"strategy": strategy}

    monkeypatch.setattr(challenge, "evaluate_strategy", fake_evaluate)
    monkeypatch.setattr(challenge, "compute_metrics_from_predictions", lambda predictions, queries: {"stub": True})

    payload = challenge.run_challenge_evaluation(config, assistant)

    assert evaluated == ["tfidf", "semantic", "hybrid"]
    assert payload["frozen_default_strategy"] == "hybrid"
    assert payload["selected_model_source"].startswith("development")
    assert (config.results_dir / "challenge" / "metrics.json").exists()
    assert not (config.results_dir / "metrics.json").exists()
    assert settings_path.read_bytes() == settings_before
    assert not hasattr(challenge, "tune_hybrid_weights_on_dev")
    assert not hasattr(challenge, "tune_thresholds_on_dev")


def test_streamlit_app_startup_and_navigation(monkeypatch, app_config: AppConfig) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CAMPUSASSIST_DISABLE_SEMANTIC", "1")
    at = AppTest.from_file(str(app_config.project_root / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("CampusAssist AI" in t.value for t in at.title)

    # Navigate across all pages
    for page_name in [
        "Knowledge Base Explorer",
        "Evaluation Dashboard",
        "About & Methodology",
        "Intelligent Helpdesk",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception

    # Submit a real query on the Intelligent Helpdesk page
    at.chat_input[0].set_value("Which companies recruit students?").run()
    assert not at.exception
    assert len(at.chat_message) >= 2
