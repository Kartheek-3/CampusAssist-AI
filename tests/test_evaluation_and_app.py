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
