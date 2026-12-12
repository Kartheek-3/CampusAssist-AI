"""Unit tests for TF-IDF, Hybrid fusion, cache invalidation, and config validation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import AppConfig, load_config, validate_raw_config
from src.knowledge_base import KnowledgeBase
from src.preprocessing import TextPreprocessor
from src.retrieval.hybrid_engine import HybridRetriever
from src.retrieval.semantic_engine import SemanticRetriever
from src.retrieval.tfidf_engine import TfidfRetriever
from src.spell_corrector import ControlledSpellCorrector
from tests.conftest import DeterministicDummyModel


def test_tfidf_retrieval_distinct_top3_and_ordered(
    base_kb: KnowledgeBase, preprocessor: TextPreprocessor, app_config: AppConfig
) -> None:
    retriever = TfidfRetriever(kb=base_kb, preprocessor=preprocessor, config=app_config)
    resp = retriever.retrieve("What is the admision proces for B.Tech?", top_k=3)
    assert resp.method == "tfidf"
    assert len(resp.candidates) == 3
    ids = [c.faq.faq_id for c in resp.candidates]
    assert len(set(ids)) == 3  # Distinct FAQs only
    assert ids[0] == "ADM-001"
    scores = [c.score for c in resp.candidates]
    assert scores == sorted(scores, reverse=True)


def test_tfidf_handles_abbreviations_and_spelling(
    base_kb: KnowledgeBase, preprocessor: TextPreprocessor, app_config: AppConfig
) -> None:
    retriever = TfidfRetriever(kb=base_kb, preprocessor=preprocessor, config=app_config)
    sem_resp = retriever.retrieve("When are the sem exams?")
    assert sem_resp.candidates[0].faq.faq_id == "EXM-001"

    sch_resp = retriever.retrieve("Can I get a schollarship?")
    assert sch_resp.candidates[0].faq.faq_id == "SCH-001"

    plc_resp = retriever.retrieve("Which companies recruit students?")
    assert plc_resp.candidates[0].faq.faq_id == "PLC-001"


def test_semantic_cache_creation_hit_and_invalidation(
    temp_kb_file: Path, app_config: AppConfig, tmp_path: Path
) -> None:
    cfg = replace(app_config, cache_dir=tmp_path / "cache")
    kb = KnowledgeBase.load(temp_kb_file, cfg)
    prep = TextPreprocessor(cfg, ControlledSpellCorrector(kb.build_controlled_vocabulary()))
    dummy = DeterministicDummyModel()

    # Cold build -> cache miss
    sem1 = SemanticRetriever(kb=kb, preprocessor=prep, config=cfg, model_override=dummy)
    assert sem1.is_available
    assert sem1.cache_hit is False
    cache_files = list(cfg.cache_dir.glob("kb_embeddings_*.npy"))
    assert len(cache_files) == 1

    # Second init with unchanged KB/config -> cache hit
    sem2 = SemanticRetriever(kb=kb, preprocessor=prep, config=cfg, model_override=dummy)
    assert sem2.cache_hit is True

    # Mutate KB -> content hash changes -> cache invalidated & rebuilt
    kb.add_entry(
        {
            "faq_id": "CAM-T9",
            "question": "Is there EV charging on campus?",
            "answer": "Yes near Gate 2.",
            "category": "Campus Facilities",
            "alternative_questions": ["Electric vehicle charger"],
            "tags": ["ev"],
            "source_reference": "Demo §9",
            "verification_status": "fictional_demo",
        },
        cfg,
    )
    sem3 = SemanticRetriever(kb=kb, preprocessor=prep, config=cfg, model_override=dummy)
    assert sem3.cache_hit is False
    assert len(list(cfg.cache_dir.glob("kb_embeddings_*.npy"))) == 2

    # Mutate model name -> cache invalidated
    cfg_other_model = replace(cfg, semantic_model_name="other-model-v2")
    sem4 = SemanticRetriever(kb=kb, preprocessor=prep, config=cfg_other_model, model_override=dummy)
    assert sem4.cache_hit is False


def test_semantic_model_failure_exposes_explicit_tfidf_fallback(
    base_kb: KnowledgeBase, preprocessor: TextPreprocessor, app_config: AppConfig
) -> None:
    tfidf = TfidfRetriever(kb=base_kb, preprocessor=preprocessor, config=app_config)
    broken_sem = SemanticRetriever(
        kb=base_kb, preprocessor=preprocessor, config=app_config, auto_load=False
    )
    broken_sem.load_error = "Simulated offline HuggingFace failure"

    hybrid = HybridRetriever(tfidf_retriever=tfidf, semantic_retriever=broken_sem, config=app_config)
    resp = hybrid.retrieve("When are semester exams?")
    assert resp.semantic_available is False
    assert resp.method == "tfidf_fallback"
    assert resp.fallback_reason is not None
    assert "TF-IDF-only" in resp.fallback_reason
    assert len(resp.candidates) == 3


def test_hybrid_weighted_fusion_combines_scores(
    temp_kb_file: Path, app_config: AppConfig, tmp_path: Path
) -> None:
    cfg = replace(app_config, cache_dir=tmp_path / "cache")
    kb = KnowledgeBase.load(temp_kb_file, cfg)
    prep = TextPreprocessor(cfg, ControlledSpellCorrector(kb.build_controlled_vocabulary()))
    tfidf = TfidfRetriever(kb=kb, preprocessor=prep, config=cfg)
    sem = SemanticRetriever(kb=kb, preprocessor=prep, config=cfg, model_override=DeterministicDummyModel())
    hybrid = HybridRetriever(tfidf_retriever=tfidf, semantic_retriever=sem, config=cfg)

    resp = hybrid.retrieve("How do I get admitted?", top_k=3)
    assert resp.method == "hybrid"
    assert resp.semantic_available is True
    assert len(resp.candidates) == 3
    top = resp.candidates[0]
    assert top.lexical_score is not None and top.semantic_score is not None
    expected = cfg.hybrid_lexical_weight * top.lexical_score + cfg.hybrid_semantic_weight * top.semantic_score
    assert abs(top.score - expected) < 1e-5


def test_config_validation_rejects_bad_weights_and_thresholds(app_config: AppConfig) -> None:
    raw = json.loads((app_config.project_root / "config" / "settings.json").read_text(encoding="utf-8"))
    bad_weights = json.loads(json.dumps(raw))
    bad_weights["retrieval"]["hybrid"]["lexical_weight"] = 0.8
    bad_weights["retrieval"]["hybrid"]["semantic_weight"] = 0.8
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_raw_config(bad_weights)

    bad_thresh = json.loads(json.dumps(raw))
    bad_thresh["confidence"]["thresholds_by_strategy"]["hybrid"]["ambiguous_min_score"] = 0.9
    with pytest.raises(ValueError, match="Invalid threshold ordering"):
        validate_raw_config(bad_thresh)
