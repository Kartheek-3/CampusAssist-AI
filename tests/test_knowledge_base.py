"""Tests for knowledge base validation, loading, errors, and extensibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import AppConfig
from src.knowledge_base import KnowledgeBase, KnowledgeBaseError


def test_production_kb_meets_size_and_mandatory_categories(
    base_kb: KnowledgeBase, app_config: AppConfig
) -> None:
    report = base_kb.validation_report(app_config)
    assert report.total_entries >= 150
    assert not report.missing_mandatory_categories
    for cat in app_config.mandatory_categories:
        assert report.category_counts.get(cat, 0) >= 10
    assert report.verification_counts.get("fictional_demo", 0) == report.total_entries


def test_invalid_json_raises_kb_error(tmp_path: Path, app_config: AppConfig) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{ invalid json", encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Invalid JSON"):
        KnowledgeBase.load(bad, app_config)


def test_empty_knowledge_base_rejected(tmp_path: Path, app_config: AppConfig) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text('{"faqs": []}', encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="non-empty list"):
        KnowledgeBase.load(empty, app_config)


def test_missing_required_field_rejected(tmp_path: Path, app_config: AppConfig) -> None:
    p = tmp_path / "missing_field.json"
    p.write_text(
        json.dumps({"faqs": [{"faq_id": "X-1", "question": "Q?", "category": "Admissions"}]}),
        encoding="utf-8",
    )
    with pytest.raises(KnowledgeBaseError, match="missing required field"):
        KnowledgeBase.load(p, app_config)


def test_duplicate_faq_id_detected(temp_kb_file: Path, app_config: AppConfig) -> None:
    data = json.loads(temp_kb_file.read_text(encoding="utf-8"))
    dup = dict(data["faqs"][0])
    dup["question"] = "Different question text?"
    data["faqs"].append(dup)
    temp_kb_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Duplicate faq_id"):
        KnowledgeBase.load(temp_kb_file, app_config)


def test_duplicate_canonical_question_detected(temp_kb_file: Path, app_config: AppConfig) -> None:
    data = json.loads(temp_kb_file.read_text(encoding="utf-8"))
    dup = dict(data["faqs"][0])
    dup["faq_id"] = "ADM-T99"
    dup["question"] = "  how can i apply for btech admission  "
    data["faqs"].append(dup)
    temp_kb_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Duplicate canonical question"):
        KnowledgeBase.load(temp_kb_file, app_config)


def test_empty_question_or_answer_rejected(temp_kb_file: Path, app_config: AppConfig) -> None:
    data = json.loads(temp_kb_file.read_text(encoding="utf-8"))
    data["faqs"][0]["answer"] = "   "
    temp_kb_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="empty 'answer'"):
        KnowledgeBase.load(temp_kb_file, app_config)


def test_add_extension_entry_and_reload(temp_kb_file: Path, app_config: AppConfig) -> None:
    kb = KnowledgeBase.load(temp_kb_file, app_config)
    ext = json.loads(app_config.kb_extension_example_path.read_text(encoding="utf-8"))
    added = kb.add_entry(ext["entries"][0], app_config)
    assert added.faq_id == "CAM-901"
    kb.save(temp_kb_file)
    reloaded = KnowledgeBase.load(temp_kb_file, app_config)
    assert reloaded.get_by_id("CAM-901") is not None
    assert len(reloaded) == 7


def test_update_delete_and_search_entries(temp_kb_file: Path, app_config: AppConfig) -> None:
    kb = KnowledgeBase.load(temp_kb_file, app_config)
    updated = kb.update_entry(
        "ADM-T1",
        {
            "faq_id": "ADM-T1",
            "question": "How can I apply for B.Tech engineering admission?",
            "answer": "Apply online via the updated Admissions Portal.",
            "category": "Admissions",
            "alternative_questions": ["Steps to apply for B.Tech"],
            "tags": ["admission", "btech"],
            "source_reference": "Demo §1.1",
            "verification_status": "fictional_demo",
        },
        app_config,
    )
    assert "updated Admissions Portal" in updated.answer
    assert len(kb.search_entries(query="updated Admissions", category="Admissions")) == 1

    removed = kb.delete_entry("CAM-T1")
    assert removed.faq_id == "CAM-T1"
    assert kb.get_by_id("CAM-T1") is None
