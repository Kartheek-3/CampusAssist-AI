"""Shared pytest fixtures for CampusAssist AI tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_config
from src.knowledge_base import KnowledgeBase
from src.preprocessing import TextPreprocessor
from src.spell_corrector import ControlledSpellCorrector


class DeterministicDummyModel:
    """Fast deterministic bag-of-characters/words embedder for offline cache/fusion unit tests."""

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        dim = 64
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in text.lower().split():
                idx = hash(tok) % dim
                out[i, idx] += 1.0
                for ch_idx in range(max(0, len(tok) - 2)):
                    tri = tok[ch_idx : ch_idx + 3]
                    out[i, (hash(tri) % dim)] += 0.35
            if normalize_embeddings:
                norm = float(np.linalg.norm(out[i]))
                if norm > 0:
                    out[i] /= norm
        return out


@pytest.fixture(scope="session")
def app_config() -> AppConfig:
    """Load real application configuration."""
    return load_config()


@pytest.fixture(scope="session")
def base_kb(app_config: AppConfig) -> KnowledgeBase:
    """Load the production demonstration knowledge base."""
    return KnowledgeBase.load(app_config.knowledge_base_path, app_config)


@pytest.fixture(scope="session")
def preprocessor(base_kb: KnowledgeBase, app_config: AppConfig) -> TextPreprocessor:
    """Create preprocessor backed by the production KB vocabulary."""
    corrector = ControlledSpellCorrector(
        vocabulary=base_kb.build_controlled_vocabulary(),
        max_edit_distance=app_config.spell_max_edit_distance,
        min_token_length=app_config.spell_min_token_length,
        similarity_threshold=app_config.spell_similarity_threshold,
    )
    return TextPreprocessor(config=app_config, spell_corrector=corrector)


@pytest.fixture()
def temp_kb_file(tmp_path: Path) -> Path:
    """Write a minimal valid multi-category KB file for isolated mutation tests."""
    payload = {
        "metadata": {"institution": "Test Demo College"},
        "faqs": [
            {
                "faq_id": "ADM-T1",
                "question": "How can I apply for B.Tech admission?",
                "answer": "Apply online on the Admissions Portal.",
                "category": "Admissions",
                "alternative_questions": ["Steps to apply for engineering admission", "How do I get admitted?"],
                "tags": ["admission", "apply", "btech"],
                "source_reference": "Demo §1",
                "verification_status": "fictional_demo",
            },
            {
                "faq_id": "ACA-T1",
                "question": "What is the minimum attendance requirement?",
                "answer": "75% attendance is mandatory.",
                "category": "Academics",
                "alternative_questions": ["Minimum attendance percentage for exams"],
                "tags": ["attendance", "75%"],
                "source_reference": "Demo §2",
                "verification_status": "fictional_demo",
            },
            {
                "faq_id": "PLC-T1",
                "question": "Which companies recruit students on campus?",
                "answer": "Infosys, TCS, and Wipro visit campus.",
                "category": "Placements",
                "alternative_questions": ["Top recruiters for placements"],
                "tags": ["placements", "companies"],
                "source_reference": "Demo §3",
                "verification_status": "fictional_demo",
            },
            {
                "faq_id": "SCH-T1",
                "question": "What scholarships are available?",
                "answer": "Merit and need-based scholarships are offered.",
                "category": "Scholarships",
                "alternative_questions": ["Can I get a scholarship?"],
                "tags": ["scholarship"],
                "source_reference": "Demo §4",
                "verification_status": "fictional_demo",
            },
            {
                "faq_id": "EXM-T1",
                "question": "When are semester examinations held?",
                "answer": "Odd sem exams are in December and even sem exams in May.",
                "category": "Examinations",
                "alternative_questions": ["When are the sem exams?"],
                "tags": ["exams", "semester"],
                "source_reference": "Demo §5",
                "verification_status": "fictional_demo",
            },
            {
                "faq_id": "CAM-T1",
                "question": "Is campus Wi-Fi available for students?",
                "answer": "Yes, Wi-Fi is available across campus.",
                "category": "Campus Facilities",
                "alternative_questions": ["How to connect to college wifi?"],
                "tags": ["wifi", "campus"],
                "source_reference": "Demo §6",
                "verification_status": "fictional_demo",
            },
        ],
    }
    p = tmp_path / "kb.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p
