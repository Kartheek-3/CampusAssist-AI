"""Centralized configuration loader and validator for CampusAssist AI."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.json"


@dataclass(frozen=True)
class ThresholdConfig:
    """Confidence thresholds for a retrieval strategy."""

    confident_min_score: float
    ambiguous_min_score: float
    min_margin: float


@dataclass(frozen=True)
class AppConfig:
    """Typed application configuration loaded from config/settings.json."""

    project_root: Path
    project_name: str
    subtitle: str
    institution_name: str
    institution_disclaimer: str
    version: str

    knowledge_base_path: Path
    kb_extension_example_path: Path
    dev_queries_path: Path
    test_queries_path: Path
    cache_dir: Path
    results_dir: Path
    figures_dir: Path

    mandatory_categories: tuple[str, ...]
    allowed_categories: tuple[str, ...]
    required_fields: tuple[str, ...]
    allowed_verification_statuses: tuple[str, ...]

    lowercase: bool
    unicode_normalization: str
    remove_stopwords: bool
    preserve_negations: bool
    expand_abbreviations: bool
    enable_spell_correction: bool
    spell_max_edit_distance: int
    spell_min_token_length: int
    spell_similarity_threshold: float

    default_strategy: str
    top_k: int
    tfidf_word_ngram_range: tuple[int, int]
    tfidf_char_ngram_range: tuple[int, int]
    tfidf_word_weight: float
    tfidf_char_weight: float
    tfidf_sublinear_tf: bool
    tfidf_max_features_word: int
    tfidf_max_features_char: int

    semantic_model_name: str
    semantic_batch_size: int
    semantic_normalize_embeddings: bool
    semantic_device: str

    hybrid_lexical_weight: float
    hybrid_semantic_weight: float
    hybrid_normalization: str

    max_query_length: int
    min_query_length: int
    fallback_message: str
    clarification_message: str
    invalid_input_messages: dict[str, str]
    thresholds_by_strategy: dict[str, ThresholdConfig] = field(default_factory=dict)

    def preprocessing_signature(self) -> str:
        """Return a stable hash of preprocessing + semantic model settings."""
        payload = {
            "lowercase": self.lowercase,
            "unicode_normalization": self.unicode_normalization,
            "semantic_model_name": self.semantic_model_name,
            "semantic_normalize_embeddings": self.semantic_normalize_embeddings,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def _resolve_path(base: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base / path).resolve()


def validate_raw_config(raw: dict[str, Any]) -> None:
    """Validate structural invariants and numerical bounds of settings.json."""
    required_sections = ("project", "paths", "knowledge_base", "preprocessing", "retrieval", "confidence")
    for section in required_sections:
        if section not in raw or not isinstance(raw[section], dict):
            raise ValueError(f"Missing or invalid config section: '{section}'")

    retrieval = raw["retrieval"]
    if retrieval.get("default_strategy") not in {"tfidf", "semantic", "hybrid"}:
        raise ValueError("retrieval.default_strategy must be one of: tfidf, semantic, hybrid")

    if int(retrieval.get("top_k", 0)) < 1:
        raise ValueError("retrieval.top_k must be >= 1")

    hybrid = retrieval.get("hybrid", {})
    lw = float(hybrid.get("lexical_weight", -1))
    sw = float(hybrid.get("semantic_weight", -1))
    if lw < 0 or sw < 0 or abs((lw + sw) - 1.0) > 1e-6:
        raise ValueError("hybrid weights must be non-negative and sum to 1.0")

    confidence = raw["confidence"]
    if int(confidence.get("min_query_length", 0)) < 1:
        raise ValueError("confidence.min_query_length must be >= 1")
    if int(confidence.get("max_query_length", 0)) <= int(confidence.get("min_query_length", 0)):
        raise ValueError("confidence.max_query_length must exceed min_query_length")

    thresholds = confidence.get("thresholds_by_strategy", {})
    for strat in ("tfidf", "semantic", "hybrid"):
        if strat not in thresholds:
            raise ValueError(f"Missing confidence thresholds for strategy '{strat}'")
        t = thresholds[strat]
        c_min = float(t["confident_min_score"])
        a_min = float(t["ambiguous_min_score"])
        margin = float(t["min_margin"])
        if not (0.0 <= a_min <= c_min <= 1.0):
            raise ValueError(f"Invalid threshold ordering for '{strat}': ambiguous <= confident in [0,1]")
        if not (0.0 <= margin <= 1.0):
            raise ValueError(f"Invalid min_margin for '{strat}': must be in [0,1]")


def load_config(config_path: Path | str | None = None, project_root: Path | None = None) -> AppConfig:
    """Load and validate application configuration from JSON."""
    root = project_root.resolve() if project_root else PROJECT_ROOT
    cfg_path = Path(config_path).resolve() if config_path else (root / "config" / "settings.json")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    validate_raw_config(raw)

    proj = raw["project"]
    paths = raw["paths"]
    kb = raw["knowledge_base"]
    prep = raw["preprocessing"]
    ret = raw["retrieval"]
    tfidf = ret["tfidf"]
    sem = ret["semantic"]
    hyb = ret["hybrid"]
    conf = raw["confidence"]

    thresholds = {
        k: ThresholdConfig(
            confident_min_score=float(v["confident_min_score"]),
            ambiguous_min_score=float(v["ambiguous_min_score"]),
            min_margin=float(v["min_margin"]),
        )
        for k, v in conf["thresholds_by_strategy"].items()
    }

    return AppConfig(
        project_root=root,
        project_name=str(proj["name"]),
        subtitle=str(proj["subtitle"]),
        institution_name=str(proj["institution_name"]),
        institution_disclaimer=str(proj["institution_disclaimer"]),
        version=str(proj["version"]),
        knowledge_base_path=_resolve_path(root, paths["knowledge_base"]),
        kb_extension_example_path=_resolve_path(root, paths["kb_extension_example"]),
        dev_queries_path=_resolve_path(root, paths["dev_queries"]),
        test_queries_path=_resolve_path(root, paths["test_queries"]),
        cache_dir=_resolve_path(root, paths["cache_dir"]),
        results_dir=_resolve_path(root, paths["results_dir"]),
        figures_dir=_resolve_path(root, paths["figures_dir"]),
        mandatory_categories=tuple(kb["mandatory_categories"]),
        allowed_categories=tuple(kb["allowed_categories"]),
        required_fields=tuple(kb["required_fields"]),
        allowed_verification_statuses=tuple(kb["allowed_verification_statuses"]),
        lowercase=bool(prep["lowercase"]),
        unicode_normalization=str(prep["unicode_normalization"]),
        remove_stopwords=bool(prep["remove_stopwords"]),
        preserve_negations=bool(prep["preserve_negations"]),
        expand_abbreviations=bool(prep["expand_abbreviations"]),
        enable_spell_correction=bool(prep["enable_spell_correction"]),
        spell_max_edit_distance=int(prep["spell_max_edit_distance"]),
        spell_min_token_length=int(prep["spell_min_token_length"]),
        spell_similarity_threshold=float(prep["spell_similarity_threshold"]),
        default_strategy=str(ret["default_strategy"]),
        top_k=int(ret["top_k"]),
        tfidf_word_ngram_range=(int(tfidf["word_ngram_range"][0]), int(tfidf["word_ngram_range"][1])),
        tfidf_char_ngram_range=(int(tfidf["char_ngram_range"][0]), int(tfidf["char_ngram_range"][1])),
        tfidf_word_weight=float(tfidf["word_weight"]),
        tfidf_char_weight=float(tfidf["char_weight"]),
        tfidf_sublinear_tf=bool(tfidf["sublinear_tf"]),
        tfidf_max_features_word=int(tfidf["max_features_word"]),
        tfidf_max_features_char=int(tfidf["max_features_char"]),
        semantic_model_name=str(sem["model_name"]),
        semantic_batch_size=int(sem["batch_size"]),
        semantic_normalize_embeddings=bool(sem["normalize_embeddings"]),
        semantic_device=str(sem["device"]),
        hybrid_lexical_weight=float(hyb["lexical_weight"]),
        hybrid_semantic_weight=float(hyb["semantic_weight"]),
        hybrid_normalization=str(hyb["normalization"]),
        max_query_length=int(conf["max_query_length"]),
        min_query_length=int(conf["min_query_length"]),
        fallback_message=str(conf["fallback_message"]),
        clarification_message=str(conf["clarification_message"]),
        invalid_input_messages=dict(conf["invalid_input_messages"]),
        thresholds_by_strategy=thresholds,
    )
