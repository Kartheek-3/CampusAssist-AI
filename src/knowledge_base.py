"""Knowledge base schema validation, loading, querying, and persistence."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import AppConfig


class KnowledgeBaseError(ValueError):
    """Raised when the knowledge base JSON fails structural or semantic validation."""


@dataclass(frozen=True)
class FAQEntry:
    """Single validated FAQ entry in the college helpdesk knowledge base."""

    faq_id: str
    question: str
    answer: str
    category: str
    alternative_questions: tuple[str, ...] = field(default_factory=tuple)
    tags: tuple[str, ...] = field(default_factory=tuple)
    source_reference: str = ""
    verification_status: str = "fictional_demo"

    def all_question_variants(self) -> tuple[str, ...]:
        """Return canonical question followed by alternative formulations."""
        return (self.question, *self.alternative_questions)

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry back to JSON-compatible dictionary."""
        return {
            "faq_id": self.faq_id,
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
            "alternative_questions": list(self.alternative_questions),
            "tags": list(self.tags),
            "source_reference": self.source_reference,
            "verification_status": self.verification_status,
        }


@dataclass(frozen=True)
class KBValidationReport:
    """Summary report produced when validating a knowledge base."""

    total_entries: int
    category_counts: dict[str, int]
    verification_counts: dict[str, int]
    mandatory_categories_present: tuple[str, ...]
    missing_mandatory_categories: tuple[str, ...]
    warnings: tuple[str, ...]
    content_hash: str


def _normalize_for_duplicate_check(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


class KnowledgeBase:
    """Validated collection of college helpdesk FAQ entries."""

    def __init__(
        self,
        entries: list[FAQEntry],
        metadata: dict[str, Any] | None = None,
        source_path: Path | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        self._entries: list[FAQEntry] = list(entries)
        self._by_id: dict[str, FAQEntry] = {e.faq_id: e for e in self._entries}
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.source_path: Path | None = source_path
        self.warnings: tuple[str, ...] = tuple(warnings or [])

    @property
    def entries(self) -> tuple[FAQEntry, ...]:
        """Immutable view of FAQ entries."""
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def get_by_id(self, faq_id: str) -> FAQEntry | None:
        """Retrieve a single FAQ entry by its unique ID."""
        return self._by_id.get(faq_id)

    def categories(self) -> dict[str, int]:
        """Return sorted category-wise FAQ counts."""
        counts = Counter(e.category for e in self._entries)
        return dict(sorted(counts.items(), key=lambda item: item[0]))

    def content_hash(self) -> str:
        """Compute deterministic SHA-256 hash over all FAQ entries for cache invalidation."""
        serialized = json.dumps(
            [e.to_dict() for e in self._entries],
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    def build_controlled_vocabulary(self) -> set[str]:
        """Extract domain vocabulary tokens from questions, alternatives, tags, and categories."""
        vocab: set[str] = set()
        for entry in self._entries:
            texts = [entry.question, *entry.alternative_questions, *entry.tags, entry.category]
            for text in texts:
                for token in re.findall(r"[a-zA-Z][a-zA-Z0-9'-]*", text.lower()):
                    cleaned = token.strip("'-")
                    if len(cleaned) >= 2:
                        vocab.add(cleaned)
        return vocab

    def search_entries(self, query: str = "", category: str | None = None) -> list[FAQEntry]:
        """Simple metadata/text explorer filter for the KB Explorer UI."""
        q_norm = query.strip().lower()
        results: list[FAQEntry] = []
        for entry in self._entries:
            if category and category != "All" and entry.category != category:
                continue
            if not q_norm:
                results.append(entry)
                continue
            haystack = " ".join(
                [
                    entry.faq_id,
                    entry.question,
                    entry.answer,
                    entry.category,
                    *entry.alternative_questions,
                    *entry.tags,
                    entry.source_reference,
                ]
            ).lower()
            if q_norm in haystack:
                results.append(entry)
        return results

    def add_entry(self, raw_entry: dict[str, Any], config: AppConfig) -> FAQEntry:
        """Validate and append a new FAQ entry in memory."""
        validated = _validate_single_entry(raw_entry, index=len(self._entries), config=config)
        if validated.faq_id in self._by_id:
            raise KnowledgeBaseError(f"Duplicate faq_id detected: '{validated.faq_id}'")

        norm_q = _normalize_for_duplicate_check(validated.question)
        for existing in self._entries:
            if _normalize_for_duplicate_check(existing.question) == norm_q:
                raise KnowledgeBaseError(
                    f"Duplicate canonical question detected for '{validated.faq_id}' "
                    f"(matches '{existing.faq_id}')"
                )

        self._entries.append(validated)
        self._by_id[validated.faq_id] = validated
        return validated

    def update_entry(self, faq_id: str, raw_entry: dict[str, Any], config: AppConfig) -> FAQEntry:
        """Validate and replace an existing FAQ entry in memory."""
        if faq_id not in self._by_id:
            raise KnowledgeBaseError(f"Cannot update missing faq_id: '{faq_id}'")
        validated = _validate_single_entry(raw_entry, index=0, config=config)
        if validated.faq_id != faq_id:
            raise KnowledgeBaseError(
                f"Updated entry faq_id '{validated.faq_id}' must match target '{faq_id}'"
            )
        norm_q = _normalize_for_duplicate_check(validated.question)
        for existing in self._entries:
            if existing.faq_id != faq_id and _normalize_for_duplicate_check(existing.question) == norm_q:
                raise KnowledgeBaseError(
                    f"Duplicate canonical question detected for '{faq_id}' "
                    f"(matches '{existing.faq_id}')"
                )
        idx = next(i for i, e in enumerate(self._entries) if e.faq_id == faq_id)
        self._entries[idx] = validated
        self._by_id[faq_id] = validated
        return validated

    def delete_entry(self, faq_id: str) -> FAQEntry:
        """Remove an entry by faq_id; prevents deleting the last remaining entry."""
        if faq_id not in self._by_id:
            raise KnowledgeBaseError(f"Cannot delete unknown faq_id: '{faq_id}'")
        if len(self._entries) <= 1:
            raise KnowledgeBaseError("Cannot delete the final remaining entry in the knowledge base")
        removed = self._by_id.pop(faq_id)
        self._entries = [e for e in self._entries if e.faq_id != faq_id]
        return removed

    def save(self, path: Path | str | None = None) -> Path:
        """Persist the knowledge base back to JSON cleanly."""
        target = Path(path) if path else self.source_path
        if target is None:
            raise KnowledgeBaseError("No output path specified for saving knowledge base")
        payload = {
            "metadata": self.metadata,
            "faqs": [e.to_dict() for e in self._entries],
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        return target

    def validation_report(self, config: AppConfig) -> KBValidationReport:
        """Generate a summary validation report for documentation and UI."""
        cat_counts = self.categories()
        ver_counts = dict(sorted(Counter(e.verification_status for e in self._entries).items()))
        present_mandatory = tuple(c for c in config.mandatory_categories if cat_counts.get(c, 0) > 0)
        missing_mandatory = tuple(c for c in config.mandatory_categories if cat_counts.get(c, 0) == 0)
        return KBValidationReport(
            total_entries=len(self._entries),
            category_counts=cat_counts,
            verification_counts=ver_counts,
            mandatory_categories_present=present_mandatory,
            missing_mandatory_categories=missing_mandatory,
            warnings=self.warnings,
            content_hash=self.content_hash(),
        )

    @classmethod
    def load(
        cls,
        path: Path | str,
        config: AppConfig,
        require_mandatory_categories: bool = True,
    ) -> "KnowledgeBase":
        """Load and strictly validate a JSON knowledge base file."""
        kb_path = Path(path)
        if not kb_path.exists():
            raise KnowledgeBaseError(f"Knowledge base file not found: {kb_path}")

        try:
            raw_text = kb_path.read_text(encoding="utf-8")
            raw_data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise KnowledgeBaseError(f"Invalid JSON in knowledge base '{kb_path}': {exc}") from exc

        if isinstance(raw_data, dict):
            metadata = raw_data.get("metadata", {})
            if not isinstance(metadata, dict):
                raise KnowledgeBaseError("'metadata' field must be a JSON object")
            raw_faqs = raw_data.get("faqs")
        elif isinstance(raw_data, list):
            metadata = {}
            raw_faqs = raw_data
        else:
            raise KnowledgeBaseError("Knowledge base root must be a JSON object with 'faqs' or a JSON array")

        if not isinstance(raw_faqs, list) or len(raw_faqs) == 0:
            raise KnowledgeBaseError("Knowledge base 'faqs' must be a non-empty list")

        entries: list[FAQEntry] = []
        seen_ids: set[str] = set()
        seen_questions: dict[str, str] = {}
        warnings: list[str] = []

        for idx, item in enumerate(raw_faqs):
            entry = _validate_single_entry(item, index=idx, config=config)
            if entry.faq_id in seen_ids:
                raise KnowledgeBaseError(f"Duplicate faq_id '{entry.faq_id}' at index {idx}")
            seen_ids.add(entry.faq_id)

            norm_q = _normalize_for_duplicate_check(entry.question)
            if norm_q in seen_questions:
                raise KnowledgeBaseError(
                    f"Duplicate canonical question at index {idx} ('{entry.faq_id}' duplicates '{seen_questions[norm_q]}')"
                )
            seen_questions[norm_q] = entry.faq_id

            # Detect duplicate variants within the same FAQ or colliding with canonical questions
            seen_alts: set[str] = set()
            for alt in entry.alternative_questions:
                norm_alt = _normalize_for_duplicate_check(alt)
                if norm_alt == norm_q or norm_alt in seen_alts:
                    warnings.append(f"{entry.faq_id}: redundant alternative question '{alt}'")
                seen_alts.add(norm_alt)

            entries.append(entry)

        present_categories = {e.category for e in entries}
        missing_mandatory = [c for c in config.mandatory_categories if c not in present_categories]
        if require_mandatory_categories and missing_mandatory:
            raise KnowledgeBaseError(
                f"Knowledge base is missing mandatory categories: {', '.join(missing_mandatory)}"
            )
        if missing_mandatory:
            warnings.append(f"Missing mandatory categories: {', '.join(missing_mandatory)}")

        return cls(entries=entries, metadata=metadata, source_path=kb_path, warnings=warnings)


def _validate_single_entry(item: Any, index: int, config: AppConfig) -> FAQEntry:
    """Validate all schema rules for a single FAQ dictionary."""
    if not isinstance(item, dict):
        raise KnowledgeBaseError(f"FAQ entry at index {index} must be a JSON object")

    for req_field in config.required_fields:
        if req_field not in item:
            raise KnowledgeBaseError(f"FAQ entry at index {index} is missing required field '{req_field}'")

    faq_id = str(item["faq_id"]).strip()
    question = str(item["question"]).strip()
    answer = str(item["answer"]).strip()
    category = str(item["category"]).strip()
    source_reference = str(item["source_reference"]).strip()
    verification_status = str(item["verification_status"]).strip()

    if not faq_id:
        raise KnowledgeBaseError(f"FAQ entry at index {index} has empty 'faq_id'")
    if not re.match(r"^[A-Za-z0-9_-]+$", faq_id):
        raise KnowledgeBaseError(
            f"FAQ '{faq_id}' at index {index} has invalid ID format (allowed: alphanumeric, _, -)"
        )
    if not question:
        raise KnowledgeBaseError(f"FAQ '{faq_id}' has an empty 'question'")
    if not answer:
        raise KnowledgeBaseError(f"FAQ '{faq_id}' has an empty 'answer'")
    if category not in config.allowed_categories:
        raise KnowledgeBaseError(
            f"FAQ '{faq_id}' has unsupported category '{category}'. "
            f"Allowed: {', '.join(config.allowed_categories)}"
        )
    if not source_reference:
        raise KnowledgeBaseError(f"FAQ '{faq_id}' has an empty 'source_reference'")
    if verification_status not in config.allowed_verification_statuses:
        raise KnowledgeBaseError(
            f"FAQ '{faq_id}' has invalid verification_status '{verification_status}'. "
            f"Allowed: {', '.join(config.allowed_verification_statuses)}"
        )

    raw_alts = item["alternative_questions"]
    if not isinstance(raw_alts, list):
        raise KnowledgeBaseError(f"FAQ '{faq_id}' field 'alternative_questions' must be a list")
    alts: list[str] = []
    for alt in raw_alts:
        if not isinstance(alt, str) or not alt.strip():
            raise KnowledgeBaseError(f"FAQ '{faq_id}' contains an empty or non-string alternative question")
        alts.append(alt.strip())

    raw_tags = item["tags"]
    if not isinstance(raw_tags, list):
        raise KnowledgeBaseError(f"FAQ '{faq_id}' field 'tags' must be a list")
    tags: list[str] = []
    for tag in raw_tags:
        if not isinstance(tag, str) or not tag.strip():
            raise KnowledgeBaseError(f"FAQ '{faq_id}' contains an empty or non-string tag")
        tags.append(tag.strip().lower())

    return FAQEntry(
        faq_id=faq_id,
        question=question,
        answer=answer,
        category=category,
        alternative_questions=tuple(alts),
        tags=tuple(tags),
        source_reference=source_reference,
        verification_status=verification_status,
    )
