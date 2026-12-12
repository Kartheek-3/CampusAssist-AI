"""Validate knowledge base, sample extension, and dev/test evaluation datasets."""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.evaluation import load_evaluation_queries
from src.knowledge_base import KnowledgeBase


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def main() -> int:
    config = load_config()
    kb = KnowledgeBase.load(config.knowledge_base_path, config)
    report = kb.validation_report(config)
    print(f"KB loaded: {report.total_entries} FAQs, hash={report.content_hash[:12]}")
    print("Category counts:", report.category_counts)
    if report.missing_mandatory_categories:
        print("ERROR: Missing mandatory categories:", report.missing_mandatory_categories)
        return 1
    if report.warnings:
        print("KB warnings:", report.warnings)

    # Validate KB extension example
    import json

    ext_raw = json.loads(config.kb_extension_example_path.read_text(encoding="utf-8"))
    ext_entries = ext_raw.get("entries", [])
    for item in ext_entries:
        kb.add_entry(item, config)
    print(f"Extension validated cleanly (+{len(ext_entries)} entry -> {len(kb)} total)")

    # Reload clean base KB to validate query splits against base KB
    base_kb = KnowledgeBase.load(config.knowledge_base_path, config)
    kb_ids = {e.faq_id for e in base_kb.entries}
    canonical_norm = {_norm(e.question): e.faq_id for e in base_kb.entries}
    alt_norm = {_norm(v): e.faq_id for e in base_kb.entries for v in e.alternative_questions}

    dev = load_evaluation_queries(config.dev_queries_path)
    test = load_evaluation_queries(config.test_queries_path)
    print(f"Dev queries: {len(dev)} | Test queries: {len(test)} | Total: {len(dev) + len(test)}")

    errors: list[str] = []
    seen_dev: dict[str, str] = {}
    seen_test: dict[str, str] = {}

    for label, rows, seen in [("dev", dev, seen_dev), ("test", test, seen_test)]:
        ids_seen: set[str] = set()
        for row in rows:
            if row.query_id in ids_seen:
                errors.append(f"[{label}] Duplicate query_id: {row.query_id}")
            ids_seen.add(row.query_id)

            nq = _norm(row.query_text)
            if nq in seen:
                errors.append(f"[{label}] Duplicate query text '{row.query_id}' == '{seen[nq]}'")
            seen[nq] = row.query_id

            if nq in canonical_norm:
                errors.append(
                    f"[{label}] Query '{row.query_id}' copies canonical KB question '{canonical_norm[nq]}'"
                )
            if nq in alt_norm:
                errors.append(
                    f"[{label}] Query '{row.query_id}' copies alternative KB question '{alt_norm[nq]}'"
                )

            for fid in row.expected_faq_ids:
                if fid not in kb_ids:
                    errors.append(f"[{label}] Query '{row.query_id}' references unknown FAQ '{fid}'")

            if row.expected_decision in {"confident", "ambiguous"} and not row.expected_faq_ids:
                errors.append(f"[{label}] Query '{row.query_id}' missing expected_faq_ids")

            if row.expected_category and row.expected_category not in config.allowed_categories:
                errors.append(
                    f"[{label}] Query '{row.query_id}' invalid category '{row.expected_category}'"
                )

    overlap = set(seen_dev.keys()) & set(seen_test.keys())
    for nq in overlap:
        errors.append(f"Cross-split overlap between {seen_dev[nq]} and {seen_test[nq]}")

    if errors:
        print("VALIDATION ERRORS:")
        for err in errors:
            print(" -", err)
        return 1

    print("SUCCESS: Zero duplicates, zero KB-copy leaks, zero cross-split overlap.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
