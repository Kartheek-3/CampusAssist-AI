# AGENTS.md — CampusAssist AI Project Conventions & Continuation Guide

## 1. Project Overview
- **Project**: CampusAssist AI — Intelligent College Helpdesk Assistant (Assignment 1 of Farm to Plate VIDHYA 2026–2027 B.Tech Technical Screening).
- **Scope**: Assignment 1 ONLY. Do NOT implement Assignment 2.
- **Source of Truth**: `Vidhya_BTech_Assignment.pdf` takes precedence over any conflicting secondary instructions.

## 2. Core Technical Rules
1. Never use paid LLM APIs or external commercial inference services.
2. Never fabricate metrics, screenshots, test counts, or institutional facts.
3. Label fictional demonstration college data (`Horizon Institute of Technology (Fictional Demo College)`) clearly everywhere.
4. Keep lexical preprocessing (for TF-IDF) separate from semantic preprocessing (minimal normalization preserving context for Sentence Transformers).
5. Derive spell-correction vocabulary strictly from the knowledge base + domain terms; never silently overwrite acronyms, numbers, or unfamiliar valid words.
6. Cache semantic embeddings under `data/.cache/` and invalidate caches automatically when KB hash, preprocessing config, or model name changes.
7. Never silently fall back from semantic to TF-IDF: expose model availability explicitly in API responses and UI.
8. Keep `data/development_queries.csv` (tuning) strictly separate from `data/test_queries.csv` (final held-out reporting), with zero overlap with canonical KB questions or between splits.
9. Centralize all tunable parameters in `config/settings.json` loaded via `src/config.py`.
10. Sanitize/escape any user text before rendering; block empty, oversized (>500 chars), or HTML/script-injected inputs safely.

## 3. Architecture Summary
- `src/config.py`: Typed configuration loader (`AppConfig`) reading `config/settings.json`.
- `src/knowledge_base.py`: JSON KB loader, validator (schema, unique IDs, duplicates, categories, empty strings), and reload/extension helpers.
- `src/spell_corrector.py`: Controlled-vocabulary Levenshtein/Damerau-Levenshtein spell corrector built from KB tokens.
- `src/preprocessing.py`: Dual-track NLP pipeline (`preprocess_lexical`, `preprocess_semantic`) with Unicode normalization, negation preservation, abbreviation expansion, selective stop-word removal, and controlled spell correction.
- `src/retrieval/tfidf_engine.py`: Word (1,2) + char_wb (3,5) TF-IDF retriever with FAQ-level deduplication.
- `src/retrieval/semantic_engine.py`: `sentence-transformers/all-MiniLM-L6-v2` retriever with SHA-256 cache key invalidation and explicit availability/error reporting.
- `src/retrieval/hybrid_engine.py`: Weighted lexical + semantic score fusion with FAQ-level deduplication.
- `src/confidence.py`: Input validator + 4-state decision layer (`confident`, `ambiguous`, `unsupported`, `invalid`) using score threshold and top-2 margin.
- `src/assistant.py`: Orchestrator combining preprocessing, active retriever, confidence gate, latency tracking, and structured response dataclass.
- `src/evaluation.py`: Reproducible evaluator for retrieval metrics, fallback metrics, cold/warm/p95 latencies, and dev-split tuning.
- `app.py`: 4-page Streamlit web interface (Intelligent Helpdesk, Knowledge Base Explorer, Evaluation Dashboard, About & Methodology).

## 4. Environment & Commands (Windows)
- Virtual environment: `d:\CampusAssist-AI\.venv\Scripts\python.exe`
- Validate data: `.venv\Scripts\python.exe scripts\validate_data.py`
- Build index/cache: `.venv\Scripts\python.exe scripts\build_index.py`
- Run evaluation: `.venv\Scripts\python.exe scripts\run_evaluation.py`
- Run offline unit tests: `.venv\Scripts\python.exe -m pytest -m "not semantic"`
- Run all tests (including semantic model): `.venv\Scripts\python.exe -m pytest`
- Launch Streamlit UI: `.venv\Scripts\python.exe -m streamlit run app.py`

## 5. Git Checkpoints & Persistence
- Update `docs/STATUS.md` after every phase.
- Never commit `.venv/`, `data/.cache/`, model weights, or secrets.
