# CampusAssist AI — Intelligent College Helpdesk Assistant

> **Important Institutional Disclaimer**: This demonstration system uses a clearly labelled fictional institution — **Horizon Institute of Technology (Fictional Demo College)** (`verification_status: "fictional_demo"`). No real college fees, dates, cutoffs, or placement statistics are represented as verified institutional facts.

CampusAssist AI is an end-to-end Python NLP helpdesk assistant built for **Assignment 1** of the **Farm to Plate | VIDHYA 2026–2027 B.Tech Technical Screening**. It answers student queries across 10 college service categories without paid LLM APIs, understands paraphrases, abbreviations, and minor spelling errors, surfaces ambiguity through clarification choices, and safely abstains on unsupported or out-of-scope queries.

---

## Key Features
- **Extensible Validated Knowledge Base**: `160` distinct FAQ entries (`640` question formulations) across all `6` mandatory assignment categories plus `4` extended campus service categories (`data/knowledge_base.json`). New entries can be added via JSON or the Knowledge Base Explorer UI without editing core Python code.
- **Dual-Track NLP Preprocessing**: Separate lexical preprocessing (Unicode NFKC normalization, contraction expansion, negation preservation, campus abbreviation expansion, KB-derived Damerau-Levenshtein spell correction, selective stop-word removal) and context-preserving semantic preprocessing.
- **Three Benchmarked Retrieval Engines**:
  - **Model A (Lexical)**: Scikit-learn TF-IDF (`word (1,2)` + `char_wb (3,5)`) fitted exclusively on the knowledge base.
  - **Model B (Semantic)**: Pretrained `sentence-transformers/all-MiniLM-L6-v2` with SHA-256 cache invalidation (`data/.cache/`) and explicit unavailability reporting.
  - **Model C (Hybrid — Selected Default)**: Dev-tuned fusion (`0.3 × lexical + 0.7 × semantic`) with FAQ-level deduplication so top-3 candidates are always distinct FAQs.
- **4-State Confidence & Safety Layer**: Distinguishes `confident`, `ambiguous`, `unsupported`, and `invalid` inputs; blocks empty/oversized/HTML-XSS inputs and adversarial prompt-injection attempts without displaying irrelevant FAQ suggestions.
- **4-Page Streamlit Web App**: *Intelligent Helpdesk*, *Knowledge Base Explorer*, *Evaluation Dashboard* (Plotly charts driven strictly by saved `results/` files), and *About & Methodology*.

---

## System Architecture

```text
User Query
  └─> Input Validation, XSS & Prompt-Injection Guard (src/confidence.py)
        ├─> Lexical Track ──> Model A: TF-IDF (Word 1-2 + Char 3-5)
        ├─> Semantic Track ─> Model B: all-MiniLM-L6-v2 (SHA-256 Cached)
        └─> Model C: Hybrid Fusion (0.3 * lexical + 0.7 * semantic)
              └─> FAQ-Level Top-3 Deduplication -> Confidence & Margin Gate
                    ├─> Confident: Best Answer + Category + Score + Top-3 + Source
                    ├─> Ambiguous: Top-3 Clickable Clarification Choices
                    └─> Unsupported / Invalid: Safe Abstention
```

---

## Technology Stack
- **Language**: Python 3.14.5
- **NLP & ML**: `scikit-learn==1.10.0`, `sentence-transformers==6.3.0`, `torch==2.15.0`, `transformers==5.27.1`, `rapidfuzz==3.14.7`, `nltk==3.10.4`
- **Data & Analytics**: `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`, `jsonschema==4.26.0`
- **UI & Visualization**: `streamlit==1.68.0`, `plotly==7.2.0`, `matplotlib==3.11.2`, `fpdf2==2.9.0`
- **Testing**: `pytest==9.2.0`, `pytest-cov==7.1.0`

---

## Repository Structure

```text
CampusAssist-AI/
├── app.py                          # 4-page Streamlit web interface
├── config/settings.json            # Centralized paths, weights & dev-tuned thresholds
├── data/
│   ├── knowledge_base.json         # 160 fictional demo FAQs across 10 categories
│   ├── sample_kb_extension.json    # Sample CAM-901 extension demonstrating zero-code updates
│   ├── development_queries.csv     # 60 tuning queries (dev split)
│   ├── test_queries.csv            # 112 held-out evaluation queries (test split)
│   └── README.md                   # Dataset & leakage-prevention documentation
├── src/
│   ├── config.py                   # Typed AppConfig loader & validator
│   ├── knowledge_base.py           # JSON KB loader, validator & mutation helpers
│   ├── spell_corrector.py          # Controlled KB-vocabulary spell corrector
│   ├── preprocessing.py            # Dual-track lexical + semantic preprocessor
│   ├── retrieval/                  # TF-IDF, Semantic, and Hybrid retrievers
│   ├── confidence.py               # Input validator, prompt-injection guard & 4-state gate
│   ├── assistant.py                # End-to-end HelpdeskAssistant orchestrator
│   └── evaluation.py               # Reproducible metrics & dev-split tuner
├── scripts/
│   ├── validate_data.py            # KB schema & split-overlap leakage validator
│   ├── build_index.py              # Precompute TF-IDF & cached semantic embeddings
│   ├── run_evaluation.py           # Run dev tuning + held-out benchmark & plots
│   ├── capture_screenshots.py      # Headless Chrome live UI screenshot capture
│   └── export_technical_report_pdf.py
├── tests/                          # 42 Pytest tests (37 offline unit + 5 semantic integration)
├── results/                        # Saved metrics.json, predictions.csv, model_comparison.csv, figures/
├── docs/                           # Technical Report (MD + PDF), Architecture, Evaluation, Error Analysis, Interview Prep (45 Q&A), Demo Script
└── screenshots/                    # Live Streamlit execution screenshots
```

---

## Dataset Summary
- **Knowledge Base**: `160` FAQs (`Admissions`: 18, `Academics`: 18, `Placements`: 18, `Scholarships`: 18, `Examinations`: 18, `Campus Facilities`: 18, `Library Services`: 13, `Hostel and Transportation`: 13, `Student Support`: 13, `Administrative Services`: 13).
- **Evaluation Splits**: `60` development queries + `112` held-out test queries = `172` total queries covering `ordinary`, `paraphrase`, `spelling_abbrev`, `ambiguous`, and `unsupported` categories. Zero duplicate queries and zero overlap with canonical or alternative KB questions (`scripts/validate_data.py`).

---

## Setup & Execution (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Validate datasets & build cached indices (downloads all-MiniLM-L6-v2 on first run)
.venv\Scripts\python.exe scripts\validate_data.py
.venv\Scripts\python.exe scripts\build_index.py

# 4. Run evaluation (generates results/metrics.json, CSVs, and figures)
.venv\Scripts\python.exe scripts\run_evaluation.py

# 5. Run automated tests
.venv\Scripts\python.exe -m pytest -m "not semantic"   # Fast offline unit suite
.venv\Scripts\python.exe -m pytest                     # Full suite incl. real semantic model

# 6. Launch Streamlit web application
.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Actual Held-Out Test Results (`N = 112`, Answerable `N = 82`)

| Retrieval Model | Top-1 Acc | Top-3 Acc | MRR | Decision Acc | Unsup. Rejection | Unsup. F1 | Warm Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A: TF-IDF** | 86.59% | 98.78% | 0.9228 | 75.89% | 88.89% | 0.8421 | **6.14 ms** |
| **Model B: Semantic (`all-MiniLM-L6-v2`)** | **95.12%** | **98.78%** | **0.9695** | 83.93% | 66.67% | 0.8000 | 24.32 ms |
| **Model C: Hybrid (`0.3 lex + 0.7 sem`)** | **95.12%** | **98.78%** | **0.9695** | **84.82%** | **88.89%** | **0.9143** | 33.44 ms |

- **Incorrect Answer Rate Among Accepted Queries (Hybrid)**: **1.35%** (`1 / 74` accepted queries).
- See [EVALUATION_REPORT.md](file:///d:/CampusAssist-AI/docs/EVALUATION_REPORT.md) and [ERROR_ANALYSIS.md](file:///d:/CampusAssist-AI/docs/ERROR_ANALYSIS.md) for full breakdowns and 12 analyzed cases.

---

## Live Application Screenshots

| Intelligent Helpdesk (Confident) | Ambiguous & Safe Fallback |
| :---: | :---: |
| ![Helpdesk Confident](screenshots/01_helpdesk_confident.png) | ![Ambiguous and Unsupported](screenshots/02_helpdesk_ambiguous_unsupported.png) |

| Knowledge Base Explorer | Evaluation Dashboard |
| :---: | :---: |
| ![KB Explorer](screenshots/03_kb_explorer.png) | ![Evaluation Dashboard](screenshots/04_evaluation_dashboard.png) |

---

## Limitations & Future Improvements
- **Limitations**: Uses fictional demonstration institutional facts; single-turn stateless retrieval (no multi-turn dialogue state); cannot answer live personalized queries (e.g., individual attendance or fee ledger status); evaluation queries were authored alongside the project.
- **Future Work**: Add an action-intent classifier for imperative requests (`"pay my tuition fee"`), FAISS approximate nearest neighbor indexing for 10,000+ FAQs, Platt/isotonic probability calibration, and read-only authenticated ERP integration.

---

## Documentation Index
- [Technical Report (Markdown)](file:///d:/CampusAssist-AI/docs/TECHNICAL_REPORT.md) | [Technical Report (PDF)](file:///d:/CampusAssist-AI/docs/TECHNICAL_REPORT.pdf)
- [Requirements Traceability Matrix](file:///d:/CampusAssist-AI/docs/REQUIREMENTS_TRACEABILITY.md)
- [System Architecture](file:///d:/CampusAssist-AI/docs/ARCHITECTURE.md)
- [Evaluation Report](file:///d:/CampusAssist-AI/docs/EVALUATION_REPORT.md) & [Error Analysis](file:///d:/CampusAssist-AI/docs/ERROR_ANALYSIS.md)
- [Technical Interview Preparation (45 Q&As)](file:///d:/CampusAssist-AI/docs/INTERVIEW_PREPARATION.md)
- [Demo Recording Script](file:///d:/CampusAssist-AI/docs/DEMO_SCRIPT.md)
- [AI Disclosure & External References](file:///d:/CampusAssist-AI/docs/AI_DISCLOSURE.md)
