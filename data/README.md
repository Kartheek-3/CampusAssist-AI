# Dataset Documentation — CampusAssist AI

## 1. Fictional Demonstration College Notice
All entries in `knowledge_base.json` represent a clearly labelled fictional demonstration institution:
**Horizon Institute of Technology (Fictional Demo College)**.
No real university's placement statistics, fees, dates, or institutional policies are claimed as verified facts (`verification_status: "fictional_demo"`).

## 2. Knowledge Base (`data/knowledge_base.json`)
- **Total entries**: 160 distinct FAQ entries.
- **Categories (10)**:
  - Mandatory 6 (per `Vidhya_BTech_Assignment.pdf`): `Admissions` (18), `Academics` (18), `Placements` (18), `Scholarships` (18), `Examinations` (18), `Campus Facilities` (18).
  - Extended 4: `Library Services` (13), `Hostel and Transportation` (13), `Student Support` (13), `Administrative Services` (13).
- **Schema per entry**:
  - `faq_id`: Unique identifier (`ADM-001`, etc.)
  - `question`: Canonical question
  - `answer`: Authoritative demo answer
  - `category`: One of the 10 validated categories
  - `alternative_questions`: List of alternative wording formulations
  - `tags`: Lowercase topical tags
  - `source_reference`: Fictional policy/handbook section reference
  - `verification_status`: `fictional_demo` | `verified_official` | `needs_review`

## 3. Sample Knowledge Base Extension (`data/sample_kb_extension.json`)
Demonstrates adding a new FAQ (`CAM-901`) and rebuilding indices without altering any code under `src/` or `app.py`.

## 4. Evaluation Splits (`development_queries.csv` & `test_queries.csv`)
- **Development Split (`data/development_queries.csv`)**: 60 queries used strictly for tuning hybrid weights, preprocessing rules, and confidence thresholds.
- **Held-Out Test Split (`data/test_queries.csv`)**: 112 queries reserved exclusively for final evaluation reporting.
- **Total Evaluation Queries**: 172 queries (exceeding the official minimum of 30).
- **Query Types**: `ordinary`, `paraphrase`, `spelling_abbrev`, `ambiguous`, and `unsupported` (including both non-college out-of-domain queries and college-looking unsupported/prompt-injection queries).
- **Leakage Prevention**: Verified programmatically via `scripts/validate_data.py` so zero canonical KB questions appear in either split and zero queries overlap between `development_queries.csv` and `test_queries.csv`.
- **Construction Limitation & User Extension**: Because these queries were manually/AI-assisted authored alongside the fictional KB, students/reviewers can append independent queries to `test_queries.csv` (matching the CSV schema) and re-run `scripts/validate_data.py` and `scripts/run_evaluation.py` to verify generalization on unseen human questions.
