# CampusAssist-AI

**Intelligent College Helpdesk Assistant using NLP, TF-IDF, Sentence Transformers, hybrid retrieval, and confidence-aware response handling.**

CampusAssist-AI is a retrieval-based helpdesk for common college-service questions. It searches a structured FAQ knowledge base and returns a stored answer, asks the user to clarify a close match, or declines to answer when the stored information is insufficient. The demonstration institution and its policies, dates, fees, and contacts are fictional.

## Overview

The project addresses a college FAQ assignment: organize information across required service categories, handle varied query wording, rank relevant FAQs, provide confidence-aware responses, and evaluate retrieval on separate datasets. It includes a Streamlit interface, extensible JSON knowledge base, saved evaluation artifacts, automated tests, and a technical report.

This application retrieves stored content. It is not a generative language model and does not connect to student records or live college systems.

## Key Features

- Search a 160-entry FAQ knowledge base across 10 categories, including all six mandatory assignment categories.
- Normalize and preprocess queries on separate lexical and semantic retrieval tracks.
- Retrieve with word/character TF-IDF, Sentence Transformer embeddings, or weighted hybrid scoring.
- Apply a confidence-aware decision layer for confident, ambiguous, unsupported, and invalid inputs.
- Show stored answers, categories, scores, and up to three related FAQ matches.
- Explore and filter the knowledge base, inspect evaluation results, and review methodology in Streamlit.
- Extend FAQ data through JSON without changing retrieval code, subject to the documented schema.
- Run automated unit, integration, and evaluation-methodology tests.

## System Architecture

```text
User query
    |
    v
Input validation and preprocessing
    |                                      |
    v                                      v
TF-IDF lexical retrieval             Sentence Transformer
    |                                      |
    +------------ hybrid score fusion -----+
                          |
                          v
                Confidence decision
                 /       |        \
          confident   ambiguous   unsupported
              |           |            |
        stored answer  clarify       fallback
```

For `tfidf`, only lexical retrieval runs. For `semantic`, only the semantic retriever runs. For `hybrid`, both run and their scores are combined. Invalid inputs are rejected by input validation.

## Retrieval Strategies

### TF-IDF

Word and character n-gram TF-IDF representations rank FAQ formulations using cosine similarity.

### Semantic

The semantic retriever encodes FAQ formulations and the query with `sentence-transformers/all-MiniLM-L6-v2`, then ranks by cosine similarity. If model files are not cached locally, Sentence Transformers attempts to download them on first use; network access may be needed.

### Hybrid

The frozen hybrid score is:

```text
HybridScore = 0.3 × TFIDFScore + 0.7 × SemanticScore
```

Lexical matching can preserve exact terms, while semantic similarity can match paraphrases with different wording. The hybrid combines these signals; it does not change the confidence decision rules.

## NLP Preprocessing

The configured pipeline lowercases and Unicode-normalizes text, expands supported abbreviations, removes configured stop words while preserving negations, and applies controlled spelling correction (up to edit distance 2 for eligible tokens). The lexical and semantic tracks use their respective processed text paths. See `config/settings.json` and `src/preprocessing.py` for implementation details.

## Confidence-Aware Responses

The decision layer returns one of four states:

- **Confident:** present the leading stored FAQ answer.
- **Ambiguous:** present close matches and request more detail.
- **Unsupported:** explain that no reliable answer was found in the knowledge base.
- **Invalid:** ask for valid plain-text input within the configured length limits.

Thresholds are configurable. The frozen hybrid thresholds are:

| Decision setting | Hybrid value |
|---|---:|
| Confident minimum | 0.54 |
| Ambiguous minimum | 0.46 |
| Minimum top-result margin | 0.05 |

Scores indicate retrieval match strength; they are not calibrated probabilities.

## Knowledge Base

`data/knowledge_base.json` contains 160 fictional FAQs in 10 categories. The six required categories are Admissions, Academics, Placements, Scholarships, Examinations, and Campus Facilities. Entries include alternate question formulations and metadata. See [data/README.md](data/README.md) for the schema, provenance, and extension instructions; `data/sample_kb_extension.json` provides an example.

## Application Pages

- **Intelligent Helpdesk:** answers, categories, match scores, related FAQs, clarification, and unsupported-query fallback.
- **Knowledge Base Explorer:** browse, search, and filter FAQ entries.
- **Evaluation Dashboard:** inspect saved strategy comparisons and evaluation summaries.
- **About & Methodology:** review system design and evaluation approach.

## Screenshots

### Intelligent Helpdesk — confident answer

![Confident helpdesk response](screenshots/01_helpdesk_confident.png)

### Intelligent Helpdesk — ambiguous and unsupported queries

![Ambiguous and unsupported responses](screenshots/02_helpdesk_ambiguous_unsupported.png)

### Knowledge Base Explorer

![Knowledge Base Explorer](screenshots/03_kb_explorer.png)

### Evaluation Dashboard

![Evaluation Dashboard](screenshots/04_evaluation_dashboard.png)

### About & Methodology

![About and methodology page](screenshots/05_about_methodology.png)

## Installation

Requirements are pinned in `requirements.txt`. In Windows PowerShell:

```powershell
git clone https://github.com/jyothiswaroopsaikollipara-rgb/CampusAssist-AI.git
cd CampusAssist-AI
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The semantic retriever uses the pretrained model named above. If it is not already cached, the first semantic run may download model files.

## Running the Application

```powershell
python -m streamlit run app.py
```

Streamlit opens the application in a local browser. The sidebar shows the selected retrieval strategy and whether the semantic model initialized successfully.

## Example Queries

- **Confident:** `When are the sem exams?` - should retrieve the stored examination schedule information when the relevant FAQ is available.
- **Potentially ambiguous:** `Tell me about fees.` - may request clarification because multiple fee topics can match.
- **Unsupported:** `What is the current price of Bitcoin?` - should use the unsupported-query fallback.

Exact decisions depend on the current knowledge base, model files, and configured thresholds.

## Evaluation Methodology

```text
DEVELOPMENT SET
    -> tuning and model selection
FREEZE CONFIGURATION
OFFICIAL TEST SET
    -> final reporting only
INDEPENDENT CHALLENGE SET
    -> post-freeze robustness evaluation only
```

The Official Test Set and independent challenge set were not used to select the final model. The challenge set is an additional project robustness set, not a standardized external benchmark.

### Development Results

Hybrid was selected using development data and the documented selection objective.

| Strategy | Top-1 | Top-3 | MRR | Decision Accuracy | Unsupported Rejection |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 75.00% | 93.18% | 83.33% | 61.67% | 75.00% |
| Semantic | 93.18% | 100.00% | 96.21% | 81.67% | 75.00% |
| Hybrid | 95.45% | 100.00% | 97.35% | 88.33% | 87.50% |

### Official Test Results

Hybrid remained the default already selected on development data. Official test performance did not select the model.

| Strategy | Top-1 | Top-3 | MRR | Decision Accuracy | Unsupported Rejection |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 86.59% | 98.78% | 92.28% | 75.89% | 88.89% |
| Semantic | 95.12% | 98.78% | 96.95% | 83.93% | 66.67% |
| Hybrid | 95.12% | 98.78% | 96.95% | 84.82% | 88.89% |

### Independent Challenge Evaluation

| Strategy | Top-1 | Top-3 | MRR | Decision Accuracy | Unsupported Rejection |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 50.00% | 58.33% | 53.47% | 30.00% | 87.50% |
| Semantic | 83.33% | 95.83% | 89.58% | 72.50% | 100.00% |
| Hybrid | 70.83% | 95.83% | 83.33% | 50.00% | 100.00% |

Hybrid's incorrect accepted answer rate was 0.00%. Semantic performed better than Hybrid on several challenge metrics. The frozen model was not changed after observing these results because using challenge results for selection would compromise their reporting-only role.

### Key Findings

- Hybrid performed strongly on the Official Test Set, while remaining the development-selected default.
- Semantic retrieval improved paraphrase matching in these evaluations; lexical information also contributed useful signals.
- Hybrid retained strong Top-3 challenge retrieval and rejected all unsupported challenge queries, but its challenge decision accuracy was lower and ambiguity handling remains a limitation.
- A zero incorrect accepted-answer rate on the challenge set coincided with low answer acceptance; it should not be read as high overall coverage.

## Testing

The latest recorded full suite completed with **45 passed**. The latest recorded lightweight run after the knowledge-base display-path fix completed with **40 passed, 5 deselected**. These counts are recorded project results; tests are not claimed as rerun for this GitHub preparation.

```powershell
python -m pytest -m "not semantic"
python -m pytest
```

## Evaluation Commands

```powershell
python scripts/run_evaluation.py
python scripts/run_challenge_evaluation.py
```

The official runner performs development tuning/selection before reporting on the Official Test Set and regenerates files under `results/`. Its optional `--apply-tuned-config` flag writes the development-derived configuration. The challenge runner loads the frozen settings and writes separately under `results/challenge/` without tuning or changing configuration.

## Project Structure

```text
app.py
config/                 frozen settings
data/                   knowledge base and evaluation datasets
docs/                   report, error analysis, and disclosures
results/                official evaluation outputs and figures
results/challenge/      independent challenge outputs
screenshots/            final application screenshots
scripts/                evaluation and data utilities
src/                    application, preprocessing, and retrievers
tests/                  automated tests
requirements.txt
pytest.ini
```

## Technical Report and Error Analysis

- [Technical report (PDF)](docs/TECHNICAL_REPORT.pdf)
- [Technical report (Markdown)](docs/TECHNICAL_REPORT.md)
- [Error analysis](docs/ERROR_ANALYSIS.md)
- [Evaluation datasets and knowledge-base notes](data/README.md)

## AI Assistance and Reuse Disclosure

This repository includes existing and reused material that served as a starting point, followed by adaptation, evaluation, methodology correction, documentation, testing, and verification. It does not claim that the entire project was independently created from scratch. See [docs/AI_DISCLOSURE.md](docs/AI_DISCLOSURE.md) for details; existing Git provenance is retained.

## Limitations

- The college knowledge base contains fictional demonstration information; answers are limited to stored FAQ content.
- Coverage and wording in the knowledge base affect retrieval quality.
- Conservative thresholds can falsely reject answerable queries, and ambiguity handling is imperfect.
- Spelling correction has limits, especially for noisy text and abbreviations.
- Semantic retrieval depends on the pretrained model being available locally or downloadable.
- Challenge performance is lower than Official Test performance on several metrics; the challenge set is not a standardized external benchmark.
- This is a retrieval-based system, not a generative LLM, and it has no live student-system integration.

## Future Work

The following are ideas for future work, not implemented features: improve ambiguity detection and confidence calibration; evaluate on a larger independently authored dataset; expand institutional knowledge coverage; improve noisy-text handling; add multilingual support; and investigate feedback-guided FAQ expansion.

## Reproducibility

- Frozen configuration: `config/settings.json`
- Knowledge base and query datasets: `data/`
- Saved metrics, predictions, and plots: `results/`
- Challenge-only outputs: `results/challenge/`
- Test suite: `tests/`
- Technical report: `docs/TECHNICAL_REPORT.md` and `docs/TECHNICAL_REPORT.pdf`

## Demo Recording

The project demo recording is available in [`demo video/Campus Assist-AI.mp4`](<demo video/Campus Assist-AI.mp4>). The video is about 32.7 MB.

## License

No separate license file is provided. Review the provenance and licensing terms of existing/reused repository material before redistributing it.
