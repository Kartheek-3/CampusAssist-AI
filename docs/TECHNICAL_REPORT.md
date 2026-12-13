# Intelligent College Helpdesk Assistant

## 1. Problem Statement

College offices receive repeated questions about admissions, academic processes, placements, scholarships, examinations, and campus services. Exact keyword lookup can miss paraphrases and informal student wording, while a match system also needs to recognize when the available FAQ evidence is weak or ambiguous. This project implements a retrieval-based helpdesk for Assignment 1 of the Farm to Plate | VIDHYA technical screening.

The knowledge base represents Horizon Institute of Technology, a fictional demonstration college. The stored institutional details are not verified facts about a real college.

## 2. Objectives

- Store question-answer content separately from core application logic.
- Normalize common wording variation, selected abbreviations, and minor spelling errors.
- Compare lexical, semantic, and hybrid FAQ retrieval.
- Return an answer when evidence is sufficient, clarify ambiguous matches, and abstain when no reliable match is found.
- Provide an interactive application, measurable evaluation, and analysis of incorrect responses.

## 3. System Requirements

The project uses Python and the pinned dependencies in requirements.txt. Scikit-learn supports TF-IDF, Sentence Transformers and PyTorch support semantic embeddings, Streamlit provides the interface, and pytest provides automated tests. The configured semantic model is sentence-transformers/all-MiniLM-L6-v2. Its weights must be available locally or downloaded on first use.

The assignment brief asks for at least 50 question-answer pairs across the six named college categories, extensible data storage, NLP preprocessing, TF-IDF/cosine similarity or sentence embeddings, top-three matches, configurable confidence/fallback, an application, evaluation, error analysis, and documentation. The current repository includes each of these elements.

## 4. Knowledge Base

The source is data/knowledge_base.json, a JSON document with 160 FAQ entries. Every entry has a unique FAQ ID, canonical question, answer, category, alternative formulations, tags, source reference, and verification status. The content is fictional demonstration material.

| Category | FAQ entries |
|---|---:|
| Admissions | 18 |
| Academics | 18 |
| Placements | 18 |
| Scholarships | 18 |
| Examinations | 18 |
| Campus Facilities | 18 |
| Library Services | 13 |
| Hostel and Transportation | 13 |
| Student Support | 13 |
| Administrative Services | 13 |
| **Total** | **160** |

The first six categories cover the assignment's required areas. The other four extend the helpdesk scope. Each FAQ has one canonical and three alternative question formulations, for 640 indexed question formulations. The validator checks required fields, unique IDs, categories, and required category coverage.

The Knowledge Base Explorer can validate an added FAQ and rebuild in-memory indices; the user can choose whether to save it to the JSON file. data/sample_kb_extension.json demonstrates the entry format.

## 5. System Architecture

~~~text
User query
    |
    v
Input validation and prompt-injection checks
    |
    v
Unicode normalization and dual-track preprocessing
    |                                  |
    v                                  v
TF-IDF retrieval                  Sentence embeddings
    |                                  |
    +--------- optional hybrid score fusion
                        |
                        v
            Confidence and margin decision
             /              |              \
        confident        ambiguous       unsupported
            |                 |                |
      stored FAQ answer   clarification      fallback
~~~

src/assistant.py coordinates input handling, preprocessing, the selected retriever, the confidence layer, and response formatting. The Streamlit interface displays the answer, category, similarity score, and relevant candidates when appropriate.

## 6. NLP Preprocessing

src/preprocessing.py normalizes Unicode using the configured NFKC form, normalizes smart punctuation, removes control characters, collapses whitespace, and tokenizes words while retaining internal apostrophes and hyphens.

The preprocessor expands listed contractions and campus abbreviations. It applies a controlled-vocabulary Damerau-Levenshtein correction using words derived from the knowledge base. Current settings use a maximum edit distance of 2, minimum token length of 4, and normalized similarity threshold of 0.80. Existing KB words, protected technical terms, negations, uppercase acronyms, and common English terms are protected from correction.

The lexical representation selectively removes stop words while preserving negation. The semantic representation retains more of the normalized sentence context and word order. This separation supplies concise lexical features without discarding context from the embedding input. These steps can help with common variations but do not guarantee correction of every typo or abbreviation.

## 7. Retrieval Methods

### TF-IDF

src/retrieval/tfidf_engine.py builds word n-gram features with range 1-2 and character-within-word n-grams with range 3-5 from the FAQ question formulations. The word and character vector spaces are scaled using the configured 0.65 and 0.35 weights, then combined. Cosine similarity ranks FAQ formulations; the highest-scoring variant per FAQ ID is kept so the returned list contains distinct FAQs.

### Semantic Retrieval

src/retrieval/semantic_engine.py encodes the question formulations with sentence-transformers/all-MiniLM-L6-v2 and uses cosine similarity between normalized query and FAQ embeddings. The embeddings cache is stored under data/.cache and keyed to the knowledge-base content, preprocessing signature, and configured model name. The retriever first attempts local model loading and then allows the library's normal model resolution. Model-load failures are exposed through availability status and error information.

### Hybrid Retrieval

src/retrieval/hybrid_engine.py combines the clipped lexical and semantic scores:

~~~text
HybridScore = 0.3 × TFIDFScore + 0.7 × SemanticScore
~~~

The 0.3/0.7 weights were selected using the Development Set. If the semantic model is unavailable, the implementation explicitly reports TF-IDF fallback instead of labeling lexical-only results as semantic or hybrid.

Cosine and fused scores represent similarity to stored FAQ formulations; they are not calibrated probabilities that an answer is correct.

## 8. Confidence Decision Layer

src/confidence.py checks input length and unsafe markup and applies prompt-injection pattern checks. Invalid input receives an invalid response. For retrieval results, the layer uses the top score, second score, and their margin:

- Below the strategy's ambiguous minimum: unsupported fallback.
- At or above the confident minimum and with only one candidate, a sufficient margin, or a score of at least 0.85: confident answer.
- Otherwise: ambiguous response with clarification candidates.
- A top score of at least 0.85 bypasses the minimum-margin check.

| Strategy | Confident minimum | Ambiguous minimum | Minimum margin |
|---|---:|---:|---:|
| TF-IDF | 0.42 | 0.34 | 0.02 |
| Semantic | 0.50 | 0.42 | 0.02 |
| Hybrid | 0.54 | 0.46 | 0.05 |

The values are loaded from config/settings.json. Matching scores are not probabilities.

## 9. Application Interface

app.py provides four Streamlit pages:

1. **Intelligent Helpdesk** — chat-style query entry, response state, answer/category/score, and clarification choices.
2. **Knowledge Base Explorer** — category counts, search and filtering, FAQ details, validation, optional addition, and index rebuild.
3. **Evaluation Dashboard** — official saved metrics, model comparison, visualizations, and prediction discrepancies.
4. **About & Methodology** — system overview and methodology notes.

The sidebar provides a strategy selector. Semantic and Hybrid choices are disabled when the semantic model is unavailable, with an explicit status message. This report does not use inherited screenshots as evidence.

## 10. Evaluation Methodology

The Development Set contains 60 queries. Hybrid weights are swept on answerable development queries; confidence thresholds are tuned per strategy using development queries. Model selection then compares the tuned strategies on development metrics.

The existing selection objective is:

~~~text
0.40 × Top-1 Accuracy
+ 0.25 × MRR
+ 0.25 × Decision Accuracy
+ 0.10 × Unsupported Rejection
~~~

Ties use lower Incorrect Answer Rate and then Hybrid. Development selects Hybrid with objective 0.933500. The chosen configuration is frozen before loading the Official Test Set. Official test metrics are final reporting only and do not select the strategy.

The Independent Challenge Set was created separately after freezing the configuration. It is an additional reporting-only robustness evaluation, not an external human benchmark; its results did not change model configuration or select another strategy.

Top-1 Accuracy, Top-3 Accuracy, and MRR use answerable queries. Decision Accuracy uses all queries. Unsupported Rejection measures correct unsupported classifications. Incorrect Answer Rate is the proportion of accepted answerable queries whose Top-1 FAQ is incorrect.

## 11. Development Results

| Strategy | Top-1 | Top-3 | MRR | Decision Accuracy | Unsupported Rejection | Selection objective |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 75.00% | 93.18% | 83.33% | 61.67% | 75.00% | 0.737500 |
| Semantic | 93.18% | 100.00% | 96.21% | 81.67% | 75.00% | 0.892420 |
| Hybrid | 95.45% | 100.00% | 97.35% | 88.33% | 87.50% | 0.933500 |

Hybrid was selected because it had the highest development selection objective, not because of its Official Test or challenge performance.

## 12. Official Test Results

The Official Test Set contains 112 queries, including 82 answerable queries. It was evaluated after development tuning and selection were complete.

| Strategy | Top-1 | Top-3 | MRR | Decision Accuracy | Unsupported Rejection | Incorrect Answer Rate |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 86.59% | 98.78% | 92.28% | 75.89% | 88.89% | 10.77% |
| Semantic | 95.12% | 98.78% | 96.95% | 83.93% | 66.67% | 3.85% |
| Hybrid | 95.12% | 98.78% | 96.95% | 84.82% | 88.89% | 1.35% |

These are reporting metrics only. They did not select the model. See results/metrics.json and results/model_comparison.csv for machine-readable official output.

## 13. Independent Challenge Evaluation

The challenge set contains 40 queries: 20 ordinary answerable paraphrases, 4 additional typo/abbreviation answerable queries, 8 ambiguous queries, and 8 unsupported queries. The 24 answerable queries include the typo subset. It covers all six required assignment categories and additional helpdesk topics.

| Strategy | Top-1 | Top-3 | MRR | Decision Accuracy | Unsupported Rejection | Incorrect Answer Rate |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 50.00% | 58.33% | 53.47% | 30.00% | 87.50% | 33.33% |
| Semantic | 83.33% | 95.83% | 89.58% | 72.50% | 100.00% | 5.56% |
| Hybrid | 70.83% | 95.83% | 83.33% | 50.00% | 100.00% | 0.00% |

Semantic outperformed Hybrid on several challenge measures. Hybrid's breakdown was:

| Subset | Count | Result |
|---|---:|---|
| Answerable, including typos | 24 | Top-1 70.83%; Top-3 95.83%; Decision Accuracy 41.67%; answer acceptance 41.67%; Incorrect Answer Rate among accepted 0% |
| Ambiguous | 8 | Correctly handled 25% (2/8) |
| Unsupported | 8 | Correctly rejected 100% (8/8) |
| Typo/abbreviation answerable subset | 4 | Top-1 50%; Top-3 75%; Decision Accuracy 25% |

The challenge evaluation showed lower results than the Official Test Set on multiple Hybrid metrics. Its 0% Incorrect Answer Rate among accepted answerable queries coexists with low answer acceptance; it does not mean the system answered every challenge query correctly. Hybrid remains selected because selection was frozen using development data. Selecting Semantic after inspecting challenge results would repurpose the challenge set for model selection.

## 14. Error Analysis

On the Official Test Set, Hybrid's Top-1 retrieval errors occurred on TEST-006, TEST-016, TEST-046, and TEST-071. It also had threshold-related abstentions, ambiguous-state mistakes, and two unsupported-state mistakes. The machine-readable cases are in results/predictions.csv and results/predictions_all_models.csv.

On the Independent Challenge Set, Hybrid produced 20 incorrect outcomes under the evaluation rule: answerable queries require the expected Top-1 FAQ and confident state; ambiguous and unsupported queries require the expected state. Many challenge failures were false rejections. In several, the expected FAQ ranked first but fell below the frozen ambiguous minimum. Ambiguous handling was the largest decision weakness. Representative cases and proposed future work are in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

## 15. Testing

The latest recorded full automated test run was 45 passed, including real semantic integration tests. This documentation-only pass did not rerun tests or evaluation.

## 16. Limitations

- The knowledge base describes a fictional demonstration college, and all responses are limited to its stored entries.
- Retrieval performance depends on FAQ coverage and wording.
- Fixed confidence thresholds can reject a relevant FAQ or accept an ambiguous one.
- Ambiguity detection remains limited; the challenge set correctly classified 2 of 8 ambiguous queries for Hybrid.
- Difficult spelling and abbreviation inputs can reduce retrieval quality; Hybrid challenge Top-1 for the four typo queries was 50%.
- Semantic retrieval depends on the pretrained embedding model being locally available or downloadable.
- The Independent Challenge Set results were lower than the Official Test results for several measures. It is a useful robustness check but not a standardized external benchmark.
- Development and Official Test queries were created alongside the project knowledge base, which limits claims of external generalization.
- The architecture is retrieval-based, with no generative language model, multi-turn memory, or live institutional record access.

## 17. Future Improvements

Future work may evaluate improved ambiguity detection, confidence calibration, and spelling/abbreviation handling using newly collected development data. A larger human-authored institutional knowledge base and a separately designed external evaluation set would improve coverage and generalization evidence. These proposals were not implemented or applied to the challenge results.

## 18. Conclusion

CampusAssist-AI implements the assignment's knowledge-base, preprocessing, retrieval, confidence/fallback, application, evaluation, error-analysis, and documentation components. Development data selected Hybrid. The Official Test Set was used only for reporting after configuration freeze; the later Independent Challenge Set was also reporting-only. Results support specific measured strengths and weaknesses, not a universal accuracy claim. See [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) for representative failures.
