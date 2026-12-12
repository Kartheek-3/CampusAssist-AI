# Evaluation Report — CampusAssist AI

All results in this report were generated directly by `scripts/run_evaluation.py` from `results/metrics.json`, `results/model_comparison.csv`, and `results/predictions.csv`. Zero metrics are fabricated or extrapolated.

## 1. Experimental Setup & Environment
- **Python**: 3.14.5 (`d:\CampusAssist-AI\.venv\Scripts\python.exe`)
- **Operating System**: Windows-11-10.0.26300-SP0 (`AMD64`)
- **Processor**: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel (CPU inference)
- **Timestamp (UTC)**: `2026-12-12T14:21:17Z`
- **Knowledge Base**: 160 FAQs (640 question variants across 10 categories; KB SHA-256 `f01b3b4b9a52...`)
- **Development Split (`data/development_queries.csv`)**: 60 queries (used exclusively for tuning weights & thresholds)
- **Held-Out Test Split (`data/test_queries.csv`)**: 112 queries
  - Answerable (`expected_decision = confident`): **82** queries (retrieval Top-1/Top-3/MRR denominator = `82`)
  - Ambiguous (`expected_decision = ambiguous`): **12** queries
  - Unsupported (`expected_decision = unsupported`): **18** queries

## 2. Development-Split Parameter Tuning
Using `development_queries.csv` only:
- **Hybrid Weight Sweep**: `(lexical=0.3, semantic=0.7)` achieved the highest dev retrieval balance (`Top-1 = 0.9545`, `Top-3 = 1.0000`, `MRR = 0.9735`), outperforming pure semantic `(0.0, 1.0)` (`Top-1 = 0.9318`) and the starting hypothesis `(0.4, 0.6)` (`Top-1 = 0.9318`).
- **Independently Tuned Decision Thresholds**:
  - **TF-IDF**: `confident >= 0.42`, `ambiguous >= 0.34`, `min_margin >= 0.02` (dev objective `0.6561`)
  - **Semantic**: `confident >= 0.50`, `ambiguous >= 0.42`, `min_margin >= 0.02` (dev objective `0.8152`)
  - **Hybrid**: `confident >= 0.54`, `ambiguous >= 0.46`, `min_margin >= 0.05` (dev objective `0.8814`)

## 3. Held-Out Test Comparison (112 Queries)

| Metric | Model A: TF-IDF | Model B: Semantic (`all-MiniLM-L6-v2`) | Model C: Hybrid (`0.3 lex + 0.7 sem`) |
| :--- | :---: | :---: | :---: |
| **Top-1 Retrieval Accuracy** *(N=82)* | 86.59% | **95.12%** | **95.12%** |
| **Top-3 Retrieval Accuracy** *(N=82)* | **98.78%** | **98.78%** | **98.78%** |
| **Mean Reciprocal Rank (MRR)** *(N=82)* | 0.9228 | **0.9695** | **0.9695** |
| **Category Accuracy** *(N=82)* | 91.46% | **97.56%** | 96.34% |
| **Decision Accuracy** *(N=112)* | 75.89% | 83.93% | **84.82%** |
| **Answerable Acceptance Rate** *(N=82)* | 79.27% | **95.12%** | 90.24% |
| **Incorrect Answer Rate Among Accepted** | 10.77% | 3.85% | **1.35%** |
| **Unsupported Rejection Rate** *(N=18)* | **88.89%** | 66.67% | **88.89%** |
| **Unsupported False Acceptance Rate** *(N=18)* | **0.00%** | 22.22% | 5.56% |
| **Unsupported F1-Score** | 0.8421 | 0.8000 | **0.9143** |
| **Ambiguous Detection Rate** *(N=12)* | 33.33% | 33.33% | **41.67%** |
| **Warm Avg Latency (ms)** | **6.46 ms** | 24.95 ms | 34.06 ms |
| **Warm Median Latency (ms)** | **6.14 ms** | 24.32 ms | 33.44 ms |
| **Warm P95 Latency (ms)** | **10.94 ms** | 36.98 ms | 44.81 ms |

### Index & Cold-Start Timings
- **TF-IDF index build time**: `112.82 ms` (`build_index.py`) / `117.53 ms` (`run_evaluation.py`)
- **Initial embedding computation (160 FAQs / 640 variants)**: `2100.75 ms` (uncached); `0.00 ms` on cache hit
- **Cold-start initialization (from local HuggingFace cache)**: `14,267.22 ms`

## 4. Query-Type Breakdown (Selected Model: Hybrid)

| Query Type | Count | Decision Accuracy | Top-1 Accuracy | Top-3 Accuracy | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ordinary` | 40 | 87.50% | 95.00% | 100.00% | 0.9750 |
| `paraphrase` | 24 | 95.83% | 95.83% | 95.83% | 0.9583 |
| `spelling_abbrev` | 18 | 88.89% | 94.44% | 100.00% | 0.9722 |
| `ambiguous` | 12 | 41.67% | — | — *(100% Top-3 overlap)* | — |
| `unsupported` | 18 | 88.89% | — | — | — |

## 5. Model Selection Justification
**Hybrid (`0.3 * lexical + 0.7 * semantic`)** is selected as the default strategy based on held-out evidence:
1. It matches pure Semantic on **Top-1 (95.12%)**, **Top-3 (98.78%)**, and **MRR (0.9695)**—exceeding the 90% Top-1 and 95% Top-3 aspirational targets.
2. It reduces **Incorrect Answer Rate Among Accepted Queries** from 3.85% (Semantic) and 10.77% (TF-IDF) down to **1.35%** (just 1 out of 74 accepted queries).
3. Pure Semantic suffered a **22.22% Unsupported False Acceptance Rate** (66.67% rejection) because dense embeddings assign moderate similarity to loosely related out-of-scope phrasing. Blending 30% lexical TF-IDF suppresses unsupported noise, lifting **Unsupported Rejection to 88.89%** and **Unsupported F1 to 0.9143**, while keeping warm median latency fast at **33.44 ms**.

## 6. Visualizations
- [model_comparison.png](file:///d:/CampusAssist-AI/results/figures/model_comparison.png)
- [category_accuracy.png](file:///d:/CampusAssist-AI/results/figures/category_accuracy.png)
- [query_type_breakdown.png](file:///d:/CampusAssist-AI/results/figures/query_type_breakdown.png)
- [latency_comparison.png](file:///d:/CampusAssist-AI/results/figures/latency_comparison.png)
