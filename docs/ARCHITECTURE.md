# System Architecture — CampusAssist AI

## 1. High-Level Architecture

```text
+-------------------------------------------------------------------+
|                   Streamlit UI (app.py)                           |
|  [Helpdesk Chat] [KB Explorer] [Evaluation Dashboard] [About]     |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|              HelpdeskAssistant (src/assistant.py)                 |
|  - Orchestrates validation, preprocessing, retrieval, confidence  |
|  - Measures cold-start & per-query warm latency                   |
|  - Supports hot KB reload & index rebuild without code changes    |
+---------------------------------+---------------------------------+
                                  |
          +-----------------------+-----------------------+
          v                                               v
+-----------------------------+           +-----------------------------+
| Input Validation & Guard    |           | Knowledge Base Manager      |
| (src/confidence.py)         |           | (src/knowledge_base.py)     |
| - Empty / length bounds     |           | - JSON schema validation    |
| - HTML / XSS sanitization   |           | - Unique ID & dup checks    |
| - Prompt-injection guard    |           | - SHA-256 content hash      |
+-----------------------------+           +--------------+--------------+
                                                         |
                                                         v
                                          +-----------------------------+
                                          | Dual-Track NLP Preprocessor |
                                          | (src/preprocessing.py       |
                                          |  & src/spell_corrector.py)  |
                                          | - Track A: Lexical tokens   |
                                          | - Track B: Semantic text    |
                                          +--------------+--------------+
                                                         |
          +----------------------------------------------+----------------------------------------------+
          v                                              v                                              v
+-----------------------------+        +-----------------------------------+        +-----------------------------+
| Model A: TF-IDF Retriever   |        | Model B: Semantic Retriever       |        | Model C: Hybrid Retriever   |
| (src/retrieval/tfidf_engine)|        | (src/retrieval/semantic_engine)   |        | (src/retrieval/hybrid_engine|
| - Word (1-2) + Char (3-5)   |        | - all-MiniLM-L6-v2 (384-d)        |        | - w_lex * L + w_sem * S     |
| - Fitted solely on KB       |        | - SHA-256 disk cache invalidation |        | - Explicit TF-IDF fallback  |
| - FAQ-level max aggregation |        | - Explicit availability reporting |        | - Top-3 distinct FAQ dedup  |
+-----------------------------+        +-----------------------------------+        +-----------------------------+
                                                         |
                                                         v
                                       +-----------------------------------+
                                       | Confidence & Ambiguity Gate       |
                                       | (src/confidence.py)               |
                                       | - confident / ambiguous /         |
                                       |   unsupported / invalid           |
                                       +-----------------------------------+
```

## 2. Key Architectural Decisions

1. **Centralized Configuration (`config/settings.json` + `src/config.py`)**:
   All file paths, allowed categories, preprocessing toggles, TF-IDF n-gram parameters, semantic model ID, hybrid fusion weights, and strategy-specific thresholds live in `config/settings.json` and are validated at load time by `validate_raw_config()`.

2. **Dual-Track NLP Preprocessing (`src/preprocessing.py`)**:
   Lexical TF-IDF and dense Sentence Transformers have opposing preprocessing needs. TF-IDF benefits from selective stop-word removal to concentrate term weights on informative words, while `all-MiniLM-L6-v2` depends on full sentence syntax and word order. Therefore `TextPreprocessor.preprocess()` emits both `lexical_text` and `semantic_text` while keeping negation and protected domain acronyms intact on both tracks.

3. **KB-Derived Controlled Spell Correction (`src/spell_corrector.py`)**:
   Vocabulary is extracted dynamically from the active knowledge base (`question`, `alternative_questions`, `tags`, `category`). Out-of-domain words (e.g., `Bitcoin`, `weather`), short tokens (`< 4` chars), uppercase acronyms (`CGPA`, `GATE`, `TCS`), and negations are explicitly shielded from correction so unrelated queries are never distorted into false college matches.

4. **Variant-Level Indexing with FAQ-Level Deduplication**:
   Each FAQ entry contributes its canonical question plus all `alternative_questions` to the index so paraphrased queries match cleanly. During scoring, similarities are aggregated per `faq_id` using `max(variant_scores)`, guaranteeing that the top-3 returned candidates always represent three distinct FAQs.

5. **Hash-Keyed Embedding Cache Invalidation (`src/retrieval/semantic_engine.py`)**:
   Encoded KB embeddings are stored in `data/.cache/` keyed by a SHA-256 digest of `(kb.content_hash(), config.preprocessing_signature(), config.semantic_model_name)`. Adding, editing, or deleting any FAQ—or changing preprocessing or model settings—automatically invalidates the old cache and triggers clean recomputation.

6. **Explicit Failure Surfacing (No Silent Degradation)**:
   If the pretrained Sentence Transformer cannot be downloaded or loaded, `SemanticRetriever.is_available` is set to `False` with `load_error` populated, and `HybridRetriever` explicitly switches to `method="tfidf_fallback"` with `semantic_available=False` and a user-visible `fallback_reason`.
