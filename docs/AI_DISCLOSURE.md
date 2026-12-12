# AI-Assisted Development Disclosure & External References

## 1. AI-Assisted Development Disclosure
In accordance with the Farm to Plate VIDHYA 2026–2027 assignment guidelines, AI coding assistance was used transparently during the development of CampusAssist AI.

### What AI Assisted With
- Drafting modular Python boilerplate (`src/` modules, Streamlit UI layout, Pytest test scaffolding).
- Expanding the fictional demonstration knowledge base (`Horizon Institute of Technology`) to 160 structured FAQ entries across 10 categories.
- Drafting initial candidate paraphrases and query variations for `data/development_queries.csv` and `data/test_queries.csv`.
- Structuring documentation templates (`README.md`, technical report sections, interview Q&A study guide).

### What Was Independently Verified, Executed, and Reviewed
- Complete review of `Vidhya_BTech_Assignment.pdf` requirements and alignment in `docs/REQUIREMENTS_TRACEABILITY.md`.
- Design and verification of dual-track preprocessing, KB-derived spell correction safeguards, FAQ-level deduplication, SHA-256 cache invalidation, and prompt-injection/XSS input validation.
- Execution of data validation (`scripts/validate_data.py`), dev-split parameter tuning, and held-out test evaluation (`scripts/run_evaluation.py`) producing authentic machine-readable metrics and plots.
- Execution of offline unit tests and real `sentence-transformers/all-MiniLM-L6-v2` integration tests via `pytest`.
- Live verification of the Streamlit web interface (`app.py`) and capture of real execution screenshots.

### Student Ownership Statement
The student must personally review, understand, and be prepared to walk through every module, mathematical formula, threshold tuning decision, and failure case in the technical interview. Reviewers/students may also append independently authored test queries to `data/test_queries.csv` and re-run `scripts/run_evaluation.py` to benchmark on unseen human-written questions.

## 2. External Libraries & Model References
1. **Python 3.14** — Python Software Foundation: https://docs.python.org/3/
2. **Scikit-learn (`TfidfVectorizer`, `cosine_similarity`)** — Pedregosa et al., JMLR 2011; documentation: https://scikit-learn.org/stable/
3. **Sentence Transformers (`all-MiniLM-L6-v2`)** — Reimers & Gurevych (2019), *Sentence-BERT*; model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
4. **PyTorch** — Paszke et al.; documentation: https://pytorch.org/docs/
5. **RapidFuzz (`DamerauLevenshtein`)** — https://rapidfuzz.github.io/RapidFuzz/
6. **Streamlit** — https://docs.streamlit.io/
7. **Plotly** — https://plotly.com/python/
8. **Matplotlib** — https://matplotlib.org/
9. **Pandas & NumPy** — https://pandas.pydata.org/ and https://numpy.org/
10. **Pytest** — https://docs.pytest.org/
