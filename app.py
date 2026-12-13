"""CampusAssist AI — Intelligent College Helpdesk Assistant (Streamlit Web App)."""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import AssistantResponse, HelpdeskAssistant
from src.config import load_config
from src.knowledge_base import KnowledgeBaseError


st.set_page_config(
    page_title="CampusAssist AI — Intelligent College Helpdesk",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, accessible academic styling
st.markdown(
    """
    <style>
    .demo-banner {
        background-color: #eef5fc;
        border-left: 4px solid #1f4e79;
        padding: 0.75rem 1rem;
        border-radius: 0.35rem;
        margin-bottom: 1rem;
        color: #16324f;
        font-size: 0.92rem;
    }
    .cat-badge {
        display: inline-block;
        background-color: #1f4e79;
        color: #ffffff;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .meta-pill {
        display: inline-block;
        background-color: #f1f5f9;
        color: #1e293b;
        border: 1px solid #cbd5e1;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        margin-right: 0.35rem;
    }
    .score-note {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing CampusAssist AI retrieval engines...")
def get_assistant() -> HelpdeskAssistant:
    """Instantiate and cache the HelpdeskAssistant across Streamlit reruns."""
    cfg = load_config()
    enable_sem = os.environ.get("CAMPUSASSIST_DISABLE_SEMANTIC", "0") != "1"
    return HelpdeskAssistant(config=cfg, enable_semantic=enable_sem)


def _render_response_card(resp: AssistantResponse, turn_idx: int) -> None:
    """Render a structured assistant response safely inside a chat bubble."""
    safe_answer = html.escape(resp.answer)

    if resp.fallback_reason:
        st.warning(f"Notice: {resp.fallback_reason}")

    if resp.decision == "confident":
        safe_cat = html.escape(resp.category or "General")
        safe_fid = html.escape(resp.faq_id or "")
        safe_src = html.escape(resp.source_reference or "")
        safe_ver = html.escape(resp.verification_status or "fictional_demo")
        st.markdown(
            f'<span class="cat-badge">{safe_cat}</span>'
            f'<span class="meta-pill">Score: {resp.score:.4f}</span>'
            f'<span class="meta-pill">Method: {html.escape(resp.retrieval_method)}</span>'
            f'<span class="meta-pill">Latency: {resp.response_time_ms:.1f} ms</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f"\n{safe_answer}")
        st.caption(
            f"Source: {safe_src} | FAQ ID: `{safe_fid}` | Status: `{safe_ver}` | {resp.score_note}"
        )
        if len(resp.top_candidates) > 1:
            with st.expander("Top 3 matching FAQ questions"):
                for rank, cand in enumerate(resp.top_candidates[:3], start=1):
                    st.markdown(
                        f"**{rank}. [{cand.faq.faq_id}] ({cand.faq.category})** — "
                        f"{html.escape(cand.faq.question)} *(score: {cand.score:.4f})*"
                    )

    elif resp.decision == "ambiguous":
        st.info(safe_answer)
        st.markdown(
            f'<span class="meta-pill">Top Score: {resp.score:.4f}</span>'
            f'<span class="meta-pill">Top-2 Margin: {resp.margin:.4f}</span>'
            f'<span class="meta-pill">Method: {html.escape(resp.retrieval_method)}</span>'
            f'<span class="meta-pill">Latency: {resp.response_time_ms:.1f} ms</span>',
            unsafe_allow_html=True,
        )
        if resp.top_candidates:
            st.markdown("**Did you mean one of these?**")
            for rank, cand in enumerate(resp.top_candidates[:3], start=1):
                label = f"{rank}. [{cand.faq.category}] {cand.faq.question} (score: {cand.score:.3f})"
                if st.button(label, key=f"clarify_{turn_idx}_{cand.faq.faq_id}"):
                    st.session_state["pending_query"] = cand.faq.question
                    st.rerun()
        st.caption(resp.score_note)

    elif resp.decision == "unsupported":
        st.warning(safe_answer)
        st.caption(
            f"Decision: unsupported/out-of-scope | Top score: {resp.score:.4f} | "
            f"Method: {html.escape(resp.retrieval_method)} | Latency: {resp.response_time_ms:.1f} ms"
        )

    else:  # invalid
        st.error(safe_answer)
        st.caption(f"Decision: invalid input | Latency: {resp.response_time_ms:.1f} ms")

    if resp.preprocessing is not None:
        with st.expander("NLP preprocessing inspection"):
            p = resp.preprocessing
            st.write(f"- **Normalized**: `{p.normalized}`")
            st.write(f"- **Lexical track**: `{p.lexical_text}`")
            st.write(f"- **Semantic track**: `{p.semantic_text}`")
            if p.expanded_abbreviations:
                st.write(f"- **Expanded abbreviations**: `{p.expanded_abbreviations}`")
            if p.spell_corrections:
                corr_list = [f"{c.original} -> {c.corrected} (dist={c.edit_distance})" for c in p.spell_corrections]
                st.write(f"- **Spell corrections**: `{corr_list}`")
            if p.preserved_negations:
                st.write(f"- **Preserved negations**: `{list(p.preserved_negations)}`")


def page_helpdesk(assistant: HelpdeskAssistant, selected_strategy: str) -> None:
    st.title("CampusAssist AI — Intelligent College Helpdesk")
    st.markdown(
        f'<div class="demo-banner"><strong>Institution Scope:</strong> {html.escape(assistant.config.institution_name)}. '
        f'{html.escape(assistant.config.institution_disclaimer)} '
        "Each query is processed independently without cross-turn memory assumptions.</div>",
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    top_cols = st.columns([4, 1])
    with top_cols[0]:
        st.markdown("**Try an example question:**")
    with top_cols[1]:
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    examples = [
        "How can I apply for admission?",
        "What is the admision proces?",
        "When are the sem exams?",
        "Can I get a schollarship?",
        "Which companies recruit students?",
        "Is hostel accommodation available?",
        "Tell me about fees.",
        "What is the current price of Bitcoin?",
    ]
    ex_cols = st.columns(4)
    for idx, ex in enumerate(examples):
        if ex_cols[idx % 4].button(ex, key=f"ex_{idx}", use_container_width=True):
            st.session_state["pending_query"] = ex

    # Display active conversation
    for turn_idx, turn in enumerate(st.session_state["chat_history"]):
        with st.chat_message("user"):
            st.text(turn["query"])
        with st.chat_message("assistant"):
            _render_response_card(turn["response"], turn_idx)

    user_input = st.chat_input("Ask a question about admissions, academics, placements, scholarships, exams, or campus services...")
    query_to_run = st.session_state.pop("pending_query", None) or user_input

    if query_to_run is not None:
        resp = assistant.answer(query_to_run, strategy=selected_strategy)
        st.session_state["chat_history"].append({"query": query_to_run, "response": resp})
        st.rerun()


def page_kb_explorer(assistant: HelpdeskAssistant) -> None:
    st.title("Knowledge Base Explorer")
    kb = assistant.kb
    report = kb.validation_report(assistant.config)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Valid FAQs", report.total_entries)
    m2.metric("Categories Covered", len(report.category_counts))
    m3.metric("Mandatory 6 Covered", f"{len(report.mandatory_categories_present)}/6")
    m4.metric("KB Hash", report.content_hash[:10])

    source_path = kb.source_path or assistant.config.knowledge_base_path
    try:
        source_display = source_path.relative_to(assistant.config.project_root).as_posix()
    except ValueError:
        source_display = "configured knowledge base"

    col_reload, col_status = st.columns([1, 3])
    with col_reload:
        if st.button("Reload KB & Rebuild Indices", type="primary"):
            assistant.reload_knowledge_base()
            st.success(f"Reloaded {len(assistant.kb)} FAQs and rebuilt indices.")
            st.rerun()
    with col_status:
        st.caption(
            f"Source file: `{source_display}` | All entries tagged `{list(report.verification_counts.keys())}`."
        )

    cat_df = pd.DataFrame(
        [{"Category": k, "FAQs": v} for k, v in report.category_counts.items()]
    )
    fig = px.bar(
        cat_df,
        x="FAQs",
        y="Category",
        orientation="h",
        title="FAQ Distribution by Category",
        color_discrete_sequence=["#1f4e79"],
    )
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Browse & Search FAQs")
    fcol1, fcol2 = st.columns([2, 1])
    search_q = fcol1.text_input("Search questions, answers, tags, or FAQ IDs")
    cat_filter = fcol2.selectbox("Filter by category", ["All", *list(report.category_counts.keys())])

    matched = kb.search_entries(query=search_q, category=cat_filter)
    st.caption(f"Showing {len(matched)} of {len(kb)} FAQ entries")

    for entry in matched[:50]:
        with st.expander(f"[{entry.faq_id}] ({entry.category}) {entry.question}"):
            st.write(entry.answer)
            st.markdown(f"**Alternative formulations:** {', '.join(entry.alternative_questions)}")
            st.markdown(
                f"**Tags:** `{', '.join(entry.tags)}` | **Source:** {entry.source_reference} | "
                f"**Verification:** `{entry.verification_status}`"
            )
    if len(matched) > 50:
        st.info("Showing first 50 matches. Use search or category filter to narrow results.")

    with st.expander("Knowledge Base Schema & Dynamic FAQ Addition"):
        st.json(
            {
                "required_fields": list(assistant.config.required_fields),
                "allowed_categories": list(assistant.config.allowed_categories),
                "allowed_verification_statuses": list(assistant.config.allowed_verification_statuses),
            }
        )
        with st.form("add_faq_form"):
            st.markdown("**Add a New Validated FAQ Entry (updates memory & rebuilds indices; optional save to JSON)**")
            c1, c2 = st.columns(2)
            new_id = c1.text_input("FAQ ID (e.g., CAM-902)")
            new_cat = c2.selectbox("Category", list(assistant.config.allowed_categories))
            new_q = st.text_input("Canonical Question")
            new_ans = st.text_area("Answer")
            new_alts = st.text_input("Alternative Questions (comma-separated)")
            new_tags = st.text_input("Tags (comma-separated)")
            new_src = st.text_input("Source Reference", value="HIT Demo Manual (Local Addition)")
            persist = st.checkbox("Persist to data/knowledge_base.json", value=False)
            submitted = st.form_submit_button("Validate & Add FAQ")
            if submitted:
                try:
                    entry_dict = {
                        "faq_id": new_id.strip(),
                        "question": new_q.strip(),
                        "answer": new_ans.strip(),
                        "category": new_cat,
                        "alternative_questions": [x.strip() for x in new_alts.split(",") if x.strip()],
                        "tags": [x.strip().lower() for x in new_tags.split(",") if x.strip()],
                        "source_reference": new_src.strip(),
                        "verification_status": "fictional_demo",
                    }
                    assistant.kb.add_entry(entry_dict, assistant.config)
                    if persist:
                        assistant.kb.save()
                    assistant.rebuild_indices()
                    st.success(f"Added `{new_id}` and rebuilt retrieval indices.")
                except KnowledgeBaseError as exc:
                    st.error(f"Validation failed: {exc}")


def page_evaluation_dashboard(assistant: HelpdeskAssistant) -> None:
    st.title("Evaluation Dashboard")
    metrics_path = assistant.config.results_dir / "metrics.json"
    comp_path = assistant.config.results_dir / "model_comparison.csv"
    preds_path = assistant.config.results_dir / "predictions.csv"

    if not metrics_path.exists() or not comp_path.exists():
        st.warning(
            "No saved evaluation results were found in `results/`. "
            "Run `python scripts/run_evaluation.py` to execute the benchmark and generate real metrics."
        )
        return

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(comp_path)
    selected_name = metrics_data.get("selected_default_model", "hybrid")
    sel_metrics = metrics_data["models"].get(selected_name, {})

    ret = sel_metrics.get("retrieval", {})
    conf = sel_metrics.get("confidence_and_fallback", {})
    lat = sel_metrics.get("latency_ms", {})
    counts = sel_metrics.get("counts", {})

    st.caption(
        f"Selected default strategy: **{selected_name}** | Test queries: {counts.get('total_queries', 0)} "
        f"(Answerable denominator: {counts.get('answerable_denominator', 0)}, "
        f"Ambiguous: {counts.get('ambiguous_count', 0)}, "
        f"Unsupported: {counts.get('unsupported_count', 0)})"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Top-1 Accuracy", f"{ret.get('top1_accuracy', 0) * 100:.1f}%")
    k2.metric("Top-3 Accuracy", f"{ret.get('top3_accuracy', 0) * 100:.1f}%")
    k3.metric("MRR", f"{ret.get('mrr', 0):.3f}")
    k4.metric("Unsupported Rejection", f"{conf.get('unsupported_rejection_rate', 0) * 100:.1f}%")
    k5.metric("Warm Median Latency", f"{lat.get('warm_median_ms', 0):.2f} ms")

    k6, k7, k8, k9, k10 = st.columns(5)
    k6.metric("Category Accuracy", f"{ret.get('category_accuracy', 0) * 100:.1f}%")
    k7.metric("Decision Accuracy", f"{conf.get('decision_accuracy', 0) * 100:.1f}%")
    k8.metric("Incorrect Accepted Rate", f"{conf.get('incorrect_answer_rate_among_accepted', 0) * 100:.1f}%")
    k9.metric("Ambiguous Handled", f"{conf.get('ambiguous_detection_rate', 0) * 100:.1f}%")
    k10.metric("Warm P95 Latency", f"{lat.get('warm_p95_ms', 0):.1f} ms")

    st.subheader("Model Comparison: TF-IDF vs Semantic vs Hybrid")
    st.dataframe(comp_df, use_container_width=True)

    melted = comp_df.melt(
        id_vars=["model"],
        value_vars=["top1_accuracy", "top3_accuracy", "mrr", "decision_accuracy", "unsupported_rejection_rate"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Percentage"] = melted["Score"] * 100
    fig_comp = px.bar(
        melted,
        x="Metric",
        y="Percentage",
        color="model",
        barmode="group",
        title="Held-Out Test Comparison Across Retrieval Strategies",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    c_left, c_right = st.columns(2)
    by_cat = sel_metrics.get("by_category", {})
    if by_cat:
        cat_rows = [
            {
                "Category": k,
                "Top-1 (%)": v["top1_accuracy"] * 100,
                "Top-3 (%)": v["top3_accuracy"] * 100,
                "Count": v["count"],
            }
            for k, v in by_cat.items()
        ]
        fig_cat = px.bar(
            pd.DataFrame(cat_rows),
            x="Category",
            y=["Top-1 (%)", "Top-3 (%)"],
            barmode="group",
            title=f"Category-Wise Accuracy ({selected_name})",
        )
        c_left.plotly_chart(fig_cat, use_container_width=True)

    by_type = sel_metrics.get("by_query_type", {})
    if by_type:
        type_rows = [
            {
                "Query Type": k,
                "Decision Accuracy (%)": v["decision_accuracy"] * 100,
                "Count": v["count"],
            }
            for k, v in by_type.items()
        ]
        fig_type = px.bar(
            pd.DataFrame(type_rows),
            x="Query Type",
            y="Decision Accuracy (%)",
            title=f"Performance by Query Type ({selected_name})",
            color_discrete_sequence=["#2e75b6"],
        )
        c_right.plotly_chart(fig_type, use_container_width=True)

    fig_lat = go.Figure(
        data=[
            go.Bar(name="Warm Avg (ms)", x=comp_df["model"], y=comp_df["warm_avg_ms"]),
            go.Bar(name="Warm Median (ms)", x=comp_df["model"], y=comp_df["warm_median_ms"]),
            go.Bar(name="Warm P95 (ms)", x=comp_df["model"], y=comp_df["warm_p95_ms"]),
        ]
    )
    fig_lat.update_layout(barmode="group", title="Warm Query Latency Comparison (ms)")
    st.plotly_chart(fig_lat, use_container_width=True)

    if preds_path.exists():
        preds_df = pd.read_csv(preds_path)
        st.subheader("Incorrect Predictions & Challenging Queries")
        failures_df = preds_df[
            (~preds_df["decision_hit"])
            | ((preds_df["expected_decision"] == "confident") & (~preds_df["top1_hit"]))
        ]
        st.caption(f"Showing {len(failures_df)} prediction discrepancies from `{preds_path.name}`")
        st.dataframe(failures_df, use_container_width=True)

    with st.expander("Execution Environment & Dev-Split Tuning Details"):
        st.json(
            {
                "environment": metrics_data.get("environment", {}),
                "dataset": metrics_data.get("dataset", {}),
                "dev_tuning": metrics_data.get("dev_tuning", {}),
                "latency_ms": lat,
            }
        )


def page_about(assistant: HelpdeskAssistant) -> None:
    st.title("About & Methodology")
    st.markdown(
        """
### Problem Statement
Colleges receive high volumes of repetitive student queries covering admissions, academics, placements, scholarships, examinations, and campus facilities. CampusAssist AI automates accurate responses while recognizing paraphrases, abbreviations, and minor spelling errors, and safely abstaining when queries are ambiguous or out of scope.

### System Architecture
```text
User Query
  └─> Input Validation & XSS / Prompt-Injection Guard (src/confidence.py)
        ├─> Track A: Lexical Preprocessing (NFKC, contractions, abbrev, KB spell-fix, selective stopwords)
        │     └─> Model A: TF-IDF (Word 1-2 + Char 3-5) + Cosine Similarity
        ├─> Track B: Semantic Preprocessing (NFKC, abbrev, spell-fix, full context preserved)
        │     └─> Model B: all-MiniLM-L6-v2 Embeddings (cached with SHA-256 invalidation) + Cosine
        └─> Model C: Hybrid Score Fusion (w_lex * lexical + w_sem * semantic, dev-tuned)
              └─> FAQ-Level Top-3 Deduplication -> Confidence & Margin Gate
                    ├─> Confident: Best Answer + Category + Score + Top-3 + Source Ref
                    ├─> Ambiguous: Top-3 Clarification Options
                    └─> Unsupported / Invalid: Safe Abstention (no irrelevant suggestions)
```

### NLP Preprocessing Pipeline
- **Dual-Track Design**: Lexical TF-IDF benefits from selective stop-word removal (while preserving negations like `not`, `never`, `cannot`), whereas `all-MiniLM-L6-v2` relies on grammatical structure and word order, so stop words are retained in the semantic track.
- **Controlled Spell Correction**: Built exclusively from the knowledge base vocabulary using Damerau-Levenshtein distance (`max_edit_distance=2`, `similarity>=0.80`), while explicitly protecting acronyms (`CGPA`, `GATE`, `TCS`, `ERP`), short tokens, and common English out-of-domain terms so unrelated queries (e.g., `Bitcoin`, `weather`) are never rewritten into college terms.

### Retrieval & Confidence Decision Layer
- **Similarity vs. Probability**: Cosine similarity and weighted hybrid scores measure vector proximity (`[0, 1]`), **not** calibrated posterior probabilities of correctness.
- **Decision Gate**: Combines `confident_min_score`, `ambiguous_min_score`, and top-2 `min_margin` tuned on a separate 60-query development split before evaluating on the 112-query held-out test split.

### Limitations & AI-Assisted Development Disclosure
- All institutional data represents a fictional demonstration college (`Horizon Institute of Technology`).
- Retrieval operates over static FAQ entries per single turn without multi-turn dialogue state or live ERP database integration.
- Evaluation queries were authored alongside the project; reviewers can append independent queries to `data/test_queries.csv` and re-run `scripts/run_evaluation.py`.
- AI assistance was used during boilerplate drafting, dataset expansion, and test structuring; all architectural decisions, tuning runs, and verification checks were executed and reviewed directly in this repository.
        """
    )


def main() -> None:
    assistant = get_assistant()

    with st.sidebar:
        st.header("CampusAssist AI")
        st.caption(f"v{assistant.config.version} • {assistant.config.institution_name}")

        page = st.radio(
            "Navigation",
            [
                "Intelligent Helpdesk",
                "Knowledge Base Explorer",
                "Evaluation Dashboard",
                "About & Methodology",
            ],
        )

        st.divider()
        st.subheader("Retrieval Settings")
        semantic_available = assistant.hybrid.semantic_available
        strategy_options = ["hybrid", "semantic", "tfidf"] if semantic_available else ["tfidf"]
        default_strategy = assistant.config.default_strategy if semantic_available else "tfidf"
        default_idx = (
            strategy_options.index(default_strategy)
            if default_strategy in strategy_options
            else 0
        )
        selected_strategy = st.selectbox("Retrieval Strategy", strategy_options, index=default_idx)

        if semantic_available:
            st.success(f"Semantic model ready:\n`{assistant.config.semantic_model_name}`")
        else:
            err = assistant.semantic.load_error if assistant.semantic else "disabled"
            st.error(
                f"Semantic model unavailable ({err}). Semantic and hybrid choices are disabled; "
                "TF-IDF-only mode is active."
            )

        st.caption(
            f"KB size: {len(assistant.kb)} FAQs | Cold start: {assistant.cold_start_ms:.0f} ms"
        )

    if page == "Intelligent Helpdesk":
        page_helpdesk(assistant, selected_strategy)
    elif page == "Knowledge Base Explorer":
        page_kb_explorer(assistant)
    elif page == "Evaluation Dashboard":
        page_evaluation_dashboard(assistant)
    else:
        page_about(assistant)


if __name__ == "__main__":
    main()
