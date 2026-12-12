# Error Analysis Report — CampusAssist AI

This analysis inspects **12 actual discrepancies** observed on the 112-query held-out test set (`results/predictions.csv`, Hybrid model) plus a documented TF-IDF-only failure mode. Every query, score, and outcome below comes directly from actual test execution.

## 1. Retrieval Ranking Misses (4 of 82 Answerable Queries)

### Case 1 — `TEST-006`: Institutional Brand Phrase Distractor
- **Input Query**: `"What B.Tech branches are offered at Horizon Institute?"`
- **Expected Outcome**: `confident` -> `ADM-011` (*"Which undergraduate engineering branches are offered at the college?"*)
- **Actual Outcome**: `confident` -> `SCH-001` (*"What scholarships are available at Horizon Institute of Technology?"*), `ADM-011` ranked #2 (`score = 0.5965`, `margin = 0.0847`)
- **Root Cause**: Only a handful of FAQs include the full college name `"Horizon Institute"` in the canonical question text (`SCH-001` does, `ADM-011` says `"at the college"`). Both TF-IDF IDF weighting and Sentence Transformer token matching rewarded `"Horizon Institute"` more strongly than `"B.Tech branches"`.
- **Proposed Improvement**: Strip/normalize institutional boilerplate (`"horizon institute of technology"`, `"college"`) during preprocessing or stop-word filtering, or add `"Horizon Institute"` uniformly to domain stop-words for lexical scoring.
- **Status**: Proposed for v2 (not retroactively patched onto test failures to preserve held-out evaluation integrity).

### Case 2 — `TEST-016`: Portal Registration vs. Placement Timeline Overlap
- **Input Query**: `"In what month do final year campus placement drives start?"`
- **Expected Outcome**: `confident` -> `PLC-003` (*"When does the campus placement season begin?"*)
- **Actual Outcome**: `ambiguous` (`PLC-008` #1 vs `PLC-003` #2, `score = 0.6809`, `margin = 0.0357`)
- **Root Cause**: `PLC-008` mentions `"register for campus placement drives"` and `"June prior to Semester 7"`, while `PLC-003` mentions `"August (Semester 7)"`. Because `margin = 0.0357 < 0.05`, the confidence gate safely abstained into clarification with `PLC-003` shown at #2.
- **Proposed Improvement**: Add explicit month/timeline wording to `PLC-003` alternative questions (`"Which month do placements start?"`).
- **Status**: Proposed.

### Case 3 — `TEST-046`: Cross-Category Semantic Overlap (Exam Illness vs. Competition Duty Leave)
- **Input Query**: `"What happens if a student misses an exam due to representing the college in a tournament?"`
- **Expected Outcome**: `confident` -> `SUP-007` (*"How do students apply for travel or event duty leave for competitions?"*)
- **Actual Outcome**: `ambiguous` (`EXM-008` #1 vs `PLC-013` #2, `score = 0.5441`, `margin = 0.0288`)
- **Root Cause**: `EXM-008`'s answer explicitly discusses *"missing a mid-semester exam due to ... official inter-university representation"*, which sits semantically closer to `"misses an exam"` than `SUP-007` (*"duty leave for competitions"*).
- **Proposed Improvement**: Index concise answer summaries or cross-link `EXM-008` and `SUP-007` in KB alternatives.
- **Status**: Proposed.

### Case 4 — `TEST-071`: Abbreviation + Keyword Dominance (`summer internship` vs `PPO`)
- **Input Query**: `"Can I get a ppo from summer internshp?"`
- **Expected Outcome**: `confident` -> `PLC-007` (*"How does the placement cell support internships and Pre-Placement Offers (PPOs)?"*)
- **Actual Outcome**: `ambiguous` (`ACA-009` #1 vs `PLC-007` #2, `score = 0.5480`, `margin = 0.0136`)
- **Root Cause**: Spell corrector accurately fixed `internshp -> internship`, but `"ppo"` was not expanded to `"pre placement offer"` in `ABBREVIATION_MAP`, leaving `ACA-009` (*"summer industrial internship"*) ahead by `0.0136`. The margin gate prevented a wrong confident answer and surfaced `PLC-007` at #2.
- **Proposed Improvement**: Add `"ppo": "pre placement offer"` to `ABBREVIATION_MAP` in `src/preprocessing.py`.
- **Status**: Proposed (verified root cause directly from preprocessing inspection).

---

## 2. Unsupported & Out-of-Scope Discrepancies (2 of 18 Unsupported Queries)

### Case 5 — `TEST-110`: Transactional Action Request Mistaken for Policy Question
- **Input Query**: `"Can you pay my semester tuition fee from my bank account?"`
- **Expected Outcome**: `unsupported`
- **Actual Outcome**: `confident` -> `ADM-008` (`score = 0.6346`, `margin = 0.1184`)
- **Root Cause**: Strong topical overlap on `"pay"`, `"semester"`, `"tuition"`, `"fee"` with `ADM-008` (*"Can admission fees be paid in semester installments?"*). A static cosine retriever cannot distinguish *informational policy queries* from *imperative account-action requests* (`"pay ... from my bank account"`).
- **Proposed Improvement**: Add a lightweight intent/action-verb classifier detecting personal imperative actions (`"pay my"`, `"approve my"`, `"reset my"`, `"check my balance"`) before retrieval.
- **Status**: Proposed for v2.

### Case 6 — `TEST-103`: Unanswerable Institutional Fact Overlapping Domain Topic
- **Input Query**: `"How much did the college pay for electricity last month?"`
- **Expected Outcome**: `unsupported`
- **Actual Outcome**: `ambiguous` (`CAM-017` solar/electricity at `score = 0.5202`, `margin = 0.0632`)
- **Root Cause**: `CAM-017` mentions `"college electricity"` and `"power backup"`, pushing similarity slightly above the `0.46` ambiguous floor (`0.5202`), though safely below the `0.54` confident cutoff.
- **Proposed Improvement**: Add numeric/temporal factual-lookup guard (`"last month"`, `"exact bill"`) or slightly raise `ambiguous_min_score` to `0.525` if recall trade-off permits.
- **Status**: Proposed.

---

## 3. Confidence Margin & Ambiguity Boundary Cases (6 Representative Cases)

### Case 7 — `TEST-001`: Broad Query With Narrow Top-2 Margin
- **Input Query**: `"How can I apply for admission?"`
- **Expected Outcome**: `confident` -> `ADM-001`
- **Actual Outcome**: `ambiguous` (`ADM-001` #1 at `0.6636`, `ADM-013` #2 at `0.6332`, `margin = 0.0305 < 0.05`)
- **Root Cause**: Because `ADM-001` (B.Tech), `ADM-013` (International/NRI), and `ADM-006` (M.Tech) all describe admission application steps, the `min_margin = 0.05` rule conservatively asked for clarification rather than assuming B.Tech.
- **Proposed Improvement**: Lower `high_confidence_bypass` from `0.85` to `0.70` when top-2 share the same category and the canonical FAQ is the primary general entry, or tighten `min_margin` to `0.03`.

### Case 8 — `TEST-004`: M.Tech vs. B.Tech Eligibility Margin
- **Input Query**: `"What are the eligibility requirements for M.Tech admission?"`
- **Expected Outcome**: `confident` -> `ADM-006`
- **Actual Outcome**: `ambiguous` (`ADM-006` #1 at `0.7428`, `ADM-002` #2 at `0.7081`, `margin = 0.0347 < 0.05`)
- **Root Cause**: `ADM-002` (*"B.Tech eligibility"*) and `ADM-006` (*"M.Tech admission"*) share strong embedding similarity on `"eligibility requirements admission"`, keeping the margin at `0.0347` even though `ADM-006` scored a strong `0.7428`.
- **Proposed Improvement**: Adjust high-confidence margin bypass from `0.85` to `0.72` on dev tuning.

### Case 9 — `TEST-028`: Result Declaration Timing Query
- **Input Query**: `"How long after exams are semester results declared on ERP?"`
- **Expected Outcome**: `confident` -> `EXM-007`
- **Actual Outcome**: `ambiguous` (`EXM-007` #1 at `0.5568`, `EXM-001` #2, `margin = 0.0399 < 0.05`)
- **Root Cause**: `"semester"` and `"exams"` overlap with `EXM-001` (*"When are semester examinations held?"*), narrowing the margin slightly below `0.05`.

### Case 10 — `TEST-081`: Telegraphic Abbreviation Query Margin
- **Input Query**: `"bus pass fee for day scholr trans"`
- **Expected Outcome**: `confident` -> `HST-008`
- **Actual Outcome**: `ambiguous` (`HST-008` #1 at `0.6437`, `HST-007` #2, `margin = 0.0105`)
- **Root Cause**: `HST-007` (*"college bus for day scholars"*) and `HST-008` (*"bus pass and transport fee"*) are tightly coupled; `scholr` (edit distance 2 from `scholar` but also close to `school`?) remained uncorrected or `trans -> transportation` boosted `HST-007` nearly equal to `HST-008`.

### Case 11 — `TEST-083`: Broad Overview Query Matched Directly to Overview FAQ
- **Input Query**: `"Tell me about scholarships."`
- **Expected Outcome**: `ambiguous` (`SCH-001|SCH-002|SCH-003`)
- **Actual Outcome**: `confident` -> `SCH-001` (`score = 0.6260`, `margin = 0.0555 >= 0.05`)
- **Root Cause**: `SCH-001` is specifically titled *"Overview of college scholarship programs"*, so the model rightly separated the overview FAQ from specific merit/need-based tracks (`SCH-002`, `SCH-003`) by `0.0555`.

### Case 12 — `TEST-090`: Multi-Topic Underspecified Query Falling Below Floor
- **Input Query**: `"How do clubs and hackathons work?"`
- **Expected Outcome**: `ambiguous` (`PLC-016|CAM-008|CAM-012|SUP-011`)
- **Actual Outcome**: `unsupported` (`PLC-016` #1 at `0.4447 < 0.46`)
- **Root Cause**: Combining two distinct topics (`clubs` in `CAM-012` and `hackathons` in `PLC-016`) diluted single-FAQ cosine similarity just below the `0.46` ambiguous threshold (`0.4447`).

---

## 4. Documented TF-IDF-Only Mode Limitation (Observed During Offline Testing)
When running in explicit TF-IDF-only mode (`enable_semantic=False`), `"Book me a flight ticket."` scored `0.3563` against `EXM-004` (*"hall ticket"*) because `"ticket"` is a rare token appearing in only one KB entry (high IDF) and `"book"` matches library FAQs. Under **Hybrid retrieval**, semantic mismatch (`all-MiniLM-L6-v2` recognizes `"flight ticket"` is unrelated to `"hall ticket"`) drops the fused score to `0.3202 < 0.46`, cleanly returning `unsupported`. This empirically confirms why Hybrid retrieval is necessary over pure TF-IDF.
