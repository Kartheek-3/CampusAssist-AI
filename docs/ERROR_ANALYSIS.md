# Error Analysis

This report separates errors in the Official Test Set from the later Independent Challenge Set. The error labels and scores below are taken from the saved prediction artifacts. Likely causes are interpretations of retrieval and confidence behavior, not proven causal findings. Future improvements were not applied after observing these evaluation results.

## A. OFFICIAL TEST ERROR ANALYSIS

The Official Test Set has 112 queries: 82 answerable, 12 ambiguous, and 18 unsupported. Hybrid's Decision Accuracy was 84.82%. The predictions show 17 decision-label mismatches; in addition, one query had the expected confident state but the wrong Top-1 FAQ. Four of 82 answerable queries missed Top-1 retrieval: TEST-006, TEST-016, TEST-046, and TEST-071.

### Representative cases

**TEST-006 — Wrong FAQ accepted.** The expected FAQ is ADM-011 (engineering branches), but Hybrid confidently selected SCH-001 (scholarships). The score was 0.5965 with a 0.0847 margin, so the confidence layer accepted the result. The shared institutional wording in the query and scholarship FAQ is a plausible source of lexical or semantic confusion. A future change could review question variants and assess institution-name wording using new development data.

**TEST-001 — Correct FAQ, ambiguous response.** ADM-001 was Top-1 at 0.6636, but the margin was 0.0305, below Hybrid's 0.05 minimum. The system therefore asked for clarification despite retrieving the expected FAQ. This is a confidence-threshold abstention, not a Top-1 retrieval error. Any future confidence calibration would need development-only evidence.

**TEST-016 — Similar placement FAQs.** The expected answer is PLC-003, but PLC-008 (placement-drive registration) ranked first; PLC-003 was second. The score was 0.6809 and margin 0.0357, producing an ambiguous response. Shared “placement drive” and timing concepts plausibly explain the close ranking. Future work could improve distinctions between recruitment timelines and drive registration, then validate on new held-out data.

**TEST-046 — Exam absence versus competition duty.** The expected FAQ is SUP-007 about event-duty leave, but EXM-008 ranked first for a query about missing an exam to represent the college at a tournament. The overlapping exam-absence context likely favored EXM-008; the result was classified ambiguous rather than confident. Future work could clarify cross-topic FAQ formulations using development examples.

**TEST-071 — PPO abbreviation and internship wording.** PLC-007 is expected, but ACA-009 ranked first and PLC-007 second. Hybrid returned ambiguous with score 0.5480 and margin 0.0136. “Summer internship” overlaps both topics, and PPO is not listed in the current abbreviation map. A future development-only study could evaluate abbreviation coverage without changing this frozen evaluation.

**TEST-084 — Ambiguous query accepted confidently.** The expected state is ambiguous across exam-result and revaluation FAQs. Hybrid confidently selected EXM-007 at 0.6376 with a 0.2164 margin. The strong lead of one FAQ over the alternatives caused the confidence rule to answer, although the query label expects broader clarification. This illustrates that score margin alone does not guarantee that a broad query is unambiguous.

**TEST-090 — Ambiguous query rejected as unsupported.** PLC-016 ranked first at 0.4447, below the Hybrid ambiguous minimum of 0.46. The system abstained instead of asking which club/hackathon topic the user meant. A future improvement could distinguish low-evidence ambiguity from out-of-scope requests using independently labeled development examples.

**TEST-103 and TEST-110 — Unsupported queries near or above the domain boundary.** TEST-103 received an ambiguous match to CAM-017 (campus power and sustainability) at 0.5202. TEST-110 was confidently matched to ADM-008 (installment fees) at 0.6346, even though it requested a transaction: paying the user's fee from a bank account. The first overlaps a stored campus topic; the second resembles a stored fee-policy question while requesting an action the system cannot perform. Future work could evaluate temporal-fact and transactional-intent distinctions on new labeled data.

## B. INDEPENDENT CHALLENGE ERROR ANALYSIS

The challenge configuration remained frozen at 0.3 lexical / 0.7 semantic weights and the configured thresholds. Hybrid had Top-3 Accuracy of 95.83%, Decision Accuracy of 50.00%, Unsupported Rejection of 100%, and Incorrect Answer Rate among accepted answerable queries of 0%. It correctly handled 2 of 8 ambiguous queries.

The error artifact, results/challenge/hybrid_error_analysis.csv, contains 20 incorrect Hybrid outcomes with expected and predicted states, FAQ IDs, Top-1 and Top-2 scores, margin, and a likely-reason category. Important patterns include:

- **Expected FAQ retrieved but rejected:** CH-007 ranked expected FAQ PLC-014 first at 0.4246, below the 0.46 ambiguous minimum, so the result was unsupported. CH-011 (SCH-018), CH-012 (EXM-010), CH-014 (CAM-014), and CH-018 (HST-013) show the same broad pattern: expected FAQ at Top-1 but below the confidence floor.
- **Retrieval confusion:** CH-021 expected SUP-012 (student travel grant) but ranked CAM-012 first at 0.4011 and rejected the query. CH-003 ranked ACA-016 above the expected ACA-002. These are plausible semantic/lexical confusions, not proof of a single component failure.
- **Ambiguous treated as unsupported:** CH-026 expected ambiguity across tuition, hostel, and transport costs but was rejected, with ADM-007 first at 0.3949. CH-025, CH-027, CH-028, and CH-031 were also rejected instead of clarified.
- **Ambiguous incorrectly accepted:** CH-030 expected ambiguity among travel/transport support options but was confidently matched to PLC-018 at 0.5673, with a 0.1021 margin.
- **Spelling/abbreviation difficulty:** Three of the four typo/abbreviation queries were incorrect for Hybrid. CH-022 expected SUP-009 but ranked CAM-016 first; the expected FAQ appeared second, yet the top score of 0.4253 remained below the 0.46 floor. CH-021's misspelled “journy” query did not retrieve SUP-012 in its Top-3. CH-023 retrieved HST-011 at Top-1 but rejected it at 0.3616.

These examples explain why high Top-3 retrieval (95.83%) coexists with lower decision accuracy and answer acceptance. The confidence gate avoided incorrect accepted answers on the answerable challenge subset, but it also rejected many queries with relevant FAQs. Semantic alone scored higher than Hybrid on several challenge metrics; the configuration was not switched because doing so after inspecting challenge outcomes would make this set a model-selection set.

### Possible future work (not applied)

A future cycle could collect additional human-reviewed challenge examples, clarify ambiguous labels with domain reviewers, and study confidence calibration and shorthand handling using a fresh development set. A new untouched evaluation set would then be needed for final reporting. None of these changes were applied to the implementation or configuration after this evaluation.
