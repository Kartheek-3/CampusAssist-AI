# Data and Evaluation Files

## Fictional Demonstration Content

knowledge_base.json describes Horizon Institute of Technology, a fictional demonstration college. Its answers, policies, fees, dates, contacts, and source references are project data, not verified real institutional information.

## Knowledge Base

knowledge_base.json contains 160 FAQs across ten categories:

| Category | Entries |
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

Each entry includes faq_id, question, answer, category, alternative_questions, tags, source_reference, and verification_status. The first six categories meet the assignment category list; the additional categories broaden the demonstration scope. New entries can be validated and added in the Knowledge Base Explorer, or supplied in JSON using the same schema.

## Query CSV Schema

The evaluation CSV files use these fields:

- query_id
- query_text
- query_type
- expected_decision
- expected_faq_ids
- expected_category
- split

Multiple expected FAQ IDs are separated with a vertical bar. Unsupported queries have blank expected FAQ IDs and category. Ambiguous queries can identify multiple plausible FAQs; their expected category is blank when the alternatives span categories.

## Development Set

development_queries.csv contains 60 queries. It is used for development-only hybrid weight tuning, per-strategy confidence threshold tuning, and default strategy selection. It is not the final test set.

## Official Test Set

test_queries.csv contains 112 queries and is used for final evaluation reporting after development configuration and model selection are frozen. It did not select the default strategy. The development and Official Test queries were authored alongside the project knowledge base, so the Official Test Set is held out for project evaluation but is not an external human benchmark.

## Independent Challenge Set

independent_challenge_queries.csv contains 40 additional queries: 20 ordinary answerable paraphrases, 4 additional typo/abbreviation answerable queries, 8 ambiguous queries, and 8 unsupported queries. It covers the six required assignment categories plus other college-helpdesk areas.

This Independent Challenge Set was evaluated after configuration freeze. Its runner evaluates TF-IDF, Semantic, and Hybrid without tuning or model selection and writes results under results/challenge/. The set is an additional robustness evaluation, not a standardized external benchmark.

The normalized overlap audit found 0 exact matches against KB question formulations, 0 against development queries, 0 against Official Test queries, and 0 duplicate challenge queries. It applied NFKC normalization, lowercasing, punctuation removal, and whitespace collapse before exact matching and Python SequenceMatcher comparison. The highest measured similarity was approximately 0.537, below the 0.82 high-similarity flag threshold. This text-similarity screen does not establish that the set is fully independent of the project authoring process.

## Sample Extension

sample_kb_extension.json demonstrates an additional fictional Campus Facilities FAQ. It does not change the active knowledge base unless added explicitly.

## Embedding Cache

.cache/ stores generated semantic embeddings and associated metadata. Entries are derived cache artifacts, not source data. Cache validity depends on the KB content, preprocessing signature, and model name; stale entries are rebuilt by the semantic retriever. The cache can be recreated when needed.
