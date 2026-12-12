"""Tests for NLP preprocessing pipeline and controlled spelling correction."""

from __future__ import annotations

from src.preprocessing import TextPreprocessor


def test_unicode_whitespace_and_tokenization(preprocessor: TextPreprocessor) -> None:
    raw = "  How\u00a0do  I\u2019ll  apply   for\tB.Tech?  "
    res = preprocessor.preprocess(raw)
    assert "  " not in res.normalized
    assert "\u00a0" not in res.normalized
    assert len(res.tokens) >= 5


def test_abbreviation_expansion(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("When are the sem exams and what docs are req for tpo?")
    assert res.expanded_abbreviations.get("sem") == "semester"
    assert res.expanded_abbreviations.get("exams") == "examinations"
    assert res.expanded_abbreviations.get("docs") == "documents"
    assert "semester" in res.semantic_text
    assert "examinations" in res.semantic_text
    assert "training and placement office" in res.semantic_text


def test_controlled_spelling_correction(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("What is the admision proces for schollarship?")
    corrected_map = {c.original: c.corrected for c in res.spell_corrections}
    assert corrected_map.get("admision") == "admission"
    assert corrected_map.get("proces") == "process"
    assert corrected_map.get("schollarship") == "scholarship"
    assert "admission process" in res.lexical_text
    assert "scholarship" in res.lexical_text


def test_technical_terms_and_acronyms_preserved(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("Is CGPA required for GATE, TCS, and NPTEL?")
    assert not res.spell_corrections
    assert "cgpa" in res.lexical_tokens
    assert "gate" in res.lexical_tokens
    assert "tcs" in res.lexical_tokens
    assert "nptel" in res.lexical_tokens


def test_unrelated_out_of_domain_words_not_corrupted(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("What is the current price of Bitcoin and weather tomorrow?")
    assert not res.spell_corrections
    assert "bitcoin" in res.lexical_tokens
    assert "weather" in res.lexical_tokens


def test_negation_preserved_across_tracks(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("Can I not attend classes and still never fail?")
    assert "not" in res.preserved_negations
    assert "never" in res.preserved_negations
    assert "not" in res.lexical_tokens
    assert "never" in res.lexical_tokens

    contraction = preprocessor.preprocess("I don't have my hall ticket, can't I write exams?")
    assert "not" in contraction.lexical_tokens
    assert "cannot" in contraction.lexical_tokens


def test_lexical_vs_semantic_tracks_differ_appropriately(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("How can I apply for admission?")
    # Stop words like "how", "can", "i", "for" are removed in lexical track but kept in semantic track
    assert "how" not in res.lexical_tokens
    assert "how" in res.semantic_text.split()
    assert "apply" in res.lexical_tokens and "admission" in res.lexical_tokens


def test_documented_prompt_examples_preprocess_cleanly(preprocessor: TextPreprocessor) -> None:
    examples = [
        "How can I apply for admission?",
        "How do I get admitted?",
        "What is the admision proces?",
        "When are the sem exams?",
        "Can I get a schollarship?",
        "Which companies recruit students?",
        "Is hostel accommodation available?",
    ]
    outputs = [preprocessor.preprocess(q) for q in examples]
    assert all(out.lexical_text and out.semantic_text for out in outputs)
    assert "admission" in outputs[2].lexical_text
    assert "semester" in outputs[3].lexical_text and "examinations" in outputs[3].lexical_text
    assert "scholarship" in outputs[4].lexical_text
