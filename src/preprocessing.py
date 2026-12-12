"""Dual-track NLP preprocessing pipeline for CampusAssist AI.

Provides separate tracks for:
1. Lexical preprocessing (TF-IDF): Unicode/case/whitespace normalization, negation-preserving
   contraction handling, abbreviation expansion, KB-controlled spell correction, and
   selective stop-word removal.
2. Semantic preprocessing (Sentence Transformers): Unicode/whitespace normalization,
   non-destructive abbreviation expansion, and high-confidence spell correction while
   preserving full grammatical context, word order, and negations.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from src.config import AppConfig
from src.spell_corrector import ControlledSpellCorrector, NEGATION_WORDS, SpellCorrection


# Domain-specific abbreviation and shorthand expansions
ABBREVIATION_MAP: dict[str, str] = {
    "adm": "admission",
    "adms": "admissions",
    "acad": "academic",
    "acads": "academics",
    "appln": "application",
    "app": "application",
    "attnd": "attendance",
    "btech": "btech",
    "mtech": "mtech",
    "dept": "department",
    "depts": "departments",
    "doc": "document",
    "docs": "documents",
    "elig": "eligibility",
    "engg": "engineering",
    "exam": "examination",
    "exams": "examinations",
    "grad": "graduation",
    "hod": "head of department",
    "id": "identity card",
    "info": "information",
    "lab": "laboratory",
    "labs": "laboratories",
    "lib": "library",
    "lor": "letter of recommendation",
    "mc": "migration certificate",
    "noc": "no objection certificate",
    "pg": "postgraduate",
    "ug": "undergraduate",
    "proc": "process",
    "prof": "professor",
    "profs": "professors",
    "reg": "registration",
    "req": "requirement",
    "reqs": "requirements",
    "reval": "revaluation",
    "schol": "scholarship",
    "sem": "semester",
    "sems": "semesters",
    "spec": "specialization",
    "stats": "statistics",
    "stud": "student",
    "supp": "supplementary",
    "tc": "transfer certificate",
    "temp": "temporary",
    "tpo": "training and placement office",
    "trans": "transportation",
    "uni": "university",
    "atkt": "backlog",
    "kt": "backlog",
    "wi-fi": "wifi",
}

# Contraction expansions that preserve negation and clarify auxiliary verbs
CONTRACTION_MAP: dict[str, str] = {
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "doesnt": "does not",
    "didn't": "did not",
    "didnt": "did not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "couldn't": "could not",
    "couldn": "could not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "what's": "what is",
    "where's": "where is",
    "when's": "when is",
    "how's": "how is",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
}

# Selective stop words for lexical retrieval.
# Explicitly EXCLUDES negation words and informative question/modal markers where needed.
SELECTIVE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "am",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "they",
        "their",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "of",
        "to",
        "in",
        "for",
        "on",
        "at",
        "by",
        "with",
        "from",
        "as",
        "about",
        "into",
        "or",
        "and",
        "if",
        "how",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "can",
        "could",
        "would",
        "should",
        "will",
        "may",
        "might",
        "please",
        "kindly",
        "tell",
        "give",
        "get",
        "got",
        "there",
        "here",
        "any",
        "some",
        "usually",
        "doesnt",  # handled by contraction expansion before stop-word step
    }
)


@dataclass(frozen=True)
class PreprocessedText:
    """Structured output from the dual-track NLP preprocessing pipeline."""

    original: str
    normalized: str
    tokens: tuple[str, ...]
    lexical_tokens: tuple[str, ...]
    lexical_text: str
    semantic_text: str
    expanded_abbreviations: dict[str, str] = field(default_factory=dict)
    spell_corrections: tuple[SpellCorrection, ...] = field(default_factory=tuple)
    preserved_negations: tuple[str, ...] = field(default_factory=tuple)


class TextPreprocessor:
    """Modular, configurable NLP preprocessor supporting lexical and semantic tracks."""

    def __init__(
        self,
        config: AppConfig,
        spell_corrector: ControlledSpellCorrector | None = None,
    ) -> None:
        self.config = config
        self.spell_corrector = spell_corrector

    def normalize_unicode_and_whitespace(self, text: str) -> str:
        """Normalize Unicode characters, smart apostrophes/quotes, and collapse whitespace."""
        norm = unicodedata.normalize(self.config.unicode_normalization, text)
        norm = norm.replace("\u2019", "'").replace("\u2018", "'")
        norm = norm.replace("\u201c", '"').replace("\u201d", '"')
        norm = norm.replace("\u2013", "-").replace("\u2014", "-")
        # Remove zero-width / non-printable control characters except basic space
        norm = "".join(ch for ch in norm if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")
        norm = re.sub(r"\s+", " ", norm).strip()
        return norm

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text into words while keeping hyphenated/apostrophe tokens intact."""
        return re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", text)

    def preprocess(self, text: str) -> PreprocessedText:
        """Run both lexical and semantic preprocessing tracks on an input string."""
        normalized = self.normalize_unicode_and_whitespace(text)
        raw_tokens = self.tokenize(normalized)

        expanded_abbrevs: dict[str, str] = {}
        spell_corrections: list[SpellCorrection] = []
        semantic_tokens: list[str] = []
        lexical_tokens: list[str] = []
        preserved_negations: list[str] = []

        for raw_tok in raw_tokens:
            lower_tok = raw_tok.lower() if self.config.lowercase else raw_tok

            # 1. Expand contractions first so negation ("don't" -> "do not") is explicit
            if lower_tok in CONTRACTION_MAP:
                sub_tokens = CONTRACTION_MAP[lower_tok].split()
            else:
                sub_tokens = [lower_tok]

            for sub in sub_tokens:
                # 2. Expand known campus abbreviations
                if self.config.expand_abbreviations and sub in ABBREVIATION_MAP:
                    expansion = ABBREVIATION_MAP[sub]
                    if expansion != sub:
                        expanded_abbrevs[sub] = expansion
                    pieces = expansion.split()
                else:
                    pieces = [sub]

                for piece in pieces:
                    # 3. Controlled spelling correction
                    corrected_piece = piece
                    if self.config.enable_spell_correction and self.spell_corrector is not None:
                        corrected_piece, correction = self.spell_corrector.correct_token(
                            piece,
                            raw_token=raw_tok if len(pieces) == 1 and len(sub_tokens) == 1 else None,
                        )
                        if correction is not None:
                            spell_corrections.append(correction)

                    # Re-check abbreviation map in case a typo hid an abbreviation (rare)
                    semantic_tokens.append(corrected_piece)

                    # 4. Track negation & selectively remove stopwords for lexical track
                    is_neg = corrected_piece in NEGATION_WORDS
                    if is_neg:
                        preserved_negations.append(corrected_piece)

                    if (
                        self.config.remove_stopwords
                        and corrected_piece in SELECTIVE_STOPWORDS
                        and not (self.config.preserve_negations and is_neg)
                    ):
                        continue

                    lexical_tokens.append(corrected_piece)

        # Fallback: if stop-word removal emptied all tokens (e.g., "who are you"), keep semantic tokens
        if not lexical_tokens and semantic_tokens:
            lexical_tokens = list(semantic_tokens)

        lexical_text = " ".join(lexical_tokens)
        semantic_text = " ".join(semantic_tokens) if semantic_tokens else normalized.lower()

        return PreprocessedText(
            original=text,
            normalized=normalized,
            tokens=tuple(raw_tokens),
            lexical_tokens=tuple(lexical_tokens),
            lexical_text=lexical_text,
            semantic_text=semantic_text,
            expanded_abbreviations=expanded_abbrevs,
            spell_corrections=tuple(spell_corrections),
            preserved_negations=tuple(preserved_negations),
        )

    def preprocess_lexical(self, text: str) -> str:
        """Convenience helper returning lexical-track string."""
        return self.preprocess(text).lexical_text

    def preprocess_semantic(self, text: str) -> str:
        """Convenience helper returning semantic-track string."""
        return self.preprocess(text).semantic_text
