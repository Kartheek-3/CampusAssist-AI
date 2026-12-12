"""Controlled-vocabulary spelling corrector derived from the knowledge base."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable

try:
    from rapidfuzz.distance import DamerauLevenshtein

    def _edit_distance(a: str, b: str) -> int:
        return int(DamerauLevenshtein.distance(a, b))

    def _norm_similarity(a: str, b: str) -> float:
        return float(DamerauLevenshtein.normalized_similarity(a, b))

except ImportError:  # pragma: no cover - fallback when rapidfuzz is not installed

    def _edit_distance(a: str, b: str) -> int:
        if a == b:
            return 0
        la, lb = len(a), len(b)
        dp = list(range(lb + 1))
        for i in range(1, la + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, lb + 1):
                cur = dp[j]
                cost = 0 if a[i - 1] == b[j - 1] else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
        return dp[lb]

    def _norm_similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()


NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "neither",
        "never",
        "none",
        "nothing",
        "nowhere",
        "without",
        "cannot",
        "cant",
        "wont",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "havent",
        "hasnt",
        "hadnt",
        "shouldnt",
        "wouldnt",
        "couldnt",
    }
)

PROTECTED_TECHNICAL_TERMS: frozenset[str] = frozenset(
    {
        "btech",
        "mtech",
        "mca",
        "mba",
        "bca",
        "bsc",
        "msc",
        "phd",
        "cgpa",
        "sgpa",
        "gpa",
        "erp",
        "lms",
        "ieee",
        "acm",
        "nptel",
        "swayam",
        "mooc",
        "aicte",
        "ugc",
        "naac",
        "nba",
        "nirf",
        "gate",
        "cat",
        "gre",
        "toefl",
        "ielts",
        "jee",
        "cet",
        "tcs",
        "infosys",
        "wipro",
        "cognizant",
        "accenture",
        "capgemini",
        "deloitte",
        "zoho",
        "wifi",
        "lan",
        "vpn",
        "sso",
        "otp",
        "pdf",
        "csv",
        "faq",
        "atkt",
        "kt",
        "noc",
        "lor",
        "hod",
        "tpo",
        "nss",
        "ncc",
        "hackathon",
        "python",
        "bitcoin",
        "crypto",
        "weather",
        "flight",
        "movie",
        "netflix",
        "spotify",
        "uber",
        "pizza",
    }
)

# Common English function words so we do not falsely "correct" ordinary out-of-vocabulary
# conversational words into unrelated college terms.
COMMON_ENGLISH_WORDS: frozenset[str] = frozenset(
    {
        "about",
        "above",
        "after",
        "again",
        "against",
        "also",
        "always",
        "among",
        "another",
        "around",
        "because",
        "before",
        "being",
        "below",
        "between",
        "book",
        "both",
        "bring",
        "build",
        "called",
        "cannot",
        "change",
        "check",
        "come",
        "could",
        "current",
        "does",
        "done",
        "down",
        "during",
        "each",
        "either",
        "enough",
        "even",
        "every",
        "find",
        "first",
        "from",
        "further",
        "give",
        "going",
        "good",
        "great",
        "have",
        "having",
        "help",
        "here",
        "ignore",
        "into",
        "just",
        "know",
        "last",
        "like",
        "list",
        "long",
        "look",
        "make",
        "many",
        "more",
        "most",
        "much",
        "must",
        "name",
        "need",
        "next",
        "only",
        "other",
        "over",
        "part",
        "people",
        "please",
        "price",
        "program",
        "provide",
        "really",
        "recommend",
        "same",
        "should",
        "show",
        "some",
        "sorting",
        "still",
        "such",
        "sure",
        "take",
        "tell",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "think",
        "this",
        "those",
        "through",
        "ticket",
        "time",
        "tomorrow",
        "under",
        "until",
        "usually",
        "very",
        "want",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "without",
        "work",
        "would",
        "write",
        "your",
    }
)


@dataclass(frozen=True)
class SpellCorrection:
    """Record of a single token-level spelling correction."""

    original: str
    corrected: str
    edit_distance: int
    similarity: float


class ControlledSpellCorrector:
    """KB-derived controlled-vocabulary spelling corrector.

    Only corrects tokens that:
    - are purely alphabetic and at least `min_token_length` characters long,
    - are not already present in the KB vocabulary, protected technical terms, negations,
      or common English words,
    - match a KB vocabulary word within `max_edit_distance` and `similarity_threshold`,
      with matching first character (for short tokens) to prevent false-positive rewrites
      on out-of-domain words.
    """

    def __init__(
        self,
        vocabulary: Iterable[str],
        max_edit_distance: int = 2,
        min_token_length: int = 4,
        similarity_threshold: float = 0.80,
    ) -> None:
        self.vocabulary: frozenset[str] = frozenset(
            w.lower() for w in vocabulary if w and w.isalpha() and len(w) >= 2
        )
        self.max_edit_distance = max_edit_distance
        self.min_token_length = min_token_length
        self.similarity_threshold = similarity_threshold

        # Pre-bucket vocabulary by word length for fast candidate filtering.
        self._by_length: dict[int, list[str]] = {}
        for word in sorted(self.vocabulary):
            self._by_length.setdefault(len(word), []).append(word)

    def should_skip(self, token: str, raw_token: str | None = None) -> bool:
        """Return True if token must not be spell-corrected."""
        if not token or not token.isalpha():
            return True
        if len(token) < self.min_token_length:
            return True
        if raw_token and raw_token.isupper() and len(raw_token) >= 2:
            # Preserve uppercase acronyms such as CGPA, GATE, TCS, ERP
            return True
        lower = token.lower()
        if (
            lower in self.vocabulary
            or lower in NEGATION_WORDS
            or lower in PROTECTED_TECHNICAL_TERMS
            or lower in COMMON_ENGLISH_WORDS
        ):
            return True
        return False

    def correct_token(
        self,
        token: str,
        raw_token: str | None = None,
    ) -> tuple[str, SpellCorrection | None]:
        """Return (possibly corrected token, SpellCorrection metadata if changed)."""
        lower = token.lower()
        if self.should_skip(lower, raw_token=raw_token):
            return lower, None

        candidates: list[str] = []
        for length in range(
            max(2, len(lower) - self.max_edit_distance),
            len(lower) + self.max_edit_distance + 1,
        ):
            candidates.extend(self._by_length.get(length, ()))

        best_word: str | None = None
        best_dist = self.max_edit_distance + 1
        best_sim = 0.0

        for cand in candidates:
            if len(cand) < self.min_token_length:
                continue
            # Require matching initial letter unless edit distance is 1 transposition/typo on longer words
            if cand[0] != lower[0] and len(lower) < 6:
                continue

            dist = _edit_distance(lower, cand)
            if dist > self.max_edit_distance:
                continue

            sim = _norm_similarity(lower, cand)
            if sim < self.similarity_threshold:
                continue

            # Prefer smaller edit distance, then higher similarity, then shorter length delta
            if (dist < best_dist) or (dist == best_dist and sim > best_sim):
                best_word = cand
                best_dist = dist
                best_sim = sim

        if best_word is None or best_word == lower:
            return lower, None

        return best_word, SpellCorrection(
            original=lower,
            corrected=best_word,
            edit_distance=best_dist,
            similarity=round(best_sim, 4),
        )
