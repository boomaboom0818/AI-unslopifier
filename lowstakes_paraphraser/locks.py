"""Hard-lock engine to protect factual, logical, epistemic, and structural tokens."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spacy.tokens import Doc, Span, Token

from .config import ParaphraserConfig

# Words whose replacement easily flips truth conditions, scope, or epistemic certainty.
NEGATION_AND_POLARITY = frozenset({
    "not", "never", "no", "none", "neither", "nor", "nothing", "nowhere", "nobody",
    "hardly", "scarcely", "barely", "seldom", "rarely", "without", "lack", "lacking",
    "fail", "failed", "failing", "unable", "impossible", "false", "untrue", "invalid",
    "incorrect", "wrong", "deny", "denied", "reject", "rejected", "refuse", "refused",
})

QUANTIFIERS_AND_ABSOLUTES = frozenset({
    "all", "every", "each", "any", "some", "most", "many", "few", "several", "both",
    "only", "solely", "exclusively", "merely", "just", "always", "entirely", "completely",
    "totally", "absolutely", "wholly", "purely", "strictly", "single", "double", "triple",
    "half", "zero", "unique", "maximum", "minimum", "exact", "exactly",
})

EPISTEMIC_AND_EVIDENTIAL = frozenset({
    "prove", "proved", "proven", "proves", "proving",
    "disprove", "disproved", "disproven", "refute", "refuted", "refutes",
    "confirm", "confirmed", "confirms", "verify", "verified", "falsify", "falsified",
    "demonstrate", "demonstrated", "establish", "established",
    "suggest", "suggested", "suggests", "imply", "implied", "implies",
    "indicate", "indicated", "indicates", "claim", "claimed", "claims",
    "allege", "alleged", "speculate", "speculated", "hypothesize", "hypothesized",
    "assume", "assumed", "guarantee", "guaranteed", "entail", "entailed",
    "certain", "certainly", "definitely", "undoubtedly", "probably", "possibly",
    "likely", "unlikely", "perhaps", "maybe", "presumably", "allegedly", "apparently",
    "must", "should", "might", "may", "could", "would", "ought", "need",
})

DIRECTIONAL_AND_COMPARATIVE = frozenset({
    "more", "less", "most", "least", "greater", "fewer", "higher", "lower",
    "increase", "increased", "increases", "increasing",
    "decrease", "decreased", "decreases", "decreasing",
    "rise", "rose", "risen", "fall", "fell", "fallen",
    "grow", "grew", "grown", "shrink", "shrank", "shrunk",
    "exceed", "exceeded", "above", "below", "before", "after", "prior", "subsequent",
    "first", "second", "third", "last", "final", "initial", "primary", "secondary",
    "positive", "negative", "north", "south", "east", "west", "left", "right",
})

PROTECTED_LEXICON = (
    NEGATION_AND_POLARITY
    | QUANTIFIERS_AND_ABSOLUTES
    | EPISTEMIC_AND_EVIDENTIAL
    | DIRECTIONAL_AND_COMPARATIVE
)

# Regex for parenthetical citations or bracketed references like (Smith, 2020) or [12]
_PAREN_PATTERN = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_QUOTE_PATTERN = re.compile(r'"[^"]*"|“[^”]*”|\'[^\']{3,}\'')


@dataclass(frozen=True)
class LockStatus:
    locked: bool
    reason: str = ""


def _char_ranges(pattern: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def _in_ranges(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    for r_start, r_end in ranges:
        if start >= r_start and end <= r_end:
            return True
    return False


def compute_document_topic_nouns(doc: "Doc", min_count: int) -> set[str]:
    """Identify repeated nouns that represent core subject matter in the document."""
    if min_count <= 0:
        return set()
    counts: Counter[str] = Counter()
    for tok in doc:
        if tok.pos_ in {"NOUN", "PROPN"} and tok.is_alpha and len(tok.text) >= 4:
            counts[tok.lemma_.lower()] += 1
    return {lemma for lemma, cnt in counts.items() if cnt >= min_count}


def evaluate_sentence_locks(
    sent: "Span",
    config: ParaphraserConfig,
    topic_nouns: set[str] | None = None,
) -> dict[int, LockStatus]:
    """Return LockStatus keyed by token index within `sent` (0..len(sent)-1)."""
    sent_text = sent.text
    sent_offset = sent.start_char

    quote_ranges = _char_ranges(_QUOTE_PATTERN, sent_text) if config.lock_quoted_spans else []
    paren_ranges = _char_ranges(_PAREN_PATTERN, sent_text) if config.lock_parentheticals else []
    custom_locked = {t.lower() for t in config.custom_locked_terms}
    topic_nouns = topic_nouns or set()

    # Map document-level token indices belonging to named entities
    ent_token_indices: dict[int, str] = {}
    for ent in sent.ents:
        for tok in ent:
            ent_token_indices[tok.i] = ent.label_

    locks: dict[int, LockStatus] = {}
    for local_idx, tok in enumerate(sent):
        locks[local_idx] = _check_token_lock(
            tok=tok,
            sent_offset=sent_offset,
            ent_token_indices=ent_token_indices,
            quote_ranges=quote_ranges,
            paren_ranges=paren_ranges,
            topic_nouns=topic_nouns,
            custom_locked=custom_locked,
            config=config,
        )
    return locks


def _check_token_lock(
    tok: "Token",
    sent_offset: int,
    ent_token_indices: dict[int, str],
    quote_ranges: list[tuple[int, int]],
    paren_ranges: list[tuple[int, int]],
    topic_nouns: set[str],
    custom_locked: set[str],
    config: ParaphraserConfig,
) -> LockStatus:
    text = tok.text
    lower = text.lower()
    lemma = tok.lemma_.lower()

    if tok.is_space or tok.is_punct:
        return LockStatus(True, "punct_or_space")

    if not text.isalpha():
        return LockStatus(True, "non_alpha_or_numeric")

    if len(text) < config.min_word_length:
        return LockStatus(True, "short_word")

    if tok.i in ent_token_indices:
        return LockStatus(True, f"named_entity:{ent_token_indices[tok.i]}")

    # Protect capitalized mid-sentence words (often acronyms or proper nouns missed by NER)
    if tok.i > tok.sent.start and (text[0].isupper() or text.isupper()):
        return LockStatus(True, "mid_sentence_capitalized")

    rel_start = tok.idx - sent_offset
    rel_end = rel_start + len(text)
    if quote_ranges and _in_ranges(rel_start, rel_end, quote_ranges):
        return LockStatus(True, "inside_quotes")

    if paren_ranges and _in_ranges(rel_start, rel_end, paren_ranges):
        return LockStatus(True, "inside_parenthetical")

    if tok.pos_ not in config.eligible_pos:
        return LockStatus(True, f"pos:{tok.pos_}")

    if lower in custom_locked or lemma in custom_locked:
        return LockStatus(True, "custom_locked")

    if lower in PROTECTED_LEXICON or lemma in PROTECTED_LEXICON:
        return LockStatus(True, "logical_or_epistemic")

    # Lock comparative/superlative adjectives & adverbs (JJR/JJS/RBR/RBS)
    if tok.tag_ in {"JJR", "JJS", "RBR", "RBS"}:
        return LockStatus(True, f"comparative:{tok.tag_}")

    if tok.pos_ == "NOUN" and lemma in topic_nouns:
        return LockStatus(True, "document_topic_noun")

    return LockStatus(False, "")
