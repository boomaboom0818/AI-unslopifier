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

# Inter-sentence discourse connectors whose polarity (contrastive vs additive vs causal)
# cannot be verified by single-sentence NLI alone. Handled separately at clause/discourse level.
DISCOURSE_CONNECTORS = frozenset({
    "however", "nevertheless", "nonetheless", "conversely", "instead", "otherwise",
    "whereas", "although", "though", "yet", "still",
    "moreover", "furthermore", "additionally", "similarly", "likewise", "also", "besides",
    "therefore", "thus", "hence", "consequently", "accordingly", "meanwhile",
})

PROTECTED_LEXICON = (
    NEGATION_AND_POLARITY
    | QUANTIFIERS_AND_ABSOLUTES
    | EPISTEMIC_AND_EVIDENTIAL
    | DIRECTIONAL_AND_COMPARATIVE
    | DISCOURSE_CONNECTORS
)

# Regex for parenthetical citations or bracketed references like (Smith, 2020) or [12]
_PAREN_PATTERN = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_QUOTE_PATTERN = re.compile(
    r'"[^"]*"|“[^”]*”'
    r"|(?<!\w)'(?:[^']|(?<=\w)'(?=\w)){3,}'(?!\w)"
    r"|(?<!\w)‘(?:[^’]|(?<=\w)’(?=\w)){3,}’(?!\w)"
)
_NUM_PATTERN = re.compile(r"\b\d+(?:[.,%/-]\d+)*\b")
_WORD_PATTERN = re.compile(r"\b[A-Za-z]+\b")
_HYPHEN_COMPOUND_PATTERN = re.compile(r"\b[A-Za-z]{2,}(?:-[A-Za-z]{2,})+\b")

_STRICT_LOCKED_ENT_LABELS = frozenset({
    "PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "EVENT",
    "WORK_OF_ART", "LAW", "DATE", "PERCENT", "MONEY", "QUANTITY",
})

CRITICAL_LOCKED_WORDS = (
    NEGATION_AND_POLARITY
    | QUANTIFIERS_AND_ABSOLUTES
    | EPISTEMIC_AND_EVIDENTIAL
)

# Mutually exclusive antonym / semantic-opposition pairs that must never be swapped
# in either direction (prevents shade->light, monolingual->bilingual, absorb->scatter, etc.).
ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("shade", "light"),
    ("shade", "sunlight"),
    ("absorb", "scatter"),
    ("absorb", "reflect"),
    ("absorb", "emit"),
    ("absorb", "release"),
    ("absorbs", "scatters"),
    ("absorbs", "reflects"),
    ("absorbs", "emits"),
    ("monolingual", "bilingual"),
    ("monolingual", "multilingual"),
    ("humidity", "rainfall"),
    ("humidity", "precipitation"),
    ("rural", "urban"),
    ("indoor", "outdoor"),
    ("public", "private"),
    ("online", "offline"),
    ("local", "global"),
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("increasing", "decreasing"),
    ("rise", "fall"),
    ("rises", "falls"),
    ("rising", "falling"),
    ("grow", "shrink"),
    ("grows", "shrinks"),
    ("expand", "contract"),
    ("higher", "lower"),
    ("more", "less"),
    ("more", "fewer"),
    ("gain", "loss"),
    ("gains", "losses"),
    ("benefit", "harm"),
    ("benefits", "harms"),
    ("improve", "worsen"),
    ("improves", "worsens"),
    ("improved", "worsened"),
    ("strengthen", "weaken"),
    ("strengthens", "weakens"),
    ("accelerate", "slow"),
    ("suppress", "stimulate"),
    ("suppresses", "stimulates"),
    ("inhibit", "activate"),
    ("promote", "prevent"),
    ("reduce", "raise"),
    ("reduces", "raises"),
    ("lower", "raise"),
    ("lowers", "raises"),
    ("cool", "warm"),
    ("cools", "warms"),
    ("cooling", "warming"),
    ("hot", "cold"),
    ("hotter", "colder"),
    ("safe", "dangerous"),
    ("safe", "unsafe"),
    ("reliable", "unreliable"),
    ("stable", "unstable"),
    ("valid", "invalid"),
    ("true", "false"),
    ("legal", "illegal"),
    ("authorized", "unauthorized"),
    ("reversible", "irreversible"),
    ("early", "late"),
    ("before", "after"),
    ("prior", "subsequent"),
    ("temporary", "permanent"),
    ("ancient", "modern"),
    ("start", "stop"),
    ("begin", "end"),
    ("open", "close"),
    ("accept", "reject"),
    ("allow", "forbid"),
    ("include", "exclude"),
    ("preserve", "destroy"),
    ("protect", "harm"),
    ("repair", "replace"),
    ("innate", "adaptive"),
    ("autoimmune", "infectious"),
    ("cytokine", "toxin"),
    ("antigen", "antibody"),
    ("antigens", "antibodies"),
    ("epithelial", "bacterial"),
    ("buildings", "vehicles"),
    ("roads", "vehicles"),
    ("sender", "receiver"),
    ("buyer", "seller"),
    ("teacher", "student"),
    ("employer", "employee"),
    ("patient", "doctor"),
    ("producer", "consumer"),
    ("mitigate", "eliminate"),
    ("mitigate", "prevent"),
    ("curb", "eliminate"),
    ("reduce", "eliminate"),
    ("limit", "eliminate"),
    ("cut", "fix"),
)

_ANTONYM_MAP: dict[str, set[str]] = {}
for _a, _b in ANTONYM_PAIRS:
    _ANTONYM_MAP.setdefault(_a, set()).add(_b)
    _ANTONYM_MAP.setdefault(_b, set()).add(_a)

_NEG_PREFIXES = ("un", "in", "im", "non", "dis", "anti", "de")


def extract_hyphenated_compounds(text: str) -> list[str]:
    """Return hyphenated technical/domain compounds (e.g. 'short-chain', 'human-made')."""
    seen: list[str] = []
    seen_low: set[str] = set()
    for m in _HYPHEN_COMPOUND_PATTERN.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        if low not in seen_low:
            seen_low.add(low)
            seen.append(tok)
    return seen


def _compound_preserved(compound: str, cand_lower: str) -> bool:
    """Allow exact hyphenated form or space-separated equivalent with same stems in order."""
    low = compound.lower()
    if low in cand_lower:
        return True
    parts = low.split("-")
    spaced = " ".join(parts)
    if spaced in cand_lower:
        return True
    # Also allow concatenated form for standard compounds like 'proinflammatory'
    if "".join(parts) in cand_lower:
        return True
    return False


def check_antonym_flips(orig: str, cand: str) -> list[str]:
    """Detect antonym / semantic-opposition swaps introduced in `cand` relative to `orig`."""
    orig_words = {w.lower() for w in _WORD_PATTERN.findall(orig)}
    cand_words = {w.lower() for w in _WORD_PATTERN.findall(cand)}
    lost = orig_words - cand_words
    added = cand_words - orig_words
    violations: list[str] = []

    for w in sorted(lost):
        opps = _ANTONYM_MAP.get(w)
        if opps:
            hit = opps & added
            if hit:
                violations.append(f"antonym_flip:{w}->{sorted(hit)[0]}")
                continue
        # Prefix-negation check (e.g. reliable <-> unreliable, authorized <-> unauthorized)
        for pfx in _NEG_PREFIXES:
            if w.startswith(pfx) and len(w) > len(pfx) + 3:
                stem = w[len(pfx) :]
                if stem in added:
                    violations.append(f"polarity_prefix_flip:{w}->{stem}")
                    break
            elif (pfx + w) in added and len(w) >= 4:
                violations.append(f"polarity_prefix_flip:{w}->{pfx + w}")
                break

    return violations


_COMMON_LONG_ABSTRACT_NOUNS = frozenset({
    "achievement", "achievements", "application", "applications",
    "combination", "combinations", "competition", "composition",
    "consequence", "consequences", "consistency", "convenience", "conveniences",
    "description", "descriptions", "development", "developments",
    "distinction", "distinctions", "environment", "environments",
    "expectation", "expectations", "explanation", "explanations",
    "exploration", "flexibility", "frustration", "frustrations",
    "imagination", "improvement", "improvements", "information",
    "integration", "interaction", "interactions", "measurement", "measurements",
    "observation", "observations", "opportunity", "opportunities",
    "performance", "perspective", "perspectives", "possibility", "possibilities",
    "probability", "probabilities", "recognition", "relationship", "relationships",
    "reliability", "requirement", "requirements", "temperature", "temperatures",
    "uncertainty", "uncertainties",
})


def extract_salient_domain_terms(doc: "Doc") -> set[str]:
    """Identify acronyms, technical/domain compounds, and specialized nouns to protect."""
    terms: set[str] = set()
    for tok in doc:
        text = tok.text
        if not text.isalpha():
            continue
        # Acronyms / uppercase abbreviations (NMT, LSTM, UHI, RCT, PBFT, DNA)
        if len(text) >= 2 and sum(1 for c in text if c.isupper()) >= 2:
            terms.add(text.lower())
            continue
        # Technical/scientific morphology or long specialized domain nouns
        low = text.lower()
        if tok.pos_ in {"NOUN", "PROPN"} and len(low) >= 11 and low not in _COMMON_LONG_ABSTRACT_NOUNS:
            terms.add(low)
    return terms


_CALENDAR_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|century)\b",
    flags=re.IGNORECASE,
)

# Correlative additive formula ("not only/just/merely X, but (also) Y") is NOT a negation
# or restrictive quantifier — it means "both X and Y". Exempt its "not" + "only/just/merely"
# tokens in `audit_hard_locks` so formulaic contrast idioms can be rewritten naturally.
_CORRELATIVE_CONTRAST_RE = re.compile(
    r"\bnot\s+(only|just|merely)\b(?=[^.;:!?]{1,140}\bbut\b)",
    flags=re.IGNORECASE,
)


def _is_strict_entity(ent) -> bool:
    if ent.label_ not in _STRICT_LOCKED_ENT_LABELS:
        return False
    text = ent.text.strip()
    if len(text) < 2:
        return False
    if ent.label_ == "DATE":
        return bool(re.search(r"\d", text) or _CALENDAR_RE.search(text))
    return True


def audit_hard_locks(
    orig: str,
    cand: str,
    nlp,
    *,
    check_domain_terms: bool = False,
    check_antonyms: bool = False,
    check_comparatives: bool = False,
    custom_locked_terms: set[str] | None = None,
    orig_doc=None,
) -> list[str]:
    """Audit that `cand` preserves all hard-locked spans and critical tokens from `orig`."""
    violations: list[str] = []

    for m in _QUOTE_PATTERN.finditer(orig):
        span = m.group(0)
        if span not in cand:
            violations.append(f"quote_altered:{span}")

    for m in _PAREN_PATTERN.finditer(orig):
        span = m.group(0)
        if span not in cand:
            violations.append(f"paren_altered:{span}")

    orig_nums = Counter(_NUM_PATTERN.findall(orig))
    cand_nums = Counter(_NUM_PATTERN.findall(cand))
    for num, cnt in orig_nums.items():
        if cand_nums[num] < cnt:
            violations.append(f"number_missing:{num}")

    if orig_doc is None:
        orig_doc = nlp(orig)
    cand_lower = cand.lower()
    for ent in orig_doc.ents:
        if _is_strict_entity(ent):
            if ent.text.lower() not in cand_lower:
                violations.append(f"entity_missing:{ent.label_}:{ent.text}")

    orig_words = Counter(w.lower() for w in _WORD_PATTERN.findall(orig))
    quote_ranges = _char_ranges(_QUOTE_PATTERN, orig)
    for m in _CORRELATIVE_CONTRAST_RE.finditer(orig):
        if quote_ranges and _in_ranges(m.start(), m.end(), quote_ranges):
            continue
        orig_words["not"] = max(0, orig_words["not"] - 1)
        kw = m.group(1).lower()
        orig_words[kw] = max(0, orig_words[kw] - 1)
    cand_words = Counter(w.lower() for w in _WORD_PATTERN.findall(cand))
    for w, cnt in orig_words.items():
        if cnt > 0 and w in CRITICAL_LOCKED_WORDS and cand_words[w] < cnt:
            violations.append(f"critical_word_altered:{w}({cnt}->{cand_words[w]})")

    if custom_locked_terms:
        for term in sorted(custom_locked_terms):
            t_clean = term.strip().lower()
            if t_clean and t_clean in orig.lower() and t_clean not in cand_lower:
                violations.append(f"custom_term_missing:{term.strip()}")

    if check_domain_terms:
        for comp in extract_hyphenated_compounds(orig):
            if not _compound_preserved(comp, cand_lower):
                violations.append(f"compound_altered:{comp}")
        for term in sorted(extract_salient_domain_terms(orig_doc)):
            # Preserve acronyms/abbreviations strictly (case-insensitive word match)
            if len(term) <= 6 and not re.search(rf"\b{re.escape(term)}\b", cand_lower):
                violations.append(f"domain_acronym_missing:{term}")

    if check_comparatives:
        orig_comp_tags = Counter(
            t.tag_ for t in orig_doc if t.tag_ in {"JJR", "JJS", "RBR", "RBS"} and t.is_alpha
        )
        if orig_comp_tags:
            cand_doc = nlp(cand)
            cand_comp_tags = Counter(
                t.tag_ for t in cand_doc if t.tag_ in {"JJR", "JJS", "RBR", "RBS"} and t.is_alpha
            )
            orig_total = sum(orig_comp_tags.values())
            cand_total = sum(cand_comp_tags.values())
            if orig_total >= 2 and cand_total == 0:
                violations.append(f"comparatives_dropped:{orig_total}->0")

    if check_antonyms:
        violations.extend(check_antonym_flips(orig, cand))

    return violations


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
    if tok.idx > sent_offset and (text[0].isupper() or text.isupper()):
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
