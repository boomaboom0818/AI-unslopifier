"""Ultra-strict meaning, factual, tone/register, and fluency verification engine."""

from __future__ import annotations

import math
import re
import statistics
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .locks import _QUOTE_PATTERN, audit_hard_locks

if TYPE_CHECKING:
    from .scorers import BidirectionalNLIScorer, CausalPPLScorer, SemanticEmbeddingScorer

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
_SENT_SPLIT_RE = re.compile(r'[.!?]+[”’"\']*(?=\s|$)')

# Explicit English contractions (excluding possessives like "NMT's" or "residents'")
_CONTRACTION_RE = re.compile(
    r"\b(?:"
    r"(?:do|does|did|is|are|was|were|have|has|had|wo|sha|would|could|should|might|must|need)n['’]t|"
    r"(?:ca|ai)n['’]t|"
    r"(?:i|you|we|they|he|she|it|that|there|here|what|who|where|when|why|how|let)['’](?:m|re|ve|ll|d|s)|"
    r"[a-z]+['’](?:ll|ve|re)|"
    r"gonna|wanna|gotta|kinda|sorta|dunno|y['’]all"
    r")\b",
    flags=re.IGNORECASE,
)

# Informal / slang words that should never be injected into formal or neutral text
_SLANG_WORDS = frozenset({
    "gonna", "wanna", "gotta", "kinda", "sorta", "dunno", "ain't", "y'all",
    "stuff", "awesome", "super", "supercharged", "fancy", "old-school",
    "folks", "kids", "guys", "nope", "yep", "yeah", "ok", "okay", "lol",
    "tons", "bunch", "basically", "honestly", "literally", "cool", "vibe", "vibes",
    "chill", "tweak", "tweaks", "hack", "hacks", "legit", "totally",
})

_FIRST_SINGULAR = frozenset({"i", "me", "my", "mine", "myself"})
_FIRST_PLURAL = frozenset({"we", "us", "our", "ours", "ourselves"})
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself", "yourselves"})
_LATIN_ABBREV_RE = re.compile(r"\b(?:i\.e\.|e\.g\.|etc\.|vs\.|et\s+al\.)", flags=re.IGNORECASE)

# Function words that should never be capitalized mid-sentence (outside quotes)
_LOWERCASE_ONLY_MID_SENT = frozenset({
    "and", "but", "or", "nor", "for", "yet", "so",
    "the", "a", "an", "of", "in", "to", "with", "on", "at", "from", "by", "as",
    "that", "which", "who", "whom", "whose", "because", "although", "though",
    "while", "whereas", "since", "unless", "until", "however", "therefore",
    "moreover", "furthermore", "additionally", "then", "also",
})

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+[,.;:!?]")
_MISSING_SPACE_AFTER_PUNCT_RE = re.compile(r"(?<![A-Z0-9])[.!?][A-Z][a-z]")
_DOUBLE_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", flags=re.IGNORECASE)
_DOUBLE_BIGRAM_RE = re.compile(r"\b([A-Za-z]{2,}\s+[A-Za-z]{2,})\s+\1\b", flags=re.IGNORECASE)
_BAD_PUNCT_SEQ_RE = re.compile(r"(?:,\.|,\s*,|\.,|;;|::|\?\!|\!\?|\.{2}(?!\.))")
_DANGLING_SEMI_GERUND_RE = re.compile(
    r";\s*(?:(?:it|this|that)\s+(?:also\s+)?|(?:as a result|in turn|consequently|therefore),\s+)[a-z]{3,}ing\b",
    flags=re.IGNORECASE,
)
_LET_TO_INFINITIVE_RE = re.compile(r"\b(?:let|lets|letting)\s+(?:[A-Za-z]+\s+){1,3}to\s+[a-z]+\b", flags=re.IGNORECASE)
_SINGULAR_DEM_PLURAL_VERB_RE = re.compile(
    r"(?:^|[.;!?]\s+)(?:This|That)\s+(?:allow|enable|lead|result|create|produce|reduce|improve|lower|make|help|require|provide|support|encourage|cause|bring|build|shape)\b"
)
_BAD_ENUM_RE = re.compile(r"\bin\s+(?:first|second|third|fourth),", flags=re.IGNORECASE)
_DOUBLE_SEMI_IN_SENT_RE = re.compile(r";[^.!?]+;")
_AUX_COMP_ADJ_BUG_RE = re.compile(
    r"\b(?:has|have|had)\s+(?:also\s+|already\s+|significantly\s+)?(?:higher|lower|better|worse)\s+[a-z]+\b",
    flags=re.IGNORECASE,
)
_CAP_AFTER_SEMI_TRANS_RE = re.compile(
    r";\s+(?:First|Second|Third|Fourth|However|Additionally|Furthermore|Moreover|Also|Therefore|Consequently|Ultimately|Overall|Still|Yet|Meanwhile|Besides)\b"
)
_LOWER_SENT_START_RE = re.compile(r"(?:^|[.!?]\s+)[a-z]")
_MORE_WELL_RE = re.compile(r"\b(?:more|most)\s+well\b", flags=re.IGNORECASE)
_TOO_GERUND_RE = re.compile(r",\s+too\s+[a-z]{3,}ing\b", flags=re.IGNORECASE)
_CAPABLE_TO_RE = re.compile(r"\bcapable\s+to\b", flags=re.IGNORECASE)
_BOTH_AUX_INV_RE = re.compile(r"\bboth\s+(?:do|does|did|can|could|will|would|should|is|are|was|were)\s+(?:they|it|we|he|she|you)\b", flags=re.IGNORECASE)
_A_BEFORE_VOWEL_RE = re.compile(
    r"\ba\s+(?!(?:u(?:se|nit|niq|nif|niv|sual|biquit|tilit|ran|tah)|eu|one|once|ouija)[a-z]*\b)[aeiou][a-z]{2,}\b",
    flags=re.IGNORECASE,
)
_AND_CONTRAST_ADV_RE = re.compile(r",\s+and\s+(?:nonetheless|nevertheless|however|conversely),", flags=re.IGNORECASE)


def _strip_quotes(text: str) -> str:
    return _QUOTE_PATTERN.sub(" ", text)


def compute_style_metrics(text: str) -> dict[str, float]:
    """Compute document-level word count, sentence count, sentence-length SD, and TTR."""
    words = _WORD_RE.findall(text)
    sent_lengths = [len(_WORD_RE.findall(s)) for s in _SENT_SPLIT_RE.split(text)]
    sent_lengths = [n for n in sent_lengths if n > 0]
    return {
        "word_count": float(len(words)),
        "sentence_count": float(len(sent_lengths)),
        "words_per_sentence": statistics.mean(sent_lengths) if sent_lengths else 0.0,
        "sent_len_sd": statistics.pstdev(sent_lengths) if len(sent_lengths) > 1 else 0.0,
        "ttr": len({w.casefold() for w in words}) / len(words) if words else 0.0,
    }


@dataclass(frozen=True)
class ToneProfile:
    word_count: int
    contraction_count: int
    contraction_rate: float
    slang_words: frozenset[str]
    formality: str  # "formal" | "neutral" | "casual"
    has_1st_singular: bool
    has_1st_plural: bool
    has_2nd_person: bool
    question_count: int
    exclamation_count: int


def extract_tone_profile(text: str) -> ToneProfile:
    """Extract register, contraction usage, POV person, and sentence mood outside quotes."""
    unquoted = _strip_quotes(text)
    unquoted_no_abbr = _LATIN_ABBREV_RE.sub(" ", unquoted)
    words = _WORD_RE.findall(unquoted_no_abbr)
    word_count = len(_WORD_RE.findall(text))
    lower_words = [w.lower() for w in words]
    word_set = set(lower_words)

    contractions = _CONTRACTION_RE.findall(unquoted)
    contraction_count = len(contractions)
    contraction_rate = contraction_count / max(len(words), 1)
    slang_found = frozenset(w for w in word_set if w in _SLANG_WORDS)

    if contraction_count == 0 and not slang_found:
        formality = "formal"
    elif contraction_count >= 2 or contraction_rate >= 0.015 or len(slang_found) >= 1:
        formality = "casual"
    else:
        formality = "neutral"

    # Require standalone pronoun "I" to be uppercase (never lowercase abbreviation artifacts)
    has_1st_sg = ("I" in words) or bool(word_set & (_FIRST_SINGULAR - {"i"}))
    has_1st_pl = bool(word_set & _FIRST_PLURAL)
    has_2nd = bool(word_set & _SECOND_PERSON)

    question_count = len(re.findall(r"\?(?=\s|$|[”’\"\'])", unquoted))
    exclamation_count = len(re.findall(r"!(?=\s|$|[”’\"\'])", unquoted))

    return ToneProfile(
        word_count=word_count,
        contraction_count=contraction_count,
        contraction_rate=contraction_rate,
        slang_words=slang_found,
        formality=formality,
        has_1st_singular=has_1st_sg,
        has_1st_plural=has_1st_pl,
        has_2nd_person=has_2nd,
        question_count=question_count,
        exclamation_count=exclamation_count,
    )


def audit_tone_lock(
    orig_text: str,
    cand_text: str,
    *,
    orig_profile: ToneProfile | None = None,
    length_ratio_min: float = 0.88,
    length_ratio_max: float = 1.12,
) -> list[str]:
    """Enforce zero drift in formality/contractions/slang, POV person, mood, and length."""
    orig_p = orig_profile or extract_tone_profile(orig_text)
    cand_p = extract_tone_profile(cand_text)
    violations: list[str] = []

    # 1. Contraction injection / casual stiffening
    if orig_p.contraction_count == 0 and cand_p.contraction_count > 0:
        violations.append(f"contraction_injected:{cand_p.contraction_count}")
    if orig_p.formality == "casual" and orig_p.contraction_count >= 2 and cand_p.contraction_count == 0:
        violations.append("casual_stiffened:contractions_removed")

    # 2. Slang injection
    added_slang = cand_p.slang_words - orig_p.slang_words
    if added_slang:
        violations.append(f"slang_injected:{','.join(sorted(added_slang))}")

    # 3. POV / pronoun-person lock
    if not orig_p.has_1st_singular and cand_p.has_1st_singular:
        violations.append("pov_drift:added_1st_singular")
    if orig_p.has_1st_singular and not cand_p.has_1st_singular:
        violations.append("pov_drift:lost_1st_singular")

    if not orig_p.has_1st_plural and cand_p.has_1st_plural:
        violations.append("pov_drift:added_1st_plural")
    if orig_p.has_1st_plural and not cand_p.has_1st_plural:
        violations.append("pov_drift:lost_1st_plural")

    if not orig_p.has_2nd_person and cand_p.has_2nd_person:
        violations.append("pov_drift:added_2nd_person")
    if orig_p.has_2nd_person and not cand_p.has_2nd_person:
        violations.append("pov_drift:lost_2nd_person")

    # 4. Sentence mood lock (? and !)
    if cand_p.question_count != orig_p.question_count:
        violations.append(f"mood_flip:questions({orig_p.question_count}->{cand_p.question_count})")
    if orig_p.exclamation_count == 0 and cand_p.exclamation_count > 0:
        violations.append(f"mood_flip:exclamation_added({cand_p.exclamation_count})")
    elif orig_p.exclamation_count > 0 and cand_p.exclamation_count == 0:
        violations.append("mood_flip:exclamation_removed")

    # 5. Word-count fidelity
    if orig_p.word_count >= 12:
        ratio = cand_p.word_count / max(orig_p.word_count, 1)
        if ratio < length_ratio_min or ratio > length_ratio_max:
            violations.append(f"length_drift:{ratio:.3f}")

    return violations


def _has_invisible_or_control(text: str) -> bool:
    for ch in text:
        if ch in "\n\r\t":
            continue
        cat = unicodedata.category(ch)
        if cat in {"Cc", "Cf"}:
            return True
    return False


def _non_latin_alpha_chars(text: str) -> set[str]:
    out: set[str] = set()
    for ch in text:
        if ch.isalpha() and "LATIN" not in unicodedata.name(ch, ""):
            out.add(ch)
    return out


def _count_verbless_fragments(doc) -> int:
    fragments = 0
    for sent in doc.sents:
        alpha_toks = [t for t in sent if t.is_alpha]
        if not alpha_toks:
            continue
        if len(alpha_toks) < 3:
            fragments += 1
            continue
        has_verb = any(
            (t.pos_ == "AUX")
            or (t.pos_ == "VERB" and t.tag_ not in {"VBG", "VBN"})
            or (t.tag_ in {"VB", "VBD", "VBP", "VBZ", "MD"})
            for t in sent
        )
        if not has_verb:
            fragments += 1
    return fragments


def audit_fluency(
    cand_text: str,
    nlp,
    orig_text: str | None = None,
    *,
    orig_frags: int | None = None,
) -> list[str]:
    """Detect formatting glitches, broken mid-sentence caps, duplicates, grammar glitches, and fragments."""
    violations: list[str] = []
    if not cand_text or not cand_text.strip():
        return ["empty_text"]

    if _has_invisible_or_control(cand_text):
        violations.append("invisible_or_control_char")

    orig_non_latin = _non_latin_alpha_chars(orig_text) if orig_text else set()
    cand_non_latin = _non_latin_alpha_chars(cand_text)
    if cand_non_latin - orig_non_latin:
        violations.append("unexpected_non_latin_char")

    if _SPACE_BEFORE_PUNCT_RE.search(cand_text):
        violations.append("space_before_punct")

    if _MISSING_SPACE_AFTER_PUNCT_RE.search(cand_text):
        violations.append("missing_space_after_punct")

    if _BAD_PUNCT_SEQ_RE.search(cand_text):
        violations.append("broken_punct_sequence")

    if _DANGLING_SEMI_GERUND_RE.search(cand_text):
        violations.append("dangling_semicolon_gerund")

    if _LET_TO_INFINITIVE_RE.search(cand_text):
        violations.append("ungrammatical_let_to")

    if _SINGULAR_DEM_PLURAL_VERB_RE.search(cand_text):
        violations.append("subject_verb_agreement")

    if _BAD_ENUM_RE.search(cand_text):
        violations.append("broken_enumeration")

    if _DOUBLE_SEMI_IN_SENT_RE.search(cand_text) and not (orig_text and _DOUBLE_SEMI_IN_SENT_RE.search(orig_text)):
        violations.append("double_semicolon_in_sentence")

    if _AUX_COMP_ADJ_BUG_RE.search(cand_text) and not (orig_text and _AUX_COMP_ADJ_BUG_RE.search(orig_text)):
        violations.append("aux_comparative_adj_error")

    if _CAP_AFTER_SEMI_TRANS_RE.search(cand_text):
        violations.append("cap_after_semicolon")

    if _LOWER_SENT_START_RE.search(cand_text) and not (orig_text and _LOWER_SENT_START_RE.search(orig_text)):
        violations.append("lowercase_sentence_start")

    if _MORE_WELL_RE.search(cand_text):
        violations.append("ungrammatical_more_well")

    if _TOO_GERUND_RE.search(cand_text):
        violations.append("ungrammatical_too_gerund")

    if _CAPABLE_TO_RE.search(cand_text):
        violations.append("ungrammatical_capable_to")

    if _BOTH_AUX_INV_RE.search(cand_text):
        violations.append("ungrammatical_both_inversion")

    if _A_BEFORE_VOWEL_RE.search(cand_text) and not (orig_text and _A_BEFORE_VOWEL_RE.search(orig_text)):
        violations.append("article_a_before_vowel")

    if _AND_CONTRAST_ADV_RE.search(cand_text):
        violations.append("clumsy_and_contrast_adverb")

    # Unbalanced or hallucinated quotes / parentheses
    if cand_text.count('"') % 2 != 0:
        violations.append("unbalanced_double_quotes")
    if cand_text.count("(") != cand_text.count(")"):
        violations.append("unbalanced_parentheses")
    if orig_text is not None:
        if cand_text.count('"') > orig_text.count('"'):
            violations.append("hallucinated_double_quotes")
        orig_sq = len(re.findall(r"(?:^|\s)'[^'\n]{1,40}'(?=\s|[,.;:!?]|$)", orig_text))
        cand_sq = len(re.findall(r"(?:^|\s)'[^'\n]{1,40}'(?=\s|[,.;:!?]|$)", cand_text))
        if cand_sq > orig_sq:
            violations.append("hallucinated_single_quotes")

    # Newly introduced immediate word/bigram duplications
    orig_dw = {m.group(0).lower() for m in _DOUBLE_WORD_RE.finditer(orig_text or "")}
    for m in _DOUBLE_WORD_RE.finditer(cand_text):
        if m.group(0).lower() not in orig_dw:
            violations.append(f"duplicated_word:{m.group(0)}")
            break

    orig_db = {m.group(0).lower() for m in _DOUBLE_BIGRAM_RE.finditer(orig_text or "")}
    for m in _DOUBLE_BIGRAM_RE.finditer(cand_text):
        if m.group(0).lower() not in orig_db:
            violations.append(f"duplicated_bigram:{m.group(0)}")
            break

    # Non-adjacent repeated 2-word content phrase within the same sentence (catches T5 loops like "through transpiration ... through transpiration")
    def _sent_repeated_bigrams(txt: str) -> set[str]:
        rep: set[str] = set()
        for s_chunk in _SENT_SPLIT_RE.split(txt):
            ws = [w.lower() for w in _WORD_RE.findall(s_chunk)]
            seen_bg: set[tuple[str, str]] = set()
            for j in range(len(ws) - 1):
                a, b = ws[j], ws[j + 1]
                if max(len(a), len(b)) < 5:
                    continue
                if a in {"of", "in", "to", "for", "and", "the", "a", "an", "that", "with"} and b in {"of", "in", "to", "for", "and", "the", "a", "an", "that", "with"}:
                    continue
                bg = (a, b)
                if bg in seen_bg:
                    rep.add(f"{a} {b}")
                seen_bg.add(bg)
        return rep

    orig_rep_bg = _sent_repeated_bigrams(orig_text or "")
    new_rep_bg = _sent_repeated_bigrams(cand_text) - orig_rep_bg
    if new_rep_bg:
        violations.append(f"repeated_sentence_phrase:{sorted(new_rep_bg)[0]}")

    # Broken mid-sentence capitalization (e.g. "flap And then") outside quotes
    unquoted = _strip_quotes(cand_text)
    cand_doc = nlp(unquoted)
    for sent in cand_doc.sents:
        prev_tok = None
        for idx, tok in enumerate(sent):
            if idx > 0 and tok.is_alpha and tok.text[0].isupper() and not tok.text.isupper():
                low = tok.text.lower()
                if low in _LOWERCASE_ONLY_MID_SENT:
                    if prev_tok is None or prev_tok.text not in {".", "!", "?", ":", '"', "'", "“", "‘"}:
                        violations.append(f"broken_mid_sentence_cap:{tok.text}")
                        break
            if not tok.is_space:
                prev_tok = tok

    # Reject dangling verbless fragments if original didn't have them
    if orig_frags is None:
        orig_frags = _count_verbless_fragments(nlp(_strip_quotes(orig_text))) if orig_text else 0
    cand_frags = _count_verbless_fragments(cand_doc)
    if cand_frags > orig_frags:
        violations.append(f"sentence_fragment:{cand_frags}>{orig_frags}")

    return violations


@dataclass
class FidelityVerdict:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    nli_fwd: float = 0.0
    nli_bwd: float = 0.0
    nli_min: float = 0.0
    nli_contra: float = 1.0
    bge_sim: float = 0.0
    ppl_orig: float = 0.0
    ppl_cand: float = 0.0
    ppl_ratio: float = 1.0
    hard_lock_violations: list[str] = field(default_factory=list)
    tone_violations: list[str] = field(default_factory=list)
    fluency_violations: list[str] = field(default_factory=list)


class StrictFidelityVerifier:
    """Hard-gate meaning, factual, tone/register, and fluency verifier."""

    def __init__(
        self,
        *,
        nlp,
        nli: "BidirectionalNLIScorer",
        embedder: "SemanticEmbeddingScorer",
        causal: "CausalPPLScorer",
        min_nli_entailment: float = 0.94,
        max_nli_contradiction: float = 0.02,
        min_bge_similarity: float = 0.93,
        ppl_ratio_min: float = 0.85,
        ppl_ratio_max: float = 1.45,
        human_ppl_min: float = 25.0,
        human_ppl_max: float = 60.0,
        length_ratio_min: float = 0.88,
        length_ratio_max: float = 1.12,
        custom_locked_terms: set[str] | None = None,
    ) -> None:
        self.nlp = nlp
        self.nli = nli
        self.embedder = embedder
        self.causal = causal
        self.min_nli_entailment = min_nli_entailment
        self.max_nli_contradiction = max_nli_contradiction
        self.min_bge_similarity = min_bge_similarity
        self.ppl_ratio_min = ppl_ratio_min
        self.ppl_ratio_max = ppl_ratio_max
        self.human_ppl_min = human_ppl_min
        self.human_ppl_max = human_ppl_max
        self.length_ratio_min = length_ratio_min
        self.length_ratio_max = length_ratio_max
        self.custom_locked_terms = set(custom_locked_terms or set())

    def _ppl_ok(self, orig_ppl: float, cand_ppl: float) -> bool:
        ratio = cand_ppl / max(orig_ppl, 1e-6)
        if self.ppl_ratio_min <= ratio <= self.ppl_ratio_max:
            return True
        # Allow smooth ascent from ultra-low-PPL AI prose (<25) into the natural human band [25, 60]
        lower_bound = min(self.human_ppl_min, orig_ppl * self.ppl_ratio_min)
        if lower_bound <= cand_ppl <= self.human_ppl_max:
            return True
        return False

    def verify_batch(
        self,
        orig: str,
        candidates: list[str],
        *,
        min_nli: float | None = None,
        min_bge: float | None = None,
        length_ratio_min: float | None = None,
        length_ratio_max: float | None = None,
        check_ppl: bool = True,
        orig_emb: torch.Tensor | None = None,
        orig_ppl: float | None = None,
        orig_tone: ToneProfile | None = None,
        orig_doc=None,
        orig_frags: int | None = None,
        custom_locked_terms: set[str] | None = None,
    ) -> list[FidelityVerdict]:
        """Batch-verify candidates against `orig`; cheap deterministic gates run first."""
        if not candidates:
            return []

        nli_thresh = self.min_nli_entailment if min_nli is None else min_nli
        bge_thresh = self.min_bge_similarity if min_bge is None else min_bge
        lr_min = self.length_ratio_min if length_ratio_min is None else length_ratio_min
        lr_max = self.length_ratio_max if length_ratio_max is None else length_ratio_max
        locked = self.custom_locked_terms | set(custom_locked_terms or set())
        tone_p = orig_tone or extract_tone_profile(orig)
        if orig_doc is None:
            orig_doc = self.nlp(orig)
        if orig_frags is None:
            orig_frags = _count_verbless_fragments(self.nlp(_strip_quotes(orig)))

        verdicts: list[FidelityVerdict] = [FidelityVerdict(passed=False) for _ in candidates]
        survivor_indices: list[int] = []

        # Stage 1: Deterministic Hard-Lock + Antonym + Domain-Term + Tone + Fluency
        for idx, cand in enumerate(candidates):
            hl_v = audit_hard_locks(
                orig,
                cand,
                self.nlp,
                check_domain_terms=True,
                check_antonyms=True,
                check_comparatives=True,
                custom_locked_terms=locked,
                orig_doc=orig_doc,
            )
            tone_v = audit_tone_lock(
                orig,
                cand,
                orig_profile=tone_p,
                length_ratio_min=lr_min,
                length_ratio_max=lr_max,
            )
            flu_v = audit_fluency(cand, self.nlp, orig_text=orig, orig_frags=orig_frags)
            reasons: list[str] = []
            if hl_v:
                reasons.extend(hl_v)
            if tone_v:
                reasons.extend(tone_v)
            if flu_v:
                reasons.extend(flu_v)

            verdicts[idx].hard_lock_violations = hl_v
            verdicts[idx].tone_violations = tone_v
            verdicts[idx].fluency_violations = flu_v
            verdicts[idx].reasons = reasons
            if not reasons:
                survivor_indices.append(idx)

        if not survivor_indices:
            return verdicts

        # Stage 2: Batched BGE Embedding Cosine Similarity
        if orig_emb is None:
            orig_emb = self.embedder.embed_sentence(orig)
        surv_texts = [candidates[i] for i in survivor_indices]
        bge_sims = self._batch_bge_sim(orig_emb, surv_texts)

        bge_survivors: list[int] = []
        for idx, sim in zip(survivor_indices, bge_sims):
            verdicts[idx].bge_sim = sim
            if sim < bge_thresh:
                verdicts[idx].reasons.append(f"bge_low:{sim:.4f}<{bge_thresh:.2f}")
            else:
                bge_survivors.append(idx)

        if not bge_survivors:
            return verdicts

        # Stage 3: Batched Bidirectional DeBERTa-v3-base NLI
        nli_texts = [candidates[i] for i in bge_survivors]
        nli_scores = self.nli.score_batch(orig, nli_texts)

        nli_survivors: list[int] = []
        for idx, (fe, be, mn, mc) in zip(bge_survivors, nli_scores):
            verdicts[idx].nli_fwd = fe
            verdicts[idx].nli_bwd = be
            verdicts[idx].nli_min = mn
            verdicts[idx].nli_contra = mc
            if mn < nli_thresh:
                verdicts[idx].reasons.append(f"nli_low:{mn:.4f}<{nli_thresh:.2f}")
            elif mc > self.max_nli_contradiction:
                verdicts[idx].reasons.append(f"nli_contra:{mc:.4f}>{self.max_nli_contradiction:.2f}")
            else:
                nli_survivors.append(idx)

        if not nli_survivors:
            return verdicts

        # Stage 4: Causal Perplexity Band (batched GPU evaluation)
        if check_ppl:
            base_ppl = orig_ppl if orig_ppl is not None else self.causal.evaluate(orig).perplexity
            surv_cands = [candidates[idx] for idx in nli_survivors]
            cand_ppls = self._batch_gpt2_ppl(surv_cands)
            for idx, c_ppl in zip(nli_survivors, cand_ppls):
                ratio = c_ppl / max(base_ppl, 1e-6)
                verdicts[idx].ppl_orig = base_ppl
                verdicts[idx].ppl_cand = c_ppl
                verdicts[idx].ppl_ratio = ratio
                if not self._ppl_ok(base_ppl, c_ppl):
                    verdicts[idx].reasons.append(f"ppl_out_of_band:{c_ppl:.1f}(ratio={ratio:.2f})")
                else:
                    verdicts[idx].passed = True
        else:
            for idx in nli_survivors:
                verdicts[idx].passed = True

        return verdicts

    @torch.inference_mode()
    def _batch_gpt2_ppl(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        tok = self.causal.tokenizer
        mod = self.causal.model
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.causal.device)
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        if ids.shape[1] < 2:
            return [1.0] * len(texts)
        logits = mod(input_ids=ids, attention_mask=mask).logits[:, :-1, :].float()
        labels = ids[:, 1:]
        lbl_mask = mask[:, 1:].float()
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lps = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        counts = lbl_mask.sum(dim=-1).clamp_min(1.0)
        mean_nlls = ((-tok_lps) * lbl_mask).sum(dim=-1) / counts
        return [math.exp(min(float(v), 20.0)) for v in mean_nlls.tolist()]

    @torch.inference_mode()
    def _batch_bge_sim(self, orig_emb: torch.Tensor, texts: list[str]) -> list[float]:
        encoded = self.embedder.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.embedder.device)
        hidden = self.embedder.model(**encoded).last_hidden_state
        embs = self.embedder._pool_sentence(hidden, encoded["attention_mask"])
        sims = torch.matmul(embs, orig_emb.to(embs.device)).tolist()
        return [float(s) for s in sims]

    def verify_paragraph(self, orig: str, cand: str, **kwargs) -> FidelityVerdict:
        return self.verify_batch(orig, [cand], **kwargs)[0]
