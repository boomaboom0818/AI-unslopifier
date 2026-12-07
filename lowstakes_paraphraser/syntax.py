"""Low-stakes syntactic, clause-level, and polarity-preserving discourse/phrase rewrites.

All proposed rewrites are purely candidate proposals that MUST pass the same
contextual embedding, bidirectional NLI (entailment + contradiction), and
causal perplexity-band gates as lexical substitutions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spacy.tokens import Span

from .locks import _PAREN_PATTERN, _QUOTE_PATTERN, _char_ranges, _in_ranges


@dataclass(frozen=True)
class SyntaxCandidate:
    kind: str  # "discourse" | "phrase" | "clause_reorder"
    original_span: str
    replacement_span: str
    rewritten_sentence: str


# Polarity-preserving sentence-initial discourse connector groups.
# Swaps stay strictly within the same logical relation class.
_DISCOURSE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("However", "Still", "Yet", "Nevertheless", "Nonetheless"),
    ("Moreover", "Beyond that", "Furthermore", "Additionally", "In addition"),
    ("Therefore", "As a result", "Consequently", "Accordingly"),
    ("For example", "For instance"),
    ("In contrast", "By contrast", "Conversely"),
    ("Similarly", "Likewise"),
)

# Low-stakes multi-word phrase equivalence groups (case-preserved at runtime).
# Kept strictly free of negations, quantifiers, numbers, and epistemic verbs.
_PHRASE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("in order to", "to"),
    ("due to the fact that", "because"),
    ("prior to", "before"),
    ("in spite of", "despite"),
    ("carry out", "conduct", "perform"),
    ("carried out", "conducted", "performed"),
    ("carrying out", "conducting", "performing"),
    ("make use of", "use", "utilize"),
    ("made use of", "used", "utilized"),
    ("take into account", "consider"),
    ("taking into account", "considering"),
    ("at the same time", "simultaneously"),
    ("in recent years", "recently"),
    ("a wide range of", "various", "diverse"),
    ("a variety of", "various", "diverse"),
    ("a large number of", "numerous"),
    ("on the other hand", "by contrast"),
    ("for this reason", "consequently"),
    ("such as", "including"),
    ("in addition to", "besides"),
    ("is able to", "can"),
    ("are able to", "can"),
    ("was able to", "could"),
    ("were able to", "could"),
    ("plays a crucial role in", "is central to", "strongly shapes"),
    ("plays a vital role in", "is key to", "strongly supports"),
    ("plays an essential role in", "is key to"),
    ("plays an important role in", "helps shape"),
    ("it is important to note that", "notably,"),
    ("by allowing", "by letting"),
    ("by enabling", "by letting"),
    ("results in", "produces", "causes"),
    ("result in", "produce", "cause"),
)

_FRONTED_CLAUSE_RE = re.compile(
    r"^(Although|Though|While|Because|When|After|Before)\s+([^,.;:!?]{10,120}),\s+([^.;:!?]{12,160})([.!?])$"
)

_TRAILING_CLAUSE_RE = re.compile(
    r"^([^,.;:!?]{12,160}?)(?:,)?\s+(although|though|while|because|when)\s+([^,.;:!?]{10,120})([.!?])$"
)

_CONTRASTIVE_SUBORDINATORS = frozenset({"although", "though", "while"})


def _match_initial_case(replacement: str, original: str) -> str:
    if original and original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement.lower()


def _safe_lowercase_start(clause: str, sent: "Span") -> str | None:
    """Lowercase the first character of `clause` unless it starts with a proper noun or 'I'."""
    if not clause:
        return None
    first_word = clause.split(None, 1)[0].strip('"\'([')
    if first_word in {"I", "I'm", "I've", "I'll", "I'd"}:
        return None
    # Keep acronyms / all-caps words
    if len(first_word) > 1 and first_word.isupper():
        return None
    # Check spaCy POS/NER for the sentence-initial token
    first_tok = sent[0]
    if first_tok.text == first_word and (first_tok.pos_ == "PROPN" or first_tok.ent_type_):
        return clause  # Keep proper noun capitalized
    return clause[0].lower() + clause[1:]


def _protected_ranges(sent_text: str) -> list[tuple[int, int]]:
    return _char_ranges(_QUOTE_PATTERN, sent_text) + _char_ranges(_PAREN_PATTERN, sent_text)


_PARTICIPIAL_SPLITS: tuple[tuple[str, str], ...] = (
    (", leading to ", "; this leads to "),
    (", resulting in ", "; this results in "),
    (", allowing ", "; this allows "),
    (", enabling ", "; this enables "),
    (", ensuring ", "; this ensures "),
    (", creating ", "; this creates "),
    (", highlighting ", "; this highlights "),
    (", underscoring ", "; this stresses "),
    (", fostering ", "; this builds "),
    (", promoting ", "; this supports "),
    (", thereby ", "; as a result, "),
    (", thus ", "; as a result, "),
    (", ultimately ", "; in the end, "),
    (", further ", "; it also "),
)

# 1. Signature AI buzzwords -> plain, natural human equivalents (outside quotes/parentheticals)
# Multi-word phrasal buzzwords (checked before single-word buzzwords so "delve into" -> "explore", not "explore into")
_AI_BUZZPHRASE_MAP: dict[str, tuple[str, ...]] = {
    "delve into": ("explore", "examine", "dig into", "look into"),
    "delves into": ("explores", "examines", "digs into", "looks into"),
    "delving into": ("exploring", "examining", "digging into", "looking into"),
    "delved into": ("explored", "examined", "dug into", "looked into"),
    "embark on": ("start", "begin"),
    "embarks on": ("starts", "begins"),
    "embarking on": ("starting", "beginning"),
    "embarked on": ("started", "began"),
    "a testament to": ("evidence of", "a sign of"),
    "rich tapestry of": ("wide mix of", "broad blend of"),
    "tapestry of": ("mix of", "blend of"),
}

_AI_BUZZPHRASE_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(_AI_BUZZPHRASE_MAP, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

_AI_BUZZWORD_MAP: dict[str, tuple[str, ...]] = {
    "delve": ("dig", "look"),
    "delves": ("digs", "looks"),
    "delving": ("digging", "looking"),
    "delved": ("dug", "looked"),
    "tapestry": ("mix", "blend", "fabric"),
    "unlock": ("open up", "reveal", "release"),
    "unlocks": ("opens up", "reveals", "releases"),
    "unlocking": ("opening up", "revealing", "releasing"),
    "unlocked": ("opened up", "revealed", "released"),
    "foster": ("build", "encourage", "support"),
    "fosters": ("builds", "encourages", "supports"),
    "fostering": ("building", "encouraging", "supporting"),
    "fostered": ("built", "encouraged", "supported"),
    "leverage": ("use", "draw on", "apply"),
    "leverages": ("uses", "draws on", "applies"),
    "leveraging": ("using", "drawing on", "applying"),
    "leveraged": ("used", "drew on", "applied"),
    "utilize": ("use", "apply"),
    "utilizes": ("uses", "applies"),
    "utilizing": ("using", "applying"),
    "utilized": ("used", "applied"),
    "underscore": ("highlight", "stress", "point to"),
    "underscores": ("highlights", "stresses", "points to"),
    "underscoring": ("highlighting", "stressing", "pointing to"),
    "underscored": ("highlighted", "stressed", "pointed to"),
    "pivotal": ("key", "central", "major"),
    "seamless": ("smooth", "steady"),
    "seamlessly": ("smoothly", "cleanly"),
    "crucial": ("key", "vital", "major"),
    "paramount": ("chief", "primary", "top"),
    "realm": ("field", "area", "domain"),
    "multifaceted": ("complex", "varied"),
    "intricate": ("complex", "detailed"),
    "comprehensive": ("thorough", "broad", "full"),
    "robust": ("strong", "solid", "sturdy"),
    "bolster": ("boost", "strengthen", "back"),
    "bolsters": ("boosts", "strengthens", "backs"),
    "bolstering": ("boosting", "strengthening", "backing"),
    "bolstered": ("boosted", "strengthened", "backed"),
    "facilitate": ("help", "ease", "support"),
    "facilitates": ("helps", "eases", "supports"),
    "facilitating": ("helping", "easing", "supporting"),
    "facilitated": ("helped", "eased", "supported"),
    "mitigate": ("reduce", "ease", "curb"),
    "mitigates": ("reduces", "eases", "curbs"),
    "mitigating": ("reducing", "easing", "curbing"),
    "mitigated": ("reduced", "eased", "curbed"),
    "enhance": ("improve", "boost", "strengthen"),
    "enhances": ("improves", "boosts", "strengthens"),
    "enhancing": ("improving", "boosting", "strengthening"),
    "enhanced": ("improved", "boosted", "strengthened"),
    "navigate": ("handle", "manage", "work through"),
    "navigates": ("handles", "manages", "works through"),
    "navigating": ("handling", "managing", "working through"),
    "navigated": ("handled", "managed", "worked through"),
    "myriad": ("many", "numerous"),
    "plethora": ("wealth", "large mix"),
    "nuanced": ("subtle", "detailed"),
    "holistic": ("broad", "whole-system"),
    "ever-evolving": ("changing", "shifting"),
    "game-changer": ("major shift", "turning point"),
    "testament": ("sign", "evidence"),
    "beacon": ("model", "guide"),
    "embark": ("start", "begin"),
    "embarks": ("starts", "begins"),
    "embarking": ("starting", "beginning"),
    "embarked": ("started", "began"),
    "catalyze": ("spark", "trigger", "drive"),
    "catalyzes": ("sparks", "triggers", "drives"),
    "catalyzing": ("sparking", "triggering", "driving"),
    "catalyzed": ("sparked", "triggered", "driven"),
    "synergy": ("cooperation", "combined effect"),
}

_AI_BUZZWORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(_AI_BUZZWORD_MAP, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

# 2. Cautious disclaimers & overly tidy sentence-initial AI transitions
_HEDGING_PREFIXES: tuple[str, ...] = (
    "It is worth noting that ",
    "It's worth noting that ",
    "It is important to note that ",
    "It's important to note that ",
    "It should be noted that ",
    "It is essential to recognize that ",
    "It is crucial to understand that ",
    "Notably, ",
    "Importantly, ",
    "Significantly, ",
    "Additionally, ",
    "Furthermore, ",
    "Moreover, ",
    "Ultimately, ",
    "Overall, ",
    "In conclusion, ",
    "In summary, ",
)

# 3. Em dash patterns (paired parenthetical dashes and single pivot dash)
_PAIRED_EM_DASH_RE = re.compile(r"\s*(?:—|--|\s–\s)\s*([^—–\n]{3,160}?)\s*(?:—|--|\s–\s)\s*")
_SINGLE_EM_DASH_RE = re.compile(r"\s*(?:—|--|\s–\s)\s*")

# 4. Contrast formulas ("not just X, but (also) Y" / "not only X, but also Y" / "not merely X, but Y")
_CONTRAST_FORMULA_RE = re.compile(
    r"\bnot\s+(?:only|just|merely)\s+([^,.;:!?]{2,80}?),?\s+but\s+(?:also\s+)?([^.;:!?]{2,80}?)(?=[.,;:!?]|$)",
    flags=re.IGNORECASE,
)

# 5. Formulaic triads ("A, B, and C" where each item is 1-3 simple words)
_TRIAD_RE = re.compile(
    r"\b([A-Za-z][A-Za-z\-']*(?:\s+[A-Za-z][A-Za-z\-']*){0,2}),\s+"
    r"([A-Za-z][A-Za-z\-']*(?:\s+[A-Za-z][A-Za-z\-']*){0,2}),\s+and\s+"
    r"([A-Za-z][A-Za-z\-']*(?:\s+[A-Za-z][A-Za-z\-']*){0,2})\b"
)


def _propose_ai_tell_candidates(
    text: str,
    protected: list[tuple[int, int]],
    seen_sents: set[str],
) -> list[SyntaxCandidate]:
    """Generate targeted rewrites for AI buzzwords, hedging, em dashes, contrast formulas, and triads."""
    cands: list[SyntaxCandidate] = []

    def _add(kind: str, orig_span: str, repl_span: str, rewritten: str) -> None:
        rewritten = " ".join(rewritten.split())
        if rewritten and rewritten not in seen_sents:
            seen_sents.add(rewritten)
            cands.append(
                SyntaxCandidate(
                    kind=kind,
                    original_span=orig_span,
                    replacement_span=repl_span,
                    rewritten_sentence=rewritten,
                )
            )

    # A. Cautious disclaimers & overly tidy sentence-initial transitions
    for prefix in _HEDGING_PREFIXES:
        if text.startswith(prefix) and len(text) > len(prefix) + 8:
            rest = text[len(prefix) :].lstrip()
            if rest:
                cap_rest = rest[0].upper() + rest[1:]
                _add("hedging", prefix.strip(), "(removed)", cap_rest)
                if prefix in {"Additionally, ", "Furthermore, ", "Moreover, "}:
                    _add("hedging", prefix.strip(), "Also,", f"Also, {rest}")
                elif prefix in {"Ultimately, ", "Overall, ", "In conclusion, ", "In summary, "}:
                    _add("hedging", prefix.strip(), "In the end,", f"In the end, {rest}")
            break

    # B. Em dash overload (paired parenthetical dashes first, then single pivot dash)
    m_pair = _PAIRED_EM_DASH_RE.search(text)
    if m_pair and not (protected and _in_ranges(m_pair.start(), m_pair.end(), protected)):
        inner = m_pair.group(1).strip()
        before = text[: m_pair.start()].rstrip()
        after = text[m_pair.end() :].lstrip()
        if before and after:
            if "," in inner:
                _add("em_dash", f"—{inner}—", f"({inner})", f"{before} ({inner}) {after}")
            _add("em_dash", f"—{inner}—", f", {inner},", f"{before}, {inner}, {after}")
            if "," not in inner:
                _add("em_dash", f"—{inner}—", f"({inner})", f"{before} ({inner}) {after}")
    else:
        m_single = _SINGLE_EM_DASH_RE.search(text)
        if m_single and not (protected and _in_ranges(m_single.start(), m_single.end(), protected)):
            before = text[: m_single.start()].rstrip()
            after = text[m_single.end() :].lstrip()
            if before and after:
                for sep in (", ", "; ", ": "):
                    _add("em_dash", m_single.group(0).strip(), sep.strip(), f"{before}{sep}{after}")

    # C. Contrast formulas ("not just X, but Y" / "not only X, but also Y")
    m_con = _CONTRAST_FORMULA_RE.search(text)
    if m_con and not (protected and _in_ranges(m_con.start(), m_con.end(), protected)):
        x_span = m_con.group(1).strip()
        y_span = m_con.group(2).strip()
        orig_slice = text[m_con.start() : m_con.end()]
        for repl in (
            f"both {x_span} and {y_span}",
            f"{x_span} as well as {y_span}",
            f"{x_span}, and also {y_span}",
        ):
            repl_cased = _match_initial_case(repl, orig_slice)
            _add("contrast_formula", orig_slice, repl_cased, text[: m_con.start()] + repl_cased + text[m_con.end() :])

    # D. Formulaic triads ("A, B, and C") -> break mechanical 3-item symmetry without dropping items
    m_tri = _TRIAD_RE.search(text)
    if m_tri and not (protected and _in_ranges(m_tri.start(), m_tri.end(), protected)):
        a, b, c = m_tri.group(1), m_tri.group(2), m_tri.group(3)
        orig_slice = m_tri.group(0)
        # Skip if any item starts with a capital letter (likely proper nouns / titles) unless sentence start
        if not (a[0].isupper() and m_tri.start() > 0) and not b[0].isupper() and not c[0].isupper():
            for repl in (
                f"{a} and {b}, along with {c}",
                f"{a} and {b} as well as {c}",
            ):
                _add("triad", orig_slice, repl, text[: m_tri.start()] + repl + text[m_tri.end() :])

    # E. Signature AI buzzphrases & buzzwords -> plain human equivalents
    for m_bp in _AI_BUZZPHRASE_RE.finditer(text):
        start, end = m_bp.start(), m_bp.end()
        if protected and _in_ranges(start, end, protected):
            continue
        orig_phrase = m_bp.group(1)
        for dst in _AI_BUZZPHRASE_MAP[orig_phrase.lower()]:
            repl = _match_initial_case(dst, orig_phrase)
            _add("ai_buzzword", orig_phrase, repl, text[:start] + repl + text[end:])

    for m_bw in _AI_BUZZWORD_RE.finditer(text):
        start, end = m_bw.start(), m_bw.end()
        if protected and _in_ranges(start, end, protected):
            continue
        orig_word = m_bw.group(1)
        for dst in _AI_BUZZWORD_MAP[orig_word.lower()]:
            repl = _match_initial_case(dst, orig_word)
            _add("ai_buzzword", orig_word, repl, text[:start] + repl + text[end:])

    return cands


def propose_syntax_candidates(sent: "Span") -> list[SyntaxCandidate]:
    """Generate low-stakes discourse, phrase, clause-order, and anti-AI-tell candidates for `sent`."""
    text = sent.text
    protected = _protected_ranges(text)
    candidates: list[SyntaxCandidate] = []
    seen_sents: set[str] = {text}

    # 0. Targeted anti-AI-tell rewrites (buzzwords, hedging, em dashes, contrast formulas, triads)
    candidates.extend(_propose_ai_tell_candidates(text, protected, seen_sents))

    # 1. Sentence-initial polarity-preserving discourse connectors
    for group in _DISCOURSE_GROUPS:
        for src in group:
            prefix = f"{src},"
            if text.startswith(prefix):
                for dst in group:
                    if dst == src:
                        continue
                    rewritten = f"{dst}," + text[len(prefix) :]
                    if rewritten not in seen_sents:
                        seen_sents.add(rewritten)
                        candidates.append(
                            SyntaxCandidate(
                                kind="discourse",
                                original_span=src,
                                replacement_span=dst,
                                rewritten_sentence=rewritten,
                            )
                        )
                break

    # 2. Low-stakes multi-word phrase equivalences (skip quotes & parentheticals)
    for group in _PHRASE_GROUPS:
        for src in group:
            # Avoid replacing bare single-word "to" / "can" / "use" / "before" / "because"
            # with longer phrases unless explicitly multi-word -> multi-word/single-word.
            if " " not in src:
                continue
            pattern = re.compile(rf"\b{re.escape(src)}\b", flags=re.IGNORECASE)
            match = pattern.search(text)
            if not match:
                continue
            start, end = match.start(), match.end()
            if protected and _in_ranges(start, end, protected):
                continue
            orig_slice = text[start:end]
            for dst in group:
                if dst.lower() == src.lower():
                    continue
                repl = _match_initial_case(dst, orig_slice)
                rewritten = text[:start] + repl + text[end:]
                if rewritten not in seen_sents:
                    seen_sents.add(rewritten)
                    candidates.append(
                        SyntaxCandidate(
                            kind="phrase",
                            original_span=orig_slice,
                            replacement_span=repl,
                            rewritten_sentence=rewritten,
                        )
                    )

    # 3. Low-stakes subordinate clause reordering (only when no quotes/parentheticals)
    if not protected:
        m_front = _FRONTED_CLAUSE_RE.match(text)
        if m_front:
            conj, sub_clause, main_clause, punct = m_front.groups()
            conj_low = conj.lower()
            main_cap = main_clause[0].upper() + main_clause[1:]
            sep = ", " if conj_low in _CONTRASTIVE_SUBORDINATORS else " "
            rewritten = f"{main_cap}{sep}{conj_low} {sub_clause}{punct}"
            if rewritten not in seen_sents:
                seen_sents.add(rewritten)
                candidates.append(
                    SyntaxCandidate(
                        kind="clause_reorder",
                        original_span=f"{conj} {sub_clause}, ...",
                        replacement_span=f"...{sep}{conj_low} {sub_clause}",
                        rewritten_sentence=rewritten,
                    )
                )
        else:
            m_trail = _TRAILING_CLAUSE_RE.match(text)
            if m_trail:
                main_clause, conj, sub_clause, punct = m_trail.groups()
                main_low = _safe_lowercase_start(main_clause, sent)
                if main_low is not None:
                    conj_cap = conj[0].upper() + conj[1:]
                    rewritten = f"{conj_cap} {sub_clause}, {main_low}{punct}"
                    if rewritten not in seen_sents:
                        seen_sents.add(rewritten)
                        candidates.append(
                            SyntaxCandidate(
                                kind="clause_reorder",
                                original_span=f"... {conj} {sub_clause}",
                                replacement_span=f"{conj_cap} {sub_clause}, ...",
                                rewritten_sentence=rewritten,
                            )
                        )

    # 4. Break long LLM comma-participial tails with crisp semicolon clauses (preserves 1-sentence alignment)
    if len(text.split()) >= 18:
        for src_pat, dst_pat in _PARTICIPIAL_SPLITS:
            pos = text.find(src_pat)
            if pos != -1 and not (protected and _in_ranges(pos, pos + len(src_pat), protected)):
                rewritten = text[:pos] + dst_pat + text[pos + len(src_pat) :]
                if rewritten not in seen_sents:
                    seen_sents.add(rewritten)
                    candidates.append(
                        SyntaxCandidate(
                            kind="cadence_split",
                            original_span=src_pat.strip(),
                            replacement_span=dst_pat.strip(),
                            rewritten_sentence=rewritten,
                        )
                    )

    return candidates


_NEURAL_FEW_SHOT: tuple[tuple[str, str], ...] = (
    (
        'Keep unchanged: "not", "prove", "15", "(Patel et al., 2024)".\n'
        "Sentence: The randomized clinical trial did not prove that the new treatment reduced mortality by 15 percent (Patel et al., 2024).",
        "A 15 percent drop in mortality from the new therapy was not something the randomized clinical trial managed to prove (Patel et al., 2024).",
    ),
)


def bigram_jaccard(a: str, b: str) -> float:
    return ngram_jaccard(a, b, n=2)


def ngram_jaccard(a: str, b: str, n: int = 2) -> float:
    ta = a.lower().split()
    tb = b.lower().split()
    if len(ta) < n or len(tb) < n:
        return 1.0 if ta == tb else 0.0
    na = {tuple(ta[i : i + n]) for i in range(len(ta) - n + 1)}
    nb = {tuple(tb[i : i + n]) for i in range(len(tb) - n + 1)}
    if not na and not nb:
        return 1.0
    return len(na & nb) / max(len(na | nb), 1)


def extract_locked_spans_for_prompt(sent: str, nlp) -> list[str]:
    """Extract all hard-locked spans and critical words to preserve in neural rewrites."""
    from .locks import CRITICAL_LOCKED_WORDS, _NUM_PATTERN, _STRICT_LOCKED_ENT_LABELS

    keep: list[str] = []
    for pat in (_QUOTE_PATTERN, _PAREN_PATTERN, _NUM_PATTERN):
        for m in pat.finditer(sent):
            keep.append(m.group(0))
    doc = nlp(sent)
    for ent in doc.ents:
        if ent.label_ in _STRICT_LOCKED_ENT_LABELS and len(ent.text.strip()) >= 2:
            keep.append(ent.text)
    for tok in doc:
        if tok.text.lower() in CRITICAL_LOCKED_WORDS:
            keep.append(tok.text)

    seen: set[str] = set()
    out: list[str] = []
    for k in keep:
        kl = k.lower()
        if kl not in seen:
            seen.add(kl)
            out.append(k)
    return out


class NeuralSyntaxRewriter:
    """Generates non-RLHF human-register clause/sentence rewrites via MarianMT back-translation or Seq2Seq."""

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        fallback_model_id: str | None = "Vamsi/T5_Paraphrase_Paws",
    ) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from .scorers import resolve_dtype

        self._torch = torch
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = resolve_dtype(self.device)
        self._bt_pairs: list[tuple[str, AutoTokenizer, AutoModelForSeq2SeqLM, AutoTokenizer, AutoModelForSeq2SeqLM]] = []
        self._seq2seq_models: list[tuple[str, str, AutoTokenizer, AutoModelForSeq2SeqLM]] = []
        self.tokenizer = None
        self.model = None
        self._fallback_tok = None
        self._fallback_mod = None
        self._fallback_model_id = fallback_model_id if model_id.startswith("marian_bt:") else None

        if model_id in ("human_first", "hybrid_human"):
            # Primary: 100% human-trained seq2seq paraphrasers (BART-paraphrase + PAWS-T5) for natural human voice
            # Fallback: 3-pivot MarianMT (de, fr, es) invoked only if surviving 4-gram overlap remains high
            for tag, pref, mid in (
                ("bart", "", "eugenesiow/bart-paraphrase"),
                ("paws", "paraphrase: ", "Vamsi/T5_Paraphrase_Paws"),
            ):
                tok = AutoTokenizer.from_pretrained(mid)
                mod = AutoModelForSeq2SeqLM.from_pretrained(mid, dtype=self.dtype).to(self.device)
                mod.eval()
                self._seq2seq_models.append((tag, pref, tok, mod))
            langs = ("de", "fr", "es")
            for lang in langs:
                fwd_id = f"Helsinki-NLP/opus-mt-en-{lang}"
                bwd_id = f"Helsinki-NLP/opus-mt-{lang}-en"
                ft = AutoTokenizer.from_pretrained(fwd_id)
                fm = AutoModelForSeq2SeqLM.from_pretrained(fwd_id, dtype=self.dtype).to(self.device)
                fm.eval()
                bt = AutoTokenizer.from_pretrained(bwd_id)
                bm = AutoModelForSeq2SeqLM.from_pretrained(bwd_id, dtype=self.dtype).to(self.device)
                bm.eval()
                self._bt_pairs.append((lang, ft, fm, bt, bm))
        elif model_id.startswith("marian_bt:"):
            langs = [l.strip() for l in model_id.split(":", 1)[1].split(",") if l.strip()]
            for lang in langs:
                fwd_id = f"Helsinki-NLP/opus-mt-en-{lang}"
                bwd_id = f"Helsinki-NLP/opus-mt-{lang}-en"
                ft = AutoTokenizer.from_pretrained(fwd_id)
                fm = AutoModelForSeq2SeqLM.from_pretrained(fwd_id, dtype=self.dtype).to(self.device)
                fm.eval()
                bt = AutoTokenizer.from_pretrained(bwd_id)
                bm = AutoModelForSeq2SeqLM.from_pretrained(bwd_id, dtype=self.dtype).to(self.device)
                bm.eval()
                self._bt_pairs.append((lang, ft, fm, bt, bm))
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=self.dtype).to(self.device)
            self.model.eval()

    def propose_fallback(
        self,
        sentence: str,
        num_candidates: int = 5,
        seed: int = 42,
    ) -> list[SyntaxCandidate]:
        """Lazy PAWS-T5 fallback invoked only when MarianMT pivots yield 0 valid candidates."""
        if not self._fallback_model_id or len(sentence.split()) < 6:
            return []
        if self._fallback_mod is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._fallback_tok = AutoTokenizer.from_pretrained(self._fallback_model_id)
            self._fallback_mod = AutoModelForSeq2SeqLM.from_pretrained(self._fallback_model_id).to(self.device)
            self._fallback_mod.eval()

        torch = self._torch
        orig_end_punct = sentence.rstrip()[-1] if sentence.rstrip() and sentence.rstrip()[-1] in ".!?" else ""
        enc = self._fallback_tok(
            f"paraphrase: {sentence} </s>",
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)
        torch.manual_seed(seed)
        with torch.inference_mode():
            outs = self._fallback_mod.generate(
                **enc,
                max_new_tokens=min(140, max(36, int(enc["input_ids"].shape[1] * 1.4))),
                do_sample=True,
                temperature=0.95,
                top_p=0.92,
                repetition_penalty=1.15,
                num_return_sequences=num_candidates,
            )
        candidates: list[SyntaxCandidate] = []
        seen: set[str] = {sentence.strip()}
        for out_ids in outs:
            cand = self._clean_candidate(self._fallback_tok.decode(out_ids, skip_special_tokens=True), orig_end_punct)
            if not cand or cand in seen:
                continue
            len_ratio = len(cand) / max(len(sentence), 1)
            if not (0.65 <= len_ratio <= 1.35):
                continue
            seen.add(cand)
            candidates.append(
                SyntaxCandidate(
                    kind="neural_clause",
                    original_span=sentence[:40] + ("..." if len(sentence) > 40 else ""),
                    replacement_span=cand[:40] + ("..." if len(cand) > 40 else ""),
                    rewritten_sentence=cand,
                )
            )
        return candidates

    @staticmethod
    def _clean_candidate(raw: str, orig_end_punct: str) -> str:
        cand = " ".join(raw.split()).strip('"').strip()
        cand = re.sub(r"\s+([.,;:!?])", r"\1", cand)
        cand = re.sub(r"\(\s+", "(", cand)
        cand = re.sub(r"\s+\)", ")", cand)
        if cand and orig_end_punct and cand[-1] not in ".!?":
            cand = cand + orig_end_punct
        return cand

    def propose(
        self,
        sentence: str,
        must_keep: list[str] | None = None,
        num_candidates: int = 2,
        seed: int = 42,
        stage: str = "all",  # "bt" (MarianMT pivots) | "human_seq2seq" (BART+PAWS) | "all"
    ) -> list[SyntaxCandidate]:
        if len(sentence.split()) < 6:
            return []

        torch = self._torch
        orig_end_punct = sentence.rstrip()[-1] if sentence.rstrip() and sentence.rstrip()[-1] in ".!?" else ""
        candidates: list[SyntaxCandidate] = []
        seen: set[str] = {sentence.strip()}

        if self._seq2seq_models or self._bt_pairs:
            run_seq2seq = stage in ("all", "human_seq2seq", "bart", "paws")
            run_bt = stage in ("all", "bt")
            if run_seq2seq:
                for s_idx, (tag, pref, tok, mod) in enumerate(self._seq2seq_models):
                    if stage in ("bart", "paws") and tag != stage:
                        continue
                    suffix = " </s>" if pref else ""
                    enc = tok(
                        f"{pref}{sentence}{suffix}",
                        return_tensors="pt",
                        truncation=True,
                        max_length=256,
                    ).to(self.device)
                    torch.manual_seed(seed + s_idx * 31)
                    with torch.inference_mode():
                        outs = mod.generate(
                            **enc,
                            max_new_tokens=min(140, max(36, int(enc["input_ids"].shape[1] * 1.4))),
                            num_beams=1,
                            do_sample=True,
                            temperature=1.10,
                            top_k=50,
                            top_p=0.92,
                            num_return_sequences=num_candidates,
                        )
                    for out_ids in outs:
                        cand = self._clean_candidate(tok.decode(out_ids, skip_special_tokens=True), orig_end_punct)
                        if not cand or cand in seen:
                            continue
                        len_ratio = len(cand) / max(len(sentence), 1)
                        if not (0.65 <= len_ratio <= 1.35):
                            continue
                        seen.add(cand)
                        candidates.append(
                            SyntaxCandidate(
                                kind=f"neural_{tag}",
                                original_span=sentence[:40] + ("..." if len(sentence) > 40 else ""),
                                replacement_span=cand[:40] + ("..." if len(cand) > 40 else ""),
                                rewritten_sentence=cand,
                            )
                        )

            if run_bt:
                for p_idx, (lang, ft, fm, bt, bm) in enumerate(self._bt_pairs):
                    with torch.inference_mode():
                        enc = ft([sentence], return_tensors="pt", truncation=True, max_length=256).to(self.device)
                        mid_ids = fm.generate(**enc, max_length=200, num_beams=2)
                        mid_txt = ft.decode(mid_ids[0], skip_special_tokens=True)

                        enc2 = bt([mid_txt], return_tensors="pt", truncation=True, max_length=256).to(self.device)
                        torch.manual_seed(seed + p_idx * 17)
                        outs = bm.generate(
                            **enc2,
                            max_length=200,
                            do_sample=True,
                            temperature=0.90,
                            top_p=0.92,
                            num_return_sequences=num_candidates,
                        )
                    for out_ids in outs:
                        cand = self._clean_candidate(bt.decode(out_ids, skip_special_tokens=True), orig_end_punct)
                        if not cand or cand in seen:
                            continue
                        len_ratio = len(cand) / max(len(sentence), 1)
                        if not (0.65 <= len_ratio <= 1.35):
                            continue
                        seen.add(cand)
                        candidates.append(
                            SyntaxCandidate(
                                kind=f"bt_{lang}",
                                original_span=sentence[:40] + ("..." if len(sentence) > 40 else ""),
                                replacement_span=cand[:40] + ("..." if len(cand) > 40 else ""),
                                rewritten_sentence=cand,
                            )
                        )
            return candidates

        enc = self.tokenizer(
            f"paraphrase: {sentence} </s>",
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)

        torch.manual_seed(seed)
        with torch.inference_mode():
            outs = self.model.generate(
                **enc,
                max_new_tokens=min(140, max(36, int(enc["input_ids"].shape[1] * 1.4))),
                do_sample=True,
                temperature=0.95,
                top_p=0.92,
                repetition_penalty=1.15,
                num_return_sequences=num_candidates,
            )

        for out_ids in outs:
            cand = self._clean_candidate(self.tokenizer.decode(out_ids, skip_special_tokens=True), orig_end_punct)
            if not cand or cand in seen:
                continue
            len_ratio = len(cand) / max(len(sentence), 1)
            if not (0.65 <= len_ratio <= 1.35):
                continue
            seen.add(cand)
            candidates.append(
                SyntaxCandidate(
                    kind="neural_clause",
                    original_span=sentence[:40] + ("..." if len(sentence) > 40 else ""),
                    replacement_span=cand[:40] + ("..." if len(cand) > 40 else ""),
                    rewritten_sentence=cand,
                )
            )
        return candidates
