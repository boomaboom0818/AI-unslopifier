"""Sequential entropy-guided low-stakes paraphraser with syntactic variation and diagnostics."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

import spacy

from .config import ParaphraserConfig
from .locks import audit_hard_locks, compute_document_topic_nouns, evaluate_sentence_locks
from .scorers import (
    BidirectionalNLIScorer,
    CausalEval,
    CausalPPLScorer,
    MLMCandidate,
    MLMCandidateScorer,
    SemanticEmbeddingScorer,
)
from .syntax import (
    NeuralSyntaxRewriter,
    SyntaxCandidate,
    bigram_jaccard,
    extract_locked_spans_for_prompt,
    ngram_jaccard,
    propose_syntax_candidates,
)


_PARAGRAPH_BREAK = re.compile(r"(?:\r\n|\r(?!\n)|\n)[^\S\r\n]*[\r\n]")


def _sentence_content_spans(doc: spacy.tokens.Doc) -> Iterator[spacy.tokens.Span]:
    """Keep whitespace at sentence edges and paragraph breaks outside rewrite spans."""
    for sent in doc.sents:
        start = None
        end = sent.start
        for token in sent:
            if not token.is_space:
                if start is None:
                    start = token.i
                end = token.i + 1
            elif start is not None and _PARAGRAPH_BREAK.search(token.text):
                yield doc[start:end]
                start = None
        if start is not None:
            yield doc[start:end]


@dataclass
class CandidateEval:
    word: str
    mlm_prob: float
    mlm_log_prob_diff: float
    emb_sim: float | None = None
    span_sim: float | None = None
    nli_fwd: float | None = None
    nli_bwd: float | None = None
    nli_min: float | None = None
    nli_contra: float | None = None
    ppl_ratio: float | None = None
    downstream_ripple: float | None = None
    accepted: bool = False
    reject_reason: str = ""


@dataclass
class TokenDecision:
    sentence_idx: int
    token_idx: int
    original_word: str
    status: str  # LOCKED | SKIPPED_SPACING | SKIPPED_BUDGET | NO_VALID_CANDIDATES | EDITED
    replacement: str | None = None
    reason: str = ""
    entropy: float | None = None
    candidates: list[CandidateEval] = field(default_factory=list)


@dataclass
class SyntaxDecision:
    sentence_idx: int
    kind: str  # discourse | phrase | clause_reorder
    original_span: str
    replacement_span: str
    emb_sim: float | None
    nli_min: float
    nli_contra: float
    ppl_ratio: float


@dataclass
class ParaphraseResult:
    original_text: str
    paraphrased_text: str
    decisions: list[TokenDecision]
    num_alpha_words: int
    num_locked: int
    num_edited: int
    edit_rate: float
    mean_edit_nli: float | None
    orig_ppl: float
    paraphrased_ppl: float
    ppl_ratio: float
    mean_edit_emb_sim: float | None = None
    num_eligible_words: int = 0
    eligible_edit_rate: float = 0.0
    num_syntax_edits: int = 0
    mean_edit_ripple: float | None = None
    syntax_decisions: list[SyntaxDecision] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class LowStakesParaphraser:
    """Identifies truly low-stakes words/clauses and resamples them under strict meaning & PPL bounds."""

    def __init__(self, config: ParaphraserConfig | None = None) -> None:
        self.config = config or ParaphraserConfig()
        self.nlp = spacy.load(self.config.spacy_model)
        self.mlm = MLMCandidateScorer(self.config)
        self.embedder = (
            SemanticEmbeddingScorer(self.config)
            if self.config.embedding_model
            and (self.config.min_emb_similarity > 0.0 or self.config.min_span_similarity > 0.0)
            else None
        )
        self.nli = BidirectionalNLIScorer(self.config)
        self.causal = CausalPPLScorer(self.config)
        self.neural_syntax = (
            NeuralSyntaxRewriter(self.config.neural_syntax_model, device=str(self.causal.device))
            if self.config.enable_syntax_variation and self.config.neural_syntax_model
            else None
        )

    def _matches_pos_and_morph(
        self,
        orig_tok,
        cand_sent: str,
        cur_start: int,
        cand_word: str,
    ) -> tuple[bool, str]:
        """Verify candidate preserves coarse POS and noun/verb inflectional tag in context."""
        cand_doc = self.nlp(cand_sent)
        cand_end = cur_start + len(cand_word)
        matched = [
            t for t in cand_doc if t.idx == cur_start and (t.idx + len(t.text)) == cand_end
        ]
        if not matched:
            return False, "tokenization_mismatch"
        ctok = matched[0]
        if ctok.pos_ != orig_tok.pos_:
            return False, f"pos_mismatch({orig_tok.pos_}->{ctok.pos_})"
        if orig_tok.pos_ in {"NOUN", "VERB"} and ctok.tag_ != orig_tok.tag_:
            return False, f"morph_mismatch({orig_tok.tag_}->{ctok.tag_})"
        return True, ""

    def _select_candidate(
        self,
        valid: list[tuple[CandidateEval, CausalEval]],
        rng: random.Random,
        ppl_floor_pref: float = 0.99,
    ) -> tuple[CandidateEval, CausalEval]:
        # Prefer valid candidates at or above `ppl_floor_pref` (avoids collapsing into robotic AI phrasing
        # without pushing normal-PPL documents over the upper PPL rollback boundary).
        upper = [(ce, ceval) for ce, ceval in valid if ce.ppl_ratio is not None and ce.ppl_ratio >= ppl_floor_pref]
        pool = upper if upper else valid
        if self.config.sampling_strategy == "weighted":
            weights = [max(c.mlm_prob, 1e-6) for c, _ in pool]
            return rng.choices(pool, weights=weights, k=1)[0]
        # Default: uniform sampling among all valid candidates to avoid imprinting model bias
        return rng.choice(pool)

    def _try_syntax_variation(
        self,
        sent_idx: int,
        orig_sent: str,
        current_sent: str,
        orig_eval: CausalEval,
        orig_sent_emb,
        rng: random.Random,
        neural_stage: str = "none",  # "none" | "bt" | "human_seq2seq" | "all"
        eff_ppl_max: float | None = None,
        allow_same_overlap: bool = False,
    ) -> tuple[str, SyntaxDecision | None]:
        """Attempt one low-stakes discourse/phrase/clause/neural rewrite gated by Locks + Emb + NLI + PPL."""
        cur_doc = self.nlp(current_sent)
        cur_sents = list(cur_doc.sents)
        if len(cur_sents) != 1:
            return current_sent, None

        proposals = propose_syntax_candidates(cur_sents[0]) if neural_stage in ("none", "all") else []
        if neural_stage != "none" and self.neural_syntax is not None and self.config.neural_syntax_num_candidates > 0:
            neural_seed = rng.randint(1, 2**30)
            must_keep = extract_locked_spans_for_prompt(orig_sent, self.nlp)
            proposals.extend(
                self.neural_syntax.propose(
                    current_sent,
                    must_keep=must_keep,
                    num_candidates=self.config.neural_syntax_num_candidates,
                    seed=neural_seed,
                    stage=neural_stage,
                )
            )
        if not proposals:
            return current_sent, None

        # Gate 1: Single-sentence preservation + Zero hard-lock violations against ORIGINAL sentence
        lock_safe: list[SyntaxCandidate] = []
        for prop in proposals:
            if _PARAGRAPH_BREAK.search(prop.rewritten_sentence):
                continue
            if len(list(self.nlp(prop.rewritten_sentence).sents)) != 1:
                continue
            if not audit_hard_locks(orig_sent, prop.rewritten_sentence, self.nlp):
                lock_safe.append(prop)
        if not lock_safe:
            return current_sent, None

        # Gate 2: Contextual embedding similarity against original sentence
        cand_sents = [p.rewritten_sentence for p in lock_safe]
        if self.embedder is not None and orig_sent_emb is not None:
            emb_scores = [
                float((self.embedder.embed_sentence(cs) * orig_sent_emb).sum().item())
                for cs in cand_sents
            ]
        else:
            emb_scores = [None] * len(cand_sents)

        _AI_TELL_KINDS = frozenset({
            "ai_buzzword",
            "hedging",
            "em_dash",
            "contrast_formula",
            "triad",
            "cadence_split",
        })
        filtered: list[tuple[SyntaxCandidate, float | None]] = []
        for prop, es in zip(lock_safe, emb_scores):
            is_neural = prop.kind.startswith("neural_") or prop.kind.startswith("bt_")
            is_ai_tell = prop.kind in _AI_TELL_KINDS
            min_emb_req = (
                self.config.neural_syntax_min_emb
                if (is_neural or is_ai_tell)
                else self.config.min_emb_similarity
            )
            if es is not None and es < min_emb_req:
                continue
            filtered.append((prop, es))

        if not filtered:
            return current_sent, None

        # Gate 3 & 4: Bidirectional NLI (entailment + contradiction) and Causal PPL band
        nli_scores = self.nli.score_batch(orig_sent, [p.rewritten_sentence for p, _ in filtered])
        valid: list[tuple[int, float, SyntaxCandidate, float | None, float, float, float]] = []
        cur_overlap = 0.5 * bigram_jaccard(orig_sent, current_sent) + 0.5 * ngram_jaccard(orig_sent, current_sent, n=4)
        hi_cap = eff_ppl_max if eff_ppl_max is not None else self.config.ppl_ratio_max
        for (prop, es), (_fwd, _bwd, min_ent, max_con) in zip(filtered, nli_scores):
            is_neural = prop.kind.startswith("neural_") or prop.kind.startswith("bt_")
            is_ai_tell = prop.kind in _AI_TELL_KINDS
            req_nli = self.config.neural_syntax_min_nli if is_neural else self.config.min_nli_entailment
            # Removing weird AI buzzwords or em dashes naturally lowers GPT-2 PPL; allow slightly wider
            # per-step band for explicit AI-tell cleanups (doc-level PPL band is still strictly enforced).
            if is_ai_tell:
                ppl_lo = min(self.config.ppl_ratio_min, 0.72)
                ppl_hi = max(hi_cap, 1.22)
            elif is_neural:
                ppl_lo = self.config.neural_syntax_ppl_min
                ppl_hi = max(self.config.neural_syntax_ppl_max, hi_cap)
            else:
                ppl_lo = self.config.ppl_ratio_min
                ppl_hi = hi_cap
            if min_ent < req_nli:
                continue
            if max_con > self.config.max_nli_contradiction:
                continue
            cand_causal = self.causal.evaluate(prop.rewritten_sentence)
            ppl_ratio = cand_causal.perplexity / max(orig_eval.perplexity, 1e-6)
            if ppl_lo <= ppl_ratio <= ppl_hi:
                ov = 0.5 * bigram_jaccard(orig_sent, prop.rewritten_sentence) + 0.5 * ngram_jaccard(orig_sent, prop.rewritten_sentence, n=4)
                # On subsequent passes, require further n-gram reduction unless cleaning an AI tell or doing human-register pass
                if current_sent != orig_sent and not is_ai_tell and not allow_same_overlap and ov >= cur_overlap - 0.02:
                    continue
                # Priority 0 = explicit AI tell cleanup; Priority 1 = general syntactic/neural rewrite
                prio = 0 if is_ai_tell else 1
                valid.append((prio, ov, prop, es, min_ent, max_con, ppl_ratio))

        if not valid:
            # If MarianMT pivots yielded 0 valid candidates on pass 1, try PAWS-T5 fallback
            if current_sent == orig_sent and self.neural_syntax is not None:
                fb_props = self.neural_syntax.propose_fallback(
                    current_sent,
                    num_candidates=5,
                    seed=rng.randint(1, 2**30),
                )
                fb_safe = [
                    p
                    for p in fb_props
                    if not _PARAGRAPH_BREAK.search(p.rewritten_sentence)
                    and len(list(self.nlp(p.rewritten_sentence).sents)) == 1
                    and not audit_hard_locks(orig_sent, p.rewritten_sentence, self.nlp)
                ]
                if fb_safe:
                    fb_embs = (
                        [float((self.embedder.embed_sentence(p.rewritten_sentence) * orig_sent_emb).sum().item()) for p in fb_safe]
                        if self.embedder is not None and orig_sent_emb is not None
                        else [None] * len(fb_safe)
                    )
                    fb_filt = [
                        (p, es)
                        for p, es in zip(fb_safe, fb_embs)
                        if es is None or es >= self.config.neural_syntax_min_emb
                    ]
                    if fb_filt:
                        fb_nlis = self.nli.score_batch(orig_sent, [p.rewritten_sentence for p, _ in fb_filt])
                        for (prop, es), (_f, _b, min_ent, max_con) in zip(fb_filt, fb_nlis):
                            if min_ent < self.config.neural_syntax_min_nli or max_con > self.config.max_nli_contradiction:
                                continue
                            cand_causal = self.causal.evaluate(prop.rewritten_sentence)
                            ppl_ratio = cand_causal.perplexity / max(orig_eval.perplexity, 1e-6)
                            if self.config.neural_syntax_ppl_min <= ppl_ratio <= self.config.neural_syntax_ppl_max:
                                ov = 0.5 * bigram_jaccard(orig_sent, prop.rewritten_sentence) + 0.5 * ngram_jaccard(orig_sent, prop.rewritten_sentence, n=4)
                                valid.append((1, ov, prop, es, min_ent, max_con, ppl_ratio))
            if not valid:
                return current_sent, None

        # Prioritize explicit AI-tell removals first, then structurally diverse valid rewrites
        valid.sort(key=lambda x: (x[0], x[1]))
        top_prio = valid[0][0]
        same_prio = [v for v in valid if v[0] == top_prio]
        pool = same_prio[: min(2, len(same_prio))]
        _prio, _bj, chosen_prop, chosen_emb, chosen_nli, chosen_con, chosen_ppl = rng.choice(pool)
        decision = SyntaxDecision(
            sentence_idx=sent_idx,
            kind=chosen_prop.kind,
            original_span=chosen_prop.original_span,
            replacement_span=chosen_prop.replacement_span,
            emb_sim=chosen_emb,
            nli_min=chosen_nli,
            nli_contra=chosen_con,
            ppl_ratio=chosen_ppl,
        )
        return chosen_prop.rewritten_sentence, decision

    def paraphrase(self, text: str, seed: int | None = None) -> ParaphraseResult:
        rng = random.Random(seed if seed is not None else self.config.seed)
        doc = self.nlp(text)
        topic_nouns = compute_document_topic_nouns(doc, self.config.lock_repeated_nouns_min_count)

        # Compute original document PPL up front to detect ultra-low-PPL robotic inputs
        doc_orig_ppl = self.causal.evaluate(text).perplexity
        is_ultra_low_ppl = (
            self.config.min_human_ppl_ceiling > 0.0
            and doc_orig_ppl < self.config.low_ppl_threshold
        )
        eff_doc_ppl_max = (
            max(self.config.ppl_ratio_max, self.config.min_human_ppl_ceiling / max(doc_orig_ppl, 1e-6))
            if is_ultra_low_ppl
            else self.config.ppl_ratio_max
        )

        out_parts: list[str] = []
        sent_part_meta: list[tuple[int, int, str, float, list[tuple[str, TokenDecision]]]] = []
        all_decisions: list[TokenDecision] = []
        all_syntax_decisions: list[SyntaxDecision] = []
        prev_char_end = 0
        total_alpha = 0
        total_locked = 0
        total_eligible = 0
        total_edited = 0
        applied_evaluations: list[tuple[TokenDecision, CandidateEval]] = []

        for sent_idx, sent in enumerate(_sentence_content_spans(doc)):
            # Preserve exact inter-sentence whitespace / newlines
            if sent.start_char > prev_char_end:
                out_parts.append(text[prev_char_end : sent.start_char])

            orig_sent = sent.text
            current_sent = orig_sent
            orig_eval = self.causal.evaluate(orig_sent)
            orig_sent_emb = self.embedder.embed_sentence(orig_sent) if self.embedder else None
            sent_ppl_max = (
                max(self.config.ppl_ratio_max, self.config.min_human_ppl_ceiling / max(orig_eval.perplexity, 1e-6))
                if is_ultra_low_ppl
                else self.config.ppl_ratio_max
            )

            # Stage A: Rule-based cleanup followed by neural syntax variation.
            if self.config.enable_syntax_variation and self.config.max_syntax_edits_per_sentence > 0:
                rule_budget = min(3, self.config.max_syntax_edits_per_sentence)
                for _ in range(rule_budget):
                    new_sent, syn_dec = self._try_syntax_variation(
                        sent_idx=sent_idx,
                        orig_sent=orig_sent,
                        current_sent=current_sent,
                        orig_eval=orig_eval,
                        orig_sent_emb=orig_sent_emb,
                        rng=rng,
                        neural_stage="none",
                        eff_ppl_max=sent_ppl_max,
                    )
                    if syn_dec is None:
                        break
                    current_sent = new_sent
                    all_syntax_decisions.append(syn_dec)

                if self.neural_syntax is not None and self.config.neural_syntax_num_candidates > 0:
                    if self.neural_syntax.model_id == "human_first":
                        # Prefer human-trained rewrites before checking for surviving four-grams.
                        for seq_tag in ("bart", "paws"):
                            new_sent, syn_dec = self._try_syntax_variation(
                                sent_idx=sent_idx,
                                orig_sent=orig_sent,
                                current_sent=current_sent,
                                orig_eval=orig_eval,
                                orig_sent_emb=orig_sent_emb,
                                rng=rng,
                                neural_stage=seq_tag,
                                eff_ppl_max=sent_ppl_max,
                                allow_same_overlap=(current_sent == orig_sent),
                            )
                            if syn_dec is not None:
                                current_sent = new_sent
                                all_syntax_decisions.append(syn_dec)
                        if self.neural_syntax._bt_pairs and ngram_jaccard(orig_sent, current_sent, n=4) > 0.10:
                            new_sent, syn_dec = self._try_syntax_variation(
                                sent_idx=sent_idx,
                                orig_sent=orig_sent,
                                current_sent=current_sent,
                                orig_eval=orig_eval,
                                orig_sent_emb=orig_sent_emb,
                                rng=rng,
                                neural_stage="bt",
                                eff_ppl_max=sent_ppl_max,
                                allow_same_overlap=False,
                            )
                            if syn_dec is not None:
                                current_sent = new_sent
                                all_syntax_decisions.append(syn_dec)
                    else:
                        if self.neural_syntax._bt_pairs:
                            new_sent, syn_dec = self._try_syntax_variation(
                                sent_idx=sent_idx,
                                orig_sent=orig_sent,
                                current_sent=current_sent,
                                orig_eval=orig_eval,
                                orig_sent_emb=orig_sent_emb,
                                rng=rng,
                                neural_stage="bt",
                                eff_ppl_max=sent_ppl_max,
                                allow_same_overlap=True,
                            )
                            if syn_dec is not None:
                                current_sent = new_sent
                                all_syntax_decisions.append(syn_dec)

                        if self.neural_syntax._seq2seq_models or not self.neural_syntax._bt_pairs:
                            seq_stage = "human_seq2seq" if self.neural_syntax._seq2seq_models else "all"
                            new_sent, syn_dec = self._try_syntax_variation(
                                sent_idx=sent_idx,
                                orig_sent=orig_sent,
                                current_sent=current_sent,
                                orig_eval=orig_eval,
                                orig_sent_emb=orig_sent_emb,
                                rng=rng,
                                neural_stage=seq_stage,
                                eff_ppl_max=sent_ppl_max,
                                allow_same_overlap=False,
                            )
                            if syn_dec is not None:
                                current_sent = new_sent
                                all_syntax_decisions.append(syn_dec)

            curr_eval = self.causal.evaluate(current_sent) if current_sent != orig_sent else orig_eval

            # Stage B: Entropy-guided uniform MLM lexical resampling on `current_sent`
            cur_doc = self.nlp(current_sent) if current_sent != orig_sent else None
            active_sent = next(cur_doc.sents) if cur_doc is not None else sent
            sent_offset = active_sent.start_char
            locks = evaluate_sentence_locks(active_sent, self.config, topic_nouns=topic_nouns)

            sent_tokens = list(active_sent)
            tok_starts = [t.idx - sent_offset for t in sent_tokens]
            tok_lens = [len(t.text) for t in sent_tokens]

            alpha_tokens = [t for t in sent_tokens if t.is_alpha]
            total_alpha += len(alpha_tokens)
            # If Stage A syntax did not modify this sentence, or input is ultra-low-PPL robotic prose,
            # allow denser lexical coverage without relaxing hard-lock or NLI gates.
            sent_had_syntax = current_sent != orig_sent
            if is_ultra_low_ppl:
                eff_max_frac = max(0.42, self.config.max_edit_fraction)
                eff_spacing = 1
                eff_min_span = min(self.config.min_span_similarity, 0.74)
                eff_min_emb = min(self.config.min_emb_similarity, 0.92)
            else:
                eff_max_frac = self.config.max_edit_fraction if sent_had_syntax else min(0.42, self.config.max_edit_fraction + 0.12)
                eff_spacing = self.config.min_edit_spacing if sent_had_syntax else 1
                eff_min_span = self.config.min_span_similarity
                eff_min_emb = self.config.min_emb_similarity
            max_edits = max(1, int(len(alpha_tokens) * eff_max_frac))

            sent_decisions: dict[int, TokenDecision] = {}
            eligible_indices: list[int] = []

            for local_idx, tok in enumerate(sent_tokens):
                lock = locks[local_idx]
                if tok.is_alpha and lock.locked:
                    total_locked += 1
                if lock.locked:
                    if tok.is_alpha:
                        sent_decisions[local_idx] = TokenDecision(
                            sentence_idx=sent_idx,
                            token_idx=local_idx,
                            original_word=tok.text,
                            status="LOCKED",
                            reason=lock.reason,
                        )
                else:
                    if tok.is_alpha:
                        total_eligible += 1
                    eligible_indices.append(local_idx)

            # Prioritize eligible tokens in 3 tiers:
            # 1) untouched 4-grams (shatters SynthID-Text H=4 sliding windows)
            # 2) untouched bigrams (shatters Kirchenbauer H=1 green-list pairs)
            # 3) already-touched positions
            orig_lower_toks = [t.text.lower() for t in sent if not t.is_space]
            orig_4grams = {
                tuple(orig_lower_toks[i : i + 4])
                for i in range(max(0, len(orig_lower_toks) - 3))
            }
            orig_2grams = {
                tuple(orig_lower_toks[i : i + 2])
                for i in range(max(0, len(orig_lower_toks) - 1))
            }
            cur_lower_toks = [t.text.lower() for t in sent_tokens]
            untouched_4_bucket: list[int] = []
            untouched_2_bucket: list[int] = []
            touched_bucket: list[int] = []
            for idx in eligible_indices:
                in_orig_4gram = False
                for start_i in range(max(0, idx - 3), min(idx + 1, max(0, len(cur_lower_toks) - 3))):
                    if tuple(cur_lower_toks[start_i : start_i + 4]) in orig_4grams:
                        in_orig_4gram = True
                        break
                if in_orig_4gram:
                    untouched_4_bucket.append(idx)
                    continue
                in_orig_2gram = False
                for start_i in range(max(0, idx - 1), min(idx + 1, max(0, len(cur_lower_toks) - 1))):
                    if tuple(cur_lower_toks[start_i : start_i + 2]) in orig_2grams:
                        in_orig_2gram = True
                        break
                if in_orig_2gram:
                    untouched_2_bucket.append(idx)
                else:
                    touched_bucket.append(idx)

            if self.config.randomize_edit_order:
                for b in (untouched_4_bucket, untouched_2_bucket, touched_bucket):
                    if len(b) > 1:
                        rng.shuffle(b)
            window_coverage: dict[int, set[int]] = {}
            intact_windows: set[int] = set()
            if self.config.neural_syntax_model == "human_first":
                # Match runs in subword space. SynthID scores the next token
                # after four context tokens, so the scored unit spans five.
                tokenizer = self.causal.tokenizer
                orig_ids = tokenizer.encode(orig_sent, add_special_tokens=False)
                orig_windows = set(zip(orig_ids, orig_ids[1:], orig_ids[2:], orig_ids[3:], orig_ids[4:]))
                encoded = tokenizer(current_sent, add_special_tokens=False, return_offsets_mapping=True)
                cur_ids = encoded["input_ids"]
                offsets = encoded["offset_mapping"]
                windows = zip(cur_ids, cur_ids[1:], cur_ids[2:], cur_ids[3:], cur_ids[4:])
                spans = {}
                for start, window in enumerate(windows):
                    if window in orig_windows:
                        spans[start] = (offsets[start][0], offsets[start + 4][1])
                intact_windows = set(spans)
                for idx in eligible_indices:
                    tok_start = tok_starts[idx]
                    tok_end = tok_start + tok_lens[idx]
                    window_coverage[idx] = {
                        start for start, (left, right) in spans.items()
                        if left < tok_end and tok_start < right
                    }

            def live_coverage(idx: int) -> int:
                return len(intact_windows.intersection(window_coverage.get(idx, ())))

            visit_order = untouched_4_bucket + untouched_2_bucket + touched_bucket
            visit_order.sort(key=live_coverage, reverse=True)

            edited_indices: set[int] = set()
            edits_in_sent = 0
            lexical_history: list[tuple[str, TokenDecision]] = []

            for visit_idx, local_idx in enumerate(visit_order):
                tok = sent_tokens[local_idx]

                if edits_in_sent >= max_edits:
                    sent_decisions[local_idx] = TokenDecision(
                        sentence_idx=sent_idx,
                        token_idx=local_idx,
                        original_word=tok.text,
                        status="SKIPPED_BUDGET",
                        reason="sentence_edit_cap",
                    )
                    continue

                breaks_intact_window = live_coverage(local_idx) > 0
                if not breaks_intact_window and any(abs(local_idx - e_idx) < eff_spacing for e_idx in edited_indices):
                    sent_decisions[local_idx] = TokenDecision(
                        sentence_idx=sent_idx,
                        token_idx=local_idx,
                        original_word=tok.text,
                        status="SKIPPED_SPACING",
                        reason=f"within_{eff_spacing}_tokens_of_prev_edit",
                    )
                    continue

                cur_start = tok_starts[local_idx]
                cur_end = cur_start + tok_lens[local_idx]

                mlm_res = self.mlm.propose(
                    sentence=current_sent,
                    char_start=cur_start,
                    char_end=cur_end,
                    orig_word=tok.text,
                )

                if not mlm_res.candidates:
                    sent_decisions[local_idx] = TokenDecision(
                        sentence_idx=sent_idx,
                        token_idx=local_idx,
                        original_word=tok.text,
                        status="NO_VALID_CANDIDATES",
                        reason="no_mlm_candidates",
                        entropy=mlm_res.entropy,
                    )
                    continue

                cand_sents = [
                    current_sent[:cur_start] + c.word + current_sent[cur_end:]
                    for c in mlm_res.candidates
                ]

                evals: list[CandidateEval] = []
                emb_queue: list[tuple[CandidateEval, MLMCandidate, str]] = []

                for mlm_cand, cand_sent in zip(mlm_res.candidates, cand_sents):
                    ce = CandidateEval(
                        word=mlm_cand.word,
                        mlm_prob=mlm_cand.prob,
                        mlm_log_prob_diff=mlm_cand.log_prob_diff,
                    )
                    evals.append(ce)
                    if self.config.require_pos_match:
                        ok_pos, pos_reason = self._matches_pos_and_morph(
                            tok, cand_sent, cur_start, mlm_cand.word
                        )
                        if not ok_pos:
                            ce.reject_reason = pos_reason
                            continue
                    emb_queue.append((ce, mlm_cand, cand_sent))

                nli_queue: list[tuple[CandidateEval, MLMCandidate, str]] = []
                if emb_queue:
                    if self.embedder is not None and orig_sent_emb is not None:
                        emb_scores = self.embedder.score_batch(
                            orig_sent_emb=orig_sent_emb,
                            current_sent=current_sent,
                            cur_start=cur_start,
                            cur_end=cur_end,
                            cand_sents=[cs for _, _, cs in emb_queue],
                            cand_words=[mc.word for _, mc, _ in emb_queue],
                        )
                    else:
                        emb_scores = [(None, None)] * len(emb_queue)

                    for (ce, mlm_cand, cand_sent), (e_sim, s_sim) in zip(emb_queue, emb_scores):
                        ce.emb_sim = e_sim
                        ce.span_sim = s_sim
                        if e_sim is not None and e_sim < eff_min_emb:
                            ce.reject_reason = f"emb_low({e_sim:.3f})"
                            continue
                        if s_sim is not None and s_sim < eff_min_span:
                            ce.reject_reason = f"span_low({s_sim:.2f})"
                            continue
                        nli_queue.append((ce, mlm_cand, cand_sent))

                # Verify mutual entailment + contradiction against the ORIGINAL sentence
                valid_pairs: list[tuple[CandidateEval, CausalEval]] = []
                if nli_queue:
                    nli_scores = self.nli.score_batch(
                        orig_sent, [cand_sent for _, _, cand_sent in nli_queue]
                    )
                    for (ce, mlm_cand, cand_sent), (fwd, bwd, min_ent, max_con) in zip(
                        nli_queue, nli_scores
                    ):
                        ce.nli_fwd = fwd
                        ce.nli_bwd = bwd
                        ce.nli_min = min_ent
                        ce.nli_contra = max_con
                        if min_ent < self.config.min_nli_entailment:
                            ce.reject_reason = f"nli_low({min_ent:.2f})"
                            continue
                        if max_con > self.config.max_nli_contradiction:
                            ce.reject_reason = f"contra_high({max_con:.2f})"
                            continue

                        cand_causal = self.causal.evaluate(cand_sent)
                        ppl_ratio = cand_causal.perplexity / max(orig_eval.perplexity, 1e-6)
                        ripple = self.causal.downstream_ripple(
                            orig_eval=curr_eval,
                            cand_eval=cand_causal,
                            orig_edit_end_char=cur_end,
                            cand_edit_end_char=cur_start + len(mlm_cand.word),
                        )
                        ce.ppl_ratio = ppl_ratio
                        ce.downstream_ripple = ripple

                        if ppl_ratio < self.config.ppl_ratio_min:
                            ce.reject_reason = f"ppl_too_low({ppl_ratio:.2f})"
                        elif ppl_ratio > sent_ppl_max:
                            ce.reject_reason = f"ppl_too_high({ppl_ratio:.2f})"
                        elif ripple > self.config.max_downstream_ripple:
                            ce.reject_reason = f"ripple_high({ripple:.2f})"
                        else:
                            ce.accepted = True
                            valid_pairs.append((ce, cand_causal))

                if len(valid_pairs) >= self.config.min_valid_alternatives:
                    chosen_eval, chosen_causal = self._select_candidate(
                        valid_pairs, rng, ppl_floor_pref=(1.03 if is_ultra_low_ppl else 0.99)
                    )
                    previous_sent = current_sent
                    current_sent = (
                        current_sent[:cur_start] + chosen_eval.word + current_sent[cur_end:]
                    )
                    delta = len(chosen_eval.word) - tok_lens[local_idx]
                    tok_lens[local_idx] = len(chosen_eval.word)
                    if delta != 0:
                        for j in range(local_idx + 1, len(tok_starts)):
                            tok_starts[j] += delta

                    curr_eval = chosen_causal
                    edited_indices.add(local_idx)
                    if breaks_intact_window:
                        intact_windows.difference_update(window_coverage[local_idx])
                        # With a larger lexical budget, redirect later edits
                        # toward windows that the earlier edits did not break.
                        if is_ultra_low_ppl:
                            visit_order[visit_idx + 1 :] = sorted(
                                visit_order[visit_idx + 1 :], key=live_coverage, reverse=True
                            )
                    edits_in_sent += 1
                    total_edited += 1

                    sent_decisions[local_idx] = TokenDecision(
                        sentence_idx=sent_idx,
                        token_idx=local_idx,
                        original_word=tok.text,
                        status="EDITED",
                        replacement=chosen_eval.word,
                        reason=f"valid_alts={len(valid_pairs)}",
                        entropy=mlm_res.entropy,
                        candidates=evals,
                    )
                    lexical_history.append((previous_sent, sent_decisions[local_idx]))
                    applied_evaluations.append((sent_decisions[local_idx], chosen_eval))
                else:
                    sent_decisions[local_idx] = TokenDecision(
                        sentence_idx=sent_idx,
                        token_idx=local_idx,
                        original_word=tok.text,
                        status="NO_VALID_CANDIDATES",
                        reason="failed_nli_or_ppl_gates",
                        entropy=mlm_res.entropy,
                        candidates=evals,
                    )

            # Append decisions in original sentence order for clean diagnostics
            for local_idx in sorted(sent_decisions):
                all_decisions.append(sent_decisions[local_idx])

            out_idx = len(out_parts)
            out_parts.append(current_sent)
            if current_sent != orig_sent:
                final_sent_ppl = self.causal.evaluate(current_sent).perplexity
                sent_ratio = final_sent_ppl / max(orig_eval.perplexity, 1e-6)
                sent_part_meta.append((out_idx, sent_idx, orig_sent, abs(sent_ratio - 1.0), lexical_history))
            prev_char_end = sent.end_char

        if prev_char_end < len(text):
            out_parts.append(text[prev_char_end:])

        paraphrased_text = "".join(out_parts)
        doc_para_ppl = self.causal.evaluate(paraphrased_text).perplexity
        doc_ppl_ratio = doc_para_ppl / max(doc_orig_ppl, 1e-6)

        # Each lexical prefix has passed the sentence-level checks. Restore
        # those prefixes before considering a rollback to the original sentence.
        if sent_part_meta and not (self.config.ppl_ratio_min <= doc_ppl_ratio <= eff_doc_ppl_max):
            for out_idx, sent_idx, orig_sent, _, lexical_history in sorted(
                sent_part_meta, key=lambda entry: entry[3], reverse=True
            ):
                for previous_sent, decision in reversed(lexical_history):
                    out_parts[out_idx] = previous_sent
                    decision.status = "NO_VALID_CANDIDATES"
                    decision.replacement = None
                    decision.reason = "reverted_doc_ppl_band"
                    total_edited -= 1
                    paraphrased_text = "".join(out_parts)
                    doc_para_ppl = self.causal.evaluate(paraphrased_text).perplexity
                    doc_ppl_ratio = doc_para_ppl / max(doc_orig_ppl, 1e-6)
                    if self.config.ppl_ratio_min <= doc_ppl_ratio <= eff_doc_ppl_max:
                        break
                if self.config.ppl_ratio_min <= doc_ppl_ratio <= eff_doc_ppl_max:
                    break

                if out_parts[out_idx] == orig_sent:
                    continue
                out_parts[out_idx] = orig_sent
                all_syntax_decisions = [sd for sd in all_syntax_decisions if sd.sentence_idx != sent_idx]
                paraphrased_text = "".join(out_parts)
                doc_para_ppl = self.causal.evaluate(paraphrased_text).perplexity
                doc_ppl_ratio = doc_para_ppl / max(doc_orig_ppl, 1e-6)
                if self.config.ppl_ratio_min <= doc_ppl_ratio <= eff_doc_ppl_max:
                    break

        if paraphrased_text != text and audit_hard_locks(text, paraphrased_text, self.nlp):
            # Sentence-local checks can miss a quote or fact split across
            # sentence boundaries. Replay one sentence at a time from the
            # original, retaining the longest previously checked edit prefix
            # that also passes the document checks.
            proposals = {out_idx: out_parts[out_idx] for out_idx, *_ in sent_part_meta}
            for out_idx, _, orig_sent, _, _ in sent_part_meta:
                out_parts[out_idx] = orig_sent

            paraphrased_text = text
            doc_para_ppl = doc_orig_ppl
            doc_ppl_ratio = doc_orig_ppl / max(doc_orig_ppl, 1e-6)
            reverted_syntax = set()
            for out_idx, sent_idx, orig_sent, _, lexical_history in sent_part_meta:
                active_history = [
                    (previous_sent, decision)
                    for previous_sent, decision in lexical_history
                    if decision.status == "EDITED"
                ]
                prefixes = [proposals[out_idx], *(prior for prior, _ in reversed(active_history))]
                seen_prefixes = {orig_sent}
                for num_reverted, prefix in enumerate(prefixes):
                    if prefix in seen_prefixes:
                        continue
                    seen_prefixes.add(prefix)
                    out_parts[out_idx] = prefix
                    candidate = "".join(out_parts)
                    if audit_hard_locks(text, candidate, self.nlp):
                        continue
                    candidate_ppl = self.causal.evaluate(candidate).perplexity
                    ratio = candidate_ppl / max(doc_orig_ppl, 1e-6)
                    if self.config.ppl_ratio_min <= ratio <= eff_doc_ppl_max:
                        paraphrased_text = candidate
                        doc_para_ppl = candidate_ppl
                        doc_ppl_ratio = ratio
                        break
                else:
                    out_parts[out_idx] = orig_sent
                    num_reverted = len(active_history)
                if out_parts[out_idx] == orig_sent:
                    reverted_syntax.add(sent_idx)
                    num_reverted = len(active_history)
                for _, decision in active_history[len(active_history) - num_reverted:]:
                    decision.status = "NO_VALID_CANDIDATES"
                    decision.replacement = None
                    decision.reason = "reverted_doc_hard_locks"
                    total_edited -= 1
            all_syntax_decisions = [
                decision for decision in all_syntax_decisions
                if decision.sentence_idx not in reverted_syntax
            ]

        retained_evals = [evaluation for decision, evaluation in applied_evaluations if decision.status == "EDITED"]
        edit_nlis = [evaluation.nli_min for evaluation in retained_evals if evaluation.nli_min is not None]
        edit_embs = [evaluation.emb_sim for evaluation in retained_evals if evaluation.emb_sim is not None]
        edit_ripples = [
            evaluation.downstream_ripple for evaluation in retained_evals if evaluation.downstream_ripple is not None
        ]

        if self.causal.device.type == "cuda":
            import torch
            torch.cuda.empty_cache()

        return ParaphraseResult(
            original_text=text,
            paraphrased_text=paraphrased_text,
            decisions=all_decisions,
            num_alpha_words=total_alpha,
            num_locked=total_locked,
            num_edited=total_edited,
            edit_rate=(total_edited / total_alpha) if total_alpha > 0 else 0.0,
            mean_edit_nli=(sum(edit_nlis) / len(edit_nlis)) if edit_nlis else None,
            orig_ppl=doc_orig_ppl,
            paraphrased_ppl=doc_para_ppl,
            ppl_ratio=doc_ppl_ratio,
            mean_edit_emb_sim=(sum(edit_embs) / len(edit_embs)) if edit_embs else None,
            num_eligible_words=total_eligible,
            eligible_edit_rate=(total_edited / total_eligible) if total_eligible > 0 else 0.0,
            num_syntax_edits=len(all_syntax_decisions),
            mean_edit_ripple=(sum(edit_ripples) / len(edit_ripples)) if edit_ripples else None,
            syntax_decisions=all_syntax_decisions,
        )
