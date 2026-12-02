"""Sequential entropy-guided low-stakes paraphraser with full diagnostics."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

import spacy

from .config import ParaphraserConfig
from .locks import compute_document_topic_nouns, evaluate_sentence_locks
from .scorers import (
    BidirectionalNLIScorer,
    CausalEval,
    CausalPPLScorer,
    MLMCandidate,
    MLMCandidateScorer,
)


@dataclass
class CandidateEval:
    word: str
    mlm_prob: float
    mlm_log_prob_diff: float
    nli_fwd: float
    nli_bwd: float
    nli_min: float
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

    def to_dict(self) -> dict:
        return asdict(self)


class LowStakesParaphraser:
    """Identifies truly low-stakes words and resamples them under strict meaning & PPL bounds."""

    def __init__(self, config: ParaphraserConfig | None = None) -> None:
        self.config = config or ParaphraserConfig()
        self.nlp = spacy.load(self.config.spacy_model)
        self.mlm = MLMCandidateScorer(self.config)
        self.nli = BidirectionalNLIScorer(self.config)
        self.causal = CausalPPLScorer(self.config)

    def _select_candidate(
        self,
        valid: list[tuple[CandidateEval, CausalEval]],
        rng: random.Random,
    ) -> tuple[CandidateEval, CausalEval]:
        if self.config.sampling_strategy == "weighted":
            weights = [max(c.mlm_prob, 1e-6) for c, _ in valid]
            return rng.choices(valid, weights=weights, k=1)[0]
        # Default: uniform sampling among all valid candidates to avoid imprinting model bias
        return rng.choice(valid)

    def paraphrase(self, text: str, seed: int | None = None) -> ParaphraseResult:
        rng = random.Random(seed if seed is not None else self.config.seed)
        doc = self.nlp(text)
        topic_nouns = compute_document_topic_nouns(doc, self.config.lock_repeated_nouns_min_count)

        out_parts: list[str] = []
        all_decisions: list[TokenDecision] = []
        prev_char_end = 0
        total_alpha = 0
        total_locked = 0
        total_edited = 0
        edit_nlis: list[float] = []

        for sent_idx, sent in enumerate(doc.sents):
            # Preserve exact inter-sentence whitespace / newlines
            if sent.start_char > prev_char_end:
                out_parts.append(text[prev_char_end : sent.start_char])

            locks = evaluate_sentence_locks(sent, self.config, topic_nouns=topic_nouns)
            orig_sent = sent.text
            current_sent = orig_sent
            sent_offset = sent.start_char

            orig_eval = self.causal.evaluate(orig_sent)
            curr_eval = orig_eval

            alpha_tokens = [t for t in sent if t.is_alpha]
            total_alpha += len(alpha_tokens)
            max_edits = max(1, int(len(alpha_tokens) * self.config.max_edit_fraction))

            char_delta = 0
            last_edited_idx = -self.config.min_edit_spacing - 1
            edits_in_sent = 0

            for local_idx, tok in enumerate(sent):
                lock = locks[local_idx]
                if tok.is_alpha and lock.locked:
                    total_locked += 1

                if lock.locked:
                    if tok.is_alpha:
                        all_decisions.append(
                            TokenDecision(
                                sentence_idx=sent_idx,
                                token_idx=local_idx,
                                original_word=tok.text,
                                status="LOCKED",
                                reason=lock.reason,
                            )
                        )
                    continue

                if edits_in_sent >= max_edits:
                    all_decisions.append(
                        TokenDecision(
                            sentence_idx=sent_idx,
                            token_idx=local_idx,
                            original_word=tok.text,
                            status="SKIPPED_BUDGET",
                            reason="sentence_edit_cap",
                        )
                    )
                    continue

                if (local_idx - last_edited_idx) < self.config.min_edit_spacing:
                    all_decisions.append(
                        TokenDecision(
                            sentence_idx=sent_idx,
                            token_idx=local_idx,
                            original_word=tok.text,
                            status="SKIPPED_SPACING",
                            reason=f"within_{self.config.min_edit_spacing}_tokens_of_prev_edit",
                        )
                    )
                    continue

                cur_start = (tok.idx - sent_offset) + char_delta
                cur_end = cur_start + len(tok.text)

                mlm_res = self.mlm.propose(
                    sentence=current_sent,
                    char_start=cur_start,
                    char_end=cur_end,
                    orig_word=tok.text,
                )

                if not mlm_res.candidates:
                    all_decisions.append(
                        TokenDecision(
                            sentence_idx=sent_idx,
                            token_idx=local_idx,
                            original_word=tok.text,
                            status="NO_VALID_CANDIDATES",
                            reason="no_mlm_candidates",
                            entropy=mlm_res.entropy,
                        )
                    )
                    continue

                cand_sents = [
                    current_sent[:cur_start] + c.word + current_sent[cur_end:]
                    for c in mlm_res.candidates
                ]
                # Verify mutual entailment against the ORIGINAL sentence to prevent cumulative drift
                nli_scores = self.nli.score_batch(orig_sent, cand_sents)

                evals: list[CandidateEval] = []
                valid_pairs: list[tuple[CandidateEval, CausalEval]] = []

                for mlm_cand, cand_sent, (fwd, bwd, min_ent) in zip(
                    mlm_res.candidates, cand_sents, nli_scores
                ):
                    ce = CandidateEval(
                        word=mlm_cand.word,
                        mlm_prob=mlm_cand.prob,
                        mlm_log_prob_diff=mlm_cand.log_prob_diff,
                        nli_fwd=fwd,
                        nli_bwd=bwd,
                        nli_min=min_ent,
                    )
                    if min_ent < self.config.min_nli_entailment:
                        ce.reject_reason = f"nli_low({min_ent:.2f})"
                        evals.append(ce)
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
                    elif ppl_ratio > self.config.ppl_ratio_max:
                        ce.reject_reason = f"ppl_too_high({ppl_ratio:.2f})"
                    elif ripple > self.config.max_downstream_ripple:
                        ce.reject_reason = f"ripple_high({ripple:.2f})"
                    else:
                        ce.accepted = True
                        valid_pairs.append((ce, cand_causal))

                    evals.append(ce)

                if len(valid_pairs) >= self.config.min_valid_alternatives:
                    chosen_eval, chosen_causal = self._select_candidate(valid_pairs, rng)
                    current_sent = (
                        current_sent[:cur_start] + chosen_eval.word + current_sent[cur_end:]
                    )
                    char_delta += len(chosen_eval.word) - len(tok.text)
                    curr_eval = chosen_causal
                    last_edited_idx = local_idx
                    edits_in_sent += 1
                    total_edited += 1
                    edit_nlis.append(chosen_eval.nli_min)

                    all_decisions.append(
                        TokenDecision(
                            sentence_idx=sent_idx,
                            token_idx=local_idx,
                            original_word=tok.text,
                            status="EDITED",
                            replacement=chosen_eval.word,
                            reason=f"valid_alts={len(valid_pairs)}",
                            entropy=mlm_res.entropy,
                            candidates=evals,
                        )
                    )
                else:
                    all_decisions.append(
                        TokenDecision(
                            sentence_idx=sent_idx,
                            token_idx=local_idx,
                            original_word=tok.text,
                            status="NO_VALID_CANDIDATES",
                            reason="failed_nli_or_ppl_gates",
                            entropy=mlm_res.entropy,
                            candidates=evals,
                        )
                    )

            out_parts.append(current_sent)
            prev_char_end = sent.end_char

        if prev_char_end < len(text):
            out_parts.append(text[prev_char_end:])

        paraphrased_text = "".join(out_parts)
        doc_orig_ppl = self.causal.evaluate(text).perplexity
        doc_para_ppl = self.causal.evaluate(paraphrased_text).perplexity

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
            ppl_ratio=doc_para_ppl / max(doc_orig_ppl, 1e-6),
        )
