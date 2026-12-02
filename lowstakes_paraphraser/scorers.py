"""Bidirectional MLM, Bidirectional NLI, and Causal Perplexity/Ripple scorers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from .config import ParaphraserConfig
from .locks import PROTECTED_LEXICON


def resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


@dataclass
class MLMCandidate:
    word: str
    prob: float
    log_prob: float
    log_prob_diff: float  # log P(cand) - log P(orig)


@dataclass
class MLMPositionResult:
    entropy: float  # Bidirectional token entropy (nats)
    orig_log_prob: float
    candidates: list[MLMCandidate]


class MLMCandidateScorer:
    """Proposes context-fitting single-word replacements via a bidirectional MLM."""

    def __init__(self, config: ParaphraserConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config.mlm_model)
        self.model = AutoModelForMaskedLM.from_pretrained(config.mlm_model).to(self.device)
        self.model.eval()
        self._is_bpe_space_prefix = any(
            marker in (self.tokenizer.tokenize(" hello")[0] if self.tokenizer.tokenize(" hello") else "")
            for marker in ("Ġ", "▁")
        )

    @staticmethod
    def _match_case(candidate: str, original: str) -> str:
        if original.isupper():
            return candidate.upper()
        if original[0].isupper():
            return candidate[0].upper() + candidate[1:]
        return candidate.lower()

    @torch.inference_mode()
    def propose(
        self,
        sentence: str,
        char_start: int,
        char_end: int,
        orig_word: str,
    ) -> MLMPositionResult:
        has_leading_space = char_start > 0 and sentence[char_start - 1].isspace()
        masked_sent = sentence[:char_start] + self.tokenizer.mask_token + sentence[char_end:]

        encoded = self.tokenizer(
            masked_sent,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        mask_positions = (encoded["input_ids"][0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        if len(mask_positions) == 0:
            return MLMPositionResult(entropy=0.0, orig_log_prob=-10.0, candidates=[])

        mask_idx = int(mask_positions[0].item())
        logits = self.model(**encoded).logits[0, mask_idx]
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # Shannon entropy in nats
        entropy = float(-(probs * log_probs.clamp(min=-1e4)).sum().item())

        # Determine original word log-prob if it maps to a single vocab token
        probe_str = (" " + orig_word) if has_leading_space else orig_word
        orig_ids = self.tokenizer.encode(probe_str, add_special_tokens=False)
        if len(orig_ids) == 1:
            orig_log_prob = float(log_probs[orig_ids[0]].item())
        else:
            # Multi-subword original word: anchor against top-1 naturalness with a conservative offset
            orig_log_prob = float(log_probs.max().item()) - 1.0

        top_k = max(self.config.mlm_top_k, self.config.max_candidates_to_verify * 3)
        top_probs, top_ids = torch.topk(probs, k=min(top_k, probs.shape[-1]))

        candidates: list[MLMCandidate] = []
        seen_lower: set[str] = {orig_word.lower()}

        for p_val, tok_id in zip(top_probs.tolist(), top_ids.tolist()):
            if p_val < self.config.min_candidate_prob:
                break

            raw_tok = self.tokenizer.convert_ids_to_tokens(tok_id)
            if not raw_tok:
                continue

            # For BPE/SentencePiece MLMs (RoBERTa, ModernBERT), ensure mid-sentence words
            # are full word-start tokens rather than subword suffixes.
            if self._is_bpe_space_prefix and has_leading_space:
                if not (raw_tok.startswith("Ġ") or raw_tok.startswith("▁")):
                    continue

            clean = self.tokenizer.decode([tok_id]).strip()
            if not clean.isalpha() or len(clean) < self.config.min_word_length:
                continue

            lower = clean.lower()
            if lower in seen_lower or lower in PROTECTED_LEXICON:
                continue

            lp = math.log(max(p_val, 1e-12))
            lp_diff = lp - orig_log_prob
            if lp_diff < -self.config.max_logprob_drop:
                continue

            seen_lower.add(lower)
            candidates.append(
                MLMCandidate(
                    word=self._match_case(clean, orig_word),
                    prob=p_val,
                    log_prob=lp,
                    log_prob_diff=lp_diff,
                )
            )
            if len(candidates) >= self.config.max_candidates_to_verify:
                break

        return MLMPositionResult(
            entropy=entropy,
            orig_log_prob=orig_log_prob,
            candidates=candidates,
        )


class BidirectionalNLIScorer:
    """Verifies mutual entailment: original <=> candidate."""

    def __init__(self, config: ParaphraserConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config.nli_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(config.nli_model).to(self.device)
        self.model.eval()
        self.entailment_idx = self._find_entailment_index()

    def _find_entailment_index(self) -> int:
        id2label = getattr(self.model.config, "id2label", {})
        for idx, label in id2label.items():
            if "entail" in str(label).lower():
                return int(idx)
        # Fallback for standard MNLI models if labels aren't named
        return 1

    @torch.inference_mode()
    def score_batch(
        self,
        original: str,
        candidates: list[str],
    ) -> list[tuple[float, float, float]]:
        """Return list of (fwd_entail, bwd_entail, min_entail) for each candidate."""
        if not candidates:
            return []

        premises = [original] * len(candidates) + candidates
        hypotheses = candidates + [original] * len(candidates)

        encoded = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**encoded).logits
        probs = F.softmax(logits, dim=-1)[:, self.entailment_idx].tolist()

        n = len(candidates)
        fwd = probs[:n]
        bwd = probs[n:]
        return [(f, b, min(f, b)) for f, b in zip(fwd, bwd)]


@dataclass
class CausalEval:
    perplexity: float
    token_log_probs: list[float]
    offsets: list[tuple[int, int]]


class CausalPPLScorer:
    """Computes sentence perplexity and downstream token log-prob ripple."""

    def __init__(self, config: ParaphraserConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config.causal_model, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(config.causal_model).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def evaluate(self, sentence: str) -> CausalEval:
        encoded = self.tokenizer(
            sentence,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=512,
        )
        input_ids = encoded["input_ids"].to(self.device)
        offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"][0].tolist()]

        if input_ids.shape[1] < 2:
            return CausalEval(perplexity=1.0, token_log_probs=[], offsets=offsets)

        logits = self.model(input_ids=input_ids).logits[0, :-1, :]
        target_ids = input_ids[0, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

        mean_nll = float((-tok_lps).mean().item())
        ppl = math.exp(min(mean_nll, 20.0))
        return CausalEval(
            perplexity=ppl,
            token_log_probs=tok_lps.tolist(),
            offsets=offsets,
        )

    def downstream_ripple(
        self,
        orig_eval: CausalEval,
        cand_eval: CausalEval,
        orig_edit_end_char: int,
        cand_edit_end_char: int,
    ) -> float:
        """Mean absolute log-prob shift on tokens immediately following the edit."""
        # token_log_probs[k] corresponds to input token k+1 (offset[k+1])
        orig_after = [
            lp
            for lp, (start, _end) in zip(orig_eval.token_log_probs, orig_eval.offsets[1:])
            if start >= orig_edit_end_char
        ]
        cand_after = [
            lp
            for lp, (start, _end) in zip(cand_eval.token_log_probs, cand_eval.offsets[1:])
            if start >= cand_edit_end_char
        ]

        window = min(self.config.ripple_window, len(orig_after), len(cand_after))
        if window == 0:
            return 0.0

        diffs = [abs(cand_after[i] - orig_after[i]) for i in range(window)]
        return sum(diffs) / window
