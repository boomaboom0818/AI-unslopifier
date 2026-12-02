"""Configuration for the entropy-guided low-stakes paraphraser."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ParaphraserConfig:
    """Tunable parameters balancing watermark/pattern removal, meaning lock, and fluency."""

    # --- Open-source model IDs (CPU-friendly defaults; swap for larger models on GPU) ---
    mlm_model: str = "roberta-base"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    causal_model: str = "gpt2"
    spacy_model: str = "en_core_web_sm"
    device: str = "auto"  # "auto", "cpu", "cuda"

    # --- Stage 1: Hard-lock & eligibility ---
    eligible_pos: tuple[str, ...] = ("ADJ", "ADV", "VERB", "NOUN")
    min_word_length: int = 3
    lock_quoted_spans: bool = True
    lock_parentheticals: bool = True
    lock_repeated_nouns_min_count: int = 3  # Protect core document topic nouns

    # --- Stage 2: Bidirectional MLM candidate generation ---
    mlm_top_k: int = 20
    # Candidate must be within this log-prob gap of the original word under bidirectional MLM:
    # log P(cand | x_-i) - log P(orig | x_-i) >= -max_logprob_drop
    max_logprob_drop: float = 3.0
    # Minimum bidirectional probability for a candidate to be considered natural
    min_candidate_prob: float = 0.005
    # Position must have at least this many valid candidates (including or excluding original)
    # after NLI + PPL filtering to count as truly low-stakes
    min_valid_alternatives: int = 1
    max_candidates_to_verify: int = 8  # Cap NLI/PPL evaluations per token for speed

    # --- Stage 3: Meaning lock (Bidirectional NLI) ---
    # min(P_entail(orig -> cand), P_entail(cand -> orig)) >= min_nli_entailment
    min_nli_entailment: float = 0.85

    # --- Stage 4: Perplexity band & downstream ripple (Causal LM) ---
    # Constrain sentence PPL ratio: ppl_ratio_min <= PPL(cand) / PPL(orig) <= ppl_ratio_max
    # Keeping a lower bound prevents collapsing into overly robotic / ultra-low-PPL AI phrasing.
    ppl_ratio_min: float = 0.75
    ppl_ratio_max: float = 1.25
    # Maximum mean absolute log-prob shift on the next `ripple_window` tokens downstream
    max_downstream_ripple: float = 0.85
    ripple_window: int = 6

    # --- Stage 5: Sequential sampling & spacing ---
    min_edit_spacing: int = 3  # Minimum token gap between edited positions in a sentence
    max_edit_fraction: float = 0.25  # Cap fraction of words edited per sentence
    # Sampling over valid candidates: "uniform" avoids imprinting any single model's bias
    sampling_strategy: str = "uniform"  # "uniform" or "weighted"
    seed: int | None = None

    # Extra domain-specific terms the caller wants to protect
    custom_locked_terms: set[str] = field(default_factory=set)
