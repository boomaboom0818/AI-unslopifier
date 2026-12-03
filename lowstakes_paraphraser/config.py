"""Configuration for the entropy-guided low-stakes paraphraser."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ParaphraserConfig:
    """Tunable parameters balancing watermark/pattern removal, meaning lock, and fluency."""

    # --- Open-source model IDs (CPU-friendly defaults; swap for larger models on GPU) ---
    mlm_model: str = "roberta-base"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    embedding_model: str | None = "BAAI/bge-small-en-v1.5"
    causal_model: str = "gpt2"
    neural_syntax_model: str | None = "human_first"
    spacy_model: str = "en_core_web_sm"
    device: str = "auto"  # "auto", "cpu", "cuda"

    # --- Stage 1: Hard-lock & eligibility ---
    eligible_pos: tuple[str, ...] = ("ADJ", "ADV", "VERB", "NOUN")
    min_word_length: int = 3
    lock_quoted_spans: bool = True
    lock_parentheticals: bool = True
    lock_repeated_nouns_min_count: int = 3  # Protect core document topic nouns

    # --- Stage 2: Bidirectional MLM candidate generation ---
    mlm_top_k: int = 25
    # Candidate must be within this log-prob gap of the original word under bidirectional MLM:
    # log P(cand | x_-i) - log P(orig | x_-i) >= -max_logprob_drop
    max_logprob_drop: float = 5.0
    # Minimum bidirectional probability for a candidate to be considered natural
    min_candidate_prob: float = 0.003
    # Position must have at least this many valid candidates (including or excluding original)
    # after NLI + PPL filtering to count as truly low-stakes
    min_valid_alternatives: int = 1
    max_candidates_to_verify: int = 5  # Cap NLI/PPL evaluations per token for speed

    # --- Stage 3: Meaning lock (POS/Morphology + Contextual Embedding + Bidirectional NLI) ---
    # Require candidate to preserve POS (and number/tense tag for nouns/verbs) in context
    require_pos_match: bool = True
    # Sentence-level cosine similarity against the original sentence (prevents drift & tone shift)
    min_emb_similarity: float = 0.93
    # In-context token-span cosine similarity between original and replacement words
    min_span_similarity: float = 0.77
    # min(P_entail(orig -> cand), P_entail(cand -> orig)) >= min_nli_entailment
    min_nli_entailment: float = 0.90
    # max(P_contra(orig -> cand), P_contra(cand -> orig)) <= max_nli_contradiction
    max_nli_contradiction: float = 0.05

    # --- Stage 4: Perplexity band & downstream ripple (Causal LM) ---
    # Constrain sentence PPL ratio: ppl_ratio_min <= PPL(cand) / PPL(orig) <= ppl_ratio_max
    # Keeping a lower bound prevents collapsing into overly robotic / ultra-low-PPL AI phrasing.
    ppl_ratio_min: float = 0.85
    ppl_ratio_max: float = 1.16
    # For ultra-low-perplexity robotic inputs (GPT-2 PPL < low_ppl_threshold), allow moving up
    # toward natural human perplexity (min_human_ppl_ceiling) instead of staying trapped in the AI PPL band.
    low_ppl_threshold: float = 26.5
    min_human_ppl_ceiling: float = 44.0
    # Maximum mean absolute log-prob shift on the next `ripple_window` tokens downstream
    max_downstream_ripple: float = 0.65
    ripple_window: int = 6

    # --- Stage 5: Syntactic/clause variation & randomized sequential sampling ---
    enable_syntax_variation: bool = True
    max_syntax_edits_per_sentence: int = 4
    neural_syntax_num_candidates: int = 3
    neural_syntax_min_emb: float = 0.88
    neural_syntax_min_nli: float = 0.88
    neural_syntax_ppl_min: float = 0.86
    neural_syntax_ppl_max: float = 1.15
    min_edit_spacing: int = 2  # Minimum token gap between edited positions in a sentence
    max_edit_fraction: float = 0.30  # Cap fraction of alpha words edited per sentence
    # Randomize token traversal order per seed to eliminate positional bias and boost seed diversity
    randomize_edit_order: bool = True
    # Sampling over valid candidates: "uniform" avoids imprinting any single model's bias
    sampling_strategy: str = "uniform"  # "uniform" or "weighted"
    seed: int | None = None

    # Extra domain-specific terms the caller wants to protect
    custom_locked_terms: set[str] = field(default_factory=set)
