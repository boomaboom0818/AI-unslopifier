# lowstakes-paraphraser

Entropy-guided, meaning-preserving low-stakes text paraphraser (and adversarial data generator for training an AI text detector).

## Architecture
- **Hard-Lock Engine (`lowstakes_paraphraser/locks.py`):** Protects named entities, numbers, quotes, parenthetical citations, logical/epistemic words (`not`, `proved`, `suggests`, etc.), comparatives, and repeated document topic nouns.
- **Bidirectional MLM (`roberta-base`):** Proposes context-fitting single-word candidates and measures bidirectional token entropy.
- **Bidirectional NLI (`cross-encoder/nli-deberta-v3-small`):** Enforces mutual entailment against the original sentence to prevent meaning drift.
- **Causal PPL & Ripple (`gpt2`):** Keeps edits inside a natural perplexity band and bounds downstream log-prob ripple.
- **Uniform Sampling:** Samples uniformly across all valid candidates to avoid imprinting any single model's token bias.

## Quickstart
```bash
.venv/bin/lowstakes --diagnose --text "The weather today was cold and overcast, making the long walk across campus feel unusually quiet."
.venv/bin/pytest -v
```
