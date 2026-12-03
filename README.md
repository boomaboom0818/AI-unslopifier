# AI-Unslopifier (`lowstakes-paraphraser`)

An open-source, entropy-guided, meaning-preserving **low-stakes paraphraser** that removes statistical watermarks (including **Google DeepMind SynthID-Text** $H=4, m=30$ and **Kirchenbauer** green-list watermarks), evades zero-shot statistical AI detectors (**Binoculars** & **Fast-DetectGPT**), and strips recognizable LLM stylistic tells ("AI slop")—while enforcing **0% hard-lock violations** and strict **DeBERTa-v3-base** bidirectional entailment.

> **Read the full technical paper:** [`docs/RESEARCH_PAPER.md`](docs/RESEARCH_PAPER.md)  
> **Full benchmark results:** [`benchmarks/report.md`](benchmarks/report.md) · [`benchmarks/report.json`](benchmarks/report.json) · [`benchmarks/detectors_report.json`](benchmarks/detectors_report.json)

---

## Key Features

- **Hard-Lock Engine ([`locks.py`](lowstakes_paraphraser/locks.py)):** Strictly protects named entities, numbers/statistics/dates, quoted text, parenthetical citations, negations (`not`, `never`), quantifiers (`all`, `only`), epistemic verbs (`proved`, `refuted`, `suggests`), directional comparatives, discourse connectors, and repeated document topic nouns—verified with a post-hoc `audit_hard_locks` check on every rewrite.
- **Anti-AI-Tell Normalization ([`syntax.py`](lowstakes_paraphraser/syntax.py)):** Removes signature LLM buzzwords (`delve into`, `tapestry`, `unlock`, `foster`, `leverage`, `utilize`, `underscore`, `pivotal`, `seamless`, etc.), cautious disclaimers (`It is worth noting that`), overly tidy transitions (`Additionally,`, `Furthermore,`), paired/single em dash overload (`—`), contrast formulas (`not just X, but also Y`), mechanical triads (`A, B, and C`), and hollow participial `-ing` cadence tails.
- **Human-First Neural Restructuring (`human_first`):** Runs 100% human-trained `eugenesiow/bart-paraphrase` $\to$ `Vamsi/T5_Paraphrase_Paws` first for natural human voice, with a lazy 3-pivot `MarianMT` (`de/fr/es`) fallback only when surviving bigram overlap remains $> 0.35$.
- **3-Tier Uniform MLM Resampling ([`paraphraser.py`](lowstakes_paraphraser/paraphraser.py), [`scorers.py`](lowstakes_paraphraser/scorers.py)):** Prioritizes untouched 4-grams, then untouched bigrams, then remaining eligible tokens using `roberta-base`, gated by POS/morphology agreement, `BAAI/bge-small-en-v1.5` sentence + token-span cosine similarity, `cross-encoder/nli-deberta-v3-base` bidirectional NLI & contradiction bounds, `gpt2` causal perplexity & downstream log-prob ripple, and an adaptive human-perplexity floor for ultra-low-PPL AI drafts.
- **Watermark Benchmarks ([`watermark.py`](lowstakes_paraphraser/watermark.py)):** Includes both Kirchenbauer ($H=1$) green-list watermarking and an exact vectorized implementation of Google DeepMind's SynthID-Text ($H=4, m=30$ Tournament Sampling, Nature 2024).

---

## Headline Benchmark Results (`human_first` Unified Model)

| Gate / Metric | Target | Achieved | Status |
| :--- | :---: | :---: | :---: |
| Hard-lock violations (32 held-out paragraphs) | `0.0%` | **`0.00%` (0/32)** | **PASS** |
| Mean bidirectional NLI (`DeBERTa-v3-base`) | `>= 0.93` | **`0.9939`** (`0% < 0.85`, `0% contra > 0.05`) | **PASS** |
| Mean BGE cosine similarity (`bge-small-en-v1.5`) | `>= 0.94` | **`0.9514`** (`5/5` loose swaps rejected) | **PASS** |
| Document PPL ratio in `[0.85, 1.18]` | `>= 95.0%` | **`100.0%`** (`0.00%` extreme; `0.2916` ripple) | **PASS** |
| Eligible lexical edit rate + syntax | `12%–25%` | **`18.8%`** (`173` syntax rewrites) | **PASS** |
| 3-seed diversity agreement | `< 50.0%` | **`15.5%`** (`all_ok=True`) | **PASS** |
| Zero-shot **Binoculars** (30 AI essays, @1% FPR) | `>= 50%` drop | **`71.4%` drop** (`93.3% -> 26.7%`) | **PASS** |
| Zero-shot **Fast-DetectGPT** (30 AI essays, @1% FPR) | `>= 50%` drop | **`62.1%` drop** (`96.7% -> 36.7%`) | **PASS** |
| **SynthID-Text** ($H=4, m=30$) mean $z$-score | `z < 1.5` | **`z: 5.00 -> 0.45`** (`g: 0.5687 -> 0.5056`, **91.0% mean drop**) | See paper |
| Unit & integration tests (`.venv/bin/pytest -v`) | `100%` | **`13/13` passed** | **PASS** |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m spacy download en_core_web_sm

# Run unit & integration tests
.venv/bin/pytest -v

# Paraphrase with full token & syntax diagnostics
.venv/bin/lowstakes --diagnose --text "It is worth noting that modern teams delve into analytics—often across silos—to unlock not just speed, but also reliability."

# JSON output mode
.venv/bin/lowstakes --json --seed 42 --text "The randomized clinical trial did not prove that the new treatment reduced mortality by 15 percent (Patel et al., 2024)."

# Run full evaluation & external detector benchmarks
PYTHONPATH=. .venv/bin/python -u scripts/eval_paraphraser.py
PYTHONPATH=. .venv/bin/python -u scripts/eval_detectors.py
```

## Project Layout

```text
├── docs/
│   └── RESEARCH_PAPER.md          # Full research paper, math, ablations & findings
├── lowstakes_paraphraser/
│   ├── config.py                  # Hyperparameters & model IDs (default: human_first)
│   ├── locks.py                   # Hard-lock engine & audit_hard_locks verifier
│   ├── syntax.py                  # Anti-AI-tell cleanup + BART/PAWS-T5/MarianMT rewriter
│   ├── scorers.py                 # MLM, BGE embedding, DeBERTa NLI, GPT-2 PPL & ripple
│   ├── paraphraser.py             # Main sequential multi-stage pipeline
│   ├── watermark.py               # Kirchenbauer (H=1) & SynthID-Text (H=4, m=30)
│   └── cli.py                     # CLI (--diagnose, --json, --no-syntax, --seed)
├── benchmarks/
│   ├── eval_corpus.py             # 32-paragraph multi-domain held-out evaluation suite
│   ├── report.md / report.json    # Saved Phase 1 evaluation report
│   └── detectors_report.json      # Saved Gate 6 external detector report
├── scripts/
│   ├── eval_paraphraser.py        # Full Phase 1 benchmark runner
│   └── eval_detectors.py          # Gate 6 external AI detector benchmark runner
└── tests/
    └── test_paraphraser.py        # 13 unit & integration tests
```
