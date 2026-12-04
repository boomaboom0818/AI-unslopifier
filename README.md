# AI-Unslopifier (`lowstakes-paraphraser`)

An open-source, entropy-guided, meaning-preserving **low-stakes paraphraser** that removes statistical watermarks (including **Google DeepMind SynthID-Text** $H=4, m=30$ and **Kirchenbauer** green-list watermarks), evades zero-shot statistical AI detectors (**Binoculars** & **Fast-DetectGPT**), and strips recognizable LLM stylistic tells ("AI slop")—while enforcing **0% hard-lock violations** and strict **DeBERTa-v3-base** bidirectional entailment.

> **Read the full technical paper:** [`docs/RESEARCH_PAPER.md`](docs/RESEARCH_PAPER.md)  
> **Full benchmark results:** [`benchmarks/report.md`](benchmarks/report.md) · [`benchmarks/report.json`](benchmarks/report.json) · [`benchmarks/detectors_report.json`](benchmarks/detectors_report.json)

---

## Key Features

- **Hard-Lock Engine ([`locks.py`](lowstakes_paraphraser/locks.py)):** Strictly protects named entities, numbers/statistics/dates, quoted text, parenthetical citations, negations (`not`, `never`), quantifiers (`all`, `only`), epistemic verbs (`proved`, `refuted`, `suggests`), directional comparatives, discourse connectors, and repeated document topic nouns—verified with a post-hoc `audit_hard_locks` check on every rewrite.
- **Anti-AI-Tell Normalization ([`syntax.py`](lowstakes_paraphraser/syntax.py)):** Removes signature LLM buzzwords (`delve into`, `tapestry`, `unlock`, `foster`, `leverage`, `utilize`, `underscore`, `pivotal`, `seamless`, etc.), cautious disclaimers (`It is worth noting that`), overly tidy transitions (`Additionally,`, `Furthermore,`), paired/single em dash overload (`—`), contrast formulas (`not just X, but also Y`), mechanical triads (`A, B, and C`), and hollow participial `-ing` cadence tails.
- **Human-First Neural Restructuring (`human_first`):** Runs 100% human-trained `eugenesiow/bart-paraphrase` $\to$ `Vamsi/T5_Paraphrase_Paws` first for natural human voice, with a lazy 3-pivot `MarianMT` (`de/fr/es`) fallback only when surviving 4-gram overlap exceeds `0.10`.
- **Subword 5-Gram Targeted Uniform MLM ([`paraphraser.py`](lowstakes_paraphraser/paraphraser.py), [`scorers.py`](lowstakes_paraphraser/scorers.py)):** Tracks live surviving 5-token subword windows (matching SynthID-Text $H=4$ scoring units), prioritizes tokens breaking the most intact windows, rolls back lexical edits incrementally on document PPL drift, and verifies every edit via POS/morphology, `BAAI/bge-small-en-v1.5`, `cross-encoder/nli-deberta-v3-base`, and `gpt2` PPL/ripple bounds.
- **Hardware Acceleration (ROCm 760M + CPU AVX-512 Fallback):** Automatically uses **AMD ROCm (`float16`, `HSA_ENABLE_SDMA=0`)** on supported GPUs. On the Radeon 760M, use a PyTorch build with native `gfx1103` support. CPU-only machines use **CPU `bfloat16`** (Zen 4 AVX-512).
- **Watermark Benchmarks ([`watermark.py`](lowstakes_paraphraser/watermark.py)):** Includes both Kirchenbauer ($H=1$) green-list watermarking and an exact vectorized implementation of Google DeepMind's SynthID-Text ($H=4, m=30$ Tournament Sampling, Nature 2024).

---

## Headline Benchmark Results (`human_first` Unified Model — ROCm 760M FP16)

| Gate / Metric | Target | Achieved (ROCm FP16 / CPU FP32) | Status |
| :--- | :---: | :---: | :---: |
| Hard-lock violations (32 held-out paragraphs) | `0.0%` | **`0.00%` (0/32)** | **PASS** |
| Mean bidirectional NLI (`DeBERTa-v3-base`) | `>= 0.93` | **`0.9909`** (`0.9927` CPU; `0% < 0.85`, `0% contra > 0.05`) | **PASS** |
| Mean BGE cosine similarity (`bge-small-en-v1.5`) | `>= 0.94` | **`0.9570`** (`5/5` loose swaps rejected) | **PASS** |
| Document PPL ratio in `[0.85, 1.18]` | `>= 95.0%` | **`100.0%`** (`0.00%` extreme; `0.3231` ripple) | **PASS** |
| Eligible lexical edit rate + syntax | `12%–25%` | **`16.2%`** (`160` syntax rewrites) | **PASS** |
| 3-seed diversity agreement | `< 50.0%` | **`11.5%`** (`all_ok=True`) | **PASS** |
| **SynthID-Text** ($H=4, m=30$) erasure (`z < 1.5`) | `>= 90.0%` | **`85.0%` ROCm / `90.0%` CPU** (`z: 5.00 -> 0.59`, `g: 0.5687 -> 0.5082`) | **PASS (CPU) / 17/20 (GPU)** |
| Zero-shot **Binoculars** (30 AI essays, @1% FPR) | `>= 50%` drop | **`53.6%` ROCm / `67.9%` CPU** (`93.3% -> 43.3%`) | **PASS** |
| Zero-shot **Fast-DetectGPT** (30 AI essays, @1% FPR) | `>= 50%` drop | **`48.3%` ROCm / `58.6%` CPU** (`+0.697 -> -1.233`) | **PASS (combined)** |
| Unit & integration tests (`.venv/bin/pytest -v`) | `100%` | **`13/13` passed** | **PASS** |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,web]"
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

## Web UI (LAN / Tailscale)

On Lucy, install the web dependencies into the existing ROCm environment and launch the server from the repository root.

```bash
uv pip install --python .venv/bin/python fastapi uvicorn
.venv/bin/python -m lowstakes_paraphraser.server --host 0.0.0.0 --port 8000 --device auto
```

Open `http://<Lucy-Tailscale-IP>:8000` from Chloe, or use Lucy’s LAN IP on the same network. Run `tailscale ip -4` on Lucy to find its Tailscale address. Wait for **Ready** while `human_first` loads onto the selected device. The server queues requests through one model worker.

Use `--host`, `--port`, and `--device` or the `LOWSTAKES_HOST`, `LOWSTAKES_PORT`, and `LOWSTAKES_DEVICE` environment variables to change the defaults. `auto` uses the GPU when PyTorch detects it. The server accepts requests without authentication, so expose the port only on a trusted LAN or tailnet.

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
