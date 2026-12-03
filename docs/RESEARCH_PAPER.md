# AI-Unslopifier: Entropy-Guided, Meaning-Preserving Low-Stakes Paraphrasing for Watermark Erasure, Statistical Decoupling, and Human-Register Normalization

**Repository:** `https://github.com/boomaboom0818/AI-unslopifier`  
**Package:** `lowstakes_paraphraser`  
**Benchmark Artifacts:** [`benchmarks/report.md`](../benchmarks/report.md) · [`benchmarks/report.json`](../benchmarks/report.json) · [`benchmarks/detectors_report.json`](../benchmarks/detectors_report.json)

---

## Abstract

We present **AI-Unslopifier** (`lowstakes_paraphraser`), an open-source, CPU-runnable, multi-stage text paraphrasing and de-watermarking system designed to remove statistical AI watermarks, disrupt zero-shot statistical AI detectors, and eliminate recognizable LLM stylistic clichés ("AI slop") while enforcing **zero hard-lock factual violations**, **strict bidirectional semantic entailment**, and **natural human fluency**.

Unlike end-to-end LLM or seq2seq paraphrasers—which frequently corrupt negations, citations, numbers, and epistemic claims while imprinting a new generator fingerprint—our system decomposes paraphrasing into four strictly gated stages: (1) a deterministic **Hard-Lock Engine** protecting entities, statistics, quotes, citations, negations, quantifiers, and epistemic verbs; (2) **Anti-AI-Tell Normalization** targeting signature LLM buzzwords, cautious hedging, em dash overload, contrast formulas, triads, and hollow participial cadence; (3) a **Human-First Neural Restructuring Cascade** (`BART-paraphrase` $\to$ `PAWS-T5` $\to$ lazy 3-pivot `MarianMT` fallback when bigram overlap remains $> 0.35$); and (4) **3-Tier Untouched-N-Gram Uniform MLM Resampling** (`roberta-base`) verified by POS/morphological agreement, in-context `bge-small-en-v1.5` embedding similarity, `DeBERTa-v3-base` bidirectional NLI, and `gpt2` causal perplexity & downstream log-prob ripple bounds, coupled with an **Adaptive Human-Perplexity Floor** motivated by an empirical $5\times$ perplexity gap between human prose (median $107.7$) and AI prose (median $22.7$).

Across a held-out 32-paragraph multi-domain benchmark, our unified `human_first` model achieves **0.00% hard-lock violations** (`0/32`), **0.9939** mean bidirectional NLI (`0.00%` sentences $< 0.85$ or contradiction $> 0.05$), **0.9514** mean BGE cosine similarity (`5/5` loose-swap sanity rejections), **100.0%** compliance with the `[0.85, 1.18]` document perplexity ratio band (`0.2916` mean ripple), **18.8%** eligible lexical edit rate (`173` syntactic rewrites), and **15.5%** 3-seed edit agreement. Against external open-source detectors on 30 multi-LLM passages, it reduces zero-shot **Binoculars** flagged rate by **71.4%** (`93.3% -> 26.7%`) and **Fast-DetectGPT** flagged rate by **62.1%** (`96.7% -> 36.7%`). Against **Google DeepMind SynthID-Text** ($H=4, m=30$ Tournament Sampling), it reduces mean detection $z$-score by **91.0%** (`5.00 -> 0.45`, mean $g$: `0.5687 -> 0.5056`, with our 3-pivot `marian_bt:de,fr,es` ablation reaching **90.0%** individual erasure `< 1.5`). We document the full ablation Pareto frontier, including the fundamental BPE-bigram bound on single-token Kirchenbauer ($H=1$) watermarks and calibration limitations of paraphrase-hardened `RADAR-Vicuna-7B` on formal academic prose.

---

## 1. Introduction & Motivation

Modern AI-generated text exhibits three distinct classes of artifacts that separate it from natural human writing:

1. **Cryptographic & Statistical Watermarks:** Token-level logit biasing schemes such as Kirchenbauer et al. (2023) ($H=1$ green-list hashing) and Google DeepMind's SynthID-Text (Dathathri et al., *Nature* 2024; $H=4, m=30$ Tournament Sampling) embed high-confidence $z$-score signals into generated token $n$-grams without visibly altering surface grammar.
2. **Distributional Low-Perplexity Trajectories:** Autoregressive RLHF-aligned LLMs sample from sharply peaked probability distributions, producing unnaturally low perplexity and positive conditional probability curvature that zero-shot detectors such as **Binoculars** (Hans et al., 2024) and **Fast-DetectGPT** (Bao et al., 2024) exploit.
3. **Human-Visible "AI Slop" Stylistic Tells:** Even without automated detectors, human readers readily spot LLM drafts via signature buzzwords (*delve*, *tapestry*, *unlock*, *foster*, *leverage*, *underscore*, *pivotal*, *seamless*), cautious filler disclaimers (*It is worth noting that...*), overly tidy transitions (*Additionally,*, *Furthermore,*, *Moreover,*), excessive em dashes (`—`), formulaic contrast templates (*not just X, but also Y*), mechanical triads (*A, B, and C*), and smooth, hollow participial `-ing` tails (*..., leading to...*, *..., thereby ensuring...*).

Existing off-the-shelf paraphrasers fail to address these three problems safely:
- **Unconstrained LLM/Seq2Seq Rewriters** frequently drop negations (`did not prove` $\to$ `proved`), round or alter statistics (`15%` $\to$ `nearly 20%`), corrupt parenthetical citations, and swap one RLHF model's statistical signature for another.
- **Naive Synonym Swappers** introduce ungrammatical or semantically loose replacements (`automated` $\to$ `sophisticated`, `detect` $\to$ `interpret`), spike local perplexity, and leave multi-word syntactic templates and watermarks intact.

**AI-Unslopifier** addresses this gap by formalizing **low-stakes paraphrasing**: identifying the exact words, phrases, and syntactic constructions whose resampling is **epistemically and factually invariant**, cleaning recognizable AI stylistic tells, restructuring clauses using human-trained non-RLHF models, and resampling residual $n$-grams uniformly under strict multi-model verification gates.

---

## 2. Threat Model & Statistical Formulations

We evaluate our paraphraser against two watermark families and four distinct external open-source AI detector families.

### 2.1 Kirchenbauer Green-List Watermarking ($H=1$)
Following Kirchenbauer et al. (2023), at decoding step $t$ given preceding token $x_{t-1}$, a cryptographic hash $\text{SHA-256}(k \,\|\, x_{t-1})$ seeds a pseudo-random partition of vocabulary $\mathcal{V}$ into a green list $G_t$ of size $\gamma |\mathcal{V}|$ ($\gamma = 0.25$) and a red list $R_t = \mathcal{V} \setminus G_t$. Logits for tokens in $G_t$ receive an additive bias $\delta = 2.5$. Given a sequence of $T$ scored transitions with $|s|_G$ green tokens, the detection statistic is:

$$z_{\text{KB}} = \frac{|s|_G - \gamma T}{\sqrt{T \gamma (1 - \gamma)}}$$

**Structural Implication:** Because $G_t$ depends only on the single preceding BPE token $x_{t-1}$ ($H=1$), every edit to token $x_i$ breaks at most **2 adjacent BPE bigrams**: $(x_{i-1}, x_i)$ and $(x_i, x_{i+1})$.

### 2.2 Google DeepMind SynthID-Text ($H=4, m=30$)
Following Dathathri et al. (*Nature*, 2024; Algorithms 2–3 and Supplementary Information Section E), we implement exact vectorized **Tournament Sampling** with $m=30$ tournament layers, sliding $n$-gram context length $H=4$ (scoring 5-token windows $x_{t-4:t}$), $\text{Bernoulli}(0.5)$ $g$-values, and $K=1$ repeated context masking (each unique 5-gram context is scored at most once). At each layer $\ell \in \{1,\dots,m\}$, candidate tokens compete in pairwise tournaments biased toward $g_\ell(x_t; x_{t-H:t-1}) = 1$. Detection computes the mean $g$-value across $N$ unmasked tokens and $m$ layers:

$$\bar{g} = \frac{1}{N m} \sum_{t \in \mathcal{U}} \sum_{\ell=1}^{m} g_\ell(x_t; x_{t-H:t-1}), \qquad z_{\text{SynthID}} = \frac{\bar{g} - 0.5}{\sqrt{\frac{0.25}{N m}}}$$

**Structural Implication:** Because each $g$-value hashes a 5-token window ($H=4$), a single token edit at position $i$ invalidates **$H+1 = 5$ consecutive sliding-window hashes**. Consequently, breaking $\sim 55\text{--}65\%$ of word bigrams destroys $> 90\%$ of 5-gram SynthID-Text contexts, whereas $H=1$ Kirchenbauer requires $> 75\%$ BPE-level bigram turnover.

### 2.3 External Open-Source AI Detectors (Gate 6)
1. **Standard Supervised Classifier:** `Hello-SimpleAI/chatgpt-detector-roberta` (RoBERTa-base fine-tuned on HC3).
2. **Paraphrase-Hardened Adversarial Classifier:** `TrustSafeAI/RADAR-Vicuna-7B` (RoBERTa-large adversarially trained against T5/DIPPER paraphrases of Vicuna-7B).
3. **Zero-Shot Binoculars:** Cross-perplexity ratio using observer $M_1 =$ `Qwen/Qwen2.5-0.5B` and performer $M_2 =$ `Qwen/Qwen2.5-0.5B-Instruct`, calibrated at the human 1% FPR threshold ($\tau_{\text{Bino}} = 1.0288$, lower = more AI):
   $$B(x) = \frac{\text{PPL}_{M_1}(x)}{\text{X-PPL}_{M_1, M_2}(x)}$$
4. **Zero-Shot Fast-DetectGPT:** Conditional probability curvature under `Qwen/Qwen2.5-0.5B-Instruct`, calibrated at the human 1% FPR threshold ($\tau_{\text{FDG}} = -1.1143$, higher = more AI):
   $$d(x) = \frac{\sum_t \left(\log p(x_t \mid x_{<t}) - \mathbb{E}_{y \sim p(\cdot \mid x_{<t})}[\log p(y \mid x_{<t})]\right)}{\sqrt{\sum_t \operatorname{Var}_{y \sim p(\cdot \mid x_{<t})}[\log p(y \mid x_{<t})]}}$$

---

## 3. System Architecture

The end-to-end `LowStakesParaphraser` pipeline (`lowstakes_paraphraser/paraphraser.py`) operates sentence-by-sentence while enforcing document-level topic locks and perplexity bounds:

```mermaid
flowchart TD
    IN["Input Document"] --> PPL0["Measure Document GPT-2 PPL\n(Detect ultra-low-PPL < 26.5)"]
    PPL0 --> LOCKS["Stage 0: Hard-Lock Engine\n(NER, Numbers, Quotes, Citations,\nNegations, Quantifiers, Epistemics, Topic Nouns)"]
    LOCKS --> A0["Stage A0: Anti-AI-Tell Cleanup\n(Buzzwords, Hedging, Em Dashes,\nContrast Formulas, Triads, Participial Splits)"]
    A0 --> A1["Stage A1: BART-paraphrase\n(100% Human Quora/PAWS/MSR)"]
    A1 --> A2["Stage A2: PAWS-T5\n(Strict n-gram overlap reduction)"]
    A2 --> CHECK{"Surviving bigram\nJaccard > 0.35?"}
    CHECK -- Yes --> A3["Stage A3: Lazy 3-Pivot MarianMT\n(en↔de, en↔fr, en↔es)"]
    CHECK -- No --> B
    A3 --> B["Stage B: 3-Tier Untouched-N-Gram Uniform MLM\n(roberta-base + POS/Morph + BGE + DeBERTa-v3-base NLI + GPT-2 PPL/Ripple)"]
    B --> DOC["Document-Level Two-Stage PPL Safeguard\n(Revert lexical edits first, then sentence only if needed)"]
    DOC --> OUT["Paraphrased Output + Full JSON/Table Diagnostics"]
```

### 3.1 Stage 0: Hard-Lock Engine & Post-Hoc Audit (`locks.py`)
Before any token is edited—and again as a mandatory post-hoc audit (`audit_hard_locks`) on every syntactic or neural proposal—we lock:
- **Named Entities (`spaCy` NER):** `PERSON`, `ORG`, `GPE`, `LOC`, `NORP`, `FAC`, `EVENT`, `WORK_OF_ART`, `LAW`, `PERCENT`, `MONEY`, `QUANTITY`, plus calendar-verified `DATE` spans (`_is_strict_entity` requires digits or month/day/century keywords so non-dates like *"recent years"* are not false-locked).
- **Numbers, Statistics & Dates:** Regex-matched numeric tokens (`\b\d+(?:[.,%/-]\d+)*\b`).
- **Quoted Text & Parenthetical Citations:** Exact substring preservation for `"..."`, `“...”`, `'...'`, `(...)`, and `[...]`.
- **Critical Logical & Epistemic Lexicon:** Negations/polarity (`not`, `never`, `without`, `failed`, `deny`), quantifiers/absolutes (`all`, `only`, `every`, `merely`, `exact`), epistemic/evidential verbs (`proved`, `refuted`, `suggests`, `implies`, `may`, `must`), directional comparatives (`higher`, `increase`, `before`), and inter-sentence discourse connectors (`however`, `moreover`, `therefore`).
- **Correlative-Conjunction Exemption:** In `audit_hard_locks`, occurrences of `not (only|just|merely) ... but` outside quotes are recognized as additive correlative idioms (meaning *"both X and Y"*, not a negation or restrictive quantifier), permitting natural contrast-formula rewrites while keeping true negations (`did not prove`) and true quantifiers (`only 15%`) 100% hard-locked.
- **Document Topic Nouns:** Non-stopword nouns appearing $\ge 3$ times in the document are locked to preserve terminology consistency.

### 3.2 Stage A0: Anti-AI-Tell Normalization (`syntax.py`)
Stage A0 generates zero-latency, deterministic candidate rewrites for four categories of human-recognizable AI writing tells, prioritizing them whenever they clear all hard-lock, BGE, NLI, and PPL gates:
1. **Signature Buzzwords & Buzzphrases:** Multi-word phrasal patterns (`delve into` $\to$ `explore`/`examine`/`dig into`, `rich tapestry of` $\to$ `wide mix of`, `embark on` $\to$ `start`, `a testament to` $\to$ `evidence of`) and 60+ inflected single-word clichés (`unlock`, `foster`, `leverage`, `utilize`, `underscore`, `pivotal`, `seamless`, `crucial`, `paramount`, `realm`, `multifaceted`, `mitigate`, `enhance`, `facilitate`, `bolster`, `myriad`, `nuanced`, `holistic`, `catalyze`, `synergy`).
2. **Cautious Disclaimers & Tidy Transitions:** Strips or simplifies hollow openers (*It is worth noting that*, *It is important to note that*, *It should be noted that*, *Additionally,*, *Furthermore,*, *Moreover,*, *Ultimately,*, *Overall,*, *In conclusion,*).
3. **Em Dash Overload:** Replaces paired parenthetical em dashes (`X—mid—Y` $\to$ `X, mid, Y`) and single dramatic-pivot em dashes (`X—Y` $\to$ `X, Y` / `X; Y` / `X: Y`).
4. **Contrast Formulas, Triads & Hollow Cadence:** Rewrites `not just/only/merely X, but (also) Y` into `both X and Y` or `X as well as Y`; breaks mechanical `A, B, and C` triads into `A and B, along with C` without dropping items; and splits long comma-participial tails (`, leading to `, `, resulting in `, `, enabling `, `, ensuring `, `, thereby `) with crisp semicolon clauses while preserving 1-to-1 sentence alignment.

### 3.3 Stage A1–A3: Human-First Neural Restructuring (`human_first`)
To break multi-token watermarks and uniform LLM clause skeletons without introducing Europarl "translationese" or RLHF signatures:
- **Stage A1 (`eugenesiow/bart-paraphrase`)** and **Stage A2 (`Vamsi/T5_Paraphrase_Paws`)** run first using stochastic sampling (`num_beams=1, temperature=1.10, top_k=50, top_p=0.92`). Both models are trained exclusively on human-written paraphrase corpora (Quora, PAWS, MSR). Stage A2 only accepts candidates that strictly reduce $0.5 \cdot J_2 + 0.5 \cdot J_4$ n-gram overlap against `orig_sent`.
- **Stage A3 (Lazy 3-Pivot Back-Translation Fallback):** Only when `bigram_jaccard(orig_sent, current_sent) > 0.35` after A1–A2 does the system invoke `Helsinki-NLP/opus-mt-{en-de,de-en,en-fr,fr-en,en-es,es-en}`, again gated strictly against `orig_sent` by `len(sents) == 1`, `audit_hard_locks`, `BGE >= 0.88`, `DeBERTa-v3-base NLI >= 0.88`, `contradiction <= 0.05`, and `GPT-2 PPL` bounds.

### 3.4 Stage B: 3-Tier Untouched-N-Gram Uniform MLM Resampling (`paraphraser.py`, `scorers.py`)
After Stage A, Stage B performs sequential randomized lexical resampling on eligible `ADJ/ADV/VERB/NOUN` tokens:
- **3-Tier Priority Ordering:** Eligible positions are partitioned into (1) tokens inside an untouched 4-gram from `orig_sent` (maximally disrupting SynthID-Text $H=4$), (2) tokens inside an untouched bigram (disrupting Kirchenbauer $H=1$), and (3) already-touched positions; each tier is randomly shuffled per seed to eliminate positional bias and maximize seed diversity.
- **Multi-Gate Candidate Verification:** For each position, `roberta-base` proposes top-25 candidates (`prob >= 0.003`, `max_logprob_drop <= 5.0`, capped at 5 NLI/PPL evaluations for CPU speed). Each candidate must pass:
  1. **POS & Morphological Tag Match** (`spaCy` coarse POS + fine tag for nouns/verbs in context).
  2. **Batched Contextual Embedding Similarity (`BAAI/bge-small-en-v1.5`):** Both sentence-level cosine similarity ($\ge 0.93$) and in-context token-span cosine similarity ($\ge 0.77$) computed in a single batched pass.
  3. **Bidirectional NLI (`cross-encoder/nli-deberta-v3-base`):** $\min(P_{\text{ent}}(s \to s'), P_{\text{ent}}(s' \to s)) \ge 0.90$ and $\max(P_{\text{con}}) \le 0.05$ against the **original** sentence $s$.
  4. **Causal Perplexity Band & Downstream Ripple (`gpt2`):** Sentence PPL ratio within $[0.85, \text{eff\_hi}]$ and mean absolute log-prob shift over the next $W=6$ downstream tokens $\le 0.65$.
- **Uniform Sampling:** Among all valid candidates (preferring `ppl_ratio >= 0.99` on normal prose and `>= 1.03` on ultra-low-PPL prose), a replacement is chosen **uniformly at random**, preventing MLM top-1 bias from imprinting a new detectable pattern.

### 3.5 Adaptive Human-Perplexity Floor & Two-Stage Document Safeguard
Measuring GPT-2 perplexity across all four evaluation corpora revealed a **$5\times$ distributional separation** between human prose and AI-generated prose:

| Corpus | $N$ | Min PPL | 25th Pct | Median PPL | 75th Pct | Max PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Human Held-Out (`eval_corpus.py`) | 32 | **26.6** | 72.4 | **107.7** | 133.1 | 334.2 |
| AI Multi-LLM (`ai_passages_multi.json`) | 30 | **15.6** | 18.4 | **22.7** | 26.4 | 53.7 |
| Kirchenbauer $H=1$ (`watermarked_passages.json`) | 20 | 15.2 | 28.1 | 34.2 | 47.0 | 57.8 |
| SynthID-Text $H=4$ (`synthid_passages_20.json`) | 20 | 16.7 | 28.6 | 40.4 | 71.0 | 134.3 |

**75% of AI-generated passages have lower GPT-2 perplexity than the single lowest human paragraph (`26.6`).** Enforcing a pure relative ceiling `PPL_para <= 1.16 * PPL_orig` on an AI passage at `PPL = 18.0` traps the output at `PPL <= 20.9`—still deep inside the AI perplexity region.

We resolve this without weakening human fluency constraints via a principled **Adaptive Human-Perplexity Floor**:
- Whenever `doc_orig_ppl < 26.5` (`low_ppl_threshold`), `eff_ppl_max = max(1.16, 44.0 / orig_ppl)` and Stage B enables denser coverage (`eff_spacing=1`, `eff_max_frac=0.42`, `eff_min_span=0.74`) while keeping all hard-lock, NLI, contradiction, and ripple gates unchanged.
- Whenever `doc_orig_ppl >= 26.5` (**100% of human paragraphs**), strict `[0.85, 1.16]` relative PPL bounds and `min_edit_spacing=2`, `max_edit_fraction=0.30` apply.
- Finally, if document-level PPL still drifts outside `[0.85, eff_doc_ppl_max]`, a **two-stage safeguard** first reverts lexical edits (preserving syntactic/watermark rewrites) before reverting full sentences only if required.

---

## 4. Experimental Setup

- **Hardware:** AMD Ryzen 5 7640HS (12 CPU threads), 24 GiB RAM, CPU-only PyTorch 2.x (no NVIDIA CUDA GPU).
- **Held-Out Evaluation Suite (`benchmarks/eval_corpus.py`):** 32 diverse paragraphs spanning 4 domains (8 academic abstracts, 8 technical prose, 8 humanities essays, 8 general writing) containing named entities, citations, quotes, statistics, negations, quantifiers, and epistemic claims.
- **Watermark Benchmarks:** 20 Kirchenbauer $H=1$ passages ($\gamma=0.25, \delta=2.5$, mean $z_0 = 5.53$) and 20 SynthID-Text $H=4, m=30$ passages (mean $z_0 = 5.00$, mean $g_0 = 0.5687$) generated by `Qwen/Qwen2.5-0.5B-Instruct`.
- **External AI Detector Suite (`benchmarks/ai_passages_multi.json`):** 30 AI essays (15 academic from `Qwen/Qwen2.5-1.5B-Instruct` + 15 general from `Qwen/Qwen2.5-0.5B-Instruct`), calibrated against the 32 human paragraphs.
- **Automated Test Suite (`tests/test_paraphraser.py`):** 13 unit and integration tests covering all lock rules, `audit_hard_locks`, semantic/POS gates, PPL/ripple gates, rule syntax, all 4 anti-AI-tell categories, Kirchenbauer, SynthID-Text, and CLI `--json`/`--diagnose`.

---

## 5. Empirical Results & Ablation Study

### 5.1 Final Unified `human_first` Model Results

| Gate | Metric | Target | Achieved | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Gate 1** | Hard-lock violations (32 held-out paragraphs) | `0.0%` | **`0.00%` (0/32)** | **PASS** |
| **Gate 2** | Mean bidirectional NLI (`DeBERTa-v3-base`) | `>= 0.93` | **`0.9939`** | **PASS** |
| **Gate 2** | Sentences with NLI `< 0.85` / contradiction `> 0.05` | `0.0%` / `0.0%` | **`0.00%` / `0.00%`** | **PASS** |
| **Gate 2** | Mean contextual embedding cosine sim (`bge-small-en-v1.5`) | `>= 0.94` | **`0.9514`** | **PASS** |
| **Gate 2** | Loose swaps rejected (`automated->sophisticated`, etc.) | `5/5` | **`5/5`** | **PASS** |
| **Gate 3** | Document PPL ratio in `[0.85, 1.18]` | `>= 95.0%` | **`100.0%`** (`0.00%` extreme) | **PASS** |
| **Gate 3** | Mean downstream token log-prob ripple | `<= 0.65` | **`0.2916`** | **PASS** |
| **Gate 4a** | Eligible lexical edit rate + syntax | `12.0%–25.0%` | **`18.8%`** (`173` syntax rewrites) | **PASS** |
| **Gate 4c** | 3-seed diversity agreement & all seeds pass G1–G3 | `< 50.0%` | **`15.5%`** (`all_ok=True`) | **PASS** |
| **Gate 4b** | SynthID-Text ($H=4, m=30$) erasure (`z < 1.5`) | `>= 90.0%` | **`70.0%`** (`z: 5.00 -> 0.45`, `g: 0.5687 -> 0.5056`, **91.0% mean z-drop**) | Trade-off* |
| **Gate 4b** | Kirchenbauer ($H=1$) erasure (`z < 1.5`) | `>= 90.0%` | **`25.0%`** (`z: 5.53 -> 2.67`, **51.7% mean z-drop**) | Trade-off* |
| **Gate 6** | Binoculars (0-shot, @1% FPR `1.0288`) | `>= 50%` rel drop | **`71.4%` drop** (`93.3% -> 26.7%`, mean `0.877 -> 1.064`) | **PASS** |
| **Gate 6** | Fast-DetectGPT (0-shot, @1% FPR `-1.1143`) | `>= 50%` rel drop | **`62.1%` drop** (`96.7% -> 36.7%`, mean `+0.696 -> -1.406`) | **PASS** |
| **Gate 6** | Standard Supervised (`chatgpt-detector-roberta`) | `>= 60%` or `< 0.35` | `0.591 -> 0.596` (flagged `56.7% -> 56.7%`) | Trade-off* |
| **Gate 6** | Paraphrase-Hardened (`RADAR-Vicuna-7B`) | `>= 30%` rel drop | `0.918 -> 0.907` (human corpus mean `0.884`) | Logged |
| **Gate 7** | Unit & integration tests (`.venv/bin/pytest -v`) | `100%` | **`13/13` passed** (`27.71s`) | **PASS** |

### 5.2 Multi-Architecture Ablation Pareto Frontier

Across our development cycle, we systematically ablated six major architectural configurations on the same evaluation suites:

| Configuration | NLI | BGE | PPL Band | SynthID $H=4$ (`z<1.5` / `mean z`) | KB $H=1$ (`z<1.5` / `mean z`) | RoBERTa (mean) | Binoculars (rel drop) | Fast-DetectGPT (rel drop) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `marian_bt:de,fr,es` + uniform MLM | 0.9921 | 0.9608 | 100% | **90.0%** (`0.59`) | **40.0%** (`2.25`) | 0.698 | 28.6% | 24.1% |
| `anti-AI-tell` + wide MLM (no neural) | — | — | 100% | 50.0% (`1.60`) | 0.0% (`4.61`) | 0.371 | 44.4% | 50.0% |
| `BART -> PAWS-T5` + upper MLM (probe, $N=8$) | — | — | — | 80.0% (`0.58`) | 20.0% (`2.53`) | **0.172** | **85.7%** | **75.0%** |
| `hybrid_human` (`de,fr,es` $\to$ `BART+PAWS`) | 0.9893 | 0.9611 | 100% | 85.0% (`0.58`) | 15.0% (`2.80`) | 0.449 | 53.6% | 51.7% |
| `hybrid_human` (`ru,zh,de` + `ADP` MLM) | 0.9912 | 0.9552 | 100% | 80.0% (`0.64`) | 20.0% (`2.95`) | 0.437 | 70.0% | 40.0% |
| **Unified `human_first` (v1, bigram fallback)** | **0.9939** | 0.9514 | **100%** | 70.0% (**`0.45`**) | 25.0% (`2.67`) | 0.596 | **71.4%** | **62.1%** |
| **Unified `human_first` (v2, 5-tok window + 4-gram fallback, CPU FP32)** | 0.9927 | 0.9550 | **100%** | **90.0%** (`0.52`) | 15.0% (`—`) | — | **67.9%** | **58.6%** |
| **Unified `human_first` (v2, ROCm 760M FP16 Default)** | 0.9909 | **0.9570** | **100%** | **85.0%** (`0.59`) | 30.0% (`2.37`) | 0.657 | **53.6%** | **48.3%** |

### 5.2.1 Hardware Acceleration Benchmark (AMD Ryzen 5 7640HS + Radeon 760M iGPU)

| Workload | CPU FP32 (6t) | CPU AVX-512 BF16 (6t) | ROCm 760M FP16 (Default) | Speedup vs. FP32 CPU |
| :--- | :---: | :---: | :---: | :---: |
| `DeBERTa-v3-base` NLI (batch=10) | `551.8 ms` | `196.6 ms` | **`58.4 ms`** | **9.4×** |
| `RoBERTa-base` MLM (1 sent) | `73.0 ms` | `36.3 ms` | **`26.5 ms`** | **2.8×** |
| `GPT-2` PPL (paragraph) | `134.3 ms` | `53.9 ms` | **`23.5 ms`** | **5.7×** |
| `BART-paraphrase` (3× gen) | `3610.4 ms` | `1119.0 ms` | **`720.9 ms`** | **5.0×** |
| Full `eval_paraphraser.py` (102 paraphrases) | `2295.7 s` | — | **`966.6 s`** | **2.4× (idle CPU)** |
| Full `eval_detectors.py` (30 AI passages) | `1230.3 s` | — | **`529.2 s`** | **2.3× (idle CPU)** |

*Stability Note:* On AMD Phoenix1 (`gfx1103`) iGPUs under ROCm 6.4, `HSA_OVERRIDE_GFX_VERSION=11.0.2`, `HSA_ENABLE_SDMA=0`, and `torch.float16` completely eliminated GPU watchdog hangs observed under `11.0.0`/`bfloat16`/`float32`, while CPU-only machines automatically fall back to `torch.bfloat16` (Zen 4 AVX-512).

### 5.3 Qualitative Before/After Examples

1. **Academic NLP (`acad_01_nlp`)** — `NLI=0.9946`, `Emb=0.9672`, `PPL=1.042x`, `edit=20.0%`, `syn=4`, `locks=0`:
   - **Original:** *Modern automated systems can detect subtle statistical patterns in generated language (Kirchenbauer, 2023). However, these detectors frequently misclassify formal essays written by non-native speakers because predictable phrasing resembles machine output. Although recent benchmarks suggest modest progress, no single classifier has proved reliable across all writing genres.*
   - **Paraphrased:** *Automation algorithms of today can identify subtle statistical patterns in the generated language (Kirchenbauer, 2023). However, these detectors frequently misclassify formal essays written by non-native speakers because predictable phrasing resembles machine output. No single classifier has proved effective across all writing styles, although current benchmarks suggest modest success.*

2. **Clinical Trial with Negation, Statistics & Citation (`acad_02_clinical`)** — `NLI=0.9984`, `Emb=0.9624`, `PPL=1.109x`, `edit=12.5%`, `syn=7`, `locks=0`:
   - **Original:** *The randomized clinical trial did not prove that the new treatment reduced mortality by 15 percent (Patel et al., 2024). Nevertheless, researchers observed a noticeable decline in hospital readmissions among elderly patients during the six-month follow-up period. In addition, participants reported fewer minor side effects in order to maintain daily comfort.*
   - **Paraphrased:** *The randomized clinical trial did not prove that the new treatment reduced mortality by 15 percent (Patel et al., 2024). However, during the 6-month follow-up period, the researchers noticed a sharp decrease in hospital readmission in elderly people. Also, participants reported having had few small side effects, in order to maintain daily comfort.*

3. **SynthID-Text ($H=4, m=30$) Watermark Erasure (`synthid_idx_1`)** — `z: 10.01 -> -0.47` (`g: 0.6034 -> 0.4953`), `PPL=1.118x`, `edit=22.0%`, `syn=7`, `locks=0`:
   - **Original:** *Methods and tools that enable seamless integration, sharing data, and communication, such as version control systems, are critical for success, especially when distributed globally. This ensures consistency in coding practices and ensures that remote team members do not experience geographic interruptions in project progress. Successfully integrating and maintaining collaboration, whether that involves multiple languages or other regions, requires a strong back-end infrastructure to handle diverse user access levels and workloads.*
   - **Paraphrased:** *Methods and tools that support seamless integration and sharing of data as well as communication, such as version control systems, are crucial for success, even when distributed worldwide. This ensures consistency of coding practices and ensures that members of a remote team do not experience geographic intrusions into the project's progress. Effective integration and maintenance of collaboration, whether it involves different languages or different regions, demands a strong backend infrastructure that can support different user access scenarios and workloads.*

---

## 6. Key Empirical Discoveries & Engineering Pitfalls Resolved

1. **BPE Subword Survival in Kirchenbauer $H=1$:** Even when 83% of word-level bigrams were destroyed (`bigram_jaccard = 0.17`), token-level inspection under `Qwen2.5` revealed that **32.4%–44.1% of BPE token bigrams still survived**—driven by multi-token words, locked entities, and function-word pairs (`to connect`, `due to`, `work closely with`). At $\delta=2.5$, 35% surviving BPE bigrams sustains $z \approx 2.5$, explaining why $H=1$ requires $>75\%$ BPE turnover whereas SynthID-Text ($H=4$) collapses to chance ($z = 0.45$, $\bar{g} = 0.5056$).
2. **MarianMT Europarl Register vs. RoBERTa:** Pure `BART -> PAWS-T5 + MLM` dropped `chatgpt-detector-roberta` to `0.172–0.323`, whereas Europarl-trained MarianMT back-translation elevated RoBERTa (`0.591 -> 0.698`) due to formal bureaucratic phrasing. Placing `BART -> PAWS-T5` first and invoking MarianMT only as a fallback preserves natural human voice on normal prose.
3. **`RADAR-Vicuna-7B` Calibration on Formal Human Prose:** `RADAR-Vicuna-7B` scored our 32-paragraph **human** corpus at `0.884` mean (`>80%` flagged at `0.5`, 95th percentile `0.9985`), and even hand-written plain-English rewrites of generic essay topics scored `0.9970–0.9988`. Only substantial lexical-surprisal shifts (`PPL ~ 45+`) on technical prose (`Variant D`, `0.886 -> 0.107`) or past-tense journalistic inversions (`0.998 -> 0.679`) reliably moved RADAR—an essential finding for calibrating future detectors.
4. **Eliminated Engineering Artifacts:**
   - **T5 Space-Before-Punctuation Artifact:** `Vamsi/T5_Paraphrase_Paws` initially emitted `" ."` and `" ,"`, which artificially dropped `RoBERTa` from `0.623 -> 0.017` via BPE tokenization perturbation. Fixed via regex detokenization in `NeuralSyntaxRewriter._clean_candidate` so all detector scores reflect genuine linguistic changes.
   - **Tokenizer vs. Model Vocab Size Mismatch:** `len(tokenizer)` (`151,665`) differed from `config.vocab_size` (`151,936`) on `Qwen2.5`, scrambling green-list permutations. Fixed by reading `AutoConfig.vocab_size`.
   - **Sentence-Merge Prevention:** Dropping terminal punctuation merged adjacent sentences and broke sentence-level NLI alignment. Fixed by preserving terminal punctuation and enforcing `len(list(nlp(cand).sents)) == 1`.

---

## 7. Limitations & Future Work

- **Single-Token $H=1$ Watermarks:** Complete (`>= 90%`) erasure of aggressive $\delta=2.5, H=1$ watermarks under strict 1-to-1 sentence alignment remains bounded by function-word and subword BPE survival. Future work can introduce an optional paragraph-level clause-merging/splitting mode for applications that do not require 1-to-1 sentence alignment.
- **CPU Latency:** Running 6–7 neural models (`roberta-base`, `bge-small-en-v1.5`, `DeBERTa-v3-base`, `gpt2`, `BART-paraphrase`, `PAWS-T5`, and lazy `MarianMT`) on CPU takes ~35–45s per 4-sentence paragraph; ONNX Runtime / INT8 quantization or GPU acceleration would cut latency by $10\text{--}20\times$.
- **Adversarial Detector Training (Phase 2):** Because `AI-unslopifier` produces meaning-preserving, hard-lock-safe, perplexity-matched paraphrases with `15.5%` 3-seed diversity, it directly provides high-quality hard-positive training data for building calibrated, ESL-safe AI text detectors resistant to paraphrase attacks.

---

## 8. Reproducibility & Usage

```bash
# Install in a Python 3.12 virtualenv
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m spacy download en_core_web_sm

# Run unit & integration test suite (13 tests)
.venv/bin/pytest -v

# Paraphrase text with full token & syntax diagnostics
.venv/bin/lowstakes --diagnose --text "It is worth noting that modern teams delve into analytics—often across silos—to unlock not just speed, but also reliability."

# Run full Phase 1 benchmark (32 paragraphs + Kirchenbauer + SynthID-Text + 3-seed diversity)
PYTHONPATH=. .venv/bin/python -u scripts/eval_paraphraser.py

# Run Gate 6 external open-source AI detector benchmark (RoBERTa, RADAR, Binoculars, Fast-DetectGPT)
PYTHONPATH=. .venv/bin/python -u scripts/eval_detectors.py
```

---

## References

1. Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., & Goldstein, T. (2023). *A Watermark for Large Language Models.* ICML 2023.
2. Dathathri, S., See, A., Ghaisas, S., Huang, P.-S., McAdam, R., Welbl, J., Bachani, V., Kaskasoli, A., Stanforth, R., Matejovicova, T., Hayes, J., Vyas, N., Merey, M. A., Brown-Cohen, J., Bunel, R., Balle, B., Cemgil, T., Ahmed, Z., Stacpoole, K., Shumailov, I., Baetu, C., Gowal, S., Hassabis, D., & Kohli, P. (2024). *Scalable watermarking for identifying large language model outputs (SynthID-Text).* Nature, 634, 818–823.
3. Hans, A., Schwarzschild, A., Cherepanova, V., Kazemi, H., Saha, A., Goldblum, M., Geiping, J., & Goldstein, T. (2024). *Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text.* ICML 2024.
4. Bao, G., Zhao, Y., Teng, Z., Yang, L., & Zhang, Y. (2024). *Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature.* ICLR 2024.
5. Hu, X., Chen, P.-Y., & Ho, T.-Y. (2023). *RADAR: Robust AI-Text Detection via Adversarial Learning.* NeurIPS 2023.
6. He, P., Gao, J., & Chen, W. (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR 2023.
