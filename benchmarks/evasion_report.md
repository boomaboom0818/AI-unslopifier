# Frontier AI Detector Evasion Paraphraser — Benchmark Report

- **Effort tier:** `balanced`
- **Device:** `cpu` (`CPU (bfloat16)`)
- **Total wall time:** `3036.9s`
- **Zero-shot 1% human FPR thresholds** (calibrated on `EVAL_PARAGRAPHS`, n=32): Binoculars `<= 1.0279`, Fast-DetectGPT `>= -1.0864`

## Dataset: `ai_passages_multi` (n=30)

### 1. AI Detector Evasion (HELD-OUT detectors marked explicitly)

| Detector | Held-Out? | Flagged Before | Flagged After | Rel. Drop | Mean Before | Mean After |
|---|---|---:|---:|---:|---:|---:|
| `desklib_v1_01` | No (Surrogate) | 100.0% | **66.7%** | 33.3% | 0.9999 | 0.6451 |
| `radar_vicuna_7b` | No (Surrogate) | 90.0% | **73.3%** | 18.5% | 0.9178 | 0.6933 |
| `chatgpt_roberta` | **YES (Zero-Shot Transfer)** | 56.7% | **10.0%** | 82.3% | 0.5909 | 0.1102 |
| `roberta_large_openai` | **YES (Zero-Shot Transfer)** | 10.0% | **16.7%** | -66.7% | 0.1391 | 0.1661 |
| `binoculars_1pct_fpr` | **YES (Zero-Shot Transfer)** | 93.3% | **20.0%** | 78.6% | 0.8764 | 1.1047 |
| `fast_detectgpt_1pct_fpr` | No (Surrogate) | 96.7% | **33.3%** | 65.5% | 0.7029 | -1.8508 |

### 2. Meaning, Fact, Tone, & Fluency Locks

- **Hard-lock violations:** `0.0%`
- **Tone/register violations:** `0.0%`
- **Fluency gate violations:** `0.0%`
- **Bidirectional NLI `min(fwd, bwd)`:** mean `0.9963`, min chunk `0.9847`, `< 0.92`: `0.0%`, `contra > 0.02`: `0.0%`
- **BGE semantic cosine:** mean `0.9667`, min `0.9418`
- **Word-count ratio range:** `[0.936, 1.089]`

### 3. Burstiness, Surprisal, & Speed

- **Sentence-length SD:** `3.63 -> 11.14`
- **GPT-2 token-surprisal SD:** `2.413 -> 2.996`
- **GPT-2 PPL:** `23.65 -> 47.62` (mean ratio `2.074`)
- **AI tells:** `3.30 -> 0.27`
- **Runtime:** `40.93s` / passage (mean `82` words; `149.71s` normalized per 300 words)

## Dataset: `modern_llm_eval` (n=10)

### 1. AI Detector Evasion (HELD-OUT detectors marked explicitly)

| Detector | Held-Out? | Flagged Before | Flagged After | Rel. Drop | Mean Before | Mean After |
|---|---|---:|---:|---:|---:|---:|
| `desklib_v1_01` | No (Surrogate) | 100.0% | **70.0%** | 30.0% | 1.0000 | 0.6055 |
| `radar_vicuna_7b` | No (Surrogate) | 50.0% | **30.0%** | 40.0% | 0.5508 | 0.2883 |
| `chatgpt_roberta` | **YES (Zero-Shot Transfer)** | 80.0% | **20.0%** | 75.0% | 0.8030 | 0.1870 |
| `roberta_large_openai` | **YES (Zero-Shot Transfer)** | 0.0% | **0.0%** | 0.0% | 0.0721 | 0.0715 |
| `binoculars_1pct_fpr` | **YES (Zero-Shot Transfer)** | 100.0% | **20.0%** | 80.0% | 0.8857 | 1.0521 |
| `fast_detectgpt_1pct_fpr` | No (Surrogate) | 90.0% | **20.0%** | 77.8% | 0.7107 | -1.5759 |

### 2. Meaning, Fact, Tone, & Fluency Locks

- **Hard-lock violations:** `0.0%`
- **Tone/register violations:** `0.0%`
- **Fluency gate violations:** `0.0%`
- **Bidirectional NLI `min(fwd, bwd)`:** mean `0.9962`, min chunk `0.9627`, `< 0.92`: `0.0%`, `contra > 0.02`: `0.0%`
- **BGE semantic cosine:** mean `0.9846`, min `0.9707`
- **Word-count ratio range:** `[0.974, 1.073]`

### 3. Burstiness, Surprisal, & Speed

- **Sentence-length SD:** `6.40 -> 11.85`
- **GPT-2 token-surprisal SD:** `2.446 -> 2.945`
- **GPT-2 PPL:** `16.82 -> 31.10` (mean ratio `1.854`)
- **AI tells:** `5.10 -> 0.60`
- **Runtime:** `163.56s` / passage (mean `219` words; `221.43s` normalized per 300 words)

