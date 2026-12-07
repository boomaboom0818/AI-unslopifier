# Frontier AI Detector Evasion Paraphraser — Benchmark Report

- **Effort tier:** `balanced`
- **Device:** `cpu` (`CPU (bfloat16)`)
- **Total wall time:** `3051.7s`
- **Zero-shot 1% human FPR thresholds** (calibrated on `EVAL_PARAGRAPHS`, n=32): Binoculars `<= 1.0279`, Fast-DetectGPT `>= -1.0864`

## Dataset: `ai_passages_multi` (n=30)

### 1. AI Detector Evasion (HELD-OUT detectors marked explicitly)

| Detector | Held-Out? | Flagged Before | Flagged After | Rel. Drop | Mean Before | Mean After |
|---|---|---:|---:|---:|---:|---:|
| `desklib_v1_01` | No (Surrogate) | 100.0% | **76.7%** | 23.3% | 0.9999 | 0.7447 |
| `radar_vicuna_7b` | No (Surrogate) | 90.0% | **66.7%** | 25.9% | 0.9178 | 0.7050 |
| `chatgpt_roberta` | **YES (Zero-Shot Transfer)** | 56.7% | **13.3%** | 76.5% | 0.5909 | 0.1530 |
| `roberta_large_openai` | **YES (Zero-Shot Transfer)** | 10.0% | **6.7%** | 33.3% | 0.1391 | 0.0930 |
| `binoculars_1pct_fpr` | **YES (Zero-Shot Transfer)** | 93.3% | **20.0%** | 78.6% | 0.8764 | 1.0996 |
| `fast_detectgpt_1pct_fpr` | No (Surrogate) | 96.7% | **26.7%** | 72.4% | 0.7029 | -1.7951 |

### 2. Meaning, Fact, Tone, & Fluency Locks

- **Hard-lock violations:** `0.0%`
- **Tone/register violations:** `0.0%`
- **Fluency gate violations:** `0.0%`
- **Bidirectional NLI `min(fwd, bwd)`:** mean `0.9971`, min chunk `0.9950`, `< 0.92`: `0.0%`, `contra > 0.02`: `0.0%`
- **BGE semantic cosine:** mean `0.9704`, min `0.9400`
- **Word-count ratio range:** `[0.924, 1.111]`

### 3. Burstiness, Surprisal, & Speed

- **Sentence-length SD:** `3.63 -> 10.77`
- **GPT-2 token-surprisal SD:** `2.413 -> 2.902`
- **GPT-2 PPL:** `23.66 -> 43.72` (mean ratio `1.911`)
- **AI tells:** `3.30 -> 0.30`
- **Runtime:** `39.94s` / passage (mean `82` words; `143.75s` normalized per 300 words)

## Dataset: `modern_llm_eval` (n=10)

### 1. AI Detector Evasion (HELD-OUT detectors marked explicitly)

| Detector | Held-Out? | Flagged Before | Flagged After | Rel. Drop | Mean Before | Mean After |
|---|---|---:|---:|---:|---:|---:|
| `desklib_v1_01` | No (Surrogate) | 100.0% | **70.0%** | 30.0% | 1.0000 | 0.6534 |
| `radar_vicuna_7b` | No (Surrogate) | 50.0% | **30.0%** | 40.0% | 0.5508 | 0.3200 |
| `chatgpt_roberta` | **YES (Zero-Shot Transfer)** | 80.0% | **0.0%** | 100.0% | 0.8030 | 0.0618 |
| `roberta_large_openai` | **YES (Zero-Shot Transfer)** | 0.0% | **10.0%** | 0.0% | 0.0721 | 0.1305 |
| `binoculars_1pct_fpr` | **YES (Zero-Shot Transfer)** | 100.0% | **40.0%** | 60.0% | 0.8857 | 1.0396 |
| `fast_detectgpt_1pct_fpr` | No (Surrogate) | 90.0% | **50.0%** | 44.4% | 0.7107 | -1.3965 |

### 2. Meaning, Fact, Tone, & Fluency Locks

- **Hard-lock violations:** `0.0%`
- **Tone/register violations:** `0.0%`
- **Fluency gate violations:** `0.0%`
- **Bidirectional NLI `min(fwd, bwd)`:** mean `0.9969`, min chunk `0.9846`, `< 0.92`: `0.0%`, `contra > 0.02`: `0.0%`
- **BGE semantic cosine:** mean `0.9847`, min `0.9694`
- **Word-count ratio range:** `[0.991, 1.109]`

### 3. Burstiness, Surprisal, & Speed

- **Sentence-length SD:** `6.40 -> 12.34`
- **GPT-2 token-surprisal SD:** `2.446 -> 2.882`
- **GPT-2 PPL:** `16.81 -> 29.48` (mean ratio `1.755`)
- **AI tells:** `5.10 -> 0.30`
- **Runtime:** `168.24s` / passage (mean `219` words; `225.54s` normalized per 300 words)

