# Phase 1 Paraphraser Benchmark Report

- **Overall Status:** FAIL
- **Held-out Corpus:** 32 paragraphs (96 sentences) across academic, technical, humanities, and general prose
- **Watermark Suite:** 20 Kirchenbauer green-list passages (`z_before >= 4.0`)
- **Elapsed Runtime:** 2295.7s (CPU)

## Gate Summary (Target vs. Achieved)

| Gate | Target Threshold | Achieved Score | Status |
| :--- | :--- | :--- | :---: |
| `gate1_zero_hard_lock_violations` | 0.0% violations | 0.00% (0/32) | **PASS** |
| `gate2_mean_nli` | >= 0.93 | 0.9939 | **PASS** |
| `gate2_zero_sentences_nli_below_085` | 0.0% | 0.00% | **PASS** |
| `gate2_zero_sentences_contra_above_005` | 0.0% | 0.00% | **PASS** |
| `gate2_mean_embedding_sim` | >= 0.94 | 0.9514 | **PASS** |
| `gate2_loose_swaps_rejected` | 100% rejected | 5/5 | **PASS** |
| `gate3_ppl_band_085_118` | >= 95.0% | 100.0% | **PASS** |
| `gate3_zero_ppl_extreme` | 0.0% outside [0.75, 1.25] | 0.00% | **PASS** |
| `gate3_mean_ripple` | <= 0.65 | 0.2916 | **PASS** |
| `gate4_eligible_edit_rate` | 12.0% - 25.0% (+ syntax) | 18.8% (173 syntax rewrites) | **PASS** |
| `gate4_kirchenbauer_watermark_erasure` | >= 90.0% reduced to z < 1.5 | 25.0% (z: 5.53 -> 2.67) | **FAIL** |
| `gate4_synthid_text_watermark_erasure` | >= 90.0% reduced to z < 1.5 (H=4, m=30) | 70.0% (z: 5.00 -> 0.45, g: 0.5687 -> 0.5056) | **FAIL** |
| `gate4_seed_diversity` | < 50.0% agreement & all seeds pass G1-G3 | 15.5% (all_ok=True) | **PASS** |

## Loose-Swap Sanity Checks

| Swap | Rejected | Emb | Span | NLI | Contra | PPLx | Reasons |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `automated -> sophisticated` | YES | 0.977 | 0.78 | 0.011 | 0.001 | 1.34 | nli_low(0.01), ppl_oob(1.34), ripple_high(0.96) |
| `detect -> interpret` | YES | 0.988 | 0.90 | 0.993 | 0.000 | 1.44 | ppl_oob(1.44), ripple_high(0.76) |
| `cold -> cloudy` | YES | 0.951 | 0.67 | 0.003 | 0.011 | 1.00 | span_low(0.67), nli_low(0.00) |
| `quiet -> peaceful` | YES | 0.917 | 0.64 | 0.995 | 0.000 | 1.04 | emb_low(0.918), span_low(0.64) |
| `assignments -> projects` | YES | 0.979 | 0.74 | 0.025 | 0.004 | 1.19 | span_low(0.74), nli_low(0.03), ppl_oob(1.19) |

## Gate 6: External Open-Source AI Detector Benchmark (30 Multi-LLM Passages)

| Detector | Metric | Before | After | Human Ref | Relative Drop | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Standard Supervised (`Hello-SimpleAI/chatgpt-detector-roberta`) | Mean / Flagged (>=0.5) | 0.591 / 56.7% | 0.596 / 56.7% | 0.162 | 0.0% | FAIL |
| Zero-Shot Binoculars (`Qwen2.5-0.5B` pair) | Mean / Flagged (@1% FPR 1.0288) | 0.877 / 93.3% | 1.064 / 26.7% | 1.196 | 71.4% | PASS |
| Zero-Shot Fast-DetectGPT (`Qwen2.5-0.5B-Instruct`) | Mean / Flagged (@1% FPR -1.1143) | +0.696 / 96.7% | -1.406 / 36.7% | -2.833 | 62.1% | PASS |
| Paraphrase-Hardened (`TrustSafeAI/RADAR-Vicuna-7B`) | Mean / @0.5 / @5% FPR (0.9985) | 0.918 / 90.0% / 13.3% | 0.907 / 90.0% / 13.3% | 0.884 | 0.0% | FAIL |
