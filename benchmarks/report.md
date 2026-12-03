# Phase 1 Paraphraser Benchmark Report

- **Overall Status:** FAIL
- **Held-out Corpus:** 32 paragraphs (96 sentences) across academic, technical, humanities, and general prose
- **Watermark Suite:** 20 Kirchenbauer green-list passages (`z_before >= 4.0`)
- **Elapsed Runtime:** 966.6s (CPU)

## Gate Summary (Target vs. Achieved)

| Gate | Target Threshold | Achieved Score | Status |
| :--- | :--- | :--- | :---: |
| `gate1_zero_hard_lock_violations` | 0.0% violations | 0.00% (0/32) | **PASS** |
| `gate2_mean_nli` | >= 0.93 | 0.9909 | **PASS** |
| `gate2_zero_sentences_nli_below_085` | 0.0% | 0.00% | **PASS** |
| `gate2_zero_sentences_contra_above_005` | 0.0% | 0.00% | **PASS** |
| `gate2_mean_embedding_sim` | >= 0.94 | 0.9570 | **PASS** |
| `gate2_loose_swaps_rejected` | 100% rejected | 5/5 | **PASS** |
| `gate3_ppl_band_085_118` | >= 95.0% | 100.0% | **PASS** |
| `gate3_zero_ppl_extreme` | 0.0% outside [0.75, 1.25] | 0.00% | **PASS** |
| `gate3_mean_ripple` | <= 0.65 | 0.3231 | **PASS** |
| `gate4_eligible_edit_rate` | 12.0% - 25.0% (+ syntax) | 16.2% (160 syntax rewrites) | **PASS** |
| `gate4_kirchenbauer_watermark_erasure` | >= 90.0% reduced to z < 1.5 | 30.0% (z: 5.53 -> 2.37) | **FAIL** |
| `gate4_synthid_text_watermark_erasure` | >= 90.0% reduced to z < 1.5 (H=4, m=30) | 85.0% (z: 5.00 -> 0.59, g: 0.5687 -> 0.5082) | **FAIL** |
| `gate4_seed_diversity` | < 50.0% agreement & all seeds pass G1-G3 | 11.5% (all_ok=True) | **PASS** |

## Loose-Swap Sanity Checks

| Swap | Rejected | Emb | Span | NLI | Contra | PPLx | Reasons |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `automated -> sophisticated` | YES | 0.977 | 0.78 | 0.011 | 0.001 | 1.35 | nli_low(0.01), ppl_oob(1.35), ripple_high(0.96) |
| `detect -> interpret` | YES | 0.988 | 0.90 | 0.993 | 0.000 | 1.46 | ppl_oob(1.46), ripple_high(0.75) |
| `cold -> cloudy` | YES | 0.951 | 0.67 | 0.003 | 0.011 | 0.99 | span_low(0.67), nli_low(0.00) |
| `quiet -> peaceful` | YES | 0.917 | 0.64 | 0.995 | 0.000 | 1.04 | emb_low(0.918), span_low(0.64) |
| `assignments -> projects` | YES | 0.979 | 0.74 | 0.025 | 0.004 | 1.20 | span_low(0.74), nli_low(0.03), ppl_oob(1.20) |

## Gate 6: External Open-Source AI Detector Benchmark (30 Multi-LLM Passages)

| Detector | Metric | Before | After | Human Ref | Relative Drop | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Standard Supervised (`Hello-SimpleAI/chatgpt-detector-roberta`) | Mean / Flagged (>=0.5) | 0.591 / 56.7% | 0.657 / 66.7% | 0.162 | -17.6% | FAIL |
| Zero-Shot Binoculars (`Qwen2.5-0.5B` pair) | Mean / Flagged (@1% FPR 1.0290) | 0.877 / 93.3% | 1.050 / 43.3% | 1.196 | 53.6% | PASS |
| Zero-Shot Fast-DetectGPT (`Qwen2.5-0.5B-Instruct`) | Mean / Flagged (@1% FPR -1.1142) | +0.697 / 96.7% | -1.233 / 50.0% | -2.832 | 48.3% | PASS |
| Paraphrase-Hardened (`TrustSafeAI/RADAR-Vicuna-7B`) | Mean / @0.5 / @5% FPR (0.9985) | 0.918 / 90.0% / 13.3% | 0.910 / 90.0% / 23.3% | 0.884 | 0.0% | FAIL |
