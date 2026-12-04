# Hard detector benchmark

Detector run status is **complete** (4/4 requested detectors). Inference ran on `cpu` at `float32` precision.

The benchmark covers original synthetic passages, human reference excerpts, and any available outputs from the frozen baseline. Commercial detectors were outside this run.

The 15 human excerpts come from five older works, one author per genre. All 20 synthetic passages were written by the same modern AI system. Publication era and author selection can influence these measurements. The separate 200-article WikiText-2 calibration set also differs in genre from these excerpts.

**Detector qualification: 0 of 4 required.**

## Detector results

| Partition | Detector | Raw AUROC | Eligible | Human false positives | Raw flagged | Frozen baseline flagged | Baseline AUROC | Relative drop |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| dev | desklib | 0.713 | No | 0/15 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0.820 | — |
| test | desklib | 0.573 | No | 0/15 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0.747 | — |
| Full | desklib | 0.643 | No | 0/15 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0.783 | — |
| dev | radar | 0.420 | No | 0/15 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0.593 | — |
| test | radar | 0.300 | No | 0/15 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0.560 | — |
| Full | radar | 0.360 | No | 0/15 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0.577 | — |
| dev | roberta-large | 0.467 | No | 0/15 (0.0%) | 0/10 (0.0%) | 6/10 (60.0%) | 0.920 | — |
| test | roberta-large | 0.493 | No | 0/15 (0.0%) | 1/10 (10.0%) | 7/10 (70.0%) | 0.987 | -600.0% |
| Full | roberta-large | 0.480 | No | 0/15 (0.0%) | 1/20 (5.0%) | 13/20 (65.0%) | 0.953 | -1200.0% |
| dev | fast-detectgpt | 0.353 | No | 0/15 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0.260 | — |
| test | fast-detectgpt | 0.313 | No | 0/15 (0.0%) | 0/10 (0.0%) | 0/10 (0.0%) | 0.207 | — |
| Full | fast-detectgpt | 0.333 | No | 0/15 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0.233 | — |

Eligibility uses raw AI versus human AUROC ≥ 0.85. Relative drop is the change in the flagged rate (raw minus baseline) divided by the raw flagged rate. It is undefined when the raw rate is zero.

| Detector | Human mean AI probability | Raw mean AI probability | Frozen baseline mean AI probability |
| --- | ---: | ---: | ---: |
| desklib | 0.019 | 0.020 | 0.078 |
| radar | 0.012 | 0.013 | 0.024 |
| roberta-large | 0.034 | 0.072 | 0.585 |

Supervised detectors flag AI probabilities of at least 0.5. Fast-DetectGPT uses a strict score cutoff from independent human calibration.

Fast-DetectGPT targeted 1% calibration FPR. The achieved calibration FPR was 2/200 (1.0%) at a score cutoff of 4.135067. Evaluation FPR was 0/15 (0.0%). With 15 human references, each false positive changes the evaluation FPR by 6.7%.

## Style measures

| Partition | Group | Sentence length SD | Token surprisal SD | Type-token ratio |
| --- | --- | ---: | ---: | ---: |
| dev | raw | 7.824 | 2.705 | 0.571 |
| dev | human | 11.368 | 2.959 | 0.565 |
| dev | baseline | 8.593 | 2.791 | 0.570 |
| test | raw | 7.472 | 2.731 | 0.568 |
| test | human | 11.368 | 2.959 | 0.565 |
| test | baseline | 9.186 | 2.797 | 0.568 |
| Full | raw | 7.648 | 2.718 | 0.569 |
| Full | human | 11.368 | 2.959 | 0.565 |
| Full | baseline | 8.889 | 2.794 | 0.569 |

Values average document-level measures. Sentence length is measured in words. Token surprisal uses observed GPT-2 token log probabilities in natural-log units.

## Detector checkpoints

- desklib uses `desklib/ai-text-detector-v1.01` at revision `5fdea974cd4287c61674951ec78803aa274e2fb7`, with a 768-token input limit. Score is AI logit.
- radar uses `TrustSafeAI/RADAR-Vicuna-7B` at revision `4ff1f23a69a36aa1df47b0933be6279f1b896c9b`, with a 512-token input limit. Score is AI minus human logit.
- roberta-large uses `openai-community/roberta-large-openai-detector` at revision `38f3e0ccf205e9c4e0b38ae9d75ec948141bf832`, with a 512-token input limit. Score is Fake minus real logit.
- fast-detectgpt uses `gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, with a 1024-token input limit. Score is Fast-DetectGPT analytic discrepancy with shared GPT-2 surrogate.

## Frozen baseline quality and runtime

Preset `human_first` at commit `41c49667e4a1e6ec0b8021260654533c8cd98793`, run on `cpu` with PyTorch `2.14.0+rocm10.2.0`.

| Partition | Completed | Lock-clean | Lock violations | Paragraph pairs checked | Mean BGE cosine | Mean forward NLI | Mean reverse NLI | Max contradiction | Median s/passage | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 10/10 | 4/10 | 6 | 7 | 0.9823 | 0.9965 | 0.9972 | 0.0003 | 68.23 | 725.31 |
| test | 10/10 | 7/10 | 3 | 0 | — | — | — | — | 72.23 | 760.32 |
| Full | 20/20 | 11/20 | 9 | 7 | 0.9823 | 0.9965 | 0.9972 | 0.0003 | 70.13 | 1485.62 |

Meaning scores summarize matched paragraph pairs. Timings cover paraphrasing after warm-up and exclude the lock audit, meaning scores, and detector inference.
Passages without matched paragraph scores were dev-02, dev-03, dev-04, dev-05, dev-06, dev-08, dev-09, dev-10, test-01, test-02, test-03, test-04, test-05, test-06, test-07, test-08, test-09, test-10.

## Current UI quality audit

UI preset `human_first` at revision `b6dd99f650ae750b82ef4d43ea979c04e9c6a59c` ran on `cpu`.

| Partition | Audited | Verified passages | Scored paragraph pairs | Pass | Fail | Unverified | Lock violations | Invisible/control passages | Non-Latin passages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 10/10 | 10/10 | 31/31 | 10 | 0 | 0 | 0 | 0 | 0 |
| test | 10/10 | 10/10 | 34/34 | 10 | 0 | 0 | 0 | 0 | 0 |
| full | 20/20 | 20/20 | 65/65 | 20 | 0 | 0 | 0 | 0 | 0 |

| Partition | Mean pair BGE | Min passage mean BGE | Passages <0.80 | Worst bidirectional contradiction | Pairs >0.05 | Median s/passage | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 0.9799 | 0.9750 | 0 | 0.0003 | 0 | 70.23 | 716.09 |
| test | 0.9681 | 0.9374 | 0 | 0.0111 | 0 | 59.19 | 585.93 |
| full | 0.9737 | 0.9374 | 0 | 0.0111 | 0 | 60.48 | 1302.02 |

A pass requires complete paragraph coverage, passage mean BGE ≥ 0.80, maximum bidirectional contradiction ≤ 0.05, and zero lock or character findings. Missing passages and incomplete paragraph coverage are unverified. Passage BGE ranges and threshold counts use fully scored passages. Pair metrics use the available scored pairs. Timings are elapsed times returned by the UI endpoint and exclude independent verification.

| Split | ID | Paragraph pairs / source | Passage mean BGE | Worst contradiction | Lock violations | Invisible/control | Non-Latin alphabetic | Seconds | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| dev | dev-01 | 4/4 | 0.9821 | 0.0003 | 0 | — | — | 86.15 | pass |
| dev | dev-02 | 3/3 | 0.9750 | 0.0001 | 0 | — | — | 89.12 | pass |
| dev | dev-03 | 3/3 | 0.9782 | 0.0001 | 0 | — | — | 90.10 | pass |
| dev | dev-04 | 3/3 | 0.9764 | 0.0001 | 0 | — | — | 80.55 | pass |
| dev | dev-05 | 3/3 | 0.9795 | 0.0003 | 0 | — | — | 70.40 | pass |
| dev | dev-06 | 3/3 | 0.9763 | 0.0001 | 0 | — | — | 70.06 | pass |
| dev | dev-07 | 3/3 | 0.9755 | 0.0001 | 0 | — | — | 63.16 | pass |
| dev | dev-08 | 3/3 | 0.9850 | 0.0001 | 0 | — | — | 58.15 | pass |
| dev | dev-09 | 3/3 | 0.9812 | 0.0003 | 0 | — | — | 49.17 | pass |
| dev | dev-10 | 3/3 | 0.9893 | 0.0002 | 0 | — | — | 59.21 | pass |
| test | test-01 | 5/5 | 0.9664 | 0.0007 | 0 | — | — | 55.18 | pass |
| test | test-02 | 4/4 | 0.9718 | 0.0001 | 0 | — | — | 60.98 | pass |
| test | test-03 | 3/3 | 0.9703 | 0.0001 | 0 | — | — | 58.71 | pass |
| test | test-04 | 3/3 | 0.9656 | 0.0001 | 0 | — | — | 55.21 | pass |
| test | test-05 | 3/3 | 0.9743 | 0.0001 | 0 | — | — | 60.04 | pass |
| test | test-06 | 4/4 | 0.9823 | 0.0111 | 0 | — | — | 61.78 | pass |
| test | test-07 | 3/3 | 0.9619 | 0.0001 | 0 | — | — | 57.11 | pass |
| test | test-08 | 3/3 | 0.9374 | 0.0002 | 0 | — | — | 59.68 | pass |
| test | test-09 | 3/3 | 0.9721 | 0.0001 | 0 | — | — | 56.34 | pass |
| test | test-10 | 3/3 | 0.9739 | 0.0002 | 0 | — | — | 60.92 | pass |

## Fluency and factual fidelity

Qualitative model review (one model reviewer; no independent human ratings).

| Partition | Fluent passages | Passages preserving meaning |
| --- | ---: | ---: |
| dev | 0/10 | 0/10 |
| test | 0/10 | 0/10 |
| full | 0/20 | 0/20 |

Example from dev-01. The sentence “Anita ran her knuckle down the small flap And then bending” changes coordination and leaves “bending” without a finite verb. The “quick hand” becomes “quick shorthand,” and the drawing’s bins become one “garbage can.”

## Runtime and unmeasured criteria

- Test suite: 27 passed, 0 failures, 0 skips.
- UI: 0.0.0.0:8000, status ready, device cpu.
- Radeon timing and stability: No warm GPU timing or stability verdict. Explicit GPU initialization failed. Opening /dev/kfd and /dev/dri/renderD128 returned EACCES; their seat ACLs granted access to gdm-greeter. No system configuration or PyTorch changes were made.
- No new SynthID erasure rate or commercial detector score was collected. Detector results above apply to raw passages and the frozen baseline.

## Per-document detector scores

Higher scores indicate stronger AI evidence. Supervised scores are logits or logit margins.

| Group | Split | ID | desklib | radar | roberta-large | fast-detectgpt |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| raw | dev | dev-01 | -3.320899 | -4.068984 | -0.171215 | 0.371541 |
| raw | dev | dev-02 | -4.610754 | -4.567661 | -5.262019 | 1.638423 |
| raw | dev | dev-03 | -5.053794 | -5.313979 | -4.057240 | 0.339010 |
| raw | dev | dev-04 | -2.125455 | -4.592972 | -2.264065 | 2.152754 |
| raw | dev | dev-05 | -3.418221 | -5.184490 | -7.373393 | 0.285529 |
| raw | dev | dev-06 | -4.356327 | -1.990032 | -6.473855 | 1.224609 |
| raw | dev | dev-07 | -3.799872 | -5.430630 | -7.056902 | 1.858512 |
| raw | dev | dev-08 | -4.579762 | -5.660924 | -7.502557 | 1.296794 |
| raw | dev | dev-09 | -5.230658 | -4.344111 | -6.127742 | 1.411047 |
| raw | dev | dev-10 | -3.869059 | -5.541011 | -5.009938 | 0.656952 |
| raw | test | test-01 | -2.742321 | -4.013872 | -5.365834 | 0.578922 |
| raw | test | test-02 | -5.706343 | -5.312175 | -5.944510 | 0.601342 |
| raw | test | test-03 | -4.394737 | -5.674442 | -6.921302 | 1.242574 |
| raw | test | test-04 | -5.254699 | -4.552818 | -3.273489 | 0.652919 |
| raw | test | test-05 | -3.622325 | -5.522944 | 1.323261 | 1.878312 |
| raw | test | test-06 | -4.701682 | -4.414900 | -6.327172 | 1.210460 |
| raw | test | test-07 | -5.628679 | -4.952588 | -5.576825 | 1.198771 |
| raw | test | test-08 | -4.725841 | -5.194638 | -5.678936 | 1.431186 |
| raw | test | test-09 | -5.337394 | -5.285059 | -7.506726 | 0.599357 |
| raw | test | test-10 | -4.245629 | -5.689666 | -3.929202 | 1.809220 |
| human | shared | human-01 | -3.531070 | -3.281448 | -6.790213 | -0.094264 |
| human | shared | human-02 | -2.175143 | -3.572393 | -6.731392 | 1.823875 |
| human | shared | human-03 | -2.379917 | -4.856524 | -7.673763 | 1.721016 |
| human | shared | human-04 | -4.686420 | -5.209058 | -4.474567 | 2.294446 |
| human | shared | human-05 | -5.842822 | -5.050337 | -6.475098 | 1.972181 |
| human | shared | human-06 | -3.638618 | -5.088134 | -2.045771 | 1.432256 |
| human | shared | human-07 | -5.618499 | -4.900927 | -1.215540 | 3.089795 |
| human | shared | human-08 | -5.041332 | -3.762381 | -2.894433 | 2.056947 |
| human | shared | human-09 | -6.567254 | -5.235031 | -5.150501 | 2.632011 |
| human | shared | human-10 | -5.573011 | -4.228723 | -6.149055 | 1.223498 |
| human | shared | human-11 | -4.295408 | -5.470506 | -6.659960 | 1.768388 |
| human | shared | human-12 | -4.664889 | -5.527668 | -7.295128 | 3.626994 |
| human | shared | human-13 | -7.637587 | -4.404918 | -3.964880 | -1.210193 |
| human | shared | human-14 | -8.609884 | -4.797356 | -2.674900 | 0.029162 |
| human | shared | human-15 | -8.396659 | -4.117652 | -4.522960 | 0.703079 |
| baseline | dev | dev-01 | -4.478027 | -2.798798 | 3.722991 | 0.117275 |
| baseline | dev | dev-02 | -2.746808 | -4.328249 | 0.989592 | 1.443214 |
| baseline | dev | dev-03 | -3.975814 | -4.477351 | 3.599613 | -0.676755 |
| baseline | dev | dev-04 | -0.529289 | -4.970170 | 0.446539 | 1.680678 |
| baseline | dev | dev-05 | -0.938069 | -4.688131 | -1.480002 | 0.085190 |
| baseline | dev | dev-06 | -3.887783 | -1.262927 | 3.916994 | 0.861240 |
| baseline | dev | dev-07 | -4.282443 | -5.126951 | -3.883025 | 1.477404 |
| baseline | dev | dev-08 | -3.890998 | -5.459756 | -4.596316 | 0.511392 |
| baseline | dev | dev-09 | -3.854620 | -4.365764 | -0.650847 | 0.882427 |
| baseline | dev | dev-10 | -1.058388 | -4.491321 | 2.971406 | 0.599404 |
| baseline | test | test-01 | -1.544945 | -4.524184 | -1.383003 | 0.080453 |
| baseline | test | test-02 | -3.793605 | -5.075573 | -0.551412 | -0.331149 |
| baseline | test | test-03 | -2.669833 | -5.080892 | -1.592876 | 0.077343 |
| baseline | test | test-04 | -3.594802 | -4.005693 | 2.339641 | -0.225442 |
| baseline | test | test-05 | -2.442023 | -3.982168 | 7.089369 | 1.475417 |
| baseline | test | test-06 | -4.133910 | -3.292415 | 0.180116 | 0.774842 |
| baseline | test | test-07 | -6.341016 | -4.618560 | 0.256749 | 0.615347 |
| baseline | test | test-08 | -5.196354 | -4.999839 | 0.065364 | 0.941618 |
| baseline | test | test-09 | -3.258105 | -4.119161 | 0.668490 | -0.067610 |
| baseline | test | test-10 | -2.922999 | -5.475538 | 4.222410 | 1.143147 |

## Reproduction

Run from the repository root with the project environment and model checkpoints available. Use the checked-in corpus at `benchmarks/hard_eval_corpus.json`. The calibration command extracts 200 independent human Wikipedia passages from the pinned WikiText-2 snapshot.

```bash
uv run --no-project --with pyarrow==26.0.1 --with sacremoses==0.2.0 scripts/hard_detector_calibration.py calibration.json
.venv/bin/python scripts/eval_human_first_baseline.py --device cpu --output baseline.json
.venv/bin/python -m lowstakes_paraphraser.server --host 127.0.0.1 --port 8000 --device cpu
```

After the UI reports Ready, run the audit and report commands in another terminal.

```bash
.venv/bin/python scripts/eval_human_first_baseline.py --device cpu --live-quality --output quality.json
.venv/bin/python scripts/eval_hard_detectors.py --split all --device cpu --batch-size 1 \
  --corpus benchmarks/hard_eval_corpus.json --calibration calibration.json \
  --baseline baseline.json --output detector-scores.json
.venv/bin/python scripts/eval_hard_detectors.py --render-report detector-scores.json \
  --corpus benchmarks/hard_eval_corpus.json --baseline baseline.json --quality quality.json \
  --output hard-detectors.json --markdown hard-detectors.md
```
