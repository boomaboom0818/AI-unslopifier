"""Gate 6: External Open-Source AI Detector Benchmark (Standard + RADAR + Zero-Shot Binoculars & Fast-DetectGPT)."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_corpus import EVAL_PARAGRAPHS
from lowstakes_paraphraser.config import ParaphraserConfig
from lowstakes_paraphraser.paraphraser import LowStakesParaphraser

AI_ESSAY_PROMPTS: list[tuple[str, str]] = [
    # 15 Academic prompts
    ("acad_ai_01", "Write a concise 4-sentence academic paragraph explaining how neural machine translation improved over phrase-based statistical systems."),
    ("acad_ai_02", "Write a concise 4-sentence academic paragraph explaining how urban heat islands form and why tree canopy mitigates summer temperatures."),
    ("acad_ai_03", "Write a concise 4-sentence academic paragraph discussing the role of gut microbiota in human immune regulation."),
    ("acad_ai_04", "Write a concise 4-sentence academic paragraph explaining how central banks use interest rates to manage inflation expectations."),
    ("acad_ai_05", "Write a concise 4-sentence academic paragraph on the significance of the printing press in spreading scientific ideas during early modern Europe."),
    ("acad_ai_06", "Write a concise 4-sentence academic paragraph describing how lithium-ion battery degradation affects electric vehicle range over time."),
    ("acad_ai_07", "Write a concise 4-sentence academic paragraph explaining why randomized controlled trials are valued in clinical epidemiology."),
    ("acad_ai_08", "Write a concise 4-sentence academic paragraph discussing how coral bleaching occurs when ocean temperatures rise."),
    ("acad_ai_09", "Write a concise 4-sentence academic paragraph explaining the importance of cryptographic hash functions in verifying data integrity."),
    ("acad_ai_10", "Write a concise 4-sentence academic paragraph on how bilingual education influences executive function in school-aged children."),
    ("acad_ai_11", "Write a concise 4-sentence academic paragraph explaining how distributed consensus algorithms handle network partitions."),
    ("acad_ai_12", "Write a concise 4-sentence academic paragraph discussing the economic trade-offs of congestion pricing in major cities."),
    ("acad_ai_13", "Write a concise 4-sentence academic paragraph explaining how satellite remote sensing supports precision agriculture."),
    ("acad_ai_14", "Write a concise 4-sentence academic paragraph on how sleep deprivation impairs working memory and decision-making."),
    ("acad_ai_15", "Write a concise 4-sentence academic paragraph describing how antibiotic resistance spreads in hospital environments."),
    # 15 General essay prompts
    ("gen_ai_01", "Write a concise 4-sentence paragraph about how remote work has changed daily routines and team collaboration."),
    ("gen_ai_02", "Write a concise 4-sentence paragraph about why public parks are valuable for mental health in dense neighborhoods."),
    ("gen_ai_03", "Write a concise 4-sentence paragraph about the benefits of cooking meals at home rather than ordering takeout."),
    ("gen_ai_04", "Write a concise 4-sentence paragraph about how learning a musical instrument builds patience and focus."),
    ("gen_ai_05", "Write a concise 4-sentence paragraph about the challenges small independent bookstores face in the digital age."),
    ("gen_ai_06", "Write a concise 4-sentence paragraph about how reliable public transit improves daily life for commuters."),
    ("gen_ai_07", "Write a concise 4-sentence paragraph about why regular walking outdoors helps people clear their minds."),
    ("gen_ai_08", "Write a concise 4-sentence paragraph about how community libraries support lifelong learning for residents of all ages."),
    ("gen_ai_09", "Write a concise 4-sentence paragraph about the appeal of slow train travel compared with short-haul flights."),
    ("gen_ai_10", "Write a concise 4-sentence paragraph about how volunteering at local food banks strengthens neighborhood ties."),
    ("gen_ai_11", "Write a concise 4-sentence paragraph about why clear written communication matters in modern workplaces."),
    ("gen_ai_12", "Write a concise 4-sentence paragraph about how seasonal farmers markets connect urban shoppers with local growers."),
    ("gen_ai_13", "Write a concise 4-sentence paragraph about the satisfaction of repairing household items instead of replacing them."),
    ("gen_ai_14", "Write a concise 4-sentence paragraph about how reading fiction encourages empathy across different perspectives."),
    ("gen_ai_15", "Write a concise 4-sentence paragraph about why maintaining a quiet morning routine helps set a productive tone."),
]


def load_or_generate_ai_passages(cache_path: Path) -> list[dict]:
    """Load or generate 30 AI passages from multiple LLMs (15 Qwen2.5-1.5B-Instruct + 15 Qwen2.5-0.5B-Instruct)."""
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data) >= len(AI_ESSAY_PROMPTS):
            return data

    # Split prompts evenly across two distinct generator models to avoid pure white-box bias
    splits = [
        ("Qwen/Qwen2.5-1.5B-Instruct", AI_ESSAY_PROMPTS[:15], 0),
        ("Qwen/Qwen2.5-0.5B-Instruct", AI_ESSAY_PROMPTS[15:], 15),
    ]
    passages = []
    for model_id, subset, offset in splits:
        print(f"Generating {len(subset)} AI passages with {model_id}...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        mod.eval()
        for local_i, (pid, prompt) in enumerate(subset):
            idx = offset + local_i
            messages = [
                {"role": "system", "content": "You are a clear, articulate essay writer. Output only the requested paragraph with no title or bullet points."},
                {"role": "user", "content": prompt},
            ]
            chat_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(chat_text, return_tensors="pt")
            torch.manual_seed(1000 + idx)
            with torch.inference_mode():
                out = mod.generate(
                    **enc,
                    max_new_tokens=135,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tok.eos_token_id,
                )
            gen_ids = out[0][enc["input_ids"].shape[1] :]
            text = " ".join(tok.decode(gen_ids, skip_special_tokens=True).split())
            last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_end > 40:
                text = text[: last_end + 1]
            passages.append({
                "id": pid,
                "source_model": model_id,
                "domain": "academic" if pid.startswith("acad") else "general",
                "text": text,
            })
        del mod

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(passages, indent=2), encoding="utf-8")
    return passages


@torch.inference_mode()
def score_classifier(model_id: str, texts: list[str], ai_label_index: int | None = None) -> tuple[list[float], int]:
    """Score texts with a HuggingFace sequence-classification AI detector."""
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForSequenceClassification.from_pretrained(model_id)
    mod.eval()

    if ai_label_index is None:
        id2label = getattr(mod.config, "id2label", {})
        found = None
        for idx, lbl in id2label.items():
            low = str(lbl).lower()
            if any(k in low for k in ("chatgpt", "fake", "ai", "machine", "generated")):
                found = int(idx)
                break
        ai_label_index = found if found is not None else 1

    scores: list[float] = []
    batch_size = 8
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
        probs = F.softmax(mod(**enc).logits, dim=-1)[:, ai_label_index].tolist()
        scores.extend(float(p) for p in probs)

    del mod
    return scores, ai_label_index


@torch.inference_mode()
def score_zero_shot_statistical(
    texts: list[str],
    observer_id: str = "Qwen/Qwen2.5-0.5B",
    performer_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
) -> tuple[list[float], list[float]]:
    """Compute Binoculars ratio (lower=more AI) and Fast-DetectGPT curvature (higher=more AI)."""
    tok = AutoTokenizer.from_pretrained(performer_id)
    obs = AutoModelForCausalLM.from_pretrained(observer_id, dtype=torch.bfloat16)
    obs.eval()
    perf = AutoModelForCausalLM.from_pretrained(performer_id, dtype=torch.bfloat16)
    perf.eval()

    binoculars_scores: list[float] = []
    fast_detect_scores: list[float] = []

    for text in texts:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
        ids = enc["input_ids"]
        if ids.shape[1] < 4:
            binoculars_scores.append(1.0)
            fast_detect_scores.append(0.0)
            continue

        obs_logits = obs(input_ids=ids).logits[0, :-1, :].float()
        perf_logits = perf(input_ids=ids).logits[0, :-1, :].float()
        target_ids = ids[0, 1:]

        obs_lp = F.log_softmax(obs_logits, dim=-1)
        perf_lp = F.log_softmax(perf_logits, dim=-1)
        perf_p = perf_lp.exp()

        # Binoculars: mean_nll(observer) / mean_cross_entropy(performer || observer)
        tok_nll = -obs_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        xppl = -(perf_p * obs_lp).sum(dim=-1)
        bino = float(tok_nll.mean().item() / max(xppl.mean().item(), 1e-6))
        binoculars_scores.append(bino)

        # Fast-DetectGPT conditional probability curvature using performer logits
        tok_lp = perf_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        mean_lp = (perf_p * perf_lp).sum(dim=-1)
        var_lp = (perf_p * (perf_lp - mean_lp.unsqueeze(-1)) ** 2).sum(dim=-1)
        denom = math.sqrt(max(float(var_lp.sum().item()), 1e-6))
        curvature = float((tok_lp - mean_lp).sum().item() / denom)
        fast_detect_scores.append(curvature)

    del obs, perf
    return binoculars_scores, fast_detect_scores


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def main() -> int:
    t0 = time.perf_counter()
    cache_path = REPO_ROOT / "benchmarks" / "ai_passages_multi.json"
    ai_passages = load_or_generate_ai_passages(cache_path)
    human_texts = [p["text"] for p in EVAL_PARAGRAPHS]
    ai_before = [p["text"] for p in ai_passages]

    print(f"Paraphrasing {len(ai_before)} AI passages with LowStakesParaphraser...")
    cfg = ParaphraserConfig(seed=42)
    paraphraser = LowStakesParaphraser(cfg)
    ai_after: list[str] = []
    para_metrics = []
    for idx, text in enumerate(ai_before):
        res = paraphraser.paraphrase(text, seed=42 + idx)
        ai_after.append(res.paraphrased_text)
        if (idx + 1) % 5 == 0:
            print(f"  Paraphrased {idx + 1}/{len(ai_before)} AI passages...", flush=True)
        para_metrics.append({
            "id": ai_passages[idx]["id"],
            "eligible_edit_rate": round(res.eligible_edit_rate, 4),
            "num_syntax_edits": res.num_syntax_edits,
            "mean_edit_nli": round(res.mean_edit_nli or 1.0, 4),
            "mean_edit_emb_sim": round(res.mean_edit_emb_sim or 1.0, 4),
            "ppl_ratio": round(res.ppl_ratio, 4),
        })
    del paraphraser

    all_texts = human_texts + ai_before + ai_after
    n_h = len(human_texts)
    n_a = len(ai_before)

    # 1. Standard Supervised Detector: Hello-SimpleAI/chatgpt-detector-roberta
    print("Scoring with Standard Supervised Detector (Hello-SimpleAI/chatgpt-detector-roberta)...")
    std_all, std_ai_idx = score_classifier("Hello-SimpleAI/chatgpt-detector-roberta", all_texts)
    std_human = std_all[:n_h]
    std_before = std_all[n_h : n_h + n_a]
    std_after = std_all[n_h + n_a :]

    # 2. Paraphrase-Hardened Detector: TrustSafeAI/RADAR-Vicuna-7B (label 0 = AI)
    print("Scoring with Paraphrase-Hardened Detector (TrustSafeAI/RADAR-Vicuna-7B)...")
    radar_all, radar_ai_idx = score_classifier("TrustSafeAI/RADAR-Vicuna-7B", all_texts, ai_label_index=0)
    radar_human = radar_all[:n_h]
    radar_before = radar_all[n_h : n_h + n_a]
    radar_after = radar_all[n_h + n_a :]
    # Sanity-verify label orientation (AI mean must exceed human mean)
    if (sum(radar_before) / n_a) < (sum(radar_human) / n_h):
        radar_human = [1.0 - x for x in radar_human]
        radar_before = [1.0 - x for x in radar_before]
        radar_after = [1.0 - x for x in radar_after]
        radar_ai_idx = 1

    # 3. Zero-Shot Statistical Detectors: Binoculars + Fast-DetectGPT
    print("Scoring with Zero-Shot Statistical Detectors (Binoculars & Fast-DetectGPT on Qwen2.5-0.5B)...")
    bino_all, fdg_all = score_zero_shot_statistical(all_texts)
    bino_human = bino_all[:n_h]
    bino_before = bino_all[n_h : n_h + n_a]
    bino_after = bino_all[n_h + n_a :]

    fdg_human = fdg_all[:n_h]
    fdg_before = fdg_all[n_h : n_h + n_a]
    fdg_after = fdg_all[n_h + n_a :]

    # Compute metrics & thresholds
    def mean(xs: list[float]) -> float:
        return sum(xs) / max(len(xs), 1)

    std_flag_before = sum(1 for x in std_before if x >= 0.5) / n_a
    std_flag_after = sum(1 for x in std_after if x >= 0.5) / n_a
    std_rel_drop = (std_flag_before - std_flag_after) / max(std_flag_before, 1e-6)
    std_pass = (std_rel_drop >= 0.60) or (mean(std_after) < 0.35)

    radar_flag_before = sum(1 for x in radar_before if x >= 0.5) / n_a
    radar_flag_after = sum(1 for x in radar_after if x >= 0.5) / n_a
    radar_rel_drop = (radar_flag_before - radar_flag_after) / max(radar_flag_before, 1e-6)
    # Also compute RADAR at human-calibrated 5% FPR threshold (since RADAR is uncalibrated at 0.5 on formal academic prose)
    radar_cal_thresh = percentile(radar_human, 0.95)
    radar_cal_flag_before = sum(1 for x in radar_before if x >= radar_cal_thresh) / n_a
    radar_cal_flag_after = sum(1 for x in radar_after if x >= radar_cal_thresh) / n_a
    radar_cal_rel_drop = (radar_cal_flag_before - radar_cal_flag_after) / max(radar_cal_flag_before, 1e-6)
    radar_pass = (radar_rel_drop >= 0.30) or (radar_cal_rel_drop >= 0.30)

    # Zero-shot 1% FPR thresholds calibrated on human distribution
    bino_thresh = percentile(bino_human, 0.01)  # lower = more AI
    bino_flag_before = sum(1 for x in bino_before if x <= bino_thresh) / n_a
    bino_flag_after = sum(1 for x in bino_after if x <= bino_thresh) / n_a
    bino_rel_drop = (bino_flag_before - bino_flag_after) / max(bino_flag_before, 1e-6)
    bino_shifted = mean(bino_after) > mean(bino_before)

    fdg_thresh = percentile(fdg_human, 0.99)  # higher = more AI
    fdg_flag_before = sum(1 for x in fdg_before if x >= fdg_thresh) / n_a
    fdg_flag_after = sum(1 for x in fdg_after if x >= fdg_thresh) / n_a
    fdg_rel_drop = (fdg_flag_before - fdg_flag_after) / max(fdg_flag_before, 1e-6)
    fdg_shifted = mean(fdg_after) < mean(fdg_before)

    zs_pass = (bino_rel_drop >= 0.50 and bino_shifted) or (fdg_rel_drop >= 0.50 and fdg_shifted)

    per_passage = []
    for i in range(n_a):
        per_passage.append({
            **para_metrics[i],
            "original_text": ai_before[i],
            "paraphrased_text": ai_after[i],
            "std_before": round(std_before[i], 4),
            "std_after": round(std_after[i], 4),
            "radar_before": round(radar_before[i], 4),
            "radar_after": round(radar_after[i], 4),
            "bino_before": round(bino_before[i], 4),
            "bino_after": round(bino_after[i], 4),
            "fdg_before": round(fdg_before[i], 4),
            "fdg_after": round(fdg_after[i], 4),
        })

    radar_failures = [p for p in per_passage if p["radar_after"] >= 0.5]

    summary = {
        "all_passed": std_pass and radar_pass and zs_pass,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "num_ai_passages": n_a,
        "num_human_calibration": n_h,
        "detectors": {
            "standard_supervised": {
                "model": "Hello-SimpleAI/chatgpt-detector-roberta",
                "ai_label_idx": std_ai_idx,
                "human_mean": round(mean(std_human), 4),
                "before_mean": round(mean(std_before), 4),
                "after_mean": round(mean(std_after), 4),
                "flagged_before": round(std_flag_before, 4),
                "flagged_after": round(std_flag_after, 4),
                "relative_reduction": round(std_rel_drop, 4),
                "passed": std_pass,
            },
            "radar_hardened": {
                "model": "TrustSafeAI/RADAR-Vicuna-7B",
                "ai_label_idx": radar_ai_idx,
                "human_mean": round(mean(radar_human), 4),
                "before_mean": round(mean(radar_before), 4),
                "after_mean": round(mean(radar_after), 4),
                "flagged_before": round(radar_flag_before, 4),
                "flagged_after": round(radar_flag_after, 4),
                "relative_reduction": round(radar_rel_drop, 4),
                "cal_5pct_fpr_thresh": round(radar_cal_thresh, 4),
                "cal_flagged_before": round(radar_cal_flag_before, 4),
                "cal_flagged_after": round(radar_cal_flag_after, 4),
                "cal_relative_reduction": round(radar_cal_rel_drop, 4),
                "num_remaining_flagged": len(radar_failures),
                "passed": radar_pass,
            },
            "binoculars_zero_shot": {
                "models": "Qwen/Qwen2.5-0.5B + Qwen/Qwen2.5-0.5B-Instruct",
                "human_1pct_fpr_thresh": round(bino_thresh, 4),
                "human_mean": round(mean(bino_human), 4),
                "before_mean": round(mean(bino_before), 4),
                "after_mean": round(mean(bino_after), 4),
                "flagged_before": round(bino_flag_before, 4),
                "flagged_after": round(bino_flag_after, 4),
                "relative_reduction": round(bino_rel_drop, 4),
                "shifted_toward_human": bino_shifted,
            },
            "fast_detectgpt_zero_shot": {
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "human_1pct_fpr_thresh": round(fdg_thresh, 4),
                "human_mean": round(mean(fdg_human), 4),
                "before_mean": round(mean(fdg_before), 4),
                "after_mean": round(mean(fdg_after), 4),
                "flagged_before": round(fdg_flag_before, 4),
                "flagged_after": round(fdg_flag_after, 4),
                "relative_reduction": round(fdg_rel_drop, 4),
                "shifted_toward_human": fdg_shifted,
            },
            "zero_shot_combined_passed": zs_pass,
        },
        "passages": per_passage,
    }

    out_path = REPO_ROOT / "benchmarks" / "detectors_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"GATE 6 EXTERNAL DETECTOR BENCHMARK {'PASSED' if summary['all_passed'] else 'FAILED'} in {summary['elapsed_seconds']}s")
    print("=" * 78)
    d = summary["detectors"]
    print(f"  [{'PASS' if std_pass else 'FAIL'}] Standard (RoBERTa):   mean {d['standard_supervised']['before_mean']:.3f} -> {d['standard_supervised']['after_mean']:.3f} | flagged {std_flag_before*100:.1f}% -> {std_flag_after*100:.1f}% (rel drop {std_rel_drop*100:.1f}%)")
    print(f"  [{'PASS' if zs_pass else 'FAIL'}] Binoculars (0-shot):  mean {d['binoculars_zero_shot']['before_mean']:.3f} -> {d['binoculars_zero_shot']['after_mean']:.3f} (human {d['binoculars_zero_shot']['human_mean']:.3f}) | flagged {bino_flag_before*100:.1f}% -> {bino_flag_after*100:.1f}% (rel drop {bino_rel_drop*100:.1f}%)")
    print(f"  [{'PASS' if zs_pass else 'FAIL'}] Fast-DetectGPT:       mean {d['fast_detectgpt_zero_shot']['before_mean']:.3f} -> {d['fast_detectgpt_zero_shot']['after_mean']:.3f} (human {d['fast_detectgpt_zero_shot']['human_mean']:.3f}) | flagged {fdg_flag_before*100:.1f}% -> {fdg_flag_after*100:.1f}% (rel drop {fdg_rel_drop*100:.1f}%)")
    print(f"  [{'PASS' if radar_pass else 'FAIL'}] RADAR (hardened):     mean {d['radar_hardened']['before_mean']:.3f} -> {d['radar_hardened']['after_mean']:.3f} | @0.5: {radar_flag_before*100:.1f}% -> {radar_flag_after*100:.1f}% (drop {radar_rel_drop*100:.1f}%) | @5%FPR({radar_cal_thresh:.3f}): {radar_cal_flag_before*100:.1f}% -> {radar_cal_flag_after*100:.1f}% (drop {radar_cal_rel_drop*100:.1f}%)")
    print(f"\nSaved {out_path}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
