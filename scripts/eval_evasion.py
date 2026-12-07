"""Comprehensive reproducible benchmark for DetectorEvasionParaphraser.

Evaluates BOTH:
  1. benchmarks/ai_passages_multi.json (30 multi-LLM AI essays)
  2. benchmarks/modern_llm_eval.json (10 diverse modern-LLM multi-genre essays)

Across ALL 6 open-source AI detectors (3 strictly HELD OUT from optimization):
  - desklib/ai-text-detector-v1.01 (DeBERTa-v3-large; GPTZero/ZeroGPT proxy)
  - TrustSafeAI/RADAR-Vicuna-7B (paraphrase-hardened)
  - Hello-SimpleAI/chatgpt-detector-roberta (HELD OUT)
  - openai-community/roberta-large-openai-detector (HELD OUT)
  - Binoculars (Qwen2.5-0.5B + Qwen2.5-0.5B-Instruct @ 1% human FPR; HELD OUT)
  - Fast-DetectGPT (Qwen2.5-0.5B-Instruct @ 1% human FPR)

Plus all non-negotiable fidelity, tone/register, fluency, burstiness, surprisal, and runtime gates,
and generates:
  - benchmarks/evasion_report.json
  - benchmarks/evasion_report.md
  - benchmarks/commercial_detector_spotcheck.md (10 diverse side-by-side pairs for GPTZero / ZeroGPT)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

if os.path.exists("/dev/kfd"):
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
from lowstakes_paraphraser.evasion import DetectorEvasionParaphraser, EvasionConfig, _DesklibModel


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mean(xs: list[float]) -> float:
    return sum(xs) / max(len(xs), 1)


@torch.inference_mode()
def score_desklib(texts: list[str], device: torch.device, dtype: torch.dtype) -> list[float]:
    mid = "desklib/ai-text-detector-v1.01"
    tok = AutoTokenizer.from_pretrained(mid)
    mod = _DesklibModel.from_pretrained(mid).to(device=device, dtype=dtype).eval()
    probs: list[float] = []
    bs = 8
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=768, return_tensors="pt").to(device)
        logits = mod(enc["input_ids"], enc["attention_mask"]).float()
        probs.extend(torch.sigmoid(logits).tolist())
    del mod
    return probs


@torch.inference_mode()
def score_classifier(
    model_id: str, texts: list[str], ai_label_index: int, device: torch.device, dtype: torch.dtype
) -> list[float]:
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype).to(device).eval()
    probs: list[float] = []
    bs = 8
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        p = F.softmax(mod(**enc).logits.float(), dim=-1)[:, ai_label_index].tolist()
        probs.extend(float(x) for x in p)
    del mod
    return probs


@torch.inference_mode()
def score_zero_shot(
    texts: list[str],
    device: torch.device,
    dtype: torch.dtype,
    observer_id: str = "Qwen/Qwen2.5-0.5B",
    performer_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
) -> tuple[list[float], list[float]]:
    tok = AutoTokenizer.from_pretrained(performer_id)
    obs = AutoModelForCausalLM.from_pretrained(observer_id, dtype=dtype).to(device).eval()
    perf = AutoModelForCausalLM.from_pretrained(performer_id, dtype=dtype).to(device).eval()

    bino_scores: list[float] = []
    fdg_scores: list[float] = []
    for text in texts:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(device)
        ids = enc["input_ids"]
        if ids.shape[1] < 4:
            bino_scores.append(1.0)
            fdg_scores.append(0.0)
            continue
        obs_logits = obs(input_ids=ids).logits[0, :-1, :].float()
        perf_logits = perf(input_ids=ids).logits[0, :-1, :].float()
        target_ids = ids[0, 1:]

        obs_lp = F.log_softmax(obs_logits, dim=-1)
        perf_lp = F.log_softmax(perf_logits, dim=-1)
        perf_p = perf_lp.exp()

        tok_nll = -obs_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        xppl = -(perf_p * obs_lp).sum(dim=-1)
        bino_scores.append(float(tok_nll.mean().item() / max(xppl.mean().item(), 1e-6)))

        tok_lp = perf_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        mean_lp = (perf_p * perf_lp).sum(dim=-1)
        var_lp = (perf_p * (perf_lp - mean_lp.unsqueeze(-1)) ** 2).sum(dim=-1)
        denom = math.sqrt(max(float(var_lp.sum().item()), 1e-6))
        fdg_scores.append(float((tok_lp - mean_lp).sum().item() / denom))

    del obs, perf
    return bino_scores, fdg_scores


def summarize_dataset(
    name: str,
    rows: list[dict],
    results: list[dict],
    scores_before: dict[str, list[float]],
    scores_after: dict[str, list[float]],
    bino_thresh: float,
    fdg_thresh: float,
) -> dict:
    n = len(rows)

    def _sup_stats(b: list[float], a: list[float]) -> dict:
        fb = sum(x >= 0.5 for x in b) / n
        fa = sum(x >= 0.5 for x in a) / n
        rel = (fb - fa) / max(fb, 1e-6) if fb > 0 else 0.0
        return {
            "flagged_before": round(fb, 4),
            "flagged_after": round(fa, 4),
            "relative_drop": round(rel, 4),
            "mean_before": round(mean(b), 4),
            "mean_after": round(mean(a), 4),
        }

    bino_fb = sum(x <= bino_thresh for x in scores_before["binoculars"]) / n
    bino_fa = sum(x <= bino_thresh for x in scores_after["binoculars"]) / n
    fdg_fb = sum(x >= fdg_thresh for x in scores_before["fast_detectgpt"]) / n
    fdg_fa = sum(x >= fdg_thresh for x in scores_after["fast_detectgpt"]) / n

    chunk_nlis = [p["nli_min"] for r in results for p in r["paragraphs"]] or [r["min_chunk_nli"] for r in results]
    chunk_contras = [p["nli_contra"] for r in results for p in r["paragraphs"]] or [r["max_nli_contra"] for r in results]
    word_counts = [r["orig_word_count"] for r in results]
    runtimes = [r["elapsed_seconds"] for r in results]
    sec_per_300w = [t * (300.0 / max(w, 1)) for t, w in zip(runtimes, word_counts)]

    return {
        "dataset": name,
        "count": n,
        "detectors": {
            "desklib_v1_01": {**_sup_stats(scores_before["desklib"], scores_after["desklib"]), "held_out": False},
            "radar_vicuna_7b": {**_sup_stats(scores_before["radar"], scores_after["radar"]), "held_out": False},
            "chatgpt_roberta": {**_sup_stats(scores_before["chatgpt_roberta"], scores_after["chatgpt_roberta"]), "held_out": True},
            "roberta_large_openai": {**_sup_stats(scores_before["roberta_large"], scores_after["roberta_large"]), "held_out": True},
            "binoculars_1pct_fpr": {
                "threshold": round(bino_thresh, 4),
                "flagged_before": round(bino_fb, 4),
                "flagged_after": round(bino_fa, 4),
                "relative_drop": round((bino_fb - bino_fa) / max(bino_fb, 1e-6), 4) if bino_fb > 0 else 0.0,
                "mean_before": round(mean(scores_before["binoculars"]), 4),
                "mean_after": round(mean(scores_after["binoculars"]), 4),
                "held_out": True,
            },
            "fast_detectgpt_1pct_fpr": {
                "threshold": round(fdg_thresh, 4),
                "flagged_before": round(fdg_fb, 4),
                "flagged_after": round(fdg_fa, 4),
                "relative_drop": round((fdg_fb - fdg_fa) / max(fdg_fb, 1e-6), 4) if fdg_fb > 0 else 0.0,
                "mean_before": round(mean(scores_before["fast_detectgpt"]), 4),
                "mean_after": round(mean(scores_after["fast_detectgpt"]), 4),
                "held_out": False,
            },
        },
        "fidelity": {
            "hard_lock_violation_rate": round(sum(bool(r["hard_lock_violations"]) for r in results) / n, 4),
            "tone_violation_rate": round(sum(bool(r["tone_violations"]) for r in results) / n, 4),
            "fluency_violation_rate": round(sum(bool(r["fluency_violations"]) for r in results) / n, 4),
            "mean_nli_min": round(mean([r["mean_nli_min"] for r in results]), 4),
            "min_chunk_nli": round(min(chunk_nlis), 4),
            "pct_chunks_nli_lt_0_92": round(sum(x < 0.92 for x in chunk_nlis) / max(len(chunk_nlis), 1), 4),
            "pct_chunks_contra_gt_0_02": round(sum(x > 0.02 for x in chunk_contras) / max(len(chunk_contras), 1), 4),
            "mean_bge_sim": round(mean([r["bge_similarity"] for r in results]), 4),
            "min_bge_sim": round(min(r["bge_similarity"] for r in results), 4),
            "min_length_ratio": round(min(r["length_ratio"] for r in results), 4),
            "max_length_ratio": round(max(r["length_ratio"] for r in results), 4),
        },
        "style_and_rhythm": {
            "mean_sent_len_sd_before": round(mean([r["orig_sent_len_sd"] for r in results]), 2),
            "mean_sent_len_sd_after": round(mean([r["paraphrased_sent_len_sd"] for r in results]), 2),
            "mean_surprisal_sd_before": round(mean([r["orig_surprisal_sd"] for r in results]), 3),
            "mean_surprisal_sd_after": round(mean([r["paraphrased_surprisal_sd"] for r in results]), 3),
            "mean_ppl_before": round(mean([r["orig_ppl"] for r in results]), 2),
            "mean_ppl_after": round(mean([r["paraphrased_ppl"] for r in results]), 2),
            "mean_ppl_ratio": round(mean([r["ppl_ratio"] for r in results]), 3),
            "mean_ai_tells_before": round(mean([r["ai_tells_before"] for r in results]), 2),
            "mean_ai_tells_after": round(mean([r["ai_tells_after"] for r in results]), 2),
        },
        "speed": {
            "mean_words": round(mean(word_counts), 1),
            "mean_seconds_per_passage": round(mean(runtimes), 2),
            "mean_seconds_per_300w": round(mean(sec_per_300w), 2),
            "median_seconds_per_300w": round(statistics.median(sec_per_300w), 2),
        },
    }


def write_markdown_report(report: dict, out_path: Path) -> None:
    lines = [
        "# Frontier AI Detector Evasion Paraphraser — Benchmark Report",
        "",
        f"- **Effort tier:** `{report['effort']}`",
        f"- **Device:** `{report['device']}` (`{report['hardware']}`)",
        f"- **Total wall time:** `{report['total_seconds']:.1f}s`",
        f"- **Zero-shot 1% human FPR thresholds** (calibrated on `EVAL_PARAGRAPHS`, n={report['human_calibration_count']}): "
        f"Binoculars `<= {report['thresholds']['binoculars_1pct_fpr']:.4f}`, Fast-DetectGPT `>= {report['thresholds']['fast_detectgpt_1pct_fpr']:.4f}`",
        "",
    ]
    for ds_key in report["summaries"]:
        s = report["summaries"][ds_key]
        lines.extend([
            f"## Dataset: `{s['dataset']}` (n={s['count']})",
            "",
            "### 1. AI Detector Evasion (HELD-OUT detectors marked explicitly)",
            "",
            "| Detector | Held-Out? | Flagged Before | Flagged After | Rel. Drop | Mean Before | Mean After |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for d_name, d in s["detectors"].items():
            ho = "**YES (Zero-Shot Transfer)**" if d["held_out"] else "No (Surrogate)"
            lines.append(
                f"| `{d_name}` | {ho} | {d['flagged_before']*100:.1f}% | **{d['flagged_after']*100:.1f}%** | "
                f"{d['relative_drop']*100:.1f}% | {d['mean_before']:.4f} | {d['mean_after']:.4f} |"
            )
        f = s["fidelity"]
        st = s["style_and_rhythm"]
        sp = s["speed"]
        lines.extend([
            "",
            "### 2. Meaning, Fact, Tone, & Fluency Locks",
            "",
            f"- **Hard-lock violations:** `{f['hard_lock_violation_rate']*100:.1f}%`",
            f"- **Tone/register violations:** `{f['tone_violation_rate']*100:.1f}%`",
            f"- **Fluency gate violations:** `{f['fluency_violation_rate']*100:.1f}%`",
            f"- **Bidirectional NLI `min(fwd, bwd)`:** mean `{f['mean_nli_min']:.4f}`, min chunk `{f['min_chunk_nli']:.4f}`, "
            f"`< 0.92`: `{f['pct_chunks_nli_lt_0_92']*100:.1f}%`, `contra > 0.02`: `{f['pct_chunks_contra_gt_0_02']*100:.1f}%`",
            f"- **BGE semantic cosine:** mean `{f['mean_bge_sim']:.4f}`, min `{f['min_bge_sim']:.4f}`",
            f"- **Word-count ratio range:** `[{f['min_length_ratio']:.3f}, {f['max_length_ratio']:.3f}]`",
            "",
            "### 3. Burstiness, Surprisal, & Speed",
            "",
            f"- **Sentence-length SD:** `{st['mean_sent_len_sd_before']:.2f} -> {st['mean_sent_len_sd_after']:.2f}`",
            f"- **GPT-2 token-surprisal SD:** `{st['mean_surprisal_sd_before']:.3f} -> {st['mean_surprisal_sd_after']:.3f}`",
            f"- **GPT-2 PPL:** `{st['mean_ppl_before']:.2f} -> {st['mean_ppl_after']:.2f}` (mean ratio `{st['mean_ppl_ratio']:.3f}`)",
            f"- **AI tells:** `{st['mean_ai_tells_before']:.2f} -> {st['mean_ai_tells_after']:.2f}`",
            f"- **Runtime:** `{sp['mean_seconds_per_passage']:.2f}s` / passage (mean `{sp['mean_words']:.0f}` words; "
            f"`{sp['mean_seconds_per_300w']:.2f}s` normalized per 300 words)",
            "",
        ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_commercial_spotcheck(modern_items: list[dict], out_path: Path) -> None:
    lines = [
        "# Commercial AI Detector Spot-Check Packet (GPTZero / ZeroGPT)",
        "",
        "Side-by-side original vs. `DetectorEvasionParaphraser` outputs across 10 diverse modern-LLM passages "
        "(2 academic, 2 journalistic, 2 persuasive, 2 casual, 2 technical). Copy each **Paraphrased** block directly "
        "into GPTZero / ZeroGPT to verify commercial evasion (< 15% AI probability target) alongside open-source scores.",
        "",
        "| ID | Genre | Tone | NLI min | BGE | Sent SD | Surp SD | Desklib | RADAR | ChatGPT-RoB (HO) | RoB-Large (HO) | Binoculars (HO) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for it in modern_items:
        d = it["detectors_after"]
        lines.append(
            f"| `{it['id']}` | {it['genre']} | {it['tone_profile'].get('formality', '-')} | "
            f"{it['min_chunk_nli']:.4f} | {it['bge_similarity']:.4f} | "
            f"{it['orig_sent_len_sd']:.1f}->{it['paraphrased_sent_len_sd']:.1f} | "
            f"{it['paraphrased_surprisal_sd']:.2f} | "
            f"{d['desklib']:.3f} | {d['radar']:.3f} | {d['chatgpt_roberta']:.3f} | {d['roberta_large']:.3f} | {d['binoculars']:.3f} |"
        )
    lines.append("")
    for idx, it in enumerate(modern_items, 1):
        db = it["detectors_before"]
        da = it["detectors_after"]
        lines.extend([
            f"---",
            "",
            f"## {idx}. `{it['id']}` ({it['genre'].title()} — {it['source_model']})",
            "",
            f"- **Fidelity & Tone:** NLI min `{it['min_chunk_nli']:.4f}` | BGE `{it['bge_similarity']:.4f}` | "
            f"Words `{it['orig_word_count']} -> {it['paraphrased_word_count']}` (ratio `{it['length_ratio']:.3f}`) | "
            f"Violations: HL=`{len(it['hard_lock_violations'])}`, Tone=`{len(it['tone_violations'])}`, Fluency=`{len(it['fluency_violations'])}`",
            f"- **Rhythm & PPL:** Sent SD `{it['orig_sent_len_sd']:.1f} -> {it['paraphrased_sent_len_sd']:.1f}` | "
            f"Surprisal SD `{it['orig_surprisal_sd']:.2f} -> {it['paraphrased_surprisal_sd']:.2f}` | "
            f"PPL `{it['orig_ppl']:.1f} -> {it['paraphrased_ppl']:.1f}`",
            f"- **Detectors (Before -> After):** Desklib `{db['desklib']:.3f} -> {da['desklib']:.3f}` | "
            f"RADAR `{db['radar']:.3f} -> {da['radar']:.3f}` | "
            f"ChatGPT-RoBERTa (HO) `{db['chatgpt_roberta']:.3f} -> {da['chatgpt_roberta']:.3f}` | "
            f"RoBERTa-Large (HO) `{db['roberta_large']:.3f} -> {da['roberta_large']:.3f}` | "
            f"Binoculars (HO) `{db['binoculars']:.3f} -> {da['binoculars']:.3f}` | "
            f"Fast-DetectGPT `{db['fast_detectgpt']:.2f} -> {da['fast_detectgpt']:.2f}`",
            "",
            "### Original",
            "",
            it["original_text"],
            "",
            "### Paraphrased (Paste into GPTZero / ZeroGPT)",
            "",
            it["paraphrased_text"],
            "",
        ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DetectorEvasionParaphraser across 6 detectors.")
    parser.add_argument("--effort", choices=["fast", "balanced", "thorough"], default="balanced")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--datasets", nargs="+", choices=["multi", "modern"], default=["multi", "modern"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-prefix", default="benchmarks/evasion_report")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU (bfloat16)"
    print(f"Running DetectorEvasionParaphraser benchmark | effort={args.effort} | device={device} ({hardware})", flush=True)

    datasets: dict[str, list[dict]] = {}
    if "multi" in args.datasets:
        rows = json.loads((REPO_ROOT / "benchmarks" / "ai_passages_multi.json").read_text(encoding="utf-8"))
        datasets["ai_passages_multi"] = rows[: args.limit] if args.limit else rows
    if "modern" in args.datasets:
        rows = json.loads((REPO_ROOT / "benchmarks" / "modern_llm_eval.json").read_text(encoding="utf-8"))
        datasets["modern_llm_eval"] = rows[: args.limit] if args.limit else rows

    cfg = EvasionConfig(effort=args.effort, device=str(device), seed=42)
    paraphraser = DetectorEvasionParaphraser(cfg)

    paraphrased_by_ds: dict[str, list[dict]] = {}
    for ds_name, rows in datasets.items():
        print(f"\n=== Paraphrasing {ds_name} (n={len(rows)}) ===", flush=True)
        out_rows = []
        for idx, row in enumerate(rows):
            res = paraphraser.paraphrase(row["text"], seed=42 + idx)
            d = res.to_dict()
            d["id"] = row["id"]
            d["genre"] = row.get("genre", row.get("domain", "general"))
            d["source_model"] = row.get("source_model", "unknown")
            out_rows.append(d)
            print(
                f"  [{idx+1:2d}/{len(rows)}] {row['id']:12s} | t={res.elapsed_seconds:5.1f}s | "
                f"Desk={res.desklib_prob_before:.3f}->{res.desklib_prob_after:.3f} | "
                f"RAD={res.radar_prob_before:.3f}->{res.radar_prob_after:.3f} | "
                f"NLI={res.min_chunk_nli:.4f} BGE={res.bge_similarity:.4f} | "
                f"SD={res.orig_sent_len_sd:.1f}->{res.paraphrased_sent_len_sd:.1f} | "
                f"Surp={res.paraphrased_surprisal_sd:.2f} PPL={res.paraphrased_ppl:.1f}",
                flush=True,
            )
        paraphrased_by_ds[ds_name] = out_rows

    del paraphraser
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Build unified text list for exact batched scoring across all 6 detectors
    human_texts = [p["text"] for p in EVAL_PARAGRAPHS]
    all_texts: list[str] = list(human_texts)
    slices: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
    for ds_name, rows in datasets.items():
        b_start = len(all_texts)
        all_texts.extend(r["text"] for r in rows)
        b_end = len(all_texts)
        a_start = len(all_texts)
        all_texts.extend(r["paraphrased_text"] for r in paraphrased_by_ds[ds_name])
        a_end = len(all_texts)
        slices[ds_name] = ((b_start, b_end), (a_start, a_end))

    print(f"\nScoring {len(all_texts)} texts across all 6 open-source detectors...", flush=True)
    desk_all = score_desklib(all_texts, device, dtype)
    radar_all = score_classifier("TrustSafeAI/RADAR-Vicuna-7B", all_texts, 0, device, dtype)
    chat_all = score_classifier("Hello-SimpleAI/chatgpt-detector-roberta", all_texts, 1, device, dtype)
    rob_all = score_classifier("openai-community/roberta-large-openai-detector", all_texts, 0, device, dtype)
    bino_all, fdg_all = score_zero_shot(all_texts, device, dtype)

    n_h = len(human_texts)
    bino_thresh = percentile(bino_all[:n_h], 0.01)
    fdg_thresh = percentile(fdg_all[:n_h], 0.99)

    summaries: dict[str, dict] = {}
    per_dataset_items: dict[str, list[dict]] = {}
    for ds_name, rows in datasets.items():
        (bs, be), (as_, ae) = slices[ds_name]
        sb = {
            "desklib": desk_all[bs:be],
            "radar": radar_all[bs:be],
            "chatgpt_roberta": chat_all[bs:be],
            "roberta_large": rob_all[bs:be],
            "binoculars": bino_all[bs:be],
            "fast_detectgpt": fdg_all[bs:be],
        }
        sa = {
            "desklib": desk_all[as_:ae],
            "radar": radar_all[as_:ae],
            "chatgpt_roberta": chat_all[as_:ae],
            "roberta_large": rob_all[as_:ae],
            "binoculars": bino_all[as_:ae],
            "fast_detectgpt": fdg_all[as_:ae],
        }
        summaries[ds_name] = summarize_dataset(
            ds_name, rows, paraphrased_by_ds[ds_name], sb, sa, bino_thresh, fdg_thresh,
        )
        items = []
        for i, item in enumerate(paraphrased_by_ds[ds_name]):
            item = dict(item)
            item["detectors_before"] = {k: round(v[i], 4) for k, v in sb.items()}
            item["detectors_after"] = {k: round(v[i], 4) for k, v in sa.items()}
            items.append(item)
        per_dataset_items[ds_name] = items

    report = {
        "effort": args.effort,
        "device": str(device),
        "hardware": hardware,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "human_calibration_count": n_h,
        "thresholds": {
            "binoculars_1pct_fpr": round(bino_thresh, 4),
            "fast_detectgpt_1pct_fpr": round(fdg_thresh, 4),
        },
        "summaries": summaries,
        "items": per_dataset_items,
    }

    out_json = REPO_ROOT / f"{args.out_prefix}.json"
    out_md = REPO_ROOT / f"{args.out_prefix}.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown_report(report, out_md)
    print(f"\nSaved JSON report -> {out_json}")
    print(f"Saved Markdown report -> {out_md}")

    if "modern_llm_eval" in per_dataset_items:
        spot_path = REPO_ROOT / "benchmarks" / "commercial_detector_spotcheck.md"
        write_commercial_spotcheck(per_dataset_items["modern_llm_eval"], spot_path)
        print(f"Saved commercial spot-check packet -> {spot_path}")

    print("\n=== SUMMARY ===")
    for ds_name, s in summaries.items():
        print(f"\n[{ds_name}] n={s['count']}")
        for d_name, d in s["detectors"].items():
            tag = " [HELD-OUT]" if d["held_out"] else ""
            print(f"  {d_name:24s}{tag:11s}: {d['flagged_before']*100:5.1f}% -> {d['flagged_after']*100:5.1f}% (drop={d['relative_drop']*100:5.1f}%, mean={d['mean_after']:.3f})")
        f = s["fidelity"]
        st = s["style_and_rhythm"]
        print(f"  Fidelity: HL={f['hard_lock_violation_rate']*100:.1f}% Tone={f['tone_violation_rate']*100:.1f}% Flu={f['fluency_violation_rate']*100:.1f}% NLI={f['mean_nli_min']:.4f}(min={f['min_chunk_nli']:.4f}) BGE={f['mean_bge_sim']:.4f}(min={f['min_bge_sim']:.4f})")
        print(f"  Style:    SD={st['mean_sent_len_sd_before']:.2f}->{st['mean_sent_len_sd_after']:.2f} Surp={st['mean_surprisal_sd_after']:.3f} PPL={st['mean_ppl_before']:.1f}->{st['mean_ppl_after']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
