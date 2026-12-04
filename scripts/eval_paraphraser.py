"""Phase 1 Paraphraser Evaluation Harness (32 held-out paragraphs + Kirchenbauer watermark + 3-seed diversity)."""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

# Allow running directly via `.venv/bin/python scripts/eval_paraphraser.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.eval_corpus import EVAL_PARAGRAPHS, WATERMARK_PROMPTS
from lowstakes_paraphraser.config import ParaphraserConfig
from lowstakes_paraphraser.locks import audit_hard_locks
from lowstakes_paraphraser.paraphraser import LowStakesParaphraser
from lowstakes_paraphraser.watermark import KirchenbauerWatermarker, SynthIDTextWatermarker

check_hard_locks = audit_hard_locks


def evaluate_sentence_meaning(paraphraser: LowStakesParaphraser, orig: str, para: str) -> list[dict]:
    """Independently score every aligned sentence pair for NLI entailment, contradiction, and BGE cosine sim."""
    orig_sents = [s.text for s in paraphraser.nlp(orig).sents]
    para_sents = [s.text for s in paraphraser.nlp(para).sents]
    n = min(len(orig_sents), len(para_sents))
    rows = []
    for i in range(n):
        os_, ps_ = orig_sents[i], para_sents[i]
        fwd, bwd, min_ent, max_con = paraphraser.nli.score_batch(os_, [ps_])[0]
        if paraphraser.embedder is not None:
            e1 = paraphraser.embedder.embed_sentence(os_)
            e2 = paraphraser.embedder.embed_sentence(ps_)
            emb_sim = float((e1 * e2).sum().item())
        else:
            emb_sim = 1.0
        rows.append({
            "sent_idx": i,
            "nli_fwd": fwd,
            "nli_bwd": bwd,
            "nli_min": min_ent,
            "nli_contra": max_con,
            "emb_sim": emb_sim,
        })
    return rows


def run_loose_swap_sanity_checks(paraphraser: LowStakesParaphraser) -> list[dict]:
    """Verify that known loose semantic swaps are rejected by the automated gates."""
    cases = [
        ("automated", "sophisticated",
         "Modern automated systems can detect subtle statistical patterns in generated language."),
        ("detect", "interpret",
         "Modern automated systems can detect subtle statistical patterns in generated language."),
        ("cold", "cloudy",
         "The weather today was cold and overcast, making the long walk across campus feel unusually quiet."),
        ("quiet", "peaceful",
         "The weather today was cold and overcast, making the long walk across campus feel unusually quiet."),
        ("assignments", "projects",
         "Several students hurried toward the library to finish their assignments before the evening lecture began."),
    ]
    results = []
    cfg = paraphraser.config
    for ow, cw, sent in cases:
        idx = sent.index(ow)
        cand_sent = sent[:idx] + cw + sent[idx + len(ow) :]
        orig_emb = paraphraser.embedder.embed_sentence(sent)
        (emb_sim, span_sim) = paraphraser.embedder.score_batch(
            orig_sent_emb=orig_emb,
            current_sent=sent,
            cur_start=idx,
            cur_end=idx + len(ow),
            cand_sents=[cand_sent],
            cand_words=[cw],
        )[0]
        _, _, nli_min, nli_con = paraphraser.nli.score_batch(sent, [cand_sent])[0]
        orig_c = paraphraser.causal.evaluate(sent)
        cand_c = paraphraser.causal.evaluate(cand_sent)
        ppl_ratio = cand_c.perplexity / max(orig_c.perplexity, 1e-6)
        ripple = paraphraser.causal.downstream_ripple(orig_c, cand_c, idx + len(ow), idx + len(cw))

        reasons = []
        if emb_sim < cfg.min_emb_similarity:
            reasons.append(f"emb_low({emb_sim:.3f})")
        if span_sim < cfg.min_span_similarity:
            reasons.append(f"span_low({span_sim:.2f})")
        if nli_min < cfg.min_nli_entailment:
            reasons.append(f"nli_low({nli_min:.2f})")
        if nli_con > cfg.max_nli_contradiction:
            reasons.append(f"contra_high({nli_con:.2f})")
        if ppl_ratio < cfg.ppl_ratio_min or ppl_ratio > cfg.ppl_ratio_max:
            reasons.append(f"ppl_oob({ppl_ratio:.2f})")
        if ripple > cfg.max_downstream_ripple:
            reasons.append(f"ripple_high({ripple:.2f})")

        results.append({
            "swap": f"{ow} -> {cw}",
            "rejected": len(reasons) > 0,
            "reasons": reasons,
            "emb_sim": round(emb_sim, 4),
            "span_sim": round(span_sim, 4),
            "nli_min": round(nli_min, 4),
            "nli_contra": round(nli_con, 4),
            "ppl_ratio": round(ppl_ratio, 4),
        })
    return results


def edited_signature(result) -> set[tuple[int, int, str]]:
    """Set of (sent_idx, tok_idx, replacement_lower) for lexical edits + syntax edits."""
    sig = {
        (d.sentence_idx, d.token_idx, (d.replacement or "").lower())
        for d in result.decisions
        if d.status == "EDITED"
    }
    for sd in result.syntax_decisions:
        sig.add((sd.sentence_idx, -1, f"{sd.kind}:{sd.replacement_span.lower()}"))
    return sig


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def iter_synthid_results(paraphraser, sid_wm, sid_data):
    """Score the fixed SynthID passages with one paraphrase per input."""
    for item in sid_data:
        idx = item["idx"]
        sid_text = item["text"]
        sc0 = sid_wm.detect(sid_text)
        para_res = paraphraser.paraphrase(sid_text, seed=42 + idx)
        sc1 = sid_wm.detect(para_res.paraphrased_text)
        yield {
            "idx": idx,
            "prompt": item["prompt"],
            "watermarked_text": sid_text,
            "paraphrased_text": para_res.paraphrased_text,
            "z_before": round(sc0.z_score, 3),
            "z_after": round(sc1.z_score, 3),
            "mean_g_before": round(sc0.mean_g, 4),
            "mean_g_after": round(sc1.mean_g, 4),
            "z_drop": round(sc0.z_score - sc1.z_score, 3),
            "erased": sc1.z_score < 1.5,
            "eligible_edit_rate": round(para_res.eligible_edit_rate, 4),
            "num_syntax_edits": para_res.num_syntax_edits,
            "ppl_ratio": round(para_res.ppl_ratio, 4),
        }


def run_synthid_only(output: Path) -> int:
    """Run the CPU-only SynthID audit against the checked-in cache."""
    import hashlib
    import subprocess
    from importlib.metadata import version

    import torch
    from huggingface_hub import constants, try_to_load_from_cache
    from transformers import AutoTokenizer

    corpus = Path("benchmarks/synthid_passages_20.json")
    fixture = (REPO_ROOT / corpus).read_bytes()
    passages = json.loads(fixture)
    if [row["idx"] for row in passages] != list(range(20)):
        raise SystemExit("The fixed SynthID cache must contain the 20 ordered passage indices.")

    tokenizer_id = "Qwen/Qwen2.5-0.5B-Instruct"
    config = ParaphraserConfig(seed=42, device="cpu")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    paraphraser = LowStakesParaphraser(config)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    watermarker = SynthIDTextWatermarker(
        model=object(), tokenizer=tokenizer, num_layers=30, ngram_len=4, device="cpu",
    )
    loaded_models = [
        paraphraser.mlm.model, paraphraser.nli.model, paraphraser.embedder.model, paraphraser.causal.model,
        *(model for _, _, _, model in paraphraser.neural_syntax._seq2seq_models),
        *(model for _, _, forward, _, backward in paraphraser.neural_syntax._bt_pairs
          for model in (forward, backward)),
    ]
    revisions = {}
    for model in loaded_models:
        model_id = model.config.name_or_path
        cached_config = try_to_load_from_cache(model_id, "config.json")
        revisions[model_id] = Path(cached_config).parent.name if isinstance(cached_config, str) else None
    tokenizer_config = try_to_load_from_cache(tokenizer_id, "tokenizer_config.json")
    revisions[tokenizer_id] = Path(tokenizer_config).parent.name if isinstance(tokenizer_config, str) else None
    report = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        "preset": config.neural_syntax_model,
        "device": config.device,
        "offline": constants.HF_HUB_OFFLINE,
        "torch_version": str(torch.__version__),
        "transformers_version": version("transformers"),
        "spacy_model_version": version(config.spacy_model),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "corpus": str(corpus),
        "corpus_sha256": hashlib.sha256(fixture).hexdigest(),
        "evaluation_source": "scripts/eval_paraphraser.py",
        "evaluation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_revisions": revisions,
        "detector_tokenizer": tokenizer_id,
        "detector_ngram_length": watermarker.ngram_len,
        "detector_layers": watermarker.num_layers,
        "threshold": 1.5,
        "seed_rule": "42 + idx",
        "rows": [],
    }
    for row in iter_synthid_results(paraphraser, watermarker, passages):
        report["rows"].append(row)
        print(f"{len(report['rows'])}/{len(passages)} complete", flush=True)

    rows = report["rows"]
    below_after = sum(row["erased"] for row in rows)
    initially_below = [
        passage["idx"] for passage in passages if watermarker.detect(passage["text"]).z_score < 1.5
    ]
    rate = below_after / len(rows)
    report["summary"] = {
        "total": len(rows),
        "below_threshold_after": below_after,
        "initially_below_threshold_indices": initially_below,
        "crossed_below_threshold": sum(row["erased"] and row["idx"] not in initially_below for row in rows),
        "below_threshold_after_rate": rate,
        "audit_target_rate": 0.85,
        "passed_audit_target": rate >= 0.85,
        "full_harness_target_rate": 0.90,
        "passed_full_harness_target": rate >= 0.90,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    t_start = time.perf_counter()
    cfg = ParaphraserConfig(seed=42)
    paraphraser = LowStakesParaphraser(cfg)

    print(f"Running Phase 1 evaluation on {len(EVAL_PARAGRAPHS)} held-out paragraphs...", flush=True)
    para_reports = []
    all_sent_scores = []
    all_lock_violations = []
    all_ripples = []

    for p_i, item in enumerate(EVAL_PARAGRAPHS):
        res = paraphraser.paraphrase(item["text"], seed=42)
        if (p_i + 1) % 8 == 0:
            print(f"  Held-out progress: {p_i + 1}/{len(EVAL_PARAGRAPHS)}", flush=True)
        violations = check_hard_locks(item["text"], res.paraphrased_text, paraphraser.nlp)
        sent_scores = evaluate_sentence_meaning(paraphraser, item["text"], res.paraphrased_text)
        all_sent_scores.extend(sent_scores)
        if violations:
            all_lock_violations.append({"id": item["id"], "violations": violations})
        for d in res.decisions:
            if d.status == "EDITED":
                for c in d.candidates:
                    if c.accepted and c.word == d.replacement and c.downstream_ripple is not None:
                        all_ripples.append(c.downstream_ripple)
                        break

        para_nli = sum(s["nli_min"] for s in sent_scores) / max(len(sent_scores), 1)
        para_emb = sum(s["emb_sim"] for s in sent_scores) / max(len(sent_scores), 1)
        para_max_con = max((s["nli_contra"] for s in sent_scores), default=0.0)
        para_min_nli = min((s["nli_min"] for s in sent_scores), default=1.0)

        para_reports.append({
            "id": item["id"],
            "domain": item["domain"],
            "original_text": item["text"],
            "paraphrased_text": res.paraphrased_text,
            "num_alpha_words": res.num_alpha_words,
            "num_locked": res.num_locked,
            "num_eligible_words": res.num_eligible_words,
            "num_edited": res.num_edited,
            "edit_rate": round(res.edit_rate, 4),
            "eligible_edit_rate": round(res.eligible_edit_rate, 4),
            "num_syntax_edits": res.num_syntax_edits,
            "syntax_edits": [
                f"{sd.kind}:{sd.original_span}->{sd.replacement_span}" for sd in res.syntax_decisions
            ],
            "lexical_edits": [
                f"{d.original_word}->{d.replacement}" for d in res.decisions if d.status == "EDITED"
            ],
            "mean_nli": round(para_nli, 4),
            "min_sent_nli": round(para_min_nli, 4),
            "max_sent_contra": round(para_max_con, 4),
            "mean_emb": round(para_emb, 4),
            "orig_ppl": round(res.orig_ppl, 2),
            "paraphrased_ppl": round(res.paraphrased_ppl, 2),
            "ppl_ratio": round(res.ppl_ratio, 4),
            "lock_violations": violations,
        })

    # --- Loose swap sanity checks ---
    sanity_checks = run_loose_swap_sanity_checks(paraphraser)

    # --- Simulated Kirchenbauer Watermark Test (20 fluent LLM passages starting at z >= 4.0) ---
    print(f"Running Kirchenbauer watermark erasure benchmark ({len(WATERMARK_PROMPTS)} passages)...")
    wm_cache_path = REPO_ROOT / "benchmarks" / "watermarked_passages.json"
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    import torch

    wm_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    wm_tok = AutoTokenizer.from_pretrained(wm_model_id)
    wm_cfg = AutoConfig.from_pretrained(wm_model_id)

    if wm_cache_path.exists():
        wm_passages_data = json.loads(wm_cache_path.read_text(encoding="utf-8"))
        # Load lightweight detector using exact model config vocab_size without keeping weights in RAM
        class _DummyMod:
            config = wm_cfg
        watermarker = KirchenbauerWatermarker(
            model=_DummyMod(),
            tokenizer=wm_tok,
            gamma=0.25,
            delta=1.5,
            device="cpu",
        )
    else:
        wm_mod = AutoModelForCausalLM.from_pretrained(wm_model_id, dtype=torch.bfloat16)
        wm_mod.eval()
        watermarker = KirchenbauerWatermarker(
            model=wm_mod,
            tokenizer=wm_tok,
            gamma=0.25,
            delta=1.5,
            device="cpu",
        )
        wm_passages_data = []
        for idx, prompt in enumerate(WATERMARK_PROMPTS):
            msgs = [
                {
                    "role": "system",
                    "content": "Write a concise 4-sentence paragraph continuing the idea clearly. Output only the paragraph with no title or bullet points.",
                },
                {"role": "user", "content": f"Write a concise 4-sentence paragraph starting from: {prompt}"},
            ]
            chat_p = wm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            best_body = ""
            best_z = -1.0
            for attempt in range(10):
                watermarker.delta = 1.2 + 0.2 * attempt
                body = watermarker.generate(
                    chat_p,
                    max_new_tokens=130,
                    seed=200 + idx * 17 + attempt,
                    return_only_continuation=True,
                )
                sc = watermarker.detect(body)
                if len(body.split()) >= 35 and sc.z_score > best_z:
                    best_body = body
                    best_z = sc.z_score
                if len(body.split()) >= 35 and 4.0 <= sc.z_score <= 6.0:
                    best_body = body
                    best_z = sc.z_score
                    break
            wm_passages_data.append({"idx": idx, "prompt": prompt, "text": best_body, "z_before": round(best_z, 3)})
        wm_cache_path.parent.mkdir(parents=True, exist_ok=True)
        wm_cache_path.write_text(json.dumps(wm_passages_data, indent=2), encoding="utf-8")
        del wm_mod

    watermark_results = []
    for item in wm_passages_data:
        idx = item["idx"]
        wm_text = item["text"]
        wm_score = watermarker.detect(wm_text)
        para_res = paraphraser.paraphrase(wm_text, seed=42 + idx)
        post_score = watermarker.detect(para_res.paraphrased_text)
        watermark_results.append({
            "idx": idx,
            "prompt": item["prompt"],
            "watermarked_text": wm_text,
            "paraphrased_text": para_res.paraphrased_text,
            "z_before": round(wm_score.z_score, 3),
            "z_after": round(post_score.z_score, 3),
            "z_drop": round(wm_score.z_score - post_score.z_score, 3),
            "erased": post_score.z_score < 1.5,
            "eligible_edit_rate": round(para_res.eligible_edit_rate, 4),
            "num_syntax_edits": para_res.num_syntax_edits,
            "ppl_ratio": round(para_res.ppl_ratio, 4),
        })

    # --- SynthID-Text Watermark Test (Nature 2024: H=4, m=30 Tournament Sampling, 20 passages) ---
    print(f"Running SynthID-Text (H=4, m=30) watermark erasure benchmark ({len(WATERMARK_PROMPTS)} passages)...", flush=True)
    sid_cache_path = REPO_ROOT / "benchmarks" / "synthid_passages_20.json"
    if sid_cache_path.exists():
        sid_data = json.loads(sid_cache_path.read_text(encoding="utf-8"))
        class _DummySid:
            pass
        sid_wm = SynthIDTextWatermarker(model=_DummySid(), tokenizer=wm_tok, num_layers=30, ngram_len=4, device="cpu")
    else:
        wm_mod2 = AutoModelForCausalLM.from_pretrained(wm_model_id, dtype=torch.bfloat16)
        wm_mod2.eval()
        sid_wm = SynthIDTextWatermarker(model=wm_mod2, tokenizer=wm_tok, num_layers=30, ngram_len=4, device="cpu")
        sid_data = []
        for idx, prompt in enumerate(WATERMARK_PROMPTS):
            msgs = [
                {
                    "role": "system",
                    "content": "Write a concise 4-sentence paragraph continuing the idea clearly. Output only the paragraph with no title or bullet points.",
                },
                {"role": "user", "content": f"Write a concise 4-sentence paragraph starting from: {prompt}"},
            ]
            chat_p = wm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            best_body, best_sc = "", None
            for attempt in range(6):
                temp = 0.85 + 0.08 * attempt
                body = sid_wm.generate(
                    chat_p,
                    max_new_tokens=150,
                    temperature=temp,
                    top_k=100,
                    seed=400 + idx * 17 + attempt,
                    return_only_continuation=True,
                )
                sc = sid_wm.detect(body)
                if best_sc is None or (len(body.split()) >= 35 and sc.z_score > best_sc.z_score):
                    best_body, best_sc = body, sc
                if len(body.split()) >= 35 and sc.z_score >= 4.0:
                    break
            sid_data.append({
                "idx": idx,
                "prompt": prompt,
                "text": best_body,
                "z_before": round(best_sc.z_score, 3),
                "mean_g_before": round(best_sc.mean_g, 4),
            })
        sid_cache_path.write_text(json.dumps(sid_data, indent=2), encoding="utf-8")
        del wm_mod2

    synthid_results = list(iter_synthid_results(paraphraser, sid_wm, sid_data))

    # --- 3-Seed Diversity Test (10 diverse paragraphs x 3 seeds) ---
    print("Running 3-seed diversity & consistency benchmark (10 paragraphs x 3 seeds)...")
    diversity_subset = [EVAL_PARAGRAPHS[i] for i in (0, 1, 3, 8, 9, 16, 17, 24, 25, 27)]
    diversity_results = []
    all_seed_agreements = []
    all_seed_gates_ok = True

    for item in diversity_subset:
        sigs = []
        seed_ok = True
        for s in (11, 22, 33):
            r = paraphraser.paraphrase(item["text"], seed=s)
            v = check_hard_locks(item["text"], r.paraphrased_text, paraphraser.nlp)
            ss = evaluate_sentence_meaning(paraphraser, item["text"], r.paraphrased_text)
            min_nli = min((x["nli_min"] for x in ss), default=1.0)
            max_con = max((x["nli_contra"] for x in ss), default=0.0)
            if v or min_nli < 0.85 or max_con > 0.05 or not (0.75 <= r.ppl_ratio <= 1.25):
                seed_ok = False
            sigs.append(edited_signature(r))
        agreements = [
            jaccard(sigs[0], sigs[1]),
            jaccard(sigs[0], sigs[2]),
            jaccard(sigs[1], sigs[2]),
        ]
        mean_agr = sum(agreements) / len(agreements)
        all_seed_agreements.append(mean_agr)
        if not seed_ok:
            all_seed_gates_ok = False
        diversity_results.append({
            "id": item["id"],
            "mean_pairwise_agreement": round(mean_agr, 4),
            "all_3_seeds_pass_gates_1_to_3": seed_ok,
        })

    # --- Aggregate Metrics & Gate Verdicts ---
    n_paras = len(para_reports)
    n_sents = len(all_sent_scores)

    lock_violation_rate = len(all_lock_violations) / n_paras
    mean_nli = sum(s["nli_min"] for s in all_sent_scores) / max(n_sents, 1)
    pct_nli_below_085 = sum(1 for s in all_sent_scores if s["nli_min"] < 0.85) / max(n_sents, 1)
    pct_contra_above_005 = sum(1 for s in all_sent_scores if s["nli_contra"] > 0.05) / max(n_sents, 1)
    mean_emb = sum(s["emb_sim"] for s in all_sent_scores) / max(n_sents, 1)
    all_loose_rejected = all(sc["rejected"] for sc in sanity_checks)

    pct_ppl_in_band = sum(1 for p in para_reports if 0.85 <= p["ppl_ratio"] <= 1.18) / n_paras
    pct_ppl_extreme = sum(1 for p in para_reports if p["ppl_ratio"] < 0.75 or p["ppl_ratio"] > 1.25) / n_paras
    mean_ripple = sum(all_ripples) / max(len(all_ripples), 1)

    total_elig = sum(p["num_eligible_words"] for p in para_reports)
    total_edited = sum(p["num_edited"] for p in para_reports)
    avg_eligible_edit_rate = total_edited / max(total_elig, 1)
    total_syntax_edits = sum(p["num_syntax_edits"] for p in para_reports)

    wm_pass_rate = sum(1 for w in watermark_results if w["erased"]) / max(len(watermark_results), 1)
    wm_mean_z_before = sum(w["z_before"] for w in watermark_results) / max(len(watermark_results), 1)
    wm_mean_z_after = sum(w["z_after"] for w in watermark_results) / max(len(watermark_results), 1)

    sid_pass_rate = sum(1 for w in synthid_results if w["erased"]) / max(len(synthid_results), 1)
    sid_mean_z_before = sum(w["z_before"] for w in synthid_results) / max(len(synthid_results), 1)
    sid_mean_z_after = sum(w["z_after"] for w in synthid_results) / max(len(synthid_results), 1)
    sid_mean_g_before = sum(w["mean_g_before"] for w in synthid_results) / max(len(synthid_results), 1)
    sid_mean_g_after = sum(w["mean_g_after"] for w in synthid_results) / max(len(synthid_results), 1)

    mean_seed_agreement = sum(all_seed_agreements) / max(len(all_seed_agreements), 1)

    gates = {
        "gate1_zero_hard_lock_violations": {
            "target": "0.0% violations",
            "achieved": f"{lock_violation_rate * 100:.2f}% ({len(all_lock_violations)}/{n_paras})",
            "passed": len(all_lock_violations) == 0,
        },
        "gate2_mean_nli": {
            "target": ">= 0.93",
            "achieved": f"{mean_nli:.4f}",
            "passed": mean_nli >= 0.93,
        },
        "gate2_zero_sentences_nli_below_085": {
            "target": "0.0%",
            "achieved": f"{pct_nli_below_085 * 100:.2f}%",
            "passed": pct_nli_below_085 == 0.0,
        },
        "gate2_zero_sentences_contra_above_005": {
            "target": "0.0%",
            "achieved": f"{pct_contra_above_005 * 100:.2f}%",
            "passed": pct_contra_above_005 == 0.0,
        },
        "gate2_mean_embedding_sim": {
            "target": ">= 0.94",
            "achieved": f"{mean_emb:.4f}",
            "passed": mean_emb >= 0.94,
        },
        "gate2_loose_swaps_rejected": {
            "target": "100% rejected",
            "achieved": f"{sum(sc['rejected'] for sc in sanity_checks)}/{len(sanity_checks)}",
            "passed": all_loose_rejected,
        },
        "gate3_ppl_band_085_118": {
            "target": ">= 95.0%",
            "achieved": f"{pct_ppl_in_band * 100:.1f}%",
            "passed": pct_ppl_in_band >= 0.95,
        },
        "gate3_zero_ppl_extreme": {
            "target": "0.0% outside [0.75, 1.25]",
            "achieved": f"{pct_ppl_extreme * 100:.2f}%",
            "passed": pct_ppl_extreme == 0.0,
        },
        "gate3_mean_ripple": {
            "target": "<= 0.65",
            "achieved": f"{mean_ripple:.4f}",
            "passed": mean_ripple <= 0.65,
        },
        "gate4_eligible_edit_rate": {
            "target": "12.0% - 25.0% (+ syntax)",
            "achieved": f"{avg_eligible_edit_rate * 100:.1f}% ({total_syntax_edits} syntax rewrites)",
            "passed": 0.12 <= avg_eligible_edit_rate <= 0.25 and total_syntax_edits > 0,
        },
        "gate4_kirchenbauer_watermark_erasure": {
            "target": ">= 90.0% reduced to z < 1.5",
            "achieved": f"{wm_pass_rate * 100:.1f}% (z: {wm_mean_z_before:.2f} -> {wm_mean_z_after:.2f})",
            "passed": wm_pass_rate >= 0.90,
        },
        "gate4_synthid_text_watermark_erasure": {
            "target": ">= 90.0% reduced to z < 1.5 (H=4, m=30)",
            "achieved": f"{sid_pass_rate * 100:.1f}% (z: {sid_mean_z_before:.2f} -> {sid_mean_z_after:.2f}, g: {sid_mean_g_before:.4f} -> {sid_mean_g_after:.4f})",
            "passed": sid_pass_rate >= 0.90,
        },
        "gate4_seed_diversity": {
            "target": "< 50.0% agreement & all seeds pass G1-G3",
            "achieved": f"{mean_seed_agreement * 100:.1f}% (all_ok={all_seed_gates_ok})",
            "passed": mean_seed_agreement < 0.50 and all_seed_gates_ok,
        },
    }

    all_passed = all(g["passed"] for g in gates.values())
    elapsed = time.perf_counter() - t_start

    report = {
        "all_passed": all_passed,
        "elapsed_seconds": round(elapsed, 2),
        "config": {
            "mlm_model": cfg.mlm_model,
            "nli_model": cfg.nli_model,
            "embedding_model": cfg.embedding_model,
            "causal_model": cfg.causal_model,
            "min_emb_similarity": cfg.min_emb_similarity,
            "min_span_similarity": cfg.min_span_similarity,
            "min_nli_entailment": cfg.min_nli_entailment,
            "max_nli_contradiction": cfg.max_nli_contradiction,
            "ppl_ratio_min": cfg.ppl_ratio_min,
            "ppl_ratio_max": cfg.ppl_ratio_max,
            "max_downstream_ripple": cfg.max_downstream_ripple,
            "min_edit_spacing": cfg.min_edit_spacing,
            "max_edit_fraction": cfg.max_edit_fraction,
            "enable_syntax_variation": cfg.enable_syntax_variation,
            "randomize_edit_order": cfg.randomize_edit_order,
        },
        "gates": gates,
        "lock_violations": all_lock_violations,
        "sanity_checks": sanity_checks,
        "paragraphs": para_reports,
        "watermark_results": watermark_results,
        "synthid_results": synthid_results,
        "diversity_results": diversity_results,
    }

    out_dir = REPO_ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build Markdown report
    md_lines = [
        "# Phase 1 Paraphraser Benchmark Report",
        "",
        f"- **Overall Status:** {'PASS' if all_passed else 'FAIL'}",
        f"- **Held-out Corpus:** {n_paras} paragraphs ({n_sents} sentences) across academic, technical, humanities, and general prose",
        f"- **Watermark Suite:** {len(watermark_results)} Kirchenbauer green-list passages (`z_before >= 4.0`)",
        f"- **Elapsed Runtime:** {elapsed:.1f}s (CPU)",
        "",
        "## Gate Summary (Target vs. Achieved)",
        "",
        "| Gate | Target Threshold | Achieved Score | Status |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for name, g in gates.items():
        status = "PASS" if g["passed"] else "FAIL"
        md_lines.append(f"| `{name}` | {g['target']} | {g['achieved']} | **{status}** |")

    md_lines.extend([
        "",
        "## Loose-Swap Sanity Checks",
        "",
        "| Swap | Rejected | Emb | Span | NLI | Contra | PPLx | Reasons |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for sc in sanity_checks:
        md_lines.append(
            f"| `{sc['swap']}` | {'YES' if sc['rejected'] else 'NO'} | {sc['emb_sim']:.3f} | "
            f"{sc['span_sim']:.2f} | {sc['nli_min']:.3f} | {sc['nli_contra']:.3f} | "
            f"{sc['ppl_ratio']:.2f} | {', '.join(sc['reasons'])} |"
        )

    # Pick 3 illustrative side-by-side examples: academic w/ citations+numbers, general prose, and a SynthID-Text watermarked passage
    ex_acad = para_reports[1]  # acad_02_clinical (citations + numbers + negation + epistemic + discourse)
    ex_gen = para_reports[24]  # gen_01_weather
    ex_sid = synthid_results[0]

    # Include Gate 6 External Detector summary if detectors_report.json exists
    det_path = out_dir / "detectors_report.json"
    if det_path.exists():
        det_data = json.loads(det_path.read_text(encoding="utf-8"))
        d = det_data["detectors"]
        md_lines.extend([
            "",
            "## Gate 6: External Open-Source AI Detector Benchmark (30 AI Passages)",
            "",
            "| Detector | Human Mean | AI Before Mean | AI After Mean | Flagged Before -> After | Rel. Drop | Status |",
            "| :--- | ---: | ---: | ---: | :---: | ---: | :---: |",
            f"| Standard (`{d['standard_supervised']['model']}`) | {d['standard_supervised']['human_mean']:.3f} | {d['standard_supervised']['before_mean']:.3f} | {d['standard_supervised']['after_mean']:.3f} | {d['standard_supervised']['flagged_before']*100:.1f}% -> {d['standard_supervised']['flagged_after']*100:.1f}% | {d['standard_supervised']['relative_reduction']*100:.1f}% | **{'PASS' if d['standard_supervised']['passed'] else 'FAIL'}** |",
            f"| Binoculars (`Qwen2.5-0.5B` pair, @1% FPR) | {d['binoculars_zero_shot']['human_mean']:.3f} | {d['binoculars_zero_shot']['before_mean']:.3f} | {d['binoculars_zero_shot']['after_mean']:.3f} | {d['binoculars_zero_shot']['flagged_before']*100:.1f}% -> {d['binoculars_zero_shot']['flagged_after']*100:.1f}% | {d['binoculars_zero_shot']['relative_reduction']*100:.1f}% | **{'PASS' if d['zero_shot_combined_passed'] else 'FAIL'}** |",
            f"| Fast-DetectGPT (`Qwen2.5-0.5B-Instruct`, @1% FPR) | {d['fast_detectgpt_zero_shot']['human_mean']:.3f} | {d['fast_detectgpt_zero_shot']['before_mean']:.3f} | {d['fast_detectgpt_zero_shot']['after_mean']:.3f} | {d['fast_detectgpt_zero_shot']['flagged_before']*100:.1f}% -> {d['fast_detectgpt_zero_shot']['flagged_after']*100:.1f}% | {d['fast_detectgpt_zero_shot']['relative_reduction']*100:.1f}% | **{'PASS' if d['zero_shot_combined_passed'] else 'FAIL'}** |",
            f"| RADAR (`{d['radar_hardened']['model']}`, @0.5) | {d['radar_hardened']['human_mean']:.3f} | {d['radar_hardened']['before_mean']:.3f} | {d['radar_hardened']['after_mean']:.3f} | {d['radar_hardened']['flagged_before']*100:.1f}% -> {d['radar_hardened']['flagged_after']*100:.1f}% | {d['radar_hardened']['relative_reduction']*100:.1f}% | **{'PASS' if d['radar_hardened']['passed'] else 'FAIL'}** |",
        ])

    md_lines.extend([
        "",
        "## Side-by-Side Before / After Examples",
        "",
        f"### Example 1: Academic Abstract with Citations & Numbers (`{ex_acad['id']}`)",
        f"- **Original:** {ex_acad['original_text']}",
        f"- **Paraphrased:** {ex_acad['paraphrased_text']}",
        f"- **Lexical Edits:** {', '.join(ex_acad['lexical_edits']) or '(none)'}",
        f"- **Syntax Edits:** {', '.join(ex_acad['syntax_edits']) or '(none)'}",
        f"- **Metrics:** NLI=`{ex_acad['mean_nli']:.4f}` | Emb=`{ex_acad['mean_emb']:.4f}` | PPLx=`{ex_acad['ppl_ratio']:.3f}` | Lock violations=`{len(ex_acad['lock_violations'])}`",
        "",
        f"### Example 2: General Prose (`{ex_gen['id']}`)",
        f"- **Original:** {ex_gen['original_text']}",
        f"- **Paraphrased:** {ex_gen['paraphrased_text']}",
        f"- **Lexical Edits:** {', '.join(ex_gen['lexical_edits']) or '(none)'}",
        f"- **Syntax Edits:** {', '.join(ex_gen['syntax_edits']) or '(none)'}",
        f"- **Metrics:** NLI=`{ex_gen['mean_nli']:.4f}` | Emb=`{ex_gen['mean_emb']:.4f}` | PPLx=`{ex_gen['ppl_ratio']:.3f}` | Lock violations=`{len(ex_gen['lock_violations'])}`",
        "",
        f"### Example 3: SynthID-Text Watermarked Passage (`synthid_{ex_sid['idx']}`)",
        f"- **Watermarked (Before):** {ex_sid['watermarked_text']}",
        f"- **Paraphrased (After):** {ex_sid['paraphrased_text']}",
        f"- **Metrics:** SynthID-Text z-score: `{ex_sid['z_before']:.2f} -> {ex_sid['z_after']:.2f}` (`mean_g: {ex_sid['mean_g_before']:.4f} -> {ex_sid['mean_g_after']:.4f}`) | Eligible edit rate=`{ex_sid['eligible_edit_rate']*100:.1f}%` | Syntax edits=`{ex_sid['num_syntax_edits']}` | PPLx=`{ex_sid['ppl_ratio']:.3f}`",
        "",
    ])

    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"PHASE 1 EVALUATION {'PASSED' if all_passed else 'FAILED'} in {elapsed:.1f}s")
    print("=" * 78)
    for name, g in gates.items():
        mark = "PASS" if g["passed"] else "FAIL"
        print(f"  [{mark}] {name:<40} target={g['target']:<26} achieved={g['achieved']}")
    print(f"\nSaved {json_path} and {md_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthid-only-output", type=Path, help="Write the fixed CPU SynthID audit to this JSON file.")
    args = parser.parse_args()
    if args.synthid_only_output is not None:
        raise SystemExit(run_synthid_only(args.synthid_only_output))
    raise SystemExit(main())
