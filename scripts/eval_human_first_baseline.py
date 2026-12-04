"""Measure the fixed human_first profile on the hard corpus, independently of detectors."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from pathlib import Path

if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "41c49667e4a1e6ec0b8021260654533c8cd98793"


def extract_baseline(directory):
    files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASELINE_COMMIT, "lowstakes_paraphraser"],
        cwd=ROOT, text=True,
    ).splitlines()
    for name in files:
        if name.endswith(".py"):
            target = Path(directory) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE_COMMIT}:{name}"], cwd=ROOT))
    sys.path.insert(0, directory)



def paragraph_scores(model, before, after):
    source = re.split(r"\n\s*\n", before.strip())
    output = re.split(r"\n\s*\n", after.strip())
    if len(source) != len(output):
        return []
    results = []
    for left, right in zip(source, output, strict=True):
        emb = model.embedder
        similarity = float((emb.embed_sentence(left) * emb.embed_sentence(right)).sum().item())
        fwd, bwd, _, contradiction = model.nli.score_batch(left, [right])[0]
        results.append(dict(bge=similarity, forward_entailment=fwd, reverse_entailment=bwd,
                            max_contradiction=contradiction))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "benchmarks/hard_eval_corpus.json")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/hard_detectors_baseline.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        extract_baseline(directory)
        try:
            run(args)
        finally:
            sys.path.remove(directory)


def run(args):
    from lowstakes_paraphraser import LowStakesParaphraser, ParaphraserConfig
    from lowstakes_paraphraser.locks import audit_hard_locks

    corpus = args.corpus.read_bytes()
    source = json.loads(corpus)["synthetic"]
    model = LowStakesParaphraser(ParaphraserConfig(device=args.device, seed=42, neural_syntax_model="human_first"))
    model.paraphrase("The gray wooden chairs stood outside the shop during the afternoon.", seed=42)
    if args.device == "cuda":
        torch.cuda.synchronize()
    report = {
        "source_commit": BASELINE_COMMIT,
        "preset": "human_first", "torch_version": str(torch.__version__),
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(), "rows": [],
    }
    for index, passage in enumerate(source):
        text = passage["text"]
        seed = 42 + index
        start = time.perf_counter()
        after = model.paraphrase(text, seed=seed).paraphrased_text
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        report["rows"].append({
            "id": passage["id"], "split": passage["split"], "seed": seed, "text": after,
            "source_sha256": hashlib.sha256(text.encode()).hexdigest(), "elapsed_seconds": elapsed,
            "words": len(text.split()), "violations": audit_hard_locks(text, after, model.nlp),
            "paragraphs": paragraph_scores(model, text, after),
        })
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(args.output)
        print(f"{index+1}/{len(source)}", flush=True)


if __name__ == "__main__":
    main()
