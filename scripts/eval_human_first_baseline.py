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
from types import SimpleNamespace
from urllib.request import Request, urlopen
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
    parser.add_argument("--live-quality", action="store_true",
                        help="Audit the current localhost UI on port 8000 with independent CPU verifiers")
    args = parser.parse_args()
    if args.output.resolve() == args.corpus.resolve():
        parser.error("Output must be separate from the corpus")
    if args.live_quality:
        if args.device != "cpu" or args.output.resolve() == (ROOT / "benchmarks/hard_detectors_baseline.json").resolve():
            parser.error("--live-quality requires --device cpu and a separate --output")
        evaluate_ui(args)
        return
    with TemporaryDirectory() as directory:
        extract_baseline(directory)
        try:
            run(args)
        finally:
            sys.path.remove(directory)


def evaluate_ui(args):
    sys.path.insert(0, str(ROOT))
    import spacy
    from lowstakes_paraphraser import ParaphraserConfig
    from lowstakes_paraphraser.locks import audit_hard_locks
    from lowstakes_paraphraser.scorers import BidirectionalNLIScorer, SemanticEmbeddingScorer

    config = ParaphraserConfig(device="cpu")
    verifier = SimpleNamespace(embedder=SemanticEmbeddingScorer(config), nli=BidirectionalNLIScorer(config))
    nlp = spacy.load(config.spacy_model)
    corpus = args.corpus.read_bytes()
    with urlopen("http://127.0.0.1:8000/api/health", timeout=5) as response:
        health = json.load(response)
    if health["status"] != "ready":
        raise RuntimeError(f"Model status is {health['status']}")
    report = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(), "preset": health["preset"],
        "device": health["device"], "rows": [],
    }
    for index, row in enumerate(json.loads(corpus)["synthetic"]):
        text = row["text"]
        seed = 42 + index
        request = Request("http://127.0.0.1:8000/api/paraphrase",
                          data=json.dumps({"text": text, "seed": seed}).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=900) as response:
            result = json.load(response)
        after = result["paraphrased"]
        report["rows"].append({
            "id": row["id"], "split": row["split"], "seed": seed,
            "original_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "output_sha256": hashlib.sha256(after.encode()).hexdigest(), "text": after,
            "elapsed_seconds": result["elapsed_seconds"], "violations": audit_hard_locks(text, after, nlp),
            "paragraphs": paragraph_scores(verifier, text, after),
            "num_edited": result["num_edited"], "num_syntax_edits": result["num_syntax_edits"],
        })
        save_progress(report, args.output)


def save_progress(report, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    print(f"{len(report['rows'])} complete", flush=True)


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
        save_progress(report, args.output)


if __name__ == "__main__":
    main()
