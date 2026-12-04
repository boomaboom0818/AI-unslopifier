"""Audit fixed AI-text detectors on a held-out corpus with independent calibration."""

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from tempfile import NamedTemporaryFile


@dataclass(frozen=True)
class Detector:
    model: str
    revision: str
    max_tokens: int
    score: str


DETECTORS = {
    "desklib": Detector(
        "desklib/ai-text-detector-v1.01",
        "5fdea974cd4287c61674951ec78803aa274e2fb7", 768, "AI logit",
    ),
    "radar": Detector(
        "TrustSafeAI/RADAR-Vicuna-7B",
        "4ff1f23a69a36aa1df47b0933be6279f1b896c9b", 512, "AI minus human logit",
    ),
    "roberta-large": Detector(
        "openai-community/roberta-large-openai-detector",
        "38f3e0ccf205e9c4e0b38ae9d75ec948141bf832", 512, "Fake minus real logit",
    ),
    "fast-detectgpt": Detector(
        "gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        1024, "Fast-DetectGPT analytic discrepancy with shared GPT-2 surrogate",
    ),
}
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SENTENCE = re.compile(r'[.!?]+[”’"\']*(?=\s|$)')
TARGET_FPR = 0.01


def validate_rows(rows, group):
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip() for key in ("id", "text")
        ):
            raise ValueError(f"{group} requires nonempty string id and text fields")
        if row["id"] in ids:
            raise ValueError(f"Duplicate {group} id: {row['id']}")
        ids.add(row["id"])
    return ids


def normalized_text(text):
    return " ".join(text.casefold().split())


def load_groups(corpus, calibration, baseline, split):
    synthetic = corpus["synthetic"]
    human = corpus["human"]
    synthetic_ids = validate_rows(synthetic, "synthetic")
    human_ids = validate_rows(human, "human")
    calibration_ids = validate_rows(calibration, "calibration")
    if synthetic_ids & human_ids or (synthetic_ids | human_ids) & calibration_ids:
        raise ValueError("Corpus and calibration groups must use separate document IDs")
    if any(not isinstance(row.get("split"), str) or not row["split"].strip() for row in synthetic):
        raise ValueError("All synthetic documents must declare their split")
    if any(not isinstance(row.get("genre"), str) or not row["genre"].strip() for row in synthetic + human):
        raise ValueError("All corpus documents must declare their genre")

    originals = [normalized_text(row["text"]) for row in synthetic + human + calibration]
    if len(set(originals)) != len(originals):
        raise ValueError("Duplicate text across original synthetic, human, or calibration documents")
    if len(calibration) < 100:
        raise ValueError("Independent calibration requires at least 100 human documents")

    raw = [row for row in synthetic if split == "all" or row["split"] == split]
    if any("split" in row for row in human):
        if not all(isinstance(row.get("split"), str) and row["split"].strip() for row in human):
            raise ValueError("When any human document declares a split, all must declare a split")
        human = [row for row in human if split == "all" or row["split"] == split]
    if not raw or not human:
        raise ValueError(f"Split {split!r} requires both synthetic and human documents")
    groups = {"raw": raw, "human": human, "calibration": calibration}
    if baseline is not None:
        baseline_ids = validate_rows(baseline, "baseline")
        raw_ids = {row["id"] for row in raw}
        if not raw_ids <= baseline_ids <= synthetic_ids:
            raise ValueError("Baseline must cover the selected split and only use synthetic IDs")
        texts = {row["id"]: row["text"] for row in baseline}
        independent_texts = {normalized_text(row["text"]) for row in human + calibration}
        if any(normalized_text(text) in independent_texts for text in texts.values()):
            raise ValueError("Baseline text overlaps human references or calibration")
        groups["baseline"] = [dict(row, text=texts[row["id"]]) for row in raw]
    return groups


def style_metrics(text):
    words = WORD.findall(text)
    sentence_lengths = [len(WORD.findall(s)) for s in SENTENCE.split(text)]
    sentence_lengths = [length for length in sentence_lengths if length]
    return {
        "word_count": len(words),
        "sentence_count": len(sentence_lengths),
        "words_per_sentence": statistics.mean(sentence_lengths) if sentence_lengths else 0.0,
        "sent_len_std": statistics.pstdev(sentence_lengths) if sentence_lengths else 0.0,
        "ttr": len({word.casefold() for word in words}) / len(words) if words else 0.0,
    }


def auroc(positive, negative):
    """Probability a positive outranks a negative, with half credit for ties."""
    wins = 0.0
    for pos in positive:
        wins += sum(1 if pos > neg else 0.5 if pos == neg else 0 for neg in negative)
    return wins / (len(positive) * len(negative))


def operating_point(calibration_scores):
    """Choose the lowest calibration order statistic meeting the FPR target."""
    allowed = len(calibration_scores) // 100
    return sorted(calibration_scores, reverse=True)[allowed]


def rates(scores, threshold, calibrated):
    flagged = sum(score > threshold if calibrated else score >= threshold for score in scores)
    return {"n": len(scores), "flagged": flagged, "rate": flagged / len(scores)}


def summarize_scores(scores, threshold, calibrated):
    summary = {
        "decision_rule": "score > threshold" if calibrated else "score >= threshold",
        "threshold": threshold,
        "human_fpr": rates(scores["human"], threshold, calibrated),
    }
    if calibrated:
        summary["target_calibration_fpr"] = TARGET_FPR
        summary["calibration_fpr"] = rates(scores["calibration"], threshold, calibrated)
    else:
        summary["probability_threshold"] = 0.5
    for group in ("raw", "baseline"):
        if group in scores:
            summary[group] = {
                "auroc_against_human": auroc(scores[group], scores["human"]),
                "tpr": rates(scores[group], threshold, calibrated),
            }
    if not calibrated:
        for group, values in scores.items():
            probabilities = [0.5 * (1 + math.tanh(score / 2)) for score in values]
            summary.setdefault(group, {})["mean_ai_probability"] = statistics.mean(probabilities)
    return summary


def partition_scores(groups, scores, split):
    return {
        group: [
            value for row, value in zip(groups[group], values, strict=True)
            if row.get("split", split) == split
        ]
        for group, values in scores.items()
    }


def reusable_scores(report, inputs, group_rows, name, device, batch_size, precision):
    if (
        not report or report["device"] != device or report["batch_size"] != batch_size
        or report.get("precision", "float32") != precision
    ):
        return {}, {}
    prior = report["detectors"].get(name)
    if not prior or prior["model"] != vars(DETECTORS[name]):
        return {}, {}
    old_inputs = report["inputs"]
    reusable = {}
    reusable_surprisal = {}
    for group, rows in group_rows.items():
        roles = {
            "raw": ("corpus",),
            "human": ("corpus",),
            "baseline": ("corpus", "baseline"),
            "calibration": ("calibration",),
        }[group]
        if any(old_inputs.get(role, {}).get("sha256") != inputs[role]["sha256"] for role in roles):
            continue
        old_scores = prior["scores"].get(group, {})
        if name == "fast-detectgpt" and group != "calibration":
            old_surprisal = prior.get("surprisal_sd", {}).get(group, {})
            if not all(row["id"] in old_surprisal and math.isfinite(old_surprisal[row["id"]]) for row in rows):
                continue
            reusable_surprisal[group] = [old_surprisal[row["id"]] for row in rows]
        if all(row["id"] in old_scores and math.isfinite(old_scores[row["id"]]) for row in rows):
            reusable[group] = [old_scores[row["id"]] for row in rows]
    return reusable, reusable_surprisal


def desklib_model(torch, transformers, spec):
    # Mean-pooled DeBERTa and a single-logit head, as defined in the model card.
    class DesklibModel(transformers.PreTrainedModel):
        config_class = transformers.AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = transformers.AutoModel.from_config(config)
            self.classifier = torch.nn.Linear(config.hidden_size, 1)
            self.post_init()

        def forward(self, input_ids, attention_mask):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            return self.classifier(pooled).squeeze(-1)

    return DesklibModel.from_pretrained(spec.model, revision=spec.revision)


def fast_detectgpt_scores(model, encoded):
    # Conditional log-probability discrepancy, evaluated analytically with a
    # single surrogate for both the reference and scoring distributions.
    logits = model(**encoded, use_cache=False).logits[:, :-1].float()
    labels = encoded.input_ids[:, 1:]
    mask = encoded.attention_mask[:, 1:].bool()
    log_probs = logits.log_softmax(dim=-1)
    probs = log_probs.exp()
    observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    expected = (probs * log_probs).sum(dim=-1)
    variance = (probs * (log_probs - expected.unsqueeze(-1)).square()).sum(dim=-1)
    scores = ((observed - expected) * mask).sum(dim=-1) / (variance * mask).sum(dim=-1).sqrt()
    counts = mask.sum(dim=-1)
    means = (observed * mask).sum(dim=-1) / counts
    surprisal_sd = (((observed - means.unsqueeze(-1)).square() * mask).sum(dim=-1) / counts).sqrt()
    return scores, surprisal_sd


def score_detector(name, groups, device, batch_size, precision):
    import torch
    import transformers

    spec = DETECTORS[name]
    tokenizer = transformers.AutoTokenizer.from_pretrained(spec.model, revision=spec.revision)
    if name == "desklib":
        model = desklib_model(torch, transformers, spec)
    elif name == "fast-detectgpt":
        tokenizer.pad_token = tokenizer.eos_token
        model = transformers.AutoModelForCausalLM.from_pretrained(spec.model, revision=spec.revision)
    else:
        # The official RADAR revision is distributed as a PyTorch checkpoint.
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            spec.model, revision=spec.revision, weights_only=True,
        )
    dtype = torch.float32 if precision == "float32" else torch.bfloat16
    model = model.to(device=device, dtype=dtype).eval()

    scores = {}
    surprisal = {}
    with torch.inference_mode():
        for group, rows in groups.items():
            values = []
            deviations = []
            for start in range(0, len(rows), batch_size):
                encoded = tokenizer(
                    [row["text"] for row in rows[start:start + batch_size]],
                    return_tensors="pt", padding=True, truncation=True,
                    max_length=spec.max_tokens, return_token_type_ids=False,
                ).to(device)
                if name == "desklib":
                    batch_scores = model(**encoded)
                elif name == "fast-detectgpt":
                    batch_scores, batch_deviations = fast_detectgpt_scores(model, encoded)
                    deviations.extend(batch_deviations.tolist())
                else:
                    # Both official classifiers place AI/fake at index zero.
                    logits = model(**encoded).logits.float()
                    batch_scores = logits[:, 0] - logits[:, 1]
                values.extend(batch_scores.tolist())
            if any(not math.isfinite(score) for score in values):
                raise ValueError(f"{name} produced a non-finite score for {group}")
            scores[group] = values
            if deviations and group != "calibration":
                surprisal[group] = deviations
    return scores, surprisal


def style_means(documents):
    return {
        group: {
            metric: statistics.mean(doc["style"][metric] for doc in rows)
            for metric in rows[0]["style"]
        }
        for group, rows in documents.items() if rows
    }


def read_json(path, hashes, role):
    data = path.read_bytes()
    hashes[role] = {"file": str(path), "sha256": hashlib.sha256(data).hexdigest()}
    return json.loads(data)


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(report, file, ensure_ascii=False, allow_nan=False, indent=2)
            file.write("\n")
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def render_metrics(report):
    lines = [
        "## Detector results",
        "",
        "| Partition | Detector | Raw AUROC | Eligible | Human false positives | Raw flagged | Frozen baseline flagged | Baseline AUROC | Relative drop |",
        "| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, detector in report["detectors"].items():
        partitions = dict(detector.get("metrics_by_split", {}))
        partitions["Full" if report["split"] == "all" else report["split"]] = detector["metrics"]
        for partition, metrics in partitions.items():
            raw = metrics["raw"]
            baseline = metrics.get("baseline")
            raw_auc = raw["auroc_against_human"]
            baseline_auc = f"{baseline['auroc_against_human']:.3f}" if baseline else "—"
            raw_rate = raw["tpr"]["rate"]
            relative_drop = (
                f"{1 - baseline['tpr']['rate'] / raw_rate:+.1%}" if baseline and raw_rate > 0 else "—"
            )
            lines.append(
                f"| {partition} | {name} | {raw_auc:.3f} | {'Yes' if raw_auc >= 0.85 else 'No'} "
                f"| {format_rate(metrics['human_fpr'])} | {format_rate(raw['tpr'])} "
                f"| {format_rate(baseline['tpr']) if baseline else '—'} | {baseline_auc} | {relative_drop} |"
            )
    lines += [
        "",
        "Eligibility uses raw AI versus human AUROC ≥ 0.85. Relative drop is the change in the flagged "
        "rate divided by the raw flagged rate and is undefined when that rate is zero.",
        "",
        "| Detector | Human mean AI probability | Raw mean AI probability | Frozen baseline mean AI probability |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, detector in report["detectors"].items():
        metrics = detector["metrics"]
        if name == "fast-detectgpt":
            continue
        values = []
        for group in ("human", "raw", "baseline"):
            probability = metrics.get(group, {}).get("mean_ai_probability")
            if probability is None and detector["scores"].get(group):
                probability = statistics.mean(
                    0.5 * (1 + math.tanh(score / 2)) for score in detector["scores"][group].values()
                )
            values.append(f"{probability:.3f}" if probability is not None else "—")
        lines.append(f"| {name} | {' | '.join(values)} |")

    lines += [
        "",
        "Supervised detectors flag AI probabilities of at least 0.5. Fast-DetectGPT uses a "
        "strict score cutoff from independent human calibration.",
    ]
    fast = report["detectors"].get("fast-detectgpt")
    if fast:
        metrics = fast["metrics"]
        human = metrics["human_fpr"]
        lines += [
            "",
            f"Fast-DetectGPT targeted 1% calibration FPR. The achieved calibration FPR was "
            f"{format_rate(metrics['calibration_fpr'])} at a score cutoff of {metrics['threshold']:.6f}. "
            f"Evaluation FPR was {format_rate(human)}. With {human['n']} human references, "
            f"each false positive changes the evaluation FPR by {1 / human['n']:.1%}.",
        ]
    return lines


def format_rate(entry):
    return f"{entry['flagged']}/{entry['n']} ({entry['rate']:.1%})"


def render_style(report):
    lines = [
        "## Style measures",
        "",
        "| Partition | Group | Sentence length SD | Token surprisal SD | Type-token ratio |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    partitions = dict(report.get("style_means_by_split", {}))
    partitions["Full" if report["split"] == "all" else report["split"]] = report["style_means"]
    for partition, groups in partitions.items():
        for group, metrics in groups.items():
            sent_len = metrics.get("sent_len_std", metrics.get("sentence_length_sd"))
            ttr = metrics.get("ttr", metrics.get("type_token_ratio"))
            surprisal = metrics.get("surp_std")
            lines.append(
                f"| {partition} | {group} | {sent_len:.3f} "
                f"| {f'{surprisal:.3f}' if surprisal is not None else '—'} | {ttr:.3f} |"
            )
    lines += [
        "",
        "Values average document-level measures. Sentence length is measured in words. "
        "Token surprisal uses observed GPT-2 token log probabilities in natural-log units.",
    ]
    return lines


def render_baseline(baseline, report):
    synthetic = {row["id"] for row in report["documents"]["raw"]}
    rows = [row for row in baseline["rows"] if row["id"] in synthetic]
    subsets = {split: [row for row in rows if row["split"] == split]
               for split in sorted({row.get("split", report["split"]) for row in report["documents"]["raw"]})}
    if report["split"] == "all":
        subsets["Full"] = rows
    lines = [
        "## Frozen baseline quality and runtime",
        "",
        f"Preset `{baseline['preset']}` at commit `{baseline['source_commit']}`, "
        f"run on `{baseline['device']}` with PyTorch `{baseline['torch_version']}`.",
        "",
        "| Partition | Completed | Lock-clean | Lock violations | Paragraph pairs checked | Mean BGE cosine | Mean forward NLI | Mean reverse NLI | Max contradiction | Median s/passage | Total s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for partition, subset in subsets.items():
        expected = sum(
            partition == "Full" or row.get("split", report["split"]) == partition
            for row in report["documents"]["raw"]
        )
        violations = sum(len(row["violations"]) for row in subset)
        clean = sum(not row["violations"] for row in subset)
        paragraphs = [p for row in subset for p in row["paragraphs"]]
        if paragraphs:
            means = [statistics.mean(p[key] for p in paragraphs)
                     for key in ("bge", "forward_entailment", "reverse_entailment")]
            contradiction = max(p["max_contradiction"] for p in paragraphs)
            quality = " | ".join(f"{value:.4f}" for value in (*means, contradiction))
        else:
            quality = "— | — | — | —"
        seconds = [row["elapsed_seconds"] for row in subset]
        timing = f"{statistics.median(seconds):.2f} | {sum(seconds):.2f}" if seconds else "— | —"
        clean_count = f"{clean}/{len(subset)}" if subset else "—"
        lines.append(
            f"| {partition} | {len(subset)}/{expected} | {clean_count} | {violations} "
            f"| {len(paragraphs)} | {quality} | {timing} |"
        )
    lines += [
        "",
        "Meaning scores summarize matched paragraph pairs. Timings cover paraphrasing after warm-up "
        "and exclude the lock audit, meaning scores, and detector inference.",
    ]
    unpaired = [row["id"] for row in rows if not row["paragraphs"]]
    if unpaired:
        lines.append(f"Passages without matched paragraph scores were {', '.join(unpaired)}.")
    return lines


def render_scores(report):
    names = list(report["detectors"])
    lines = [
        "## Per-document detector scores",
        "",
        "Higher scores indicate stronger AI evidence. Supervised scores are logits or logit margins.",
        "",
        f"| Group | Split | ID | {' | '.join(names)} |",
        f"| --- | --- | --- | {' | '.join('---:' for _ in names)} |",
    ]
    for group, rows in report["documents"].items():
        for row in rows:
            values = []
            for detector in report["detectors"].values():
                value = detector["scores"].get(group, {}).get(row["id"])
                values.append(f"{value:.6f}" if value is not None else "—")
            lines.append(f"| {group} | {row.get('split', 'shared')} | {row['id']} | {' | '.join(values)} |")
    return lines


def write_markdown(path, report, baseline=None):
    lines = [
        "# Hard detector benchmark",
        "",
        f"Detector run status is **{'complete' if report['complete'] else 'partial'}** "
        f"({len(report['detectors'])}/{len(report['requested_detectors'])} requested detectors). "
        f"Inference ran on `{report['device']}` at `{report.get('precision', 'float32')}` precision.",
        "",
        "The benchmark covers original synthetic passages, human reference excerpts, and any "
        "available outputs from the frozen baseline. Commercial detectors were outside this run.",
        "",
        "The 15 human excerpts come from five older works, one author per genre. "
        "All 20 synthetic passages were written by the same modern AI system. "
        "Publication era and author selection can influence these measurements. "
        "The separate 200-article WikiText-2 calibration set also differs in genre from these excerpts.",
    ]
    sections = [render_metrics(report), render_style(report)]
    checkpoints = ["## Detector checkpoints", ""]
    for name, result in report["detectors"].items():
        model = result["model"]
        checkpoints.append(
            f"- {name} uses `{model['model']}` at revision `{model['revision']}`, "
            f"with a {model['max_tokens']}-token input limit. Score is {model['score']}."
        )
    sections.append(checkpoints)
    if baseline:
        sections.append(render_baseline(baseline, report))
    sections.append(render_scores(report))
    for section in sections:
        lines.extend(["", *section])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path, help="Write a Markdown report")
    parser.add_argument("--render-report", type=Path, help="Render a saved JSON report without model inference")
    parser.add_argument("--split", default="test", help="Synthetic split name, or all to report each split and pooled results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--reuse-report", type=Path, help="Reuse matching group scores from a previous run")
    parser.add_argument("--detectors", choices=tuple(DETECTORS), nargs="+", default=list(DETECTORS))
    args = parser.parse_args()
    if args.render_report:
        if not args.markdown or args.output or args.corpus or args.calibration:
            parser.error("--render-report requires --markdown and accepts an optional --baseline")
        render_inputs = [args.render_report, args.baseline]
        if args.markdown.resolve() in {p.resolve() for p in render_inputs if p}:
            parser.error("--markdown must differ from all input paths")
        report = json.loads(args.render_report.read_bytes())
        baseline = None
        if args.baseline:
            baseline_bytes = args.baseline.read_bytes()
            baseline = json.loads(baseline_bytes)
            if baseline["corpus_sha256"] != report["inputs"]["corpus"]["sha256"]:
                raise ValueError("Baseline was generated from a different corpus")
            scored = report["inputs"].get("baseline")
            if scored and hashlib.sha256(baseline_bytes).hexdigest() != scored["sha256"]:
                raise ValueError("Baseline differs from the scored artifact")
        write_markdown(args.markdown, report, baseline)
        return
    if not (args.corpus and args.calibration and args.output):
        parser.error("Scoring requires --corpus, --calibration, and --output")
    if args.markdown and args.markdown.resolve() in {
        path.resolve() for path in (args.corpus, args.calibration, args.baseline, args.output, args.reuse_report)
        if path
    }:
        parser.error("--markdown must differ from all JSON paths")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if len(args.detectors) != len(set(args.detectors)):
        parser.error("--detectors may not repeat")
    if args.output.resolve() in {path.resolve() for path in (args.corpus, args.calibration, args.baseline) if path}:
        parser.error("--output must differ from all input paths")

    hashes = {}
    corpus = read_json(args.corpus, hashes, "corpus")
    calibration = read_json(args.calibration, hashes, "calibration")
    baseline = read_json(args.baseline, hashes, "baseline") if args.baseline else None
    baseline_artifact = baseline if isinstance(baseline, dict) else None
    if baseline_artifact:
        if baseline.get("corpus_sha256") != hashes["corpus"]["sha256"]:
            raise ValueError("Baseline was generated from a different corpus")
        baseline = baseline["rows"]
    reuse = json.loads(args.reuse_report.read_bytes()) if args.reuse_report else None
    groups = load_groups(corpus, calibration, baseline, args.split)
    documents = {
        group: [
            {**{key: row[key] for key in ("id", "genre", "split") if key in row},
             "style": style_metrics(row["text"])}
            for row in rows
        ]
        for group, rows in groups.items() if group != "calibration"
    }
    report = {
        "version": 1,
        "split": args.split,
        "device": args.device,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "inputs": hashes,
        "requested_detectors": args.detectors,
        "complete": False,
        "counts": {group: len(rows) for group, rows in groups.items()},
        "documents": documents,
        "detectors": {},
    }
    for name in args.detectors:
        calibrated = name == "fast-detectgpt"
        scoring_groups = {
            group: rows for group, rows in groups.items()
            if group != "calibration" or calibrated
        }
        scores, surprisal = reusable_scores(
            reuse, hashes, scoring_groups, name, args.device, args.batch_size, args.precision,
        )
        pending = {group: rows for group, rows in scoring_groups.items() if group not in scores}
        if pending:
            count = sum(len(rows) for rows in pending.values())
            print(f"Scoring {name} on {count} documents", flush=True)
            computed, deviations = score_detector(name, pending, args.device, args.batch_size, args.precision)
            scores.update(computed)
            surprisal.update(deviations)
        threshold = operating_point(scores["calibration"]) if calibrated else 0.0
        result = {
            "model": vars(DETECTORS[name]),
            "metrics": summarize_scores(scores, threshold, calibrated),
            "scores": {
                group: {row["id"]: score for row, score in zip(groups[group], values, strict=True)}
                for group, values in scores.items()
            },
        }
        if surprisal:
            result["surprisal_sd"] = {}
            for group, values in surprisal.items():
                result["surprisal_sd"][group] = {}
                for doc, value in zip(documents[group], values, strict=True):
                    doc["style"]["surp_std"] = value
                    result["surprisal_sd"][group][doc["id"]] = value
        report["style_means"] = style_means(documents)
        if args.split == "all":
            splits = sorted({row["split"] for row in groups["raw"]})
            result["metrics_by_split"] = {
                split: summarize_scores(partition_scores(groups, scores, split), threshold, calibrated)
                for split in splits
            }
            report["style_means_by_split"] = {
                split: style_means({
                    group: [row for row in rows if row.get("split", split) == split]
                    for group, rows in documents.items()
                })
                for split in splits
            }
        report["detectors"][name] = result
        report["complete"] = len(report["detectors"]) == len(args.detectors)
        write_json(args.output, report)
        if args.markdown:
            write_markdown(args.markdown, report, baseline_artifact)
        gc.collect()
        if args.device == "cuda":
            import torch

            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
