"""Command-line interface for the entropy-guided low-stakes paraphraser."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import ParaphraserConfig
from .evasion import DetectorEvasionParaphraser, EvasionConfig, EvasionResult
from .paraphraser import LowStakesParaphraser, ParaphraseResult


def _print_diagnostics(console: Console, result: ParaphraseResult, show_locked: bool = False) -> None:
    console.print(Panel(result.original_text, title="Original", border_style="blue"))
    console.print(Panel(result.paraphrased_text, title="Paraphrased", border_style="green"))

    summary = (
        f"Words: {result.num_alpha_words} | "
        f"Locked: {result.num_locked} | "
        f"Edited: {result.num_edited} ({result.edit_rate * 100:.1f}% all, {result.eligible_edit_rate * 100:.1f}% elig) | "
        f"Syntax: {result.num_syntax_edits} | "
        f"Mean NLI: {f'{result.mean_edit_nli:.3f}' if result.mean_edit_nli is not None else 'N/A'} | "
        f"Mean Emb: {f'{result.mean_edit_emb_sim:.3f}' if result.mean_edit_emb_sim is not None else 'N/A'} | "
        f"PPL: {result.orig_ppl:.2f} -> {result.paraphrased_ppl:.2f} (ratio {result.ppl_ratio:.2f})"
    )
    console.print(f"[bold]{summary}[/bold]\n")

    table = Table(title="Token-Level Low-Stakes Diagnostics", show_lines=False)
    table.add_column("S#", justify="right", style="dim")
    table.add_column("Word", style="bold")
    table.add_column("Status")
    table.add_column("Edit / Reason")
    table.add_column("H(bits)", justify="right")
    table.add_column("Top Candidates (Emb|Span|NLI|PPLx|Rip)")

    for d in result.decisions:
        if d.status == "LOCKED" and not show_locked:
            continue

        status_style = {
            "EDITED": "[green]EDITED[/green]",
            "LOCKED": "[dim]LOCKED[/dim]",
            "NO_VALID_CANDIDATES": "[yellow]KEPT[/yellow]",
            "SKIPPED_SPACING": "[cyan]SPACING[/cyan]",
            "SKIPPED_BUDGET": "[cyan]BUDGET[/cyan]",
        }.get(d.status, d.status)

        edit_col = f"-> [bold green]{d.replacement}[/bold green] ({d.reason})" if d.replacement else d.reason
        ent_col = f"{d.entropy / 0.693147:.2f}" if d.entropy is not None else "-"

        cand_strs = []
        for c in d.candidates[:4]:
            tag = "OK" if c.accepted else c.reject_reason
            emb_s = f"{c.emb_sim:.3f}" if c.emb_sim is not None else "-"
            spn_s = f"{c.span_sim:.2f}" if c.span_sim is not None else "-"
            nli_s = f"{c.nli_min:.2f}" if c.nli_min is not None else "-"
            ppl_s = f"{c.ppl_ratio:.2f}" if c.ppl_ratio is not None else "-"
            rip_s = f"{c.downstream_ripple:.2f}" if c.downstream_ripple is not None else "-"
            cand_strs.append(f"{c.word}({emb_s}|{spn_s}|{nli_s}|{ppl_s}|{rip_s}:{tag})")

        table.add_row(
            str(d.sentence_idx),
            d.original_word,
            status_style,
            edit_col,
            ent_col,
            ", ".join(cand_strs) if cand_strs else "-",
        )

    console.print(table)

    if result.syntax_decisions:
        st = Table(title="Syntactic / Discourse Rewrites", show_lines=False)
        st.add_column("S#", justify="right", style="dim")
        st.add_column("Kind", style="cyan")
        st.add_column("Original -> Replacement")
        st.add_column("Emb", justify="right")
        st.add_column("NLI", justify="right")
        st.add_column("PPLx", justify="right")
        for sd in result.syntax_decisions:
            st.add_row(
                str(sd.sentence_idx),
                sd.kind,
                f"{sd.original_span} -> {sd.replacement_span}",
                f"{sd.emb_sim:.3f}" if sd.emb_sim is not None else "-",
                f"{sd.nli_min:.3f}",
                f"{sd.ppl_ratio:.2f}",
            )
        console.print(st)


def _print_evasion_diagnostics(console: Console, result: EvasionResult) -> None:
    console.print(Panel(result.original_text, title="Original", border_style="blue"))
    console.print(Panel(result.paraphrased_text, title="Paraphrased (Detector Evasion)", border_style="green"))

    hl_ok = "PASS (0)" if not result.hard_lock_violations else f"FAIL ({len(result.hard_lock_violations)})"
    tone_ok = "PASS (0)" if not result.tone_violations else f"FAIL ({len(result.tone_violations)})"
    flu_ok = "PASS (0)" if not result.fluency_violations else f"FAIL ({len(result.fluency_violations)})"

    summary = (
        f"Effort: {result.effort} | Time: {result.elapsed_seconds:.2f}s | "
        f"Words: {result.orig_word_count}->{result.paraphrased_word_count} ({result.length_ratio:.3f}x) | "
        f"NLI min: {result.min_chunk_nli:.4f} (contra {result.max_nli_contra:.4f}) | "
        f"BGE: {result.bge_similarity:.4f}\n"
        f"Locks: Hard={hl_ok} | Tone={tone_ok} | Fluency={flu_ok} | "
        f"Sent SD: {result.orig_sent_len_sd:.1f}->{result.paraphrased_sent_len_sd:.1f} | "
        f"Surp SD: {result.orig_surprisal_sd:.2f}->{result.paraphrased_surprisal_sd:.2f} | "
        f"PPL: {result.orig_ppl:.1f}->{result.paraphrased_ppl:.1f} ({result.ppl_ratio:.2f}x)\n"
        f"Surrogates: Desklib {result.desklib_prob_before:.3f}->{result.desklib_prob_after:.3f} | "
        f"RADAR {result.radar_prob_before:.3f}->{result.radar_prob_after:.3f} | "
        f"AI tells: {result.ai_tells_before}->{result.ai_tells_after}"
    )
    console.print(f"[bold]{summary}[/bold]\n")

    if result.paragraphs:
        pt = Table(title="Per-Paragraph Evasion & Fidelity Diagnostics", show_lines=False)
        pt.add_column("P#", justify="right", style="dim")
        pt.add_column("NLI min", justify="right")
        pt.add_column("BGE", justify="right")
        pt.add_column("Sent SD", justify="right")
        pt.add_column("Surp SD", justify="right")
        pt.add_column("Desklib", justify="right")
        pt.add_column("RADAR", justify="right")
        pt.add_column("Edits (Struct/Lex)", justify="right")
        for p in result.paragraphs:
            pt.add_row(
                str(p.paragraph_idx),
                f"{p.nli_min:.4f}",
                f"{p.bge_sim:.4f}",
                f"{p.orig_sent_len_sd:.1f}->{p.paraphrased_sent_len_sd:.1f}",
                f"{p.gpt2_surprisal_sd_before:.2f}->{p.gpt2_surprisal_sd_after:.2f}",
                f"{p.desklib_prob_before:.3f}->{p.desklib_prob_after:.3f}",
                f"{p.radar_prob_before:.3f}->{p.radar_prob_after:.3f}",
                f"{p.num_structural_edits}/{p.num_lexical_edits}",
            )
        console.print(pt)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lowstakes",
        description="Entropy-guided SynthID paraphraser and frontier AI detector evasion paraphraser.",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", type=str, help="Input text to paraphrase.")
    src.add_argument("--file", type=Path, help="Path to a text file to paraphrase.")
    p.add_argument(
        "--mode",
        choices=["synthid", "evasion", "detector_evasion"],
        default="synthid",
        help="Paraphrasing mode: 'synthid' (default) or 'evasion' / 'detector_evasion'.",
    )
    p.add_argument(
        "--effort",
        choices=["fast", "balanced", "thorough"],
        default="balanced",
        help="Search effort tier for '--mode evasion' (default: balanced).",
    )
    p.add_argument("--device", type=str, default="auto", help="Device preference ('auto', 'cuda', 'cpu').")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    p.add_argument("--nli-model", type=str, default=ParaphraserConfig.nli_model, help="HuggingFace NLI model ID.")
    p.add_argument(
        "--embedding-model",
        type=str,
        default=ParaphraserConfig.embedding_model,
        help="HuggingFace embedding model ID (empty string to disable).",
    )
    p.add_argument("--min-emb", type=float, default=ParaphraserConfig.min_emb_similarity, help="Min sentence embedding cosine similarity.")
    p.add_argument("--min-span", type=float, default=ParaphraserConfig.min_span_similarity, help="Min in-context span cosine similarity.")
    p.add_argument("--min-nli", type=float, default=ParaphraserConfig.min_nli_entailment, help="Minimum bidirectional NLI entailment.")
    p.add_argument("--ppl-min", type=float, default=ParaphraserConfig.ppl_ratio_min, help="Minimum allowed PPL ratio.")
    p.add_argument("--ppl-max", type=float, default=ParaphraserConfig.ppl_ratio_max, help="Maximum allowed PPL ratio.")
    p.add_argument("--max-ripple", type=float, default=ParaphraserConfig.max_downstream_ripple, help="Max downstream log-prob ripple.")
    p.add_argument("--spacing", type=int, default=ParaphraserConfig.min_edit_spacing, help="Minimum token gap between edits.")
    p.add_argument("--max-edit-frac", type=float, default=ParaphraserConfig.max_edit_fraction, help="Max fraction of words edited per sentence.")
    p.add_argument("--no-syntax", action="store_true", help="Disable syntactic/clause/discourse variation.")
    p.add_argument("--diagnose", action="store_true", help="Show detailed per-token diagnostics table.")
    p.add_argument("--show-locked", action="store_true", help="Include LOCKED tokens in diagnostics table.")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit full result as JSON.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.text:
        text = args.text
    elif args.file:
        text = args.file.read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        print("Provide --text, --file, or pipe text via stdin.", file=sys.stderr)
        return 1

    if args.mode in {"evasion", "detector_evasion"}:
        e_cfg = EvasionConfig(
            effort=args.effort,
            device=args.device,
            nli_model=args.nli_model,
            embedding_model=args.embedding_model or EvasionConfig.embedding_model,
            seed=args.seed,
        )
        paraphraser = DetectorEvasionParaphraser(e_cfg)
        result = paraphraser.paraphrase(text, seed=args.seed)
        if args.as_json:
            print(json.dumps(result.to_dict(), indent=2))
        elif args.diagnose:
            _print_evasion_diagnostics(Console(), result)
        else:
            print(result.paraphrased_text)
        return 0

    config = ParaphraserConfig(
        device=args.device,
        nli_model=args.nli_model,
        embedding_model=args.embedding_model or None,
        min_emb_similarity=args.min_emb,
        min_span_similarity=args.min_span,
        min_nli_entailment=args.min_nli,
        ppl_ratio_min=args.ppl_min,
        ppl_ratio_max=args.ppl_max,
        max_downstream_ripple=args.max_ripple,
        min_edit_spacing=args.spacing,
        max_edit_fraction=args.max_edit_frac,
        enable_syntax_variation=not args.no_syntax,
        seed=args.seed,
    )
    paraphraser = LowStakesParaphraser(config)
    result = paraphraser.paraphrase(text, seed=args.seed)

    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
    elif args.diagnose:
        _print_diagnostics(Console(), result, show_locked=args.show_locked)
    else:
        print(result.paraphrased_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
