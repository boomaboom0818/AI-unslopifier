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
from .paraphraser import LowStakesParaphraser, ParaphraseResult


def _print_diagnostics(console: Console, result: ParaphraseResult, show_locked: bool = False) -> None:
    console.print(Panel(result.original_text, title="Original", border_style="blue"))
    console.print(Panel(result.paraphrased_text, title="Paraphrased", border_style="green"))

    summary = (
        f"Words: {result.num_alpha_words} | "
        f"Locked: {result.num_locked} | "
        f"Edited: {result.num_edited} ({result.edit_rate * 100:.1f}%) | "
        f"Mean Edit NLI: {f'{result.mean_edit_nli:.3f}' if result.mean_edit_nli is not None else 'N/A'} | "
        f"PPL: {result.orig_ppl:.2f} -> {result.paraphrased_ppl:.2f} (ratio {result.ppl_ratio:.2f})"
    )
    console.print(f"[bold]{summary}[/bold]\n")

    table = Table(title="Token-Level Low-Stakes Diagnostics", show_lines=False)
    table.add_column("S#", justify="right", style="dim")
    table.add_column("Word", style="bold")
    table.add_column("Status")
    table.add_column("Edit / Reason")
    table.add_column("H(bits)", justify="right")
    table.add_column("Top Candidates (NLI | PPLx | Ripple)")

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
            ppl_s = f"{c.ppl_ratio:.2f}" if c.ppl_ratio is not None else "-"
            rip_s = f"{c.downstream_ripple:.2f}" if c.downstream_ripple is not None else "-"
            cand_strs.append(f"{c.word}({c.nli_min:.2f}|{ppl_s}|{rip_s}:{tag})")

        table.add_row(
            str(d.sentence_idx),
            d.original_word,
            status_style,
            edit_col,
            ent_col,
            ", ".join(cand_strs) if cand_strs else "-",
        )

    console.print(table)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lowstakes",
        description="Entropy-guided, meaning-preserving low-stakes paraphraser.",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", type=str, help="Input text to paraphrase.")
    src.add_argument("--file", type=Path, help="Path to a text file to paraphrase.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    p.add_argument("--min-nli", type=float, default=0.85, help="Minimum bidirectional NLI entailment.")
    p.add_argument("--ppl-min", type=float, default=0.75, help="Minimum allowed PPL ratio.")
    p.add_argument("--ppl-max", type=float, default=1.25, help="Maximum allowed PPL ratio.")
    p.add_argument("--max-ripple", type=float, default=0.85, help="Max downstream log-prob ripple.")
    p.add_argument("--spacing", type=int, default=3, help="Minimum token gap between edits.")
    p.add_argument("--max-edit-frac", type=float, default=0.25, help="Max fraction of words edited per sentence.")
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

    config = ParaphraserConfig(
        min_nli_entailment=args.min_nli,
        ppl_ratio_min=args.ppl_min,
        ppl_ratio_max=args.ppl_max,
        max_downstream_ripple=args.max_ripple,
        min_edit_spacing=args.spacing,
        max_edit_fraction=args.max_edit_frac,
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
