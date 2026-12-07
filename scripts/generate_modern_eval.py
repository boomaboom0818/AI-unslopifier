"""Generate a fresh 10-passage modern-LLM multi-genre evaluation benchmark.

Covers 5 distinct genres (2 passages each, 2-3 paragraphs, ~180-280 words):
- academic (formal 3rd-person, technical compounds/acronyms, numbers)
- journalistic (news reporting with entities, dates, percentages, direct quote)
- persuasive (op-ed with 1st-person plural 'we/our' and rhetorical question)
- casual (conversational advice with contractions and 1st/2nd person 'I/you')
- technical (systems engineering with acronyms, hyphenated terms, numbers)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

if os.path.exists("/dev/kfd"):
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "benchmarks" / "modern_llm_eval.json"

PROMPTS: list[tuple[str, str, str, str]] = [
    (
        "mod_acad_01",
        "academic",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Write a formal 3-paragraph academic passage (~220 words, third-person, no contractions, no headings or bullet points) "
        "explaining how CRISPR-Cas9 gene editing and base editors differ in precision, off-target mutation rates, and therapeutic safety. "
        "Include at least two specific numeric figures and one parenthetical acronym.",
    ),
    (
        "mod_acad_02",
        "academic",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Write a formal 3-paragraph academic passage (~220 words, third-person, no contractions, no headings or bullet points) "
        "explaining how permafrost thaw in Arctic tundra accelerates methane release and creates a positive climate feedback loop. "
        "Include at least one date or percentage and two hyphenated scientific compounds.",
    ),
    (
        "mod_jour_01",
        "journalistic",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Write a 3-paragraph journalistic news report (~220 words, formal newsroom style, no contractions outside quotes, no headline or byline) "
        "about European coastal cities expanding offshore wind and grid-scale battery storage in 2025 to cut winter power outages by 35%. "
        "Include a short direct quote in double quotation marks attributed to an energy analyst.",
    ),
    (
        "mod_jour_02",
        "journalistic",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Write a 3-paragraph journalistic report (~200 words, formal newsroom tone, no headline) "
        "about major public transit agencies in North America adopting contactless tap-to-pay fare systems in 2024 to speed up bus boarding by 22%. "
        "Include one direct quote in double quotation marks.",
    ),
    (
        "mod_pers_01",
        "persuasive",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Write a 3-paragraph persuasive op-ed (~220 words, using first-person plural 'we' and 'our', no contractions, no title) "
        "arguing that public schools should teach hands-on media literacy alongside algebra. "
        "Include exactly one thoughtful rhetorical question ending with a question mark.",
    ),
    (
        "mod_pers_02",
        "persuasive",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Write a 3-paragraph persuasive essay (~200 words, using first-person plural 'we' and 'our', no contractions, no title) "
        "arguing that cities should convert underused surface parking lots into mixed-income housing and neighborhood green corridors. "
        "Include exactly one rhetorical question ending with a question mark.",
    ),
    (
        "mod_casu_01",
        "casual",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Write a 3-paragraph casual, friendly blog post (~210 words, using contractions like don't/it's/you'll and both 'I' and 'you', no title or bullets) "
        "sharing practical advice on how to build a sustainable home-cooking habit during busy workweeks without burning out on meal prep.",
    ),
    (
        "mod_casu_02",
        "casual",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Write a 3-paragraph conversational blog post (~200 words, using natural contractions like it's/don't/you're and both 'I' and 'you', no title or bullets) "
        "explaining why keeping a small pocket notebook helps clear mental clutter better than juggling five phone apps.",
    ),
    (
        "mod_tech_01",
        "technical",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Write a 3-paragraph technical engineering explanation (~220 words, formal third-person, no contractions, no headings or code blocks) "
        "explaining how PostgreSQL write-ahead logging (WAL) and multi-version concurrency control (MVCC) preserve ACID durability on NVMe storage "
        "while keeping read latency below 5 milliseconds.",
    ),
    (
        "mod_tech_02",
        "technical",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Write a 3-paragraph technical explanation (~200 words, formal third-person, no contractions, no headings or code blocks) "
        "explaining how TLS 1.3 handshake optimization and HTTP/3 over QUIC reduce connection latency by up to 40% compared with legacy TCP stacks.",
    ),
]


def _clean_paragraphs(text: str) -> str:
    text = text.strip()
    # Strip accidental markdown titles or bullets
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            lines.append("")
            continue
        if s.startswith("#"):
            continue
        s = re.sub(r"^[-*•]\s+", "", s)
        lines.append(s)
    joined = "\n".join(lines)
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", joined) if p.strip()]
    # Ensure final punctuation on each paragraph
    cleaned = []
    for p in paras:
        if p and p[-1] not in ".!?\"'”’":
            last_end = max(p.rfind("."), p.rfind("!"), p.rfind("?"))
            if last_end > 40:
                p = p[: last_end + 1]
        if p:
            cleaned.append(p)
    return "\n\n".join(cleaned)


def main() -> int:
    by_model: dict[str, list[tuple[int, str, str, str]]] = {}
    for idx, (pid, genre, mid, prompt) in enumerate(PROMPTS):
        by_model.setdefault(mid, []).append((idx, pid, genre, prompt))

    results: list[dict | None] = [None] * len(PROMPTS)
    for mid, items in by_model.items():
        print(f"Loading {mid} for {len(items)} passages...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).eval()
        for idx, pid, genre, prompt in items:
            messages = [
                {
                    "role": "system",
                    "content": "You are a skilled writer. Output only the requested paragraphs with no title, markdown formatting, or preamble.",
                },
                {"role": "user", "content": prompt},
            ]
            chat_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(chat_text, return_tensors="pt")
            torch.manual_seed(2026 + idx * 17)
            with torch.inference_mode():
                out = mod.generate(
                    **enc,
                    max_new_tokens=360,
                    do_sample=True,
                    temperature=0.72,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
            gen_ids = out[0][enc["input_ids"].shape[1] :]
            text = _clean_paragraphs(tok.decode(gen_ids, skip_special_tokens=True))
            wc = len(re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text))
            print(f"  {pid} ({genre}, {mid.split('/')[-1]}): {wc} words, {len(text.split(chr(10)+chr(10)))} paras", flush=True)
            results[idx] = {
                "id": pid,
                "genre": genre,
                "source_model": mid,
                "word_count": wc,
                "text": text,
            }
        del mod

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(results)} passages to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
