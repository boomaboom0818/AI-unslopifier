"""Prepare independent pre-LLM human calibration passages from WikiText-2.

Run with uv run --no-project --with pyarrow==26.0.1 --with sacremoses==0.2.0 scripts/hard_detector_calibration.py OUTPUT
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import pyarrow.parquet as pq
from sacremoses import MosesDetokenizer

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
URL = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/wikitext-2-raw-v1/train-00000-of-00001.parquet"
SHA256 = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"


def passages(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected WikiText-2 archive checksum")
    detok = MosesDetokenizer(lang="en")
    articles = {}
    title = None
    for value in pq.read_table(path, columns=["text"])["text"].to_pylist():
        line = value.strip()
        if re.fullmatch(r"= [^=]+ =", line):
            title = line.strip("= ")
            articles.setdefault(title, [])
        elif title and line and not line.startswith("="):
            line = re.sub(r" @([.,-])@ ", r"\1", line)
            articles[title].append(detok.detokenize(line.split()))
    rows = []
    for title, paragraphs in articles.items():
        excerpt = []
        word_count = 0
        for para in paragraphs:
            word_count += len(para.split())
            if word_count > 450:
                break
            excerpt.append(para)
            if word_count >= 250:
                rows.append({"id": title, "text": "\n\n".join(excerpt)})
                break
    rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    if len(rows) < 200:
        raise ValueError("Too few distinct articles")
    return rows[:200]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parquet", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        source = args.parquet
        if source is None:
            source = Path(directory) / "wiki.parquet"
            urlretrieve(URL, source)
        args.output.write_text(json.dumps(passages(source), ensure_ascii=False, indent=2) + "\n")
