"""Turn downloaded parquet files into clean text, then mix a tokenizer corpus.

    python -m telugu_llm.data.build_corpus clean    # data/raw -> data/clean
    python -m telugu_llm.data.build_corpus mix      # data/clean -> data/tokenizer

Clean output (reused for pretraining in Stage 3):
    data/clean/<source>.train.txt   documents separated by a blank line
    data/clean/<source>.val.txt     ~1% of documents, held out, never trained on
    data/clean/stats.json           what the cleaning kept and dropped

Which documents go to validation depends only on a hash of the document,
so the split is the same every time the pipeline runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from .clean import Deduper, clean_docs
from .download import local_path
from .sources import SOURCES
from .synthetic import synthetic_docs

CLEAN_DIR = Path("data/clean")
TOK_DIR = Path("data/tokenizer")

# Tokenizer mix, in characters. ~80% Telugu, ~15% English, ~5% Panchangam.
MIX_CHARS = {
    "te_wiki": 100_000_000,
    "te_sangraha": 140_000_000,
    "en_simplewiki": 45_000_000,
}
SYNTHETIC_DAYS = 2000   # about 15M characters


def _bucket(text: str, n: int = 100) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=4).digest(), "big") % n


def read_parquet_docs(key: str):
    src = SOURCES[key]
    for f in src.files:
        pf = pq.ParquetFile(local_path(key, f))
        for batch in pf.iter_batches(columns=[src.text_column], batch_size=2048):
            for text in batch.column(0).to_pylist():
                if text:
                    yield text


def clean_source(key: str) -> dict:
    src = SOURCES[key]
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    dedup = Deduper()
    stats = {"docs_in": 0, "docs_kept": 0, "chars_in": 0, "chars_train": 0, "chars_val": 0}

    def counted():
        for doc in read_parquet_docs(key):
            stats["docs_in"] += 1
            stats["chars_in"] += len(doc)
            yield doc

    with open(CLEAN_DIR / f"{key}.train.txt", "w", encoding="utf-8") as tr, \
         open(CLEAN_DIR / f"{key}.val.txt", "w", encoding="utf-8") as va:
        for doc in clean_docs(counted(), src.language, dedup):
            stats["docs_kept"] += 1
            if _bucket(doc) == 0:
                va.write(doc + "\n\n")
                stats["chars_val"] += len(doc)
            else:
                tr.write(doc + "\n\n")
                stats["chars_train"] += len(doc)
    stats["duplicate_paragraphs_dropped"] = dedup.dropped
    return stats


def iter_clean_docs(path: Path):
    """Documents from a clean file (they are separated by blank lines)."""
    buf: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                buf.append(line)
            elif buf:
                yield "\n".join(buf)
                buf = []
    if buf:
        yield "\n".join(buf)


def build_mix() -> dict:
    """Sample each clean source down to its character budget."""
    TOK_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((CLEAN_DIR / "stats.json").read_text(encoding="utf-8"))
    out = {}
    for key, budget in MIX_CHARS.items():
        total = stats[key]["chars_train"]
        keep_per_10k = min(10_000, round(10_000 * budget / max(total, 1)))
        chars = 0
        with open(TOK_DIR / f"{key}.txt", "w", encoding="utf-8") as f:
            for doc in iter_clean_docs(CLEAN_DIR / f"{key}.train.txt"):
                if _bucket(doc, 10_000) < keep_per_10k:
                    f.write(doc + "\n")
                    chars += len(doc)
        out[key] = chars
    chars = 0
    with open(TOK_DIR / "panchangam_synthetic.txt", "w", encoding="utf-8") as f:
        for doc in synthetic_docs(SYNTHETIC_DAYS):
            f.write(doc + "\n")
            chars += len(doc)
    out["panchangam_synthetic"] = chars
    (TOK_DIR / "mix.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["clean", "mix"])
    ap.add_argument("--sources", nargs="*", default=list(SOURCES))
    a = ap.parse_args(argv)

    if a.step == "clean":
        path = CLEAN_DIR / "stats.json"
        all_stats = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for key in a.sources:
            print(f"cleaning {key} ...", flush=True)
            all_stats[key] = s = clean_source(key)
            print(f"  docs {s['docs_in']:,} -> {s['docs_kept']:,}   "
                  f"chars {s['chars_in']:,} -> {s['chars_train'] + s['chars_val']:,}   "
                  f"duplicate paragraphs dropped {s['duplicate_paragraphs_dropped']:,}")
            path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    else:
        mix = build_mix()
        total = sum(mix.values())
        for k, v in mix.items():
            print(f"{k:22s} {v:>13,} chars  {100 * v / total:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
