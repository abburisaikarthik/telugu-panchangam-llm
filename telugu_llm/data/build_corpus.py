"""Turn downloaded parquet files into clean text, then mix a tokenizer corpus.

    python -m telugu_llm.data.build_corpus clean    # data/raw -> data/clean
    python -m telugu_llm.data.build_corpus mix      # data/clean -> data/tokenizer

Clean output (reused for pretraining in Stage 3):
    data/clean/<source>.train.txt   documents separated by a blank line
    data/clean/<source>.val.txt     ~1% of documents, held out, never trained on
    data/clean/stats.json           what the cleaning kept and dropped

A source marked per_file (sources.py) is cleaned one file at a time, in
parallel with --workers N: each file becomes its own part, <source>.train-NN.txt / <source>.val-NN.txt, with
duplicates removed within each file. iter_source_docs reads either layout.

Which documents go to validation depends only on a hash of the document,
so the split is the same every time the pipeline runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

from .clean import Deduper, clean_docs
from .download import local_path
from .romanize import Romanizer, load_dictionary
from .sources import SOURCES, TEXT_SOURCES
from .synthetic import synthetic_docs

CLEAN_DIR = Path("data/clean")
TOK_DIR = Path("data/tokenizer")

# Tokenizer mix, in characters. About 75% Telugu script, 14% English,
# 8% romanized Telugu (Tenglish), 3-4% Panchangam engine output.
MIX_CHARS = {
    "te_wiki": 100_000_000,
    "te_sangraha": 140_000_000,
    "en_simplewiki": 45_000_000,
    "te_latn_sangraha": 13_000_000,   # machine-romanized running text
}
# Our own Telugu text romanized with human spelling variants (romanize.py).
# Taken from te_sangraha documents that are NOT in the Telugu-script mix.
ROMANIZED_CHARS = 10_000_000
SYNTHETIC_DAYS = 2000   # about 13M characters, including a Tenglish rendering


def _bucket(text: str, n: int = 100) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=4).digest(), "big") % n


def read_parquet_docs(key: str, files: tuple[str, ...] | None = None):
    src = SOURCES[key]
    for f in files or src.files:
        pf = pq.ParquetFile(local_path(key, f))
        for batch in pf.iter_batches(columns=[src.text_column], batch_size=2048):
            for text in batch.column(0).to_pylist():
                if text:
                    yield text


def _clean_to(key: str, files: tuple[str, ...], train_path: Path, val_path: Path) -> dict:
    src = SOURCES[key]
    dedup = Deduper()
    stats = {"docs_in": 0, "docs_kept": 0, "chars_in": 0, "chars_train": 0, "chars_val": 0}

    def counted():
        for doc in read_parquet_docs(key, files):
            stats["docs_in"] += 1
            stats["chars_in"] += len(doc)
            yield doc

    with open(train_path, "w", encoding="utf-8") as tr, open(val_path, "w", encoding="utf-8") as va:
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


def _clean_part(job: tuple[str, int, str]) -> dict:
    key, i, f = job
    return _clean_to(key, (f,), CLEAN_DIR / f"{key}.train-{i:02d}.txt", CLEAN_DIR / f"{key}.val-{i:02d}.txt")


def clean_source(key: str, workers: int = 1) -> dict:
    """Clean one source. A per_file source has each file cleaned in its own
    process (up to `workers` at once) into its own part; duplicates are then
    removed within each file, not across files."""
    src = SOURCES[key]
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for old in clean_paths(key, "train") + clean_paths(key, "val"):
        old.unlink()                       # never mix the two layouts
    if not src.per_file:
        return _clean_to(key, src.files, CLEAN_DIR / f"{key}.train.txt", CLEAN_DIR / f"{key}.val.txt")
    jobs = [(key, i, f) for i, f in enumerate(src.files)]
    with Pool(max(1, min(workers, len(jobs)))) as pool:
        parts = pool.map(_clean_part, jobs, chunksize=1)
    return {k: sum(p[k] for p in parts) for k in parts[0]}


def clean_paths(key: str, split: str) -> list[Path]:
    """The clean files of a source: one file, or its parts in file order."""
    single = CLEAN_DIR / f"{key}.{split}.txt"
    return [single] if single.exists() else sorted(CLEAN_DIR.glob(f"{key}.{split}-[0-9][0-9].txt"))


def iter_source_docs(key: str, split: str):
    paths = clean_paths(key, split)
    if not paths:
        raise FileNotFoundError(f"no clean {split} text for {key}; run build_corpus clean")
    for p in paths:
        yield from iter_clean_docs(p)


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
    keep: dict[str, int] = {}
    for key, budget in MIX_CHARS.items():
        total = stats[key]["chars_train"]
        keep[key] = keep_per_10k = min(10_000, round(10_000 * budget / max(total, 1)))
        chars = 0
        with open(TOK_DIR / f"{key}.txt", "w", encoding="utf-8") as f:
            for doc in iter_clean_docs(CLEAN_DIR / f"{key}.train.txt"):
                if _bucket(doc, 10_000) < keep_per_10k:
                    f.write(doc + "\n")
                    chars += len(doc)
        out[key] = chars

    romanize = Romanizer(load_dictionary(), seed=0)
    chars = 0
    with open(TOK_DIR / "te_romanized.txt", "w", encoding="utf-8") as f:
        for doc in iter_clean_docs(CLEAN_DIR / "te_sangraha.train.txt"):
            if _bucket(doc, 10_000) < keep["te_sangraha"]:
                continue        # already in the mix in Telugu script
            doc = romanize(doc)
            f.write(doc + "\n")
            chars += len(doc)
            if chars >= ROMANIZED_CHARS:
                break
    out["te_romanized"] = chars

    chars = 0
    with open(TOK_DIR / "panchangam_synthetic.txt", "w", encoding="utf-8") as f:
        for doc in synthetic_docs(SYNTHETIC_DAYS, romanizer=romanize):
            f.write(doc + "\n")
            chars += len(doc)
    out["panchangam_synthetic"] = chars
    (TOK_DIR / "mix.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["clean", "mix"])
    ap.add_argument("--sources", nargs="*", default=TEXT_SOURCES)
    ap.add_argument("--workers", type=int, default=1,
                    help="clean a many-file source with this many processes")
    a = ap.parse_args(argv)

    if a.step == "clean":
        path = CLEAN_DIR / "stats.json"
        for key in a.sources:
            print(f"cleaning {key} ...", flush=True)
            s = clean_source(key, a.workers)
            # Read again just before writing: other sources may be cleaned
            # at the same time by other processes (cloud/data.sh).
            all_stats = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            all_stats[key] = s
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
