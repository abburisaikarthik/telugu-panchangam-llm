"""Tokenize the clean corpus into flat binary files for pretraining.

    python -m telugu_llm.pretrain.prepare            # all sources
    python -m telugu_llm.pretrain.prepare te_wiki    # one source
    python -m telugu_llm.pretrain.prepare --workers 16 te_sangraha_more panchangam_more

Output, per source:
    data/pretrain/<source>.train.bin   uint16 token ids, documents joined by <|eos|>
    data/pretrain/<source>.val.bin     the held-out documents, same format
    data/pretrain/meta.json            token counts and the tokenizer used

A flat file of ids is what GPT-2/nanoGPT-style training reads: the trainer
memory-maps it and cuts random windows out of it, so nothing has to fit in
RAM. 16k ids fit in uint16 (2 bytes per token).

With --workers N, a source is cut into parts (its clean parts, or chunks of
generated days), the parts are tokenized in parallel, and joined in order:
the result is the same as tokenizing them one after another.

Which documents are validation was decided in Stage 2 (data/clean/*.val.txt),
so the tokenizer and the model are evaluated on the same unseen text.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from telugu_llm.data.build_corpus import (CLEAN_DIR, _bucket, clean_paths, iter_clean_docs,
                                         iter_source_docs)
from telugu_llm.data.romanize import Romanizer, load_dictionary
from telugu_llm.data.synthetic import synthetic_docs
from telugu_llm.tokenizer.spec import load_tokenizer

TOKENIZER = Path("artifacts/tokenizer/telugu-bpe-16k.json")
OUT_DIR = Path("data/pretrain")
EOS = "<|eos|>"

# Romanized copy of half of the te_sangraha documents (picked by hash);
# None = all of that half (~170M characters).
ROMANIZED_TRAIN_CHARS: int | None = None
SYNTHETIC_TRAIN_DAYS = 9000
SYNTHETIC_VAL_DAYS = 60
# Stage 7: more generated days for the 125M model, in chunks of
# PANCHANGAM_MORE_CHUNK days, each with its own seeds (so chunks run in parallel).
PANCHANGAM_MORE_CHUNKS = 27
PANCHANGAM_MORE_CHUNK = 1000


def _romanized(path: Path, max_chars: int | None, seed: int, half: bool) -> Iterator[str]:
    rom = Romanizer(load_dictionary(), seed=seed)
    n = 0
    for doc in iter_clean_docs(path):
        # Train: use half of the documents. (Not for val: val documents were
        # chosen by the same hash, so this filter would drop all of them.)
        if half and _bucket(doc, 10) < 5:
            continue
        doc = rom(doc)
        yield doc
        n += len(doc)
        if max_chars and n >= max_chars:
            return


def documents(source: str, split: str) -> Iterable[str]:
    if source == "te_romanized":
        src = CLEAN_DIR / f"te_sangraha.{split}.txt"
        train = split == "train"
        return _romanized(src, ROMANIZED_TRAIN_CHARS if train else None,
                          seed=0 if train else 1, half=train)
    if source == "panchangam":
        # A different seed for validation, so its dates and cities differ.
        if split == "train":
            return synthetic_docs(SYNTHETIC_TRAIN_DAYS, seed=100,
                                  romanizer=Romanizer(load_dictionary(), seed=2))
        return synthetic_docs(SYNTHETIC_VAL_DAYS, seed=200,
                              romanizer=Romanizer(load_dictionary(), seed=3))
    if source == "te_romanized_more":
        # Romanized copy of half of te_sangraha_extra (Stage 7).
        train = split == "train"
        return _romanized(CLEAN_DIR / f"te_sangraha_extra.{split}.txt", None,
                          seed=10 if train else 11, half=train)
    if source == "panchangam_more":
        return itertools.chain.from_iterable(
            part_documents(source, split, i) for i in range(n_parts(source, split)))
    return iter_source_docs(source, split)


def n_parts(source: str, split: str) -> int:
    """How many independent parts a source can be tokenized in."""
    if source == "panchangam_more":
        return PANCHANGAM_MORE_CHUNKS if split == "train" else 1
    if source in GENERATED:
        return 1
    return max(1, len(clean_paths(source, split)))


def part_documents(source: str, split: str, i: int) -> Iterable[str]:
    if source == "panchangam_more":
        if split == "train":
            return synthetic_docs(PANCHANGAM_MORE_CHUNK, seed=1000 + i,
                                  romanizer=Romanizer(load_dictionary(), seed=5000 + i))
        return synthetic_docs(SYNTHETIC_VAL_DAYS, seed=300,
                              romanizer=Romanizer(load_dictionary(), seed=301))
    if n_parts(source, split) == 1:
        return documents(source, split)
    return iter_clean_docs(clean_paths(source, split)[i])


# Sources made here rather than read from data/clean.
GENERATED = {"te_romanized", "te_romanized_more", "panchangam", "panchangam_more"}

SOURCES = ["te_wiki", "te_sangraha", "te_sangraha_extra", "en_simplewiki", "te_latn_sangraha",
           "te_romanized", "panchangam"]
# Stage 7 (125M model) adds these; run them by name.
MORE_SOURCES = ["te_sangraha_more", "te_latn_more", "te_romanized_more", "panchangam_more"]


def _batches(it: Iterable[str], n: int) -> Iterator[list[str]]:
    it = iter(it)
    while batch := list(itertools.islice(it, n)):
        yield batch


def write_bin(tok, docs: Iterable[str], path: Path) -> int:
    eos = tok.token_to_id(EOS)
    total = 0
    with open(path, "wb") as f:
        for batch in _batches(docs, 2048):
            enc = tok.encode_batch(batch, add_special_tokens=False)
            ids = np.fromiter(
                itertools.chain.from_iterable(itertools.chain(e.ids, (eos,)) for e in enc),
                dtype=np.uint16)
            ids.tofile(f)
            total += len(ids)
    return total


_TOK = None


def _tokenize_part(job: tuple[str, str, int, str]) -> tuple[str, str, int, int]:
    """Worker: tokenize one part of a source into its own .bin file."""
    global _TOK
    source, split, i, path = job
    if _TOK is None:
        _TOK = load_tokenizer(TOKENIZER)
    return source, split, i, write_bin(_TOK, part_documents(source, split, i), Path(path))


def _join(parts: list[Path], out: Path) -> None:
    if len(parts) == 1:
        parts[0].replace(out)
        return
    with open(out, "wb") as f:
        for p in parts:
            with open(p, "rb") as g:
                while chunk := g.read(1 << 24):
                    f.write(chunk)
            p.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=SOURCES)
    ap.add_argument("--workers", type=int, default=1,
                    help="tokenize parts of the sources in this many processes")
    a = ap.parse_args(argv)

    tok = load_tokenizer(TOKENIZER)
    assert tok.get_vocab_size() <= 2**16, "ids must fit in uint16"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["tokenizer"] = str(TOKENIZER).replace("\\", "/")
    meta["vocab_size"] = tok.get_vocab_size()
    meta.setdefault("tokens", {})

    if a.workers <= 1:
        for src in a.sources:
            t = time.time()
            counts = {split: write_bin(tok, documents(src, split), OUT_DIR / f"{src}.{split}.bin")
                      for split in ("train", "val")}
            meta["tokens"][src] = counts
            meta_path.write_text(json.dumps(meta, indent=2))
            print(f"{src:18s} train {counts['train']:>12,}  val {counts['val']:>10,} tokens"
                  f"  ({time.time() - t:.0f}s)", flush=True)
        return 0

    t = time.time()
    jobs = [(src, split, i, str(OUT_DIR / f"{src}.{split}.part{i:02d}.bin"))
            for src in a.sources for split in ("train", "val") for i in range(n_parts(src, split))]
    # Biggest first, so one large part does not start last.
    jobs.sort(key=lambda j: -_part_size(j[0], j[1], j[2]))
    counts: dict[tuple[str, str], int] = {}
    left = {(s, sp): sum(1 for j in jobs if j[:2] == (s, sp)) for s, sp, _, _ in jobs}
    with Pool(min(a.workers, len(jobs))) as pool:
        for src, split, i, n in pool.imap_unordered(_tokenize_part, jobs):
            counts[src, split] = counts.get((src, split), 0) + n
            left[src, split] -= 1
            if left[src, split] == 0:
                _join([Path(j[3]) for j in sorted(jobs, key=lambda j: j[2]) if j[:2] == (src, split)],
                      OUT_DIR / f"{src}.{split}.bin")
                if left.get((src, "train" if split == "val" else "val"), 0) == 0:
                    c = meta["tokens"][src] = {sp: counts[src, sp] for sp in ("train", "val")}
                    meta_path.write_text(json.dumps(meta, indent=2))
                    print(f"{src:18s} train {c['train']:>12,}  val {c['val']:>10,} tokens"
                          f"  ({time.time() - t:.0f}s)", flush=True)
    return 0


def _part_size(source: str, split: str, i: int) -> int:
    """Rough work estimate, to start the big parts first."""
    if source in GENERATED:
        return 10**12 if source.startswith("te_romanized") else 10**7
    paths = clean_paths(source, split)
    return paths[i].stat().st_size if paths else 0


if __name__ == "__main__":
    raise SystemExit(main())
