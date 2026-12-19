"""Tokenize the clean corpus into flat binary files for pretraining.

    python -m telugu_llm.pretrain.prepare            # all sources
    python -m telugu_llm.pretrain.prepare te_wiki    # one source

Output, per source:
    data/pretrain/<source>.train.bin   uint16 token ids, documents joined by <|eos|>
    data/pretrain/<source>.val.bin     the held-out documents, same format
    data/pretrain/meta.json            token counts and the tokenizer used

A flat file of ids is what GPT-2/nanoGPT-style training reads: the trainer
memory-maps it and cuts random windows out of it, so nothing has to fit in
RAM. 16k ids fit in uint16 (2 bytes per token).

Which documents are validation was decided in Stage 2 (data/clean/*.val.txt),
so the tokenizer and the model are evaluated on the same unseen text.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from telugu_llm.data.build_corpus import CLEAN_DIR, _bucket, iter_clean_docs
from telugu_llm.data.romanize import Romanizer, load_dictionary
from telugu_llm.data.synthetic import synthetic_docs
from telugu_llm.tokenizer.spec import load_tokenizer

TOKENIZER = Path("artifacts/tokenizer/telugu-bpe-16k.json")
OUT_DIR = Path("data/pretrain")
EOS = "<|eos|>"

# Romanized copy of part of te_sangraha (characters). Documents are picked
# by hash so the romanized ones are not the most-used Telugu-script ones.
ROMANIZED_TRAIN_CHARS = 40_000_000
SYNTHETIC_TRAIN_DAYS = 3000
SYNTHETIC_VAL_DAYS = 60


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
    return iter_clean_docs(CLEAN_DIR / f"{source}.{split}.txt")


SOURCES = ["te_wiki", "te_sangraha", "en_simplewiki", "te_latn_sangraha",
           "te_romanized", "panchangam"]


def _batches(it: Iterable[str], n: int) -> Iterator[list[str]]:
    it = iter(it)
    while batch := list(itertools.islice(it, n)):
        yield batch


def write_bin(tok, docs: Iterable[str], path: Path) -> int:
    eos = tok.token_to_id(EOS)
    total = 0
    with open(path, "wb") as f:
        for batch in _batches(docs, 512):
            enc = tok.encode_batch(batch, add_special_tokens=False)
            ids = np.fromiter(
                itertools.chain.from_iterable(itertools.chain(e.ids, (eos,)) for e in enc),
                dtype=np.uint16)
            ids.tofile(f)
            total += len(ids)
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=SOURCES)
    a = ap.parse_args(argv)

    tok = load_tokenizer(TOKENIZER)
    assert tok.get_vocab_size() <= 2**16, "ids must fit in uint16"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["tokenizer"] = str(TOKENIZER).replace("\\", "/")
    meta["vocab_size"] = tok.get_vocab_size()
    meta.setdefault("tokens", {})
    for src in a.sources:
        t = time.time()
        counts = {split: write_bin(tok, documents(src, split), OUT_DIR / f"{src}.{split}.bin")
                  for split in ("train", "val")}
        meta["tokens"][src] = counts
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"{src:18s} train {counts['train']:>12,}  val {counts['val']:>10,} tokens"
              f"  ({time.time() - t:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
