"""Train byte-level BPE tokenizers on the mixed corpus.

    python -m telugu_llm.tokenizer.train                    # 8k, 16k and 32k
    python -m telugu_llm.tokenizer.train --vocab 16384

Writes artifacts/tokenizer/telugu-bpe-<size>.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tokenizers import pre_tokenizers, trainers

from .spec import SPECIAL_TOKENS, build_empty_tokenizer

MIX_DIR = Path("data/tokenizer")
OUT_DIR = Path("artifacts/tokenizer")


def train(vocab_size: int, files: list[str]) -> Path:
    tok = build_empty_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    t0 = time.time()
    tok.train(files, trainer)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"telugu-bpe-{vocab_size // 1024}k.json"
    tok.save(str(out))
    print(f"vocab {tok.get_vocab_size():,} trained in {time.time() - t0:.0f}s -> {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, nargs="*", default=[8192, 16384, 32768])
    a = ap.parse_args(argv)
    files = sorted(str(p) for p in MIX_DIR.glob("*.txt"))
    if not files:
        raise SystemExit("no corpus in data/tokenizer; run build_corpus mix first")
    print("training on:", *files, sep="\n  ")
    for v in a.vocab:
        train(v, files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
