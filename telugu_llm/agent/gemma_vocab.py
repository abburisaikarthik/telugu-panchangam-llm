"""Trim Gemma 4 E2B's vocabulary to the tokens Telugu, English and Tenglish
text uses, and drop the vision and audio parts.

    python -m telugu_llm.agent.gemma_vocab        # -> checkpoints/hf/gemma-4-E2B-te

Gemma has 262,144 tokens for 140+ languages. The tokens appear in two
tables: the token embedding (also the output layer: every generated token
is scored against all of them) and the per-layer embeddings (2.35B
parameters). Keeping only the tokens our text uses shrinks both, and the
output layer gets that much cheaper, which is what made fine-tuning run
out of GPU memory.

Which tokens are kept:
  * every token in Gemma's split of our text: the round-3 conversations, the
    Stage 5 test questions, and samples of the pretraining text (Telugu web
    text and Wikipedia, English, romanized Telugu), if seen at least twice;
  * the special tokens, the 256 byte tokens (any text still encodes, byte by
    byte), and every single letter of the Latin and Telugu alphabets;
  * every token those are built from, by every merge that builds them. BPE
    builds a token by merging two smaller ones, and the same token can be
    built in more than one way ("Bef"+"ore" or "B"+"efore"); if the step BPE
    takes were missing, "Before" would come out as "B", "ef", "ore".

Checks before the folder is accepted: our text splits into the same tokens as
before (same tokens, new ids), and any text still decodes back to itself.
The model itself is checked in gemma.py's tests: same next token as the full
vocabulary.
"""

from __future__ import annotations

import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SRC = Path("checkpoints/hf/gemma-4-E2B")
OUT = Path("checkpoints/hf/gemma-4-E2B-te")
CORPUS = {"data/clean/te_sangraha.train.txt": 40_000_000, "data/clean/te_wiki.train.txt": 20_000_000,
          "data/clean/en_simplewiki.train.txt": 30_000_000, "data/clean/te_latn_sangraha.train.txt": 20_000_000}
MIN_COUNT = 2
PREFIX = "model.language_model."


def read_head(path: str, n_chars: int) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read(n_chars)


def texts_we_use() -> list[str]:
    from telugu_llm.eval.questions import QUESTIONS
    out = [q[2] for q in QUESTIONS]
    for name in ("train", "val"):
        for line in open(f"data/sft3/{name}.jsonl", encoding="utf-8"):
            out += [m["content"] for m in json.loads(line)["messages"]]
    return out


def choose(tok, raw: dict) -> list[int]:
    vocab = raw["model"]["vocab"]
    keep: set[int] = set()
    for t in texts_we_use():
        keep.update(tok.encode(t, add_special_tokens=False).ids)
    counts: Counter = Counter()
    for path, n in CORPUS.items():
        text = read_head(path, n)
        for i in range(0, len(text), 1_000_000):
            for enc in tok.encode_batch(text[i:i + 1_000_000].split("\n"), add_special_tokens=False):
                counts.update(enc.ids)
    keep.update(i for i, c in counts.items() if c >= MIN_COUNT)
    keep.update(a["id"] for a in raw["added_tokens"])
    letters = [chr(c) for c in range(0x20, 0x7F)] + [chr(c) for c in range(0x0C00, 0x0C80)] + ["\n", "\t"]
    for ch in letters:
        for piece in (ch, "▁" + ch):
            if piece in vocab:
                keep.add(vocab[piece])
    keep.update(vocab[f"<0x{b:02X}>"] for b in range(256))
    # closure under merges: keep whatever a kept token is built from
    # (every way of building it: the same token can come from "ab"+"c" or "a"+"bc")
    made_of: dict[str, list[str]] = {}
    for a, b in raw["model"]["merges"]:
        made_of.setdefault(a + b, []).extend((a, b))
    inv = {i: s for s, i in vocab.items()}
    todo = [inv[i] for i in keep if i in inv]
    while todo:
        s = todo.pop()
        for part in made_of.get(s, ()):
            j = vocab[part]
            if j not in keep:
                keep.add(j)
                todo.append(part)
    return sorted(keep)


def trimmed_tokenizer(raw: dict, keep: list[int]) -> dict:
    new = {old: i for i, old in enumerate(keep)}
    t = json.loads(json.dumps(raw))
    t["model"]["vocab"] = {s: new[i] for s, i in raw["model"]["vocab"].items() if i in new}
    v = t["model"]["vocab"]
    t["model"]["merges"] = [[a, b] for a, b in raw["model"]["merges"] if a in v and b in v and a + b in v]
    for a in t["added_tokens"]:
        a["id"] = new[a["id"]]

    def remap(node):
        if isinstance(node, dict):
            return {k: ([new[x] for x in v_] if k == "ids" and isinstance(v_, list) else remap(v_))
                    for k, v_ in node.items()}
        if isinstance(node, list):
            return [remap(x) for x in node]
        return node
    t["post_processor"] = remap(t["post_processor"])
    return t


def check_tokenizer(old, newtok, keep: list[int]) -> list[str]:
    new = {o: i for i, o in enumerate(keep)}
    problems, same, n = [], 0, 0
    samples = texts_we_use()[::50]
    for path in CORPUS:
        val = path.replace(".train.", ".val.")
        samples += read_head(val, 400_000).split("\n")
    for s in samples:
        a = old.encode(s, add_special_tokens=False).ids
        b = newtok.encode(s, add_special_tokens=False).ids
        n += 1
        same += [new.get(x, -1) for x in a] == b
        if newtok.decode(b) != old.decode(a):
            problems.append(f"does not decode back: {s[:50]!r}")
    print(f"tokenizer: {same}/{n} held-out lines split exactly as before")
    ours = texts_we_use()
    bad = sum([new.get(x, -1) for x in old.encode(s, add_special_tokens=False).ids]
              != newtok.encode(s, add_special_tokens=False).ids for s in ours)
    if bad:
        problems.append(f"{bad} of our conversation texts split differently")
    return problems[:10]


def write_model(keep: list[int], out: Path) -> None:
    """A text-only safetensors file, written one tensor at a time (the source
    is 10 GB; this machine has a few GB of RAM free)."""
    from safetensors import safe_open
    from telugu_llm.agent.gemma import _header
    src = SRC / "model.safetensors"
    header, start = _header(src)
    idx = np.array(keep)
    names = [k for k in header if k.startswith(PREFIX)]
    plan, offset = {}, 0
    for k in names:
        shape = list(header[k]["shape"])
        if k.endswith("embed_tokens.weight") or k.endswith("embed_tokens_per_layer.weight"):
            shape[0] = len(keep)
        size = int(np.prod(shape)) * 2                       # all text weights are bfloat16
        assert header[k]["dtype"] == "BF16", k
        plan["model." + k[len(PREFIX):]] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    head = json.dumps({"__metadata__": {"format": "pt"}, **plan}, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    with open(out / "model.safetensors", "wb") as f, safe_open(src, "pt", device="cpu") as s:
        f.write(struct.pack("<Q", len(head)) + head)
        for k in names:
            info = header[k]
            if k.endswith("embed_tokens.weight") or k.endswith("embed_tokens_per_layer.weight"):
                rows = np.memmap(src, dtype=np.int16, mode="r", offset=start + info["data_offsets"][0],
                                 shape=tuple(info["shape"]))
                for i in range(0, len(idx), 4096):
                    f.write(np.ascontiguousarray(rows[idx[i:i + 4096]]).tobytes())
            else:
                f.write(s.get_slice(k)[:].view(__import__("torch").int16).numpy().tobytes())


def write_config(keep: list[int], out: Path) -> None:
    from transformers import AutoConfig
    new = {o: i for i, o in enumerate(keep)}
    cfg = AutoConfig.from_pretrained(SRC).text_config
    cfg.vocab_size = cfg.vocab_size_per_layer_input = len(keep)
    for k in ("pad_token_id", "bos_token_id", "eos_token_id"):
        v = getattr(cfg, k)
        setattr(cfg, k, [new[x] for x in v] if isinstance(v, list) else new[v])
    cfg.architectures = ["Gemma4ForCausalLM"]
    cfg.save_pretrained(out)
    # Gemma's config has "num_experts": null and other unset options; the
    # Hugging Face page warns that they must be numbers. Left out, they load
    # with the same defaults.
    saved = json.loads((out / "config.json").read_text())
    (out / "config.json").write_text(json.dumps({k: v for k, v in saved.items() if v is not None}, indent=2))
    gen = json.loads((SRC / "generation_config.json").read_text())
    for k in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if k in gen:
            gen[k] = [new[x] for x in gen[k]] if isinstance(gen[k], list) else new[gen[k]]
    (out / "generation_config.json").write_text(json.dumps(gen, indent=2))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from tokenizers import Tokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads((SRC / "tokenizer.json").read_text(encoding="utf-8"))
    old = Tokenizer.from_file(str(SRC / "tokenizer.json"))
    keep = choose(old, raw)
    print(f"keeping {len(keep):,} of {len(raw['model']['vocab']):,} tokens")
    (OUT / "tokenizer.json").write_text(json.dumps(trimmed_tokenizer(raw, keep), ensure_ascii=False),
                                        encoding="utf-8")
    newtok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    problems = check_tokenizer(old, newtok, keep)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        return 1
    tc = json.loads((SRC / "tokenizer_config.json").read_text())
    tc.pop("processor_class", None)
    (OUT / "tokenizer_config.json").write_text(json.dumps(tc, indent=2, ensure_ascii=False))
    (OUT / "kept_token_ids.json").write_text(json.dumps(keep))
    write_config(keep, OUT)
    write_model(keep, OUT)
    gb = (OUT / "model.safetensors").stat().st_size / 1e9
    print(f"{OUT}: model.safetensors {gb:.2f} GB (was {(SRC / 'model.safetensors').stat().st_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
