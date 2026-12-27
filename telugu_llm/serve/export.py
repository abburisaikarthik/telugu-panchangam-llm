"""Package the trained model for serving: release/telugu-panchangam-44m/

    python -m telugu_llm.serve.export
    python -m telugu_llm.serve.export --ckpt checkpoints/sft3-small/best.pt --name telugu-panchangam-44m

A training checkpoint carries what serving never needs (training settings,
validation history; for last.pt also the optimizer state, 3x the weights).
The release keeps only:

    model.pt         weights in float16 (half the size; loaded back as float32)
                     and the model config
    tokenizer.json   the 16k Telugu/English/Tenglish tokenizer
    MODEL_CARD.md    what it is, how it was made, how well it works, limits

The weights are checked after the round trip: on the 145 hand-written
Stage 5 questions, float16 must be as accurate as the original (at most one
question worse) before the release is written. Identical answers are too
strict a test: rounding the weights can tip a question the model is unsure
about either way ("Sunrise in Chennai tomorrow" went from wrong to right).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import torch

TOKENIZER = Path("artifacts/tokenizer/telugu-bpe-16k.json")


def handwritten_score(agent) -> tuple[int, list[str]]:
    """Questions answered correctly (Stage 5 scoring), and every answer."""
    from telugu_llm.eval.run import handwritten_items, score_item
    ok, answers = 0, []
    for it in handwritten_items():
        t = agent.ask(it["q"], it["today"])
        s = score_item(t, it["lang"], it["expected"], it["today"])
        ok += bool(s.get("correct", s.get("declined", s.get("no_call"))))
        answers.append(t.answer)
    return ok, answers


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def card(name: str, params: int, cfg: dict, report: Path) -> str:
    return f"""# {name}

A {params / 1e6:.1f}M-parameter Llama-style language model for Telugu Panchangam
questions, trained from scratch on a laptop GPU. It does not know the
Panchangam itself: for every date-specific question it writes a tool call,
an exact astronomical engine computes the answer, and the model phrases it in
the language of the question (Telugu, Tenglish or English).

Project, code and full write-up: https://github.com/abburisaikarthik/telugu-panchangam-llm

## Files

| File | |
|---|---|
| `model.pt` | weights (float16) and model config, for `telugu_llm.model.Transformer` |
| `tokenizer.json` | 16,384-token byte-level BPE (Hugging Face `tokenizers` format) |

## Model

`dim {cfg['dim']}, {cfg['n_layers']} layers, {cfg['n_heads']} heads ({cfg['n_kv_heads']} key/value), SwiGLU {cfg['ffn_dim']},
RoPE, RMSNorm, tied embeddings, context {cfg['max_seq_len']} tokens.`

1. Pretrained on 876M tokens: Telugu web text and Wikipedia, English, and
   romanized Telugu (Tenglish).
2. Fine-tuned on 45,000 generated tool-use conversations, with pretraining
   text mixed in so it keeps its general language ability.

## How well it works

On hand-written questions (never trained on), 82% of the 119 that have an
answer are fully correct: every time and name right and nothing invented.
The same base model fine-tuned without the tool gets 17%. Of the other 26,
it declines 11 of the 16 it cannot answer and handles all 10 small-talk
questions without the tool: 118 of 145 in all. Details:
[Stage 5](https://github.com/abburisaikarthik/telugu-panchangam-llm#stage-5-evaluation).

## Limits

* Answers only one-day Panchangam questions for 15 cities in Andhra Pradesh,
  Telangana, Chennai and Bengaluru.
* A question far from the training patterns can get a confident wrong tool
  call (wrong item or date); the tool call is shown with every answer.
* Declines unsupported questions about two times in three; a town it does not
  know can be swapped for one it does.
* Not a general chat model.

Exported {date.today().isoformat()} from the round-3 checkpoint (Stage 7).
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft3-small/best.pt")
    ap.add_argument("--name", default="telugu-panchangam-44m")
    ap.add_argument("--out", default="release")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    from telugu_llm.agent.chat import Agent

    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu")
    # .half() makes a new tensor per name; keep tied weights (embedding = output
    # layer) as one tensor, or the file stores the 16 MB embedding twice.
    halves: dict[int, torch.Tensor] = {}
    half = {}
    for k, v in ck["model"].items():
        if v.is_floating_point():
            v = halves.setdefault(v.data_ptr(), v.half())
        half[k] = v
    torch.save({"model": half, "model_config": ck["model_config"]}, out / "model.pt")
    shutil.copy(TOKENIZER, out / "tokenizer.json")

    # float16 must be as accurate as float32
    full = Agent(a.ckpt, "cpu")
    small = Agent(str(out / "model.pt"), "cpu", tokenizer=str(out / "tokenizer.json"))
    ok32, ans32 = handwritten_score(full)
    ok16, ans16 = handwritten_score(small)
    changed = sum(x != y for x, y in zip(ans32, ans16))
    print(f"hand-written questions right: float32 {ok32}, float16 {ok16}; {changed} answers differ")
    if ok16 < ok32 - 1:
        print("float16 is less accurate; release not written")
        return 1

    (out / "MODEL_CARD.md").write_text(card(a.name, small.params, ck["model_config"], out), encoding="utf-8")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.iterdir())
             if p.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps({"name": a.name, "source": a.ckpt, "files": files}, indent=2),
                                       encoding="utf-8")
    src = Path(a.ckpt).stat().st_size
    print(f"{out}: model.pt {files['model.pt']['bytes'] / 2**20:.0f} MB (checkpoint {src / 2**20:.0f} MB); "
          f"float16 right on {ok16} of {len(ans16)} hand-written questions (float32: {ok32})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
