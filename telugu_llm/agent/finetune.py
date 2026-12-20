"""Supervised fine-tuning (SFT): teach the pretrained model to call the tool.

    python -m telugu_llm.agent.finetune                       # from checkpoints/small/best.pt
    python -m telugu_llm.agent.finetune --base checkpoints/tiny/best.pt --out checkpoints/sft-tiny
    python -m telugu_llm.agent.finetune --no-tool --out checkpoints/notool-small   # baseline

Same next-token loss as pretraining, with two differences:
  * the data is whole conversations (data/sft/*.jsonl), padded into batches;
  * only the tokens the model must produce count (tool call and answer);
    every other position has target -1, which the loss ignores.

Starts from the pretrained weights, so the model already knows Telugu and
only has to learn the conversation format and when to call the tool.

--replay W mixes plain pretraining text into every step (round 2, after
Stage 5 found that fine-tuning alone erased most of the model's Telugu):
each step adds a batch of ordinary text, weighted W, so the model keeps
practising language while it learns the conversations.

    python -m telugu_llm.agent.finetune --data data/sft2 --replay 1 --lr 1e-4 --epochs 1 --out checkpoints/sft2-small

--no-tool is the Stage 5 baseline: the same conversations with the tool call
and result removed, so the model must answer from the question alone.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from telugu_llm.model import ModelConfig, Transformer
from telugu_llm.pretrain.data import MIXES, TokenMix
from telugu_llm.pretrain.train import keep_awake, lr_at
from telugu_llm.tokenizer.spec import load_tokenizer

from .chat_format import ChatTokenizer

DATA_DIR = Path("data/sft")
TOKENIZER = "artifacts/tokenizer/telugu-bpe-16k.json"
# Validation logits are kept in float32: 8 conversations x ~550 tokens x 16k
# vocabulary is ~0.3 GB. (32 at once held 1.2 GB, which on a 6 GB card pushed
# training into slow shared system memory once replay batches were added.)
VAL_BATCH = 8
MICRO_TOKENS = 4096


def strip_tool(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m["role"] not in ("tool_call", "tool_result")]


def load_examples(path: Path, ct: ChatTokenizer, max_len: int, no_tool: bool = False) -> list[dict]:
    out, dropped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            msgs = strip_tool(ex["messages"]) if no_tool else ex["messages"]
            ids, mask = ct.encode(msgs)
            if len(ids) > max_len:
                dropped += 1
                continue
            out.append({"ids": ids, "mask": mask, "split": ex["split"], "lang": ex["lang"]})
    if dropped:
        print(f"  {path.name}: dropped {dropped} longer than {max_len} tokens")
    return out


def collate(batch: list[dict], pad_id: int, device: str, multiple: int = 1, max_len: int = 10**9):
    """x = ids[:-1]; y = ids[1:] where the model should produce it, else -1.
    The length is rounded up to `multiple`: a few fixed shapes instead of a
    new one every step, which keeps GPU memory from fragmenting."""
    T = max(len(b["ids"]) for b in batch) - 1
    T = min(-(-T // multiple) * multiple, max_len)
    x = torch.full((len(batch), T), pad_id, dtype=torch.long)
    y = torch.full((len(batch), T), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        ids, mask = torch.tensor(b["ids"]), torch.tensor(b["mask"])
        n = len(ids) - 1
        x[i, :n] = ids[:-1]
        y[i, :n] = torch.where(mask[1:].bool(), ids[1:], torch.tensor(-1))
    return x.to(device), y.to(device)


def batches(examples: list[dict], B: int, rng: random.Random):
    """Shuffled batches of similar length (less padding)."""
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    chunks = [sorted(idx[i:i + B * 50], key=lambda j: len(examples[j]["ids"]))
              for i in range(0, len(idx), B * 50)]
    out = [[examples[j] for j in c[i:i + B]] for c in chunks for i in range(0, len(c), B)]
    rng.shuffle(out)
    return out


@torch.no_grad()
def val_loss(model, examples, B, pad_id, device, ctx) -> dict:
    model.eval()
    sums: dict[str, list[float]] = {}
    for i in range(0, len(examples), B):
        chunk = examples[i:i + B]
        x, y = collate(chunk, pad_id, device)
        with ctx:
            logits = model(x)[0]
        loss = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y,
                                                 ignore_index=-1, reduction="none")
        for b, ex in enumerate(chunk):
            n = (y[b] != -1).sum().item()
            s = sums.setdefault(ex["split"], [0.0, 0])
            s[0] += loss[b].sum().item()
            s[1] += n
    out = {k: v[0] / v[1] for k, v in sums.items()}
    out["all"] = sum(v[0] for v in sums.values()) / sum(v[1] for v in sums.values())
    model.train()
    return out


@torch.no_grad()
def text_loss(model, val: TokenMix, T: int, device, ctx, batches: int = 6, B: int = 4) -> float:
    """Loss on held-out pretraining text: is the model still good at language?"""
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = val.batch(B, T, device)
        with ctx:
            losses.append(model(x, y)[1].item())
    model.train()
    return sum(losses) / len(losses)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/small/best.pt")
    ap.add_argument("--out", default="checkpoints/sft-small")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tool", action="store_true", help="baseline: train without the tool")
    ap.add_argument("--data", default=str(DATA_DIR), help="folder with train.jsonl and val.jsonl")
    ap.add_argument("--replay", type=float, default=0.0,
                    help="weight of a plain-text batch added to every step (0 = off)")
    ap.add_argument("--replay-batch", type=int, default=4)
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    keep_awake()
    torch.manual_seed(a.seed)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)

    ck = torch.load(a.base, map_location=device)
    mc = ModelConfig(**ck["model_config"])
    model = Transformer(mc).to(device)
    model.load_state_dict(ck["model"])
    ct = ChatTokenizer(load_tokenizer(TOKENIZER))
    pad_id = ct.id["pad"]

    data = Path(a.data)
    train = load_examples(data / "train.jsonl", ct, mc.max_seq_len, a.no_tool)
    val = load_examples(data / "val.jsonl", ct, mc.max_seq_len, a.no_tool)
    T = mc.max_seq_len
    text_train = TokenMix("train", MIXES["small"], seed=a.seed) if a.replay else None
    text_val = TokenMix("val", MIXES["small"], seed=12345)
    rng = random.Random(a.seed)
    steps_per_epoch = math.ceil(len(train) / a.batch_size)
    total = int(a.epochs * steps_per_epoch)
    warmup = max(1, total // 30)
    opt = model.optimizer(a.lr, weight_decay=0.1, device_type=device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w", encoding="utf-8")
    print(f"base {a.base}: {model.num_params() / 1e6:.1f}M params; {len(train):,} train / "
          f"{len(val):,} val conversations; {total:,} steps ({a.epochs} epochs), lr {a.lr}")

    ev = val_loss(model, val, VAL_BATCH, pad_id, device, ctx)
    ev["text"] = text_loss(model, text_val, T, device, ctx)
    print(f"step 0 val {ev}")
    if a.replay:
        print(f"replay: {a.replay_batch} x {T} tokens of pretraining text per step, weight {a.replay}")
    best, step, t0, seen_tok = float("inf"), 0, time.time(), 0
    while step < total:
        for batch in batches(train, a.batch_size, rng):
            if step >= total:
                break
            lr = lr_at(step, total, a.lr, warmup, 0.1)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = collate(batch, pad_id, device, multiple=64, max_len=T)
            # At most MICRO_TOKENS per forward pass: 16 of the longest
            # conversations at once peak at 5.5 GB, too close to a 6 GB card.
            # Each pass is weighted by its share of trained tokens, so the
            # gradient equals that of the whole batch.
            n_total = (y != -1).sum()
            rows = max(1, MICRO_TOKENS // x.size(1))
            loss = torch.zeros((), device=device)
            for i in range(0, x.size(0), rows):
                xm, ym = x[i:i + rows], y[i:i + rows]
                n = (ym != -1).sum()
                if n == 0:
                    continue
                with ctx:
                    part = model(xm, ym)[1] * n / n_total
                part.backward()
                loss += part.detach()
            if text_train is not None:     # in micro-batches of 2: same text, lower peak memory
                for _ in range(0, a.replay_batch, 2):
                    xt, yt = text_train.batch(min(2, a.replay_batch), T, device)
                    with ctx:
                        tloss = model(xt, yt)[1]
                    (a.replay * tloss * xt.size(0) / a.replay_batch).backward()
                    seen_tok += xt.numel()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            seen_tok += x.numel()
            if device == "cuda" and step % 100 == 0:
                torch.cuda.empty_cache()
            if step % 100 == 0:
                dt = time.time() - t0
                print(f"step {step:>5}/{total}  loss {loss.item():.4f}  lr {lr:.2e}  "
                      f"{seen_tok / dt / 1e3:.0f}k tok/s", flush=True)
                log.write(json.dumps({"step": step, "loss": loss.item(), "lr": lr}) + "\n")
                t0, seen_tok = time.time(), 0
            if step % a.eval_every == 0 or step == total:
                ev = val_loss(model, val, VAL_BATCH, pad_id, device, ctx)
                ev["text"] = text_loss(model, text_val, T, device, ctx)
                print(f"  val {ev}", flush=True)
                if device == "cuda":
                    torch.cuda.empty_cache()   # hand evaluation buffers back before training resumes
                log.write(json.dumps({"step": step, "val": ev}) + "\n")
                log.flush()
                if ev["all"] < best:
                    best = ev["all"]
                    torch.save({"model": model.state_dict(), "model_config": mc.to_dict(),
                                "step": step, "val": ev, "base": a.base, "no_tool": a.no_tool,
                                "replay": a.replay, "data": a.data}, out / "best.pt")
                t0 = time.time()
    print(f"done: best val {best:.4f} -> {out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
