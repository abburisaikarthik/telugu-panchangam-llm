"""Pretrain a model from scratch on the token files from prepare.py.

    python -m telugu_llm.pretrain.train --preset tiny                 # ~10M params
    python -m telugu_llm.pretrain.train --preset tiny --resume        # continue
    python -m telugu_llm.pretrain.train --preset tiny --max-steps 50  # smoke test

What one training step does:
  1. take `accum` micro-batches of random windows from the corpus mix;
  2. run the model, compute the next-token loss, and backpropagate
     (in bfloat16 for speed, with float32 master weights);
  3. clip the gradient norm to 1.0, set the learning rate from the
     schedule (linear warmup, then cosine decay to 10%), and take an AdamW step.

Every `eval_every` steps: validation loss per source on held-out text,
a few sampled continuations, and a checkpoint. Logs go to
checkpoints/<run>/log.jsonl (one JSON object per line).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from telugu_llm.model import PRESETS, ModelConfig, Transformer
from telugu_llm.tokenizer.spec import load_tokenizer

from .data import MIXES, TokenMix, capped_mix, epochs

PROMPTS = [
    "రేపు హైదరాబాద్‌లో",
    "తెలుగు భాష",
    "ఈరోజు తిథి",
    "ee roju",
    "The capital of India",
]


@dataclass
class TrainConfig:
    preset: str = "tiny"
    mix: str = ""                  # data mix name (data.MIXES); default = preset;
                                   # "capped" = worked out from meta.json (data.capped_mix)
    run: str = ""                  # checkpoint folder name; default = preset
    tokens: int = 0                # total training tokens; 0 = 20 x parameters
    batch_size: int = 32           # sequences per micro-batch
    accum: int = 1                 # micro-batches per optimizer step
    seq_len: int = 0               # 0 = the model's max_seq_len
    lr: float = 0.0                # peak learning rate; 0 = preset default
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.02
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 500
    eval_batches: int = 20         # per source
    max_steps: int = 0             # stop early (smoke tests); 0 = run to the end
    compile: bool = False          # torch.compile (needs Triton; off on Windows)
    seed: int = 1337


DEFAULT_LR = {"tiny": 2e-3, "small": 1e-3, "base": 6e-4}


def keep_awake() -> None:
    """On Windows, ask the OS not to idle-sleep while this process runs.
    Released automatically when training ends; changes no settings.
    (A closed lid or choosing Sleep still sleeps.)"""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def lr_at(step: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(model, val: TokenMix, tc: TrainConfig, T: int, device: str, ctx,
             mix: dict[str, float]) -> dict:
    model.eval()
    out = {}
    for name in val.names:
        losses = []
        for _ in range(tc.eval_batches):
            x, y = val.batch(tc.batch_size, T, device, source=name)
            with ctx:
                losses.append(model(x, y)[1].item())
        out[name] = sum(losses) / len(losses)
    out["mix"] = sum(mix[n] * out[n] for n in val.names) / sum(mix.values())
    model.train()
    return out


@torch.no_grad()
def samples(model, tok, device: str, ctx, max_new: int = 40) -> list[str]:
    model.eval()
    out = []
    for p in PROMPTS:
        ids = torch.tensor([tok.encode(p, add_special_tokens=False).ids], device=device)
        with ctx:
            gen = model.generate(ids, max_new, temperature=0.8, top_k=50,
                                 stop_id=tok.token_to_id("<|eos|>"))
        out.append(tok.decode(gen[0].tolist()))
    model.train()
    return out


def save(path: Path, model, opt, step: int, tokens: int, mc: ModelConfig,
         tc: TrainConfig, best: float) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                "tokens": tokens, "model_config": mc.to_dict(), "train_config": asdict(tc),
                "best_val": best}, tmp)
    tmp.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for f, default in asdict(TrainConfig()).items():
        if isinstance(default, bool):
            ap.add_argument(f"--{f.replace('_', '-')}", action="store_true")
        else:
            ap.add_argument(f"--{f.replace('_', '-')}", type=type(default), default=default)
    ap.add_argument("--resume", action="store_true")
    a = vars(ap.parse_args(argv))
    resume = a.pop("resume")
    tc = TrainConfig(**a)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    keep_awake()
    torch.manual_seed(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext())

    meta = TokenMix.meta()
    mc = ModelConfig(**{**PRESETS[tc.preset].to_dict(), "vocab_size": meta["vocab_size"]})
    run_dir = Path("checkpoints") / (tc.run or tc.preset)
    run_dir.mkdir(parents=True, exist_ok=True)
    last = run_dir / "last.pt"

    model = Transformer(mc).to(device)
    n_params = model.num_params()
    T = tc.seq_len or mc.max_seq_len
    tokens_total = tc.tokens or 20 * n_params
    mix_name = tc.mix or tc.preset
    if mix_name == "capped":
        train_tokens = {n: c["train"] for n, c in meta["tokens"].items()}
        mix = capped_mix(train_tokens, tokens_total)
        from .data import MAX_EPOCHS
        for n, e in epochs(mix, train_tokens, tokens_total).items():
            warn = "   <- WARNING: more than the cap; is a source missing?" if e > MAX_EPOCHS + 0.01 else ""
            print(f"  mix {n:18s} {100 * mix[n]:5.1f}%  read {e:.2f} times{warn}")
    else:
        mix = MIXES[mix_name]
    tokens_per_step = tc.batch_size * tc.accum * T
    total_steps = math.ceil(tokens_total / tokens_per_step)
    warmup = max(1, int(tc.warmup_frac * total_steps))
    peak_lr = tc.lr or DEFAULT_LR[tc.preset]
    opt = model.optimizer(peak_lr, tc.weight_decay, device_type=device)

    step, best = 0, float("inf")
    if resume and last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck["best_val"]
        print(f"resumed from step {step}")

    print(f"model {tc.preset}: {n_params / 1e6:.1f}M params "
          f"({model.num_params(non_embedding=True) / 1e6:.1f}M without embeddings)")
    print(f"training {tokens_total / 1e6:.0f}M tokens = {total_steps:,} steps x "
          f"{tokens_per_step:,} tokens, peak lr {peak_lr}, device {device}")
    (run_dir / "config.json").write_text(json.dumps(
        {"model": mc.to_dict(), "train": asdict(tc), "params": n_params,
         "total_steps": total_steps, "mix": mix}, indent=2))

    fwd = torch.compile(model) if tc.compile else model
    tok = load_tokenizer(meta["tokenizer"])
    train = TokenMix("train", mix, seed=tc.seed + step)
    val = TokenMix("val", mix, seed=12345)
    log = open(run_dir / "log.jsonl", "a", encoding="utf-8")

    stop = min(total_steps, step + tc.max_steps) if tc.max_steps else total_steps
    t0 = time.time()
    while step < stop:
        lr = lr_at(step, total_steps, peak_lr, warmup, tc.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for _ in range(tc.accum):
            x, y = train.batch(tc.batch_size, T, device)
            with ctx:
                loss = fwd(x, y)[1] / tc.accum
            loss.backward()
            loss_sum += loss.item()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % 50 == 0 or step == stop:
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            t0 = time.time()
            n = 50 if step % 50 == 0 else step % 50
            tps = n * tokens_per_step / dt
            eta = (total_steps - step) * tokens_per_step / tps / 60
            mem = f"  {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""
            print(f"step {step:>6}/{total_steps}  loss {loss_sum:.3f}  lr {lr:.2e}  "
                  f"gnorm {gnorm:.2f}  {tps / 1e3:.0f}k tok/s  eta {eta:.0f} min{mem}", flush=True)
            log.write(json.dumps({"step": step, "tokens": step * tokens_per_step,
                                  "loss": loss_sum, "lr": lr, "gnorm": gnorm,
                                  "tok_per_s": tps}) + "\n")
            log.flush()

        if step % tc.eval_every == 0 or step == stop:
            ev = evaluate(model, val, tc, T, device, ctx, mix)
            print("  val " + "  ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
            gens = samples(model, tok, device, ctx)
            for g in gens:
                print("   >", g.replace("\n", " / ")[:160])
            log.write(json.dumps({"step": step, "tokens": step * tokens_per_step,
                                  "val": ev, "samples": gens}, ensure_ascii=False) + "\n")
            log.flush()
            save(last, model, opt, step, step * tokens_per_step, mc, tc, min(best, ev["mix"]))
            if ev["mix"] < best:
                best = ev["mix"]
                torch.save({"model": model.state_dict(), "model_config": mc.to_dict(),
                            "step": step, "val": ev}, run_dir / "best.pt")
            t0 = time.time()      # do not count eval time in tok/s
    log.close()
    print(f"done: step {step}, best val (mix) {best:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
