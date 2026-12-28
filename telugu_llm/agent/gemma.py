"""Fine-tune Google's Gemma 4 E2B on the round-3 conversations (LoRA), and
run it as an agent with the same interface as ours.

    python -m telugu_llm.agent.gemma train                    # 10,000 conversations -> checkpoints/gemma-e2b-sft3
    python -m telugu_llm.agent.gemma ask "repu rahukalam eppudu?"

Gemma 4 E2B already knows Telugu: it is the best small model on the
IndicLLMs Telugu leaderboard, and its tokenizer needs about as many tokens
for our conversations as our own Telugu tokenizer. It has 5.1B parameters,
but most of them are lookup tables, so it fits a 6 GB GPU like this:

  * The vocabulary is trimmed from 262,144 to 93,822 tokens first
    (gemma_vocab.py), which also drops the vision and audio towers.
  * The per-layer embeddings (PLE: 93,822 tokens x 35 layers x 256, 0.84B
    parameters, 1.7 GB) are only looked up, never multiplied. They stay in
    the model file, memory-mapped: a question reads just its own rows.
  * The decoder's linear layers (1.75B) are loaded in 4 bits (NF4), about
    1 GB. The token embedding (0.14B, also the output layer) stays bfloat16.
  * Only small LoRA matrices are trained (QLoRA); the 4-bit weights are frozen.

The chat format reuses Gemma's own control tokens:

    <bos><|turn>system\\n{system}<turn|>\\n<|turn>user\\n{question}<turn|>\\n<|turn>model\\n
    <|tool_call>{json}<tool_call|><|tool_response>{json}<tool_response|>{answer}<turn|>

The model is trained on the tool call and the answer only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import tool
from .chat import Turn
from .chat_format import dumps, system_prompt

BASE = Path("checkpoints/hf/gemma-4-E2B-te")     # vocabulary trimmed by gemma_vocab.py
OUT = Path("checkpoints/gemma-e2b-sft3")
PREFIX = "model.language_model."
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------- loading

class MappedEmbedding(nn.Module):
    """A frozen bfloat16 embedding read straight from the safetensors file."""

    def __init__(self, path: Path, offset: int, shape: list[int], scale: float, device) -> None:
        super().__init__()
        rows = np.memmap(path, dtype=np.int16, mode="c", offset=offset, shape=tuple(shape))
        self.table = torch.from_numpy(rows)          # int16 bits of bfloat16 values
        self.scale = scale
        self.device = torch.device(device)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.table[ids.cpu()].view(torch.bfloat16)
        return rows.to(self.device, non_blocking=True) * self.scale


def _header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def load_model(base: Path = BASE, device: str = "cuda", four_bit: bool = True):
    """Gemma4ForCausalLM (text only), ready on `device`."""
    import bitsandbytes as bnb
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    cfg = AutoConfig.from_pretrained(base).get_text_config()
    with init_empty_weights(include_buffers=False):
        model = Gemma4ForCausalLM(cfg)
    path = base / "model.safetensors"
    header, start = _header(path)
    # the original checkpoint (multimodal layout) or the trimmed one (text only)
    prefix = PREFIX if PREFIX + "embed_tokens.weight" in header else "model."
    ple = header[prefix + "embed_tokens_per_layer.weight"]
    model.model.embed_tokens_per_layer = MappedEmbedding(
        path, start + ple["data_offsets"][0], ple["shape"], cfg.hidden_size_per_layer_input ** 0.5, device)

    with safe_open(path, "pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith(prefix) or key == prefix + "embed_tokens_per_layer.weight":
                continue
            name = "model." + key[len(prefix):]
            mod_name, pname = name.rsplit(".", 1)
            try:
                mod = model.get_submodule(mod_name)
            except AttributeError:      # k/v weights of layers that reuse earlier layers' k/v: unused
                continue
            t = f.get_tensor(key).to(torch.bfloat16)
            if four_bit and isinstance(mod, nn.Linear) and ".layers." in name and pname == "weight":
                q = bnb.nn.Linear4bit(mod.in_features, mod.out_features, bias=False, device="meta",
                                      compute_dtype=torch.bfloat16, quant_type="nf4")
                q.weight = bnb.nn.Params4bit(t, requires_grad=False, quant_type="nf4",
                                             compress_statistics=True).to(device)
                parent, child = mod_name.rsplit(".", 1)
                setattr(model.get_submodule(parent), child, q)
            else:
                set_module_tensor_to_device(model, name, device, value=t)
    model.lm_head.weight = model.model.embed_tokens.weight          # tied
    left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if left:
        raise RuntimeError(f"weights missing from the checkpoint: {left[:5]} ...")
    for name, buf in list(model.named_buffers()):
        mod_name, bname = name.rsplit(".", 1) if "." in name else ("", name)
        mod = model.get_submodule(mod_name) if mod_name else model
        mod._buffers[bname] = buf.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


# ---------------------------------------------------------------- chat format

class GemmaChat:
    """Our conversations in Gemma's control tokens. Same idea as
    chat_format.ChatTokenizer: token ids, and which of them are trained."""

    def __init__(self, base: Path = BASE) -> None:
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.id = {k: self.tok.token_to_id(v) for k, v in {
            "bos": "<bos>", "pad": "<pad>", "turn": "<|turn>", "end": "<turn|>", "call": "<|tool_call>",
            "call_end": "<tool_call|>", "result": "<|tool_response>", "result_end": "<tool_response|>",
            "eos": "<eos>"}.items()}

    def text(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False).ids

    def encode(self, messages: list[dict], add_generation_prompt: bool = False):
        ids, mask = [self.id["bos"]], [0]

        def add(toks, train=False):
            ids.extend(toks)
            mask.extend([int(train)] * len(toks))

        i = self.id
        for m in messages:
            role, content = m["role"], m["content"]
            if role in ("system", "user"):
                add([i["turn"]] + self.text(f"{role}\n{content}") + [i["end"]] + self.text("\n"))
                if role == "user":
                    add([i["turn"]] + self.text("model\n"))
            elif role == "tool_call":
                add([i["call"]] + self.text(content) + [i["call_end"]], True)
            elif role == "tool_result":
                add([i["result"]] + self.text(content) + [i["result_end"]])
            elif role == "assistant":
                add(self.text(content) + [i["end"]], True)
            else:
                raise ValueError(role)
        return ids, mask          # after a user or tool result, the model speaks next


# ---------------------------------------------------------------- agent

class GemmaAgent:
    """Same interface as chat.Agent (ask / stream), so eval/run.py can score it."""

    def __init__(self, adapter: str | None = str(OUT / "best"), device: str | None = None,
                 base: Path = BASE) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(base, self.device, four_bit=self.device == "cuda")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        self.chat = GemmaChat(base)
        self.params = 5_123_178_051

    @torch.no_grad()
    def _generate(self, messages, max_new: int) -> tuple[list[int], int | None]:
        ids, _ = self.chat.encode(messages)
        x = torch.tensor([ids], device=self.device)
        stops = [self.chat.id["call_end"], self.chat.id["end"], self.chat.id["eos"]]
        out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new,
                                  do_sample=False, eos_token_id=stops, pad_token_id=self.chat.id["pad"])
        new = out[0, len(ids):].tolist()
        stop = new[-1] if new and new[-1] in stops else None
        return (new[:-1] if stop is not None else new), stop

    def stream(self, question: str, today: date | None = None, city: str = "hyderabad",
               temperature: float = 0.0, max_new: int = 320):
        today = today or tool.today_ist()
        msgs = [{"role": "system", "content": system_prompt(today, city)},
                {"role": "user", "content": question}]
        turn = Turn(question, messages=msgs)
        t0 = time.perf_counter()
        new, stop = self._generate(msgs, max_new)
        turn.generated += len(new) + 1
        if new[:1] == [self.chat.id["call"]]:
            text = self.chat.tok.decode(new[1:])
            turn.tool_call_text = text
            try:
                turn.tool_call = json.loads(text)
                turn.tool_result = tool.run(turn.tool_call, today)
            except Exception as e:
                turn.error = f"{type(e).__name__}: {e}"
                turn.tool_result = {"error": "bad_tool_call"}
            yield {"type": "tool_call", "text": text, "call": turn.tool_call}
            yield {"type": "tool_result", "result": turn.tool_result}
            msgs += [{"role": "tool_call", "content": text},
                     {"role": "tool_result", "content": dumps(turn.tool_result)}]
            new, stop = self._generate(msgs, max_new)
            turn.generated += len(new) + 1
        turn.answer = self.chat.tok.decode(new).strip()
        yield {"type": "token", "text": turn.answer}
        turn.seconds = time.perf_counter() - t0
        msgs.append({"role": "assistant", "content": turn.answer})
        yield {"type": "done", "turn": turn}

    def ask(self, question, today=None, city="hyderabad", temperature=0.0, max_new=320) -> Turn:
        for ev in self.stream(question, today, city, temperature, max_new):
            if ev["type"] == "done":
                return ev["turn"]
        raise RuntimeError("stream ended without a result")


# ---------------------------------------------------------------- training

def batches(rows: list, size: int, rng: random.Random, shuffle: bool = True):
    """Batches of similar length (less padding); the batch order is shuffled."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(groups)
    return groups


def collate(rows: list, idx: list[int], pad: int, device):
    n = max(len(rows[i][0]) for i in idx)
    x = torch.full((len(idx), n), pad, dtype=torch.long)
    m = torch.zeros((len(idx), n), dtype=torch.bool)
    att = torch.zeros((len(idx), n), dtype=torch.long)
    for b, i in enumerate(idx):
        ids, mask = rows[i]
        x[b, :len(ids)] = torch.tensor(ids)
        m[b, :len(ids)] = torch.tensor(mask, dtype=torch.bool)
        att[b, :len(ids)] = 1
    return x.to(device), m.to(device), att.to(device)


def loss_on(model, x, m, att, softcap: float):
    """Cross-entropy on the trained tokens only: the 262k-token output layer is
    applied to those positions, not to the whole sequence."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = inner.model(input_ids=x, attention_mask=att).last_hidden_state
    sel = m[:, 1:]
    logits = inner.lm_head(h[:, :-1][sel]).float()
    logits = torch.tanh(logits / softcap) * softcap
    return nn.functional.cross_entropy(logits, x[:, 1:][sel])


def train(a) -> int:
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    rng = random.Random(0)
    chat = GemmaChat()
    def load(path, n):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        rng.shuffle(rows)
        return [chat.encode(r["messages"]) for r in rows[:n]]
    train_rows = load(Path(a.data) / "train.jsonl", a.limit)
    val_rows = load(Path(a.data) / "val.jsonl", a.val)
    print(f"{len(train_rows)} train, {len(val_rows)} val conversations; "
          f"mean {sum(len(r[0]) for r in train_rows) / len(train_rows):.0f} tokens", flush=True)

    model = load_model()
    softcap = model.config.final_logit_softcapping
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    groups = batches(train_rows, a.batch, rng)
    steps = math.ceil(len(groups) / a.accum)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    pad = chat.id["pad"]

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        for idx in batches(val_rows, a.batch, rng, shuffle=False):
            x, m, att = collate(val_rows, idx, pad, "cuda")
            k = int(m[:, 1:].sum())
            tot += loss_on(model, x, m, att, softcap).item() * k
            n += k
        model.train()
        return tot / n

    best = float("inf")
    v = val_loss()
    print(f"step 0  val {v:.4f}", flush=True)
    model.train()
    t0, step = time.time(), 0
    for g in range(0, len(groups), a.accum):
        for idx in groups[g:g + a.accum]:
            x, m, att = collate(train_rows, idx, pad, "cuda")
            loss = loss_on(model, x, m, att, softcap) / a.accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0:
            el = time.time() - t0
            print(f"step {step:5d}/{steps}  loss {loss.item() * a.accum:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{el / step:.2f}s/step  eta {el / step * (steps - step) / 60:.0f} min  "
                  f"gpu {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            log.write(json.dumps({"step": step, "loss": loss.item() * a.accum}) + "\n")
        if step % a.eval_every == 0 or step == steps:
            v = val_loss()
            log.write(json.dumps({"step": step, "val": v}) + "\n"); log.flush()
            print(f"  val {v:.4f}", flush=True)
            if v < best:
                best = v
                model.save_pretrained(out / "best")
    print(f"done: best val {best:.4f} -> {out / 'best'}  ({(time.time() - t0) / 60:.0f} min)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/sft3")
    t.add_argument("--limit", type=int, default=10000, help="training conversations")
    t.add_argument("--val", type=int, default=200)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--out", default=str(OUT))
    q = sub.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--adapter", default=str(OUT / "best"))
    q.add_argument("--today", type=date.fromisoformat, default=None)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "train":
        return train(a)
    agent = GemmaAgent(a.adapter if a.adapter != "none" else None)
    turn = agent.ask(a.question, a.today)
    print("tool call:", turn.tool_call_text)
    print(turn.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
