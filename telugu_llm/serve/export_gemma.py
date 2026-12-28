"""Package the fine-tuned Gemma 4 E2B as a standalone Hugging Face model.

    python -m telugu_llm.serve.export_gemma          # -> release/hf/telugu-panchangam-gemma4-e2b

Training keeps the base weights frozen and learns small LoRA matrices on
top (W + 2 * B @ A for each linear layer). Here they are folded into the
weights, so the release is one ordinary model:

  * text only, with the trimmed 93.8k-token vocabulary (gemma_vocab.py),
    so it is 5.8 GB instead of Gemma's 10.3 GB;
  * Gemma4ForCausalLM: loads with AutoModelForCausalLM, no project code;
  * the tokenizer carries a chat template that renders our conversation format.

The weights are written one tensor at a time (this machine has a few GB of
RAM free). Checks before the folder is accepted:
  * the chat template gives the same token ids as GemmaChat;
  * every LoRA matrix was folded into a weight;
  * the model answers the 145 hand-written questions about as well as base +
    adapter did (at most two worse), both in bfloat16 and loaded with plain
    transformers in 4-bit. Folding is not exact: training saw 4-bit-rounded
    weights under the LoRA, the release has the original ones. Measured:
    134 right for base + adapter, 132 for the release in either precision.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

import torch

ADAPTER = Path("checkpoints/gemma-e2b-sft3/best")
BASE = Path("checkpoints/hf/gemma-4-E2B-te")
OUT = Path("release/hf/telugu-panchangam-gemma4-e2b")
CARD = Path(__file__).with_name("gemma_card.md")

TEMPLATE = (
    "{{ bos_token }}"
    "{% for m in messages %}"
    "{% if m['role'] in ['system', 'user'] %}<|turn>{{ m['role'] }}\n{{ m['content'] }}<turn|>\n"
    "{% if m['role'] == 'user' %}<|turn>model\n{% endif %}"
    "{% elif m['role'] == 'tool_call' %}<|tool_call>{{ m['content'] }}<tool_call|>"
    "{% elif m['role'] == 'tool_result' %}<|tool_response>{{ m['content'] }}<tool_response|>"
    "{% elif m['role'] == 'assistant' %}{{ m['content'] }}<turn|>"
    "{% endif %}{% endfor %}"
)


def fold(adapter: Path, base: Path, out: Path) -> int:
    """Write base + LoRA as one safetensors file. Returns LoRA pairs folded.

    The LoRA matrices were trained on top of the 4-bit decoder weights, but
    they are added to the original bfloat16 ones. Added to the 4-bit-rounded
    weights the bfloat16 release would be exact, but loading it in 4-bit
    again rounds every weight back to its old 4-bit value and erases most of
    the fine-tuning (10 of 145 questions right instead of 132).
    Added to the originals, it gets 132 in bfloat16 and in 4-bit."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    from telugu_llm.agent.gemma import _header
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    pairs = {}
    for k in lora:
        if ".lora_A." in k:
            target = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
            pairs[target] = (lora[k], lora[k.replace(".lora_A.", ".lora_B.")])
    header, _ = _header(base / "model.safetensors")
    names = [k for k in header if k != "__metadata__"]
    plan, offset = {}, 0
    for k in names:
        size = header[k]["data_offsets"][1] - header[k]["data_offsets"][0]
        plan[k] = {"dtype": header[k]["dtype"], "shape": header[k]["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    head = json.dumps({"__metadata__": {"format": "pt"}, **plan}, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    folded = 0
    with open(out / "model.safetensors", "wb") as f, safe_open(base / "model.safetensors", "pt", device="cpu") as s:
        f.write(struct.pack("<Q", len(head)) + head)
        for k in names:
            w = s.get_tensor(k)
            if k in pairs:
                a, b = pairs[k]
                w = (w.float() + scale * (b.float() @ a.float())).to(torch.bfloat16)
                folded += 1
            f.write(w.contiguous().view(torch.int16).numpy().tobytes())
    if folded != len(pairs):
        raise RuntimeError(f"folded {folded} of {len(pairs)} LoRA pairs")
    return folded


def check_template(out: Path) -> list[str]:
    from jinja2 import Template
    from tokenizers import Tokenizer
    from telugu_llm.agent.gemma import GemmaChat
    chat, tok = GemmaChat(BASE), Tokenizer.from_file(str(out / "tokenizer.json"))
    bad = 0
    for line, _ in zip(open("data/sft3/val.jsonl", encoding="utf-8"), range(200)):
        msgs = json.loads(line)["messages"]
        text = Template(TEMPLATE).render(messages=msgs, bos_token="<bos>")
        bad += tok.encode(text, add_special_tokens=False).ids != chat.encode(msgs)[0]
    return [f"chat template differs from GemmaChat on {bad} of 200 conversations"] if bad else []


class PlainAgent:
    """The released folder through plain transformers, with this project's tool loop."""

    def __init__(self, path: Path) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from telugu_llm.agent.gemma import GemmaAgent
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, device_map="cuda", dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                                   llm_int8_skip_modules=["embed_tokens", "lm_head",
                                                                          "per_layer_model_projection"]))
        self.agent = GemmaAgent.__new__(GemmaAgent)            # reuse its tool loop
        self.agent.device, self.agent.model, self.agent.params = "cuda", self.model, 0
        from telugu_llm.agent.gemma import GemmaChat
        self.agent.chat = GemmaChat(path)

    def ask(self, q, today):
        return self.agent.ask(q, today)


class Bf16Agent:
    """The released weights in bfloat16, through gemma.load_model (the large
    per-layer embedding stays on disk, so it fits a 6 GB GPU)."""

    def __init__(self, path: Path) -> None:
        from telugu_llm.agent.gemma import GemmaAgent, GemmaChat, load_model
        self.agent = GemmaAgent.__new__(GemmaAgent)
        self.agent.device, self.agent.params = "cuda", 0
        self.agent.model = load_model(path, "cuda", four_bit=False)
        self.agent.chat = GemmaChat(path)

    def ask(self, q, today):
        return self.agent.ask(q, today)


def check_answers(out: Path, adapter: Path) -> tuple[list[str], dict]:
    from telugu_llm.agent.gemma import GemmaAgent
    from telugu_llm.serve.export import handwritten_score
    right = {}
    for name, make in (("bfloat16", Bf16Agent), ("4-bit", PlainAgent)):
        agent = make(out)
        right[name], _ = handwritten_score(agent)
        del agent
        torch.cuda.empty_cache()
    saved = Path("artifacts/eval/answers-Gemma-4-E2B-tool-round-3.jsonl")   # from eval.run, same adapter
    if adapter == ADAPTER and saved.exists():
        rows = [json.loads(l) for l in open(saved, encoding="utf-8")]
        right["adapter"] = sum(bool(s.get("correct", s.get("declined", s.get("no_call"))))
                               for r in rows if r["set"] == "handwritten" for s in [r["scores"]])
    else:
        right["adapter"], _ = handwritten_score(GemmaAgent(str(adapter)))
    print(f"hand-written questions right: base + adapter {right['adapter']}, "
          f"released model in bfloat16 {right['bfloat16']}, in 4-bit {right['4-bit']}")
    problems = [f"released model in {n} is worse: {right[n]} vs {right['adapter']}"
                for n in ("bfloat16", "4-bit") if right[n] < right["adapter"] - 2]
    return problems, right


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, default=ADAPTER)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--skip-answers", action="store_true", help="skip the 145-question check")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)

    print(f"folded {fold(a.adapter, BASE, a.out)} LoRA pairs")
    for name in ("config.json", "tokenizer.json"):
        shutil.copy(BASE / name, a.out / name)
    # greedy, and stop where the tool loop takes over: end of turn, end of a tool call
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    ids = {t: tok.token_to_id(t) for t in ("<pad>", "<bos>", "<eos>", "<turn|>", "<tool_call|>")}
    (a.out / "generation_config.json").write_text(json.dumps({
        "bos_token_id": ids["<bos>"], "pad_token_id": ids["<pad>"], "do_sample": False,
        "eos_token_id": [ids["<eos>"], ids["<turn|>"], ids["<tool_call|>"]]}, indent=2))
    tc = json.loads((BASE / "tokenizer_config.json").read_text())
    tc["chat_template"] = TEMPLATE
    (a.out / "tokenizer_config.json").write_text(json.dumps(tc, indent=2, ensure_ascii=False))
    (a.out / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    shutil.copy(CARD, a.out / "README.md")

    problems = check_template(a.out)
    if not a.skip_answers:
        problems += check_answers(a.out, a.adapter)[0]
    for p in problems:
        print("PROBLEM:", p)
    for f in sorted(a.out.iterdir()):
        print(f"  {f.name:28s} {f.stat().st_size / 1e6:10.2f} MB")
    print("not ready to upload" if problems else f"{a.out} is ready to upload")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
