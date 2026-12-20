"""Talk to the fine-tuned model. The model decides whether to call the tool;
this loop runs the tool and hands the result back.

    python -m telugu_llm.agent.chat                       # interactive
    python -m telugu_llm.agent.chat "repu rahukalam eppudu?"
    python -m telugu_llm.agent.chat "ee roju tithi enti?" --today 2026-12-20 --show-tool

One turn:
  1. prompt = system + user + <|assistant|>; the model generates until <|end|>;
  2. if it starts with <|tool_call|>: parse the JSON, run the engine, append
     <|tool_result|>{...}<|end|><|assistant|> and generate again;
  3. otherwise its text is the answer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import date

import torch

from telugu_llm.model import ModelConfig, Transformer
from telugu_llm.tokenizer.spec import load_tokenizer

from . import tool
from .chat_format import ChatTokenizer, dumps, system_prompt

TOKENIZER = "artifacts/tokenizer/telugu-bpe-16k.json"


@dataclass
class Turn:
    question: str
    tool_call: dict | None = None
    tool_call_text: str | None = None     # raw text, kept when it is not valid JSON
    tool_result: dict | None = None
    answer: str = ""
    error: str | None = None
    messages: list = field(default_factory=list)
    generated: int = 0                    # tokens the model generated (both passes)
    seconds: float = 0.0                  # wall time, tool included


class Agent:
    def __init__(self, ckpt: str = "checkpoints/sft2-small/best.pt", device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location=self.device)
        self.model = Transformer(ModelConfig(**ck["model_config"])).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.ct = ChatTokenizer(load_tokenizer(TOKENIZER))

    def _generate(self, messages, temperature: float, max_new: int) -> list[int]:
        ids, _ = self.ct.encode(messages, add_generation_prompt=True)
        x = torch.tensor([ids], device=self.device)
        ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda"
               else torch.autocast("cpu", enabled=False))
        with ctx:
            out = self.model.generate(x, max_new, temperature=temperature, top_k=20,
                                      stop_id=self.ct.id["end"])
        new = out[0, len(ids):].tolist()
        return new[:-1] if new and new[-1] == self.ct.id["end"] else new

    def ask(self, question: str, today: date | None = None, city: str = "hyderabad",
            temperature: float = 0.0, max_new: int = 320) -> Turn:
        today = today or tool.today_ist()
        msgs = [{"role": "system", "content": system_prompt(today, city)},
                {"role": "user", "content": question}]
        turn = Turn(question, messages=msgs)
        t0 = time.perf_counter()
        out = self._generate(msgs, temperature, max_new)
        turn.generated += len(out) + 1
        if out and out[0] == self.ct.id["tool_call"]:
            text = self.ct.tok.decode(out[1:])
            turn.tool_call_text = text
            try:
                call = json.loads(text)
                turn.tool_call = call
                turn.tool_result = tool.run(call, today)
            except Exception as e:                   # bad JSON or a crash in the tool
                turn.error = f"{type(e).__name__}: {e}"
                turn.tool_result = {"error": "bad_tool_call"}
            msgs += [{"role": "tool_call", "content": text},
                     {"role": "tool_result", "content": dumps(turn.tool_result)}]
            out = self._generate(msgs, temperature, max_new)
            turn.generated += len(out) + 1
        turn.answer = self.ct.tok.decode(out).strip()
        turn.seconds = time.perf_counter() - t0
        msgs.append({"role": "assistant", "content": turn.answer})
        return turn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--ckpt", default="checkpoints/sft2-small/best.pt")
    ap.add_argument("--today", help="pretend today is YYYY-MM-DD")
    ap.add_argument("--show-tool", action="store_true", help="print the tool call and result")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    agent = Agent(a.ckpt)
    today = date.fromisoformat(a.today) if a.today else None

    def show(q):
        t = agent.ask(q, today)
        if a.show_tool and t.tool_call_text is not None:
            print(f"  [tool call]   {t.tool_call_text}")
            print(f"  [tool result] {dumps(t.tool_result)}")
        print(t.answer)

    if a.question:
        show(a.question)
        return 0
    print("Ask about the Panchangam in Telugu, English or Tenglish (empty line to quit).")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        show(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
