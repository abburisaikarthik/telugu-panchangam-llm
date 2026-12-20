"""How a conversation is laid out as tokens, using the special tokens that
were reserved in Stage 2:

    <|bos|>
    <|system|>today: 2026-12-20 (Sunday). default city: hyderabad<|end|>
    <|user|>repu rahukalam eppudu?<|end|>
    <|assistant|><|tool_call|>{"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam"]}<|end|>
    <|tool_result|>{"date":"2026-12-21", ... "rahu_kalam":["07:58 AM - 09:21 AM"]}<|end|>
    <|assistant|>repu (21 Dec 2026, Monday) Hyderabad lo rahukalam 07:58 AM - 09:21 AM.<|end|>

Training only counts the loss on what the model has to produce: the tokens
after each <|assistant|>, up to and including <|end|>. The system prompt,
the question and the tool result are given to it; it never learns to write
those (and never learns to invent a tool result).
"""

from __future__ import annotations

import json
from datetime import date

from panchangam.names import VARAS

ROLES = {"system", "user", "assistant", "tool_call", "tool_result"}


def system_prompt(today: date, city: str = "hyderabad") -> str:
    day = VARAS[(today.weekday() + 1) % 7][0]
    return f"today: {today.isoformat()} ({day}). default city: {city}"


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class ChatTokenizer:
    def __init__(self, tok) -> None:
        self.tok = tok
        self.id = {name: tok.token_to_id(f"<|{name}|>")
                   for name in ["bos", "eos", "pad", "end", *ROLES]}

    def text(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False).ids

    def encode(self, messages: list[dict], add_generation_prompt: bool = False):
        """Token ids and a 0/1 mask of which tokens the model is trained to
        produce. With add_generation_prompt, ends with <|assistant|> so the
        model continues from there."""
        ids, mask = [self.id["bos"]], [0]

        def add(toks, train):
            ids.extend(toks)
            mask.extend([int(train)] * len(toks))

        for m in messages:
            role, content = m["role"], m["content"]
            if role in ("system", "user", "tool_result"):
                add([self.id[role]] + self.text(content) + [self.id["end"]], False)
            elif role == "tool_call":
                add([self.id["assistant"]], False)
                add([self.id["tool_call"]] + self.text(content) + [self.id["end"]], True)
            elif role == "assistant":
                add([self.id["assistant"]], False)
                add(self.text(content) + [self.id["end"]], True)
            else:
                raise ValueError(role)
        if add_generation_prompt:
            add([self.id["assistant"]], False)
        return ids, mask
