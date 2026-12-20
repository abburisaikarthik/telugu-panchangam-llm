"""Measure the fine-tuned model on held-out conversations.

    python -m telugu_llm.agent.evaluate                    # -> artifacts/agent/eval.md
    python -m telugu_llm.agent.evaluate --limit 200        # quicker

The model runs the real loop (generate, call the tool, answer) with greedy
decoding, and is scored against the reference conversation:

  * tool call: called the tool when it should (and not for chit-chat), with
    the right date, city and fields;
  * answer exact: identical to the reference answer;
  * faithful: every time in the answer (HH:MM AM/PM) appears in the tool
    result, i.e. the model invented no times;
  * complete: every time in the reference answer is in the model's answer;
  * language: the answer is in the question's script (Telugu or Latin).

Results are split into "seen" phrasings and "unseen" phrasings (question
templates never used in training).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from .chat import Agent

TIME_RE = re.compile(r"\d\d:\d\d [AP]M(?: \(\d\d \w{3}\))?")
OUT = Path("artifacts/agent/eval.md")


def is_telugu(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum("\u0c00" <= c <= "\u0c7f" for c in letters) / len(letters) > 0.3


def score(ex: dict, turn) -> dict:
    ref = {m["role"]: m["content"] for m in ex["messages"]}
    should_call = "tool_call" in ref
    r = {}
    if should_call:
        want = json.loads(ref["tool_call"])
        got = turn.tool_call or {}
        r["called"] = turn.tool_call_text is not None
        r["valid_json"] = turn.tool_call is not None
        r["date"] = got.get("date") == want["date"]
        r["city"] = got.get("city") == want["city"]
        r["fields"] = sorted(got.get("fields") or []) == sorted(want["fields"])
        r["call_exact"] = r["date"] and r["city"] and r["fields"]
        result_text = json.dumps(turn.tool_result or {}, ensure_ascii=False)
        times = TIME_RE.findall(turn.answer)
        r["faithful"] = all(t in result_text for t in times)
        r["complete"] = set(TIME_RE.findall(ref["assistant"])) <= set(times)
    else:
        r["no_call"] = turn.tool_call_text is None
    r["answer_exact"] = turn.answer == ref["assistant"]
    r["language"] = is_telugu(turn.answer) == (ex["lang"] == "te")
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft2-small/best.pt")
    ap.add_argument("--data", default="data/sft/val.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    agent = Agent(a.ckpt)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit // 2] + rows[len(rows) // 2:len(rows) // 2 + a.limit // 2]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    failures = []
    for i, ex in enumerate(rows):
        q = next(m["content"] for m in ex["messages"] if m["role"] == "user")
        turn = agent.ask(q, date.fromisoformat(ex["today"]))
        s = score(ex, turn)
        for key in [("all",), ("split", ex["split"]), ("lang", ex["lang"]), ("kind", ex["kind"])]:
            groups[key].append(s)
        if not all(s.values()) and len(failures) < 25:
            ref = {m["role"]: m["content"] for m in ex["messages"]}
            failures.append((ex, q, turn, ref, s))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)

    metrics = ["call_exact", "date", "city", "fields", "valid_json", "faithful", "complete",
               "answer_exact", "language", "no_call"]

    def pct(ss, m):
        vals = [s[m] for s in ss if m in s]
        return f"{100 * sum(vals) / len(vals):.1f}%" if vals else "–"

    lines = ["# Tool-use evaluation", "",
             f"Checkpoint `{a.ckpt}`, {len(rows)} held-out conversations, greedy decoding.", "",
             "| Group | n | Tool call exact | Date | City | Fields | Faithful | Complete | "
             "Answer exact | Language | No call (chit-chat) |",
             "|---|---:|" + "---:|" * 9]
    order = [("all",), ("split", "seen"), ("split", "unseen"), ("lang", "te"), ("lang", "tl"),
             ("lang", "en")] + sorted(k for k in groups if k[0] == "kind")
    for key in order:
        ss = groups.get(key)
        if not ss:
            continue
        name = " ".join(key[1:]) if len(key) > 1 else "**all**"
        cells = [pct(ss, m) for m in ["call_exact", "date", "city", "fields", "faithful",
                                      "complete", "answer_exact", "language", "no_call"]]
        lines.append(f"| {name} | {len(ss)} | " + " | ".join(cells) + " |")
    lines += ["", "## Failures (first 25)", ""]
    for ex, q, turn, ref, s in failures:
        bad = ", ".join(k for k, v in s.items() if not v)
        lines += [f"**{ex['lang']}/{ex['kind']}/{ex['split']}**: failed {bad}",
                  f"- Q: `{q}`",
                  f"- expected call: `{ref.get('tool_call', '(none)')}`",
                  f"- model call: `{turn.tool_call_text}`",
                  f"- expected: {ref['assistant']!r}",
                  f"- model: {turn.answer!r}", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:len(order) + 6]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
