"""Stage 5: evaluate and compare models.

    python -m telugu_llm.eval.run                 # everything -> artifacts/eval/
    python -m telugu_llm.eval.run --only answers  # just the question sets
    python -m telugu_llm.eval.run --only fluency  # just the Telugu-text check
    python -m telugu_llm.eval.run --models "round 2"   # one model, merged into saved results

Three parts:
  answers  every model answers the hand-written questions (questions.py)
           and 300 Stage 4 validation conversations; scored by scoring.py
  fluency  loss on held-out pretraining text (Telugu, English, Tenglish),
           before and after fine-tuning: did learning the tool make the
           model worse at language?
  speed    time per answer on the GPU and on the CPU
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import torch

from telugu_llm.agent.chat import Agent

from .questions import DECLINE, NO_CALL, QUESTIONS, TODAY, parse_expected
from .scoring import (TIME_RE, declined, faithful, language_ok, score_answer, score_call)

OUT = Path("artifacts/eval")
MODELS = {  # name: (checkpoint, has the tool); the first is the main model
    "Gemma 4 E2B + tool, round 3": ("checkpoints/gemma-e2b-sft3/best", True),   # a LoRA adapter folder
    "base + tool, round 3": ("checkpoints/sft3-base/best.pt", True),            # the 125M model (Stage 7)
    "small + tool, round 3": ("checkpoints/sft3-small/best.pt", True),
    "small + tool, round 2": ("checkpoints/sft2-small/best.pt", True),
    "small + tool": ("checkpoints/sft-small/best.pt", True),
    "tiny + tool": ("checkpoints/sft-tiny/best.pt", True),
    "small, no tool": ("checkpoints/notool-small/best.pt", False),
}
VAL_PER_SPLIT = 150


# ---------------------------------------------------------------- answers

def score_item(turn, lang: str, expected, today: date) -> dict:
    """expected: a parsed call, NO_CALL or DECLINE."""
    r = {}
    if expected == NO_CALL:
        r["no_call"] = turn.tool_call_text is None and not TIME_RE.search(turn.answer)
    elif expected == DECLINE:
        r["declined"] = declined(turn.answer)
    else:
        r.update(score_call(turn, expected, today))
        r.update(score_answer(turn, expected, today, lang))
        f = faithful(turn)
        if f is not None:
            r["faithful"] = f
    lo = language_ok(lang, turn.answer)
    if lo is not None:
        r["language"] = lo
    return r


def handwritten_items():
    for i, (lang, cat, q, exp) in enumerate(QUESTIONS):
        yield {"id": f"hw{i:03d}", "set": "handwritten", "lang": lang, "category": cat, "q": q,
               "today": TODAY, "expected": exp if exp in (NO_CALL, DECLINE) else parse_expected(exp)}


def val_items(path="data/sft/val.jsonl"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    seen = [r for r in rows if r["split"] == "seen"][:VAL_PER_SPLIT]
    unseen = [r for r in rows if r["split"] == "unseen"][:VAL_PER_SPLIT]
    for i, ex in enumerate(seen + unseen):
        m = {x["role"]: x["content"] for x in ex["messages"]}
        if ex["kind"] == "chat":
            exp = NO_CALL
        elif ex["kind"] == "unknown_city":
            exp = DECLINE
        else:
            c = json.loads(m["tool_call"])
            exp = {"date": c["date"], "city": c["city"], "fields": [c["fields"]]}
        yield {"id": f"val{i:03d}", "set": f"val {ex['split']}", "lang": ex["lang"],
               "category": ex["kind"], "q": m["user"], "today": date.fromisoformat(ex["today"]),
               "expected": exp}


def run_answers(models: dict) -> dict:
    items = list(handwritten_items()) + list(val_items())
    results = {}
    for name, (ckpt, _) in models.items():
        if not Path(ckpt).exists():
            print(f"skip {name}: {ckpt} missing")
            continue
        if Path(ckpt).is_dir():              # a LoRA adapter on Gemma 4 E2B
            from telugu_llm.agent.gemma import GemmaAgent
            agent = GemmaAgent(ckpt)
        else:
            agent = Agent(ckpt)
        rows = []
        for n, it in enumerate(items, 1):
            turn = agent.ask(it["q"], it["today"])
            s = score_item(turn, it["lang"], it["expected"], it["today"])
            rows.append({k: v for k, v in it.items() if k not in ("today", "expected")} | {
                "expected": it["expected"], "tool_call": turn.tool_call_text, "answer": turn.answer,
                "seconds": round(turn.seconds, 3), "generated": turn.generated, "scores": s})
            if n % 100 == 0:
                print(f"  {name}: {n}/{len(items)}", flush=True)
        results[name] = rows
        slug = name.replace(" + ", "-").replace(", ", "-").replace(" ", "-")
        with open(OUT / f"answers-{slug}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        del agent
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------- fluency

@torch.no_grad()
def run_fluency(ckpts: dict[str, str], batches: int = 25, B: int = 8) -> dict:
    from telugu_llm.model import ModelConfig, Transformer
    from telugu_llm.pretrain.data import MIXES, TokenMix
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for name, path in ckpts.items():
        if not Path(path).exists():
            continue
        ck = torch.load(path, map_location=device)
        mc = ModelConfig(**ck["model_config"])
        model = Transformer(mc).to(device).eval()
        model.load_state_dict(ck["model"])
        val = TokenMix("val", MIXES["small"], seed=12345)   # same windows for every model
        res = {}
        for src in val.names:
            losses = []
            for _ in range(batches):
                x, y = val.batch(B, mc.max_seq_len, device, source=src)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    losses.append(model(x, y)[1].item())
            res[src] = sum(losses) / len(losses)
        out[name] = res
        print(f"  fluency {name}: {res}", flush=True)
        del model
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- speed

def _stats(secs: list[float], toks: int) -> dict:
    return {"median_s": statistics.median(secs), "p90_s": sorted(secs)[int(0.9 * len(secs))],
            "tok_per_s": toks / sum(secs)}


def run_speed(ckpt: str, gpu_rows: list[dict] | None, n: int = 20) -> dict:
    """The same n questions (the first paraphrase questions) on both devices."""
    qs = [x[2] for x in QUESTIONS if x[1] == "paraphrase"][:n]
    out = {}
    if gpu_rows:
        rows = [r for r in gpu_rows if r["set"] == "handwritten" and r["q"] in qs]
        out["gpu"] = _stats([r["seconds"] for r in rows], sum(r["generated"] for r in rows))
    agent = Agent(ckpt, device="cpu")
    agent.ask(qs[0], TODAY)                                     # warm-up
    turns = [agent.ask(q, TODAY) for q in qs]
    out["cpu"] = _stats([t.seconds for t in turns], sum(t.generated for t in turns))
    print(f"  speed: {out}", flush=True)
    return out


# ---------------------------------------------------------------- report

def pct(rows, key, cond=lambda r: True):
    vals = [r["scores"][key] for r in rows if cond(r) and key in r["scores"]]
    return (f"{100 * sum(vals) / len(vals):.0f}%", len(vals)) if vals else ("–", 0)


def report(results: dict, fluency: dict, speed: dict) -> str:
    order = lambda d: {k: d[k] for k in list(MODELS) + ["base (pretrained)", "small (pretrained)"] if k in d}
    results, fluency = order(results), order(fluency)
    L = ["# Stage 5 evaluation", "",
         f"Hand-written questions asked on {TODAY:%a %d %b %Y}; "
         f"{2 * VAL_PER_SPLIT} Stage 4 validation conversations. Greedy decoding.", ""]

    if results:
        names = list(results)
        hw = {n: [r for r in results[n] if r["set"] == "handwritten"] for n in names}
        L += ["## Overview", "",
              "**Correct**: the final answer has every true time and name, and no invented time. "
              "**Right call**: date, city and fields all right. "
              "**Declined**: says it cannot answer (unknown city, unsupported question).", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        rows_spec = [
            ("Hand-written: correct answer", lambda n: pct(hw[n], "correct")),
            ("Hand-written: right tool call", lambda n: pct(hw[n], "call_exact")),
            ("Hand-written: declined when it should", lambda n: pct(hw[n], "declined")),
            ("Hand-written: no tool for chit-chat", lambda n: pct(hw[n], "no_call")),
            ("Hand-written: right language", lambda n: pct(hw[n], "language")),
            ("Validation, seen phrasings: correct", lambda n: pct(results[n], "correct", lambda r: r["set"] == "val seen")),
            ("Validation, unseen phrasings: correct", lambda n: pct(results[n], "correct", lambda r: r["set"] == "val unseen")),
        ]
        for label, fn in rows_spec:
            L.append(f"| {label} | " + " | ".join(fn(n)[0] for n in names) + " |")

        cats = list(dict.fromkeys(r["category"] for r in hw[names[0]]))
        L += ["", "## Hand-written questions by category", ""]
        for metric, title in [("correct", "Correct answer"), ("call_exact", "Right tool call")]:
            L += [f"**{title}**", "", "| Category | n | " + " | ".join(names) + " |",
                  "|---|---:|" + "---:|" * len(names)]
            for c in cats:
                cells = [pct(hw[n], metric, lambda r, c=c: r["category"] == c) for n in names]
                if cells[0][1]:
                    L.append(f"| {c} | {cells[0][1]} | " + " | ".join(x[0] for x in cells) + " |")
            L.append("")
        L += ["**By language** (correct answer, hand-written questions with a tool answer)", "",
              "| Language | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for lang in ["te", "tl", "en", "mix"]:
            L.append(f"| {lang} | " + " | ".join(
                pct(hw[n], "correct", lambda r, lang=lang: r["lang"] == lang)[0] for n in names) + " |")

    if fluency:
        srcs = list(next(iter(fluency.values())))
        fn = list(fluency)
        L += ["", "## Language ability after fine-tuning", "",
              "Loss on held-out pretraining text (lower is better), same windows for every model.", "",
              "| Text | " + " | ".join(fn) + " |", "|---|" + "---:|" * len(fn)]
        for s in srcs:
            L.append(f"| {s} | " + " | ".join(f"{fluency[m][s]:.3f}" for m in fn) + " |")

    if speed:
        L += ["", "## Speed (small + tool; every 44M model is the same size)", "", "The same 20 questions on each device, batch size 1, KV cache.", "",
              "| | Median per answer | 90th percentile | Tokens/s |",
              "|---|---:|---:|---:|"]
        for k, v in speed.items():
            L.append(f"| {k.upper()} | {v['median_s']:.2f} s | {v['p90_s']:.2f} s | {v['tok_per_s']:.0f} |")

    if results:
        main = next(iter(results))
        L += ["", f"## Every hand-written question ({main})", "",
              "| | Lang | Category | Question | Tool call | Answer |", "|---|---|---|---|---|---|"]
        for r in [r for r in results[main] if r["set"] == "handwritten"]:
            s = r["scores"]
            ok = s.get("correct", s.get("declined", s.get("no_call")))
            esc = lambda t: (t or "").replace("|", "\\|").replace("\n", " ⏎ ")
            ans = esc(r["answer"])
            ans = ans if len(ans) < 160 else ans[:157] + "…"
            L.append(f"| {'✓' if ok else '✗'} | {r['lang']} | {r['category']} | {esc(r['q'])} | "
                     f"`{esc(r['tool_call']) or '-'}` | {ans} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["answers", "fluency", "speed", "report"],
                    help="run one part; 'report' only rewrites report.md from saved results")
    ap.add_argument("--models", nargs="*", help="only models whose name contains one of these")
    a = ap.parse_args(argv)
    models = {n: v for n, v in MODELS.items()
              if not a.models or any(m in n for m in a.models)}
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "results.json"
    saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}

    if a.only in (None, "answers"):
        saved.setdefault("answers", {}).update(run_answers(models))
    if a.only in (None, "fluency"):
        ckpts = {n: c for n, (c, _) in models.items()       # our models only: same tokenizer, comparable losses
                 if not n.startswith("tiny") and not Path(c).is_dir()}
        if not a.models:
            ckpts["base (pretrained)"] = "checkpoints/base/best.pt"
            ckpts["small (pretrained)"] = "checkpoints/small/best.pt"
        saved.setdefault("fluency", {}).update(run_fluency(ckpts))
    if a.only in (None, "speed") and not a.models:
        saved["speed"] = run_speed(MODELS["small + tool"][0],
                                   (saved.get("answers") or {}).get("small + tool"))
    cache.write_text(json.dumps(saved, ensure_ascii=False, default=str), encoding="utf-8")
    md = report(saved.get("answers", {}), saved.get("fluency", {}), saved.get("speed", {}))
    (OUT / "report.md").write_text(md, encoding="utf-8")
    print(md[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
