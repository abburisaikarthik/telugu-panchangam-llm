"""Package the hand-written questions as a public benchmark: release/hf/telugu-panchangam-benchmark/

    python -m telugu_llm.eval.export_benchmark

Writes, without uploading:

    questions.jsonl   the 145 questions, what each should get, and the
                      engine's true result for every expected tool call
    tool.json         the tool: its fields, cities and date formats
    score.py          the scorer (benchmark_score.py), standard library only
    results/*.jsonl   the saved Stage 5 answers of the project's models,
                      in the prediction format score.py reads
    README.md         the dataset card, with the results table filled in

Before anything is written, score.py must give every saved answer of every
model exactly the same scores as the project's own scoring (run.py).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from telugu_llm.agent import tool
from telugu_llm.agent.chat_format import dumps, system_prompt

from . import benchmark_score as bench
from .questions import TODAY
from .run import OUT as ANSWERS, handwritten_items, score_item
from .scoring import facts, reference

OUT = Path("release/hf/telugu-panchangam-benchmark")
CARD = Path(__file__).parent / "benchmark_card.md"

# name in the table, answers file, link, note
MODELS = [
    ("Gemma 4 E2B + tool (5.1B, fine-tuned)", "answers-Gemma-4-E2B-tool-round-3.jsonl",
     "https://huggingface.co/saikarthikabburi/telugu-panchangam-gemma4-e2b", "gemma-4-e2b"),
    ("Telugu Panchangam 125M + tool", "answers-base-tool-round-3.jsonl",
     "https://huggingface.co/saikarthikabburi/telugu-panchangam-125m", "telugu-panchangam-125m"),
    ("Telugu Panchangam 44M + tool", "answers-small-tool-round-3.jsonl",
     "https://huggingface.co/saikarthikabburi/telugu-panchangam-44m", "telugu-panchangam-44m"),
    ("44M fine-tuned without the tool (baseline)", "answers-small-no-tool.jsonl", None,
     "baseline-44m-no-tool"),
]
KIND = {"NO_CALL": "no_call", "DECLINE": "decline"}


class _Turn:
    """What score_item reads from a chat turn, rebuilt from a saved answer."""
    def __init__(self, row: dict) -> None:
        self.tool_call_text = row["tool_call"]
        self.answer = row["answer"]
        self.tool_result = None
        try:
            self.tool_call = json.loads(row["tool_call"]) if row["tool_call"] is not None else None
        except ValueError:
            self.tool_call = None


def questions() -> list[dict]:
    out = []
    for it in handwritten_items():
        exp = it["expected"]
        q = {"id": it["id"], "lang": it["lang"], "category": it["category"], "question": it["q"],
             "today": it["today"].isoformat(), "default_city": "hyderabad",
             "system_prompt": system_prompt(it["today"]),
             "expected": KIND.get(exp, "tool_call") if isinstance(exp, str) else "tool_call",
             "expected_call": None, "references": []}
        if q["expected"] == "tool_call":
            q["expected_call"] = {"date": exp["date"], "city": exp["city"], "fields": exp["fields"],
                                  "resolved_date": tool.resolve_date(exp["date"], it["today"]).isoformat()}
            for alt in exp["fields"]:
                call = {"date": exp["date"], "city": exp["city"], "fields": alt}
                res, ref = reference(call, it["today"], it["lang"])
                q["references"].append({
                    "fields": alt, "tool_result": dumps(res), "reference_answer": ref,
                    "must_mention": [sorted(s) for s in facts(res, ref, alt)]})
        out.append(q)
    return out


def tool_spec() -> dict:
    from panchangam import CITIES
    return {
        "name": "panchangam",
        "description": "Telugu Panchangam for one day and one city, computed with Swiss Ephemeris "
                       "(Lahiri ayanamsa, amanta months). Returns display-ready values to copy into the answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description":
                         "today, tomorrow, day_after_tomorrow, yesterday; +3 / -7 (days from today); "
                         "next_sunday, this_saturday, last_friday; 12-25 (month-day, nearest occurrence "
                         "from 30 days ago to 11 months ahead); 2027-01-14"},
                "city": {"type": "string", "enum": list(CITIES)},
                "fields": {"type": "array", "items": {"type": "string", "enum": tool.FIELDS}},
            },
            "required": ["date", "city", "fields"],
        },
        "engine": "https://github.com/abburisaikarthik/telugu-panchangam-llm (pip install, then telugu_llm.agent.tool.run(call, today))",
    }


def predictions(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return [{"id": r["id"], "tool_call": r["tool_call"], "answer": r["answer"]}
            for r in rows if r["set"] == "handwritten"]


def check(qs: list[dict]) -> dict[str, dict]:
    """Score every model with score.py and with run.py; they must agree."""
    items = {it["id"]: it for it in handwritten_items()}
    byid = {q["id"]: q for q in qs}
    summaries = {}
    for name, fname, _, _ in MODELS:
        preds = predictions(ANSWERS / fname)
        for p in preds:
            it = items[p["id"]]
            ours = score_item(_Turn(p), it["lang"], it["expected"], it["today"])
            ours = {k: v for k, v in ours.items() if k not in ("called", "faithful")}
            theirs = bench.score(byid[p["id"]], p)
            if ours != theirs:
                raise SystemExit(f"{name} {p['id']}: run.py {ours} != score.py {theirs}")
        summaries[name] = bench.summary(qs, {p["id"]: p for p in preds})
    return summaries


def table(summaries: dict[str, dict]) -> str:
    cell = lambda v: f"{v['pct']:.0f}%"
    L = ["| Model | All handled (145) | Correct answer (119) | Right tool call (119) | Declined (16) | No tool for small talk (10) | Right language |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for name, _, link, _ in MODELS:
        s = summaries[name]
        label = f"[{name}]({link})" if link else name
        L.append(f"| {label} | **{s['handled']['right']}** ({cell(s['handled'])}) | {cell(s['correct'])} | "
                 f"{cell(s['call_exact'])} | {cell(s['declined'])} | {cell(s['no_call'])} | {cell(s['language'])} |")
    return "\n".join(L)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    qs = questions()
    summaries = check(qs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    with open(OUT / "questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    (OUT / "tool.json").write_text(json.dumps(tool_spec(), ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8", newline="\n")
    shutil.copy(Path(bench.__file__), OUT / "score.py")
    for _, fname, _, slug in MODELS:
        with open(OUT / "results" / f"{slug}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for p in predictions(ANSWERS / fname):
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    counts = {}
    for q in qs:
        counts[q["category"]] = counts.get(q["category"], 0) + 1
    card = CARD.read_text(encoding="utf-8").replace("{results_table}", table(summaries))
    (OUT / "README.md").write_text(card, encoding="utf-8", newline="\n")
    print(table(summaries))
    print(counts)
    print(f"score.py agrees with run.py on every answer of {len(MODELS)} models; {OUT} is ready to upload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
