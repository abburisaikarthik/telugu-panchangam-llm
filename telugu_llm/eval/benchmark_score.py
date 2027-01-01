"""Score predictions on the Telugu Panchangam benchmark. Python standard library only.

    python score.py predictions.jsonl [questions.jsonl]

predictions.jsonl has one line per question:
    {"id": "hw000", "tool_call": "{\"date\":\"today\",\"city\":\"hyderabad\",\"fields\":[\"rahu_kalam\"]}",
     "answer": "ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో రాహుకాలం 04:23 PM - 05:46 PM."}
tool_call is the call the model made (JSON text or an object), or null if it
made none. answer is the model's final reply to the user.

This is the same scoring as the project's telugu_llm/eval (a copy with no
dependencies; the export checks that both give the same score on every answer):

  tool-call questions   call_exact: date, city and fields all right
                        correct: the answer mentions every true time and name
                        (questions.jsonl "must_mention"), and every time it
                        writes is in the true result ("tool_result")
  decline questions     declined: it says it cannot answer, and gives no time
  small talk            no_call: no tool call and no time in the answer
  all but code-mixed    language: answer in the language of the question
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta

TIME_RE = re.compile(r"\d\d:\d\d [AP]M(?: \(\d\d \w{3}\))?")
DECLINE_MARKERS = ["sorry", "క్షమించండి", "only answer", "matrame", "మాత్రమే",
                   "naa daggara", "నా దగ్గర", "don't have", "cannot"]
RELATIVE = {"today": 0, "tomorrow": 1, "day_after_tomorrow": 2, "yesterday": -1}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def resolve_date(value, today: date) -> date:
    """The tool's date formats: today, +3, next_sunday, 12-25, 2027-01-14 ..."""
    v = str(value).strip().lower()
    if v in RELATIVE:
        return today + timedelta(days=RELATIVE[v])
    if re.fullmatch(r"[+-]\d{1,3}", v):
        return today + timedelta(days=int(v))
    m = re.fullmatch(r"(next|this|last)_([a-z]+)", v)
    if m and m.group(2) in WEEKDAYS:
        ahead = (WEEKDAYS.index(m.group(2)) - today.weekday()) % 7
        if m.group(1) == "this":
            return today + timedelta(days=ahead)
        if m.group(1) == "next":
            return today + timedelta(days=ahead or 7)
        return today - timedelta(days=(7 - ahead) % 7 or 7)
    m = re.fullmatch(r"(\d{1,2})-(\d{1,2})", v)
    if m:
        for y in (today.year - 1, today.year, today.year + 1):
            try:
                d = date(y, int(m.group(1)), int(m.group(2)))
            except ValueError:
                continue
            if today - timedelta(days=30) <= d <= today + timedelta(days=335):
                return d
        raise ValueError(f"no such date near {today}: {value}")
    return date.fromisoformat(v)


def same_date(a, b, today: date) -> bool:
    try:
        return resolve_date(a, today) == resolve_date(b, today)
    except (ValueError, TypeError):
        return False


def is_telugu(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum("\u0c00" <= c <= "\u0c7f" for c in letters) / len(letters) > 0.3


def language_ok(lang: str, answer: str):
    if lang == "mix":
        return None
    has_te = any("\u0c00" <= c <= "\u0c7f" for c in answer)
    return is_telugu(answer) if lang == "te" else not has_te


def declined(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in DECLINE_MARKERS) and not TIME_RE.search(answer)


def parse_call(tool_call) -> dict:
    if isinstance(tool_call, dict):
        return tool_call
    try:
        got = json.loads(tool_call)
    except (TypeError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def score(q: dict, pred: dict) -> dict:
    """The scores for one question, as in the project's run.py."""
    answer = pred.get("answer") or ""
    called = pred.get("tool_call") is not None
    today = date.fromisoformat(q["today"])
    r = {}
    if q["expected"] == "no_call":
        r["no_call"] = not called and not TIME_RE.search(answer)
    elif q["expected"] == "decline":
        r["declined"] = declined(answer)
    else:
        want, refs = q["expected_call"], q["references"]
        got = parse_call(pred.get("tool_call")) if called else {}
        gf = got.get("fields")
        r["date"] = same_date(got.get("date"), want["date"], today)
        r["city"] = str(got.get("city", "")).lower() == want["city"]
        r["fields"] = isinstance(gf, list) and any(sorted(gf) == sorted(x["fields"]) for x in refs)
        r["call_exact"] = r["date"] and r["city"] and r["fields"]
        ref = refs[0]          # judged against the alternative the model asked for, if it is one
        for x in refs:
            try:
                if sorted(gf or []) == sorted(x["fields"]):
                    ref = x
            except TypeError:
                pass
        mentions = all(any(s in answer for s in group) for group in ref["must_mention"])
        invented = any(t not in ref["tool_result"] for t in TIME_RE.findall(answer))
        r["correct"] = mentions and not invented
    lo = language_ok(q["lang"], answer)
    if lo is not None:
        r["language"] = lo
    return r


def handled(s: dict) -> bool:
    return bool(s.get("correct", s.get("declined", s.get("no_call"))))


def summary(questions: list[dict], preds: dict[str, dict]) -> dict:
    scores = [score(q, preds.get(q["id"], {})) for q in questions]
    n = sum(handled(s) for s in scores)
    out = {"handled": {"right": n, "of": len(scores), "pct": round(100 * n / len(scores), 1)}}
    for key in ["correct", "call_exact", "declined", "no_call", "language"]:
        vals = [s[key] for s in scores if key in s]
        out[key] = {"right": sum(vals), "of": len(vals), "pct": round(100 * sum(vals) / len(vals), 1)}
    return out


def main(argv: list[str]) -> int:
    if not argv or len(argv) > 2:
        print(__doc__)
        return 2
    qpath = argv[1] if len(argv) > 1 else "questions.jsonl"
    questions = [json.loads(line) for line in open(qpath, encoding="utf-8")]
    preds = {p["id"]: p for p in map(json.loads, open(argv[0], encoding="utf-8"))}
    missing = [q["id"] for q in questions if q["id"] not in preds]
    if missing:
        print(f"warning: no prediction for {len(missing)} questions (scored as empty answers)")
    labels = {"handled": "All questions handled right", "correct": "Correct answer",
              "call_exact": "Right tool call", "declined": "Declined when it should",
              "no_call": "No tool for small talk", "language": "Right language"}
    for key, v in summary(questions, preds).items():
        print(f"{labels[key]:28s} {v['right']:>4} / {v['of']:<4} {v['pct']:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1:]))
