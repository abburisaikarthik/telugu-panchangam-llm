"""Scoring one answer. Shared by the hand-written set and the Stage 4
validation set, and usable for a model with or without the tool.

The central check is **correct**: compared with the engine's true values,
the answer must
  * contain every time and name a reference answer would give, and
  * contain no time that is not in the true result (nothing invented).
This judges the final answer only, so a model that never calls the tool is
scored on exactly the same terms.
"""

from __future__ import annotations

import json
import re
from datetime import date

from telugu_llm.agent import tool
from telugu_llm.agent.chat_format import dumps
from telugu_llm.agent.dataset import Answers

TIME_RE = re.compile(r"\d\d:\d\d [AP]M(?: \(\d\d \w{3}\))?")
DECLINE_MARKERS = ["sorry", "క్షమించండి", "only answer", "matrame", "మాత్రమే",
                   "naa daggara", "నా దగ్గర", "don't have", "cannot"]


def is_telugu(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum("\u0c00" <= c <= "\u0c7f" for c in letters) / len(letters) > 0.3


def language_ok(lang: str, answer: str) -> bool | None:
    if lang == "mix":
        return None
    has_te = any("\u0c00" <= c <= "\u0c7f" for c in answer)
    return is_telugu(answer) if lang == "te" else not has_te


def declined(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in DECLINE_MARKERS) and not TIME_RE.search(answer)


def same_date(a, b, today: date) -> bool:
    try:
        return tool.resolve_date(str(a), today) == tool.resolve_date(str(b), today)
    except (ValueError, TypeError):
        return False


def reference(call: dict, today: date, lang: str) -> tuple[dict, str]:
    """The true tool result and the answer the generator would write."""
    res = tool.run(call, today)
    A = Answers(lang if lang in ("te", "en", "tl") else "en", res, None)
    return res, "\n".join(A.field(f, None) for f in call["fields"])


def facts(res: dict, ref_answer: str, fields: list[str]) -> list[set[str]]:
    """What a correct answer must mention; each set means 'any one of these'."""
    out = [{t} for t in TIME_RE.findall(ref_answer)]
    keys = tool.SUMMARY if "summary" in fields else fields
    for k in keys:
        v = res.get(k)
        if k == "vara":
            out.append({res["day"], res["day_te"]})
        elif isinstance(v, dict) and "en" in v:
            out.append({v["en"], v["te"]})
        elif isinstance(v, list) and v and isinstance(v[0], dict) and "until" in v[0]:
            out.append({v[0]["en"], v[0]["te"]})
    return out


def answer_correct(answer: str, res: dict, ref_answer: str, fields: list[str]) -> bool:
    need = facts(res, ref_answer, fields)
    has_all = all(any(x in answer for x in s) for s in need)
    true_times = dumps(res)
    return has_all and all(t in true_times for t in TIME_RE.findall(answer))


def score_call(turn, want: dict, today: date) -> dict:
    """want: {"date", "city", "fields": [[alternative], ...]}"""
    got = turn.tool_call if isinstance(turn.tool_call, dict) else {}
    r = {"called": turn.tool_call_text is not None}
    r["date"] = same_date(got.get("date"), want["date"], today)
    r["city"] = str(got.get("city", "")).lower() == want["city"]
    gf = got.get("fields")
    r["fields"] = isinstance(gf, list) and any(sorted(gf) == sorted(alt) for alt in want["fields"])
    r["call_exact"] = r["date"] and r["city"] and r["fields"]
    return r


def score_answer(turn, want: dict, today: date, lang: str) -> dict:
    """Correctness of the final answer against the truth for the expected
    call (or the alternative the model chose, if it chose a valid one)."""
    fields = want["fields"][0]
    got = turn.tool_call if isinstance(turn.tool_call, dict) else {}
    for alt in want["fields"]:
        if sorted(got.get("fields") or []) == sorted(alt):
            fields = alt
    call = {"date": want["date"], "city": want["city"], "fields": fields}
    res, ref = reference(call, today, lang)
    return {"correct": answer_correct(turn.answer, res, ref, fields)}


def faithful(turn) -> bool | None:
    """Every time in the answer appears in what the tool returned to the model."""
    if turn.tool_result is None:
        return None
    text = json.dumps(turn.tool_result, ensure_ascii=False)
    return all(t in text for t in TIME_RE.findall(turn.answer))
