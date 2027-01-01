"""The published benchmark: its standalone scorer agrees with the project's scoring."""

from telugu_llm.eval import benchmark_score as bench
from telugu_llm.eval.export_benchmark import MODELS, check, questions


def test_questions_complete():
    qs = questions()
    assert len(qs) == 145 and len({q["id"] for q in qs}) == 145
    for q in qs:
        if q["expected"] == "tool_call":
            assert len(q["references"]) == len(q["expected_call"]["fields"])
            assert all(r["must_mention"] and r["tool_result"] for r in q["references"])
        else:
            assert q["expected_call"] is None and not q["references"]


def test_scorer_matches_run_py_on_saved_answers():
    summaries = check(questions())          # raises on any disagreement
    assert set(summaries) == {m[0] for m in MODELS}


def test_dates_in_any_form():
    q = next(q for q in questions() if q["expected_call"] and q["expected_call"]["date"] == "tomorrow")
    call = {"city": q["expected_call"]["city"], "fields": q["expected_call"]["fields"][0]}
    for d in ["tomorrow", "+1", q["expected_call"]["resolved_date"]]:
        assert bench.score(q, {"tool_call": call | {"date": d}, "answer": ""})["call_exact"]
    assert not bench.score(q, {"tool_call": call | {"date": "today"}, "answer": ""})["call_exact"]
