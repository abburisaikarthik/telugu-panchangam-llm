"""Stage 5: the hand-written test set is well-formed and the scorer is fair."""

from types import SimpleNamespace

import pytest

from panchangam import CITIES
from telugu_llm.agent import tool
from telugu_llm.agent.chat_format import dumps
from telugu_llm.eval.questions import DECLINE, NO_CALL, QUESTIONS, TODAY, parse_expected
from telugu_llm.eval.run import score_item
from telugu_llm.eval.scoring import declined, reference

SUPPORTED = [q for q in QUESTIONS if q[3] not in (NO_CALL, DECLINE)]


def turn(call=None, answer="", result=None):
    return SimpleNamespace(tool_call=call, tool_call_text=dumps(call) if call else None,
                           tool_result=result, answer=answer)


def perfect(lang, exp):
    want = parse_expected(exp)
    call = {"date": want["date"], "city": want["city"], "fields": want["fields"][0]}
    res, ref = reference(call, TODAY, lang)
    return want, call, res, ref


def test_question_set_shape():
    assert len(QUESTIONS) >= 140
    assert len({q[2] for q in QUESTIONS}) == len(QUESTIONS), "duplicate question"
    for lang, cat, q, exp in QUESTIONS:
        assert lang in ("te", "tl", "en", "mix")
        if exp in (NO_CALL, DECLINE):
            continue
        want = parse_expected(exp)
        assert want["city"] in CITIES, q
        tool.resolve_date(want["date"], TODAY)
        for alt in want["fields"]:
            assert set(alt) <= set(tool.FIELDS), q


@pytest.mark.parametrize("lang, cat, q, exp", SUPPORTED, ids=[f"{i}" for i in range(len(SUPPORTED))])
def test_reference_answer_scores_perfectly(lang, cat, q, exp):
    want, call, res, ref = perfect(lang, exp)
    s = score_item(turn(call, ref, res), lang, want, TODAY)
    assert s["call_exact"] and s["correct"] and s["faithful"], (q, ref, s)
    assert s.get("language", True), (q, ref)


def test_relative_and_absolute_dates_are_the_same_call():
    want = parse_expected("tomorrow hyderabad rahu_kalam")
    call = {"date": "2026-12-21", "city": "hyderabad", "fields": ["rahu_kalam"]}
    _, _, res, ref = perfect("en", "tomorrow hyderabad rahu_kalam")
    assert score_item(turn(call, ref, res), "en", want, TODAY)["call_exact"]


def test_one_wrong_digit_is_not_correct():
    want, call, res, ref = perfect("en", "tomorrow hyderabad rahu_kalam")
    t = ref.split(" - ")[0][-8:]                   # e.g. "08:04 AM"
    wrong = ref.replace(t, t[:4] + str((int(t[4]) + 1) % 10) + t[5:])
    assert wrong != ref
    s = score_item(turn(call, wrong, res), "en", want, TODAY)
    assert not s["correct"] and not s["faithful"]


def test_missing_item_is_not_correct():
    want, call, res, ref = perfect("en", "today hyderabad yoga+karana")
    s = score_item(turn(call, ref.split("\n")[0], res), "en", want, TODAY)
    assert not s["correct"]


def test_answer_without_tool_is_scored_on_the_same_terms():
    want, call, res, ref = perfect("tl", "today hyderabad tithi")
    s = score_item(turn(None, ref), "tl", want, TODAY)
    assert s["correct"] and not s["called"] and "faithful" not in s


def test_decline_and_chat():
    assert declined("Sorry, I can only answer Panchangam questions.")
    assert declined("క్షమించండి, ముంబై కోసం నా దగ్గర పంచాంగం లేదు.")
    assert not declined("Rahu Kalam is 08:04 AM - 09:28 AM. Sorry for the delay")
    assert score_item(turn(None, "Hello!"), "en", NO_CALL, TODAY)["no_call"]
    assert not score_item(turn({"date": "today"}, "x"), "en", NO_CALL, TODAY)["no_call"]
