"""Round 3 fine-tuning data: right shape, right tool calls, and no Stage 5
test question (or the test's own festivals and towns) taught."""

import json
import random
import re

import pytest

from telugu_llm.agent import round3 as r3
from telugu_llm.data.romanize import Romanizer
from telugu_llm.eval.questions import QUESTIONS


@pytest.fixture(scope="module")
def examples():
    rng, rom = random.Random(11), Romanizer(seed=11)
    return [r3.make_example(rng, "seen", rom) for _ in range(1200)]


def roles(ex):
    return [m["role"] for m in ex["messages"]]


def test_every_kind_is_made(examples):
    assert {ex["round3"] for ex in examples} == {k for k, _ in r3.KINDS3}


def test_declines_and_chat_never_call_the_tool(examples):
    for ex in examples:
        if ex["round3"] in ("decline", "chat"):
            assert roles(ex) == ["system", "user", "assistant"]


def test_tool_conversations_are_complete(examples):
    for ex in examples:
        if "tool_call" in roles(ex):
            assert roles(ex) == ["system", "user", "tool_call", "tool_result", "assistant"]
            result = json.loads(ex["messages"][3]["content"])
            # only unknown towns get an error from the tool
            assert ("error" in result) == (ex["kind"] == "unknown_city"), ex


def test_context_questions_keep_their_number_out_of_the_date(examples):
    for ex in examples:
        if ex["round3"] == "context":
            call = json.loads(ex["messages"][2]["content"])
            user = ex["messages"][1]["content"]
            for n in re.findall(r"\b(\d+) (?:gantalaki|గంటలకు|mandi|మంది|km|కిలోమీటర్లు)", user):
                assert call["date"] not in (n, f"+{n}")


def test_city_clause_moves_the_city(examples):
    moved = [ex for ex in examples if ex["round3"] == "context"
             and re.search(r"\b(there|akkada)\b|అక్కడ", ex["messages"][1]["content"])]
    assert moved
    for ex in moved:
        assert json.loads(ex["messages"][2]["content"])["city"] != "hyderabad"


def test_typos_change_one_word():
    rng = random.Random(0)
    for word in ["rahukalam", "tomorrow", "యమగండం", "రాహుకాలం"]:
        t = r3.typo(word, rng)
        assert abs(len(t) - len(word)) <= 2


def test_test_set_terms_are_not_taught():
    parts = json.dumps([r3.FESTIVALS, r3.NEXT_DAY, r3.RANGES["tl"], r3.ACTIVITIES, r3.MORE_UNKNOWN,
                        r3.TOPICS, r3.BYE], ensure_ascii=False).lower()
    for term in ["ugadi", "ఉగాది", "diwali", "దీపావళి", "ఏకాదశి", "ekadashi", "ekadasi", "amavasya", "ongole", "ఒంగోలు",
                 "nalgonda", "నల్గొండ", "new york", "sydney", "సిడ్నీ", "buy gold", "next month"]:
        assert term not in parts, term


def test_no_test_question_survives_the_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(r3, "OUT_DIR", tmp_path)
    r3.build(n_train=1000, n_val=500, workers=1)
    norm = lambda q: re.sub(r"[\s?.!,]+", " ", q.lower()).strip()
    test_qs = {norm(q[2]) for q in QUESTIONS}
    for name in ("train", "val"):
        for line in open(tmp_path / f"{name}.jsonl", encoding="utf-8"):
            assert norm(r3.user_text(json.loads(line))) not in test_qs
