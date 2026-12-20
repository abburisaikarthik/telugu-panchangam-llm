"""Stage 4: the tool, the chat format, the data generator and SFT batching."""

import json
import random
import re
from datetime import date

import pytest

from telugu_llm.agent import tool
from telugu_llm.agent.chat_format import ChatTokenizer, dumps
from telugu_llm.agent.dataset import Q, make_example, pick_template, te_lo
from telugu_llm.data.romanize import Romanizer
from telugu_llm.tokenizer.spec import load_tokenizer

TODAY = date(2026, 12, 20)
TIME_RE = re.compile(r"\d\d:\d\d [AP]M(?: \(\d\d \w{3}\))?")


# --- tool --------------------------------------------------------------------

@pytest.mark.parametrize("word, expected", [("today", "2026-12-20"), ("tomorrow", "2026-12-21"),
                                            ("day_after_tomorrow", "2026-12-22"),
                                            ("yesterday", "2026-12-19"), ("2027-01-14", "2027-01-14")])
def test_tool_resolves_dates(word, expected):
    r = tool.run({"date": word, "city": "hyderabad", "fields": ["rahu_kalam"]}, TODAY)
    assert r["date"] == expected


def test_tool_returns_only_requested_fields():
    r = tool.run({"date": "today", "city": "vijayawada", "fields": ["rahu_kalam", "tithi"]}, TODAY)
    assert set(r) == {"date", "date_text", "day", "day_te", "city", "city_te", "rahu_kalam", "tithi"}
    assert r["city"] == "Vijayawada" and r["day"] == "Sunday"
    assert re.fullmatch(r"\d\d:\d\d [AP]M - \d\d:\d\d [AP]M", r["rahu_kalam"][0])
    assert r["tithi"][0]["en"] and r["tithi"][0]["te"] and r["tithi"][0]["until"]


def test_tool_summary_expands():
    r = tool.run({"date": "today", "city": "hyderabad", "fields": ["summary"]}, TODAY)
    assert all(f in r for f in tool.SUMMARY)


@pytest.mark.parametrize("call, error", [
    ({"date": "today", "city": "mumbai", "fields": ["rahu_kalam"]}, "unknown_city"),
    ({"date": "someday", "city": "hyderabad", "fields": ["rahu_kalam"]}, "bad_date"),
    ({"date": "today", "city": "hyderabad", "fields": ["horoscope"]}, "unknown_field"),
])
def test_tool_errors_are_returned_not_raised(call, error):
    assert tool.run(call, TODAY)["error"] == error


def test_no_abhijit_on_wednesday():
    r = tool.run({"date": "2026-12-23", "city": "hyderabad", "fields": ["abhijit_muhurtham"]}, TODAY)
    assert r["day"] == "Wednesday" and r["abhijit_muhurtham"] == []


# --- chat format ---------------------------------------------------------------

@pytest.fixture(scope="module")
def ct():
    return ChatTokenizer(load_tokenizer("artifacts/tokenizer/telugu-bpe-16k.json"))


def test_loss_mask_covers_only_what_the_model_writes(ct):
    msgs = [{"role": "system", "content": "today: 2026-12-20 (Sunday). default city: hyderabad"},
            {"role": "user", "content": "repu rahukalam eppudu?"},
            {"role": "tool_call", "content": '{"date":"tomorrow"}'},
            {"role": "tool_result", "content": '{"rahu_kalam":["08:04 AM - 09:28 AM"]}'},
            {"role": "assistant", "content": "repu rahukalam 08:04 AM - 09:28 AM."}]
    ids, mask = ct.encode(msgs)
    trained = ct.tok.decode([i for i, m in zip(ids, mask) if m], skip_special_tokens=False)
    assert trained == ('<|tool_call|>{"date":"tomorrow"}<|end|>'
                       "repu rahukalam 08:04 AM - 09:28 AM.<|end|>")
    assert ids[0] == ct.id["bos"]


def test_generation_prompt_ends_with_assistant(ct):
    ids, _ = ct.encode([{"role": "user", "content": "hi"}], add_generation_prompt=True)
    assert ids[-1] == ct.id["assistant"]


# --- generator -----------------------------------------------------------------

def test_te_locative():
    assert te_lo("హైదరాబాద్") == "హైదరాబాద్\u200cలో"
    assert te_lo("విజయవాడ") == "విజయవాడలో"


def test_unseen_templates_are_never_used_for_training():
    rng = random.Random(0)
    for lang in Q:
        for kind, ts in Q[lang].items():
            held = {t for i, t in enumerate(ts) if i % 5 == 4}
            for _ in range(30):
                assert pick_template(rng, lang, kind, "seen") not in held


@pytest.fixture(scope="module")
def examples():
    rng, rom = random.Random(1), Romanizer(seed=1)
    return [make_example(rng, "seen", rom) for _ in range(300)]


def test_answers_only_contain_times_from_the_tool_result(examples):
    for ex in examples:
        m = {x["role"]: x["content"] for x in ex["messages"]}
        if "tool_result" in m:
            for t in TIME_RE.findall(m["assistant"]):
                assert t in m["tool_result"], (t, m["assistant"])


def test_tool_call_reproduces_tool_result(examples):
    for ex in examples:
        m = {x["role"]: x["content"] for x in ex["messages"]}
        if "tool_call" in m:
            again = tool.run(json.loads(m["tool_call"]), date.fromisoformat(ex["today"]))
            assert dumps(again) == m["tool_result"]


def test_answer_language_matches(examples):
    for ex in examples:
        m = {x["role"]: x["content"] for x in ex["messages"]}
        has_te = any("\u0c00" <= c <= "\u0c7f" for c in m["assistant"])
        if ex["lang"] == "te":
            assert has_te
        else:
            assert not has_te, m["assistant"]


# --- SFT batching ----------------------------------------------------------------

def test_collate_ignores_untrained_positions():
    torch = pytest.importorskip("torch")
    from telugu_llm.agent.finetune import collate
    batch = [{"ids": [1, 5, 6, 7, 2], "mask": [0, 0, 1, 1, 1]}, {"ids": [1, 8, 2], "mask": [0, 1, 1]}]
    x, y = collate(batch, pad_id=0, device="cpu")
    assert x.tolist() == [[1, 5, 6, 7], [1, 8, 0, 0]]
    assert y.tolist() == [[-1, 6, 7, 2], [8, 2, -1, -1]]


@pytest.mark.parametrize("split", ["seen", "unseen"])
def test_unknown_city_questions_name_the_city(split):
    from telugu_llm.agent.dataset import UNKNOWN_CITIES
    rng, rom = random.Random(2), Romanizer(seed=2)
    n = 0
    while n < 40:
        ex = make_example(rng, split, rom)
        if ex["kind"] != "unknown_city":
            continue
        n += 1
        m = {x["role"]: x["content"] for x in ex["messages"]}
        city = json.loads(m["tool_call"])["city"]
        # the Telugu name, the English name, or (for romanized questions) a Latin spelling
        q = m["user"].lower()
        assert any(name.lower() in q for name in UNKNOWN_CITIES[city]) or ex["lang"] == "tl", m["user"]
