"""Tokenizer design and data cleaning. The trained-tokenizer tests run only
when artifacts/tokenizer/telugu-bpe-16k.json exists."""

from pathlib import Path

import pytest
import regex

from telugu_llm.data.clean import Deduper, normalize, paragraphs, script_ratio
from telugu_llm.tokenizer.spec import SPECIAL_TOKENS, SPLIT_PATTERN

TRAINED = Path("artifacts/tokenizer/telugu-bpe-16k.json")


# --- pre-tokenization ------------------------------------------------------

def test_telugu_words_are_not_split_at_vowel_signs():
    chunks = regex.findall(SPLIT_PATTERN, "రేపు రాహుకాలం ఎప్పుడు?")
    assert chunks == ["రేపు", " రాహుకాలం", " ఎప్పుడు", "?"]


def test_zero_width_non_joiner_stays_inside_the_word():
    chunks = regex.findall(SPLIT_PATTERN, "హైదరాబాద్‌లో")
    assert chunks == ["హైదరాబాద్‌లో"]


def test_digits_are_split_one_by_one():
    assert regex.findall(SPLIT_PATTERN, "09:27") == ["0", "9", ":", "2", "7"]


def test_split_loses_nothing():
    s = "ఈరోజు  తిథి\nఏకాదశి, Rahu 09:27 AM!"
    assert "".join(regex.findall(SPLIT_PATTERN, s)) == s


def test_special_token_ids_are_fixed():
    assert SPECIAL_TOKENS[:3] == ["<|pad|>", "<|bos|>", "<|eos|>"]
    assert len(SPECIAL_TOKENS) == 16


# --- cleaning ----------------------------------------------------------------

def test_normalize_makes_nfc_and_removes_invisible_junk():
    decomposed = "\u0c46\u0c56"           # ె + ౖ, which NFC composes to ై
    assert normalize("హ" + decomposed) == "హై"
    assert normalize("రా\u200bహు") == "రాహు"
    assert "\u200c" in normalize("బాద్\u200cలో")   # ZWNJ is kept


def test_script_ratio():
    assert script_ratio("తెలుగు భాష", "te") == 1.0
    assert script_ratio("only english here", "te") == 0.0
    assert script_ratio("only english here", "en") == 1.0


def test_paragraphs_drop_short_and_wrong_script():
    doc = "చిన్నది\nThis English line is long enough but wrong script\n" \
          "ఇది తెలుగులో వ్రాసిన ఒక పొడవైన వాక్యం, ఇది ఉంచబడుతుంది."
    assert list(paragraphs(doc, "te")) == [
        "ఇది తెలుగులో వ్రాసిన ఒక పొడవైన వాక్యం, ఇది ఉంచబడుతుంది."]


def test_dedup_catches_templated_numbers():
    d = Deduper()
    assert d.is_new("ఈ గ్రామంలో 1234 ఇళ్లు ఉన్నాయి")
    assert not d.is_new("ఈ గ్రామంలో 987 ఇళ్లు ఉన్నాయి")
    assert d.is_new("ఈ గ్రామంలో ఇళ్లు లేవు")
    assert d.dropped == 1


# --- trained tokenizer -------------------------------------------------------

needs_trained = pytest.mark.skipif(not TRAINED.exists(), reason="tokenizer not trained yet")


@pytest.fixture(scope="module")
def tok():
    from telugu_llm.tokenizer import load_tokenizer
    return load_tokenizer(TRAINED)


@needs_trained
@pytest.mark.parametrize("text", [
    "రేపు హైదరాబాద్‌లో రాహుకాలం ఎప్పుడు?",
    "Rahu Kalam today is 09:27 AM - 10:50 AM.",
    "😀 ₹500 ¿mixed? తెలుగు\n\ttabs",
    "repu hyderabad lo rahukalam eppudu?",
])
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text, add_special_tokens=False).ids) == text


@needs_trained
def test_special_tokens_have_their_ids(tok):
    for i, t in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(t) == i


@needs_trained
def test_common_telugu_words_are_short(tok):
    for word in ["తెలుగు", " రాహుకాలం", " నక్షత్రం"]:
        assert len(tok.encode(word, add_special_tokens=False).ids) <= 3, word


@needs_trained
def test_common_tenglish_words_are_short(tok):
    for word in [" rahukalam", " nakshatram", " tithi", " eppudu", " ivala"]:
        assert len(tok.encode(word, add_special_tokens=False).ids) <= 3, word
