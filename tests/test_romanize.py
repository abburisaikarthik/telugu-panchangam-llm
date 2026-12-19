"""Telugu -> casual romanized Telugu (Tenglish)."""

import random

import pytest

from telugu_llm.data.romanize import Romanizer, romanize_word


def variants(word: str, n: int = 30) -> set[str]:
    """Every spelling the rules produce for a word, both vowel styles."""
    return {romanize_word(word, random.Random(k), lv) for k in range(n) for lv in (False, True)}


@pytest.mark.parametrize("word, expected", [
    ("రాహుకాలం", {"rahukalam", "raahukaalam"}),            # inherent a, final anusvara -> m
    ("పెద్ద", {"pedda"}),                                   # virama doubles the consonant
    ("సంవత్సరం", {"samvatsaram", "samvathsaram", "samwatsaram", "samwathsaram"}),  # m before v
    ("ఎంత", {"enta", "entha"}),                              # n before a dental
    ("జ్ఞానం", {"gnanam", "gnaanam", "jnanam", "jnaanam"}),  # cluster spelled as a unit
    ("ఈరోజు", {"iroju", "eeroju"}),                         # independent long vowel
])
def test_rules(word, expected):
    assert variants(word) == expected


def test_kshya_cluster():
    assert variants("నక్షత్రం") == {"nakshatram", "nakshathram", "naxatram", "naxathram"}


def test_only_telugu_is_changed():
    rom = Romanizer(seed=1)
    out = rom("రేపు 09:27 కి Rahu Kalam, ౧౨ (౩) ఎప్పుడు?")
    assert not any("\u0c00" <= c <= "\u0c7f" for c in out)
    assert "09:27" in out and "Rahu Kalam" in out and "?" in out


def test_telugu_digits_become_ascii():
    assert romanize_word("౧౨౩", random.Random(0)) == "123"


def test_zwnj_dropped():
    assert romanize_word("హైదరాబాద్\u200cలో", random.Random(0)) in variants("హైదరాబాద్లో")


def test_dictionary_filter_drops_far_spellings():
    rom = Romanizer({"ఈ": ["yea", "ee"], "రేపు": ["reepu", "repu"]})
    assert rom.spellings("ఈ") == ["ee"]
    assert rom.spellings("రేపు") == ["reepu", "repu"]
    assert rom.spellings("లేదు") == []


def test_dictionary_used():
    rom = Romanizer({"రేపు": ["reepu"]}, dict_prob=1.0)
    assert rom("రేపు") == "reepu"


def test_deterministic_with_seed():
    text = "ఈరోజు తిథి ఏకాదశి, నక్షత్రం అశ్విని. " * 5
    assert Romanizer(seed=7)(text) == Romanizer(seed=7)(text)
