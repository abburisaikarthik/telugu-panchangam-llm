"""Telugu script -> casual romanized Telugu ("Tenglish"), the way people
type it in chats: "repu rahukalam entha?", not "rēpu rāhukālaṁ".

People spell the same word many ways (rahukalam, raahukaalam, rahukaalam;
telusu, thelusu), so this produces variants on purpose:

  * a per-document style: double long vowels (aa, ee, oo) or not;
  * per-word noise on the common choices (t/th for త, v/w for వ, ...);
  * when a word is in the Aksharantar dictionary (real human romanizations),
    usually one of those spellings is used instead of the rules.

Used to build the Tenglish part of the tokenizer mix and, in Stage 4, to
write Tenglish questions and answers.
"""

from __future__ import annotations

import json
import random
import re
import zipfile
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

VIRAMA = "\u0c4d"
ANUSVARA = "\u0c02"
ARASUNNA = "\u0c01"
VISARGA = "\u0c03"

# Each entry: list of (spelling, weight).
CONSONANTS: dict[str, list[tuple[str, float]]] = {
    "క": [("k", 1)], "ఖ": [("kh", 1)], "గ": [("g", 1)], "ఘ": [("gh", 1)], "ఙ": [("n", 1)],
    "చ": [("ch", 1)], "ఛ": [("chh", .5), ("ch", .5)], "జ": [("j", 1)], "ఝ": [("jh", 1)],
    "ఞ": [("n", 1)],
    "ట": [("t", 1)], "ఠ": [("th", 1)], "డ": [("d", 1)], "ఢ": [("dh", 1)], "ణ": [("n", 1)],
    "త": [("t", .6), ("th", .4)], "థ": [("th", 1)], "ద": [("d", 1)], "ధ": [("dh", 1)],
    "న": [("n", 1)],
    "ప": [("p", 1)], "ఫ": [("ph", .6), ("f", .4)], "బ": [("b", 1)], "భ": [("bh", 1)],
    "మ": [("m", 1)],
    "య": [("y", 1)], "ర": [("r", 1)], "ఱ": [("r", 1)], "ల": [("l", 1)], "ళ": [("l", 1)],
    "వ": [("v", .8), ("w", .2)],
    "శ": [("sh", 1)], "ష": [("sh", 1)], "స": [("s", 1)], "హ": [("h", 1)],
    "ౘ": [("ts", 1)], "ౙ": [("dz", 1)], "ౚ": [("r", 1)],
}
LABIALS = {"ప", "ఫ", "బ", "భ", "మ"}
# Before these, anusvara is usually written "m" (samvatsaram, simham).
M_BEFORE = LABIALS | {"య", "ర", "ల", "వ", "శ", "ష", "స", "హ"}

# vowel -> (short-style spelling, long-style spelling)
VOWELS = {
    "అ": ("a", "a"), "ఆ": ("a", "aa"), "ఇ": ("i", "i"), "ఈ": ("i", "ee"),
    "ఉ": ("u", "u"), "ఊ": ("u", "oo"), "ఋ": ("ru", "ru"), "ౠ": ("ru", "roo"),
    "ఌ": ("lu", "lu"), "ఎ": ("e", "e"), "ఏ": ("e", "e"), "ఐ": ("ai", "ai"),
    "ఒ": ("o", "o"), "ఓ": ("o", "o"), "ఔ": ("au", "au"),
}
MATRAS = {
    "\u0c3e": "ఆ", "\u0c3f": "ఇ", "\u0c40": "ఈ", "\u0c41": "ఉ", "\u0c42": "ఊ",
    "\u0c43": "ఋ", "\u0c44": "ౠ", "\u0c46": "ఎ", "\u0c47": "ఏ", "\u0c48": "ఐ",
    "\u0c4a": "ఒ", "\u0c4b": "ఓ", "\u0c4c": "ఔ",
}
DIGITS = {chr(0x0C66 + i): str(i) for i in range(10)}
# Clusters people spell as a unit.
CLUSTERS = {"క్ష": [("ksh", .8), ("x", .2)], "జ్ఞ": [("gn", .7), ("jn", .3)]}

TELUGU_WORD = re.compile(r"[\u0c00-\u0c7f\u200c\u200d]+")


def _pick(rng: random.Random, options: list[tuple[str, float]]) -> str:
    if len(options) == 1:
        return options[0][0]
    r = rng.random() * sum(w for _, w in options)
    for s, w in options:
        r -= w
        if r <= 0:
            return s
    return options[-1][0]


def romanize_word(word: str, rng: random.Random, long_vowels: bool = False) -> str:
    """Rule-based romanization of one Telugu word."""
    w = word.replace("\u200c", "").replace("\u200d", "")
    out: list[str] = []
    i, n = 0, len(w)
    vowel = lambda v: VOWELS[v][1 if long_vowels else 0]
    while i < n:
        ch = w[i]
        cluster = w[i:i + 3]
        if cluster in CLUSTERS:
            out.append(_pick(rng, CLUSTERS[cluster]))
            i += 3
        elif ch in CONSONANTS:
            out.append(_pick(rng, CONSONANTS[ch]))
            i += 1
        else:
            if ch in VOWELS:
                out.append(vowel(ch))
            elif ch == ANUSVARA:
                nxt = w[i + 1] if i + 1 < n else ""
                out.append("m" if (not nxt or nxt in M_BEFORE) else "n")
            elif ch == ARASUNNA:
                pass
            elif ch == VISARGA:
                out.append("h")
            elif ch in DIGITS:
                out.append(DIGITS[ch])
            elif ch not in MATRAS and ch != VIRAMA:
                out.append(ch)
            i += 1
            continue
        # After a consonant (or cluster): a vowel sign, a virama, or the inherent "a".
        nxt = w[i] if i < n else ""
        if nxt in MATRAS:
            out.append(vowel(MATRAS[nxt]))
            i += 1
        elif nxt == VIRAMA:
            i += 1
        else:
            out.append("a")
    return "".join(out)


class Romanizer:
    """Romanizes running Telugu text, one document style at a time."""

    # Aksharantar is partly mined automatically and has some wrong pairs
    # (ఈ -> "yea"). A dictionary spelling is used only if it is this close
    # to the rule-based spelling (difflib ratio, 0..1).
    MIN_SIMILARITY = 0.6

    def __init__(self, dictionary: dict[str, list[str]] | None = None,
                 dict_prob: float = 0.7, seed: int = 0) -> None:
        self.dictionary = dictionary or {}
        self.dict_prob = dict_prob
        self.rng = random.Random(seed)
        self._checked: dict[str, list[str]] = {}

    def spellings(self, word: str) -> list[str]:
        """Dictionary spellings of a word that pass the similarity check."""
        if word not in self._checked:
            raw = self.dictionary.get(word, [])
            if raw:
                r = random.Random(0)
                rules = {romanize_word(word, r, lv) for lv in (False, True)}
                raw = [s for s in raw if max(SequenceMatcher(None, s, x).ratio()
                                             for x in rules) >= self.MIN_SIMILARITY]
            self._checked[word] = raw
        return self._checked[word]

    def __call__(self, text: str) -> str:
        rng = self.rng
        long_vowels = rng.random() < 0.4      # this document's style

        def word(m: re.Match) -> str:
            tw = m.group(0)
            spellings = self.spellings(tw) if self.dictionary else None
            if spellings and rng.random() < self.dict_prob:
                return rng.choice(spellings)
            # Occasionally flip the style mid-document, as real typists do.
            lv = long_vowels if rng.random() > 0.15 else not long_vowels
            return romanize_word(tw, rng, lv)

        return TELUGU_WORD.sub(word, text)


# ---- Aksharantar dictionary -------------------------------------------------

XLIT_ZIP = Path("data/raw/te_xlit/tel.zip")


def _read_split(zf: zipfile.ZipFile, split: str):
    name = next(n for n in zf.namelist() if n.endswith(f"_{split}.json"))
    with zf.open(name) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                yield row["native word"], row["english word"]


def read_xlit(split: str, path: Path = XLIT_ZIP) -> list[tuple[str, str]]:
    """(Telugu word, romanization) pairs from one Aksharantar split:
    "train", "valid" or "test"."""
    with zipfile.ZipFile(path) as zf:
        return list(_read_split(zf, split))


@lru_cache(maxsize=1)
def load_dictionary(path: Path = XLIT_ZIP) -> dict[str, list[str]]:
    """Telugu word -> its human romanizations, from the train split only
    (valid/test stay unseen for evaluation). Empty if not downloaded."""
    if not path.exists():
        return {}
    d: dict[str, list[str]] = {}
    for native, roman in read_xlit("train", path):
        roman = roman.strip().lower()
        if roman.isascii() and roman.isalpha():
            d.setdefault(native, [])
            if roman not in d[native]:
                d[native].append(roman)
    return d
