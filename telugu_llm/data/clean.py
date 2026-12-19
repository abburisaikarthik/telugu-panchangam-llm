"""Text cleaning: the same rules are used for the tokenizer and for
pretraining, so the model never sees text the tokenizer was not built for.

Steps, per document:
  1. Unicode NFC normalization. Telugu letters can be typed as different
     code-point sequences that look identical; NFC makes them one form.
  2. Remove invisible junk (zero-width space, BOM, soft hyphen). Keep the
     zero-width joiner/non-joiner, which change how Telugu text renders.
  3. Tidy whitespace and split into paragraphs.
  4. Drop paragraphs that are too short or not in the expected script.
Then across the corpus:
  5. Remove duplicate paragraphs, including ones that differ only in their
     numbers (templated pages: "... has 1,234 households ...").
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable, Iterator

_JUNK = dict.fromkeys(map(ord, "\u200b\ufeff\u00ad\u2060"), None)
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u3000]+")
_DIGITS = re.compile(r"[0-9\u0c66-\u0c6f]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_JUNK)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _SPACES.sub(" ", text)


def is_telugu_char(ch: str) -> bool:
    return "\u0c00" <= ch <= "\u0c7f"


def script_ratio(text: str, language: str) -> float:
    """Share of letters that are in the expected script (Telugu or Latin)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    if language == "te":
        good = sum(is_telugu_char(c) for c in letters)
    else:
        good = sum(c.isascii() for c in letters)
    return good / len(letters)


def paragraphs(doc: str, language: str, min_chars: int = 25,
               min_ratio: float = 0.6) -> Iterator[str]:
    for para in normalize(doc).split("\n"):
        para = para.strip()
        if len(para) < min_chars:
            continue
        if script_ratio(para, language) < min_ratio:
            continue
        yield para


class Deduper:
    """Remembers 8-byte hashes of paragraphs it has already seen.
    Numbers are blanked before hashing, so templated near-duplicates count
    as duplicates too."""

    def __init__(self) -> None:
        self.seen: set[bytes] = set()
        self.dropped = 0

    def is_new(self, para: str) -> bool:
        key = hashlib.blake2b(_DIGITS.sub("0", para).encode(), digest_size=8).digest()
        if key in self.seen:
            self.dropped += 1
            return False
        self.seen.add(key)
        return True


def clean_docs(docs: Iterable[str], language: str, dedup: Deduper) -> Iterator[str]:
    """Documents in, cleaned documents out (paragraphs joined by newlines).
    Documents left with nothing after cleaning are skipped."""
    for doc in docs:
        kept = [p for p in paragraphs(doc, language) if dedup.is_new(p)]
        if kept:
            yield "\n".join(kept)
