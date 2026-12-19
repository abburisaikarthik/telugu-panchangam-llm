"""Compare our tokenizers with GPT-2 / GPT-4 / GPT-4o on held-out text.

    python -m telugu_llm.tokenizer.evaluate

Metric: tokens per word (lower is better). A model has a fixed context
window and spends compute per token, so fewer tokens for the same Telugu
text means a longer effective context and cheaper training and inference.
The text is the validation split, which no tokenizer was trained on.

Writes artifacts/tokenizer/report.md
"""

from __future__ import annotations

import itertools
import unicodedata
from pathlib import Path

import tiktoken

from telugu_llm.data.build_corpus import CLEAN_DIR, iter_clean_docs
from telugu_llm.data.synthetic import synthetic_docs

from .spec import load_tokenizer
from .train import OUT_DIR

SAMPLE_CHARS = 2_000_000
EXAMPLES = [
    "రేపు హైదరాబాద్‌లో రాహుకాలం ఎప్పుడు?",
    "ఈరోజు తిథి ఏకాదశి, నక్షత్రం అశ్విని.",
    "repu rahukalam entha?",
    "ee roju tithi enti? nakshatram cheppandi",
    "Rahu Kalam today is 09:27 AM - 10:50 AM.",
]


def xlit_lines(words_per_line: int = 12) -> list[str]:
    """Human romanizations from the Aksharantar test split (never used for
    training), joined into lines so each word has its usual leading space."""
    from telugu_llm.data.romanize import XLIT_ZIP, read_xlit
    if not XLIT_ZIP.exists():
        return []
    words = [r.strip().lower() for _, r in read_xlit("test")]
    return [" ".join(words[i:i + words_per_line])
            for i in range(0, len(words), words_per_line)]


def sample(paths: list[Path], max_chars: int) -> list[str]:
    out, n = [], 0
    for doc in itertools.chain.from_iterable(iter_clean_docs(p) for p in paths):
        for para in doc.split("\n"):
            out.append(para)
            n += len(para)
            if n >= max_chars:
                return out
    return out


def load_all() -> dict[str, object]:
    toks: dict[str, object] = {}
    for p in sorted(OUT_DIR.glob("telugu-bpe-*.json"), key=lambda p: int(p.stem.split("-")[-1][:-1])):
        toks[f"ours {p.stem.split('-')[-1]}"] = load_tokenizer(p)
    for name, label in [("gpt2", "GPT-2"), ("cl100k_base", "GPT-4"), ("o200k_base", "GPT-4o")]:
        toks[label] = tiktoken.get_encoding(name)
    return toks


def count(tok, lines: list[str]) -> int:
    if isinstance(tok, tiktoken.Encoding):
        return sum(len(t) for t in tok.encode_ordinary_batch(lines))
    return sum(len(e.ids) for e in tok.encode_batch(lines, add_special_tokens=False))


def vocab_size(tok) -> int:
    return tok.n_vocab if isinstance(tok, tiktoken.Encoding) else tok.get_vocab_size()


def pieces(tok, text: str) -> list[str]:
    if isinstance(tok, tiktoken.Encoding):
        return [tok.decode([i]) for i in tok.encode_ordinary(text)]
    return [tok.decode([i]) for i in tok.encode(text, add_special_tokens=False).ids]


def main() -> int:
    sets = {
        "Telugu": sample([CLEAN_DIR / "te_wiki.val.txt", CLEAN_DIR / "te_sangraha.val.txt"],
                         SAMPLE_CHARS),
        "English": sample([CLEAN_DIR / "en_simplewiki.val.txt"], SAMPLE_CHARS // 2),
        "Tenglish text": sample([CLEAN_DIR / "te_latn_sangraha.val.txt"], SAMPLE_CHARS // 2),
        "Tenglish words": xlit_lines(),
        "Panchangam": [line for doc in synthetic_docs(60, seed=12345)
                       for line in doc.split("\n") if line],
    }
    sets = {k: v for k, v in sets.items() if v}
    toks = load_all()

    lines = ["# Tokenizer evaluation", "",
             "Tokens per word on held-out text (lower is better).", "",
             "- Tenglish text: machine-romanized Telugu (Sangraha synthetic, validation split).",
             "- Tenglish words: human romanizations of single words (Aksharantar test split).",
             "- Panchangam: engine output in Telugu, English and JSON.", "",
             "| Tokenizer | Vocab | " + " | ".join(sets) + " |",
             "|---|---:|" + "---:|" * len(sets)]
    for name, tok in toks.items():
        row = []
        for text in sets.values():
            words = sum(len(t.split()) for t in text)
            row.append(f"{count(tok, text) / words:.2f}")
        lines.append(f"| {name} | {vocab_size(tok):,} | " + " | ".join(row) + " |")

    lines += ["", "## Round trip", ""]
    for name, tok in toks.items():
        if name.startswith("ours"):
            bad = sum(tok.decode(tok.encode(t, add_special_tokens=False).ids)
                      != unicodedata.normalize("NFC", t) for t in sets["Telugu"][:5000])
            lines.append(f"- {name}: {bad} of 5000 Telugu paragraphs changed by encode -> decode")

    lines += ["", "## Examples", ""]
    for ex in EXAMPLES:
        lines.append(f"`{ex}`")
        lines.append("")
        for name, tok in toks.items():
            ps = pieces(tok, ex)
            shown = " · ".join(p.replace("|", "\\|") for p in ps)
            lines.append(f"- **{name}** ({len(ps)}): {shown}")
        lines.append("")

    lines += ["## Embedding cost", "",
              "Parameters in the token embedding table (vocab x width).", "",
              "| Vocab | width 512 | width 768 |", "|---:|---:|---:|"]
    for name, tok in toks.items():
        if name.startswith("ours"):
            v = vocab_size(tok)
            lines.append(f"| {v:,} | {v * 512 / 1e6:.1f}M | {v * 768 / 1e6:.1f}M |")

    report = "\n".join(lines) + "\n"
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
