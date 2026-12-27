"""Where the text comes from. One entry per source; nothing else in the
pipeline hard-codes a dataset name, so adding a source is a one-line change.

All sources are openly licensed and need no Hugging Face login.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    repo_id: str            # Hugging Face dataset repo
    files: tuple[str, ...]  # parquet files inside the repo
    text_column: str
    language: str           # "te" or "en"
    license: str
    note: str
    # Clean each file on its own (in parallel with --workers): duplicates are
    # then removed within each file only. Off for the older sources, so their
    # clean text stays exactly as it was.
    per_file: bool = False


SOURCES: dict[str, Source] = {s.key: s for s in [
    Source(
        key="te_wiki",
        repo_id="wikimedia/wikipedia",
        files=("20231101.te/train-00000-of-00002.parquet",
               "20231101.te/train-00001-of-00002.parquet"),
        text_column="text",
        language="te",
        license="CC-BY-SA-3.0",
        note="Telugu Wikipedia (Nov 2023). Encyclopedic; many templated village stubs.",
    ),
    Source(
        key="te_sangraha",
        repo_id="ai4bharat/sangraha",
        # 1 of 41 files (~356 MB). Plenty for a tokenizer; Stage 3 will use more.
        files=("verified/tel/data-0.parquet",),
        text_column="text",
        language="te",
        license="CC-BY-4.0",
        note="AI4Bharat Sangraha, verified Telugu web text: news, blogs, general writing.",
    ),
    Source(
        key="te_sangraha_extra",
        repo_id="ai4bharat/sangraha",
        # 4 more of the 41 files (~1.45 GB), for pretraining only. A separate
        # source so the Stage 2 tokenizer mix stays reproducible.
        files=tuple(f"verified/tel/data-{i}.parquet" for i in range(1, 5)),
        text_column="text",
        language="te",
        license="CC-BY-4.0",
        note="AI4Bharat Sangraha, more verified Telugu web text (pretraining).",
    ),
    Source(
        key="te_sangraha_more",
        repo_id="ai4bharat/sangraha",
        # The other 36 of the 41 files (~12.3 GB), for the 125M model (Stage 7).
        # Cleaned in parallel, one output part per file (build_corpus --workers).
        files=tuple(f"verified/tel/data-{i}.parquet" for i in range(5, 41)),
        text_column="text",
        language="te",
        license="CC-BY-4.0",
        note="AI4Bharat Sangraha, the rest of the verified Telugu web text (125M model).",
        per_file=True,
    ),
    Source(
        key="en_simplewiki",
        repo_id="wikimedia/wikipedia",
        files=("20231101.simple/train-00000-of-00001.parquet",),
        text_column="text",
        language="en",
        license="CC-BY-SA-3.0",
        note="Simple English Wikipedia: plain English, because users also ask in English.",
    ),
    Source(
        key="te_latn_sangraha",
        repo_id="ai4bharat/sangraha",
        # 1 of 64 files (~182 MB). Machine-romanized Telugu (Wikipedia translated
        # into Telugu, then transliterated to Latin script).
        files=("synthetic/tel_Latn/wiki_tel_Latn_0000_of_0063.parquet",),
        text_column="text",
        language="te_Latn",
        license="CC-BY-4.0",
        note="AI4Bharat Sangraha synthetic: romanized Telugu running text.",
    ),
    Source(
        key="te_latn_more",
        repo_id="ai4bharat/sangraha",
        # 4 more of the 64 romanized files (~0.7 GB), for the 125M model (Stage 7).
        files=tuple(f"synthetic/tel_Latn/wiki_tel_Latn_{i:04d}_of_0063.parquet" for i in range(1, 5)),
        text_column="text",
        language="te_Latn",
        license="CC-BY-4.0",
        note="AI4Bharat Sangraha synthetic: more romanized Telugu (125M model).",
        per_file=True,
    ),
    Source(
        key="te_xlit",
        repo_id="ai4bharat/Aksharantar",
        # A zip of word pairs (Telugu word, how people romanize it), not parquet:
        # used by romanize.py for spelling variants and by the Tenglish eval.
        files=("tel.zip",),
        text_column="",
        language="te_Latn",
        license="CC-BY",
        note="AI4Bharat Aksharantar: Telugu words with human romanizations.",
    ),
]}

# Sources that hold running text (parquet with a text column) and go through clean.
TEXT_SOURCES = [k for k, s in SOURCES.items() if s.text_column]
