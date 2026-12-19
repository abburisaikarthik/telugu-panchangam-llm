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
        key="en_simplewiki",
        repo_id="wikimedia/wikipedia",
        files=("20231101.simple/train-00000-of-00001.parquet",),
        text_column="text",
        language="en",
        license="CC-BY-SA-3.0",
        note="Simple English Wikipedia: plain English, because users also ask in English.",
    ),
]}
