"""Download source files into data/raw/.

    python -m telugu_llm.data.download --dry-run     # show sizes only
    python -m telugu_llm.data.download               # all sources
    python -m telugu_llm.data.download te_wiki       # one source

Files already downloaded are skipped, so it is safe to re-run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from .sources import SOURCES

RAW_DIR = Path("data/raw")


def file_sizes(key: str) -> dict[str, int]:
    src = SOURCES[key]
    info = HfApi().get_paths_info(src.repo_id, list(src.files), repo_type="dataset")
    return {i.path: i.size for i in info}


def local_path(key: str, filename: str) -> Path:
    return RAW_DIR / key / filename


def download(key: str) -> list[Path]:
    src = SOURCES[key]
    out = []
    for f in src.files:
        hf_hub_download(src.repo_id, f, repo_type="dataset", local_dir=RAW_DIR / key)
        out.append(local_path(key, f))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="*", default=list(SOURCES))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    total = 0
    for key in a.sources:
        sizes = file_sizes(key)
        mb = sum(sizes.values()) / 2**20
        total += mb
        print(f"{key:15s} {mb:8.1f} MB  {SOURCES[key].repo_id}  ({SOURCES[key].license})")
        if not a.dry_run:
            for p in download(key):
                print(f"  -> {p}")
    print(f"{'total':15s} {total:8.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
