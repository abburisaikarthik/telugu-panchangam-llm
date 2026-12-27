"""Stage 7 (125M model): the capped data mix, per-file cleaning and
parallel tokenizing. Processes are swapped for threads here, so the
patched folders apply; the code paths are the same."""

import json
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import telugu_llm.data.build_corpus as bc
import telugu_llm.pretrain.prepare as prep
from telugu_llm.data.sources import SOURCES, Source
from telugu_llm.pretrain.data import CAPPED_SHARES, capped_mix, epochs

TOKENIZER = Path("artifacts/tokenizer/telugu-bpe-16k.json")


# --- the capped mix -------------------------------------------------------

SIZES = {"te_wiki": 45_000_000, "en_simplewiki": 72_000_000, "panchangam": 27_000_000,
         "te_sangraha": 87_000_000, "te_sangraha_extra": 337_000_000,
         "te_sangraha_more": 2_900_000_000}


def test_capped_mix_sums_to_one_and_caps_repeats():
    total = 6_000_000_000
    mix = capped_mix(SIZES, total, max_epochs=4)
    assert sum(mix.values()) == pytest.approx(1, abs=1e-4)
    ep = epochs(mix, SIZES, total)
    for name in ("te_wiki", "en_simplewiki", "panchangam"):
        assert ep[name] <= 4 + 1e-3
    # the Telugu web text is spread by size: every part read equally often
    web = [ep[n] for n in ("te_sangraha", "te_sangraha_extra", "te_sangraha_more")]
    assert max(web) - min(web) < 1e-3


def test_small_runs_keep_the_shares():
    # with few tokens nothing hits the cap
    mix = capped_mix(SIZES, 100_000_000)
    assert mix["te_wiki"] == CAPPED_SHARES["te_wiki"]


def test_missing_sources_are_left_out():
    mix = capped_mix({"te_wiki": 10**9, "te_sangraha": 10**9}, 10**9)
    assert set(mix) == {"te_wiki", "te_sangraha"}


# --- per-file cleaning ----------------------------------------------------

LETTERS = "కగచజటడతదపబమయరలవసహ"
# Distinct letters, not numbers: the deduplicator ignores numbers.
DOCS = [f"తెలుగు {LETTERS[i % len(LETTERS)]}{LETTERS[i // len(LETTERS) % len(LETTERS)]}ము ఇక్కడ ఒక పొడవైన పేరా ఉంది, పరీక్ష కోసం."
        for i in range(300)]


@pytest.fixture
def fake_source(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    files = []
    for i in range(3):
        f = f"part-{i}.parquet"
        (raw / "fake").mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"text": DOCS[i * 100:(i + 1) * 100]}), raw / "fake" / f)
        files.append(f)
    src = Source(key="fake", repo_id="-", files=tuple(files), text_column="text",
                 language="te", license="-", note="-", per_file=True)
    monkeypatch.setitem(SOURCES, "fake", src)
    monkeypatch.setattr(bc, "local_path", lambda key, f: raw / key / f)
    monkeypatch.setattr(bc, "CLEAN_DIR", tmp_path / "clean")
    monkeypatch.setattr(bc, "Pool", ThreadPool)
    return src


def test_per_file_cleaning_writes_parts_in_order(fake_source):
    stats = bc.clean_source("fake", workers=3)
    parts = bc.clean_paths("fake", "train")
    assert [p.name for p in parts] == [f"fake.train-0{i}.txt" for i in range(3)]
    docs = list(bc.iter_source_docs("fake", "train")) + list(bc.iter_source_docs("fake", "val"))
    assert stats["docs_kept"] == len(docs) == 300
    # reading the parts gives the documents in file order (val removed)
    train = list(bc.iter_source_docs("fake", "train"))
    assert train == [d.strip() for d in DOCS if bc._bucket(d.strip()) != 0]


def test_cleaning_again_replaces_the_other_layout(fake_source, monkeypatch):
    bc.clean_source("fake", workers=3)
    monkeypatch.setitem(SOURCES, "fake", Source(**{**fake_source.__dict__, "per_file": False}))
    bc.clean_source("fake")
    assert [p.name for p in bc.clean_paths("fake", "train")] == ["fake.train.txt"]
    assert not list(bc.CLEAN_DIR.glob("fake.train-*.txt"))


# --- parallel tokenizing --------------------------------------------------

@pytest.mark.skipif(not TOKENIZER.exists(), reason="needs the trained tokenizer")
def test_parallel_tokenizing_matches_one_process(fake_source, tmp_path, monkeypatch):
    bc.clean_source("fake", workers=3)
    monkeypatch.setattr(prep, "iter_source_docs", bc.iter_source_docs)
    monkeypatch.setattr(prep, "clean_paths", bc.clean_paths)
    monkeypatch.setattr(prep, "Pool", ThreadPool)
    monkeypatch.setattr(prep, "PANCHANGAM_MORE_CHUNKS", 3)
    monkeypatch.setattr(prep, "PANCHANGAM_MORE_CHUNK", 2)
    monkeypatch.setattr(prep, "SYNTHETIC_VAL_DAYS", 2)
    monkeypatch.setattr(prep, "TOKENIZER", TOKENIZER.resolve())

    out = {}
    for workers in (1, 4):
        monkeypatch.setattr(prep, "OUT_DIR", tmp_path / f"out{workers}")
        prep.main(["--workers", str(workers), "fake", "panchangam_more"])
        out[workers] = {p.name: p.read_bytes() for p in (tmp_path / f"out{workers}").iterdir()}
    meta = {w: json.loads(out[w].pop("meta.json")) for w in out}
    assert meta[1] == meta[4]                               # same counts (key order may differ)
    assert out[1] == out[4]                                 # the same bytes in every .bin
    assert not [n for n in out[4] if ".part" in n]          # part files joined and removed
    ids = np.frombuffer(out[4]["fake.train.bin"], dtype=np.uint16)
    assert ids[-1] == 2                                     # documents end with <|eos|>


# --- checkpoint backup ----------------------------------------------------

def test_backup_uploads_only_run_files_and_squashes(tmp_path, monkeypatch):
    import telugu_llm.pretrain.backup as bk
    run = tmp_path / "checkpoints" / "base"
    run.mkdir(parents=True)
    for f in ("last.pt", "log.jsonl", "other.txt"):
        (run / f).write_text("x")
    calls = []

    class FakeApi:
        def create_repo(self, repo, **kw):
            calls.append(("create", repo, kw.get("private")))

        def upload_folder(self, **kw):
            calls.append(("upload", kw["repo_id"], sorted(kw["allow_patterns"])))

        def super_squash_history(self, repo_id, **kw):
            calls.append(("squash", repo_id))

    monkeypatch.setattr(bk, "HfApi", FakeApi)
    monkeypatch.chdir(tmp_path)
    bk.main(["--run", "base", "--repo", "me/ckpt", "--once"])
    assert calls == [("create", "me/ckpt", True), ("upload", "me/ckpt", ["last.pt", "log.jsonl"]),
                     ("squash", "me/ckpt")]
