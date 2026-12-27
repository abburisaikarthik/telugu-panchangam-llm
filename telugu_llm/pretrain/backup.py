"""Copy a training run to a private Hugging Face repo, and back.

On a rented GPU the machine can disappear (a host fails, the credit runs
out, the rental is stopped by mistake). This keeps the newest checkpoint
somewhere else while training runs:

    python -m telugu_llm.pretrain.backup --run base --repo USER/NAME            # watch
    python -m telugu_llm.pretrain.backup --run base --repo USER/NAME --once     # upload now
    python -m telugu_llm.pretrain.backup --run base --repo USER/NAME --restore  # download

Watching: every time checkpoints/<run>/last.pt changes (train.py writes it
at each evaluation) and at least --every minutes have passed, the run's
files are uploaded as one commit. Older commits are then squashed away, so
the repo holds one copy (~1.5 GB for the 125M model with optimizer state),
not one per upload. The repo is created private. Needs a write token
(HF_TOKEN, or `hf auth login`).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

FILES = ["last.pt", "best.pt", "log.jsonl", "config.json"]


def upload(api: HfApi, repo: str, run_dir: Path) -> None:
    present = [f for f in FILES if (run_dir / f).exists()]
    api.upload_folder(repo_id=repo, folder_path=run_dir, allow_patterns=present,
                      commit_message=f"{run_dir.name}: {time.strftime('%Y-%m-%d %H:%M')}")
    api.super_squash_history(repo_id=repo, commit_message=f"{run_dir.name}: latest checkpoint")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder under checkpoints/")
    ap.add_argument("--repo", required=True, help="Hugging Face repo id, e.g. user/name")
    ap.add_argument("--every", type=float, default=30, help="minutes between uploads, at least")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args(argv)
    run_dir = Path("checkpoints") / a.run

    if a.restore:
        run_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(a.repo, local_dir=run_dir, allow_patterns=FILES)
        print(f"restored {sorted(p.name for p in run_dir.iterdir())} into {run_dir}")
        return 0

    api = HfApi()
    api.create_repo(a.repo, private=True, exist_ok=True)
    if a.once:
        upload(api, a.repo, run_dir)
        print(f"uploaded {run_dir} to {a.repo}")
        return 0

    seen, last_upload = 0.0, 0.0
    while True:
        ck = run_dir / "last.pt"
        mtime = ck.stat().st_mtime if ck.exists() else 0.0
        if mtime > seen and time.time() - last_upload >= 60 * a.every:
            t = time.time()
            try:
                upload(api, a.repo, run_dir)
                seen, last_upload = mtime, time.time()
                print(f"{time.strftime('%H:%M')} uploaded checkpoint ({time.time() - t:.0f}s)",
                      flush=True)
            except Exception as e:          # keep watching; try again next round
                print(f"{time.strftime('%H:%M')} upload failed: {e}", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
