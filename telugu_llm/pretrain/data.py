"""Batches for pretraining: random windows from memory-mapped token files.

Each training sequence comes from one source, chosen with fixed
probabilities (the mix). Within a source, the window starts at a random
token, so documents are not aligned to sequence starts; documents are
separated by <|eos|>, which teaches the model where text ends.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path("data/pretrain")

# Share of training sequences from each source, per model size. A bigger
# model reads more tokens, so its mix leans on the largest sources to avoid
# repeating the small ones too often (a few repeats are fine; many are not).
MIXES = {
    # tiny, 202M tokens: Telugu script 68%, English 15%, Tenglish 12%, Panchangam 5%.
    "tiny": {
        "te_sangraha": 0.46,
        "te_wiki": 0.22,
        "en_simplewiki": 0.15,
        "te_latn_sangraha": 0.06,
        "te_romanized": 0.06,
        "panchangam": 0.05,
    },
    # small, ~0.9B tokens: Telugu script 69%, English 14%, Tenglish 13%, Panchangam 4%.
    "small": {
        "te_sangraha": 0.10,
        "te_sangraha_extra": 0.47,
        "te_wiki": 0.12,
        "en_simplewiki": 0.14,
        "te_latn_sangraha": 0.07,
        "te_romanized": 0.06,
        "panchangam": 0.04,
    },
}
MIXES["base"] = MIXES["small"]
MIX = MIXES["tiny"]


class TokenMix:
    def __init__(self, split: str, mix: dict[str, float] = MIX,
                 data_dir: Path = DATA_DIR, seed: int = 0) -> None:
        self.names = list(mix)
        w = np.array([mix[n] for n in self.names], dtype=np.float64)
        self.weights = w / w.sum()
        self.data = {n: np.memmap(data_dir / f"{n}.{split}.bin", dtype=np.uint16, mode="r")
                     for n in self.names}
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def meta(data_dir: Path = DATA_DIR) -> dict:
        return json.loads((data_dir / "meta.json").read_text())

    def _windows(self, arr: np.ndarray, n: int, T: int) -> np.ndarray:
        starts = self.rng.integers(0, len(arr) - T - 1, size=n)
        return np.stack([arr[s:s + T + 1] for s in starts]).astype(np.int64)

    def batch(self, B: int, T: int, device: str, source: str | None = None):
        """x, y of shape (B, T); y is x shifted left by one token."""
        if source is not None:
            rows = self._windows(self.data[source], B, T)
        else:
            picks = self.rng.choice(len(self.names), size=B, p=self.weights)
            rows = np.empty((B, T + 1), dtype=np.int64)
            for i, name in enumerate(self.names):
                idx = np.flatnonzero(picks == i)
                if len(idx):
                    rows[idx] = self._windows(self.data[name], len(idx), T)
        t = torch.from_numpy(rows)
        if device.startswith("cuda"):
            t = t.pin_memory().to(device, non_blocking=True)
        else:
            t = t.to(device)
        return t[:, :-1], t[:, 1:]
