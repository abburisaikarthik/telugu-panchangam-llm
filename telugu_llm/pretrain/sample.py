"""Generate text from a trained checkpoint.

    python -m telugu_llm.pretrain.sample "రేపు హైదరాబాద్‌లో"
    python -m telugu_llm.pretrain.sample "ee roju" --ckpt checkpoints/tiny/best.pt -n 3
"""

from __future__ import annotations

import argparse
import sys

import torch

from telugu_llm.model import ModelConfig, Transformer
from telugu_llm.tokenizer.spec import load_tokenizer

from .data import TokenMix


def load_model(path: str, device: str) -> Transformer:
    ck = torch.load(path, map_location=device)
    model = Transformer(ModelConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--ckpt", default="checkpoints/tiny/best.pt")
    ap.add_argument("-n", type=int, default=1, help="number of samples")
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    a = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)
    tok = load_tokenizer(TokenMix.meta()["tokenizer"])
    ids = torch.tensor([tok.encode(a.prompt, add_special_tokens=False).ids], device=device)
    for _ in range(a.n):
        out = model.generate(ids, a.max_new, a.temperature, a.top_k,
                             stop_id=tok.token_to_id("<|eos|>"))
        print(tok.decode(out[0].tolist()))
        print("---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
