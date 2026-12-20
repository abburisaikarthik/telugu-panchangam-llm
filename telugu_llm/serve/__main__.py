"""Run the Panchangam assistant server.

    python -m telugu_llm.serve                                  # http://127.0.0.1:8000
    python -m telugu_llm.serve --model release/telugu-panchangam-44m
    python -m telugu_llm.serve --host 0.0.0.0 --port 8080       # reachable from other machines

The CPU is the default: for one question at a time this 44M model is as
fast on the CPU as on the laptop GPU (Stage 5), and it frees the GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .server import App, serve

DEFAULT_RELEASE = Path("release/telugu-panchangam-44m")
DEFAULT_CKPT = Path("checkpoints/sft2-small/best.pt")


def load_agent(model: str | None, device: str):
    from telugu_llm.agent.chat import TOKENIZER, Agent
    path = Path(model) if model else (DEFAULT_RELEASE if DEFAULT_RELEASE.exists() else DEFAULT_CKPT)
    if path.is_dir():                     # a release bundle (see export.py)
        return Agent(str(path / "model.pt"), device, tokenizer=str(path / "tokenizer.json")), path.name
    return Agent(str(path), device, tokenizer=TOKENIZER), path.parent.name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="release folder or checkpoint (default: the release, else the round-2 checkpoint)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    agent, name = load_agent(a.model, a.device)
    agent.ask("hi")                       # warm-up: the first answer would otherwise be slow
    httpd = serve(App(agent, name), a.host, a.port)
    print(f"{name} ({agent.params / 1e6:.1f}M parameters, {agent.device}) at http://{a.host}:{a.port}",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
