#!/usr/bin/env bash
# Stage 7, step 1: set up a fresh Linux GPU machine (run once, as root).
# Works on any Ubuntu image with an NVIDIA driver; a PyTorch image saves
# the torch download.
#
#   curl -fsSL https://raw.githubusercontent.com/abburisaikarthik/telugu-panchangam-llm/main/cloud/setup.sh | bash
#
# Puts the repo in $WORKDIR (default /workspace if it exists, else $HOME).
set -euo pipefail
WORKDIR=${WORKDIR:-$([ -d /workspace ] && echo /workspace || echo "$HOME")}
cd "$WORKDIR"

command -v tmux >/dev/null && command -v git >/dev/null || {
  apt-get update -qq && apt-get install -y -qq tmux git >/dev/null; }

[ -d telugu-panchangam-llm ] || git clone -q https://github.com/abburisaikarthik/telugu-panchangam-llm
cd telugu-panchangam-llm
git fetch -q && git checkout -q "${BRANCH:-main}" && git pull -q --ff-only || true

python3 -m pip install -q --upgrade pip
python3 -m pip install -q -e ".[data,train,hf]"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 - <<'PY'
import os, shutil, torch
assert torch.cuda.is_available(), "no CUDA GPU visible to torch"
print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, bf16 {torch.cuda.is_bf16_supported()}")
print(f"{os.cpu_count()} CPUs, {shutil.disk_usage('.').free / 2**30:.0f} GB free disk (need ~100)")
PY
echo "setup done: $(pwd)"
