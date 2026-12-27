#!/usr/bin/env bash
# Stage 7, step 3: measure speed and memory for a few batch sizes (~5 min).
#
#   bash cloud/bench.sh
#
# Prints tokens/s and peak GPU memory for each; use the fastest batch size
# that fits as BATCH for cloud/train.sh (keep BATCH x ACCUM = 512).
set -uo pipefail
mkdir -p logs
for B in ${SIZES:-32 16 8}; do
  echo "== batch $B"
  python3 -m telugu_llm.pretrain.train --preset base --mix capped --run "bench-$B" \
    --batch-size "$B" --accum 1 --max-steps 150 --eval-every 1000000 --eval-batches 1 \
    ${COMPILE---compile} 2>&1 | tee "logs/bench-$B.log" | grep -E "^step|Error|error" | tail -3
  rm -rf "checkpoints/bench-$B"
done
