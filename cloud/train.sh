#!/usr/bin/env bash
# Stage 7, step 4: pretrain the 125M model (~24 h on one RTX 4090).
#
#   export HF_TOKEN=...        # a write token (or run `hf auth login` once)
#   REPO=your-hf-user/telugu-panchangam-125m-checkpoints BATCH=16 bash cloud/train.sh
#
# Starts two tmux sessions, so training keeps going after you disconnect:
#   train   the training run, restarted with --resume if it stops (up to 5 times)
#   backup  uploads the newest checkpoint to the private repo REPO every 30 min
# Watch:  tmux attach -t train   (detach: Ctrl-b then d)   or   tail -f logs/train.log
# On a new machine: setup.sh and data.sh, then this again: it restores the
# checkpoint from REPO first and continues where the backup left off.
set -euo pipefail
RUN=${RUN:-base}
REPO=${REPO:?set REPO=your-hf-user/telugu-panchangam-125m-checkpoints}
BATCH=${BATCH:-16}
ACCUM=${ACCUM:-$((512 / BATCH))}      # 512 x 1024 = 524k tokens per step
TOKENS=${TOKENS:-6000000000}
mkdir -p logs

if [ ! -f "checkpoints/$RUN/last.pt" ]; then
  python3 -m telugu_llm.pretrain.backup --run "$RUN" --repo "$REPO" --restore 2>/dev/null \
    && echo "restored checkpoint from $REPO" || echo "no backup yet: starting from step 0"
fi

cat > logs/train-loop.sh <<LOOP
for i in 1 2 3 4 5; do
  python3 -m telugu_llm.pretrain.train --preset base --mix capped --run $RUN \\
    --tokens $TOKENS --batch-size $BATCH --accum $ACCUM --eval-every 250 \\
    ${COMPILE---compile} --resume 2>&1 | tee -a logs/train.log
  [ "\${PIPESTATUS[0]}" = 0 ] && break
  echo "training stopped (attempt \$i); resuming in 60 s" | tee -a logs/train.log; sleep 60
done
python3 -m telugu_llm.pretrain.backup --run $RUN --repo $REPO --once 2>&1 | tee -a logs/backup.log
tmux kill-session -t backup 2>/dev/null
echo "all done" | tee -a logs/train.log
LOOP

tmux new-session -d -s train "bash logs/train-loop.sh"
tmux new-session -d -s backup \
  "python3 -m telugu_llm.pretrain.backup --run $RUN --repo $REPO 2>&1 | tee -a logs/backup.log"
echo "started: tmux sessions 'train' and 'backup'; logs in logs/train.log and logs/backup.log"
