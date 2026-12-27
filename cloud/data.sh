#!/usr/bin/env bash
# Stage 7, step 2: build the pretraining data on the cloud machine (~1 hour).
#
#   bash cloud/data.sh
#
# Downloads every source from Hugging Face (~17 GB), cleans it, tokenizes it
# into data/pretrain/*.bin (~9 GB), then checks that the sources the 44M
# model was trained on came out token for token the same (same counts as
# cloud/expected_tokens.json, made from the laptop's data/pretrain/meta.json).
set -euo pipefail
W=${WORKERS:-$(nproc)}
OLD="te_wiki te_sangraha te_sangraha_extra en_simplewiki te_latn_sangraha"
NEW="te_sangraha_more te_latn_more"
mkdir -p logs

echo "== download"
python3 -m telugu_llm.data.download $OLD $NEW te_xlit

echo "== clean (older sources one process each, new ones one process per file)"
pids=()
for s in $OLD; do
  python3 -m telugu_llm.data.build_corpus clean --sources "$s" > "logs/clean-$s.log" 2>&1 &
  pids+=($!)
done
python3 -m telugu_llm.data.build_corpus clean --sources $NEW --workers "$W"
for p in "${pids[@]}"; do wait "$p"; done
cat logs/clean-*.log
rm -rf data/raw/te_sangraha_more    # 12 GB, can be downloaded again

echo "== tokenize ($W processes)"
python3 -m telugu_llm.pretrain.prepare --workers "$W" \
  $OLD te_romanized panchangam $NEW te_romanized_more panchangam_more

echo "== check"
python3 - <<'PY'
import json
got = json.load(open("data/pretrain/meta.json"))["tokens"]
want = json.load(open("cloud/expected_tokens.json"))
bad = {k: (v, got.get(k)) for k, v in want.items() if got.get(k) != v}
assert not bad, f"older sources differ from the laptop's: {bad}"
total = sum(c["train"] for c in got.values())
print(f"older sources match the laptop exactly; {total / 1e9:.2f}B training tokens in all")
for k, c in got.items():
    print(f"  {k:18s} {c['train']:>14,}")
PY
