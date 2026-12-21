#!/bin/bash
set -euo pipefail
CKPT="${1:?usage: eval_dev.sh <checkpoint.bin> [out.txt]}"
OUT="${2:-/tmp/eval_dev_last.txt}"
[ -f "$CKPT" ] || { echo "missing checkpoint: $CKPT" >&2; exit 1; }
exec 9>/tmp/gpu.lock
flock 9
cd /opt/bench
./crucible_nc4_puffer eval "$CKPT" --headless \
  --policy.hidden_size=256 --policy.num_layers=4 \
  --env.levels=/data/heldout_dev.bin --env.curriculum=none \
  --env.eval_repeats=1 --base.eval_episodes=4096 \
  --env.eval_out="$OUT" > /tmp/eval_dev.log 2>&1
awk '{w+=$4; d+=$5; a+=$6; st+=$7; n++} END{printf "dev_solve=%.4f death=%.4f abort=%.4f timeout=%.4f avg_steps=%.2f (n=%d)\n", w/n, d/n, a/n, (n-w-d-a)/n, st/n, n}' "$OUT"
