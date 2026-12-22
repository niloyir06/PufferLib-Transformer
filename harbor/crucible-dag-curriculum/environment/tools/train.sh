#!/bin/bash
set -euo pipefail
NAME="${1:?usage: train.sh <run_name> <levels.bin> <curriculum.txt|none> <steps> [seed=1]}"
LVL="${2:?missing levels.bin}"
CUR="${3:?missing curriculum.txt or none}"
STEPS="${4:?missing steps}"
SEED="${5:-1}"

if [ "$STEPS" -gt 1000000000 ] || [ "$STEPS" -le 0 ]; then
  echo "ERROR: steps must be in 1..1000000000 (got $STEPS)" >&2
  exit 1
fi
[ -f "$LVL" ] || { echo "ERROR: missing levels file $LVL" >&2; exit 1; }
if [ "$CUR" != "none" ]; then
  [ -f "$CUR" ] || { echo "ERROR: missing curriculum file $CUR" >&2; exit 1; }
  if grep -v '^\s*#' "$CUR" | grep -Eiq '(^|[[:space:]])(auto|learn)([[:space:]]|$)'; then
    echo "ERROR: auto/learn modes are disabled" >&2
    exit 1
  fi
fi

RUN_DIR="/workspace/runs/$NAME"
CKPT_DIR="/workspace/checkpoints"
LOG_DIR="/workspace/logs"
mkdir -p "$RUN_DIR" "$CKPT_DIR" "$LOG_DIR"
rm -rf "$CKPT_DIR/crucible_dag/$NAME"

exec 9>/tmp/gpu.lock
flock 9
T0=$(date +%s)
cd /opt/bench
./crucible_dag_puffer train \
  --base.run_id="$NAME" \
  --base.checkpoint_dir="$CKPT_DIR" \
  --base.log_dir="$LOG_DIR" \
  --base.seed="$SEED" --env.seed="$SEED" \
  --env.levels="$LVL" --env.curriculum="$CUR" \
  --policy.hidden_size=256 --policy.num_layers=4 \
  --train.total_timesteps="$STEPS" \
  --train.learning_rate=0.005 --train.anneal_lr=1 --train.min_lr_ratio=0.0 \
  --train.ent_coef=0.01 --train.anneal_ent_coef=1 --train.min_ent_coef_ratio=0.1 \
  --train.gamma=0.99 --train.gae_lambda=0.95 --train.replay_ratio=1.0 \
  --train.clip_coef=0.2 --train.vf_coef=2.0 --train.vf_clip_coef=0.2 \
  --train.max_grad_norm=1.0 --train.momentum=0.9 --train.minibatch_size=65536 --train.horizon=64 \
  --base.checkpoint_interval=999999 --base.eval_episodes=0 \
  > "$RUN_DIR/train.log" 2>&1
T1=$(date +%s)

CK=$(ls "$CKPT_DIR/crucible_dag/$NAME"/*.bin 2>/dev/null | sort | tail -n 1 || true)
[ -n "$CK" ] || { echo "ERROR: no checkpoint produced; check $RUN_DIR/train.log" >&2; exit 1; }

./crucible_dag_puffer eval "$CK" --headless \
  --policy.hidden_size=256 --policy.num_layers=4 \
  --env.levels=/data/heldout_dev.bin --env.curriculum=none \
  --env.eval_repeats=1 --base.eval_episodes=4096 \
  --env.eval_out="$RUN_DIR/dev.txt" > "$RUN_DIR/eval_dev.log" 2>&1

DEV_STR=$(awk '{w+=$4; d+=$5; a+=$6; tr+=$7; st+=$8; n++} END{printf "dev_solve=%.4f death=%.4f abort=%.4f tribute=%.4f timeout=%.4f avg_steps=%.2f (n=%d)", w/n, d/n, a/n, tr/n, (n-w-d-a-tr)/n, st/n, n}' "$RUN_DIR/dev.txt")
echo "Training finished: $NAME ($STEPS steps, seed=$SEED, $((T1-T0))s)"
echo "$DEV_STR"
echo "Checkpoint: $CK"
echo "Per-game dev results: $RUN_DIR/dev.txt"
