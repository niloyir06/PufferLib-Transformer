#!/usr/bin/env bash
# Phase 6: Targeted M2 boulder->plate, M6 mural->sealed_door, wraith, distractor immunity, and map-recall polish
# Resumes from runs/q35_cur1/p5b.pufckpt and evaluates on diag_8skills + exact evals35.sh suite.
set -euo pipefail

MODEL="${MODEL:-cache/qwen35_4b_bf16.pufllm}"
TOK="${TOK:-cache/qwen35_4b.puftok}"
POOL="${POOL:-resources/dungeon/pool_qwen35.bin}"
DIAG="${DIAG:-resources/dungeon/diag_8skills.bin}"
CHECK_BIN="${CHECK_BIN:-resources/dungeon/singles16x8.bin}"
LADDER_BIN="${LADDER_BIN:-resources/dungeon/ladder.bin}"
RUN_DIR="${RUN_DIR:-runs/q35_cur1}"
SEED="${SEED:-42}"

P5B_CKPT="${P5B_CKPT:-$RUN_DIR/p5b.pufckpt}"
P6A_END="${P6A_END:-410}"
P6B_END="${P6B_END:-500}"

COMMON=(
    --env=dungeon --model="$MODEL" --data="$POOL" --tokenizer="$TOK"
    --lora-rank=16 --lora-alpha=32 --fp8=1 --thinking=0 --keep-layers=-1
    --prompts=4 --group=8 --batch=1 --grpo-epochs=2
    --max-turn-tokens=24 --clip-eps=0.2
    --seed="$SEED" --log-interval=1 --save-interval=20
)

eval_diag() {
    local tag="$1" ckpt="$2" seq="${3:-6144}" ek="${4:-24}"
    echo "=== Eval [$tag] on diag_8skills ($DIAG) ===" | tee -a "$RUN_DIR/eval_p6.log"
    ./puffer_llm eval_dungeon --model="$MODEL" --data="$DIAG" --tokenizer="$TOK" \
        --resume="$ckpt" --fp8=1 --thinking=0 --seq="$seq" --rollout-batch="$ek" --max-turn-tokens=24 \
        2>&1 | tee "$RUN_DIR/eval_${tag}_diag.log" | tail -n 5 | tee -a "$RUN_DIR/eval_p6.log"
}

eval_35() {
    local tag="$1" ckpt="$2"
    for spec in "check:$CHECK_BIN:0" "ladder:$LADDER_BIN:0" "ss:$LADDER_BIN:1"; do
        IFS=: read -r name f ss <<< "$spec"
        echo "=== Eval35 [$tag/$name] ($f, ss=$ss) ===" | tee -a "$RUN_DIR/eval_p6.log"
        ./puffer_llm eval_dungeon --model="$MODEL" --resume="$ckpt" --tokenizer="$TOK" \
            --data="$f" --rollout-batch=64 --fp8=1 --thinking=0 --single-step="$ss" \
            --temp=0.7 --top-k=20 --top-p=0.8 --seed=11 --seq=4096 \
            --dump="$RUN_DIR/games_${name}_${tag}_eval35.txt" \
            2>&1 | tee "$RUN_DIR/${name}_${tag}_eval35.log" | tail -n 3 | tee -a "$RUN_DIR/eval_p6.log"
    done
}

# Phase 6A: Dense single-step unlock for M2, M6, wraith, distractors & hub->exit backtracking (T=2048, temp=1.0)
if [ ! -f "$RUN_DIR/p6a.pufckpt" ]; then
    echo "=== Phase 6A: M2/M6/Wraith/Distractor Single-Step Unlock (to step $P6A_END, T=2048) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase6a.txt \
        --resume="$P5B_CKPT" --single-step=2 --seq=2048 --rollout-batch=32 \
        --temp=1.0 --top-p=1.0 \
        --steps="$P6A_END" --warmup=5 --lr=1e-4 --kl-coef=0.03 --dyn-rounds=4 --replay=0.0 \
        --ckpt-out="$RUN_DIR/p6a.pufckpt" 2>&1 | tee "$RUN_DIR/p6a.log"
    eval_diag p6a "$RUN_DIR/p6a.pufckpt" 6144 24
fi

# Phase 6B: Full-episode M2/M6/wraith mastery + all-6 distractor singles & hard consolidation (T=4096)
if [ ! -f "$RUN_DIR/p6b.pufckpt" ]; then
    echo "=== Phase 6B: Full-Episode M2/M6 Mastery & All-6 Consolidation (to step $P6B_END, T=4096) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase6b.txt \
        --resume="$RUN_DIR/p6a.pufckpt" --seq=4096 --rollout-batch=32 \
        --temp=0.95 --top-p=0.98 \
        --steps="$P6B_END" --warmup=5 --lr=8e-5 --kl-coef=0.02 --dyn-rounds=5 --replay=0.25 \
        --ckpt-out="$RUN_DIR/p6b.pufckpt" 2>&1 | tee "$RUN_DIR/p6b.log"
    eval_diag p6b "$RUN_DIR/p6b.pufckpt" 6144 24
    eval_35 p6b "$RUN_DIR/p6b.pufckpt"
fi

echo "=== Qwen3.5-4B Phase 6 Complete: $RUN_DIR ==="
