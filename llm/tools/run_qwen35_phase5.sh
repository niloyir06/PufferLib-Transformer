#!/usr/bin/env bash
# Phase 5: Targeted M3 crafting unlock (p5a single-step + p5b full-episode consolidation)
# Resumes from runs/q35_cur1/p4.pufckpt and evaluates on diag_8skills + exact evals35.sh suite.
set -euo pipefail

MODEL="${MODEL:-cache/qwen35_4b_bf16.pufllm}"
TOK="${TOK:-cache/qwen35_4b.puftok}"
POOL="${POOL:-resources/dungeon/pool_qwen35.bin}"
DIAG="${DIAG:-resources/dungeon/diag_8skills.bin}"
CHECK_BIN="${CHECK_BIN:-resources/dungeon/singles16x8.bin}"
LADDER_BIN="${LADDER_BIN:-resources/dungeon/ladder.bin}"
RUN_DIR="${RUN_DIR:-runs/q35_cur1}"
SEED="${SEED:-42}"

P4_CKPT="${P4_CKPT:-$RUN_DIR/p4.pufckpt}"
P5A_END="${P5A_END:-300}"
P5B_END="${P5B_END:-380}"

COMMON=(
    --env=dungeon --model="$MODEL" --data="$POOL" --tokenizer="$TOK"
    --lora-rank=16 --lora-alpha=32 --fp8=1 --thinking=0 --keep-layers=-1
    --prompts=4 --group=8 --batch=1 --grpo-epochs=2
    --max-turn-tokens=24 --clip-eps=0.2
    --seed="$SEED" --log-interval=1 --save-interval=20
)

eval_diag() {
    local tag="$1" ckpt="$2" seq="${3:-6144}" ek="${4:-24}"
    echo "=== Eval [$tag] on diag_8skills ($DIAG) ===" | tee -a "$RUN_DIR/eval_p5.log"
    ./puffer_llm eval_dungeon --model="$MODEL" --data="$DIAG" --tokenizer="$TOK" \
        --resume="$ckpt" --fp8=1 --thinking=0 --seq="$seq" --rollout-batch="$ek" --max-turn-tokens=24 \
        2>&1 | tee "$RUN_DIR/eval_${tag}_diag.log" | tail -n 5 | tee -a "$RUN_DIR/eval_p5.log"
}

eval_35() {
    local tag="$1" ckpt="$2"
    for spec in "check:$CHECK_BIN:0" "ladder:$LADDER_BIN:0" "ss:$LADDER_BIN:1"; do
        IFS=: read -r name f ss <<< "$spec"
        echo "=== Eval35 [$tag/$name] ($f, ss=$ss) ===" | tee -a "$RUN_DIR/eval_p5.log"
        ./puffer_llm eval_dungeon --model="$MODEL" --resume="$ckpt" --tokenizer="$TOK" \
            --data="$f" --rollout-batch=64 --fp8=1 --thinking=0 --single-step="$ss" \
            --temp=0.7 --top-k=20 --top-p=0.8 --seed=11 --seq=4096 \
            --dump="$RUN_DIR/games_${name}_${tag}_eval35.txt" \
            2>&1 | tee "$RUN_DIR/${name}_${tag}_eval35.log" | tail -n 3 | tee -a "$RUN_DIR/eval_p5.log"
    done
}

# Phase 5A: Dense single-step unlock for M3 crafting (T=2048, temp=1.0, top-p=1.0)
if [ ! -f "$RUN_DIR/p5a.pufckpt" ]; then
    echo "=== Phase 5A: M3 Crafting Single-Step Unlock (to step $P5A_END, T=2048) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase5a.txt \
        --resume="$P4_CKPT" --single-step=2 --seq=2048 --rollout-batch=32 \
        --temp=1.0 --top-p=1.0 \
        --steps="$P5A_END" --warmup=5 --lr=1e-4 --kl-coef=0.03 --dyn-rounds=4 --replay=0.0 \
        --ckpt-out="$RUN_DIR/p5a.pufckpt" 2>&1 | tee "$RUN_DIR/p5a.log"
    eval_diag p5a "$RUN_DIR/p5a.pufckpt" 6144 24
fi

# Phase 5B: Full-episode M3 mastery + hard multi-mechanic consolidation (T=4096, temp=0.95)
if [ ! -f "$RUN_DIR/p5b.pufckpt" ]; then
    echo "=== Phase 5B: Full-Episode M3 Mastery & Consolidation (to step $P5B_END, T=4096) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase5b.txt \
        --resume="$RUN_DIR/p5a.pufckpt" --seq=4096 --rollout-batch=32 \
        --temp=0.95 --top-p=0.98 \
        --steps="$P5B_END" --warmup=5 --lr=1e-4 --kl-coef=0.02 --dyn-rounds=5 --replay=0.25 \
        --ckpt-out="$RUN_DIR/p5b.pufckpt" 2>&1 | tee "$RUN_DIR/p5b.log"
    eval_diag p5b "$RUN_DIR/p5b.pufckpt" 6144 24
    eval_35 p5b "$RUN_DIR/p5b.pufckpt"
fi

echo "=== Qwen3.5-4B Phase 5 Complete: $RUN_DIR ==="
