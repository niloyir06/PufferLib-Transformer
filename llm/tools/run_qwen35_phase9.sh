#!/usr/bin/env bash
# Phase 9: Fixed-weight M2 + M4 lift with strong M3/M5/M6 & hard retention (anti-drift polish)
# Resumes from runs/q35_cur1/p8.pufckpt (step 610 -> 650) and evaluates on diag_8skills + exact evals35.sh suite.
set -euo pipefail

MODEL="${MODEL:-cache/qwen35_4b_bf16.pufllm}"
TOK="${TOK:-cache/qwen35_4b.puftok}"
POOL="${POOL:-resources/dungeon/pool_qwen35.bin}"
DIAG="${DIAG:-resources/dungeon/diag_8skills.bin}"
CHECK_BIN="${CHECK_BIN:-resources/dungeon/singles16x8.bin}"
LADDER_BIN="${LADDER_BIN:-resources/dungeon/ladder.bin}"
RUN_DIR="${RUN_DIR:-runs/q35_cur1}"
SEED="${SEED:-42}"

P8_CKPT="${P8_CKPT:-$RUN_DIR/p8.pufckpt}"
P9_END="${P9_END:-650}"

COMMON=(
    --env=dungeon --model="$MODEL" --data="$POOL" --tokenizer="$TOK"
    --lora-rank=16 --lora-alpha=32 --fp8=1 --thinking=0 --keep-layers=-1
    --prompts=4 --group=8 --batch=1 --grpo-epochs=2
    --max-turn-tokens=24 --clip-eps=0.2
    --seed="$SEED" --log-interval=1 --save-interval=20
)

eval_diag() {
    local tag="$1" ckpt="$2" seq="${3:-6144}" ek="${4:-24}"
    echo "=== Eval [$tag] on diag_8skills ($DIAG) ===" | tee -a "$RUN_DIR/eval_p9.log"
    ./puffer_llm eval_dungeon --model="$MODEL" --data="$DIAG" --tokenizer="$TOK" \
        --resume="$ckpt" --fp8=1 --thinking=0 --seq="$seq" --rollout-batch="$ek" --max-turn-tokens=24 \
        2>&1 | tee "$RUN_DIR/eval_${tag}_diag.log" | tail -n 5 | tee -a "$RUN_DIR/eval_p9.log"
}

eval_35() {
    local tag="$1" ckpt="$2"
    for spec in "check:$CHECK_BIN:0" "ladder:$LADDER_BIN:0" "ss:$LADDER_BIN:1"; do
        IFS=: read -r name f ss <<< "$spec"
        echo "=== Eval35 [$tag/$name] ($f, ss=$ss) ===" | tee -a "$RUN_DIR/eval_p9.log"
        ./puffer_llm eval_dungeon --model="$MODEL" --resume="$ckpt" --tokenizer="$TOK" \
            --data="$f" --rollout-batch=64 --fp8=1 --thinking=0 --single-step="$ss" \
            --temp=0.7 --top-k=20 --top-p=0.8 --seed=11 --seq=4096 \
            --dump="$RUN_DIR/games_${name}_${tag}_eval35.txt" \
            2>&1 | tee "$RUN_DIR/${name}_${tag}_eval35.log" | tail -n 3 | tee -a "$RUN_DIR/eval_p9.log"
    done
}

if [ ! -f "$RUN_DIR/p9.pufckpt" ]; then
    echo "=== Phase 9: M2/M4 Lift + Anti-Drift Retention Polish (to step $P9_END, T=4096) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase9.txt \
        --resume="$P8_CKPT" --seq=4096 --rollout-batch=32 \
        --temp=0.80 --top-p=0.95 \
        --steps="$P9_END" --warmup=5 --lr=3e-5 --kl-coef=0.02 --dyn-rounds=5 --replay=0.25 \
        --ckpt-out="$RUN_DIR/p9.pufckpt" 2>&1 | tee "$RUN_DIR/p9.log"
    eval_diag p9 "$RUN_DIR/p9.pufckpt" 6144 24
    eval_35 p9 "$RUN_DIR/p9.pufckpt"
fi

echo "=== Qwen3.5-4B Phase 9 Complete: $RUN_DIR ==="
