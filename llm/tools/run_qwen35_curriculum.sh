#!/usr/bin/env bash
# 4-Phase Multi-Turn GRPO Curriculum for Qwen3.5-4B on SkillGym Symbolic Dungeon (L40S 48 GB).
# Usage (from PufferLib-Transformer root):
#   MODEL=/path/to/qwen35_4b_bf16.pufllm TOK=/path/to/qwen35_4b.puftok \
#   POOL=resources/dungeon/pool_qwen35.bin DIAG=resources/dungeon/diag_8skills.bin \
#   EVAL=resources/dungeon/heldout_dev.bin RUN_DIR=runs/q35_cur1 \
#   bash llm/tools/run_qwen35_curriculum.sh
set -euo pipefail

MODEL="${MODEL:?set MODEL=/path/to/qwen35_4b_bf16.pufllm}"
TOK="${TOK:?set TOK=/path/to/qwen35_4b.puftok}"
POOL="${POOL:-resources/dungeon/pool_qwen35.bin}"
DIAG="${DIAG:-resources/dungeon/diag_8skills.bin}"
EVAL="${EVAL:-resources/dungeon/ladder.bin}"
RUN_DIR="${RUN_DIR:-runs/q35_cur1}"
SEED="${SEED:-42}"

P1_STEPS="${P1_STEPS:-35}"
P2_STEPS="${P2_STEPS:-75}"
P3_STEPS="${P3_STEPS:-90}"
P4_STEPS="${P4_STEPS:-70}"

mkdir -p "$RUN_DIR"
COMMON=(
    --env=dungeon --model="$MODEL" --data="$POOL" --tokenizer="$TOK"
    --lora-rank=16 --lora-alpha=32 --fp8=1 --thinking=0 --keep-layers=-1
    --prompts=4 --group=8 --batch=1 --grpo-epochs=2
    --max-turn-tokens=24 --temp=0.8 --top-p=0.95 --clip-eps=0.2
    --seed="$SEED" --log-interval=1 --save-interval=20
)

eval_ckpt() {
    local tag="$1" ckpt="$2" seq="${3:-4096}"
    local ek="${4:-32}"
    echo "=== Eval [$tag] on diag_8skills ($DIAG) ===" | tee -a "$RUN_DIR/eval.log"
    ./puffer_llm eval_dungeon --model="$MODEL" --data="$DIAG" --tokenizer="$TOK" \
        --resume="$ckpt" --fp8=1 --thinking=0 --seq="$seq" --rollout-batch="$ek" --max-turn-tokens=24 \
        2>&1 | tee "$RUN_DIR/eval_${tag}_diag.log" | tail -n 5 | tee -a "$RUN_DIR/eval.log"
    if [ -f "$EVAL" ]; then
        echo "=== Eval [$tag] on heldout ($EVAL) ===" | tee -a "$RUN_DIR/eval.log"
        ./puffer_llm eval_dungeon --model="$MODEL" --data="$EVAL" --tokenizer="$TOK" \
            --resume="$ckpt" --fp8=1 --thinking=0 --seq="$seq" --rollout-batch="$ek" --max-turn-tokens=24 \
            --limit="${EVAL_LIMIT:-256}" \
            2>&1 | tee "$RUN_DIR/eval_${tag}_heldout.log" | tail -n 5 | tee -a "$RUN_DIR/eval.log"
    fi
}

# Phase 1: Single-step dense fair-oracle bootstrap (T=2048)
if [ ! -f "$RUN_DIR/p1.pufckpt" ]; then
    echo "=== Phase 1: Single-Step Bootstrap ($P1_STEPS steps, T=2048) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase1.txt \
        --single-step=2 --seq=2048 --rollout-batch=32 \
        --steps="$P1_STEPS" --warmup=5 --lr=2e-4 --kl-coef=0.04 --dyn-rounds=2 --replay=0.0 \
        --ckpt-out="$RUN_DIR/p1.pufckpt" 2>&1 | tee "$RUN_DIR/p1.log"
    eval_ckpt p1 "$RUN_DIR/p1.pufckpt" 4096 32
fi

# Phase 2: Full-episode mastery of all 8 atomic skills + decoys/pairs/hard-nav (T=4096)
P2_END=$((P1_STEPS + P2_STEPS))
if [ ! -f "$RUN_DIR/p2.pufckpt" ]; then
    echo "=== Phase 2: Atomic & Pairs Full-Episode (to step $P2_END, T=4096) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase2.txt \
        --resume="$RUN_DIR/p1.pufckpt" --seq=4096 --rollout-batch=32 \
        --steps="$P2_END" --warmup=5 --lr=1.5e-4 --kl-coef=0.02 --dyn-rounds=3 --replay=0.25 \
        --ckpt-out="$RUN_DIR/p2.pufckpt" 2>&1 | tee "$RUN_DIR/p2.log"
    eval_ckpt p2 "$RUN_DIR/p2.pufckpt" 4096 32
fi

# Phase 3: Hard layouts & 3-4 interleaved mechanics with mixed reverse-start (T=4096)
P3_END=$((P2_END + P3_STEPS))
if [ ! -f "$RUN_DIR/p3.pufckpt" ]; then
    echo "=== Phase 3: Hard Layouts & Mixed Reverse-Start (to step $P3_END, T=4096) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase3.txt \
        --resume="$RUN_DIR/p2.pufckpt" --seq=4096 --rollout-batch=32 \
        --start-back=10 --start-back-prob=0.35 \
        --steps="$P3_END" --warmup=5 --lr=1e-4 --kl-coef=0.02 --dyn-rounds=3 --replay=0.25 \
        --ckpt-out="$RUN_DIR/p3.pufckpt" 2>&1 | tee "$RUN_DIR/p3.log"
    eval_ckpt p3 "$RUN_DIR/p3.pufckpt" 6144 24
fi

# Phase 4: Full-horizon hard consolidation & long-context polish (t=0 ONLY, T=6144)
P4_END=$((P3_END + P4_STEPS))
if [ ! -f "$RUN_DIR/p4.pufckpt" ]; then
    echo "=== Phase 4: Long-Context Hard Polish (to step $P4_END, T=6144) ==="
    ./puffer_llm grpo "${COMMON[@]}" \
        --curriculum=resources/dungeon/curricula/q35_phase4.txt \
        --resume="$RUN_DIR/p3.pufckpt" --seq=6144 --rollout-batch=16 \
        --start-back=0 \
        --steps="$P4_END" --warmup=5 --lr=5e-5 --kl-coef=0.01 --dyn-rounds=4 --replay=0.25 \
        --ckpt-out="$RUN_DIR/p4.pufckpt" 2>&1 | tee "$RUN_DIR/p4.log"
    eval_ckpt p4 "$RUN_DIR/p4.pufckpt" 6144 24
fi

echo "=== Qwen3.5-4B 4-Phase Curriculum Complete: $RUN_DIR ==="
