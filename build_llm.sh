#!/usr/bin/env bash
set -euo pipefail

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
if [ ! -d "$CUDA_HOME" ]; then
    CUDA_HOME="/usr/local/cuda"
fi
export PATH="$CUDA_HOME/bin:$PATH"

ARCH="${LLM_ARCH:-native}"
PRECISION_FLAG=""
OUT="puffer_llm"
SRC="llm/llm_main.cu"
EXTRA_FLAGS=""

for arg in "$@"; do
    case "$arg" in
        --float) PRECISION_FLAG="-DLLM_PRECISION_FLOAT" ;;
        --out=*) OUT="${arg#--out=}" ;;
        --src=*) SRC="${arg#--src=}" ;;
        --arch=*) ARCH="${arg#--arch=}" ;;
        *) EXTRA_FLAGS="$EXTRA_FLAGS $arg" ;;
    esac
done

echo "Compiling $SRC -> $OUT (arch=$ARCH ${PRECISION_FLAG:-bf16})..."
nvcc -O3 -arch="$ARCH" -std=c++17 \
    -Illm -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" \
    $PRECISION_FLAG $EXTRA_FLAGS \
    --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
    "$SRC" -o "$OUT" \
    -L"$CUDA_HOME/lib64" -lcudart -lcublas -lcublasLt -lcurand -lm -lpthread

echo "Built: ./$OUT"
