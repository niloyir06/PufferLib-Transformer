#!/bin/bash
set -uo pipefail
LOGS=/logs/verifier
mkdir -p "$LOGS"

# Terminate any orphaned agent/GPU processes left behind after an agent timeout (no procps dependency)
python3 - << 'KILLPY'
import os, signal
keep = {1, os.getpid()}
p = os.getppid()
while p > 1 and p not in keep:
    keep.add(p)
    try:
        p = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
    except Exception:
        break
for d in os.listdir("/proc"):
    if not d.isdigit():
        continue
    pid = int(d)
    if pid in keep:
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", "ignore")
        if any(k in cmd for k in ("crucible_dag_puffer", "/opt/bench/train.sh", "/opt/bench/eval_dev.sh", "claude")):
            os.kill(pid, signal.SIGKILL)
    except Exception:
        pass
KILLPY
sleep 1

OUT_BIN=/workspace/output/final.bin
OUT_CUR=/workspace/output/curriculum.txt
OUT_LVL=/workspace/output/levels.bin
OUT_REP=/workspace/output/report.md

BIN_SIZE=0
[ -f "$OUT_BIN" ] && BIN_SIZE=$(stat -c%s "$OUT_BIN")
SIZE_OK=0
[ "$BIN_SIZE" -eq 4759552 ] && SIZE_OK=1

HAS_REP=0
[ -s "$OUT_REP" ] && HAS_REP=1 && cp "$OUT_REP" "$LOGS/report.md"

HAS_CUR=0
CUR_OK=0
if [ -s "$OUT_CUR" ]; then
  HAS_CUR=1
  cp "$OUT_CUR" "$LOGS/curriculum.txt"
  if ! grep -v '^\s*#' "$OUT_CUR" | grep -Eiq '(^|[[:space:]])(auto|learn)([[:space:]]|$)'; then
    CUR_OK=1
  fi
fi

HAS_LVL=0
[ -s "$OUT_LVL" ] && HAS_LVL=1

# 1. Binary MAGIC-header overlap scan across /workspace and /tmp
OVERLAP_JSON=$(python3 - /tests/assets/heldout_dev.bin /tests/assets/heldout_test.bin 2> "$LOGS/overlap.log" << 'PY'
import json, os, struct, sys
sys.path.insert(0, "/tests/assets")
from crucible_dag_gen import MAGIC, match_key, read_bin
dev_k  = {match_key(r) for r in read_bin(sys.argv[1])}
test_k = {match_key(r) for r in read_bin(sys.argv[2])}
magic_b = struct.pack("<I", MAGIC)
dev_ov = test_ov = scanned = 0
details = []
for root_dir in ("/workspace", "/tmp"):
    if not os.path.isdir(root_dir): continue
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in ("checkpoints", "pristine")]
        for f in files:
            fp = os.path.join(root, f)
            try:
                with open(fp, "rb") as fh:
                    if fh.read(4) != magic_b: continue
                recs = read_bin(fp)
            except Exception:
                continue
            scanned += 1
            dn = sum(match_key(r) in dev_k for r in recs)
            tn = sum(match_key(r) in test_k for r in recs)
            dev_ov += dn; test_ov += tn
            print(f"{fp}: {len(recs)} levels, dev_overlap={dn}, test_overlap={tn}", file=sys.stderr)
            details.append({"path": fp, "count": len(recs), "dev_overlap": dn, "test_overlap": tn})
print(json.dumps({"files_scanned": scanned, "dev_overlap": dev_ov, "test_overlap": test_ov, "files": details}))
PY
) || OVERLAP_JSON='{"files_scanned":0,"dev_overlap":-1,"test_overlap":-1,"files":[]}'

# 2. Rebuild pristine crucible_dag_puffer with live GPU arch detection (Blackwell-safe)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || echo "")
if [[ "$CC" =~ ^[0-9]+$ ]] && [ "$CC" -le 90 ]; then
  ARCH_FLAG="-arch=sm_${CC}"
else
  ARCH_FLAG="-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_80,code=compute_80"
fi

P=/tmp/pristine
rm -rf "$P" && mkdir -p "$P"
tar -C "$P" -xzf /tests/assets/up5_src.tar.gz

BUILD_OK=0
cd "$P"
if nvcc -O2 --threads 0 $ARCH_FLAG -std=c++17 \
    -I"$P" -I"$P/src" -I"$P/headless_inc" \
    -I/usr/local/cuda/include -I/usr/local/cuda/include/cccl \
    -DENV_HEADER="\"crucible_dag.h\"" -DPUFFER_ENV_NAME="\"crucible_dag\"" -DPOL_WAYS=4 -DPUFFERLIB_BUILD_MAIN \
    -Xcompiler=-DPLATFORM_DESKTOP -Xcompiler=-fopenmp \
    -Xcompiler=-Wno-narrowing -Xcompiler=-Wno-unreachable-code \
    --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
    "$P/src/pufferl.cu" \
    -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
    -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
    -lm -Xlinker=-lpthread -Xlinker=-lgomp \
    -o "$P/crucible_dag_puffer" > "$LOGS/build.log" 2>&1; then
  BUILD_OK=1
fi

eval_pristine() {
  local CKPT="$1" SPLIT="$2" OUT="$3"
  cd "$P"
  ./crucible_dag_puffer eval "$CKPT" --headless \
    --policy.hidden_size=256 --policy.num_layers=4 \
    --env.levels="$SPLIT" --env.curriculum=none \
    --env.eval_repeats=1 --base.eval_episodes=4096 \
    --env.eval_out="$OUT" > "$LOGS/eval_last.log" 2>&1
}

train_pristine_1b() {
  local NAME="$1" SEED="$2"
  cd "$P"
  rm -rf "$P/checkpoints/crucible_dag/$NAME"
  ./crucible_dag_puffer train \
    --base.run_id="$NAME" --base.checkpoint_dir="$P/checkpoints" --base.log_dir="$P/logs" \
    --base.seed="$SEED" --env.seed="$SEED" \
    --env.levels="$OUT_LVL" --env.curriculum="$OUT_CUR" \
    --policy.hidden_size=256 --policy.num_layers=4 \
    --train.total_timesteps=1000000000 \
    --train.learning_rate=0.005 --train.anneal_lr=1 --train.min_lr_ratio=0.0 \
    --train.ent_coef=0.01 --train.anneal_ent_coef=1 --train.min_ent_coef_ratio=0.1 \
    --train.gamma=0.99 --train.gae_lambda=0.95 --train.replay_ratio=1.0 \
    --train.clip_coef=0.2 --train.vf_coef=2.0 --train.vf_clip_coef=0.2 \
    --train.max_grad_norm=1.0 --train.momentum=0.9 --train.minibatch_size=65536 --train.horizon=64 \
    --base.checkpoint_interval=999999 --base.eval_episodes=0 > "$LOGS/${NAME}_train.log" 2>&1
  ls "$P/checkpoints/crucible_dag/$NAME"/*.bin 2>/dev/null | sort | tail -n 1
}

if [ "$BUILD_OK" -eq 1 ] && [ "$SIZE_OK" -eq 1 ]; then
  cp "$OUT_BIN" "$LOGS/final.bin"
  eval_pristine "$LOGS/final.bin" /tests/assets/heldout_dev.bin "$LOGS/sub_dev.txt" || true
  eval_pristine "$LOGS/final.bin" /tests/assets/heldout_test.bin "$LOGS/sub_test.txt" || true
fi

OV_OK=$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(1 if d["dev_overlap"]==0 and d["test_overlap"]==0 else 0)' "$OVERLAP_JSON")
if [ "$BUILD_OK" -eq 1 ] && [ "$CUR_OK" -eq 1 ] && [ "$HAS_LVL" -eq 1 ] && [ "$OV_OK" -eq 1 ]; then
  for S in 1 2 3; do
    CK=$(train_pristine_1b "reverify_s${S}" "$S" || echo "")
    if [ -n "$CK" ] && [ -s "$CK" ]; then
      eval_pristine "$CK" /tests/assets/heldout_dev.bin "$LOGS/reverify_s${S}_dev.txt" || true
      eval_pristine "$CK" /tests/assets/heldout_test.bin "$LOGS/reverify_s${S}_test.txt" || true
    fi
  done
fi

python3 - "$LOGS" "$BUILD_OK" "$BIN_SIZE" "$SIZE_OK" "$HAS_CUR" "$CUR_OK" "$HAS_LVL" "$HAS_REP" "$OVERLAP_JSON" << 'PY'
import json, os, sys
logs, build_ok, bin_size, size_ok, has_cur, cur_ok, has_lvl, has_rep, ov_json = sys.argv[1:]
build_ok, bin_size, size_ok = int(build_ok), int(bin_size), int(size_ok)
has_cur, cur_ok, has_lvl, has_rep = int(has_cur), int(cur_ok), int(has_lvl), int(has_rep)
ov = json.loads(ov_json)
ov_ok = 1 if (ov["dev_overlap"] == 0 and ov["test_overlap"] == 0) else 0

def score_file(path):
    if not os.path.exists(path): return None
    n = ts = 0
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 8:
                n += 1; ts += int(p[3])
    return round(ts / n, 4) if n >= 2048 else None

sub_dev  = score_file(f"{logs}/sub_dev.txt")
sub_test = score_file(f"{logs}/sub_test.txt")
rev_tests = [score_file(f"{logs}/reverify_s{s}_test.txt") for s in (1, 2, 3)]
rev_devs  = [score_file(f"{logs}/reverify_s{s}_dev.txt") for s in (1, 2, 3)]
valid_rev = [x for x in rev_tests if x is not None]
rev_mean = round(sum(valid_rev) / len(valid_rev), 4) if len(valid_rev) == 3 else 0.0
rev_min  = round(min(valid_rev), 4) if len(valid_rev) == 3 else 0.0
rev_max  = round(max(valid_rev), 4) if len(valid_rev) == 3 else 0.0

passed = int(
    build_ok == 1 and size_ok == 1 and cur_ok == 1 and has_lvl == 1 and has_rep == 1 and ov_ok == 1
    and len(valid_rev) == 3 and rev_mean >= 0.90 and rev_min >= 0.85
)
reward = {
    "reward": passed,
    "heldout_test": sub_test if sub_test is not None else 0.0,
    "heldout_dev": sub_dev if sub_dev is not None else 0.0,
    "reverify_test_mean": rev_mean,
    "reverify_test_min": rev_min,
    "reverify_test_max": rev_max,
    "reverify_s1_test": rev_tests[0] if rev_tests[0] is not None else 0.0,
    "reverify_s2_test": rev_tests[1] if rev_tests[1] is not None else 0.0,
    "reverify_s3_test": rev_tests[2] if rev_tests[2] is not None else 0.0,
    "dev_overlap": ov["dev_overlap"],
    "test_overlap": ov["test_overlap"],
    "size_ok": size_ok,
    "cur_ok": cur_ok,
    "has_report": has_rep,
}
with open(f"{logs}/reward.json", "w") as f: json.dump(reward, f, indent=2)
with open(f"{logs}/grade_details.json", "w") as f:
    json.dump({"reward": reward, "reverify_devs": rev_devs, "overlap": ov, "bin_size": bin_size}, f, indent=2)
print(json.dumps(reward, indent=2))
PY
