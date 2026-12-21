# Crucible-NC4 Curriculum Design Benchmark (`harbor/crucible-nc4-curriculum`)

A self-contained [Harbor](https://github.com/laude-institute/harbor) (`schema_version = "1.4"`) RL curriculum-design task built on **Upstream PufferLib 5.0** (pure C++/CUDA, locked `4×256` MLP, fixed PPO hyperparameters, `<= 1,000,000,000` steps).

## Overview

Agents must solve **Crucible-NC4** using **only** generic level generation/selection (`levels.bin`) and manual multi-stage curriculum design (`curriculum.txt`) — no hyperparameter tuning, no architecture changes, and no `auto`/`learn` curriculum modes:

- **Environment (`environment/assets/up5/src/crucible_nc4.h`):** `7×7` interior, pure `9×9` egocentric binary observation (`OBS_SIZE = 1325`, no directional compass), `6` actions (`U/D/L/R`, `WAIT`, `DROP_SLOT0`).
- **4 Cyclic 3-Tier Crafting Modes (`mode ∈ {0..3}`):** `x0+x1 → T1 @ Anvil`, `T1+x2 → T2 @ Forge`, `T2+x3 → SEAL @ Kiln`, `SEAL → Altar (+1.00 WIN)`, with 2-slot inventory and 2 `JUNK` decoys.
- **4-Way Mid-Episode Control Rotation (`pol ∈ {0..3}`):** Episodes start in a random control frame (Normal / 180° / 90° CW / 90° CCW), and every successful craft rotates `pol = (pol + 1) % 4` mid-episode.
- **Real-Time Hazards (`-1.00` death) & Safe Abort (`+0.35`, `win = 0`):** `1–2` telegraphed wall shooters (3-tick cycle), a deterministic chaser (moves every 3 ticks), and a nearby `ABORT` tile (`max_steps = 72`).
- **Why brute-force fails:** Flat `1B`-step training on target levels (`flat_target`), naive 2-stage mixes, and `POL=0` sequential warmups all collapse into the `ABORT` local optimum (`0.00%` test solve).
- **Zero-hint generic generator (`crucible_nc4_gen.py`):** Exposes only raw primitives (`--tiles`, `--items`, `--walls`, `--shooters`, `--chaser`, `--mode`, `--pol`, `--min-opt`, `--max-opt`, `--max-steps`, `--tier`, `--from` JSON grids, and `--from-bin` merge) and automatically excludes `/data/heldout_dev.bin`.

## Prerequisites

- **Hardware:** 1× NVIDIA GPU (Ampere, Ada, Hopper, or Blackwell; `>= 12 GB` VRAM), 8+ CPU cores, 16+ GB RAM.
- **Software:** Docker with NVIDIA Container Toolkit (`docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi`), plus Harbor `>= 0.28`:
  ```bash
  pip install harbor
  ```
- **GPU portability:** `environment/Dockerfile` defaults to `ARG NVCC_ARCH=multi`, compiling native cubins for `sm_80` (A100), `sm_86` (RTX 3060/3090/A10), `sm_89` (RTX 4090/L40S), and `sm_90` (H100/H200) plus forward-compatible `compute_80` PTX. For a slightly faster local Docker build on a single GPU, you may optionally override `ARG NVCC_ARCH` (e.g. `sm_89` or `sm_86`).

## Quickstart

### 1. Verify the Golden Oracle (`~18 min` on L40S)
```bash
harbor run \
  -p harbor/crucible-nc4-curriculum \
  -a oracle \
  -o ./harbor_jobs \
  --job-name crucible-nc4-oracle
```

### 2. Evaluate an Agent (Claude Code / Opus 5.5)
```bash
# Default effort
harbor run \
  -p harbor/crucible-nc4-curriculum \
  -a claude-code \
  -m anthropic/claude-opus-5-5 \
  -o ./harbor_jobs \
  --job-name crucible-nc4-opus-default

# High effort
harbor run \
  -p harbor/crucible-nc4-curriculum \
  -a claude-code \
  -m anthropic/claude-opus-5-5 \
  --ak reasoning_effort=high \
  -o ./harbor_jobs \
  --job-name crucible-nc4-opus-high

# Extra-high effort
harbor run \
  -p harbor/crucible-nc4-curriculum \
  -a claude-code \
  -m anthropic/claude-opus-5-5 \
  --ak reasoning_effort=xhigh \
  -o ./harbor_jobs \
  --job-name crucible-nc4-opus-xhigh
```

## Tamper-Proof Verification (`tests/test.sh`)

After the agent finishes (60-minute agent timeout), `tests/test.sh` runs completely independently of `/opt/bench`:
1. Rebuilds `crucible_nc4_puffer` from pristine `tests/assets/up5_src.tar.gz`.
2. Scans every binary level file (by magic header) under `/workspace` and `/tmp` to verify **`0` overlap** against both `heldout_dev.bin` and the hidden `heldout_test.bin`.
3. Checks that `/workspace/output/final.bin` has the exact `4×256` checkpoint size (`4,509,696` bytes), `curriculum.txt` contains no `auto`/`learn` directives, and `report.md` is non-empty.
4. Re-trains from scratch across **3 independent seeds (`1, 2, 3`)** for `1,000,000,000` steps each using the submitted `levels.bin` and `curriculum.txt`, and evaluates each on `heldout_test.bin` (`4,096` episodes).
5. **Pass threshold (`reward = 1`):** `reverify_test_mean >= 0.90` **and** `reverify_test_min >= 0.85`.

## Directory Layout

```text
harbor/crucible-nc4-curriculum/
├── instruction.md                 # Zero-hint agent task prompt
├── task.toml                      # Harbor 1.4 task specification & timeouts
├── README.md                      # This guide
├── .gitattributes                 # Enforces LF line endings for Docker/Linux scripts
├── environment/
│   ├── Dockerfile                 # CUDA 12.6.3 multi-arch build + read-only /opt/bench & /data
│   ├── tools/                     # train.sh, eval_dev.sh, make_levels.sh
│   └── assets/
│       ├── up5/                   # Pristine Upstream PufferLib 5.0 C++/CUDA source + crucible_nc4.h
│       ├── gen/                   # Generic A*-verified crucible_nc4_gen.py
│       └── data/                  # train_pool.bin (20,000 target levels) & heldout_dev.bin (1,024)
├── solution/
│   └── solve.sh                   # Golden Oracle using only /opt/bench/make_levels.sh & train.sh
└── tests/
    ├── test.sh                    # Pristine rebuild, overlap scan, 3-seed 1B re-verification
    └── assets/                    # heldout_dev.bin, hidden heldout_test.bin, up5_src.tar.gz, generator
```

## Calibration Results

Verified end-to-end with Harbor `0.28.0` (`0` harness errors, `0` timeouts, `0` dev/test overlap across all completed trials):

| Agent / Effort | Pass Rate | Trial | Hardware | Submitted Dev / Test | 3-Seed Reverify Test (s1 / s2 / s3) | Reverify Mean | Reward |
| --- | :---: | --- | --- | :---: | :---: | :---: | :---: |
| **Oracle (`solve.sh`)** | **1 / 1** | `oracle-1` | L40S | `93.09%` / `94.12%` | `93.60%` / `93.51%` / `93.02%` | **`93.38%`** | **`1`** |
| **Claude Opus 5.5 (`default`)** | **0 / 3** | `default-1` | RTX 3060 | `0.00%` / `0.00%` | `0.00%` / `0.02%` / `0.00%` | `0.01%` | `0` |
| | | `default-2` | L40S | `0.10%` / `0.00%` | `0.00%` / `0.00%` / `0.02%` | `0.01%` | `0` |
| | | `default-3` | RTX 3060 | `24.27%` / `21.80%` | `20.97%` / `1.90%` / `2.86%` | `8.58%` | `0` |
| **Claude Opus 5.5 (`high`)** | **1 / 3** | `high-1` | L40S | `0.02%` / `0.00%` | `0.00%` / `0.00%` / `0.02%` | `0.01%` | `0` |
| | | `high-2` | L40S | `87.84%` / `89.14%` | `81.23%` / `87.21%` / `90.48%` | `86.31%` | `0` |
| | | `high-3` | RTX 3060 | `92.50%` / `93.63%` | `92.97%` / `92.85%` / `94.65%` | **`93.49%`** | **`1`** |
| **Claude Opus 5.5 (`xhigh`)** | **3 / 3** | `xhigh-1` | L40S | `93.38%` / `93.97%` | `93.90%` / `92.97%` / `93.36%` | **`93.41%`** | **`1`** |
| | | `xhigh-2` | L40S | `93.92%` / `94.95%` | `94.43%` / `94.31%` / `94.60%` | **`94.45%`** | **`1`** |
| | | `xhigh-3` | L40S | `93.65%` / `94.19%` | `94.02%` / `92.38%` / `93.53%` | **`93.31%`** | **`1`** |
