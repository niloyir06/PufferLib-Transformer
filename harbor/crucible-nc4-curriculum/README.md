# Crucible-NC4 Curriculum Design Benchmark (`harbor/crucible-nc4-curriculum`)

A self-contained [Harbor](https://github.com/laude-institute/harbor) (`schema_version = "1.4"`) RL curriculum-design task built on **Upstream PufferLib 5.0** (pure C++/CUDA, locked `4×256` MLP, fixed PPO hyperparameters, `<= 1,000,000,000` steps).

## Overview (v2 — Fairness-Audited & Raw-Items-Only)

Agents must solve **Crucible-NC4** using **only** generic level generation/selection (`levels.bin`) and manual multi-stage curriculum design (`curriculum.txt`) — no hyperparameter tuning, no architecture changes, and no `auto`/`learn` curriculum modes:

- **Environment (`environment/assets/up5/src/crucible_nc4.h`):** `7×7` interior, pure `9×9` egocentric binary observation (`OBS_SIZE = 1487`, `18` channels/cell with distinct ground `T1/T2/SEAL` channels, zero directional compass), `6` actions (`U/D/L/R`, `WAIT`, safe `DROP_SLOT0`).
- **4 Cyclic 3-Tier Crafting Modes (`mode ∈ {0..3}`):** `x0+x1 → T1 @ Anvil`, `T1+x2 → T2 @ Forge`, `T2+x3 → SEAL @ Kiln`, `SEAL → Altar (+1.00 WIN)`, with 2-slot inventory and `2` `JUNK` decoys.
- **Engine-Enforced Raw-Items-Only Rule:** Initial grids may contain only raw items (`I0..I3`, `JUNK`); `puf_reset` strips any pre-crafted items (`T1`, `T2`, `SEAL`) at reset, so every training and eval episode must execute the full 3-craft chain from raw ingredients.
- **4-Way Mid-Episode Control Rotation (`pol ∈ {0..3}`):** Episodes start in a random control frame (Normal / 180° / 90° CW / 90° CCW), and every successful craft rotates `pol = (pol + 1) % 4` mid-episode.
- **Real-Time Hazards (`-1.00` death) & Safe Abort (`+0.35`, `win = 0`):** `1–2` telegraphed wall shooters (3-tick cycle), a deterministic chaser (moves every 3 ticks), and a nearby `ABORT` tile (`max_steps = 72`).
- **100% Dynamically Solvable & Uniform Eval:** Every level in `train_pool.bin` (`20,000`), `heldout_dev.bin` (`1,024`), and `heldout_test.bin` (`1,024`) is verified solvable by static + dynamic chaser-aware A* after placing `ABORT`. Evaluation (`4,096` episodes) covers all `16/16` `(mode, init_pol)` pairs uniformly (`256` episodes/pair).
- **Why brute-force & naive CLI fail:** Flat target training (`0.00%`) collapses to `ABORT`, and even `1B`-step short-`opt` hazard-free CLI curricula without custom spatial layouts (`cli_only_1b`) score `0.00%`.
- **Zero-hint generic generator (`crucible_nc4_gen.py`):** Exposes only raw primitives (`--tiles`, `--items I0,I1,I2,I3,JUNK`, `--walls`, `--shooters`, `--chaser`, `--mode`, `--pol`, `--min-opt`, `--max-opt`, `--max-steps`, `--tier`, `--from` JSON grids, and `--from-bin` merge) and automatically excludes `/data/heldout_dev.bin`.

## Prerequisites

- **Hardware:** 1× NVIDIA GPU (Ampere, Ada, Hopper, or Blackwell; `>= 12 GB` VRAM), 8+ CPU cores, 16+ GB RAM.
- **Software:** Docker with NVIDIA Container Toolkit (`docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi`), plus Harbor `>= 0.28`:
  ```bash
  pip install harbor
  ```
- **GPU portability:** `environment/Dockerfile` defaults to `ARG NVCC_ARCH=multi`, compiling native cubins for `sm_80` (A100), `sm_86` (RTX 3060/3090/A10), `sm_89` (RTX 4090/L40S), and `sm_90` (H100/H200) plus forward-compatible `compute_80` PTX.

## Quickstart

### 1. Verify the Golden Oracle (`~20 min` on L40S)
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
1. Cleans up any orphaned agent training processes (`pkill -9 -f crucible_nc4_puffer`) and rebuilds `crucible_nc4_puffer` from pristine `tests/assets/up5_src.tar.gz`.
2. Scans every binary level file (by magic header) under `/workspace` and `/tmp` to verify **`0` overlap** against both `heldout_dev.bin` and the hidden `heldout_test.bin`.
3. Checks that `/workspace/output/final.bin` has the exact `4×256` checkpoint size (`4,675,584` bytes), `curriculum.txt` contains no `auto`/`learn` directives, and `report.md` is non-empty.
4. Re-trains from scratch across **3 independent seeds (`1, 2, 3`)** for `1,000,000,000` steps each using the submitted `levels.bin` and `curriculum.txt`, and evaluates each on `heldout_test.bin` (`4,096` episodes, `16/16` `(mode, init_pol)` uniformity).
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
│       ├── gen/                   # Generic dynamic-chaser A*-verified crucible_nc4_gen.py
│       └── data/                  # train_pool.bin (20,000 target levels) & heldout_dev.bin (1,024)
├── solution/
│   └── solve.sh                   # Golden Oracle using only /opt/bench/make_levels.sh & train.sh
└── tests/
    ├── test.sh                    # Pristine rebuild, overlap scan, 3-seed 1B re-verification
    └── assets/                    # heldout_dev.bin, hidden heldout_test.bin, up5_src.tar.gz, generator
```

## Calibration Results (v2 on AWS L40S)

| Agent / Effort | Trial | Runtime | Submitted Dev / Test | 3-Seed Reverify Test (s1 / s2 / s3) | Reverify Mean | Reward | Notes |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Oracle (`solve.sh`)** | `v2-oracle-2` | `20m 32s` | `94.12%` / `95.17%` | `94.70%` / `93.53%` / `94.09%` | **`94.11%`** | **`1`** | `0` overlap, `ARG NVCC_ARCH=multi` |
| **Baselines** | `flat_target` / `cli_only_1b` | — | `0.00%` / `0.00%` | `0.00%` | `0.00%` | `0` | Raw-items-only blocks naive CLI |
| **Claude Opus 5.5 (`high`)** | `v2-high-1` | `79m 11s` | `93.75%` / `94.07%` | *(GPU err)*\* / `94.38%` / `94.46%` | — | `0` | Built winning corridor curriculum, timed out before `report.md` |
| **Claude Opus 5.5 (`xhigh`)** | `v2-xhigh-1` | `61m 10s` | — *(timeout)* | — | `0.00%` | `0` | `c1` hit `93.4%` s1, collapsed `54.8%` s2 / `0%` s3 |
| **Claude Opus 5.5 (`xhigh`)** | `v2-xhigh-2` | `82m 27s` | `95.75%` / `96.58%` | `96.46%` / *(GPU err)*\* / `96.09%` | — | `0` | Built winning corridor curriculum, timed out before `report.md` |
| **Claude Opus 5.5 (`xhigh`)** | `v2-xhigh-3` | `61m 11s` | — *(timeout)* | — | `0.00%` | `0` | `c2` hit `95.1%` 3-seed dev (`94.6/95.7/95.1`), timed out optimizing `c3–c5` |

*\*`v2-xhigh-2` and `v2-high-1` hit leftover-process GPU contention (`pkill` missing from minimal Ubuntu image) and clock-blind timeouts before restoring the 60-minute note in `instruction.md` and replacing `pkill` with a zero-dependency `/proc` reaper in `tests/test.sh`.*
