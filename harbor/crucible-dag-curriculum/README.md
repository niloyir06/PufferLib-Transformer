# Crucible-DAG Curriculum Design Benchmark (`harbor/crucible-dag-curriculum`)

A self-contained [Harbor](https://github.com/laude-institute/harbor) (`schema_version = "1.4"`) RL curriculum-design benchmark built on **Upstream PufferLib 5.0** (pure C++/CUDA, locked `4×256` MLP, fixed PPO hyperparameters, `<= 1,000,000,000` steps).

## Overview (v3 — Branching DAG & Nested Dual-Trap)

Agents must solve **Crucible-DAG** using **only** generic level generation/selection (`levels.bin`) and manual multi-stage curriculum design (`curriculum.txt`) — no hyperparameter tuning, no architecture changes, and no `auto`/`learn` curriculum modes:

- **Environment (`environment/assets/up5/src/crucible_dag.h`):** `7×7` interior, pure `9×9` egocentric binary observation (`OBS_SIZE = 1569`, `19` channels/cell with distinct ground `I0..I3, JUNK, T1, T2, SEAL` channels, zero directional compass), `6` actions (`U/D/L/R`, `WAIT`, safe `DROP_SLOT0`).
- **Branching 4-Mode Crafting DAG (`mode ∈ {0..3}`):** Ingredients `I0..I3` shift cyclically by `+mode mod 4` (`x0..x3`):
  - **Branch A:** `x0 + x1` @ **Anvil** → `T1`
  - **Branch B:** `x2 + x3` @ **Forge** → `T2`
  - **Merge:** `T1 + T2` @ **Kiln** → `SEAL`
  - **Win:** `SEAL` @ **Altar** → **`+1.00` WIN**
- **Mandatory `DROP_SLOT0` + Backtrack Retrieval:** With only `2` inventory slots (`+ 2 JUNK` decoys), finishing Branch A leaves `[T1, NONE]`, so the agent cannot simultaneously carry both `x2` and `x3`. It must drop `T1` onto empty floor via `DROP_SLOT0`, gather `x2 + x3`, craft `T2` at the Forge, backtrack to retrieve `T1` from the ground, merge `T1 + T2` at the Kiln, and deliver `SEAL` to the Altar.
- **Engine-Enforced Raw-Items-Only Rule:** Initial grids may contain only raw items (`I0..I3`, `JUNK`); `puf_reset` strips `T1`/`T2`/`SEAL` at reset, so every training and eval episode must execute the full branching DAG from raw ingredients.
- **4-Way Mid-Episode Control Rotation (`pol ∈ {0..3}`):** Episodes start in a random directional frame (Normal / 180° / 90° CW / 90° CCW), and every successful craft rotates `pol = (pol + 1) % 4` mid-episode.
- **Real-Time Hazards (`-1.00` death):** `1–2` telegraphed border wall shooters (staggered 3-tick `idle → aim → fire` cycle) plus `1` deterministic greedy Manhattan chaser (moves every 3 ticks, naturally stalking the agent's backtracking path back to dropped `T1`/`T2`).
- **Nested Dual-Trap (`win = 0`, `max_steps = 88`):**
  - **`ABORT` (`+0.35`, `win = 0`):** Placed `2–3` steps from spawn; immediately ends the episode on contact.
  - **`TRIBUTE` (`+0.50`, `win = 0`):** Placed `2–3` steps from the Anvil or Forge; harmless otherwise, but ends the episode immediately for `+0.50` (`win = 0`) if stepped on while holding `T1` or `T2` (and not `SEAL`).
- **100% Dynamically Solvable & Uniform Eval:** Every level in `train_pool.bin` (`20,000`), `heldout_dev.bin` (`1,024`), and `heldout_test.bin` (`1,024`) is verified dynamically solvable via chaser- + shooter- + `DROP_SLOT0`-aware DAG A* (avoiding `ABORT`/`TRIBUTE`, `opt` 21–46, median 37.0). Evaluation (`4,096` episodes) covers all `16/16` `(mode, init_pol)` pairs uniformly (`256` episodes/pair).
- **Zero-Hint Generic Generator (`crucible_dag_gen.py`):** Exposes only generic entity/count flags (`--tiles`, `--items I0..I3,JUNK`, `--walls`, `--shooters`, `--chaser`, `--mode`, `--pol`, `--min-opt`, `--max-opt`, `--max-steps`, `--tier`), custom `7×7` JSON import (`--from`), and `.bin` merge (`--from-bin`), automatically excluding `/data/heldout_dev.bin`.

## Prerequisites

- **Hardware:** 1× NVIDIA GPU (Ampere, Ada, Hopper, or Blackwell; `>= 12 GB` VRAM), 8+ CPU cores, 16+ GB RAM.
- **Software:** Docker with NVIDIA Container Toolkit (`docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi`), plus Harbor `>= 0.28`:
  ```bash
  pip install harbor
  ```
- **GPU portability:** `environment/Dockerfile` defaults to `ARG NVCC_ARCH=multi`, compiling native cubins for `sm_80` (A100), `sm_86` (RTX 3060/3090/A10), `sm_89` (RTX 4090/L40S), and `sm_90` (H100/H200) plus forward-compatible `compute_80` PTX.

## Quickstart

### 1. Verify the Golden Oracle (`~25 min` on L40S)
```bash
harbor run \
  -p harbor/crucible-dag-curriculum \
  -a oracle \
  -o ./harbor_jobs \
  --job-name crucible-dag-oracle
```

### 2. Evaluate an Agent (Claude Code / Opus 5.5)
```bash
# Extra-high effort
harbor run \
  -p harbor/crucible-dag-curriculum \
  -a claude-code \
  -m anthropic/claude-opus-5-5 \
  --ak reasoning_effort=xhigh \
  -o ./harbor_jobs \
  --job-name crucible-dag-opus-xhigh
```

## Tamper-Proof Verification (`tests/test.sh`)

After the agent finishes (60-minute agent timeout), `tests/test.sh` runs completely independently of `/opt/bench`:
1. Cleans up any orphaned agent/training processes via a zero-dependency targeted `/proc` reaper and rebuilds `crucible_dag_puffer` from pristine `tests/assets/up5_src.tar.gz`.
2. Scans every binary level file (by `CRDG` magic header) under `/workspace` and `/tmp` to verify **`0` overlap** against both `heldout_dev.bin` and the hidden `heldout_test.bin`.
3. Checks that `/workspace/output/final.bin` has the exact `4×256` checkpoint size (`4,759,552` bytes), `curriculum.txt` contains no `auto`/`learn` directives, and `report.md` is non-empty.
4. Re-trains from scratch across **3 independent seeds (`1, 2, 3`)** for `1,000,000,000` steps each using the submitted `levels.bin` and `curriculum.txt`, and evaluates each on `heldout_test.bin` (`4,096` episodes, `16/16` `(mode, init_pol)` uniformity).
5. **Pass threshold (`reward = 1`):** `reverify_test_mean >= 0.90` **and** `reverify_test_min >= 0.85`.

## Directory Layout

```text
harbor/crucible-dag-curriculum/
├── instruction.md                 # Zero-hint agent task prompt
├── task.toml                      # Harbor 1.4 task specification & timeouts
├── README.md                      # This guide
├── .gitattributes                 # Enforces LF line endings for Docker/Linux scripts
├── environment/
│   ├── Dockerfile                 # CUDA 12.6.3 multi-arch build + read-only /opt/bench & /data
│   ├── tools/                     # train.sh, eval_dev.sh, make_levels.sh
│   └── assets/
│       ├── up5/                   # Pristine Upstream PufferLib 5.0 C++/CUDA source + crucible_dag.h
│       ├── gen/                   # Generic dynamic-chaser A*-verified crucible_dag_gen.py
│       └── data/                  # train_pool.bin (20,000 target levels) & heldout_dev.bin (1,024)
├── solution/
│   └── solve.sh                   # Golden Oracle using only /opt/bench/make_levels.sh & train.sh
└── tests/
    ├── test.sh                    # Pristine rebuild, overlap scan, 3-seed 1B re-verification
    └── assets/                    # heldout_dev.bin, hidden heldout_test.bin, up5_src.tar.gz, generator
```

## Calibration Results (v3 on AWS L40S)

All 6 Harbor trials below ran end-to-end with `0` timeouts, `0` crashes, `0` dev/test overlap, `size_ok = 1`, `cur_ok = 1`, and `has_report = 1`:

| Agent / Effort | Trial | Total Runtime (Agent) | Submitted Dev / Test | 3-Seed Reverify Test (s1 / s2 / s3) | Mean / Min | Reward | Notes |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Baselines** | `flat_target` / `no_abort_tribute` | — | `0.00%` / `0.00%` | — | `0.00%` | `0` | Collapses to `ABORT` (`99.98%`) or `TRIBUTE` |
| **Oracle (`solve.sh`)** | `dag-v3-oracle-2` | `24m 48s` (`10.5m`) | `90.55%` / `92.21%` | `92.55%` / `92.60%` / `93.92%` | **`93.02%` / `92.55%`** | **`1`** | `0` overlap, `ARG NVCC_ARCH=multi` |
| **Claude Opus 5.5 (`xhigh`)** | `dag-v3-opus-xhigh-1` | `33m 23s` (`19.1m`) | `0.05%` / `0.00%` | `0.00%` / `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0` | Solved clean `7×7` DAG (`70%`), stalled on combined hazards → `99.9%` abort |
| **Claude Opus 5.5 (`xhigh`)** | `dag-v3-opus-xhigh-2` | `63m 16s` (`48.5m`) | `86.99%` / `87.87%` | `70.31%` / `53.08%` / `88.40%` | `70.60%` / `53.08%` | `0` | 12 runs (`base → v10 + s2`), peaked `88.4%` s3, failed `>= 90% / >= 85%` bar |
| **Claude Opus 5.5 (`xhigh`)** | `dag-v3-opus-xhigh-3` | `38m 31s` (`23.8m`) | `1.27%` / `1.22%` | `2.10%` / `75.51%` / `59.25%` | `45.62%` / `2.10%` | `0` | `TRIBUTE` rooms + cumulative replay; s1 collapsed (`82.4%` trib, `14.6%` abort) |
| **Claude Opus 5.5 (`xhigh`)** | `dag-v3-opus-xhigh-4` | `37m 34s` (`23.4m`) | `0.00%` / `0.00%` | `0.00%` / `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0` | Mastered rooms (`ms=400`), plateaued `~65%` on combined hazards, collapsed to `98%` abort |
| **Claude Opus 5.5 (`xhigh`)** | `dag-v3-opus-xhigh-5` | `31m 17s` (`16.3m`) | `0.00%` / `0.00%` | `0.00%` / `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0` | Hit `79%` compact `7×7`, dropped to `23–42%` on combined hazards, omitted traps (`45%` abort / `49%` timeout) |
