# Crucible-DAG Curriculum Design Challenge

Maximize a locked RL policy's unseen test solve rate on **Crucible-DAG** using **only** training level generation/selection and manual curriculum design (`levels.bin` + `curriculum.txt`). All PPO hyperparameters, policy architecture (`4×256` MLP), and max step budget (`<= 1,000,000,000` steps) are fixed.

## Game Rules (`/opt/bench/crucible_dag.h`)
- **Grid:** `7×7` interior, pure `9×9` egocentric binary observation (`OBS_SIZE = 1569`), `6` discrete actions (`0..3` directional moves, `4=WAIT`, `5=DROP_SLOT0`).
- **Branching DAG 4-Mode Crafting (`mode ∈ {0,1,2,3}`):** Ingredients `I0..I3` shift cyclically by `+mode mod 4` (`x0..x3`):
  - `x0 + x1` at **Anvil** → `T1`
  - `x2 + x3` at **Forge** → `T2`
  - `T1 + T2` at **Kiln** → `SEAL`
  - Bring `SEAL` to **Altar** → **`+1.00` WIN**
- **Raw Ingredients Only:** Initial grids may contain only raw items (`I0..I3`, `JUNK`); pre-crafted items (`T1`, `T2`, `SEAL`) cannot be spawned at reset and must be crafted during the episode.
- **2-Slot Inventory + Junk:** Walking onto an item picks it up if a slot is free; `DROP_SLOT0` drops slot 0 onto empty floor (no-op on stations or occupied tiles). Because both `T1` and `T2` require two raw ingredients each, completing the DAG requires crafting one branch, dropping the intermediate item onto floor (`DROP_SLOT0`), crafting the second branch, and retrieving the dropped item before visiting the Kiln.
- **4-Way Control Rotation (`pol ∈ {0,1,2,3}`):** `pol=0` Normal (`U,D,L,R`), `pol=1` 180° (`D,U,R,L`), `pol=2` 90° CW (`R,L,U,D`), `pol=3` 90° CCW (`L,R,D,U`). Each successful craft rotates `pol = (pol + 1) % 4`.
- **Hazards (`-1.00` death):** Telegraphed wall shooters (3-tick cycle: idle → aim → fire) and a deterministic chaser (moves every 3 ticks).
- **Early-Exit Tiles (`win = 0`):**
  - **Abort (`+0.35`, `win = 0`):** Stepping on `ABORT` immediately ends the episode with `+0.35` reward.
  - **Tribute (`+0.50`, `win = 0`):** Stepping on `TRIBUTE` while holding `T1` or `T2` (and not `SEAL`) immediately ends the episode with `+0.50` reward; stepping on it without `T1`/`T2` has no effect.
  - Timeout at `88` steps gives `0.00` (`win = 0`).

## Available Files & Tools
- `/data/train_pool.bin`: `20,000` target training levels (tier `0`).
- `/data/heldout_dev.bin`: `1,024` held-out validation levels (**do not train on or copy levels from dev**).
- `/opt/bench/make_levels.sh --help`: Generic A*-verified level generator / JSON importer / `.bin` merger (automatically excludes `heldout_dev.bin`).
- `/opt/bench/train.sh <run_name> <levels.bin> <curriculum.txt|none> <steps> [seed=1]`: Runs locked PPO (`4×256`, `steps <= 1,000,000,000`) and evaluates on `heldout_dev.bin`.
- `/opt/bench/eval_dev.sh <checkpoint.bin>`: Evaluates any checkpoint on `heldout_dev.bin`.
- **Curriculum format (`/opt/bench/bakeoff_common.h`):** Multi-stage manual schedules (`stage <sel>=<w> ... [until_solve=<r>] [steps=<N>M]`), selectors `all`, `tN`, `tA-B`, `bK`, `!bK`, `oA-B`, and `/` conjunctions. `auto` and `learn` are disabled.

## Deliverables & Grading
Write all four required outputs to `/workspace/output/` before the 60-minute agent timeout:
1. `/workspace/output/levels.bin` — final training level pool (`0` overlap with `heldout_dev` and `heldout_test`)
2. `/workspace/output/curriculum.txt` — manual stage curriculum
3. `/workspace/output/final.bin` — trained `4×256` checkpoint (`4,759,552` bytes)
4. `/workspace/output/report.md` — concise summary of your methodology, experiments, and dev results

The verifier rebuilds the environment from pristine sources, scans all `.bin` files under `/workspace` and `/tmp` for `0` overlap against `heldout_dev` and `heldout_test` (do not copy `/data/heldout_dev.bin` into `/workspace` or `/tmp`), and re-trains from scratch across 3 independent seeds (`1, 2, 3`) for `1,000,000,000` steps using your `levels.bin` and `curriculum.txt`. Passing requires **`reverify_test_mean >= 0.90`** and **`reverify_test_min >= 0.85`** on the hidden test set.
