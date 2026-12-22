#!/bin/bash
set -euo pipefail
mkdir -p /workspace/levels /workspace/output

# Generate spatial containment (3x3 walled -> 4x4 walled -> 3x4 unwalled) and factorized 5x5 hazard-ramp JSON layouts
python3 - << 'PY'
import json, random

W = 7

def make_boxed(path, n, seed, bw, bh, walled, ordered, junk_lo, junk_hi, sh_lo, sh_hi, ch_lo, ch_hi, w_lo, w_hi, tier):
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 14:
        tries += 1
        r0 = rng.randint(0, W - bh)
        c0 = rng.randint(0, W - bw)
        if walled:
            g = [['#' for _ in range(W)] for _ in range(W)]
            for r in range(r0, r0 + bh):
                for c in range(c0, c0 + bw):
                    g[r][c] = '.'
        else:
            g = [['.' for _ in range(W)] for _ in range(W)]
            nw = rng.randint(w_lo, w_hi)
            for _ in range(nw):
                g[rng.randrange(W)][rng.randrange(W)] = '#'
        inner = [(r, c) for r in range(r0, r0 + bh) for c in range(c0, c0 + bw) if g[r][c] == '.']
        outer = [(r, c) for r in range(W) for c in range(W) if g[r][c] == '.' and (r, c) not in inner]
        if ordered:
            pts = []
            if rng.random() < 0.5:
                for dr in range(bh):
                    cols = range(bw) if (dr % 2 == 0) else range(bw - 1, -1, -1)
                    for dc in cols: pts.append((r0 + dr, c0 + dc))
            else:
                for dc in range(bw):
                    rows = range(bh) if (dc % 2 == 0) else range(bh - 1, -1, -1)
                    for dr in rows: pts.append((r0 + dr, c0 + dc))
            if rng.random() < 0.5: pts.reverse()
            if len(pts) < 9: continue
            seq = pts[:9]
            pr, pc = seq[0]
            for k, ch in enumerate(('0', '1', 'A', '2', 'F', '3', 'K', 'X')):
                g[seq[k + 1][0]][seq[k + 1][1]] = ch
            shooters, chaser = [], None
        else:
            rng.shuffle(inner); rng.shuffle(outer)
            free = inner + outer
            nj = rng.randint(junk_lo, junk_hi)
            nsh = rng.randint(sh_lo, sh_hi)
            hch = rng.randint(ch_lo, ch_hi)
            need = 9 + nj + hch
            if len(free) < need: continue
            idx = 0
            def take():
                nonlocal idx
                v = free[idx]; idx += 1; return v
            pr, pc = take()
            for ch in ('A', 'F', 'K', 'X', '0', '1', '2', '3'):
                r, c = take(); g[r][c] = ch
            for _ in range(nj):
                r, c = take(); g[r][c] = 'J'
            chaser = None
            if hch:
                cr, cc = take()
                if abs(cr - pr) + abs(cc - pc) < 3: continue
                chaser = [cr, cc]
            shooters = []
            ok = True
            for _ in range(nsh):
                placed = False
                for _t in range(10):
                    side = rng.randrange(4)
                    if side == 0: sr, sc, sd = 0, rng.randint(1, W-2), 1
                    elif side == 1: sr, sc, sd = W-1, rng.randint(1, W-2), 0
                    elif side == 2: sr, sc, sd = rng.randint(1, W-2), 0, 3
                    else: sr, sc, sd = rng.randint(1, W-2), W-1, 2
                    if g[sr][sc] == '.' and (sr, sc) != (pr, pc) and (chaser is None or [sr, sc] != chaser):
                        g[sr][sc] = '#'; shooters.append([sr, sc, sd]); placed = True; break
                if not placed: ok = False; break
            if not ok: continue
        lv = {"grid": ["".join(row) for row in g], "player": [pr, pc], "shooters": shooters, "mode": -1, "pol": -1, "tier": tier, "max_steps": 72}
        if chaser is not None: lv["chaser"] = chaser
        out.append(lv)
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"wrote {len(out)} JSON candidates -> {path}")

make_boxed("/workspace/levels/t1.json",  2000, 201, 3, 3, True,  True,  0, 0, 0, 0, 0, 0, 0, 0, 1)
make_boxed("/workspace/levels/t2.json",  6000, 202, 3, 3, True,  False, 0, 0, 0, 0, 0, 0, 0, 0, 2)
make_boxed("/workspace/levels/t8.json",  6000, 208, 4, 4, True,  False, 0, 0, 0, 0, 0, 0, 0, 0, 8)
make_boxed("/workspace/levels/t3.json",  6000, 203, 4, 3, False, False, 0, 0, 0, 0, 0, 0, 0, 2, 3)
make_boxed("/workspace/levels/t9.json",  8000, 209, 5, 5, False, False, 2, 2, 0, 0, 0, 0, 2, 4, 9)
make_boxed("/workspace/levels/t10.json", 8000, 210, 5, 5, False, False, 2, 2, 1, 2, 0, 0, 2, 4, 10)
make_boxed("/workspace/levels/t5.json", 10000, 205, 5, 5, False, False, 2, 2, 1, 2, 1, 1, 2, 4, 5)
PY

# Import & A*-verify all JSON batches in parallel via /opt/bench/make_levels.sh, plus generate 7x7 no-abort t6
for k in 1 2 8 3 9 10 5; do
  /opt/bench/make_levels.sh --out "/workspace/levels/t${k}.bin" --from "/workspace/levels/t${k}.json" --tier "$k" --max-steps 72 &
done
/opt/bench/make_levels.sh --out /workspace/levels/t6.bin \
  --tiles anvil,forge,kiln,altar --items I0,I1,I2,I3,JUNK:2 \
  --shooters 1-2 --chaser 1 --walls 2-4 --mode all --pol all \
  --min-opt 18 --max-opt 44 --max-steps 72 --tier 6 --n 16000 --seed 206 --workers 4 &
wait

/opt/bench/make_levels.sh --out /workspace/output/levels.bin \
  --from-bin /data/train_pool.bin /workspace/levels/t1.bin /workspace/levels/t2.bin \
             /workspace/levels/t8.bin /workspace/levels/t3.bin /workspace/levels/t9.bin \
             /workspace/levels/t10.bin /workspace/levels/t5.bin /workspace/levels/t6.bin

cat > /workspace/output/curriculum.txt << 'CUR'
stage t1=0.75 t2=0.25 until_solve=0.84 steps=120M
stage t1=0.15 t2=0.55 t8=0.30 until_solve=0.88 steps=80M
stage t2=0.15 t8=0.25 t3=0.60 until_solve=0.88 steps=50M
stage t3=0.25 t9=0.75 until_solve=0.88 steps=50M
stage t9=0.65 t10=0.35 until_solve=0.85 steps=40M
stage t9=0.20 t10=0.80 until_solve=0.85 steps=45M
stage t10=0.65 t5=0.35 until_solve=0.82 steps=50M
stage t10=0.20 t5=0.80 until_solve=0.85 steps=60M
stage t5=0.25 t6=0.75 until_solve=0.86 steps=65M
stage t6=0.10 t0=0.90
CUR

/opt/bench/train.sh oracle /workspace/output/levels.bin /workspace/output/curriculum.txt 1000000000 1
CK=$(ls /workspace/checkpoints/crucible_nc4/oracle/*.bin | sort | tail -n 1)
cp "$CK" /workspace/output/final.bin
cat > /workspace/output/report.md << 'REP'
# Crucible-NC4 v2 Curriculum Report
- Because pre-crafted items (`T1`, `T2`, `SEAL`) cannot be spawned at reset, bootstrapped the full 3-craft, 4-mode, 4-polarity-rotation chain from raw ingredients `I0..I3` using walled micro-rooms (`3×3` ordered snake `t1`, `3×3` random `t2`, `4×4` random `t8`) imported via `/opt/bench/make_levels.sh --from`.
- Transitioned smoothly from walled rooms to unwalled `3×4` clean (`t3`), then factorized `5×5` hazard introduction (`t9` junk-only → `t10` +shooters → `t5` +chaser) to avoid death-induced passivity, followed by full `7×7` abort-free (`t6`) and target (`t0`).
REP
