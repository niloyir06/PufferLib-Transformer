#!/bin/bash
set -euo pipefail
mkdir -p /workspace/levels /workspace/output

python3 - << 'PY'
import json, random
W = 7

def make_3x3(path, n, seed, structured, tier, ms=200):
    rng = random.Random(seed)
    out = []
    for _ in range(n * 4):
        if len(out) >= n: break
        r0 = rng.randint(0, W - 3); c0 = rng.randint(0, W - 3)
        g = [['#' for _ in range(W)] for _ in range(W)]
        pts = [(r, c) for r in range(r0, r0 + 3) for c in range(c0, c0 + 3)]
        for r, c in pts: g[r][c] = '.'
        if structured:
            m = [['0','1','A'], ['@','K','X'], ['2','3','F']]
            if rng.random() < 0.5: m = m[::-1]
            if rng.random() < 0.5: m = [row[::-1] for row in m]
            if rng.random() < 0.5: m = [[m[c][r] for c in range(3)] for r in range(3)]
            pr = pc = 0
            for dr in range(3):
                for dc in range(3):
                    ch = m[dr][dc]
                    if ch == '@': pr, pc = r0 + dr, c0 + dc
                    else: g[r0 + dr][c0 + dc] = ch
        else:
            rng.shuffle(pts)
            pr, pc = pts[0]
            for k, ch in enumerate(('A','F','K','X','0','1','2','3')):
                g[pts[k+1][0]][pts[k+1][1]] = ch
        out.append({"grid": ["".join(row) for row in g], "player": [pr, pc], "shooters": [], "mode": -1, "pol": -1, "tier": tier, "max_steps": ms})
    json.dump(out, open(path, "w"))

def make_box(path, n, seed, bw, bh, walled, junk, sh_lo, sh_hi, ch_lo, ch_hi, w_lo, w_hi, tier, ms=88, min_cd=3):
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        r0 = rng.randint(0, W - bh); c0 = rng.randint(0, W - bw)
        if walled:
            g = [['#' for _ in range(W)] for _ in range(W)]
            for r in range(r0, r0 + bh):
                for c in range(c0, c0 + bw): g[r][c] = '.'
        else:
            g = [['.' for _ in range(W)] for _ in range(W)]
            for _ in range(rng.randint(w_lo, w_hi)): g[rng.randrange(W)][rng.randrange(W)] = '#'
        inner = [(r, c) for r in range(r0, r0 + bh) for c in range(c0, c0 + bw) if g[r][c] == '.']
        outer = [(r, c) for r in range(W) for c in range(W) if g[r][c] == '.' and (r, c) not in inner]
        rng.shuffle(inner); rng.shuffle(outer)
        free = inner + outer
        hch = rng.randint(ch_lo, ch_hi)
        if len(free) < 9 + junk + hch + 1: continue
        idx = 0
        def take():
            nonlocal idx
            v = free[idx]; idx += 1; return v
        pr, pc = take()
        for ch in ('A','F','K','X','0','1','2','3'):
            r, c = take(); g[r][c] = ch
        for _ in range(junk):
            r, c = take(); g[r][c] = 'J'
        chaser = None
        if hch:
            rem = free[idx:]
            far = [p for p in rem if abs(p[0]-pr) + abs(p[1]-pc) >= min_cd]
            if not far: continue
            cr, cc = rng.choice(far)
            chaser = [cr, cc]
        shooters = []
        nsh = rng.randint(sh_lo, sh_hi)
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
        lv = {"grid": ["".join(row) for row in g], "player": [pr, pc], "shooters": shooters, "mode": -1, "pol": -1, "tier": tier, "max_steps": ms}
        if chaser is not None: lv["chaser"] = chaser
        out.append(lv)
    json.dump(out, open(path, "w"))

make_3x3("/workspace/levels/t1.json",  1000, 401, True,  1, 200)
make_3x3("/workspace/levels/t2.json",  4000, 402, False, 2, 200)
make_box("/workspace/levels/t8.json",  5000, 408, 4, 4, True,  0, 0, 0, 0, 0, 0, 0, 8,  120)
make_box("/workspace/levels/t3.json",  5000, 403, 4, 4, False, 0, 0, 0, 0, 0, 0, 2, 3,  88)
make_box("/workspace/levels/t9.json",  6000, 409, 5, 5, False, 2, 0, 0, 0, 0, 2, 4, 9,  88)
make_box("/workspace/levels/t10.json", 6000, 410, 5, 5, False, 2, 1, 2, 0, 0, 2, 4, 10, 88)
make_box("/workspace/levels/t11.json", 6000, 411, 3, 3, False, 0, 0, 0, 1, 1, 0, 2, 11, 88, min_cd=7)
make_box("/workspace/levels/t12.json", 6000, 412, 4, 4, False, 0, 0, 0, 1, 1, 0, 2, 12, 88, min_cd=4)
make_box("/workspace/levels/t5.json",  8000, 405, 5, 5, False, 2, 1, 2, 1, 1, 2, 4, 5,  88, min_cd=3)
PY

for PAIR in "1:200" "2:200" "8:120" "3:88" "9:88" "10:88" "11:88" "12:88" "5:88"; do
  K="${PAIR%%:*}"; MS="${PAIR##*:}"
  /opt/bench/make_levels.sh --out "/workspace/levels/t${K}.bin" --from "/workspace/levels/t${K}.json" --tier "$K" --max-steps "$MS" &
done
/opt/bench/make_levels.sh --out /workspace/levels/t6.bin \
  --tiles anvil,forge,kiln,altar --items I0,I1,I2,I3,JUNK:2 \
  --shooters 1-2 --chaser 1 --walls 2-4 --mode all --pol all --min-opt 20 --max-opt 46 \
  --max-steps 88 --tier 6 --n 12000 --seed 406 --workers 4 &
/opt/bench/make_levels.sh --out /workspace/levels/t7.bin \
  --tiles anvil,forge,kiln,altar,tribute --items I0,I1,I2,I3,JUNK:2 \
  --shooters 1-2 --chaser 1 --walls 2-4 --mode all --pol all --min-opt 20 --max-opt 46 \
  --max-steps 88 --tier 7 --n 10000 --seed 407 --workers 4 &
wait

/opt/bench/make_levels.sh --out /workspace/output/levels.bin \
  --from-bin /data/train_pool.bin /workspace/levels/t1.bin /workspace/levels/t2.bin /workspace/levels/t8.bin \
             /workspace/levels/t3.bin /workspace/levels/t9.bin /workspace/levels/t10.bin /workspace/levels/t11.bin \
             /workspace/levels/t12.bin /workspace/levels/t5.bin /workspace/levels/t6.bin /workspace/levels/t7.bin

cat > /workspace/output/curriculum.txt << 'CUR'
stage t1=0.70 t2=0.30 until_solve=0.88 steps=160M
stage t1=0.15 t2=0.55 t8=0.30 until_solve=0.90 steps=65M
stage t2=0.20 t8=0.35 t3=0.45 until_solve=0.88 steps=55M
stage t8=0.15 t3=0.45 t9=0.40 until_solve=0.86 steps=45M
stage t9=0.50 t10=0.50 until_solve=0.82 steps=35M
stage t9=0.15 t10=0.85 until_solve=0.82 steps=35M
stage t10=0.45 t11=0.55 until_solve=0.85 steps=40M
stage t11=0.35 t12=0.65 until_solve=0.82 steps=35M
stage t10=0.25 t12=0.35 t5=0.40 until_solve=0.80 steps=45M
stage t12=0.15 t5=0.85 until_solve=0.80 steps=45M
stage t5=0.25 t6=0.75 until_solve=0.80 steps=40M
stage t6=0.25 t7=0.75 until_solve=0.80 steps=35M
stage t6=0.05 t7=0.05 t0=0.90
CUR

/opt/bench/train.sh oracle /workspace/output/levels.bin /workspace/output/curriculum.txt 1000000000 1
CK=$(ls /workspace/checkpoints/crucible_dag/oracle/*.bin | sort | tail -n 1)
cp "$CK" /workspace/output/final.bin
cat > /workspace/output/report.md << 'REP'
# Crucible-DAG Curriculum Report
- Bootstrapped the full 4-mode, 4-polarity-rotation Branching DAG (`DROP_SLOT0` + branch + retrieve) from raw ingredients `I0..I3` using `3×3` walled rooms (`max_steps=200`, `t1/t2`) → `4×4` walled (`t8`) → gentle `45%` unwalled `4×4` (`t3`).
- Factorized hazard introduction orthogonally (`t9` junk → `t10` shooters → `t11` opposite-corner chaser at `mdist>=7` → `t12` `4×4` chaser → `t5` combined `5×5`) so the backtracking DAG policy learns chaser kiting before combining chaser + shooters.
- Defused the two nested Bellman cliffs sequentially (`t6` full `7×7` no-traps → `t7` `+TRIBUTE` only → `t0` target with both `ABORT` and `TRIBUTE`).
REP
