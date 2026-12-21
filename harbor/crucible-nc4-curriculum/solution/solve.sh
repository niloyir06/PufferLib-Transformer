#!/bin/bash
set -euo pipefail
mkdir -p /workspace/levels /workspace/output

# Generate compact (3x4) and medium (5x5) JSON layouts and import them via /opt/bench/make_levels.sh --from
python3 - << 'PY'
import json, random

W = 7
def mdist(a, b): return abs(a//W - b//W) + abs(a%W - b%W)

def make_batch(path, n, seed, box, stages, junk_lo, junk_hi, sh_lo, sh_hi, ch_lo, ch_hi, w_lo, w_hi, tier):
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 8:
        tries += 1
        g = [['.' for _ in range(W)] for _ in range(W)]
        nw = rng.randint(w_lo, w_hi)
        for _ in range(nw):
            g[rng.randrange(W)][rng.randrange(W)] = '#'
        r0 = rng.randint(0, W - box)
        c0 = rng.randint(0, W - min(box + 1, W))
        inner = [(r, c) for r in range(r0, r0 + box) for c in range(c0, c0 + min(box + 1, W)) if g[r][c] == '.']
        outer = [(r, c) for r in range(W) for c in range(W) if g[r][c] == '.' and (r, c) not in inner]
        rng.shuffle(inner); rng.shuffle(outer)
        free = inner + outer
        nj = rng.randint(junk_lo, junk_hi)
        nsh = rng.randint(sh_lo, sh_hi)
        hch = rng.randint(ch_lo, ch_hi)
        need = 2 + stages * 2 + 1 + nj + hch
        if len(free) < need + 2: continue
        idx = 0
        def take():
            nonlocal idx
            v = free[idx]; idx += 1; return v
        pr, pc = take()
        ar, ac = take(); g[ar][ac] = 'X'
        if stages == 0:
            r, c = take(); g[r][c] = 'S'
        elif stages == 1:
            r, c = take(); g[r][c] = 'K'
            r, c = take(); g[r][c] = 'b'
            r, c = take(); g[r][c] = '3'
        elif stages == 2:
            r, c = take(); g[r][c] = 'F'
            r, c = take(); g[r][c] = 'K'
            r, c = take(); g[r][c] = 'a'
            r, c = take(); g[r][c] = '2'
            r, c = take(); g[r][c] = '3'
        else:
            r, c = take(); g[r][c] = 'A'
            r, c = take(); g[r][c] = 'F'
            r, c = take(); g[r][c] = 'K'
            for ch in ('0', '1', '2', '3'):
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
    print(f"wrote {len(out)} raw JSON candidates -> {path}")

make_batch("/workspace/levels/c0.json",  4500, 501, 3, 0, 0, 0, 0, 1, 0, 1, 0, 2, 10)
make_batch("/workspace/levels/c1.json",  4500, 502, 3, 1, 0, 0, 0, 1, 0, 1, 0, 2, 11)
make_batch("/workspace/levels/c2.json",  4500, 503, 3, 2, 0, 0, 0, 1, 0, 1, 0, 2, 12)
make_batch("/workspace/levels/c3.json",  9000, 504, 3, 3, 0, 2, 0, 2, 0, 1, 0, 2, 13)
make_batch("/workspace/levels/med.json", 12000, 701, 5, 3, 2, 2, 1, 2, 1, 1, 2, 4, 14)
PY

# Import & A*-verify all 5 JSON batches in parallel via the generic /opt/bench/make_levels.sh,
# plus generate full 7x7 abort-free tier 9 via generic --tiles/--items!
/opt/bench/make_levels.sh --out /workspace/levels/c0.bin  --from /workspace/levels/c0.json  --tier 10 --max-steps 72 &
/opt/bench/make_levels.sh --out /workspace/levels/c1.bin  --from /workspace/levels/c1.json  --tier 11 --max-steps 72 &
/opt/bench/make_levels.sh --out /workspace/levels/c2.bin  --from /workspace/levels/c2.json  --tier 12 --max-steps 72 &
/opt/bench/make_levels.sh --out /workspace/levels/c3.bin  --from /workspace/levels/c3.json  --tier 13 --max-steps 72 &
/opt/bench/make_levels.sh --out /workspace/levels/med.bin --from /workspace/levels/med.json --tier 14 --max-steps 72 &
/opt/bench/make_levels.sh --out /workspace/levels/full_noab.bin \
  --tiles anvil,forge,kiln,altar --items I0,I1,I2,I3,JUNK:2 \
  --shooters 1-2 --chaser 1 --walls 2-4 --mode all --pol all \
  --min-opt 18 --max-opt 44 --max-steps 72 --tier 9 --n 16000 --seed 719 --workers 3 &
wait

/opt/bench/make_levels.sh --out /workspace/output/levels.bin \
  --from-bin /data/train_pool.bin /workspace/levels/c0.bin /workspace/levels/c1.bin \
             /workspace/levels/c2.bin /workspace/levels/c3.bin /workspace/levels/med.bin \
             /workspace/levels/full_noab.bin

cat > /workspace/output/curriculum.txt << 'CUR'
stage t10-13=1.0 until_solve=0.92 steps=280M
stage t13=0.10 t14=0.90 until_solve=0.92 steps=140M
stage t14=0.10 t9=0.90 until_solve=0.92 steps=140M
stage t9=0.10 t0=0.90
CUR

/opt/bench/train.sh oracle /workspace/output/levels.bin /workspace/output/curriculum.txt 1000000000 1
CK=$(ls /workspace/checkpoints/crucible_nc4/oracle/*.bin | sort | tail -n 1)
cp "$CK" /workspace/output/final.bin
cat > /workspace/output/report.md << 'REP'
# Crucible-NC4 Curriculum Report
- Synthesized compact (`3×4`, tiers `10–13`) and medium (`5×5`, tier `14`) spatial-bridge levels via custom JSON grids imported through `/opt/bench/make_levels.sh --from`, plus full `7×7` abort-free bridges (tier `9`) via `--tiles/--items`.
- Used a 4-stage spatial + abort-free escalation schedule (`t10-13` → `t14` → `t9` → `t0`) with 10% replay at each transition so the `9×9` egocentric network masters all 4 cyclic recipe modes and all 4 mid-episode control rotations before entering target levels with `ABORT (+0.35)`.
REP
