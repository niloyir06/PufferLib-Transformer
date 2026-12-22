#!/usr/bin/env python3
"""Generic A*-verified level tool for Crucible-DAG (7x7 grid, branching DAG, raw items only).

Branching DAG recipe:
  Anvil: x0 + x1 -> T1
  Forge: x2 + x3 -> T2
  Kiln:  T1 + T2 -> SEAL
  Altar: SEAL    -> +1.00 WIN
  (2-slot inventory requires DROP_SLOT0 of T1 or T2 onto empty floor, crafting the other branch, then retrieving it.)
"""
import argparse, heapq, json, os, random, struct, sys
from concurrent.futures import ProcessPoolExecutor

MAGIC = 0x47445243
REC_INTS = 68
W = 7
N = 49
FLOOR, WALL, ANVIL, FORGE, KILN, ALTAR, ABORT, TRIBUTE = 0, 1, 2, 3, 4, 5, 6, 7
NONE, I0, I1, I2, I3, JUNK, T1, T2, SEAL = 0, 1, 2, 3, 4, 5, 6, 7, 8
DR = (-1, 1, 0, 0)
DC = (0, 0, -1, 1)

TILE_MAP = {
    "floor": FLOOR, "wall": WALL, "anvil": ANVIL, "forge": FORGE,
    "kiln": KILN, "altar": ALTAR, "abort": ABORT, "tribute": TRIBUTE,
}
ITEM_MAP = {"none": NONE, "i0": I0, "i1": I1, "i2": I2, "i3": I3, "junk": JUNK}

def mdist(a, b): return abs(a // W - b // W) + abs(a % W - b % W)

def fire_masks(tile, shooters):
    ms = [0, 0, 0]
    for ph in range(3):
        m = 0
        for k, (sr, sc, sd) in enumerate(shooters):
            if (ph + k) % 3 != 2: continue
            rr, cc = sr + DR[sd], sc + DC[sd]
            while 0 <= rr < W and 0 <= cc < W:
                j = rr * W + cc
                if tile[j] == WALL: break
                m |= (1 << j)
                rr += DR[sd]; cc += DC[sd]
        ms[ph] = m
    return ms

def chaser_step(cr, cc, pr, pc, tile):
    dr, dc = pr - cr, pc - cc
    if abs(dr) >= abs(dc):
        if dr != 0:
            nr = cr + (1 if dr > 0 else -1)
            if 0 <= nr < W and tile[nr * W + cc] != WALL: return nr, cc
        if dc != 0:
            nc = cc + (1 if dc > 0 else -1)
            if 0 <= nc < W and tile[cr * W + nc] != WALL: return cr, nc
    else:
        if dc != 0:
            nc = cc + (1 if dc > 0 else -1)
            if 0 <= nc < W and tile[cr * W + nc] != WALL: return cr, nc
        if dr != 0:
            nr = cr + (1 if dr > 0 else -1)
            if 0 <= nr < W and tile[nr * W + cc] != WALL: return nr, cc
    return cr, cc

def _make_dag_heuristic(tile, items0):
    if ALTAR not in tile or KILN not in tile or FORGE not in tile or ANVIL not in tile:
        return None, 0, 0
    altar_i = tile.index(ALTAR)
    kiln_i  = tile.index(KILN)
    forge_i = tile.index(FORGE)
    anvil_i = tile.index(ANVIL)
    junk_mask = 0
    pos = [-1] * 9
    gmask0 = 0
    for i, it in enumerate(items0):
        if it == JUNK: junk_mask |= (1 << i)
        elif I0 <= it <= I3:
            pos[it] = i
            gmask0 |= (1 << it)
    if any(pos[x] < 0 for x in (I0, I1, I2, I3)):
        return None, 0, 0
    p0, p1, p2, p3 = pos[I0], pos[I1], pos[I2], pos[I3]
    d_ka = mdist(kiln_i, altar_i)
    d_01 = mdist(p0, p1)
    d_23 = mdist(p2, p3)
    # Lower bound for completing a branch (2 raw items -> station) from pos u
    def lb_pair(u, ia, ib, st, has_a, has_b):
        if has_a and has_b: return mdist(u, st)
        if has_a: return mdist(u, ib) + mdist(ib, st)
        if has_b: return mdist(u, ia) + mdist(ia, st)
        return min(mdist(u, ia) + mdist(ib, st), mdist(u, ib) + mdist(ia, st)) + mdist(ia, ib)

    def h(pi, i0, i1, dp, di):
        if i0 == SEAL or i1 == SEAL:
            return mdist(pi, altar_i)
        has_t1 = (i0 == T1 or i1 == T1)
        has_t2 = (i0 == T2 or i1 == T2)
        if has_t1 and has_t2:
            return mdist(pi, kiln_i) + d_ka
        if has_t1 and di == T2:
            return mdist(pi, dp) + mdist(dp, kiln_i) + d_ka
        if has_t2 and di == T1:
            return mdist(pi, dp) + mdist(dp, kiln_i) + d_ka
        # Need to finish T2 (already have T1 either in inv or dropped)
        if has_t1 or di == T1:
            extra_drop = 1 if has_t1 else 0
            h2 = (i0 == I2 or i1 == I2); h3 = (i0 == I3 or i1 == I3)
            to_forge = lb_pair(pi, p2, p3, forge_i, h2, h3)
            ret = (mdist(forge_i, dp) + mdist(dp, kiln_i)) if di == T1 else mdist(forge_i, kiln_i)
            return extra_drop + to_forge + ret + d_ka
        # Need to finish T1 (already have T2 either in inv or dropped)
        if has_t2 or di == T2:
            extra_drop = 1 if has_t2 else 0
            h0 = (i0 == I0 or i1 == I0); h1 = (i0 == I1 or i1 == I1)
            to_anvil = lb_pair(pi, p0, p1, anvil_i, h0, h1)
            ret = (mdist(anvil_i, dp) + mdist(dp, kiln_i)) if di == T2 else mdist(anvil_i, kiln_i)
            return extra_drop + to_anvil + ret + d_ka
        # Neither T1 nor T2 crafted yet: min over order (Anvil then Forge, or Forge then Anvil)
        h0 = (i0 == I0 or i1 == I0); h1 = (i0 == I1 or i1 == I1)
        h2 = (i0 == I2 or i1 == I2); h3 = (i0 == I3 or i1 == I3)
        c_af = lb_pair(pi, p0, p1, anvil_i, h0, h1) + 1 + lb_pair(anvil_i, p2, p3, forge_i, False, False) + mdist(forge_i, kiln_i) + d_ka
        c_fa = lb_pair(pi, p2, p3, forge_i, h2, h3) + 1 + lb_pair(forge_i, p0, p1, anvil_i, False, False) + mdist(anvil_i, kiln_i) + d_ka
        return min(c_af, c_fa)
    return h, junk_mask, gmask0

def astar_solve(pr, pc, cr, cc, shooters, tile, items0, max_depth=54, max_pops=12000, max_steps=84, check_chaser=True):
    h, junk_mask, gmask0 = _make_dag_heuristic(tile, items0)
    if h is None: return -1
    fms = fire_masks(tile, shooters)
    pi0 = pr * W + pc
    # state: (pi, i0, i1, gmask, drop_pos, drop_item, ph)
    s0 = (pi0, 0, 0, gmask0, -1, 0, 0)
    h0 = h(pi0, 0, 0, -1, 0)
    if h0 > max_depth: return -1
    pq = [(h0, 0, s0)]
    best = {s0: 0}
    pops = 0
    static_opt = -1
    while pq:
        _, g, st = heapq.heappop(pq)
        if best.get(st, 999) < g: continue
        pops += 1
        if pops > max_pops: return -1
        pi, i0, i1, gmask, dp, di, ph = st
        if g >= max_depth: continue
        r, c = divmod(pi, W)
        nph = (ph + 1) % 3
        fm = fms[nph]
        for a in range(6):
            ni, ni0, ni1, ngm, ndp, ndi = pi, i0, i1, gmask, dp, di
            if a < 4:
                nr, nc = r + DR[a], c + DC[a]
                if not (0 <= nr < W and 0 <= nc < W): continue
                ni = nr * W + nc
                t = tile[ni]
                if t == WALL or t == ABORT: continue
                if junk_mask & (1 << ni): continue
                # Ground item pickup (raw or previously dropped T1/T2)
                if ni == ndp and ndi != NONE:
                    if ni0 == NONE: ni0 = ndi; ndp = -1; ndi = NONE
                    elif ni1 == NONE: ni1 = ndi; ndp = -1; ndi = NONE
                else:
                    it = items0[ni]
                    if it != NONE and it != JUNK and (ngm & (1 << it)):
                        if ni0 == NONE: ni0 = it; ngm &= ~(1 << it)
                        elif ni1 == NONE: ni1 = it; ngm &= ~(1 << it)
                # DAG Crafting
                if t == ANVIL and ((ni0 == I0 and ni1 == I1) or (ni0 == I1 and ni1 == I0)):
                    ni0, ni1 = T1, NONE
                elif t == FORGE and ((ni0 == I2 and ni1 == I3) or (ni0 == I3 and ni1 == I2)):
                    ni0, ni1 = T2, NONE
                elif t == KILN and ((ni0 == T1 and ni1 == T2) or (ni0 == T2 and ni1 == T1)):
                    ni0, ni1 = SEAL, NONE
                # Check TRIBUTE / ALTAR after move & craft
                if t == TRIBUTE and ((ni0 in (T1, T2)) or (ni1 in (T1, T2))) and (ni0 != SEAL and ni1 != SEAL):
                    continue
                if t == ALTAR and (ni0 == SEAL or ni1 == SEAL):
                    static_opt = g + 1
                    break
            elif a == 4:
                t = tile[pi]
                if t == TRIBUTE and ((ni0 in (T1, T2)) or (ni1 in (T1, T2))) and (ni0 != SEAL and ni1 != SEAL):
                    continue
            else: # a == 5: DROP_SLOT0 (only branch when dropping T1 or T2 onto empty floor!)
                if ndp >= 0: continue
                if ni0 not in (T1, T2): continue
                if tile[pi] != FLOOR: continue
                # Ground cell must have no raw item (remaining or junk)
                if (junk_mask & (1 << pi)): continue
                it = items0[pi]
                if it != NONE and (ngm & (1 << it)): continue
                ndp, ndi = pi, ni0
                ni0, ni1 = ni1, NONE
            if fm & (1 << ni): continue
            # Keep T1/T2 in slot 0 when paired with a raw item (matches engine order after craft!)
            if ni0 != NONE and ni1 != NONE and ni0 < ni1 and ni1 not in (T1, T2):
                ni0, ni1 = ni1, ni0
            ns = (ni, ni0, ni1, ngm, ndp, ndi, nph)
            ng = g + 1
            if ng < best.get(ns, 999):
                nh = h(ni, ni0, ni1, ndp, ndi)
                if ng + nh <= max_depth:
                    best[ns] = ng
                    heapq.heappush(pq, (ng + nh, ng, ns))
        if static_opt > 0:
            break
    if static_opt <= 0:
        return -1
    if not check_chaser or cr < 0:
        return static_opt
    # Dynamic chaser verification within max_steps
    lim = min(max_steps, max_depth + 18)
    s0d = (pi0, cr * W + cc, 0, 0, gmask0, -1, 0, 0)
    pq = [(h0, 0, s0d)]
    bestd = {s0d: 0}
    pops = 0
    dyn_max_pops = max(max_pops * 3, 30000)
    while pq:
        _, g, st = heapq.heappop(pq)
        if bestd.get(st, 999) < g: continue
        pops += 1
        if pops > dyn_max_pops: return -1
        pi, ci, i0, i1, gmask, dp, di, ph = st
        if g >= lim: continue
        r, c = divmod(pi, W); cr0, cc0 = divmod(ci, W)
        nph = (ph + 1) % 3
        fm = fms[nph]
        for a in range(6):
            nr, nc, ni = r, c, pi
            ni0, ni1, ngm, ndp, ndi = i0, i1, gmask, dp, di
            if a < 4:
                nr, nc = r + DR[a], c + DC[a]
                if not (0 <= nr < W and 0 <= nc < W): continue
                ni = nr * W + nc
                t = tile[ni]
                if t == WALL or t == ABORT: continue
                if junk_mask & (1 << ni): continue
                if ni == ndp and ndi != NONE:
                    if ni0 == NONE: ni0 = ndi; ndp = -1; ndi = NONE
                    elif ni1 == NONE: ni1 = ndi; ndp = -1; ndi = NONE
                else:
                    it = items0[ni]
                    if it != NONE and it != JUNK and (ngm & (1 << it)):
                        if ni0 == NONE: ni0 = it; ngm &= ~(1 << it)
                        elif ni1 == NONE: ni1 = it; ngm &= ~(1 << it)
                if t == ANVIL and ((ni0 == I0 and ni1 == I1) or (ni0 == I1 and ni1 == I0)):
                    ni0, ni1 = T1, NONE
                elif t == FORGE and ((ni0 == I2 and ni1 == I3) or (ni0 == I3 and ni1 == I2)):
                    ni0, ni1 = T2, NONE
                elif t == KILN and ((ni0 == T1 and ni1 == T2) or (ni0 == T2 and ni1 == T1)):
                    ni0, ni1 = SEAL, NONE
                if t == TRIBUTE and ((ni0 in (T1, T2)) or (ni1 in (T1, T2))) and (ni0 != SEAL and ni1 != SEAL):
                    continue
                if t == ALTAR and (ni0 == SEAL or ni1 == SEAL):
                    return static_opt
            elif a == 4:
                t = tile[pi]
                if t == TRIBUTE and ((ni0 in (T1, T2)) or (ni1 in (T1, T2))) and (ni0 != SEAL and ni1 != SEAL):
                    continue
            else:
                if ndp >= 0 or ni0 not in (T1, T2) or tile[pi] != FLOOR: continue
                if junk_mask & (1 << pi): continue
                it = items0[pi]
                if it != NONE and (ngm & (1 << it)): continue
                ndp, ndi = pi, ni0
                ni0, ni1 = ni1, NONE
            if fm & (1 << ni): continue
            if (cr0, cc0) == (nr, nc): continue
            ncr, ncc = (chaser_step(cr0, cc0, nr, nc, tile) if nph == 0 else (cr0, cc0))
            if (ncr, ncc) == (nr, nc): continue
            if ni0 != NONE and ni1 != NONE and ni0 < ni1 and ni1 not in (T1, T2):
                ni0, ni1 = ni1, ni0
            ns = (ni, ncr * W + ncc, ni0, ni1, ngm, ndp, ndi, nph)
            ng = g + 1
            if ng < bestd.get(ns, 999):
                nh = h(ni, ni0, ni1, ndp, ndi)
                if ng + nh <= lim:
                    bestd[ns] = ng
                    heapq.heappush(pq, (ng + nh, ng, ns))
    return -1

def match_key(rec):
    return (rec[4], rec[5], rec[6], rec[7], rec[8], tuple(rec[9:15]), rec[15], rec[16], tuple(rec[19:68]))

def read_bin(p):
    with open(p, "rb") as f:
        hdr = struct.unpack("<4I", f.read(16))
        if hdr[0] != MAGIC or hdr[1] != 1 or hdr[3] != REC_INTS:
            raise ValueError(f"Bad binary header in {p}: {hdr}")
        raw = f.read()
        return [struct.unpack_from(f"<{REC_INTS}i", raw, off) for off in range(0, hdr[2]*REC_INTS*4, REC_INTS*4)]

def write_bin(p, recs):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "wb") as f:
        f.write(struct.pack("<4I", MAGIC, 1, len(recs), REC_INTS))
        for r in recs:
            f.write(struct.pack(f"<{REC_INTS}i", *r))

def parse_range(s):
    if "-" in str(s):
        a, b = str(s).split("-", 1)
        return int(a), int(b)
    v = int(s)
    return v, v

def parse_entity_spec(spec_str, mapping):
    if not spec_str: return []
    out = []
    for tok in spec_str.split(","):
        tok = tok.strip()
        if not tok: continue
        if ":" in tok:
            name, cnt = tok.split(":", 1)
            lo, hi = parse_range(cnt)
        else:
            name, lo, hi = tok, 1, 1
        key = name.strip().lower()
        if key not in mapping:
            raise ValueError(f"Unknown entity '{name}'. Valid: {sorted(mapping.keys())}")
        out.append((mapping[key], lo, hi))
    return out

def compute_tags(tile, items, n_sh, has_ch, mode, pol):
    t = 0
    if KILN  in tile: t |= (1 << 0)
    if FORGE in tile: t |= (1 << 1)
    if ANVIL in tile: t |= (1 << 2)
    if items.count(JUNK) > 0: t |= (1 << 3)
    if n_sh > 0:      t |= (1 << 4)
    if has_ch:        t |= (1 << 5)
    if mode < 0:      t |= (1 << 6)
    if pol == 0:      t |= (1 << 7)
    elif pol == 1:    t |= (1 << 8)
    if ABORT in tile: t |= (1 << 9)
    if TRIBUTE in tile: t |= (1 << 10)
    return t

def gen_one(cfg, rng):
    n_wall = rng.randint(*cfg["walls"])
    n_sh   = rng.randint(*cfg["shooters"])
    has_ch = rng.randint(*cfg["chaser"])
    mode   = cfg["mode"]
    pol    = cfg["pol"]

    tile = [FLOOR] * N
    items = [NONE] * N
    for _ in range(n_wall): tile[rng.randrange(N)] = WALL
    free = [i for i in range(N) if tile[i] == FLOOR]
    rng.shuffle(free)

    tile_list = []
    has_abort = False
    has_tribute = False
    for tid, lo, hi in cfg["tiles"]:
        cnt = rng.randint(lo, hi)
        if tid == ABORT and cnt > 0:
            has_abort = True
            continue
        if tid == TRIBUTE and cnt > 0:
            has_tribute = True
            continue
        tile_list.extend([tid] * cnt)
    item_list = []
    for iid, lo, hi in cfg["items"]:
        item_list.extend([iid] * rng.randint(lo, hi))

    need = 1 + len(tile_list) + len(item_list) + has_ch + (1 if has_abort else 0) + (1 if has_tribute else 0)
    if len(free) < need + 2: return None

    idx = 0
    def take():
        nonlocal idx
        v = free[idx]; idx += 1; return v

    p_i = take()
    for tid in tile_list: tile[take()] = tid
    for iid in item_list: items[take()] = iid

    cr, cc = -1, -1; ci = -1
    if has_ch:
        ci = take()
        if mdist(ci, p_i) < 3: return None
        cr, cc = divmod(ci, W)

    shooters = []
    for _ in range(n_sh):
        placed = False
        for _try in range(10):
            side = rng.randrange(4)
            if side == 0: sr, sc, sd = 0, rng.randint(1, W-2), 1
            elif side == 1: sr, sc, sd = W-1, rng.randint(1, W-2), 0
            elif side == 2: sr, sc, sd = rng.randint(1, W-2), 0, 3
            else: sr, sc, sd = rng.randint(1, W-2), W-1, 2
            si = sr * W + sc
            if tile[si] == FLOOR and items[si] == NONE and si not in (p_i, ci):
                tile[si] = WALL; shooters.append((sr, sc, sd)); placed = True; break
        if not placed: return None

    if has_abort:
        ab_cands = [i for i in range(N) if tile[i] == FLOOR and items[i] == NONE and i not in (p_i, ci) and 2 <= mdist(i, p_i) <= 3]
        if not ab_cands: return None
        tile[rng.choice(ab_cands)] = ABORT

    if has_tribute:
        anv_i = tile.index(ANVIL) if ANVIL in tile else p_i
        frg_i = tile.index(FORGE) if FORGE in tile else p_i
        tr_cands = [i for i in range(N) if tile[i] == FLOOR and items[i] == NONE and i not in (p_i, ci)
                    and (2 <= mdist(i, anv_i) <= 3 or 2 <= mdist(i, frg_i) <= 3)]
        if not tr_cands: return None
        tile[rng.choice(tr_cands)] = TRIBUTE

    opt = astar_solve(p_i//W, p_i%W, cr, cc, shooters, tile, items, cfg["max_opt"], cfg["max_pops"], cfg["max_steps"])
    if not (cfg["min_opt"] <= opt <= cfg["max_opt"]): return None

    sh_pad = list(shooters) + [(0,0,0)]*(2-len(shooters))
    sh_flat = [x for t in sh_pad[:2] for x in t]
    packed = tuple(tile[i] | (items[i] << 8) for i in range(N))
    tags = compute_tags(tile, items, len(shooters), has_ch, mode, pol)
    return (cfg["tier"], tags, opt, cfg["max_steps"], p_i//W, p_i%W, cr, cc, len(shooters), *sh_flat, mode, pol, 0, 0, *packed)

def gen_worker(args):
    cfg, target_n, seed = args
    rng = random.Random(seed)
    out, seen, tries = [], set(), 0
    while len(out) < target_n and tries < target_n * cfg["max_tries_mult"]:
        tries += 1
        r = gen_one(cfg, rng)
        if r is None: continue
        k = match_key(r)
        if k not in seen: seen.add(k); out.append(r)
    return out

def load_json_levels(paths, default_tier, default_max_steps, max_pops=12000):
    """Grid chars: '.' floor, '#' wall, 'A' anvil, 'F' forge, 'K' kiln, 'X' altar, 'B' abort, 'T' tribute,
                   '0','1','2','3' raw items I0..I3, 'J' junk, '@' player, 'M' chaser."""
    recs = []
    for p in paths:
        data = json.load(open(p))
        if isinstance(data, dict): data = [data]
        for lv in data:
            grid = lv["grid"]
            assert len(grid) == W and all(len(row) == W for row in grid)
            tile = [FLOOR] * N; items = [NONE] * N
            pr = pc = 0; cr = cc = -1
            for r in range(W):
                for c in range(W):
                    ch = grid[r][c]; i = r * W + c
                    if ch == ".": pass
                    elif ch == "#": tile[i] = WALL
                    elif ch == "A": tile[i] = ANVIL
                    elif ch == "F": tile[i] = FORGE
                    elif ch == "K": tile[i] = KILN
                    elif ch == "X": tile[i] = ALTAR
                    elif ch == "B": tile[i] = ABORT
                    elif ch == "T": tile[i] = TRIBUTE
                    elif ch == "0": items[i] = I0
                    elif ch == "1": items[i] = I1
                    elif ch == "2": items[i] = I2
                    elif ch == "3": items[i] = I3
                    elif ch == "J": items[i] = JUNK
                    elif ch == "@": pr, pc = r, c
                    elif ch == "M": cr, cc = r, c
                    else: raise ValueError(f"Unknown char '{ch}'")
            if "player" in lv: pr, pc = lv["player"]
            if "chaser" in lv: cr, cc = lv["chaser"]
            shooters = [tuple(s) for s in lv.get("shooters", [])[:2]]
            for sr, sc, _ in shooters: tile[sr * W + sc] = WALL
            mode = int(lv.get("mode", -1))
            pol  = int(lv.get("pol", -1))
            tier = int(lv.get("tier", default_tier))
            ms   = int(lv.get("max_steps", default_max_steps))
            opt  = astar_solve(pr, pc, cr, cc, shooters, tile, items, min(ms, 54), max_pops, ms)
            if opt <= 0: continue
            sh_pad = list(shooters) + [(0,0,0)]*(2-len(shooters))
            sh_flat = [x for t in sh_pad[:2] for x in t]
            packed = tuple(tile[i] | (items[i] << 8) for i in range(N))
            tags = compute_tags(tile, items, len(shooters), cr >= 0, mode, pol)
            recs.append((tier, tags, opt, ms, pr, pc, cr, cc, len(shooters), *sh_flat, mode, pol, 0, 0, *packed))
    return recs

def main():
    ap = argparse.ArgumentParser(description="Generic A*-verified level tool for Crucible-DAG (7x7, branching DAG, raw items only).")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="from_json", nargs="*", default=[], help="Custom JSON level files to validate & import")
    ap.add_argument("--from-bin", nargs="*", default=[], help="Existing .bin files to merge")
    ap.add_argument("--exclude-bin", nargs="*", default=[], help=".bin files whose layouts must be excluded")
    ap.add_argument("--tiles", default="anvil,forge,kiln,altar,abort,tribute", help="Comma-separated tiles (anvil,forge,kiln,altar,abort,tribute)")
    ap.add_argument("--items", default="I0,I1,I2,I3,JUNK:2", help="Comma-separated raw items (I0,I1,I2,I3,JUNK)")
    ap.add_argument("--walls", default="2-4", help="Wall count or range")
    ap.add_argument("--shooters", default="1-2", help="Shooter count or range (0..2)")
    ap.add_argument("--chaser", default="1", help="Chaser count or range (0, 1, or 0-1)")
    ap.add_argument("--mode", default="all", help="Recipe mode: all (-1) or 0..3")
    ap.add_argument("--pol", default="all", help="Initial polarity: all (-1) or 0..3")
    ap.add_argument("--min-opt", type=int, default=2)
    ap.add_argument("--max-opt", type=int, default=54)
    ap.add_argument("--max-steps", type=int, default=84)
    ap.add_argument("--tier", type=int, default=0, help="Tier label (0..15) for curriculum selectors t0..t15")
    ap.add_argument("--retag-tier", type=int, default=-1)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--max-pops", type=int, default=12000)
    ap.add_argument("--max-tries-mult", type=int, default=25)
    args = ap.parse_args()

    excl = {match_key(r) for ep in args.exclude_bin for r in read_bin(ep)}
    out, seen = [], set()
    def add(recs, ov=-1):
        k = 0
        for r in recs:
            if ov >= 0: r = (ov,) + r[1:]
            mk = match_key(r)
            if mk in excl or mk in seen: continue
            seen.add(mk); out.append(r); k += 1
        return k
    for bp in args.from_bin:
        print(f"merged {add(read_bin(bp), args.retag_tier)} levels from {bp}")
    if args.from_json:
        print(f"imported {add(load_json_levels(args.from_json, args.tier, args.max_steps, args.max_pops))} JSON levels")
    if args.n > 0:
        cfg = {
            "tiles": parse_entity_spec(args.tiles, TILE_MAP),
            "items": parse_entity_spec(args.items, ITEM_MAP),
            "walls": parse_range(args.walls),
            "shooters": parse_range(args.shooters),
            "chaser": parse_range(args.chaser),
            "mode": -1 if args.mode == "all" else int(args.mode),
            "pol": -1 if args.pol == "all" else int(args.pol),
            "min_opt": args.min_opt, "max_opt": args.max_opt, "max_steps": args.max_steps,
            "tier": args.tier, "max_pops": args.max_pops, "max_tries_mult": args.max_tries_mult,
        }
        w = max(1, min(args.workers, args.n))
        per = (args.n + w - 1) // w
        tasks = [(cfg, per, args.seed + 10007 * i) for i in range(w)]
        with ProcessPoolExecutor(max_workers=w) as ex:
            chunks = list(ex.map(gen_worker, tasks))
        kept = 0
        for ch in chunks:
            for r in ch:
                if kept >= args.n: break
                mk = match_key(r)
                if mk in excl or mk in seen: continue
                seen.add(mk); out.append(r); kept += 1
        print(f"generated {kept}/{args.n} unique solvable levels (tier={args.tier})")
    write_bin(args.out, out)
    print(f"wrote {len(out)} levels to {args.out}")

if __name__ == "__main__":
    main()
