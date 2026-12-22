#include <stdlib.h>
#include <string.h>
#include "raylib.h"
typedef unsigned char obs_t;
#include "pufferenv.h"
#include "bakeoff_common.h"

#ifndef POL_WAYS
#define POL_WAYS 4
#endif

#define CX_MAGIC 0x47445243u // 'CRDG' (Crucible DAG)
#define CW 7
#define CN 49
#define CX_REC_INTS 68

#define CT_FLOOR   0
#define CT_WALL    1
#define CT_ANVIL   2
#define CT_FORGE   3
#define CT_KILN    4
#define CT_ALTAR   5
#define CT_ABORT   6
#define CT_TRIBUTE 7

#define CI_NONE   0
#define CI_I0     1
#define CI_I1     2
#define CI_I2     3
#define CI_I3     4
#define CI_JUNK   5
#define CI_T1     6
#define CI_T2     7
#define CI_SEAL   8

#define ACT_SIZES {6}
#define EGO_R 4
#define EGO_W 9
#define EGO_N 81
#define CELL_CH 19
// Pure 9x9 egocentric (81 * 19 = 1539) + 16 inv + 4 mode + 4 pol + 6 flags = 1569 (ZERO GPS COMPASS!)
#define OBS_SIZE (EGO_N * CELL_CH + 16 + 4 + 4 + 6)
#define NUM_ATNS 1

struct Log {
    float perf;
    float score;
    float ep_return;
    float death;
    float abort;
    float tribute;
    float timeout;
    float episode_length;
    float stage;
    float n;
};

struct Env {
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    int num_agents;
    const BkLevels* levels;
    int eval_repeats;
    int eval_done;
    int env_id;
    int level_index;
    uint32_t rng;
    BkPending pending;
    int tier, tags, max_steps, steps;
    int mode;
    int pol, init_pol, has_abort, has_tribute;
    int pr, pc;
    int cr, cc;
    int n_shooters;
    int sr[2], sc[2], sd[2];
    uint8_t tile[CN];
    uint8_t item[CN];
    uint8_t inv[2];
    uint8_t aim_beam[CN];
    uint8_t fire_beam[CN];
    int done, win, dead, aborted, tributed;
};
typedef Env CrucibleDAG;

static BkLevels cx_levels;
static int cx_loaded = 0;
static BkCurriculum cx_cu;
static int cx_cu_ready = 0;
static pthread_mutex_t cx_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE* cx_eval_out = NULL;

static void cx_mark_beams(CrucibleDAG* e, int phase) {
    static const int DR[4] = {-1, 1, 0, 0};
    static const int DC[4] = {0, 0, -1, 1};
    memset(e->aim_beam, 0, CN);
    memset(e->fire_beam, 0, CN);
    for (int k = 0; k < e->n_shooters; k++) {
        int p = (phase + k) % 3;
        if (p == 0) continue;
        int d = e->sd[k];
        int rr = e->sr[k] + DR[d], cc = e->sc[k] + DC[d];
        while (rr >= 0 && rr < CW && cc >= 0 && cc < CW) {
            int j = rr * CW + cc;
            if (e->tile[j] == CT_WALL) break;
            if (p == 1) e->aim_beam[j] = 1;
            else e->fire_beam[j] = 1;
            rr += DR[d]; cc += DC[d];
        }
    }
}

static void cx_obs(CrucibleDAG* e) {
    obs_t* o = e->agents[0].observations;
    memset(o, 0, OBS_SIZE);
    for (int dr = -EGO_R; dr <= EGO_R; dr++) {
        for (int dc = -EGO_R; dc <= EGO_R; dc++) {
            int gi = (dr + EGO_R) * EGO_W + (dc + EGO_R);
            int b = gi * CELL_CH;
            int r = e->pr + dr, c = e->pc + dc;
            if (r < 0 || r >= CW || c < 0 || c >= CW) { o[b + 0] = 1; continue; }
            int i = r * CW + c;
            uint8_t t = e->tile[i];
            if (t == CT_WALL) o[b + 0] = 1;
            else if (t == CT_ANVIL)   o[b + 1] = 1;
            else if (t == CT_FORGE)   o[b + 2] = 1;
            else if (t == CT_KILN)    o[b + 3] = 1;
            else if (t == CT_ALTAR)   o[b + 4] = 1;
            else if (t == CT_ABORT)   o[b + 17] = 1;
            else if (t == CT_TRIBUTE) o[b + 18] = 1;
            uint8_t it = e->item[i];
            if (it >= CI_I0 && it <= CI_SEAL) o[b + 5 + (it - 1)] = 1; // 5..12 distinct for I0..I3,JUNK,T1,T2,SEAL
            if (e->aim_beam[i]) o[b + 13] = 1;
            if (e->fire_beam[i]) o[b + 14] = 1;
            if (e->cr == r && e->cc == c) o[b + 15] = 1;
            for (int k = 0; k < e->n_shooters; k++)
                if (e->sr[k] == r && e->sc[k] == c) o[b + 16] = 1;
        }
    }
    int off = EGO_N * CELL_CH;
    for (int s = 0; s < 2; s++) {
        if (e->inv[s] >= 1 && e->inv[s] <= 8) o[off + s * 8 + (e->inv[s] - 1)] = 1;
    }
    off += 16;
    o[off + (e->mode & 3)] = 1;
    off += 4;
    o[off + (e->pol & 3)] = 1;
    off += 4;
    o[off + (e->steps % 3)] = 1;
    o[off + 3] = (e->max_steps - e->steps <= 12) ? 1 : 0;
    o[off + 4] = e->has_abort ? 1 : 0;
    o[off + 5] = e->has_tribute ? 1 : 0;
}

static inline int cx_has(const CrucibleDAG* e, uint8_t it) {
    return (e->inv[0] == it) || (e->inv[1] == it);
}
// Branching DAG recipe:
//   Anvil: x0 + x1 -> T1
//   Forge: x2 + x3 -> T2
//   Kiln:  T1 + T2 -> SEAL
//   Altar: SEAL    -> +1.00 WIN
static void cx_try_craft(CrucibleDAG* e, uint8_t t) {
    int m = e->mode & 3;
    uint8_t x0 = (uint8_t)(CI_I0 + ((0 + m) & 3));
    uint8_t x1 = (uint8_t)(CI_I0 + ((1 + m) & 3));
    uint8_t x2 = (uint8_t)(CI_I0 + ((2 + m) & 3));
    uint8_t x3 = (uint8_t)(CI_I0 + ((3 + m) & 3));
    if (t == CT_ANVIL && cx_has(e, x0) && cx_has(e, x1)) {
        e->inv[0] = CI_T1; e->inv[1] = CI_NONE;
        e->pol = (e->pol + 1) % POL_WAYS;
    } else if (t == CT_FORGE && cx_has(e, x2) && cx_has(e, x3)) {
        e->inv[0] = CI_T2; e->inv[1] = CI_NONE;
        e->pol = (e->pol + 1) % POL_WAYS;
    } else if (t == CT_KILN && cx_has(e, CI_T1) && cx_has(e, CI_T2)) {
        e->inv[0] = CI_SEAL; e->inv[1] = CI_NONE;
        e->pol = (e->pol + 1) % POL_WAYS;
    }
}

void puf_reset(CrucibleDAG* e) {
    int n = e->levels->n;
    int li = (e->eval_repeats > 0)
        ? (int)(((long long)e->env_id * e->eval_repeats + e->eval_done) % n)
        : bk_cu_sample(&cx_cu, &e->rng);
    e->level_index = li;
    const int32_t* rec = bk_rec(e->levels, li);
    e->tier = rec[0]; e->tags = rec[1]; e->max_steps = rec[3];
    e->pr = rec[4]; e->pc = rec[5];
    e->cr = rec[6]; e->cc = rec[7];
    e->n_shooters = rec[8];
    for (int k = 0; k < 2; k++) {
        e->sr[k] = rec[9 + k * 3 + 0];
        e->sc[k] = rec[9 + k * 3 + 1];
        e->sd[k] = rec[9 + k * 3 + 2];
    }
    uint32_t rep = (e->eval_repeats > 0 && n > 0) ? (uint32_t)((e->env_id / n) + e->eval_done) : 0u;
    uint32_t pair_h = (((uint32_t)li * 11u) ^ ((uint32_t)li >> 4)) & 15u;
    int raw_m = rec[15];
    if (raw_m < 0) {
        e->mode = (e->eval_repeats > 0)
            ? (int)(((pair_h & 3u) + rep) & 3u)
            : (int)(bk_rng(&e->rng) & 3u);
    } else {
        e->mode = raw_m & 3;
    }
    int raw_p = rec[16];
    if (raw_p < 0) {
        e->pol = (e->eval_repeats > 0)
            ? (int)((((pair_h >> 2) & 3u) + rep) % (uint32_t)POL_WAYS)
            : (int)(bk_rng(&e->rng) % (uint32_t)POL_WAYS);
    } else {
        e->pol = raw_p % POL_WAYS;
    }
    e->init_pol = e->pol;
    int shift = e->mode;
    e->has_abort = 0;
    e->has_tribute = 0;
    for (int i = 0; i < CN; i++) {
        int32_t v = rec[19 + i];
        e->tile[i] = (uint8_t)(v & 0xFF);
        if (e->tile[i] == CT_ABORT) e->has_abort = 1;
        if (e->tile[i] == CT_TRIBUTE) e->has_tribute = 1;
        uint8_t it = (uint8_t)((v >> 8) & 0xFF);
#ifndef ALLOW_PRECRAFT_SPAWN
        if (it >= CI_T1 && it <= CI_SEAL) it = CI_NONE;
#endif
        if (it >= CI_I0 && it <= CI_I3) it = (uint8_t)(CI_I0 + (((it - CI_I0) + shift) & 3));
        e->item[i] = it;
    }
    e->inv[0] = e->inv[1] = CI_NONE;
    e->steps = 0; e->done = 0; e->win = 0; e->dead = 0; e->aborted = 0; e->tributed = 0;
    cx_mark_beams(e, 0);
    cx_obs(e);
}

void puf_step(CrucibleDAG* e) {
    static const int DR[4] = {-1, 1, 0, 0};
    static const int DC[4] = {0, 0, -1, 1};
    static const int PMAP[4][4] = {
        {0, 1, 2, 3}, // pol 0: normal
        {1, 0, 3, 2}, // pol 1: 180 deg
        {3, 2, 0, 1}, // pol 2: 90 deg CW
        {2, 3, 1, 0}  // pol 3: 90 deg CCW
    };
    Agent* ag = &e->agents[0];
    ag->rewards[0] = 0.0f;
    ag->terminals[0] = 0.0f;
    int a = (int)ag->actions[0];
    if (a < 0 || a >= 6) a = 4;
    e->steps++;

    if (a < 4) {
        int dir = PMAP[e->pol & 3][a];
        int nr = e->pr + DR[dir], nc = e->pc + DC[dir];
        if (nr >= 0 && nr < CW && nc >= 0 && nc < CW && e->tile[nr * CW + nc] != CT_WALL) {
            e->pr = nr; e->pc = nc;
            int pi = nr * CW + nc;
            if (e->item[pi] != CI_NONE) {
                if (e->inv[0] == CI_NONE) { e->inv[0] = e->item[pi]; e->item[pi] = CI_NONE; }
                else if (e->inv[1] == CI_NONE) { e->inv[1] = e->item[pi]; e->item[pi] = CI_NONE; }
            }
            cx_try_craft(e, e->tile[pi]);
        }
    } else if (a == 5) {
        int pi = e->pr * CW + e->pc;
        if (e->inv[0] != CI_NONE && e->item[pi] == CI_NONE && e->tile[pi] == CT_FLOOR) {
            e->item[pi] = e->inv[0];
            e->inv[0] = e->inv[1];
            e->inv[1] = CI_NONE;
        }
    }

    uint8_t cur_tile = e->tile[e->pr * CW + e->pc];
    if (cur_tile == CT_ABORT) {
        e->aborted = 1; e->done = 1;
    } else if (cur_tile == CT_TRIBUTE && (cx_has(e, CI_T1) || cx_has(e, CI_T2)) && !cx_has(e, CI_SEAL)) {
        e->tributed = 1; e->done = 1;
    } else if (cur_tile == CT_ALTAR && cx_has(e, CI_SEAL)) {
        e->win = 1; e->done = 1;
    }
    if (!e->done) {
        cx_mark_beams(e, e->steps);
        if (e->fire_beam[e->pr * CW + e->pc]) { e->dead = 1; e->done = 1; }
    }
    if (!e->done && e->cr >= 0) {
        if (e->cr == e->pr && e->cc == e->pc) { e->dead = 1; e->done = 1; }
        else if ((e->steps % 3) == 0) {
            int dr = e->pr - e->cr, dc = e->pc - e->cc;
            int cand[4][2], nc2 = 0;
            if (abs(dr) >= abs(dc)) {
                if (dr != 0) { cand[nc2][0] = (dr > 0 ? 1 : -1); cand[nc2][1] = 0; nc2++; }
                if (dc != 0) { cand[nc2][0] = 0; cand[nc2][1] = (dc > 0 ? 1 : -1); nc2++; }
            } else {
                if (dc != 0) { cand[nc2][0] = 0; cand[nc2][1] = (dc > 0 ? 1 : -1); nc2++; }
                if (dr != 0) { cand[nc2][0] = (dr > 0 ? 1 : -1); cand[nc2][1] = 0; nc2++; }
            }
            for (int i = 0; i < nc2; i++) {
                int nr = e->cr + cand[i][0], nc3 = e->cc + cand[i][1];
                if (nr >= 0 && nr < CW && nc3 >= 0 && nc3 < CW && e->tile[nr * CW + nc3] != CT_WALL) {
                    e->cr = nr; e->cc = nc3; break;
                }
            }
            if (e->cr == e->pr && e->cc == e->pc) { e->dead = 1; e->done = 1; }
        }
    }
    if (!e->done && e->steps >= e->max_steps) e->done = 1;

    if (e->done) {
        float r = e->win ? 1.0f : (e->tributed ? 0.50f : (e->aborted ? 0.35f : (e->dead ? -1.00f : 0.0f)));
        ag->rewards[0] = r;
        ag->terminals[0] = 1.0f;
        bk_cu_episode(&cx_cu, &e->pending, e->tier, e->win, e->steps);
        if (!(e->eval_repeats > 0 && e->eval_done++ >= e->eval_repeats)) {
            if (cx_eval_out) {
                pthread_mutex_lock(&cx_mu);
                fprintf(cx_eval_out, "%d %d %d %d %d %d %d %d\n",
                        e->level_index, e->tier, e->tags, e->win, e->dead, e->aborted, e->tributed, e->steps);
                fflush(cx_eval_out);
                pthread_mutex_unlock(&cx_mu);
            }
            e->log.perf += e->win; e->log.score += e->win; e->log.ep_return += r;
            e->log.death += e->dead; e->log.abort += e->aborted; e->log.tribute += e->tributed;
            e->log.timeout += (!e->win && !e->dead && !e->aborted && !e->tributed);
            e->log.episode_length += e->steps;
            e->log.stage += cx_cu.cur_stage + 1; e->log.n += 1;
        }
        puf_reset(e);
        return;
    }
    cx_obs(e);
}

void puf_render(CrucibleDAG* e) { (void)e; }
void puf_close(CrucibleDAG* e) { (void)e; }

void puf_init(Env* e, Dict* kwargs) {
    e->num_agents = 1;
    const char* lpath = dict_get_str(kwargs, "levels");
    DictItem* it = dict_find(kwargs, "seed");
    uint32_t seed = it ? (uint32_t)it->value : 0;
    it = dict_find(kwargs, "eval_repeats");
    e->eval_repeats = it ? (int)it->value : 0;
    it = dict_find(kwargs, "curriculum");
    const char* cpath = (it && it->str) ? it->str : "none";
    pthread_mutex_lock(&cx_mu);
    if (!cx_loaded) {
        if (bk_load_levels(lpath, CX_MAGIC, CX_REC_INTS, &cx_levels)) exit(1);
        fprintf(stderr, "crucible_dag(%d): loaded %d levels from %s\n", POL_WAYS, cx_levels.n, lpath);
        cx_loaded = 1;
    }
    e->levels = &cx_levels;
    if (!cx_cu_ready) {
        bk_cu_init(&cx_cu, e->levels, cpath);
        cx_cu_ready = 1;
        it = dict_find(kwargs, "eval_out");
        if (e->eval_repeats > 0 && it && it->str && strcmp(it->str, "none") != 0) cx_eval_out = fopen(it->str, "w");
    }
    static uint32_t counter = 0;
    e->env_id = (int)(counter++);
    pthread_mutex_unlock(&cx_mu);
    e->rng = 0x9E3779B9u * (uint32_t)(e->env_id + 1) + 12345u + 0x85EBCA6Bu * seed;
    e->eval_done = 0;
    memset(&e->pending, 0, sizeof(e->pending));
    e->agents[0].policy = 0; e->agents[0].action_mask = NULL;
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf); dict_set(out, "score", log->score);
    dict_set(out, "ep_return", log->ep_return);
    dict_set(out, "death", log->death); dict_set(out, "abort", log->abort);
    dict_set(out, "tribute", log->tribute);
    dict_set(out, "timeout", log->timeout);
    dict_set(out, "episode_length", log->episode_length); dict_set(out, "stage", log->stage);
}
