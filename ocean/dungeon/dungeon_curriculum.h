// Curriculum sampling for the Dungeon env: which level each new episode gets.
//
// Levels fall into buckets by mechanics and difficulty: bucket = tags | hard << 9, where
// tags is the 6-bit mechanic mask plus, in bits 6-8, a drill group (1-7) for practice
// drills (levels built to teach one skill, such as a forced wraith; 0 = not a drill),
// and hard is the record's difficulty flag. A curriculum
// file is a list of stages; each stage gives sampling weights over buckets and says when
// it ends. One curriculum is shared by every env in the process.
//
// File format (one stage per line, '#' starts a comment):
//
//   stage <selector>=<weight> ... [steps=<n>] [solve=<rate>] [min=<n>] [max=<n>] [auto]
//
//   selector   all | singles | pairs | triples | fours | M1+M4 (that exact combo)
//              | has:M3 (any combo with M3) | drill (any practice drill) | drill1 ..
//              drill7 (one drill group); only drill selectors match drills. Each
//              selector may be followed by /hard or /easy
//              A selector's weight is split evenly over the non-empty buckets it matches;
//              weights from several selectors add up.
//   steps=n    the stage lasts n agent steps (accepts k, M, B suffixes: 30M)
//   solve=r    the stage ends once its true-solve rate (running average over its own
//              episodes) reaches r, after at least min= steps in the stage (default 5M);
//              max= caps the stage length
//   auto       sample the stage's buckets by learning progress (the gap between a fast
//              and a slow running average of each bucket's solve rate), mixing in 20% of
//              the stage weights so no bucket is starved
//   learn      sample the stage's buckets by learnability r(1-r), where r is each bucket's
//              recent true-solve rate (a running count decayed by CU_LEARN_DECAY per episode in
//              that bucket), mixing in CU_LEARN_FLOOR of the stage weights so unseen or
//              never-solved buckets still get tried. Buckets the agent always or never solves
//              get little weight. Meant for small-sample trainers (LLM GRPO), where only levels
//              with some wins and some losses give a learning signal.
//   A stage with no steps= or solve= runs until training ends.
//
// curriculum = none (the default) samples uniformly over levels, as in RL experiment 1.
#ifndef DUNGEON_CURRICULUM_H
#define DUNGEON_CURRICULUM_H

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dungeon_core.h"

#define CU_BUCKETS 1024
#define CU_MAX_STAGES 32
#define CU_WINDOW 400        // episodes per bucket between learning-progress updates
#define CU_FAST 0.3f         // running-average rates for learning progress
#define CU_SLOW 0.05f
#define CU_AUTO_FLOOR 0.2f   // share of stage weights mixed into auto sampling
#define CU_STAGE_ALPHA 2e-5  // per-episode running average of the stage solve rate
#define CU_PENDING 16        // episodes an env batches before updating shared stats
#define CU_LEARN_DECAY 0.97f // per-episode decay of a bucket's learnability counts (memory ~33)
#define CU_LEARN_FLOOR 0.2f  // share of stage weights mixed into learnability sampling

typedef struct {
    double w[CU_BUCKETS];
    double steps, min_steps, max_steps;  // 0 = unset
    double solve;                        // 0 = unset
    double stage_win;                    // 0 = default CU_STAGE_ALPHA; >0 = EMA window in episodes
    int autop;
    int learnp;
} CuStage;

typedef struct {
    int active;                  // 0: uniform over levels
    const DgLevels* levels;
    int* idx[CU_BUCKETS];
    int cnt[CU_BUCKETS];
    CuStage stages[CU_MAX_STAGES];
    int n_stages;
    // shared, guarded by mu
    pthread_mutex_t mu;
    int stage;
    double steps;                // agent steps so far (summed at episode end)
    double stage_start;
    double stage_rate;           // running solve rate of the current stage
    double stage_eps;            // episodes in the current stage
    int win_n[CU_BUCKETS], win_s[CU_BUCKETS], windows[CU_BUCKETS];
    float fast[CU_BUCKETS], slow[CU_BUCKETS];
    float learn_n[CU_BUCKETS], learn_s[CU_BUCKETS];  // decayed episode and solve counts
    double cdf[4][CU_BUCKETS];   // 4-slot ring buffer so lock-free readers cannot be lapped
    int cdf_idx;
    int cdf_dirty;
} Curriculum;

// Finished episodes an env has not yet reported (keeps the shared lock off the hot path).
typedef struct {
    int n;
    int steps;
    int stage;
    unsigned short bucket[CU_PENDING];
    unsigned char solved[CU_PENDING];
} CuPending;

static int cu_bucket(const DgLevel* lv) { return (lv->tags & 511) | ((lv->hard ? 1 : 0) << 9); }

static int cu_popcount(int x) {
    int c = 0;
    for (; x; x &= x - 1) c++;
    return c;
}

static double cu_number(const char* s) {
    char* end;
    double v = strtod(s, &end);
    if (*end == 'k' || *end == 'K') v *= 1e3;
    else if (*end == 'm' || *end == 'M') v *= 1e6;
    else if (*end == 'b' || *end == 'B' || *end == 'g' || *end == 'G') v *= 1e9;
    return v;
}

// Mechanic mask from "M1+M4" (0 on a parse error).
static int cu_combo(const char* s, int len) {
    if (len <= 0) return 0;
    int mask = 0;
    for (int i = 0; i < len;) {
        if (s[i] != 'M' || i + 1 >= len || s[i + 1] < '1' || s[i + 1] > '6') return 0;
        mask |= 1 << (s[i + 1] - '1');
        i += 2;
        if (i < len) {
            if (s[i] != '+' || i + 1 >= len) return 0;
            i++;
        }
    }
    return mask;
}

// Does selector text (without "=weight") match bucket b? Returns -1 on a bad selector.
static int cu_match(const char* sel, int b) {
    char name[64];
    snprintf(name, sizeof(name), "%s", sel);
    int want_hard = -1;
    char* slash = strchr(name, '/');
    if (slash) {
        if (strcmp(slash + 1, "hard") == 0) want_hard = 1;
        else if (strcmp(slash + 1, "easy") == 0) want_hard = 0;
        else return -1;
        *slash = 0;
    }
    int tags = b & 63, drill = (b >> 6) & 7, hard = b >> 9;
    if (want_hard >= 0 && hard != want_hard) return 0;
    if (strcmp(name, "drill") == 0) return drill > 0;
    if (strncmp(name, "drill", 5) == 0) {
        if (name[5] < '1' || name[5] > '7' || name[6]) return -1;
        return drill == name[5] - '0';
    }
    if (drill) return 0;
    int k = cu_popcount(tags);
    if (strcmp(name, "all") == 0) return 1;
    if (strcmp(name, "singles") == 0) return k == 1;
    if (strcmp(name, "pairs") == 0) return k == 2;
    if (strcmp(name, "triples") == 0) return k == 3;
    if (strcmp(name, "fours") == 0) return k == 4;
    if (strncmp(name, "has:", 4) == 0) {
        int m = cu_combo(name + 4, (int)strlen(name + 4));
        if (!m || cu_popcount(m) != 1) return -1;
        return (tags & m) != 0;
    }
    int m = cu_combo(name, (int)strlen(name));
    if (!m) return -1;
    return tags == m;
}

static void cu_fail(const char* path, int line, const char* msg, const char* tok) {
    fprintf(stderr, "curriculum %s line %d: %s '%s'\n", path, line, msg, tok);
    exit(1);
}

static void cu_parse(Curriculum* cu, const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "curriculum: cannot open %s\n", path);
        exit(1);
    }
    char buf[4096];
    int line = 0;
    while (fgets(buf, sizeof(buf), f)) {
        line++;
        char* hash = strchr(buf, '#');
        if (hash) *hash = 0;
        char* save = NULL;
        char* tok = strtok_r(buf, " \t\r\n", &save);
        if (!tok) continue;
        if (strcmp(tok, "stage") != 0) cu_fail(path, line, "expected 'stage', got", tok);
        if (cu->n_stages == CU_MAX_STAGES) cu_fail(path, line, "too many stages", tok);
        CuStage* st = &cu->stages[cu->n_stages++];
        memset(st, 0, sizeof(*st));
        st->min_steps = 5e6;
        int any = 0;
        while ((tok = strtok_r(NULL, " \t\r\n", &save))) {
            if (strcmp(tok, "auto") == 0) {
                st->autop = 1;
                continue;
            }
            if (strcmp(tok, "learn") == 0) {
                st->learnp = 1;
                continue;
            }
            char* eq = strchr(tok, '=');
            if (!eq) cu_fail(path, line, "expected key=value, got", tok);
            *eq = 0;
            const char* val = eq + 1;
            if (strcmp(tok, "steps") == 0) st->steps = cu_number(val);
            else if (strcmp(tok, "solve") == 0) st->solve = atof(val);
            else if (strcmp(tok, "min") == 0) st->min_steps = cu_number(val);
            else if (strcmp(tok, "max") == 0) st->max_steps = cu_number(val);
            else if (strcmp(tok, "win") == 0) {
                st->stage_win = cu_number(val);
                if (!(st->stage_win >= 1.0)) cu_fail(path, line, "win must be >= 1, got", val);
            }
            else {
                double w = atof(val);
                if (!(w > 0.0)) cu_fail(path, line, "weight must be positive, got", val);
                int matched[CU_BUCKETS], n = 0;
                for (int b = 0; b < CU_BUCKETS; b++) {
                    int m = cu_match(tok, b);
                    if (m < 0) cu_fail(path, line, "bad selector", tok);
                    if (m && cu->cnt[b] > 0) matched[n++] = b;
                }
                if (n == 0) cu_fail(path, line, "selector matches no levels", tok);
                for (int i = 0; i < n; i++) st->w[matched[i]] += w / n;
                any = 1;
            }
        }
        if (!any) cu_fail(path, line, "stage has no weights", "");
        if (st->autop && st->learnp) cu_fail(path, line, "cannot combine 'auto' and 'learn'", "");
        if (st->steps > 0 && st->solve > 0) cu_fail(path, line, "cannot combine 'steps=' and 'solve='", "");
    }
    fclose(f);
    if (cu->n_stages == 0) {
        fprintf(stderr, "curriculum %s: no stages\n", path);
        exit(1);
    }
}

static void cu_rebuild_cdf(Curriculum* cu) {
    CuStage* st = &cu->stages[cu->stage];
    double p[CU_BUCKETS], tot_w = 0;
    for (int b = 0; b < CU_BUCKETS; b++) tot_w += st->w[b];
    for (int b = 0; b < CU_BUCKETS; b++) p[b] = st->w[b] / tot_w;
    if (st->autop) {
        double lp[CU_BUCKETS], tot_lp = 0;
        for (int b = 0; b < CU_BUCKETS; b++) {
            lp[b] = (st->w[b] > 0 && cu->windows[b] >= 2) ? fabsf(cu->fast[b] - cu->slow[b]) : 0;
            tot_lp += lp[b];
        }
        if (tot_lp > 0)
            for (int b = 0; b < CU_BUCKETS; b++)
                p[b] = CU_AUTO_FLOOR * p[b] + (1 - CU_AUTO_FLOOR) * lp[b] / tot_lp;
    } else if (st->learnp) {
        double lr[CU_BUCKETS], tot_lr = 0;
        for (int b = 0; b < CU_BUCKETS; b++) {
            double r = cu->learn_n[b] > 0 ? cu->learn_s[b] / cu->learn_n[b] : 0;
            lr[b] = (st->w[b] > 0 && cu->learn_n[b] > 0) ? r * (1 - r) : 0;
            tot_lr += lr[b];
        }
        if (tot_lr > 0)
            for (int b = 0; b < CU_BUCKETS; b++)
                p[b] = CU_LEARN_FLOOR * p[b] + (1 - CU_LEARN_FLOOR) * lr[b] / tot_lr;
    }
    int next = (cu->cdf_idx + 1) & 3;
    double c = 0;
    for (int b = 0; b < CU_BUCKETS; b++) {
        c += p[b];
        cu->cdf[next][b] = c;
    }
    __atomic_store_n(&cu->cdf_idx, next, __ATOMIC_RELEASE);
    cu->cdf_dirty = 0;
}

static void cu_init(Curriculum* cu, const DgLevels* levels, const char* path) {
    memset(cu, 0, sizeof(*cu));
    cu->levels = levels;
    pthread_mutex_init(&cu->mu, NULL);
    if (!path || !path[0] || strcmp(path, "none") == 0) return;
    for (int i = 0; i < levels->n; i++) cu->cnt[cu_bucket(&levels->levels[i])]++;
    for (int b = 0; b < CU_BUCKETS; b++) {
        cu->idx[b] = (int*)malloc(sizeof(int) * (cu->cnt[b] ? cu->cnt[b] : 1));
        cu->cnt[b] = 0;
    }
    for (int i = 0; i < levels->n; i++) {
        int b = cu_bucket(&levels->levels[i]);
        cu->idx[b][cu->cnt[b]++] = i;
    }
    cu_parse(cu, path);
    cu->active = 1;
    cu_rebuild_cdf(cu);
    fprintf(stderr, "curriculum: %d stages from %s\n", cu->n_stages, path);
}

// Level index for a new episode.
static int cu_sample(Curriculum* cu, unsigned int* rng) {
    int n = cu->levels->n;
    if (!cu->active) return (int)(rand_r(rng) % (unsigned)n);
    double u = (double)rand_r(rng) / ((double)RAND_MAX + 1.0);
    const double* cdf = cu->cdf[__atomic_load_n(&cu->cdf_idx, __ATOMIC_ACQUIRE)];
    double total = cdf[CU_BUCKETS - 1];
    int b = 0;
    while (b < CU_BUCKETS - 1 && (cdf[b] <= u * total || cu->cnt[b] == 0)) b++;
    if (cu->cnt[b] == 0) return (int)(rand_r(rng) % (unsigned)n);
    return cu->idx[b][rand_r(rng) % (unsigned)cu->cnt[b]];
}

static int cu_stage_over(Curriculum* cu) {
    if (cu->stage >= cu->n_stages - 1) return 0;
    CuStage* st = &cu->stages[cu->stage];
    double in = cu->steps - cu->stage_start;
    if (st->steps > 0) return in >= st->steps;
    if (st->solve > 0) {
        if (st->max_steps > 0 && in >= st->max_steps) return 1;
        return in >= st->min_steps && cu->stage_rate >= st->solve;
    }
    return 0;
}

// Update shared stats with one episode (caller holds mu).
static void cu_record(Curriculum* cu, int b, int solved) {
    cu->stage_eps += 1;
    double alpha = cu->stages[cu->stage].stage_win > 0 ? (1.0 / cu->stages[cu->stage].stage_win) : CU_STAGE_ALPHA;
    double a = cu->stage_eps < 1.0 / alpha ? 1.0 / cu->stage_eps : alpha;
    cu->stage_rate += a * (solved - cu->stage_rate);
    cu->learn_n[b] = CU_LEARN_DECAY * cu->learn_n[b] + 1;
    cu->learn_s[b] = CU_LEARN_DECAY * cu->learn_s[b] + solved;
    if (cu->stages[cu->stage].learnp) cu->cdf_dirty = 1;
    cu->win_n[b]++;
    cu->win_s[b] += solved;
    if (cu->win_n[b] >= CU_WINDOW) {
        float r = (float)cu->win_s[b] / cu->win_n[b];
        if (cu->windows[b] == 0) cu->fast[b] = cu->slow[b] = r;
        cu->fast[b] += CU_FAST * (r - cu->fast[b]);
        cu->slow[b] += CU_SLOW * (r - cu->slow[b]);
        cu->windows[b]++;
        cu->win_n[b] = cu->win_s[b] = 0;
        if (cu->stages[cu->stage].autop) cu->cdf_dirty = 1;
    }
}

// Record a finished episode: its level, outcome and length. Episodes are batched per env
// and folded into the shared stats every CU_PENDING episodes.
static void cu_episode(Curriculum* cu, CuPending* pend, const DgLevel* lv, int solved,
        int steps) {
    if (!cu->active) return;
    int cur_stage = __atomic_load_n(&cu->stage, __ATOMIC_RELAXED);
    if (pend->n == 0) pend->stage = cur_stage;
    pend->bucket[pend->n] = (unsigned short)cu_bucket(lv);
    pend->solved[pend->n] = (unsigned char)(solved ? 1 : 0);
    pend->steps += steps;
    if (++pend->n < CU_PENDING && pend->stage == cur_stage) return;
    pthread_mutex_lock(&cu->mu);
    int same_stage = (pend->stage == cu->stage);
    cu->steps += pend->steps;
    for (int i = 0; i < pend->n; i++) {
        if (same_stage) {
            cu_record(cu, pend->bucket[i], pend->solved[i]);
        } else {
            // Stale episodes from a previous stage still update per-bucket auto/learn stats,
            // but never contaminate the new stage's solve-rate gate.
            int b = pend->bucket[i], s = pend->solved[i];
            cu->learn_n[b] = CU_LEARN_DECAY * cu->learn_n[b] + 1;
            cu->learn_s[b] = CU_LEARN_DECAY * cu->learn_s[b] + s;
            if (cu->stages[cu->stage].learnp) cu->cdf_dirty = 1;
            cu->win_n[b]++;
            cu->win_s[b] += s;
            if (cu->win_n[b] >= CU_WINDOW) {
                float r = (float)cu->win_s[b] / cu->win_n[b];
                if (cu->windows[b] == 0) cu->fast[b] = cu->slow[b] = r;
                cu->fast[b] += CU_FAST * (r - cu->fast[b]);
                cu->slow[b] += CU_SLOW * (r - cu->slow[b]);
                cu->windows[b]++;
                cu->win_n[b] = cu->win_s[b] = 0;
                if (cu->stages[cu->stage].autop) cu->cdf_dirty = 1;
            }
        }
    }
    pend->n = 0;
    pend->steps = 0;
    pend->stage = cu->stage;
    while (cu_stage_over(cu)) {
        __atomic_store_n(&cu->stage, cu->stage + 1, __ATOMIC_RELAXED);
        cu->stage_start = cu->steps;
        cu->stage_eps = 0;
        cu->stage_rate = 0;
        cu->cdf_dirty = 1;
        fprintf(stderr, "curriculum: stage %d at %.0fM steps\n", cu->stage + 1, cu->steps / 1e6);
    }
    if (cu->cdf_dirty) cu_rebuild_cdf(cu);
    pthread_mutex_unlock(&cu->mu);
}

#endif
