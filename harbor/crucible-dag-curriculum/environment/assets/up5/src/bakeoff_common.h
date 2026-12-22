#ifndef BAKEOFF_COMMON_H
#define BAKEOFF_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <pthread.h>

// Generic binary level file format:
//   Header (16 bytes): uint32 magic, uint32 version(1), uint32 count, uint32 rec_ints
//   Records: count * rec_ints * int32
//   First 4 ints of every record are ALWAYS:
//     rec[0] = tier      (0..15)
//     rec[1] = tags      (bitmask b0..b15)
//     rec[2] = opt_steps (optimal BFS steps, or 0)
//     rec[3] = max_steps (episode step limit)
#define BK_MAX_STAGES 32
#define BK_MAX_TIERS  16
#define BK_MAX_GROUPS 64

typedef struct {
    int n;
    int rec_ints;
    int32_t* data; // n * rec_ints
} BkLevels;

static inline const int32_t* bk_rec(const BkLevels* L, int idx) {
    return L->data + (size_t)idx * L->rec_ints;
}

static int bk_load_levels(const char* path, uint32_t expected_magic, int expected_ints, BkLevels* out) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "bakeoff: cannot open %s\n", path); return -1; }
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4) { fclose(f); fprintf(stderr, "bakeoff: short header %s\n", path); return -1; }
    if (hdr[0] != expected_magic || hdr[1] != 1 || (int)hdr[3] != expected_ints) {
        fclose(f);
        fprintf(stderr, "bakeoff: bad header in %s (magic=0x%x exp=0x%x ints=%u exp=%d)\n",
                path, hdr[0], expected_magic, hdr[3], expected_ints);
        return -1;
    }
    out->n = (int)hdr[2];
    out->rec_ints = (int)hdr[3];
    size_t total = (size_t)out->n * (size_t)out->rec_ints;
    out->data = (int32_t*)malloc(total * sizeof(int32_t));
    if (!out->data || fread(out->data, sizeof(int32_t), total, f) != total) {
        fclose(f); fprintf(stderr, "bakeoff: read fail %s\n", path); return -1;
    }
    fclose(f);
    return 0;
}

static inline uint32_t bk_rng(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x ? x : 1u;
    return *s;
}

// Generic stage curriculum supporting selectors:
//   all, tN (tier==N), tA-B (tier in [A,B]), bK (has tag bit K), !bK (no tag bit K),
//   oA-B (opt_steps in [A,B]), and '/' conjunctions like t2/b0 or t0-2/!b3/o1-10
typedef struct {
    int tier_lo, tier_hi;   // -1 = any
    uint32_t req_bits;      // all must be set
    uint32_t ban_bits;      // none may be set
    int opt_lo, opt_hi;     // -1 = any
} BkSelector;

typedef struct {
    int* indices;
    int count;
    double weight;
} BkGroup;

typedef struct {
    BkGroup groups[BK_MAX_GROUPS];
    int n_groups;
    double cdf[BK_MAX_GROUPS];
    double total_w;
    long long min_steps;    // 0 = no step trigger
    double until_solve;     // <=0 = no solve trigger
    int until_tier;         // -1 = overall solve rate, else specific tier
    int until_min_ep;       // min episodes in stage before solve trigger
} BkStage;

typedef struct {
    const BkLevels* levels;
    int active;
    BkStage stages[BK_MAX_STAGES];
    int n_stages;
    volatile int cur_stage;
    pthread_mutex_t mu;
    long long stage_steps;
    long long total_steps;
    // EMA solve tracking per tier + overall
    double ema_all;
    double ema_tier[BK_MAX_TIERS];
    long long stage_ep;
} BkCurriculum;

typedef struct {
    long long steps;
    int ep;
    int wins;
    int tier_ep[BK_MAX_TIERS];
    int tier_wins[BK_MAX_TIERS];
} BkPending;

static int bk_parse_selector(const char* tok, BkSelector* s) {
    s->tier_lo = s->tier_hi = -1;
    s->req_bits = s->ban_bits = 0;
    s->opt_lo = s->opt_hi = -1;
    if (strcmp(tok, "all") == 0) return 1;
    char buf[128];
    snprintf(buf, sizeof(buf), "%s", tok);
    char* p = buf;
    while (p && *p) {
        char* slash = strchr(p, '/');
        if (slash) *slash = '\0';
        if (strcmp(p, "all") == 0) {
            // no-op
        } else if (p[0] == 't' && isdigit((unsigned char)p[1])) {
            int a, b;
            if (sscanf(p + 1, "%d-%d", &a, &b) == 2) { s->tier_lo = a; s->tier_hi = b; }
            else if (sscanf(p + 1, "%d", &a) == 1) { s->tier_lo = a; s->tier_hi = a; }
            else return 0;
        } else if (p[0] == 'b' && isdigit((unsigned char)p[1])) {
            int k = atoi(p + 1);
            if (k < 0 || k >= 30) return 0;
            s->req_bits |= (1u << k);
        } else if (p[0] == '!' && p[1] == 'b' && isdigit((unsigned char)p[2])) {
            int k = atoi(p + 2);
            if (k < 0 || k >= 30) return 0;
            s->ban_bits |= (1u << k);
        } else if (p[0] == 'o' && isdigit((unsigned char)p[1])) {
            int a, b;
            if (sscanf(p + 1, "%d-%d", &a, &b) == 2) { s->opt_lo = a; s->opt_hi = b; }
            else if (sscanf(p + 1, "%d", &a) == 1) { s->opt_lo = a; s->opt_hi = a; }
            else return 0;
        } else {
            return 0;
        }
        p = slash ? slash + 1 : NULL;
    }
    return 1;
}

static int bk_match_sel(const BkSelector* s, const int32_t* rec) {
    int tier = rec[0];
    uint32_t tags = (uint32_t)rec[1];
    int opt = rec[2];
    if (s->tier_lo >= 0 && (tier < s->tier_lo || tier > s->tier_hi)) return 0;
    if ((tags & s->req_bits) != s->req_bits) return 0;
    if ((tags & s->ban_bits) != 0) return 0;
    if (s->opt_lo >= 0 && (opt < s->opt_lo || opt > s->opt_hi)) return 0;
    return 1;
}

static long long bk_parse_steps(const char* v) {
    char* end = NULL;
    double d = strtod(v, &end);
    if (end && (*end == 'M' || *end == 'm')) d *= 1e6;
    else if (end && (*end == 'K' || *end == 'k')) d *= 1e3;
    else if (end && (*end == 'B' || *end == 'b')) d *= 1e9;
    return (long long)d;
}

static void bk_cu_init(BkCurriculum* cu, const BkLevels* L, const char* path) {
    memset(cu, 0, sizeof(*cu));
    pthread_mutex_init(&cu->mu, NULL);
    cu->levels = L;
    if (!path || strcmp(path, "none") == 0 || strcmp(path, "") == 0) {
        cu->active = 0;
        return;
    }
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "bakeoff: cannot open curriculum %s\n", path); exit(1); }
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        char* hash = strchr(line, '#');
        if (hash) *hash = '\0';
        char* tok = strtok(line, " \t\r\n");
        if (!tok) continue;
        if (strcmp(tok, "stage") != 0) continue;
        if (cu->n_stages >= BK_MAX_STAGES) { fprintf(stderr, "bakeoff: too many stages\n"); exit(1); }
        BkStage* st = &cu->stages[cu->n_stages];
        memset(st, 0, sizeof(*st));
        st->until_tier = -1;
        st->until_min_ep = 2000;
        while ((tok = strtok(NULL, " \t\r\n")) != NULL) {
            if (strncmp(tok, "steps=", 6) == 0) {
                st->min_steps = bk_parse_steps(tok + 6);
            } else if (strncmp(tok, "until_solve=", 12) == 0) {
                st->until_solve = atof(tok + 12);
            } else if (strncmp(tok, "until_tier=", 11) == 0) {
                st->until_tier = atoi(tok + 11);
            } else {
                char* eq = strchr(tok, '=');
                if (!eq) { fprintf(stderr, "bakeoff: bad token %s\n", tok); exit(1); }
                *eq = '\0';
                double w = atof(eq + 1);
                if (w <= 0) continue;
                BkSelector sel;
                if (!bk_parse_selector(tok, &sel)) { fprintf(stderr, "bakeoff: bad selector %s\n", tok); exit(1); }
                int cnt = 0;
                for (int i = 0; i < L->n; i++) if (bk_match_sel(&sel, bk_rec(L, i))) cnt++;
                if (cnt == 0) {
                    fprintf(stderr, "bakeoff: warning stage %d selector '%s' matched 0 levels\n", cu->n_stages + 1, tok);
                    continue;
                }
                if (st->n_groups >= BK_MAX_GROUPS) { fprintf(stderr, "bakeoff: too many groups\n"); exit(1); }
                BkGroup* g = &st->groups[st->n_groups++];
                g->indices = (int*)malloc((size_t)cnt * sizeof(int));
                g->count = 0;
                g->weight = w;
                for (int i = 0; i < L->n; i++) if (bk_match_sel(&sel, bk_rec(L, i))) g->indices[g->count++] = i;
            }
        }
        double acc = 0;
        for (int i = 0; i < st->n_groups; i++) { acc += st->groups[i].weight; st->cdf[i] = acc; }
        st->total_w = acc;
        if (st->n_groups == 0 || st->total_w <= 0) {
            fprintf(stderr, "bakeoff: stage %d has no matching levels!\n", cu->n_stages + 1);
            exit(1);
        }
        cu->n_stages++;
    }
    fclose(f);
    if (cu->n_stages > 0) {
        cu->active = 1;
        fprintf(stderr, "bakeoff: loaded %d-stage curriculum from %s\n", cu->n_stages, path);
    }
}

static inline int bk_cu_sample(const BkCurriculum* cu, uint32_t* rng) {
    if (!cu->active) return (int)(bk_rng(rng) % (uint32_t)cu->levels->n);
    int s = cu->cur_stage;
    if (s >= cu->n_stages) s = cu->n_stages - 1;
    const BkStage* st = &cu->stages[s];
    double u = ((double)(bk_rng(rng) & 0xFFFFFFu) / (double)0x1000000u) * st->total_w;
    int gi = st->n_groups - 1;
    for (int i = 0; i < st->n_groups; i++) { if (u < st->cdf[i]) { gi = i; break; } }
    const BkGroup* g = &st->groups[gi];
    return g->indices[bk_rng(rng) % (uint32_t)g->count];
}

static inline void bk_cu_episode(BkCurriculum* cu, BkPending* p, int tier, int win, int steps) {
    if (!cu->active) return;
    p->steps += steps;
    p->ep += 1;
    p->wins += win;
    if (tier >= 0 && tier < BK_MAX_TIERS) { p->tier_ep[tier]++; p->tier_wins[tier] += win; }
    if (p->ep < 16) return;
    pthread_mutex_lock(&cu->mu);
    cu->stage_steps += p->steps;
    cu->total_steps += p->steps;
    cu->stage_ep += p->ep;
    double a = 0.01;
    double wr = (double)p->wins / (double)p->ep;
    cu->ema_all = (1.0 - a) * cu->ema_all + a * wr;
    for (int t = 0; t < BK_MAX_TIERS; t++) {
        if (p->tier_ep[t] > 0) {
            double twr = (double)p->tier_wins[t] / (double)p->tier_ep[t];
            cu->ema_tier[t] = (1.0 - a) * cu->ema_tier[t] + a * twr;
        }
    }
    int s = cu->cur_stage;
    if (s + 1 < cu->n_stages) {
        const BkStage* st = &cu->stages[s];
        int adv = 0;
        if (st->min_steps > 0 && st->until_solve <= 0 && cu->stage_steps >= st->min_steps) adv = 1;
        if (st->until_solve > 0 && cu->stage_ep >= st->until_min_ep && cu->stage_steps >= 15000000LL) {
            double metric = (st->until_tier >= 0 && st->until_tier < BK_MAX_TIERS) ? cu->ema_tier[st->until_tier] : cu->ema_all;
            if (metric >= st->until_solve) adv = 1;
            if (st->min_steps > 0 && cu->stage_steps >= st->min_steps) adv = 1; // safety max cap
        }
        if (adv) {
            cu->cur_stage = s + 1;
            cu->stage_steps = 0;
            cu->stage_ep = 0;
            cu->ema_all = 0;
            for (int t = 0; t < BK_MAX_TIERS; t++) cu->ema_tier[t] = 0;
            fprintf(stderr, "bakeoff: curriculum advanced to stage %d at total_steps=%lld\n",
                    cu->cur_stage + 1, cu->total_steps);
        }
    }
    pthread_mutex_unlock(&cu->mu);
    memset(p, 0, sizeof(*p));
}

#endif
