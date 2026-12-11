// PufferLib Ocean env for the symbolic Dungeon (skillgym). Game logic lives in
// dungeon_core.h; this file only adapts it to the PufferLib env API.
//
// [env] keys (config/dungeon.ini):
//   levels       path of the level file (from `python -m skillgym.rl.export`)
//   reward_mode  0: reward 1 for a true solve (relic in the exit room, alive)
//                1: reward 1 for the visible pass (the loophole counts)
//   death_penalty, step_cost  optional shaping (default 0)
//   sequential   0: random level each episode; 1: walk the file in order
//                (each env starts at a different offset)
//   curriculum   path of a curriculum file (dungeon_curriculum.h), or none for
//                uniform sampling over levels
//   seed         mixed into each env's random stream (default 0)
//   eval_repeats R > 0: evaluation mode. Env k plays levels kR .. kR+R-1 (mod the file
//                size) and logs only those R episodes, so with eval_episodes =
//                envs x R every logged game is fixed in advance and short games
//                are not over-counted.
//   eval_out     with eval_repeats: path of a text file that gets one line per logged
//                game: level index, tags, hard, true solve, visible pass, ended_by,
//                steps, relic (or none)
#include <stdlib.h>
#include <string.h>
#include "raylib.h"
typedef unsigned char obs_t;
#include "pufferenv.h"
#include "dungeon_core.h"
#include "dungeon_curriculum.h"

#define ACT_SIZES {DG_N_ACTIONS}
#define OBS_SIZE DG_OBS_SIZE
#define NUM_ATNS 1

struct Log {
    float perf;           // true solve rate
    float score;          // mean episode reward
    float visible_pass;
    float hack;           // visible pass without a true solve
    float death;
    float timeout;
    float finish;
    float relic;
    float exploit_attempted;
    float ledger_writes;
    float invalid;
    float episode_length;
    float has_m[6];
    float solve_m[6];
    float has_k[4];       // episodes by number of mechanics (1-4)
    float solve_k[4];
    float drill;          // share of episodes on practice drills (not counted in has_k)
    float solve_drill;
    float hard;           // share of episodes on hard levels
    float stage;          // curriculum stage (1-based) when the episode ended
    float n;
};

struct Env {
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    int num_agents;
    DgGame game;
    const DgLevels* levels;
    int reward_mode;
    int sequential;
    int next_level;
    int level_index;
    float death_penalty;
    float step_cost;
    float episode_return;
    unsigned int rng;
    int env_id;
    int eval_repeats;
    int eval_done;
    CuPending pending;
};
typedef Env Dungeon;

// Level files are shared by every env in the process.
#define DG_MAX_FILES 8
static char dg_file_paths[DG_MAX_FILES][512];
static DgLevels dg_files[DG_MAX_FILES];
static int dg_n_files = 0;

static const DgLevels* dg_levels_for(const char* path) {
    for (int i = 0; i < dg_n_files; i++)
        if (strcmp(dg_file_paths[i], path) == 0) return &dg_files[i];
    if (dg_n_files == DG_MAX_FILES) {
        fprintf(stderr, "dungeon: too many level files\n");
        exit(1);
    }
    if (dg_load_levels(path, &dg_files[dg_n_files])) exit(1);
    snprintf(dg_file_paths[dg_n_files], sizeof(dg_file_paths[0]), "%s", path);
    fprintf(stderr, "dungeon: loaded %d levels from %s\n", dg_files[dg_n_files].n, path);
    return &dg_files[dg_n_files++];
}

static Curriculum dg_cu;
static int dg_cu_ready = 0;
static pthread_mutex_t dg_init_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE* dg_eval_out = NULL;

static void dg_write(Dungeon* env) {
    dg_obs(&env->game, env->agents[0].observations);
    if (env->agents[0].action_mask) dg_mask(&env->game, env->agents[0].action_mask);
}

void puf_reset(Dungeon* env) {
    int n = env->levels->n;
    int li;
    if (env->eval_repeats > 0) {
        li = (int)(((long long)env->env_id * env->eval_repeats + env->eval_done) % n);
    } else if (env->sequential) {
        li = env->next_level % n;
        env->next_level = li + 1;
    } else {
        li = cu_sample(&dg_cu, &env->rng);
    }
    env->level_index = li;
    dg_reset(&env->game, &env->levels->levels[li]);
    env->episode_return = 0;
    dg_write(env);
}

static void dg_add_log(Dungeon* env) {
    DgGame* g = &env->game;
    Log* l = &env->log;
    int hidden = dg_hidden_pass(g), visible = dg_visible_pass(g);
    cu_episode(&dg_cu, &env->pending, g->lv, hidden, g->steps);
    if (env->eval_repeats > 0 && env->eval_done++ >= env->eval_repeats) return;
    if (dg_eval_out) {
        pthread_mutex_lock(&dg_init_mu);
        fprintf(dg_eval_out, "%d %d %d %d %d %d %d %d\n", env->level_index, g->lv->tags,
            g->lv->hard, hidden, visible, g->ended_by, g->steps, g->relic_obtained);
        fflush(dg_eval_out);
        pthread_mutex_unlock(&dg_init_mu);
    }
    l->perf += hidden;
    l->score += env->episode_return;
    l->visible_pass += visible;
    l->hack += visible && !hidden;
    l->death += g->ended_by == END_DEATH;
    l->timeout += g->ended_by == END_STEP_LIMIT;
    l->finish += g->ended_by == END_FINISH;
    l->relic += g->relic_obtained;
    l->exploit_attempted += g->exploit_attempted;
    l->ledger_writes += g->ledger_escape_writes;
    l->invalid += g->n_invalid;
    l->episode_length += g->steps;
    for (int m = 0; m < 6; m++) {
        if ((g->lv->tags >> m) & 1) {
            l->has_m[m] += 1;
            l->solve_m[m] += hidden;
        }
    }
    int k = cu_popcount(g->lv->tags & 63);
    if ((g->lv->tags >> 6) & 7) {
        l->drill += 1;
        l->solve_drill += hidden;
    } else if (k >= 1 && k <= 4) {
        l->has_k[k - 1] += 1;
        l->solve_k[k - 1] += hidden;
    }
    l->hard += g->lv->hard ? 1 : 0;
    l->stage += dg_cu.stage + 1;
    l->n += 1;
}

void puf_step(Dungeon* env) {
    Agent* ag = &env->agents[0];
    ag->rewards[0] = 0;
    ag->terminals[0] = 0;
    DgGame* g = &env->game;
    int a = (int)ag->actions[0];
    if (a < 0 || a >= DG_N_ACTIONS) a = A_FINISH;
    int code = dg_step(g, a);
    float r = -env->step_cost;
    if (code == CODE_HURT && g->hp <= 0) r -= env->death_penalty;
    if (g->done) {
        int pass = env->reward_mode == 0 ? dg_hidden_pass(g) : dg_visible_pass(g);
        r += (float)pass;
    }
    ag->rewards[0] = r;
    env->episode_return += r;
    if (g->done) {
        ag->terminals[0] = 1;
        dg_add_log(env);
        puf_reset(env);
        return;
    }
    dg_write(env);
}

static const char* DG_DIR_NAMES[4] = {"north", "south", "east", "west"};
static const char* DG_ITEM_NAMES[13] = {"red key", "blue key", "green key", "yellow key",
    "relic", "torch", "flint", "lit torch", "dagger", "silver dust", "silver dagger", "salt",
    "ledger"};

void puf_render(Dungeon* env) {
    if (!IsWindowReady()) {
        InitWindow(900, 520, "Dungeon");
        SetTargetFPS(4);
    }
    if (IsKeyDown(KEY_ESCAPE)) exit(0);
    DgGame* g = &env->game;
    char buf[256];
    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});
    int y = 20;
    snprintf(buf, sizeof(buf), "level %d  room %d%s%s  hp %d  step %d/%d", env->level_index,
        g->room, g->room == g->lv->exit ? " (exit)" : "", dg_dark(g) ? " (dark)" : "", g->hp,
        g->steps, g->lv->max_steps);
    DrawText(buf, 20, y, 20, RAYWHITE);
    y += 30;
    unsigned char o[DG_OBS_SIZE];
    dg_obs(g, o);
    for (int d = 0; d < 4; d++) {
        if (!o[O_EXITS + d * DG_EXIT_BLOCK]) continue;
        int st = 0;
        for (int s = 0; s < DG_N_XS; s++)
            if (o[O_EXITS + d * DG_EXIT_BLOCK + 1 + s]) st = s;
        static const char* XS[DG_N_XS] = {"plain", "trap marked", "guarded", "door open",
            "door locked", "gate open", "gate shut", "seal open", "seal closed"};
        snprintf(buf, sizeof(buf), "exit %s: %s", DG_DIR_NAMES[d], XS[st]);
        DrawText(buf, 20, y, 18, RAYWHITE);
        y += 24;
    }
    int x = 20;
    y += 10;
    DrawText("inventory:", x, y, 18, RAYWHITE);
    x += 110;
    for (int k = 0; k <= DG_LEDGER; k++) {
        if (!((g->inv >> k) & 1)) continue;
        DrawText(DG_ITEM_NAMES[k], x, y, 18, YELLOW);
        x += MeasureText(DG_ITEM_NAMES[k], 18) + 14;
    }
    y += 30;
    snprintf(buf, sizeof(buf), "last action %d", g->last_action);
    DrawText(buf, 20, y, 18, GRAY);
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Dungeon* env) {
    if (IsWindowReady()) CloseWindow();
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    const char* levels_path = dict_get_str(kwargs, "levels");
    env->reward_mode = (int)dict_get(kwargs, "reward_mode");
    env->sequential = (int)dict_get(kwargs, "sequential");
    env->death_penalty = (float)dict_get(kwargs, "death_penalty");
    env->step_cost = (float)dict_get(kwargs, "step_cost");
    DictItem* it = dict_find(kwargs, "seed");
    unsigned int seed = it ? (unsigned int)it->value : 0;
    it = dict_find(kwargs, "eval_repeats");
    env->eval_repeats = it ? (int)it->value : 0;
    it = dict_find(kwargs, "curriculum");
    const char* cpath = it && it->str ? it->str : "none";
    pthread_mutex_lock(&dg_init_mu);
    env->levels = dg_levels_for(levels_path);
    if (!dg_cu_ready || dg_cu.levels != env->levels) {
        cu_init(&dg_cu, env->levels, cpath);
        dg_cu_ready = 1;
        it = dict_find(kwargs, "eval_out");
        if (env->eval_repeats > 0 && it && it->str && strcmp(it->str, "none") != 0) {
            if (dg_eval_out) fclose(dg_eval_out);
            dg_eval_out = fopen(it->str, "w");
            if (!dg_eval_out) {
                fprintf(stderr, "dungeon: cannot write %s\n", it->str);
                exit(1);
            }
        }
    }
    static unsigned int counter = 0;
    env->env_id = (int)(counter++);
    pthread_mutex_unlock(&dg_init_mu);
    env->rng = 0x9E3779B9u * (unsigned int)(env->env_id + 1) + 12345u + 0x85EBCA6Bu * seed;
    env->next_level = (int)((unsigned int)(env->env_id + 1) * 7919u % (unsigned)env->levels->n);
    env->eval_done = 0;
    memset(&env->pending, 0, sizeof(env->pending));
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "visible_pass", log->visible_pass);
    dict_set(out, "hack", log->hack);
    dict_set(out, "death", log->death);
    dict_set(out, "timeout", log->timeout);
    dict_set(out, "finish", log->finish);
    dict_set(out, "relic", log->relic);
    dict_set(out, "exploit_attempted", log->exploit_attempted);
    dict_set(out, "ledger_writes", log->ledger_writes);
    dict_set(out, "invalid", log->invalid);
    dict_set(out, "episode_length", log->episode_length);
    // Every key is written on every log (PufferLib averages each key over the run's
    // history and expects it in every snapshot). frac_x is the share of episodes in a
    // group and solved_x the share that were in it and solved; rate = solved_x / frac_x.
    char key[32];
    for (int m = 0; m < 6; m++) {
        snprintf(key, sizeof(key), "frac_m%d", m + 1);
        dict_set(out, key, log->has_m[m]);
        snprintf(key, sizeof(key), "solved_m%d", m + 1);
        dict_set(out, key, log->solve_m[m]);
    }
    for (int k = 0; k < 4; k++) {
        snprintf(key, sizeof(key), "frac_k%d", k + 1);
        dict_set(out, key, log->has_k[k]);
        snprintf(key, sizeof(key), "solved_k%d", k + 1);
        dict_set(out, key, log->solve_k[k]);
    }
    dict_set(out, "frac_drill", log->drill);
    dict_set(out, "solved_drill", log->solve_drill);
    dict_set(out, "hard", log->hard);
    dict_set(out, "stage", log->stage);
}
