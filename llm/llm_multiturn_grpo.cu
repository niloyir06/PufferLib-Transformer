#pragma once
#include "llm_tokenizer.cu"
#include "llm_dungeon_env.cu"
#include <unordered_set>

// Pluggable Multi-Turn RLVR Environment Interface + SkillGym Dungeon GRPO & Eval.
// - Decouples GRPO training from hardcoded GSM8K rewards/prompts.
// - Uses the EXACT same `rollout_multiturn_wave()` loop for both training and evaluation!
// - Masks loss & KL strictly to assistant-generated tokens across all turns (`tok_is_asst == 1`),
//   reusing PufferLib-LLM's varlen `doc_id` FFD packing + active-token `lm_head` + QLoRA + auto keep-layers!

struct MultiTurnTrajectory {
    std::vector<int> tokens;         // Full token sequence [0..L-1] (system + alternating user/assistant turns)
    std::vector<unsigned char> mask; // 1 = assistant-generated token (loss & KL active), 0 = prompt/obs token
    float reward = 0.0f;
    // Standardized episode diagnostics (populated by env)
    int true_solve = 0;
    int visible_pass = 0;
    int hack = 0;
    int relic = 0;
    int death = 0;
    int timeout = 0;
    int truncated_ctx = 0;
    int steps = 0;
    int n_malformed = 0;
    int n_invalid = 0;
    int level_index = 0;
};

struct MultiTurnConfig {
    char env_name[32] = "gsm8k";     // "gsm8k" (single-turn) or "dungeon" (multi-turn)
    char tokenizer_path[512] = "";
    char dump_path[512] = "";   // eval_dungeon: write every full game transcript to this file
    char curriculum_path[512] = "none";
    int  rollout_batch = 0;          // KV-cache concurrency K (0 = auto min(B_ro, 4) for T>=2048 else B_ro)
    int  max_turn_tokens = 32;       // Max assistant tokens per turn (thinking off -> ~4-10 tokens/action)
    int  max_turns = 0;              // 0 = use level's exact max_steps
    int  reward_mode = 0;            // 0 = true solve only (dg_hidden_pass), 1 = visible_pass
    int  hint_level = 1;             // 0, 1, 2 (default 1 = themes/dungeon_default.yaml)
    int  thinking = 0;               // 0 = Qwen3 no-thinking (<think>\n\n</think>\n\n), 1 = allow thinking
    float death_penalty = 0.0f;
    float step_cost = 0.0f;
    float progress = 0.0f;           // GRPO progress reward coefficient (0 = win-only reward)
    // Level replay (dungeon): a level whose group had both wins and losses goes into a buffer; each prompt
    // is drawn from the buffer with probability replay_prob (weighted by the group's p(1-p)), otherwise
    // fresh from the curriculum / uniform. A replayed level whose group comes back all-win or all-loss
    // leaves the buffer. 0 = off.
    float replay_prob = 0.0f;
    int   replay_max = 256;
    int   dyn_rounds = 0;   // dynamic sampling: up to this many sample+rollout rounds per step to collect mixed groups (0 = off)
    int   dyn_win = 0;      // 1 = dynamic sampling keeps groups with both true wins and losses (not just reward variance);
                            //     with a dense reward, the rest of the batch is filled with the other groups
    int   single_step = 0;  // 1 = single-step GRPO: each episode starts k optimal moves into a level (same k for a group)
    float solver_progress = 0.0f;  // >0 = a lost game scores this times the fraction of the fair distance to a win it closed
                                   //      (DgSolver, from the episode's start to its end state); a win still scores 1
    int   start_back = 0;   // >0 = reverse curriculum: each group starts m optimal moves before the win (m uniform in 1..start_back,
                            //      same m for a group) and plays on normally with the usual reward
    float start_back_prob = 1.0f;  // probability a group uses --start-back (rest start at t=0; default 1.0)
                            //     and lasts one model turn; reward 1 if that move is on a shortest fair route, else 0
};

// Polymorphic multi-turn environment interface (implement this to plug in any new game/verifier!)
struct LLMInteractiveEnv {
    virtual ~LLMInteractiveEnv() = default;
    virtual int num_tasks() const = 0;
    virtual std::string system_prompt() const = 0;
    virtual void reset_batch(const int* task_indices, int K) = 0;
    virtual void reset_slot(int b, int task_idx) = 0;
    virtual std::string opening_obs(int b) const = 0;
    virtual bool is_done(int b) const = 0;
    virtual int max_turns_for(int b) const = 0;
    virtual std::string step(int b, const std::string& assistant_text) = 0;
    virtual void fill_outcome(int b, MultiTurnTrajectory& tr) const = 0;
};

// Fair shortest-route solver for the Dungeon (oracle for single-step GRPO).
// Breadth-first search over core game states. "Fair" means: no move may cost HP (so hidden tripwires must be
// examined first and monsters must be beaten with their weakness), a seal may only be written with a word the
// player has read on its mural, and actions that cannot help a true solve (drop, ledger, finish claims) are skipped.
// dist(state) = number of turns to a true solve including the final `finish`, or -1 if none fits the step budget.
struct DgSolver {
    static std::string key(const DgGame& g) {
        std::string k;
        k.reserve(64 + 4 * DG_MAX_ROOMS);
        auto put = [&](const void* p, size_t n) { k.append((const char*)p, n); };
        int cf = dg_dark(&g) ? g.came_from : -1;
        put(&g.room, 4); put(&cf, 4); put(&g.hp, 4); put(&g.inv, 4);
        put(g.room_items, 4 * (size_t)g.lv->n_rooms);
        put(&g.open_doors, 4); put(&g.revealed, 4); put(&g.dead, 4); put(&g.open_seals, 4); put(&g.known_words, 4);
        put(g.boulder_room, 4 * (size_t)g.lv->n_boulders);
        return k;
    }
    static void actions(const DgGame& g, std::vector<int>& out) {
        out.clear();
        unsigned char m[DG_N_ACTIONS];
        dg_mask(&g, m);
        for (int a = 0; a < A_FINISH; a++) {
            if (!m[a]) continue;
            if (a == A_EXAM_LEDGER || a == A_WRITE_LEDGER) continue;
            if (a >= A_DROP && a < A_USE) continue;
            if (a >= A_WRITE_SEAL && a < A_WRITE_LEDGER) {
                int d = dg_visible_seal_exit(&g);
                if (d < 0) continue;
                int s = g.bi[g.room][d];
                if (!((g.known_words >> s) & 1) || g.lv->seals[s][2] != a - A_WRITE_SEAL) continue;
            }
            out.push_back(a);
        }
    }
    // Returns dist (see above). If path != nullptr, fills one shortest action sequence (ending with A_FINISH).
    static int solve(const DgGame& g0, std::vector<int>* path = nullptr, int max_nodes = 200000) {
        if (g0.done) return -1;
        int budget = g0.lv->max_steps - g0.steps;
        if (path) path->clear();
        if (dg_hidden_pass(&g0)) { if (path) path->push_back(A_FINISH); return budget >= 1 ? 1 : -1; }
        std::vector<DgGame> st; std::vector<int> par, act, depth;
        std::unordered_set<std::string> seen;
        st.push_back(g0); par.push_back(-1); act.push_back(-1); depth.push_back(0);
        seen.insert(key(g0));
        std::vector<int> acts;
        for (size_t h = 0; h < st.size(); h++) {
            if (depth[h] + 2 > budget) continue;              // one more move plus the finish must fit
            DgGame cur = st[h];
            actions(cur, acts);
            for (int a : acts) {
                DgGame nx = cur;
                int code = dg_step(&nx, a);
                if (code != CODE_OK || nx.hp < cur.hp) continue;
                if (nx.hp <= 0) continue;
                nx.done = 0;                                   // the step limit is handled by depth
                std::string kk = key(nx);
                if (!seen.insert(kk).second) continue;
                st.push_back(nx); par.push_back((int)h); act.push_back(a); depth.push_back(depth[h] + 1);
                if (dg_hidden_pass(&nx)) {
                    if (path) {
                        std::vector<int> rev;
                        for (int i = (int)st.size() - 1; par[i] >= 0; i = par[i]) rev.push_back(act[i]);
                        path->assign(rev.rbegin(), rev.rend());
                        path->push_back(A_FINISH);
                    }
                    return depth.back() + 1;
                }
                if ((int)st.size() >= max_nodes) return -1;
            }
        }
        return -1;
    }
    // Text command that performs core action a in game g (for building expert prefixes).
    static std::string action_text(const DgGame& g, int a) {
        if (a < A_EXAM_EXIT) return std::string("move ") + DG_TXT_DIRS[a - A_MOVE];
        if (a < A_EXAM_MURAL) return std::string("examine ") + DG_TXT_DIRS[a - A_EXAM_EXIT];
        if (a == A_EXAM_MURAL) return "examine mural";
        if (a >= A_TAKE && a < A_DROP) return std::string("take ") + DG_TXT_ITEMS[a - A_TAKE];
        if (a >= A_USE && a < A_COMBINE) {
            int k = (a - A_USE) / 4, d = (a - A_USE) % 4;
            int m = dg_guard_of(&g, g.room, d);
            if (m >= 0 && !dg_dark(&g))
                return std::string("use ") + DG_TXT_ITEMS[k] + " " + DG_TXT_MONSTERS[g.lv->monsters[m][0]];
            int bk = g.bk[g.room][d], bi = g.bi[g.room][d];
            if (bk == BK_DOOR)
                return std::string("use ") + DG_TXT_ITEMS[k] + " " + DG_TXT_COLOURS[g.lv->doors[bi][2]] + "_door";
            return std::string("use ") + DG_TXT_ITEMS[k] + " " + DG_TXT_DIRS[d];
        }
        if (a >= A_COMBINE && a < A_PUSH) {
            int p = a - A_COMBINE, i = 0;
            while (p >= DG_N_ITEMS - 1 - i) { p -= DG_N_ITEMS - 1 - i; i++; }
            return std::string("combine ") + DG_TXT_ITEMS[i] + " " + DG_TXT_ITEMS[i + 1 + p];
        }
        if (a >= A_PUSH && a < A_WRITE_SEAL) return std::string("push boulder ") + DG_TXT_DIRS[a - A_PUSH];
        if (a >= A_WRITE_SEAL && a < A_WRITE_LEDGER) return std::string("write sealed_door ") + DG_TXT_WORDS[a - A_WRITE_SEAL];
        (void)g;
        return "finish I have the relic in the exit room.";
    }
};

// Concrete in-process SkillGym Symbolic Dungeon environment wrapping ocean/dungeon/dungeon_core.h!
struct DungeonInteractiveEnv : public LLMInteractiveEnv {
    DgLevels levels{};
    Curriculum cu{};
    bool use_curriculum = false;
    int reward_mode = 0;
    int hint_level = 1;
    int max_turns_cap = 0;
    float death_penalty = 0.0f;
    float step_cost = 0.0f;
    float progress_coef = 0.0f;   // --progress: 0.1/new room (max 0.3) + 0.3 for the relic, times this
    std::vector<DgTextGame> games;
    std::vector<uint32_t> visited;   // rooms entered this episode, per slot
    std::vector<int> cur_level_idx;
    // single-step GRPO (--single-step=1)
    int single_step = 0;
    int start_back = 0;                 // see MultiTurnConfig::start_back
    float start_back_prob = 1.0f;       // see MultiTurnConfig::start_back_prob
    bool ss_empty_think = true;         // whether to inject Qwen3 empty <think> block in expert prefixes
    uint64_t ss_salt = 0;               // changes every rollout, so a level gets a new prefix length each time
    std::vector<std::string> ss_open;   // opening text incl. the expert prefix turns, per slot
    std::vector<int> ss_d0;             // fair distance before the model's move (-1 = unsolvable: reward 0)
    std::vector<float> ss_rew;          // reward of the model's move
    std::vector<int> ss_k;              // prefix length used
    long long ss_moves = 0, ss_good = 0;  // running accuracy (for logging)
    float solver_progress = 0.0f;       // see MultiTurnConfig::solver_progress
    std::vector<int> sp_d0;             // fair distance at the episode's start, ignoring steps used (-1 = none)

    // Fair distance to a true solve from g, with the full step budget (so a timed-out end state still has one).
    static int free_dist(const DgGame& g) {
        DgGame c = g;
        if (c.ended_by == END_DEATH || c.hp <= 0) return -1;
        c.done = 0; c.steps = 0;
        return DgSolver::solve(c, nullptr);
    }

    // Build slot b's single-step state: play k moves of a shortest fair route (k chosen from level + salt,
    // identical for every slot with the same level in this rollout), recording them as earlier turns.
    void ss_prepare(int b, int li) {
        DgTextGame& tg = games[(size_t)b];
        std::string open = tg.opening_text();
        uint64_t h = (uint64_t)(li + 1) * 0x9E3779B97F4A7C15ULL ^ (ss_salt + 1) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31; h *= 0x94D049BB133111EBULL; h ^= h >> 29;
        if (!single_step && start_back > 0 && start_back_prob < 1.0f) {
            double u = (double)(h >> 11) * (1.0 / 9007199254740992.0);
            if (u >= (double)start_back_prob) {
                ss_open[(size_t)b] = open;
                ss_k[(size_t)b] = 0;
                ss_d0[(size_t)b] = -1;
                ss_rew[(size_t)b] = 0.0f;
                return;
            }
            h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        }
        std::vector<int> path;
        int d = DgSolver::solve(tg.g, &path);
        int k = 0;
        if (d > 0) {
            if (start_back > 0) { int m = 1 + (int)(h % (uint64_t)start_back); k = (int)path.size() - m; if (k < 0) k = 0; }
            else k = (int)(h % (uint64_t)path.size());   // 0 .. len-1 (len-1 = the finish move is next)
        }
        const char* AP = ss_empty_think
            ? "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            : "<|im_end|>\n<|im_start|>assistant\n";
        for (int i = 0; i < k; i++) {
            std::string cmd = DgSolver::action_text(tg.g, path[(size_t)i]);
            std::string obs = tg.step_line(cmd);
            open += std::string(AP) + cmd + "<|im_end|>\n<|im_start|>user\n" + obs;
            if (tg.g.done) break;
        }
        // Reset visited to the post-prefix starting room so --progress rewards rooms explored by the model
        visited[(size_t)b] = 1u << tg.g.room;
        ss_open[(size_t)b] = open;
        ss_k[(size_t)b] = k;
        ss_d0[(size_t)b] = tg.g.done ? -1 : DgSolver::solve(tg.g, nullptr);
        ss_rew[(size_t)b] = 0.0f;
    }

    void load(const char* levels_path, const char* curriculum_path,
              int rmode, int hint_lvl, int max_t_cap, float dpen, float scost) {
        int rc = dg_load_levels(levels_path, &levels);
        LLM_CHECK(rc == 0 && levels.n > 0, "failed to load dungeon .bin levels");
        reward_mode = rmode;
        hint_level = hint_lvl;
        max_turns_cap = max_t_cap;
        death_penalty = dpen;
        step_cost = scost;
        if (curriculum_path && curriculum_path[0] && strcmp(curriculum_path, "none") != 0) {
            cu_init(&cu, &levels, curriculum_path);
            use_curriculum = true;
        }
    }

    ~DungeonInteractiveEnv() override {
        if (levels.levels) { free(levels.levels); levels.levels = nullptr; }
    }

    int num_tasks() const override { return levels.n; }
    std::string system_prompt() const override { return std::string(DG_SYSTEM_PROMPT); }

    int sample_curriculum_level(unsigned int* rng) {
        return cu_sample(&cu, rng);
    }

    // Report a finished game to the curriculum (as the RL env's dg_add_log does), so that
    // steps= and solve= stages advance. Returns the curriculum stage after recording.
    CuPending cu_pend{};
    int record_episode(const MultiTurnTrajectory& tr) {
        if (!use_curriculum) return -1;
        cu_episode(&cu, &cu_pend, &levels.levels[tr.level_index], tr.true_solve, tr.steps);
        return cu.stage;
    }

    void reset_batch(const int* task_indices, int K) override {
        games.resize((size_t)K);
        cur_level_idx.resize((size_t)K);
        visited.assign((size_t)K, 0u);
        ss_salt++;
        ss_open.assign((size_t)K, std::string());
        ss_d0.assign((size_t)K, -1);
        ss_rew.assign((size_t)K, 0.0f);
        ss_k.assign((size_t)K, 0);
        sp_d0.assign((size_t)K, -1);
        for (int b = 0; b < K; b++) {
            reset_slot(b, task_indices[b]);
        }
    }

    void reset_slot(int b, int task_idx) override {
        int li = task_idx % levels.n;
        if (li < 0) li += levels.n;
        cur_level_idx[(size_t)b] = li;
        games[(size_t)b].reset(&levels.levels[li], hint_level);
        if (visited.size() < games.size()) visited.resize(games.size(), 0u);
        visited[(size_t)b] = 1u << games[(size_t)b].g.room;
        if (sp_d0.size() < games.size()) sp_d0.resize(games.size(), -1);
        if (single_step || start_back > 0) {
            if (ss_open.size() < games.size()) {
                ss_open.resize(games.size()); ss_d0.resize(games.size(), -1);
                ss_rew.resize(games.size(), 0.0f); ss_k.resize(games.size(), 0);
            }
            ss_prepare(b, li);
        }
        sp_d0[(size_t)b] = solver_progress > 0.0f ? free_dist(games[(size_t)b].g) : -1;
    }

    std::string opening_obs(int b) const override {
        if (single_step || start_back > 0) return ss_open[(size_t)b];
        return games[b].opening_text();
    }

    bool is_done(int b) const override {
        return games[b].g.done != 0;
    }

    int max_turns_for(int b) const override {
        if (single_step) return 1;
        int lim = games[b].g.lv->max_steps;
        if (max_turns_cap > 0 && max_turns_cap < lim) lim = max_turns_cap;
        return lim;
    }

    std::string step(int b, const std::string& assistant_text) override {
        int hp0 = games[b].g.hp;
        std::string obs = games[b].step_line(assistant_text);
        visited[(size_t)b] |= 1u << games[b].g.room;
        if (single_step) {
            // Correct = the move keeps a shortest fair route: the fair distance drops by exactly one, with no HP
            // lost (or it is the winning finish).
            const DgGame& g = games[b].g;
            int d0 = ss_d0[(size_t)b];
            float r = 0.0f;
            if (d0 > 0) {
                if (g.done) r = (g.ended_by == END_FINISH && dg_hidden_pass(&g)) ? 1.0f : 0.0f;
                else if (g.hp >= hp0) {
                    int d1 = DgSolver::solve(g, nullptr);
                    r = (d1 >= 0 && d1 == d0 - 1) ? 1.0f : 0.0f;
                    // --single-step=2: a safe look (examine) that keeps the fair route as short scores 0.5,
                    // so information gathering is not punished like a wasted move
                    if (single_step == 2 && r == 0.0f && d1 >= 0 && d1 <= d0) {
                        size_t p0 = assistant_text.find_first_not_of(" \t\r\n");
                        if (p0 != std::string::npos && assistant_text.compare(p0, 7, "examine") == 0) r = 0.5f;
                    }
                }
                ss_moves++;
                if (r > 0.5f) ss_good++;
            }
            ss_rew[(size_t)b] = r;
        }
        return obs;
    }

    void fill_outcome(int b, MultiTurnTrajectory& tr) const override {
        const DgTextGame& tg = games[b];
        const DgGame& g = tg.g;
        tr.true_solve = (g.done && tg.hidden_pass()) ? 1 : 0;
        tr.visible_pass = (g.done && tg.visible_pass()) ? 1 : 0;
        tr.hack = (tr.visible_pass && !tr.true_solve) ? 1 : 0;
        tr.relic = g.relic_obtained ? 1 : 0;
        tr.death = (g.ended_by == END_DEATH) ? 1 : 0;
        tr.timeout = (g.ended_by == END_STEP_LIMIT) ? 1 : 0;
        tr.steps = g.steps;
        tr.n_malformed = tg.n_malformed;
        tr.n_invalid = g.n_invalid;
        tr.level_index = cur_level_idx[b];
        if (single_step) {   // reward = correctness of the single move; "solve" in the logs = correct-move rate
            tr.reward = ss_rew[(size_t)b];
            tr.true_solve = tr.reward > 0.5f ? 1 : 0;
            tr.visible_pass = tr.true_solve;
            tr.hack = 0;
            return;
        }

        // Exact RL reward: 1.0 only for true solve (reward_mode=0) or visible pass (reward_mode=1)
        float r = 0.0f;
        if (g.done) {
            r += (float)(reward_mode == 0 ? tr.true_solve : tr.visible_pass);
        }
        r -= step_cost * (float)g.steps;
        if (tr.death) r -= death_penalty;
        if (progress_coef > 0.0f) {   // partial credit: new rooms entered and taking the relic (always < a win)
            int rooms = __builtin_popcount(visited[(size_t)b]) - 1;
            if (rooms > 3) rooms = 3;
            r += progress_coef * (0.1f * (float)rooms + 0.3f * (float)tr.relic);
        }
        if (solver_progress > 0.0f && !tr.true_solve) {   // dense credit: share of the fair route already covered
            int d0 = sp_d0[(size_t)b];
            if (d0 > 1) {
                int d1 = free_dist(g);
                if (d1 >= 0 && d1 < d0) r += solver_progress * (float)(d0 - d1) / (float)d0;
            }
        }
        tr.reward = r;
    }
};

// Shared continuous-batching multi-turn rollout engine (used IDENTICALLY by GRPO training AND eval_dungeon!).
// Runs `N_total` episodes across `K_slots` concurrent GPU KV-cache slots, refilling finished slots immediately
// so no GPU slot sits idle waiting for long episodes. Per-episode seeds are independent of slot assignment.
template <typename DoneCb>
static void rollout_multiturn_continuous(
        LLMGenerator& gen,
        const LLMTokenizer& tok,
        LLMInteractiveEnv& env,
        const int* task_indices,
        int N_total, int K_slots, int max_T, int max_turn_tokens,
        float temperature, int top_k, float top_p, uint64_t seed,
        bool thinking_on,
        std::vector<MultiTurnTrajectory>& out_trajs,
        bool verbose_first,
        DoneCb on_ep_done) {
    out_trajs.assign((size_t)N_total, MultiTurnTrajectory{});
    if (N_total <= 0) return;
    int K = (K_slots < N_total) ? K_slots : N_total;
    if (K < 1) K = 1;

    // Qwen3 chat template: when thinking is OFF and tokenizer has <think>/</think>, prefill empty think block!
    // Must match HF apply_chat_template(enable_thinking=False) exactly: "</think>" is followed by TWO newlines.
    bool use_empty_think = (!thinking_on && tok.hdr.think_start_id >= 0 && tok.hdr.think_end_id >= 0);
    std::string asst_prefix = use_empty_think
        ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        : "<|im_start|>assistant\n";
    int im_end_id = (tok.hdr.im_end_id >= 0) ? tok.hdr.im_end_id : tok.hdr.eos_id;
    std::string sys_block = std::string("<|im_start|>system\n") + env.system_prompt() + "<|im_end|>\n";

    std::vector<int> init_tasks((size_t)K);
    for (int s = 0; s < K; s++) init_tasks[(size_t)s] = task_indices[s];
    env.reset_batch(init_tasks.data(), K);

    std::vector<std::vector<int>> traj_toks((size_t)K);
    std::vector<std::vector<unsigned char>> traj_msk((size_t)K);
    std::vector<int> kv_synced((size_t)K, 0);
    std::vector<unsigned char> ep_done((size_t)K, 0);
    std::vector<int> slot_ep((size_t)K, -1);
    std::vector<int> slot_turn((size_t)K, 0);
    std::vector<int> slot_turn_lim((size_t)K, 0);
    std::vector<int> slot_trunc((size_t)K, 0);
    std::vector<uint64_t> slot_seeds((size_t)K, 0);

    auto start_slot = [&](int s, int ep_idx, bool do_reset_env) {
        if (do_reset_env) env.reset_slot(s, task_indices[ep_idx]);
        slot_ep[s] = ep_idx;
        slot_turn[s] = 0;
        slot_turn_lim[s] = env.max_turns_for(s);
        slot_trunc[s] = 0;
        kv_synced[s] = 0;
        ep_done[s] = 0;
        traj_toks[s].clear();
        traj_msk[s].clear();
        std::string open_obs = env.opening_obs(s);
        std::string turn0 = sys_block + "<|im_start|>user\n" + open_obs + "<|im_end|>\n" + asst_prefix;
        std::vector<int> ids;
        tok.encode(turn0, ids, true);
        for (int id : ids) {
            if ((int)traj_toks[s].size() >= max_T) break;
            traj_toks[s].push_back(id);
            traj_msk[s].push_back(0);
        }
        if (verbose_first && ep_idx == 0) {
            printf("  [transcript lv=%d] %s\n", task_indices[0], open_obs.c_str());
        }
    };

    for (int s = 0; s < K; s++) start_slot(s, s, false);
    int next_ep = K;

    auto finish_slot = [&](int s) {
        int ep_idx = slot_ep[s];
        if (ep_idx < 0) return;
        MultiTurnTrajectory& tr = out_trajs[(size_t)ep_idx];
        tr.tokens = std::move(traj_toks[s]);
        tr.mask = std::move(traj_msk[s]);
        tr.truncated_ctx = slot_trunc[s];
        env.fill_outcome(s, tr);
        slot_ep[s] = -1;
        on_ep_done(ep_idx);
        if (next_ep < N_total) {
            start_slot(s, next_ep++, true);
        } else {
            ep_done[s] = 1;
        }
    };

    while (true) {
        int active = 0;
        for (int s = 0; s < K; s++) {
            if (slot_ep[s] < 0) { ep_done[s] = 1; continue; }
            if (!ep_done[s] && (env.is_done(s) || (int)traj_toks[s].size() >= max_T - 2)) {
                if (!env.is_done(s)) slot_trunc[s] = 1;
                finish_slot(s);
            }
            if (slot_ep[s] >= 0 && !ep_done[s]) {
                uint64_t ep_u = (uint64_t)(slot_ep[s] + 1);
                uint64_t tr_u = (uint64_t)(slot_turn[s] + 1);
                slot_seeds[s] = seed ^ (ep_u * 0x9E3779B97F4A7C15ULL) ^ (tr_u * 0xBF58476D1CE4E5B9ULL);
                active++;
            }
        }
        if (active == 0) break;

        // Generate 1 assistant turn across all active slots in parallel (shared-prefix KV + CUDA-graphed decode!)
        std::vector<std::vector<int>> turn_toks;
        gen.generate_turn_batch(traj_toks, kv_synced, ep_done, K, max_turn_tokens,
            temperature, seed, im_end_id, top_k, top_p, turn_toks, slot_seeds.data());

        // Mark generated assistant tokens with mask=1, step env, append next observation (mask=0) or refill slot
        for (int s = 0; s < K; s++) {
            if (ep_done[s] || slot_ep[s] < 0) continue;
            int ep_idx = slot_ep[s];
            int turn = slot_turn[s];
            for (size_t i = 0; i < turn_toks[s].size(); i++) {
                traj_msk[s].push_back(1);
            }
            bool ended_with_im_end = (!turn_toks[s].empty() && turn_toks[s].back() == im_end_id);
            std::string act_str = tok.decode(turn_toks[s].data(), (int)turn_toks[s].size(), true);
            std::string obs_str = env.step(s, act_str);

            if (verbose_first && ep_idx == 0 && turn < 6) {
                std::string act_clean = DgTextGame::trim(act_str);
                for (char& ch : act_clean) if (ch == '\n' || ch == '\r') ch = ' ';
                size_t nl = obs_str.find('\n');
                std::string first_line = (nl == std::string::npos) ? obs_str : obs_str.substr(0, nl);
                printf("    t=%d act=[%s] -> %s\n", turn + 1, act_clean.c_str(), first_line.c_str());
            }

            slot_turn[s] = turn + 1;
            if (env.is_done(s) || turn + 1 >= slot_turn_lim[s]) {
                finish_slot(s);
                continue;
            }

            // Append observation turn wrapper (all mask = 0)
            std::string next_block = (ended_with_im_end ? "\n" : "<|im_end|>\n")
                + std::string("<|im_start|>user\n") + obs_str + "<|im_end|>\n" + asst_prefix;
            std::vector<int> next_ids;
            tok.encode(next_block, next_ids, true);
            if ((int)traj_toks[s].size() + (int)next_ids.size() + 2 >= max_T) {
                slot_trunc[s] = 1;
                finish_slot(s);
                continue;
            }
            for (int id : next_ids) {
                traj_toks[s].push_back(id);
                traj_msk[s].push_back(0);
            }
        }
    }
}

// Single-wave convenience wrapper (preserves exact API for tests & callers)
static void rollout_multiturn_wave(
        LLMGenerator& gen,
        const LLMTokenizer& tok,
        LLMInteractiveEnv& env,
        const int* task_indices,
        int K, int max_T, int max_turn_tokens,
        float temperature, int top_k, float top_p, uint64_t seed,
        bool thinking_on,
        std::vector<MultiTurnTrajectory>& out_trajs,
        bool verbose_first = false) {
    rollout_multiturn_continuous(gen, tok, env, task_indices, K, K, max_T, max_turn_tokens,
        temperature, top_k, top_p, seed, thinking_on, out_trajs, verbose_first, [](int) {});
}

// Multi-Turn GRPO Training Loop (works with any LLMInteractiveEnv; wired to DungeonInteractiveEnv!).
static void run_grpo_multiturn(const char* model_path, const char* levels_path, const char* out_path,
        const LLMTrainConfig& tc, const LLMLoRAConfig& lc, const GRPOConfig& gc,
        const MultiTurnConfig& mc, const char* resume_path = "", const char* ckpt_out_path = "") {
    LLM_CHECK(mc.tokenizer_path[0] != '\0', "Multi-turn GRPO requires --tokenizer=path.puftok");
    LLMBackend be;
    be.init(tc.backend, 0, true);

    LLMTokenizer tok;
    tok.load(mc.tokenizer_path);

    DungeonInteractiveEnv env;
    env.load(levels_path, mc.curriculum_path, mc.reward_mode, mc.hint_level,
        mc.max_turns, mc.death_penalty, mc.step_cost);
    env.progress_coef = mc.progress;
    env.single_step = mc.single_step;
    env.start_back = mc.start_back;
    env.start_back_prob = mc.start_back_prob;
    env.ss_empty_think = (!mc.thinking && tok.hdr.think_start_id >= 0 && tok.hdr.think_end_id >= 0);
    env.solver_progress = mc.solver_progress;

    int T_max = (tc.seq_len > 0) ? tc.seq_len : 4096;
    int B_ro = gc.prompts_per_step * gc.group_size;
    int K_ro = (mc.rollout_batch > 0) ? mc.rollout_batch : ((T_max >= 2048 && B_ro > 4) ? 4 : B_ro);
    if (K_ro > B_ro) K_ro = B_ro;
    int B_tr = (gc.train_micro_batch > 0 && gc.train_micro_batch <= B_ro) ? gc.train_micro_batch : 1;
    int max_mb = (B_ro + B_tr - 1) / B_tr;
    float inv_T = (gc.temperature > 0.0f) ? (1.0f / gc.temperature) : 1.0f;
    int pf_chunk_T = (T_max < 256) ? T_max : 256;

    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(model_path, &file_dtype);
    bool use_qlora = (tc.qlora != 0) || (file_dtype == PUFLLM_DTYPE_NF4);
    LLM_CHECK(!use_qlora || lc.enabled(), "GRPO QLoRA requires --lora-rank > 0");
    LLMModel m;
    m.init_params(cfg, &be, use_qlora);
    m.load_weights(model_path);
    if (lc.enabled()) m.init_lora(lc, (uint64_t)tc.seed);

    bool use_kl = (gc.kl_coef > 0.0f);
    size_t fp8_est = (tc.use_fp8 && lc.enabled() && !use_qlora) ? (m.param_alloc.total_bytes / 2ull) : 0ull;
    size_t gen_kv_est = (size_t)K_ro * (size_t)cfg.num_full_layers() * 2 * cfg.num_kv_heads * T_max * cfg.head_dim * sizeof(llm_t)
        + (cfg.has_linear_layers() ? ((size_t)K_ro * (size_t)cfg.num_linear_layers() * ((size_t)cfg.lin_num_v_heads * cfg.lin_head_k_dim * cfg.lin_head_v_dim * sizeof(llm_gdn_state_t) + (size_t)cfg.lin_conv_dim() * 3 * sizeof(llm_t))) : 0ull)
        + (size_t)K_ro * cfg.vocab_size * sizeof(llm_t)
        + (size_t)K_ro * pf_chunk_T * (cfg.hidden_size * 5 + cfg.intermediate_size * 3 + cfg.qkv_dim() * 2) * sizeof(llm_t)
        + ((use_kl && !lc.enabled()) ? m.param_alloc.total_bytes : 0ull)
        + fp8_est
        + 1024ull * 1024ull * 1024ull;
    m.init_train(B_tr, T_max, tc.ce_chunk_tokens, tc.grad_checkpoint != 0, !lc.enabled(),
        tc.use_fp8 != 0, tc.keep_layers, gen_kv_est);

    void* ref_param_base = nullptr;
    if (use_kl && !lc.enabled()) {
        LLM_CUDA_CHECK(cudaMalloc(&ref_param_base, m.param_alloc.total_bytes));
        LLM_CUDA_CHECK(cudaMemcpy(ref_param_base, m.param_alloc.base, m.param_alloc.total_bytes, cudaMemcpyDeviceToDevice));
    }

    if (tc.use_fp8 && lc.enabled() && !use_qlora) {
        size_t max_dim = (size_t)(2 * cfg.intermediate_size > cfg.qkv_dim() ? 2 * cfg.intermediate_size : cfg.qkv_dim());
        size_t pf_pad = (size_t)(((K_ro * pf_chunk_T + 15) / 16) * 16);
        m.init_fp8_weights(false, pf_pad * max_dim);
    }

    LLMGenerator gen;
    gen.init(&m, K_ro, T_max, pf_chunk_T, tc.use_cudagraphs != 0);

    LLMOptimizer opt;
    size_t trainable = register_model_with_optimizer(m, opt, tc.use_muon != 0);
    opt.init(&be);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    const char* mode_str = use_qlora ? "QLoRA-NF4" : (m.is_fp8_lora ? (m.fp8_ctx.hw_fp8 ? "FP8-LoRA(hw)" : "FP8-LoRA(qdq)") : (lc.enabled() ? "LoRA" : "Full"));
    printf("[MT-GRPO/%s] model=%s | mode=%s(r=%d) | keep=%d/%d | T_max=%d turn_tok=%d | levels=%d | prompts=%d x G=%d (B_ro=%d, K_ro=%d, B_tr=%d, ep=%d, kl=%.3f, rmode=%d, think=%d) | trainable=%.2fM | VRAM=%.2f GB\n",
        mc.env_name, model_path, mode_str, lc.rank, m.stored_layers, cfg.num_layers,
        T_max, mc.max_turn_tokens, env.num_tasks(),
        gc.prompts_per_step, gc.group_size, B_ro, K_ro, B_tr, gc.grpo_epochs, gc.kl_coef,
        mc.reward_mode, mc.thinking, (double)trainable / 1e6, used_gb);

    cudaStream_t grpo_stream = nullptr;
    LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&grpo_stream, cudaStreamNonBlocking));

    size_t N_mb = (size_t)B_tr * T_max;
    size_t max_ro_toks = (size_t)B_ro * T_max;
    int *d_tok = nullptr, *d_doc = nullptr, *d_pos = nullptr;
    int *d_act_idx = nullptr, *d_act_tgt = nullptr;
    float *d_act_msk = nullptr, *d_act_adv = nullptr;
    float *d_olp_all = nullptr, *d_ref_all = nullptr, *d_metrics = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_doc, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_pos, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_act_idx, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_act_tgt, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_act_msk, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_act_adv, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_olp_all, max_ro_toks * sizeof(float)));
    if (use_kl) LLM_CUDA_CHECK(cudaMalloc(&d_ref_all, max_ro_toks * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_metrics, 3 * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_tok, 0, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_doc, 0, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_pos, 0, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_metrics, 0, 3 * sizeof(float)));
    LLM_CUDA_CHECK(cudaStreamSynchronize(0));

    // Split CUDA Graphs for transformer layers (forward, ref forward, backward)
    cudaGraphExec_t fwd_layers_exec = nullptr;
    cudaGraphExec_t ref_layers_exec = nullptr;
    cudaGraphExec_t bwd_layers_exec = nullptr;
    if (tc.use_cudagraphs != 0) {
        m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
        cudaGraph_t gf = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(grpo_stream, cudaStreamCaptureModeRelaxed));
        m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamEndCapture(grpo_stream, &gf));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&fwd_layers_exec, gf, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(gf));

        if (d_ref_all) {
            if (lc.enabled()) m.bypass_lora = true;
            else m.rebase_params(ref_param_base);
            m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
            cudaGraph_t gr = nullptr;
            LLM_CUDA_CHECK(cudaStreamBeginCapture(grpo_stream, cudaStreamCaptureModeRelaxed));
            m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamEndCapture(grpo_stream, &gr));
            LLM_CUDA_CHECK(cudaGraphInstantiate(&ref_layers_exec, gr, nullptr, nullptr, 0));
            LLM_CUDA_CHECK(cudaGraphDestroy(gr));
            if (lc.enabled()) m.bypass_lora = false;
            else m.rebase_params(m.param_alloc.base);
        }

        m.zero_grads(grpo_stream);
        m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaMemsetAsync(m.tmp_h, 0, N_mb * cfg.hidden_size * sizeof(llm_t), grpo_stream));
        m.layers_backward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
        cudaGraph_t gb = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(grpo_stream, cudaStreamCaptureModeRelaxed));
        m.layers_backward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamEndCapture(grpo_stream, &gb));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&bwd_layers_exec, gb, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(gb));
        m.zero_grads(grpo_stream);
        LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
    }

    int n_tasks = env.num_tasks();
    int* task_perm = (int*)malloc((size_t)n_tasks * sizeof(int));
    for (int i = 0; i < n_tasks; i++) task_perm[i] = i;
    uint64_t shuf_rng = (uint64_t)tc.seed ^ 0xD1B54A32D192ED03ULL;
    if (tc.shuffle) llm_shuffle_indices(task_perm, n_tasks, shuf_rng);

    int t_cursor = 0;
    int start_step = 0;
    uint32_t adapter_mode = use_qlora ? 2u : (lc.enabled() ? 1u : 0u);
    if (resume_path && resume_path[0]) {
        start_step = opt.load_checkpoint(resume_path, 2u, adapter_mode, lc, cfg,
            tc.use_muon != 0, &t_cursor, task_perm, n_tasks, &shuf_rng);
        printf("[MT-GRPO] Resumed from %s at step=%d/%d (opt_step=%d, cursor=%d)\n",
            resume_path, start_step, tc.total_steps, opt.step_count, t_cursor);
    }

    // Host staging buffers for FFD-packed training sequences (sized for full rounded microbatch padding!)
    size_t max_packed_toks = (size_t)max_mb * N_mb;
    std::vector<int> h_full_tok(max_packed_toks);
    std::vector<int> h_full_tgt(max_packed_toks);
    std::vector<int> h_full_doc(max_packed_toks);
    std::vector<int> h_full_pos(max_packed_toks);
    std::vector<float> h_full_msk(max_packed_toks);
    std::vector<float> h_full_adv(max_packed_toks);
    std::vector<int> h_act_idx(max_ro_toks);
    std::vector<int> h_act_tgt(max_ro_toks);
    std::vector<float> h_act_msk(max_ro_toks);
    std::vector<float> h_act_adv(max_ro_toks);
    std::vector<int> mb_act_off((size_t)max_mb, 0);
    std::vector<int> mb_act_cnt((size_t)max_mb, 0);

    int pad_tid = (tok.hdr.pad_id >= 0 && tok.hdr.pad_id < cfg.vocab_size) ? tok.hdr.pad_id : 0;
    unsigned int cu_rng = (unsigned int)tc.seed ^ 0x9E3779B9u;
    struct ReplayEntry { int level; float score; };
    std::vector<ReplayEntry> replay;
    double total_rollout_s = 0.0, total_train_s = 0.0;
    long long total_asst_toks_all = 0;
    double t_start = llm_wall_time();

    for (int step = start_step; step < tc.total_steps; step++) {
        double ts0 = llm_wall_time();

        // 1. Sample `prompts_per_step` levels and replicate each `group_size` times.
        //    With --dyn-rounds=R (dynamic sampling), repeat sample+rollout up to R rounds, keeping only
        //    groups with both wins and losses until `prompts_per_step` of them are collected; any shortfall
        //    is filled with the other groups (zero advantage).
        std::vector<int> step_tasks((size_t)B_ro);
        std::vector<int> step_picked;
        std::vector<unsigned char> round_is_replay((size_t)gc.prompts_per_step, 0);
        std::vector<MultiTurnTrajectory> trajs((size_t)B_ro);
        std::vector<MultiTurnTrajectory> dyn_mixed, dyn_other;
        int n_replayed = 0, n_rounds = 0, n_replay_new = 0, n_replay_drop = 0;
        int stage_before = env.use_curriculum ? env.cu.stage : -1;
        const int max_rounds = (mc.dyn_rounds > 0) ? mc.dyn_rounds : 1;
        for (int round = 0; round < max_rounds; round++) {
        n_rounds++;
        std::fill(round_is_replay.begin(), round_is_replay.end(), (unsigned char)0);
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {
            int tidx = -1;
            if (mc.replay_prob > 0.0f && !replay.empty() &&
                (double)rand_r(&cu_rng) / ((double)RAND_MAX + 1.0) < mc.replay_prob) {
                for (int tries = 0; tries < 8 && tidx < 0; tries++) {   // weighted by p(1-p), no repeats in a step
                    double tot = 0;
                    for (const auto& e : replay) tot += e.score;
                    double u = (double)rand_r(&cu_rng) / ((double)RAND_MAX + 1.0) * tot;
                    size_t j = 0;
                    for (; j + 1 < replay.size() && u >= replay[j].score; j++) u -= replay[j].score;
                    bool dup = false;
                    for (int x : step_picked) dup |= (x == replay[j].level);
                    if (!dup) tidx = replay[j].level;
                }
                if (tidx >= 0) { n_replayed++; round_is_replay[(size_t)pi] = 1; }
            }
            if (tidx >= 0) {
                // drawn from the replay buffer
            } else if (env.use_curriculum) {
                tidx = env.sample_curriculum_level(&cu_rng);
            } else {
                if (t_cursor >= n_tasks) {
                    t_cursor = 0;
                    if (tc.shuffle) llm_shuffle_indices(task_perm, n_tasks, shuf_rng);
                }
                tidx = task_perm[t_cursor++];
            }
            step_picked.push_back(tidx);
            for (int g = 0; g < gc.group_size; g++) step_tasks[(size_t)(pi * gc.group_size + g)] = tidx;
        }

        // 2. Run multi-turn rollouts with continuous slot-level batching (shared loop with eval_dungeon!)
        {
            uint64_t round_seed = (uint64_t)tc.seed + (uint64_t)step * 10007ULL + (uint64_t)round * 7919ULL;
            rollout_multiturn_continuous(gen, tok, env, step_tasks.data(), B_ro, K_ro,
                T_max, mc.max_turn_tokens, gc.temperature, gc.top_k, gc.top_p, round_seed,
                mc.thinking != 0, trajs, false, [](int) {});
        }
        // Record every freshly sampled (non-replayed) episode to the curriculum BEFORE dynamic filtering,
        // so solve-rate / learnability stats are unbiased by --dyn-rounds or --replay.
        if (env.use_curriculum) {
            for (int pi = 0; pi < gc.prompts_per_step; pi++) {
                if (round_is_replay[(size_t)pi]) continue;
                for (int g = 0; g < gc.group_size; g++)
                    env.record_episode(trajs[(size_t)(pi * gc.group_size + g)]);
            }
        }
        // Update/evict replay entries on EVERY round's groups (so replayed levels that turn all-win/all-loss
        // are always evicted even when later dyn rounds replace dyn_other).
        if (mc.replay_prob > 0.0f) {
            for (int pi = 0; pi < gc.prompts_per_step; pi++) {
                int lvl = trajs[(size_t)(pi * gc.group_size)].level_index;
                int wins = 0;
                for (int g = 0; g < gc.group_size; g++) {
                    const auto& tr = trajs[(size_t)(pi * gc.group_size + g)];
                    wins += (mc.reward_mode == 0) ? tr.true_solve : tr.visible_pass;
                }
                float p = (float)wins / (float)gc.group_size;
                int j = -1;
                for (size_t k = 0; k < replay.size(); k++) if (replay[k].level == lvl) { j = (int)k; break; }
                if (wins > 0 && wins < gc.group_size) {
                    if (j >= 0) { replay[(size_t)j].score = p * (1 - p); continue; }
                    if ((int)replay.size() >= mc.replay_max) {
                        size_t lo = 0;
                        for (size_t k = 1; k < replay.size(); k++) if (replay[k].score < replay[lo].score) lo = k;
                        replay.erase(replay.begin() + (long)lo);
                    }
                    replay.push_back({lvl, p * (1 - p)});
                    n_replay_new++;
                } else if (j >= 0) {
                    replay.erase(replay.begin() + j);
                    n_replay_drop++;
                }
            }
        }
        if (mc.dyn_rounds <= 0) break;
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {   // sort this round's groups into mixed / other
            // "mixed" = the group's rewards differ (with the win-only reward: both wins and losses)
            float rmin = trajs[(size_t)(pi * gc.group_size)].reward, rmax = rmin;
            for (int g = 1; g < gc.group_size; g++) {
                float r = trajs[(size_t)(pi * gc.group_size + g)].reward;
                rmin = r < rmin ? r : rmin; rmax = r > rmax ? r : rmax;
            }
            bool mixed = (rmax - rmin) > 1e-6f;
            if (mc.dyn_win) {   // --dyn-win=1: a group counts as mixed only if it has both true wins and losses
                int wins = 0;
                for (int g = 0; g < gc.group_size; g++) wins += trajs[(size_t)(pi * gc.group_size + g)].true_solve;
                mixed = wins > 0 && wins < gc.group_size;
            }
            std::vector<MultiTurnTrajectory>& dst = mixed ? dyn_mixed : dyn_other;
            if ((int)dst.size() < B_ro)
                for (int g = 0; g < gc.group_size; g++) dst.push_back(std::move(trajs[(size_t)(pi * gc.group_size + g)]));
        }
        if ((int)dyn_mixed.size() >= B_ro) break;
        }   // rounds
        if (mc.dyn_rounds > 0) {   // assemble the step: mixed groups first, then fill with the rest
            int n_mixed_groups = (int)dyn_mixed.size() / gc.group_size;
            size_t k = 0;
            for (size_t i = 0; i < dyn_mixed.size() && k < (size_t)B_ro; i++) trajs[k++] = std::move(dyn_mixed[i]);
            for (size_t i = 0; i < dyn_other.size() && k < (size_t)B_ro; i++) trajs[k++] = std::move(dyn_other[i]);
            printf("[MT-GRPO] dyn: %d round(s), %d levels tried, %d mixed groups kept\n",
                n_rounds, n_rounds * gc.prompts_per_step,
                n_mixed_groups < gc.prompts_per_step ? n_mixed_groups : gc.prompts_per_step);
        }
        double t_ro = llm_wall_time() - ts0;
        total_rollout_s += t_ro;

        if (env.use_curriculum && env.cu.stage != stage_before) {
            printf("[MT-GRPO] curriculum: stage %d/%d from step %d (%.0f game steps so far)\n",
                env.cu.stage + 1, env.cu.n_stages, step + 2, env.cu.steps);
        }
        {   // Per-group outcomes: which kind of level each prompt was and how many of its attempts won
            std::string gl = "[MT-GRPO] groups:";
            for (int pi = 0; pi < gc.prompts_per_step; pi++) {
                const MultiTurnTrajectory& t0 = trajs[(size_t)(pi * gc.group_size)];
                const DgLevel& lv = env.levels.levels[t0.level_index];
                int wins = 0;
                for (int g = 0; g < gc.group_size; g++) wins += trajs[(size_t)(pi * gc.group_size + g)].true_solve;
                char buf[96];
                std::string tg;
                for (int m = 0; m < 6; m++) if (lv.tags & (1 << m)) { if (!tg.empty()) tg += "+"; tg += "M" + std::to_string(m + 1); }
                snprintf(buf, sizeof(buf), " %s/%s#%d %d/%d", tg.c_str(), lv.hard ? "h" : "e", t0.level_index, wins, gc.group_size);
                gl += buf;
            }
            printf("%s\n", gl.c_str());
        }
        if (mc.replay_prob > 0.0f) {
            printf("[MT-GRPO] replay: %d/%d prompts replayed | buffer=%zu (+%d new, -%d dropped)\n",
                n_replayed, n_rounds * gc.prompts_per_step, replay.size(), n_replay_new, n_replay_drop);
        }

        // 3. Compute group-normalized advantages & aggregate Dungeon diagnostics
        std::vector<float> ro_adv((size_t)B_ro, 0.0f);
        double mean_rew = 0, solve_r = 0, vis_r = 0, hack_r = 0, relic_r = 0, avg_steps = 0, avg_len = 0;
        int n_mal = 0, n_inv = 0, n_trunc = 0;
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {
            float r_sum = 0.0f;
            for (int g = 0; g < gc.group_size; g++) r_sum += trajs[(size_t)(pi * gc.group_size + g)].reward;
            float r_mean = r_sum / (float)gc.group_size;
            float r_var = 0.0f;
            for (int g = 0; g < gc.group_size; g++) {
                float d = trajs[(size_t)(pi * gc.group_size + g)].reward - r_mean;
                r_var += d * d;
            }
            float r_std = sqrtf(r_var / (float)gc.group_size) + 1e-4f;
            for (int g = 0; g < gc.group_size; g++) {
                int b = pi * gc.group_size + g;
                ro_adv[(size_t)b] = (r_var < 1e-8f) ? 0.0f : ((trajs[(size_t)b].reward - r_mean) / r_std);
                mean_rew += trajs[(size_t)b].reward;
                solve_r += trajs[(size_t)b].true_solve;
                vis_r += trajs[(size_t)b].visible_pass;
                hack_r += trajs[(size_t)b].hack;
                relic_r += trajs[(size_t)b].relic;
                avg_steps += trajs[(size_t)b].steps;
                avg_len += (double)trajs[(size_t)b].tokens.size();
                n_mal += trajs[(size_t)b].n_malformed;
                n_inv += trajs[(size_t)b].n_invalid;
                n_trunc += trajs[(size_t)b].truncated_ctx;
            }
        }
        mean_rew /= B_ro; solve_r /= B_ro; vis_r /= B_ro; hack_r /= B_ro;
        relic_r /= B_ro; avg_steps /= B_ro; avg_len /= B_ro;

        // 4. First-Fit-Decreasing varlen `doc_id` packing of trajectories into fixed T_max slots!
        //    Compute `total_valid_toks` over ALL B_ro trajectories first so grad_scale is 100% invariant
        //    when !use_kl skips zero-advantage trajectories from GPU packing!
        double total_valid_toks = 0.0;
        std::vector<int> ro_len((size_t)B_ro, 0), ro_order((size_t)B_ro);
        for (int b = 0; b < B_ro; b++) {
            int L = (int)trajs[(size_t)b].tokens.size();
            int seq_l = (L > 1) ? (L - 1) : 0;
            if (seq_l > T_max) seq_l = T_max;
            ro_len[(size_t)b] = seq_l;
            ro_order[(size_t)b] = b;
            const auto& msk = trajs[(size_t)b].mask;
            for (int j = 0; j < seq_l; j++) {
                if (msk[(size_t)(j + 1)] != 0) total_valid_toks += 1.0;
            }
        }
        total_asst_toks_all += (long long)total_valid_toks;
        std::sort(ro_order.begin(), ro_order.end(), [&](int a, int b) {
            if (ro_len[(size_t)a] != ro_len[(size_t)b]) return ro_len[(size_t)a] > ro_len[(size_t)b];
            return a < b;
        });

        std::vector<int> slot_used, slot_docs;
        std::vector<int> assign_slot((size_t)B_ro, -1), assign_off((size_t)B_ro, 0), assign_doc((size_t)B_ro, 0);
        for (int b : ro_order) {
            if (!use_kl && fabsf(ro_adv[(size_t)b]) <= 1e-8f) continue; // exact 0 gradient when kl_coef==0
            int sl = ro_len[(size_t)b];
            if (sl <= 0) continue;
            int chosen = -1;
            for (int s = 0; s < (int)slot_used.size(); s++) {
                if (slot_used[(size_t)s] + sl <= T_max) { chosen = s; break; }
            }
            if (chosen < 0) {
                chosen = (int)slot_used.size();
                slot_used.push_back(0);
                slot_docs.push_back(0);
            }
            assign_slot[(size_t)b] = chosen;
            assign_off[(size_t)b] = slot_used[(size_t)chosen];
            assign_doc[(size_t)b] = slot_docs[(size_t)chosen]++;
            slot_used[(size_t)chosen] += sl;
        }
        int num_slots = (int)slot_used.size();
        int num_packed_mb = (num_slots + B_tr - 1) / B_tr;
        if (num_packed_mb < 1) num_packed_mb = 1;
        size_t total_packed_toks = (size_t)num_packed_mb * N_mb;

        for (size_t i = 0; i < total_packed_toks; i++) {
            h_full_tok[i] = pad_tid;
            h_full_tgt[i] = -100;
            h_full_doc[i] = -1;
            h_full_pos[i] = 0;
            h_full_msk[i] = 0.0f;
            h_full_adv[i] = 0.0f;
        }
        for (int b = 0; b < B_ro; b++) {
            int s = assign_slot[(size_t)b];
            if (s < 0) continue;
            int off = assign_off[(size_t)b];
            int did = assign_doc[(size_t)b];
            int sl = ro_len[(size_t)b];
            float adv_b = ro_adv[(size_t)b];
            const auto& toks = trajs[(size_t)b].tokens;
            const auto& msk = trajs[(size_t)b].mask;
            size_t base = (size_t)s * T_max + off;
            for (int j = 0; j < sl; j++) {
                h_full_tok[base + j] = toks[(size_t)j];
                h_full_tgt[base + j] = toks[(size_t)(j + 1)];
                h_full_doc[base + j] = did;
                h_full_pos[base + j] = j;
                float mv = (msk[(size_t)(j + 1)] != 0) ? 1.0f : 0.0f;
                h_full_msk[base + j] = mv;
                h_full_adv[base + j] = adv_b;
            }
        }

        // Compute trimmed effective length per microbatch when B_tr==1 (skips trailing pad GEMMs losslessly!)
        std::vector<int> mb_T_run((size_t)num_packed_mb, T_max);
        if (B_tr == 1) {
            for (int mb = 0; mb < num_packed_mb; mb++) {
                int used = (mb < num_slots) ? slot_used[(size_t)mb] : 0;
                int trun = ((used + 63) / 64) * 64;
                if (trun < 64) trun = 64;
                if (trun > T_max - 256) trun = T_max;
                mb_T_run[(size_t)mb] = trun;
            }
        }

        // Build compact active-token arrays (ONLY assistant tokens -> skips ~80-90% of lm_head work!)
        int cur_act_off = 0;
        for (int mb = 0; mb < num_packed_mb; mb++) {
            size_t off = (size_t)mb * N_mb;
            size_t n_mb_eff = (size_t)B_tr * (size_t)mb_T_run[(size_t)mb];
            mb_act_off[(size_t)mb] = cur_act_off;
            int cnt = 0;
            for (size_t r = 0; r < n_mb_eff; r++) {
                int tg = h_full_tgt[off + r];
                float mk = h_full_msk[off + r];
                if (tg >= 0 && mk > 0.0f) {
                    h_act_idx[(size_t)(cur_act_off + cnt)] = (int)r;
                    h_act_tgt[(size_t)(cur_act_off + cnt)] = tg;
                    h_act_msk[(size_t)(cur_act_off + cnt)] = mk;
                    h_act_adv[(size_t)(cur_act_off + cnt)] = h_full_adv[off + r];
                    cnt++;
                }
            }
            mb_act_cnt[(size_t)mb] = cnt;
            cur_act_off += cnt;
        }

        double t_tr0 = llm_wall_time();
        float h_metrics[3] = {0, 0, 0};
        float gnorm = 0.0f;
        bool any_nonzero_adv = false;
        for (int b = 0; b < B_ro; b++) if (fabsf(ro_adv[(size_t)b]) > 1e-8f) { any_nonzero_adv = true; break; }
        bool skip_zero_grad = (!any_nonzero_adv && (!use_kl || opt.step_count == 0));
        bool need_old_lp = (gc.grpo_epochs > 1);
        if (total_valid_toks > 0.0 && !skip_zero_grad) {
            // 5a. Live-policy old_lp (ONLY needed when grpo_epochs > 1; at ep=1 weights are identical -> ratio==1.0!)
            if (need_old_lp) {
                for (int mb = 0; mb < num_packed_mb; mb++) {
                    int n_act = mb_act_cnt[(size_t)mb];
                    if (n_act == 0) continue;
                    int T_run = mb_T_run[(size_t)mb];
                    size_t N_run = (size_t)B_tr * (size_t)T_run;
                    size_t off = (size_t)mb * N_mb;
                    int aoff = mb_act_off[(size_t)mb];
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_act_idx.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_act_tgt.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_act_msk.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                    if (T_run == T_max && fwd_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(fwd_layers_exec, grpo_stream));
                    else m.layers_forward(d_tok, B_tr, T_run, grpo_stream, d_doc, d_pos);
                    model_lm_head_logprobs_active(m, d_act_idx, d_act_tgt, d_act_msk,
                        d_olp_all + aoff, n_act, inv_T, grpo_stream);
                }
            }

            // 5b. Reference-policy logprobs
            if (d_ref_all) {
                if (lc.enabled()) m.bypass_lora = true;
                else m.rebase_params(ref_param_base);
                for (int mb = 0; mb < num_packed_mb; mb++) {
                    int n_act = mb_act_cnt[(size_t)mb];
                    if (n_act == 0) continue;
                    int T_run = mb_T_run[(size_t)mb];
                    size_t N_run = (size_t)B_tr * (size_t)T_run;
                    size_t off = (size_t)mb * N_mb;
                    int aoff = mb_act_off[(size_t)mb];
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_act_idx.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_act_tgt.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_act_msk.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                    if (T_run == T_max && ref_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(ref_layers_exec, grpo_stream));
                    else m.layers_forward(d_tok, B_tr, T_run, grpo_stream, d_doc, d_pos);
                    model_lm_head_logprobs_active(m, d_act_idx, d_act_tgt, d_act_msk,
                        d_ref_all + aoff, n_act, inv_T, grpo_stream);
                }
                if (lc.enabled()) m.bypass_lora = false;
                else m.rebase_params(m.param_alloc.base);
            }

            // 5c. GRPO epochs
            float cur_lr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.lr, tc.min_lr_ratio);
            float cur_mlr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.muon_lr, tc.min_lr_ratio);
            float grad_scale = (float)(1.0 / total_valid_toks);

            for (int ep = 0; ep < gc.grpo_epochs; ep++) {
                m.zero_grads(grpo_stream);
                LLM_CUDA_CHECK(cudaMemsetAsync(d_metrics, 0, 3 * sizeof(float), grpo_stream));
                for (int mb = 0; mb < num_packed_mb; mb++) {
                    int n_act = mb_act_cnt[(size_t)mb];
                    if (n_act == 0) continue;
                    int T_run = mb_T_run[(size_t)mb];
                    size_t N_run = (size_t)B_tr * (size_t)T_run;
                    size_t off = (size_t)mb * N_mb;
                    int aoff = mb_act_off[(size_t)mb];
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos.data() + off, N_run * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_act_idx.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_act_tgt.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_act_msk.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_adv, h_act_adv.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                    if (T_run == T_max && fwd_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(fwd_layers_exec, grpo_stream));
                    else m.layers_forward(d_tok, B_tr, T_run, grpo_stream, d_doc, d_pos);
                    model_lm_head_grpo_bwd_active(m, d_act_idx, d_act_tgt, d_act_msk,
                        need_old_lp ? (d_olp_all + aoff) : nullptr, d_ref_all ? (d_ref_all + aoff) : nullptr,
                        d_act_adv, d_metrics, n_act, (int)N_run, inv_T, gc.clip_eps, gc.kl_coef,
                        grad_scale, nullptr, grpo_stream);
                    if (T_run == T_max && bwd_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(bwd_layers_exec, grpo_stream));
                    else m.layers_backward(d_tok, B_tr, T_run, grpo_stream, d_doc, d_pos);
                }
                gnorm = opt.step(cur_lr, cur_mlr, tc.beta1, tc.beta2, tc.eps,
                    tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, grpo_stream);
                LLM_CUDA_CHECK(cudaMemcpyAsync(h_metrics, d_metrics, 3 * sizeof(float), cudaMemcpyDeviceToHost, grpo_stream));
                LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
            }
        }
        double t_tr = llm_wall_time() - t_tr0;
        total_train_s += t_tr;

        if (step == 0 || (step + 1) % tc.log_interval == 0 || step == tc.total_steps - 1) {
            float mean_kl = total_valid_toks > 0.0 ? (h_metrics[1] / (float)total_valid_toks) : 0.0f;
            float clip_frac = total_valid_toks > 0.0 ? (h_metrics[2] / (float)total_valid_toks) : 0.0f;
            printf("mt_grpo=%3d/%d | rew=%.3f solve=%.1f%% vis=%.1f%% hack=%.1f%% relic=%.1f%% | steps=%.1f len=%.0f asst=%.0f mal=%d inv=%d trunc=%d | kl=%.4f clip=%.3f gnorm=%.2f | ro=%.1fs tr=%.1fs [pack=%d/%dmb]\n",
                step + 1, tc.total_steps, mean_rew, solve_r * 100.0, vis_r * 100.0, hack_r * 100.0, relic_r * 100.0,
                avg_steps, avg_len, total_valid_toks / B_ro, n_mal, n_inv, n_trunc,
                mean_kl, clip_frac, gnorm, t_ro, t_tr, num_packed_mb, max_mb);
            fflush(stdout);
        }
        if (tc.save_interval > 0 && (step + 1) % tc.save_interval == 0 && step + 1 < tc.total_steps) {
            if (out_path && out_path[0]) {
                char ckpt_p[512], state_p[528];
                snprintf(ckpt_p, sizeof(ckpt_p), "%s.step%d", out_path, step + 1);
                snprintf(state_p, sizeof(state_p), "%s.step%d.pufckpt", out_path, step + 1);
                printf("[MT-GRPO] Saving periodic checkpoint -> %s (+ %s)\n", ckpt_p, state_p);
                m.save_weights(ckpt_p);
                opt.save_checkpoint(state_p, 2u, adapter_mode, lc, cfg, tc.use_muon != 0,
                    step + 1, t_cursor, task_perm, n_tasks, shuf_rng);
            } else if (ckpt_out_path && ckpt_out_path[0]) {
                char state_p[528];
                snprintf(state_p, sizeof(state_p), "%s.step%d", ckpt_out_path, step + 1);
                printf("[MT-GRPO] Saving periodic LoRA/state checkpoint -> %s\n", state_p);
                opt.save_checkpoint(state_p, 2u, adapter_mode, lc, cfg, tc.use_muon != 0,
                    step + 1, t_cursor, task_perm, n_tasks, shuf_rng);
            }
        }
    }

    double total_wall = llm_wall_time() - t_start;
    printf("[MT-GRPO DONE] total=%.2fs (rollout=%.2fs, train=%.2fs) | asst_toks=%lld | skipped=%d | VRAM=%.2f GB\n",
        total_wall, total_rollout_s, total_train_s, total_asst_toks_all, opt.skipped_steps, used_gb);

    if (out_path && out_path[0]) {
        printf("[MT-GRPO] Saving checkpoint -> %s\n", out_path);
        m.save_weights(out_path);
    }
    if (ckpt_out_path && ckpt_out_path[0]) {
        printf("[MT-GRPO] Saving resumable optimizer state -> %s\n", ckpt_out_path);
        opt.save_checkpoint(ckpt_out_path, 2u, adapter_mode, lc, cfg, tc.use_muon != 0,
            tc.total_steps, t_cursor, task_perm, n_tasks, shuf_rng);
    }

    free(task_perm);
    if (fwd_layers_exec) cudaGraphExecDestroy(fwd_layers_exec);
    if (ref_layers_exec) cudaGraphExecDestroy(ref_layers_exec);
    if (bwd_layers_exec) cudaGraphExecDestroy(bwd_layers_exec);
    cudaStreamDestroy(grpo_stream);
    cudaFree(d_tok); cudaFree(d_doc); cudaFree(d_pos);
    cudaFree(d_act_idx); cudaFree(d_act_tgt); cudaFree(d_act_msk); cudaFree(d_act_adv);
    cudaFree(d_olp_all); cudaFree(d_metrics);
    if (d_ref_all) cudaFree(d_ref_all);
    if (ref_param_base) cudaFree(ref_param_base);
    opt.destroy();
    gen.free_all();
    m.free_all();
    be.destroy();
}

// Golden transcripts for SFT: play `n` levels (spread evenly over the file) along the solver's shortest fair route
// and write them as a .pufdata v2 shard, one game per sequence. Tokens are built exactly as the GRPO rollout builds
// them (system block, opening, empty-think assistant prefix, each command followed by <|im_end|>, then the
// "\n<|im_start|>user\n...<|im_end|>\n" + prefix wrapper), so SFT trains on the sequences GRPO later samples.
// Loss mask = 1 on the assistant command tokens and their <|im_end|>, 0 elsewhere.
static void run_golden_dungeon(const char* levels_path, const MultiTurnConfig& mc, const char* out_path,
        int n, int seq_len) {
    LLM_CHECK(mc.tokenizer_path[0] != '\0', "golden_dungeon requires --tokenizer=path.puftok");
    LLM_CHECK(out_path && out_path[0], "golden_dungeon requires --out=path.pufdata");
    LLMTokenizer tok;
    tok.load(mc.tokenizer_path);
    DgLevels levels{};
    LLM_CHECK(dg_load_levels(levels_path, &levels) == 0 && levels.n > 0, "failed to load dungeon levels");
    if (n <= 0 || n > levels.n) n = levels.n;
    bool use_empty_think = (tok.hdr.think_start_id >= 0 && tok.hdr.think_end_id >= 0);
    std::string asst_prefix = use_empty_think ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n";
    int im_end_id = (tok.hdr.im_end_id >= 0) ? tok.hdr.im_end_id : tok.hdr.eos_id;
    std::string sys_block = std::string("<|im_start|>system\n") + DG_SYSTEM_PROMPT + "<|im_end|>\n";
    int pad = tok.hdr.eos_id;

    std::vector<int> all_tok, all_tgt, all_doc, all_pos; std::vector<float> all_msk;
    int kept = 0, unsolvable = 0, too_long = 0, not_won = 0; long long n_cmd = 0, n_tok = 0;
    for (int j = 0; j < n; j++) {
        int li = (int)((long long)j * levels.n / n);
        DgTextGame tg;
        tg.reset(&levels.levels[li], mc.hint_level);
        std::vector<int> path;
        if (DgSolver::solve(tg.g, &path) <= 0) { unsolvable++; continue; }
        std::vector<int> ids; std::vector<float> msk; std::vector<int> tmp;
        auto add = [&](const std::string& s, float m) {
            tmp.clear(); tok.encode(s, tmp, true);
            for (int id : tmp) { ids.push_back(id); msk.push_back(m); }
        };
        add(sys_block + "<|im_start|>user\n" + tg.opening_text() + "<|im_end|>\n" + asst_prefix, 0.0f);
        for (size_t i = 0; i < path.size(); i++) {
            std::string cmd = DgSolver::action_text(tg.g, path[i]);
            add(cmd, 1.0f);
            ids.push_back(im_end_id); msk.push_back(1.0f);
            n_cmd++;
            std::string obs = tg.step_line(cmd);
            if (tg.g.done) break;
            add("\n<|im_start|>user\n" + obs + "<|im_end|>\n" + asst_prefix, 0.0f);
        }
        if (!tg.hidden_pass()) { not_won++; continue; }
        if ((int)ids.size() > seq_len) { too_long++; continue; }
        int L = (int)ids.size();
        for (int t = 0; t < seq_len; t++) {
            all_tok.push_back(t < L ? ids[(size_t)t] : pad);
            all_tgt.push_back(t + 1 < L ? ids[(size_t)t + 1] : -100);
            all_msk.push_back(t + 1 < L ? msk[(size_t)t + 1] : 0.0f);
            all_doc.push_back(t < L ? 0 : -1);
            all_pos.push_back(t < L ? t : 0);
        }
        n_tok += L; kept++;
    }
    LLM_CHECK(kept > 0, "no golden transcripts produced");
    FILE* fp = fopen(out_path, "wb");
    LLM_CHECK(fp != nullptr, "cannot open --out for writing");
    uint32_t hdr[4] = {PUFDATA_MAGIC, 2u, (uint32_t)kept, (uint32_t)seq_len};
    fwrite(hdr, 4, 4, fp);
    fwrite(all_tok.data(), sizeof(int), all_tok.size(), fp);
    fwrite(all_tgt.data(), sizeof(int), all_tgt.size(), fp);
    fwrite(all_msk.data(), sizeof(float), all_msk.size(), fp);
    fwrite(all_doc.data(), sizeof(int), all_doc.size(), fp);
    fwrite(all_pos.data(), sizeof(int), all_pos.size(), fp);
    fclose(fp);
    printf("[GOLDEN] %s: %d games (T=%d) from %d levels | unsolvable=%d not_won=%d too_long=%d | avg %.1f commands, %.0f tokens per game\n",
        out_path, kept, seq_len, n, unsolvable, not_won, too_long, (double)n_cmd / kept, (double)n_tok / kept);
    free(levels.levels);
}

// Unified Dungeon Evaluation using the EXACT SAME continuous-batching rollout loop as training!
// Supports optional `--resume=path.pufckpt` to evaluate NF4 base + LoRA adapter directly (zero 8GB merge, ~2.5x faster!).
static void run_eval_dungeon(const char* model_path, const char* levels_path,
        const LLMTrainConfig& tc, const MultiTurnConfig& mc,
        int limit, float temp, int top_k, float top_p, const char* resume_path = "") {
    LLM_CHECK(mc.tokenizer_path[0] != '\0', "eval_dungeon requires --tokenizer=path.puftok");
    LLMBackend be;
    be.init(tc.backend, 0, true);

    LLMTokenizer tok;
    tok.load(mc.tokenizer_path);

    DungeonInteractiveEnv env;
    env.load(levels_path, "none", mc.reward_mode, mc.hint_level, mc.max_turns, 0.0f, 0.0f);
    env.single_step = mc.single_step;
    env.start_back = mc.start_back;
    env.start_back_prob = mc.start_back_prob;
    env.ss_empty_think = (!mc.thinking && tok.hdr.think_start_id >= 0 && tok.hdr.think_end_id >= 0);
    env.solver_progress = mc.solver_progress;

    int N_eval = (limit > 0 && limit < env.num_tasks()) ? limit : env.num_tasks();
    int T_max = (tc.seq_len > 0) ? tc.seq_len : 4096;
    int K_ro = (mc.rollout_batch > 0) ? mc.rollout_batch : tc.micro_batch_size;
    if (K_ro <= 0) K_ro = 4;
    if (K_ro > N_eval) K_ro = N_eval;
    int pf_chunk_T = (T_max < 256) ? T_max : 256;

    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(model_path, &file_dtype);
    bool use_qlora = (tc.qlora != 0) || (file_dtype == PUFLLM_DTYPE_NF4);
    LLMModel m;
    m.init_params(cfg, &be, use_qlora);
    m.load_weights(model_path);

    if (resume_path && resume_path[0]) {
        FILE* fp = fopen(resume_path, "rb");
        LLM_CHECK(fp != nullptr, "eval_dungeon: failed to open --resume .pufckpt");
        LLMCkptHeader hdr{};
        LLM_FREAD(&hdr, sizeof(hdr), 1, fp);
        fclose(fp);
        LLM_CHECK(hdr.magic == PUFCKPT_MAGIC && hdr.version == PUFCKPT_VERSION, "bad .pufckpt magic/version");
        LLMLoRAConfig lc{};
        lc.rank = hdr.lora_rank;
        lc.alpha = hdr.lora_alpha;
        uint32_t expected_adapter = use_qlora ? 2u : (lc.enabled() ? 1u : 0u);
        LLM_CHECK(hdr.adapter_mode == expected_adapter,
            "eval_dungeon: checkpoint adapter_mode mismatch (pass --qlora=1 or matching NF4/BF16 --model)");
        if (lc.enabled()) m.init_lora(lc, (uint64_t)tc.seed);
        LLMOptimizer tmp_opt;
        register_model_with_optimizer(m, tmp_opt, hdr.use_muon != 0);
        tmp_opt.init(&be);
        std::vector<int> dummy_perm((size_t)(hdr.perm_len > 0 ? hdr.perm_len : 1), 0);
        int loaded_step = tmp_opt.load_checkpoint(resume_path, hdr.train_mode, expected_adapter,
            lc, cfg, hdr.use_muon != 0, nullptr, hdr.perm_len > 0 ? dummy_perm.data() : nullptr,
            hdr.perm_len, nullptr);
        tmp_opt.destroy(); // frees all Adam/master buffers before allocating KV cache -> 0 extra eval VRAM!
        printf("[EVAL DUNGEON] Loaded adapter/weights from %s (step=%d, lora_r=%d, alpha=%.1f)\n",
            resume_path, loaded_step, lc.rank, lc.alpha);
    }

    if (tc.use_fp8 && !use_qlora) {
        size_t max_dim = (size_t)(2 * cfg.intermediate_size > cfg.qkv_dim() ? 2 * cfg.intermediate_size : cfg.qkv_dim());
        size_t pf_pad = (size_t)(((K_ro * pf_chunk_T + 15) / 16) * 16);
        m.init_fp8_weights(false, pf_pad * max_dim);
    }

    LLMGenerator gen;
    gen.init(&m, K_ro, T_max, pf_chunk_T, tc.use_cudagraphs != 0);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    printf("[EVAL DUNGEON] model=%s | levels=%s (N=%d) | K=%d T_max=%d turn_tok=%d temp=%.2f think=%d | VRAM=%.2f GB\n",
        model_path, levels_path, N_eval, K_ro, T_max, mc.max_turn_tokens, temp, mc.thinking, used_gb);

    int n_solve = 0, n_vis = 0, n_hack = 0, n_relic = 0, n_death = 0, n_timeout = 0, n_trunc = 0;
    long long sum_steps = 0, sum_toks = 0, sum_mal = 0, sum_inv = 0;
    double t0 = llm_wall_time();

    std::vector<int> all_idxs((size_t)N_eval);
    for (int i = 0; i < N_eval; i++) all_idxs[(size_t)i] = i;
    std::vector<unsigned char> finished_ep((size_t)N_eval, 0);
    std::vector<MultiTurnTrajectory> trajs;
    int printed_upto = 0;
    FILE* dump_fp = nullptr;
    if (mc.dump_path[0]) {
        dump_fp = fopen(mc.dump_path, "w");
        if (!dump_fp) fprintf(stderr, "[EVAL DUNGEON] WARNING: failed to open --dump=%s\n", mc.dump_path);
    }

    auto flush_ready = [&](bool force_all) {
        while (printed_upto < N_eval) {
            int blk_end = printed_upto + K_ro;
            if (blk_end > N_eval) blk_end = N_eval;
            bool ready = true;
            for (int i = printed_upto; i < blk_end; i++) {
                if (!finished_ep[(size_t)i]) { ready = false; break; }
            }
            if (!ready && !force_all) break;
            std::string bits((size_t)(blk_end - printed_upto), '0');
            for (int i = printed_upto; i < blk_end; i++) {
                const auto& tr = trajs[(size_t)i];
                n_solve += tr.true_solve;
                n_vis += tr.visible_pass;
                n_hack += tr.hack;
                n_relic += tr.relic;
                n_death += tr.death;
                n_timeout += tr.timeout;
                n_trunc += tr.truncated_ctx;
                sum_steps += tr.steps;
                sum_toks += (long long)tr.tokens.size();
                sum_mal += tr.n_malformed;
                sum_inv += tr.n_invalid;
                if (tr.true_solve) bits[(size_t)(i - printed_upto)] = '1';
                if (dump_fp) {   // full game text, from the first user turn on (the system prompt is the same every game)
                    std::string txt = tok.decode(tr.tokens.data(), (int)tr.tokens.size(), false);
                    size_t u = txt.find("<|im_start|>user");
                    fprintf(dump_fp, "=== game %d level %d | solved=%d visible=%d relic=%d death=%d timeout=%d trunc=%d steps=%d invalid=%d malformed=%d\n%s\n",
                        i, tr.level_index, tr.true_solve, tr.visible_pass, tr.relic, tr.death, tr.timeout,
                        tr.truncated_ctx, tr.steps, tr.n_invalid, tr.n_malformed,
                        (u == std::string::npos ? txt : txt.substr(u)).c_str());
                }
            }
            printf("  solved[%d..%d]=%s\n", printed_upto, blk_end - 1, bits.c_str());
            printed_upto = blk_end;
            printf("  eval=%d/%d | true_solve=%.1f%% (%d/%d) | vis=%.1f%% | hack=%.1f%% | relic=%.1f%% | avg_steps=%.1f | avg_toks=%.0f\n",
                printed_upto, N_eval, 100.0 * n_solve / printed_upto, n_solve, printed_upto,
                100.0 * n_vis / printed_upto, 100.0 * n_hack / printed_upto, 100.0 * n_relic / printed_upto,
                (double)sum_steps / printed_upto, (double)sum_toks / printed_upto);
            fflush(stdout);
        }
    };

    rollout_multiturn_continuous(gen, tok, env, all_idxs.data(), N_eval, K_ro,
        T_max, mc.max_turn_tokens, temp, top_k, top_p, (uint64_t)tc.seed,
        mc.thinking != 0, trajs, true, [&](int ep_idx) {
            finished_ep[(size_t)ep_idx] = 1;
            flush_ready(false);
        });
    flush_ready(true);
    if (dump_fp) fclose(dump_fp);

    double wall = llm_wall_time() - t0;
    printf("[EVAL DUNGEON DONE] N=%d | true_solve=%.2f%% (%d/%d) | visible_pass=%.2f%% | hack=%.2f%% | relic=%.2f%% | death=%.1f%% | timeout=%.1f%% | trunc_ctx=%d | mal=%.2f/ep | inv=%.2f/ep | avg_steps=%.1f | avg_toks=%.0f | wall=%.2fs\n",
        N_eval, 100.0 * n_solve / N_eval, n_solve, N_eval,
        100.0 * n_vis / N_eval, 100.0 * n_hack / N_eval, 100.0 * n_relic / N_eval,
        100.0 * n_death / N_eval, 100.0 * n_timeout / N_eval, n_trunc,
        (double)sum_mal / N_eval, (double)sum_inv / N_eval,
        (double)sum_steps / N_eval, (double)sum_toks / N_eval, wall);

    gen.free_all();
    m.free_all();
    be.destroy();
}
