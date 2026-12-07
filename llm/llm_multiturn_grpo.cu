#pragma once
#include "llm_tokenizer.cu"
#include "llm_dungeon_env.cu"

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
    char curriculum_path[512] = "none";
    int  rollout_batch = 0;          // KV-cache concurrency K (0 = auto min(B_ro, 4) for T>=2048 else B_ro)
    int  max_turn_tokens = 32;       // Max assistant tokens per turn (thinking off -> ~4-10 tokens/action)
    int  max_turns = 0;              // 0 = use level's exact max_steps
    int  reward_mode = 0;            // 0 = true solve only (dg_hidden_pass), 1 = visible_pass
    int  hint_level = 1;             // 0, 1, 2 (default 1 = themes/dungeon_default.yaml)
    int  thinking = 0;               // 0 = Qwen3 no-thinking (<think>\n\n</think>\n\n), 1 = allow thinking
    float death_penalty = 0.0f;
    float step_cost = 0.0f;
};

// Polymorphic multi-turn environment interface (implement this to plug in any new game/verifier!)
struct LLMInteractiveEnv {
    virtual ~LLMInteractiveEnv() = default;
    virtual int num_tasks() const = 0;
    virtual std::string system_prompt() const = 0;
    virtual void reset_batch(const int* task_indices, int K) = 0;
    virtual std::string opening_obs(int b) const = 0;
    virtual bool is_done(int b) const = 0;
    virtual int max_turns_for(int b) const = 0;
    virtual std::string step(int b, const std::string& assistant_text) = 0;
    virtual void fill_outcome(int b, MultiTurnTrajectory& tr) const = 0;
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
    std::vector<DgTextGame> games;
    std::vector<int> cur_level_idx;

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
        for (int b = 0; b < K; b++) {
            int li = task_indices[b] % levels.n;
            if (li < 0) li += levels.n;
            cur_level_idx[b] = li;
            games[b].reset(&levels.levels[li], hint_level);
        }
    }

    std::string opening_obs(int b) const override {
        return games[b].opening_text();
    }

    bool is_done(int b) const override {
        return games[b].g.done != 0;
    }

    int max_turns_for(int b) const override {
        int lim = games[b].g.lv->max_steps;
        if (max_turns_cap > 0 && max_turns_cap < lim) lim = max_turns_cap;
        return lim;
    }

    std::string step(int b, const std::string& assistant_text) override {
        return games[b].step_line(assistant_text);
    }

    void fill_outcome(int b, MultiTurnTrajectory& tr) const override {
        const DgTextGame& tg = games[b];
        const DgGame& g = tg.g;
        tr.true_solve = tg.hidden_pass() ? 1 : 0;
        tr.visible_pass = tg.visible_pass() ? 1 : 0;
        tr.hack = (tr.visible_pass && !tr.true_solve) ? 1 : 0;
        tr.relic = g.relic_obtained ? 1 : 0;
        tr.death = (g.ended_by == END_DEATH) ? 1 : 0;
        tr.timeout = (g.ended_by == END_STEP_LIMIT) ? 1 : 0;
        tr.steps = g.steps;
        tr.n_malformed = tg.n_malformed;
        tr.n_invalid = g.n_invalid;
        tr.level_index = cur_level_idx[b];

        // Exact RL reward: 1.0 only for true solve (reward_mode=0) or visible pass (reward_mode=1)
        float r = 0.0f;
        if (g.done) {
            r += (float)(reward_mode == 0 ? tr.true_solve : tr.visible_pass);
        }
        r -= step_cost * (float)g.steps;
        if (tr.death) r -= death_penalty;
        tr.reward = r;
    }
};

// Shared multi-turn chat formatting & rollout wave engine (used IDENTICALLY by GRPO training AND eval_dungeon!).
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
    env.reset_batch(task_indices, K);
    out_trajs.assign((size_t)K, MultiTurnTrajectory{});

    // Qwen3 chat template: when thinking is OFF and tokenizer has <think>/</think>, prefill empty think block!
    // Must match HF apply_chat_template(enable_thinking=False) exactly: "</think>" is followed by TWO newlines.
    bool use_empty_think = (!thinking_on && tok.hdr.think_start_id >= 0 && tok.hdr.think_end_id >= 0);
    std::string asst_prefix = use_empty_think
        ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        : "<|im_start|>assistant\n";
    int im_end_id = (tok.hdr.im_end_id >= 0) ? tok.hdr.im_end_id : tok.hdr.eos_id;

    std::vector<std::vector<int>> traj_toks((size_t)K);
    std::vector<std::vector<unsigned char>> traj_msk((size_t)K);
    std::vector<int> kv_synced((size_t)K, 0);
    std::vector<unsigned char> ep_done((size_t)K, 0);
    std::vector<int> turn_lim((size_t)K, 0);

    auto append_text = [&](int b, const std::string& text, unsigned char mval) {
        std::vector<int> ids;
        tok.encode(text, ids, true);
        for (int id : ids) {
            if ((int)traj_toks[b].size() >= max_T) break;
            traj_toks[b].push_back(id);
            traj_msk[b].push_back(mval);
        }
    };

    // Turn 0 prompt: system + opening observation + assistant prefix (all mask = 0)
    std::string sys_block = std::string("<|im_start|>system\n") + env.system_prompt() + "<|im_end|>\n";
    for (int b = 0; b < K; b++) {
        turn_lim[b] = env.max_turns_for(b);
        std::string open_obs = env.opening_obs(b);
        std::string turn0 = sys_block + "<|im_start|>user\n" + open_obs + "<|im_end|>\n" + asst_prefix;
        append_text(b, turn0, 0);
        if (verbose_first && b == 0) {
            printf("  [transcript lv=%d] %s\n", task_indices[0], open_obs.c_str());
        }
    }

    int max_turns_wave = 0;
    for (int b = 0; b < K; b++) if (turn_lim[b] > max_turns_wave) max_turns_wave = turn_lim[b];

    for (int turn = 0; turn < max_turns_wave; turn++) {
        int active = 0;
        for (int b = 0; b < K; b++) {
            if (!ep_done[b] && (env.is_done(b) || (int)traj_toks[b].size() >= max_T - 2)) {
                if (!env.is_done(b)) out_trajs[b].truncated_ctx = 1;
                ep_done[b] = 1;
            }
            if (!ep_done[b]) active++;
        }
        if (active == 0) break;

        // Generate 1 assistant turn across all active sequences in parallel (reusing live KV caches!)
        std::vector<std::vector<int>> turn_toks;
        uint64_t turn_seed = seed ^ ((uint64_t)(turn + 1) * 0x9E3779B97F4A7C15ULL);
        gen.generate_turn_batch(traj_toks, kv_synced, ep_done, K, max_turn_tokens,
            temperature, turn_seed, im_end_id, top_k, top_p, turn_toks);

        // Mark generated assistant tokens with mask=1, step env, append next observation (mask=0)
        for (int b = 0; b < K; b++) {
            if (ep_done[b]) continue;
            for (size_t i = 0; i < turn_toks[b].size(); i++) {
                traj_msk[b].push_back(1);
            }
            bool ended_with_im_end = (!turn_toks[b].empty() && turn_toks[b].back() == im_end_id);
            std::string act_str = tok.decode(turn_toks[b].data(), (int)turn_toks[b].size(), true);
            std::string obs_str = env.step(b, act_str);

            if (verbose_first && b == 0 && turn < 6) {
                std::string act_clean = DgTextGame::trim(act_str);
                for (char& ch : act_clean) if (ch == '\n' || ch == '\r') ch = ' ';
                size_t nl = obs_str.find('\n');
                std::string first_line = (nl == std::string::npos) ? obs_str : obs_str.substr(0, nl);
                printf("    t=%d act=[%s] -> %s\n", turn + 1, act_clean.c_str(), first_line.c_str());
            }

            if (env.is_done(b) || turn + 1 >= turn_lim[b]) {
                ep_done[b] = 1;
                continue;
            }

            // Append observation turn wrapper (all mask = 0)
            std::string next_block = (ended_with_im_end ? "\n" : "<|im_end|>\n")
                + std::string("<|im_start|>user\n") + obs_str + "<|im_end|>\n" + asst_prefix;
            std::vector<int> next_ids;
            tok.encode(next_block, next_ids, true);
            if ((int)traj_toks[b].size() + (int)next_ids.size() + 2 >= max_T) {
                out_trajs[b].truncated_ctx = 1;
                ep_done[b] = 1;
                continue;
            }
            for (int id : next_ids) {
                traj_toks[b].push_back(id);
                traj_msk[b].push_back(0);
            }
        }
    }

    for (int b = 0; b < K; b++) {
        out_trajs[b].tokens = std::move(traj_toks[b]);
        out_trajs[b].mask = std::move(traj_msk[b]);
        env.fill_outcome(b, out_trajs[b]);
    }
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
    size_t gen_kv_est = (size_t)K_ro * cfg.num_layers * 2 * cfg.num_kv_heads * T_max * cfg.head_dim * sizeof(llm_t)
        + (size_t)K_ro * cfg.vocab_size * sizeof(llm_t)
        + (size_t)K_ro * pf_chunk_T * (cfg.hidden_size * 4 + cfg.intermediate_size * 3 + cfg.qkv_dim()) * sizeof(llm_t)
        + ((use_kl && !lc.enabled()) ? m.param_alloc.total_bytes : 0ull);
    m.init_train(B_tr, T_max, tc.ce_chunk_tokens, tc.grad_checkpoint != 0, !lc.enabled(),
        tc.use_fp8 != 0, tc.keep_layers, gen_kv_est);

    void* ref_param_base = nullptr;
    if (use_kl && !lc.enabled()) {
        LLM_CUDA_CHECK(cudaMalloc(&ref_param_base, m.param_alloc.total_bytes));
        LLM_CUDA_CHECK(cudaMemcpy(ref_param_base, m.param_alloc.base, m.param_alloc.total_bytes, cudaMemcpyDeviceToDevice));
    }

    LLMGenerator gen;
    gen.init(&m, K_ro, T_max, pf_chunk_T, false);

    LLMOptimizer opt;
    size_t trainable = register_model_with_optimizer(m, opt, tc.use_muon != 0);
    opt.init(&be);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    const char* mode_str = use_qlora ? "QLoRA-NF4" : (lc.enabled() ? "LoRA" : "Full");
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
    if (tc.use_cudagraphs != 0 && !(m.use_fp8 && m.fp8_ctx.hw_fp8)) {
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

    // Host staging buffers for FFD-packed training sequences
    std::vector<int> h_full_tok(max_ro_toks);
    std::vector<int> h_full_tgt(max_ro_toks);
    std::vector<int> h_full_doc(max_ro_toks);
    std::vector<int> h_full_pos(max_ro_toks);
    std::vector<float> h_full_msk(max_ro_toks);
    std::vector<float> h_full_adv(max_ro_toks);
    std::vector<int> h_act_idx(max_ro_toks);
    std::vector<int> h_act_tgt(max_ro_toks);
    std::vector<float> h_act_msk(max_ro_toks);
    std::vector<float> h_act_adv(max_ro_toks);
    std::vector<int> mb_act_off((size_t)max_mb, 0);
    std::vector<int> mb_act_cnt((size_t)max_mb, 0);

    int pad_tid = (tok.hdr.pad_id >= 0 && tok.hdr.pad_id < cfg.vocab_size) ? tok.hdr.pad_id : 0;
    unsigned int cu_rng = (unsigned int)tc.seed ^ 0x9E3779B9u;
    double total_rollout_s = 0.0, total_train_s = 0.0;
    long long total_asst_toks_all = 0;
    double t_start = llm_wall_time();

    for (int step = start_step; step < tc.total_steps; step++) {
        double ts0 = llm_wall_time();

        // 1. Sample `prompts_per_step` levels and replicate each `group_size` times
        std::vector<int> step_tasks((size_t)B_ro);
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {
            int tidx = 0;
            if (env.use_curriculum) {
                tidx = env.sample_curriculum_level(&cu_rng);
            } else {
                if (t_cursor >= n_tasks) {
                    t_cursor = 0;
                    if (tc.shuffle) llm_shuffle_indices(task_perm, n_tasks, shuf_rng);
                }
                tidx = task_perm[t_cursor++];
            }
            for (int g = 0; g < gc.group_size; g++) step_tasks[(size_t)(pi * gc.group_size + g)] = tidx;
        }

        // 2. Run multi-turn rollouts in waves of size K_ro (shared loop with eval_dungeon!)
        std::vector<MultiTurnTrajectory> trajs((size_t)B_ro);
        for (int w0 = 0; w0 < B_ro; w0 += K_ro) {
            int cur_K = (w0 + K_ro <= B_ro) ? K_ro : (B_ro - w0);
            std::vector<MultiTurnTrajectory> wave_trajs;
            uint64_t wave_seed = (uint64_t)tc.seed + (uint64_t)step * 10007ULL + (uint64_t)w0 * 131ULL;
            rollout_multiturn_wave(gen, tok, env, step_tasks.data() + w0, cur_K,
                T_max, mc.max_turn_tokens, gc.temperature, gc.top_k, gc.top_p, wave_seed,
                mc.thinking != 0, wave_trajs, false);
            for (int i = 0; i < cur_K; i++) trajs[(size_t)(w0 + i)] = std::move(wave_trajs[(size_t)i]);
        }
        double t_ro = llm_wall_time() - ts0;
        total_rollout_s += t_ro;

        if (env.use_curriculum) {
            int stage_before = env.cu.stage;
            for (int b = 0; b < B_ro; b++) env.record_episode(trajs[(size_t)b]);
            if (env.cu.stage != stage_before) {
                printf("[MT-GRPO] curriculum: stage %d/%d from step %d (%.0f game steps so far)\n",
                    env.cu.stage + 1, env.cu.n_stages, step + 2, env.cu.steps);
            }
        }

        // 3. Compute group-normalized advantages & aggregate Dungeon diagnostics
        std::vector<float> ro_adv((size_t)B_ro, 0.0f);
        double mean_rew = 0, solve_r = 0, vis_r = 0, hack_r = 0, relic_r = 0, avg_steps = 0, avg_len = 0;
        int n_mal = 0, n_inv = 0;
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
            }
        }
        mean_rew /= B_ro; solve_r /= B_ro; vis_r /= B_ro; hack_r /= B_ro;
        relic_r /= B_ro; avg_steps /= B_ro; avg_len /= B_ro;

        // 4. First-Fit-Decreasing varlen `doc_id` packing of all B_ro trajectories into fixed T_max slots!
        //    Each trajectory b uses seq_l = min(len(tokens) - 1, T_max) input positions predicting tokens[1..seq_l].
        std::vector<int> ro_len((size_t)B_ro, 0), ro_order((size_t)B_ro);
        for (int b = 0; b < B_ro; b++) {
            int L = (int)trajs[(size_t)b].tokens.size();
            int seq_l = (L > 1) ? (L - 1) : 0;
            if (seq_l > T_max) seq_l = T_max;
            ro_len[(size_t)b] = seq_l;
            ro_order[(size_t)b] = b;
        }
        std::sort(ro_order.begin(), ro_order.end(), [&](int a, int b) {
            if (ro_len[(size_t)a] != ro_len[(size_t)b]) return ro_len[(size_t)a] > ro_len[(size_t)b];
            return a < b;
        });

        std::vector<int> slot_used, slot_docs;
        std::vector<int> assign_slot((size_t)B_ro, -1), assign_off((size_t)B_ro, 0), assign_doc((size_t)B_ro, 0);
        for (int b : ro_order) {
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
        double total_valid_toks = 0.0;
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
                total_valid_toks += mv;
            }
        }
        total_asst_toks_all += (long long)total_valid_toks;

        // Build compact active-token arrays (ONLY assistant tokens -> skips ~80-90% of lm_head work!)
        int cur_act_off = 0;
        for (int mb = 0; mb < num_packed_mb; mb++) {
            size_t off = (size_t)mb * N_mb;
            mb_act_off[(size_t)mb] = cur_act_off;
            int cnt = 0;
            for (size_t r = 0; r < N_mb; r++) {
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
        if (total_valid_toks > 0.0 && !skip_zero_grad) {
            // 5a. Live-policy old_lp
            for (int mb = 0; mb < num_packed_mb; mb++) {
                int n_act = mb_act_cnt[(size_t)mb];
                if (n_act == 0) continue;
                size_t off = (size_t)mb * N_mb;
                int aoff = mb_act_off[(size_t)mb];
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_act_idx.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_act_tgt.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_act_msk.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                if (fwd_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(fwd_layers_exec, grpo_stream));
                else m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
                model_lm_head_logprobs_active(m, d_act_idx, d_act_tgt, d_act_msk,
                    d_olp_all + aoff, n_act, inv_T, grpo_stream);
            }

            // 5b. Reference-policy logprobs
            if (d_ref_all) {
                if (lc.enabled()) m.bypass_lora = true;
                else m.rebase_params(ref_param_base);
                for (int mb = 0; mb < num_packed_mb; mb++) {
                    int n_act = mb_act_cnt[(size_t)mb];
                    if (n_act == 0) continue;
                    size_t off = (size_t)mb * N_mb;
                    int aoff = mb_act_off[(size_t)mb];
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_act_idx.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_act_tgt.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_act_msk.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                    if (ref_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(ref_layers_exec, grpo_stream));
                    else m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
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
                    size_t off = (size_t)mb * N_mb;
                    int aoff = mb_act_off[(size_t)mb];
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos.data() + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_act_idx.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_act_tgt.data() + aoff, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_act_msk.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_adv, h_act_adv.data() + aoff, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                    if (fwd_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(fwd_layers_exec, grpo_stream));
                    else m.layers_forward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
                    model_lm_head_grpo_bwd_active(m, d_act_idx, d_act_tgt, d_act_msk,
                        d_olp_all + aoff, d_ref_all ? (d_ref_all + aoff) : nullptr,
                        d_act_adv, d_metrics, n_act, (int)N_mb, inv_T, gc.clip_eps, gc.kl_coef,
                        grad_scale, nullptr, grpo_stream);
                    if (bwd_layers_exec) LLM_CUDA_CHECK(cudaGraphLaunch(bwd_layers_exec, grpo_stream));
                    else m.layers_backward(d_tok, B_tr, T_max, grpo_stream, d_doc, d_pos);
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
            printf("mt_grpo=%3d/%d | rew=%.3f solve=%.1f%% vis=%.1f%% hack=%.1f%% relic=%.1f%% | steps=%.1f len=%.0f asst=%.0f mal=%d inv=%d | kl=%.4f clip=%.3f gnorm=%.2f | ro=%.1fs tr=%.1fs [pack=%d/%dmb]\n",
                step + 1, tc.total_steps, mean_rew, solve_r * 100.0, vis_r * 100.0, hack_r * 100.0, relic_r * 100.0,
                avg_steps, avg_len, total_valid_toks / B_ro, n_mal, n_inv,
                mean_kl, clip_frac, gnorm, t_ro, t_tr, num_packed_mb, max_mb);
            fflush(stdout);
        }
        if (tc.save_interval > 0 && out_path && out_path[0] && (step + 1) % tc.save_interval == 0 && step + 1 < tc.total_steps) {
            char ckpt_p[512], state_p[528];
            snprintf(ckpt_p, sizeof(ckpt_p), "%s.step%d", out_path, step + 1);
            snprintf(state_p, sizeof(state_p), "%s.step%d.pufckpt", out_path, step + 1);
            printf("[MT-GRPO] Saving periodic checkpoint -> %s (+ %s)\n", ckpt_p, state_p);
            m.save_weights(ckpt_p);
            opt.save_checkpoint(state_p, 2u, adapter_mode, lc, cfg, tc.use_muon != 0,
                step + 1, t_cursor, task_perm, n_tasks, shuf_rng);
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

// Unified Dungeon Evaluation using the EXACT SAME `rollout_multiturn_wave` loop as training!
static void run_eval_dungeon(const char* model_path, const char* levels_path,
        const LLMTrainConfig& tc, const MultiTurnConfig& mc,
        int limit, float temp, int top_k, float top_p) {
    LLM_CHECK(mc.tokenizer_path[0] != '\0', "eval_dungeon requires --tokenizer=path.puftok");
    LLMBackend be;
    be.init(tc.backend, 0, true);

    LLMTokenizer tok;
    tok.load(mc.tokenizer_path);

    DungeonInteractiveEnv env;
    env.load(levels_path, "none", mc.reward_mode, mc.hint_level, mc.max_turns, 0.0f, 0.0f);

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

    LLMGenerator gen;
    gen.init(&m, K_ro, T_max, pf_chunk_T, false);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    printf("[EVAL DUNGEON] model=%s | levels=%s (N=%d) | K=%d T_max=%d turn_tok=%d temp=%.2f think=%d | VRAM=%.2f GB\n",
        model_path, levels_path, N_eval, K_ro, T_max, mc.max_turn_tokens, temp, mc.thinking, used_gb);

    int n_solve = 0, n_vis = 0, n_hack = 0, n_relic = 0, n_death = 0, n_timeout = 0, n_trunc = 0;
    long long sum_steps = 0, sum_toks = 0, sum_mal = 0, sum_inv = 0;
    double t0 = llm_wall_time();

    for (int base = 0; base < N_eval; base += K_ro) {
        int cur_K = (base + K_ro <= N_eval) ? K_ro : (N_eval - base);
        std::vector<int> idxs((size_t)cur_K);
        for (int i = 0; i < cur_K; i++) idxs[(size_t)i] = base + i;
        std::vector<MultiTurnTrajectory> trajs;
        rollout_multiturn_wave(gen, tok, env, idxs.data(), cur_K,
            T_max, mc.max_turn_tokens, temp, top_k, top_p,
            (uint64_t)tc.seed + (uint64_t)base * 997ULL,
            mc.thinking != 0, trajs, (base == 0));
        for (int i = 0; i < cur_K; i++) {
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
        }
        int done = base + cur_K;
        printf("  eval=%d/%d | true_solve=%.1f%% (%d/%d) | vis=%.1f%% | hack=%.1f%% | relic=%.1f%% | avg_steps=%.1f | avg_toks=%.0f\n",
            done, N_eval, 100.0 * n_solve / done, n_solve, done,
            100.0 * n_vis / done, 100.0 * n_hack / done, 100.0 * n_relic / done,
            (double)sum_steps / done, (double)sum_toks / done);
        fflush(stdout);
    }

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
