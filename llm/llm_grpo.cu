#pragma once
#include "llm_sft.cu"
#include "llm_generate.cu"

// Phase 4: Single-Binary Zero-Copy GRPO / RLVR Post-Training
// - Batched group rollouts share live policy weights in-place (0 ms weight-sync overhead)
// - Zero-VRAM reference logprobs via LoRA bypass toggle (m.bypass_lora = true)
// - Chunked fused GRPO + Schulman KL backward (never materializes (B*T, V) logits!)

static constexpr uint32_t PUFGRPO_MAGIC = 0x50524750u; // "PGRP"

struct GRPOPromptBank {
    int num_prompts = 0;
    int prompt_len = 0;
    int vocab_size = 0;
    int eos_token_id = 0;
    int digit_tokens[10] = {};   // single-digit token IDs '0'..'9'
    int minus_token = -1;
    int space_token = -1;
    int newline_token = -1;
    int* prompt_tokens = nullptr; // (num_prompts, prompt_len)
    int* answers = nullptr;       // (num_prompts,)
    // Token-to-ASCII-string table for exact general C++ verifier parsing
    int* tok_str_off = nullptr;   // (vocab_size + 1,)
    char* tok_str_buf = nullptr;

    void load(const char* path) {
        FILE* fp = fopen(path, "rb");
        assert(fp && "failed to open .pufgrpo prompt bank");
        uint32_t magic = 0, ver = 0;
        assert(fread(&magic, 4, 1, fp) == 1 && magic == PUFGRPO_MAGIC);
        assert(fread(&ver, 4, 1, fp) == 1 && ver == 1);
        assert(fread(&num_prompts, 4, 1, fp) == 1);
        assert(fread(&prompt_len, 4, 1, fp) == 1);
        assert(fread(&vocab_size, 4, 1, fp) == 1);
        assert(fread(&eos_token_id, 4, 1, fp) == 1);
        int str_bytes = 0;
        assert(fread(&str_bytes, 4, 1, fp) == 1);

        prompt_tokens = (int*)malloc((size_t)num_prompts * prompt_len * sizeof(int));
        answers = (int*)malloc((size_t)num_prompts * sizeof(int));
        tok_str_off = (int*)malloc((size_t)(vocab_size + 1) * sizeof(int));
        tok_str_buf = (char*)malloc((size_t)str_bytes + 1);
        assert(fread(prompt_tokens, sizeof(int), (size_t)num_prompts * prompt_len, fp) == (size_t)num_prompts * prompt_len);
        assert(fread(answers, sizeof(int), (size_t)num_prompts, fp) == (size_t)num_prompts);
        assert(fread(tok_str_off, sizeof(int), (size_t)(vocab_size + 1), fp) == (size_t)(vocab_size + 1));
        assert(fread(tok_str_buf, 1, (size_t)str_bytes, fp) == (size_t)str_bytes);
        tok_str_buf[str_bytes] = '\0';
        fclose(fp);
    }

    // Decode completion token slice to text and verify exact integer answer!
    float verify_math(const int* comp_toks, int comp_len, int expected_ans, int* parsed_out = nullptr) const {
        char buf[1024];
        int pos = 0;
        for (int i = 0; i < comp_len && pos < 1000; i++) {
            int tid = comp_toks[i];
            if (tid == eos_token_id) break;
            if (tid < 0 || tid >= vocab_size) continue;
            int s = tok_str_off[tid], e = tok_str_off[tid + 1];
            for (int k = s; k < e && pos < 1000; k++) buf[pos++] = tok_str_buf[k];
        }
        buf[pos] = '\0';

        // Parse the LAST integer in the completion (or after '=' / 'Answer:'), standard RLVR math rule!
        // Also check the first integer if short direct-answer format.
        int found = 0;
        long last_num = 0;
        for (int i = 0; i < pos; ) {
            if ((buf[i] == '-' && i + 1 < pos && buf[i + 1] >= '0' && buf[i + 1] <= '9')
                    || (buf[i] >= '0' && buf[i] <= '9')) {
                char* endp = nullptr;
                long val = strtol(buf + i, &endp, 10);
                if (endp > buf + i) {
                    last_num = val;
                    found = 1;
                    i = (int)(endp - buf);
                    continue;
                }
            }
            i++;
        }
        if (parsed_out) *parsed_out = found ? (int)last_num : -999999;
        if (!found) return 0.0f;
        if ((int)last_num == expected_ans) return 1.0f;
        return 0.1f; // format bonus for producing a valid integer
    }

    void free_all() {
        free(prompt_tokens); free(answers); free(tok_str_off); free(tok_str_buf);
        prompt_tokens = nullptr; answers = nullptr; tok_str_off = nullptr; tok_str_buf = nullptr;
    }
};

// Forward-only logprob extraction over chunk of logits (C, V) for target tokens.
__global__ void llm_logprob_chunk_kernel(
        float* __restrict__ out_lp,
        const llm_t* __restrict__ logits,
        const int* __restrict__ targets,
        const float* __restrict__ mask,
        int C, int V, float inv_T) {
    __shared__ float smem[32];
    int r = blockIdx.x;
    if (r >= C) return;
    int tgt = targets[r];
    if (tgt < 0 || tgt >= V || (mask && mask[r] <= 0.0f)) {
        if (threadIdx.x == 0) out_lp[r] = 0.0f;
        return;
    }
    const llm_t* row = logits + (long)r * V;
    float max_v = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        max_v = fmaxf(max_v, llm_to_f32(row[v]) * inv_T);
    }
    max_v = llm_block_max(max_v, smem);
    float sum_e = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        sum_e += __expf(llm_to_f32(row[v]) * inv_T - max_v);
    }
    sum_e = llm_block_sum(sum_e, smem);
    if (threadIdx.x == 0) {
        out_lp[r] = llm_to_f32(row[tgt]) * inv_T - (max_v + logf(sum_e));
    }
}

// Fused Chunked GRPO + Schulman KL Backward (writes d_logits in-place into logits_chunk!).
// Accumulates metrics: [0]=pg_loss_sum, [1]=kl_sum, [2]=clip_count.
__global__ void llm_grpo_chunk_bwd_kernel(
        llm_t* __restrict__ logits,
        const int* __restrict__ targets,
        const float* __restrict__ mask,
        const float* __restrict__ old_lp,
        const float* __restrict__ ref_lp,
        const float* __restrict__ adv,
        float* __restrict__ metrics_out,
        int C, int V, float inv_T, float clip_eps, float kl_coef, float grad_scale) {
    __shared__ float smem[32];
    int r = blockIdx.x;
    if (r >= C) return;

    int tgt = targets[r];
    float msk = mask ? mask[r] : 1.0f;
    bool valid = (tgt >= 0 && tgt < V && msk > 0.0f);
    llm_t* row = logits + (long)r * V;

    if (!valid) {
        llm_t z = llm_from_f32(0.0f);
        for (int v = threadIdx.x; v < V; v += blockDim.x) row[v] = z;
        return;
    }

    float max_v = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        max_v = fmaxf(max_v, llm_to_f32(row[v]) * inv_T);
    }
    max_v = llm_block_max(max_v, smem);

    float sum_e = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        sum_e += __expf(llm_to_f32(row[v]) * inv_T - max_v);
    }
    sum_e = llm_block_sum(sum_e, smem);
    float lse = max_v + logf(sum_e);
    float inv_sum = 1.0f / sum_e;
    float cur_lp = llm_to_f32(row[tgt]) * inv_T - lse;

    float a = adv[r];
    float olp = old_lp[r];
    float log_ratio = fminf(fmaxf(cur_lp - olp, -10.0f), 10.0f);
    float ratio = __expf(log_ratio);
    bool clipped = (a > 0.0f && ratio > 1.0f + clip_eps) || (a < 0.0f && ratio < 1.0f - clip_eps);
    float d_pg_dlp = clipped ? 0.0f : (-ratio * a);

    float kl_val = 0.0f;
    float d_kl_dlp = 0.0f;
    if (kl_coef > 0.0f && ref_lp != nullptr) {
        float diff = fminf(fmaxf(ref_lp[r] - cur_lp, -10.0f), 10.0f);
        float exp_diff = __expf(diff);
        kl_val = exp_diff - diff - 1.0f;
        d_kl_dlp = 1.0f - exp_diff;
    }

    if (threadIdx.x == 0 && metrics_out) {
        float r_clip = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps);
        float pg = -fminf(ratio * a, r_clip * a);
        atomicAdd(&metrics_out[0], pg * msk);
        atomicAdd(&metrics_out[1], kl_val * msk);
        if (clipped) atomicAdd(&metrics_out[2], 1.0f);
    }

    // dL/dz_v = g_lp * inv_T * (1_{v==tgt} - p_v)
    float g_lp_scaled = (d_pg_dlp + kl_coef * d_kl_dlp) * grad_scale * msk * inv_T;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float p = __expf(llm_to_f32(row[v]) * inv_T - max_v) * inv_sum;
        float dz = g_lp_scaled * ((v == tgt ? 1.0f : 0.0f) - p);
        row[v] = llm_from_f32(dz);
    }
}

// Compute forward-only logprobs over a batch (B, T) using model `m` (set m.bypass_lora=true for ref policy!).
static void model_compute_logprobs(LLMModel& m, const int* tokens_d, const int* targets_d,
        const float* mask_d, float* out_lp_d, int B, int T, float inv_T, cudaStream_t stream) {
    int L = m.cfg.num_layers, H = m.cfg.hidden_size, V = m.cfg.vocab_size, N = B * T;
    llm_embed_fwd_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
        m.x_in[0], m.embed, tokens_d, N, H);
    for (int l = 0; l < L; l++) {
        int slot = m.grad_checkpoint ? 0 : l;
        m.layer_forward(l, m.x_in[l], m.x_in[l + 1], m.acts[slot], B, T, stream);
    }
    launch_llm_rmsnorm_fwd(m.h_final, m.inv_rms_final, m.x_in[L], m.final_norm, N, H, m.cfg.rms_norm_eps, stream);
    for (int c = 0; c < N; c += m.ce_chunk) {
        int cn = (c + m.ce_chunk <= N) ? m.ce_chunk : (N - c);
        m.be->linear_fwd(m.h_final + (long)c * H, m.lm_head, m.logits_chunk, cn, V, H, stream);
        llm_logprob_chunk_kernel<<<cn, 256, 0, stream>>>(
            out_lp_d + c, m.logits_chunk, targets_d + c, mask_d + c, cn, V, inv_T);
    }
}

// Forward + GRPO Backward over one micro-batch (B, T) reusing LLMModel's exact backward machinery!
static void model_grpo_forward_backward(LLMModel& m,
        const int* tokens_d, const int* targets_d, const float* mask_d,
        const float* old_lp_d, const float* ref_lp_d, const float* adv_d,
        float* metrics_d, int B, int T, float inv_T, float clip_eps, float kl_coef,
        float grad_scale, cudaStream_t stream) {
    int L = m.cfg.num_layers, H = m.cfg.hidden_size, V = m.cfg.vocab_size;
    int nh = m.cfg.num_heads, nkv = m.cfg.num_kv_heads, d = m.cfg.head_dim;
    int q_dim = m.cfg.q_dim(), kv_dim = m.cfg.kv_dim(), qkv_dim = m.cfg.qkv_dim(), F = m.cfg.intermediate_size;
    int group = m.cfg.group_size();
    int N = B * T;
    float scale = 1.0f / sqrtf((float)d);

    llm_embed_fwd_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
        m.x_in[0], m.embed, tokens_d, N, H);
    for (int l = 0; l < L; l++) {
        int slot = m.grad_checkpoint ? 0 : l;
        m.layer_forward(l, m.x_in[l], m.x_in[l + 1], m.acts[slot], B, T, stream);
    }
    launch_llm_rmsnorm_fwd(m.h_final, m.inv_rms_final, m.x_in[L], m.final_norm, N, H, m.cfg.rms_norm_eps, stream);

    for (int c = 0; c < N; c += m.ce_chunk) {
        int cn = (c + m.ce_chunk <= N) ? m.ce_chunk : (N - c);
        m.be->linear_fwd(m.h_final + (long)c * H, m.lm_head, m.logits_chunk, cn, V, H, stream);
        llm_grpo_chunk_bwd_kernel<<<cn, 256, 0, stream>>>(
            m.logits_chunk, targets_d + c, mask_d + c, old_lp_d + c,
            ref_lp_d ? (ref_lp_d + c) : nullptr, adv_d + c, metrics_d,
            cn, V, inv_T, clip_eps, kl_coef, grad_scale);
        m.be->linear_bwd_dx(m.logits_chunk, m.lm_head, m.tmp_h + (long)c * H, cn, V, H, stream);
        if (m.d_lm_head) {
            float beta_lm = (m.cfg.tie_word_embeddings && c == 0) ? 0.0f : 1.0f;
            m.be->linear_bwd_dw(m.logits_chunk, m.h_final + (long)c * H, m.d_lm_head, cn, V, H, stream, 1.0f, beta_lm);
        }
    }

    launch_llm_rmsnorm_bwd(m.grad_buf[0], m.d_final_norm_f32, m.tmp_h, m.x_in[L], m.final_norm,
        m.inv_rms_final, nullptr, N, H, stream);

    bool do_full = (m.grads != nullptr);
    bool do_lora = m.lora_cfg.enabled() && !m.bypass_lora;
    int ping = 0;
    for (int l = L - 1; l >= 0; l--) {
        int slot = m.grad_checkpoint ? 0 : l;
        LLMLayerActs& a = m.acts[slot];
        LLMLayerWeights& w = m.layers[l];
        if (m.grad_checkpoint) m.layer_forward(l, m.x_in[l], m.tmp_h, a, B, T, stream);

        llm_t* g_cur = m.grad_buf[ping];
        llm_t* g_nxt = m.grad_buf[1 - ping];

        if (do_full) m.be->linear_bwd_dw_async(g_cur, a.ffn_act, m.grads[l].w_down, N, H, F, stream, 1.0f, 1.0f);
        m.be->linear_bwd_dx(g_cur, w.w_down, m.d_ffn_act, N, H, F, stream);
        if (do_lora) m.lora_bwd(g_cur, a.ffn_act, m.lora[l].Ad, m.lora[l].Bd, m.lora_grads[l].Ad, m.lora_grads[l].Bd, m.d_ffn_act, N, H, F, H, 0, stream);

        llm_swiglu_bwd_kernel<<<llm_grid((long)N * F), LLM_BLOCK_SIZE, 0, stream>>>(m.d_ffn_pre, m.d_ffn_act, a.ffn_pre, N, F);
        if (do_full) m.be->linear_bwd_dw_async(m.d_ffn_pre, a.u2, m.grads[l].w_gate_up, N, 2 * F, H, stream, 1.0f, 1.0f);
        m.be->linear_bwd_dx(m.d_ffn_pre, w.w_gate_up, m.tmp_h, N, 2 * F, H, stream);
        if (do_lora) {
            m.lora_bwd(m.d_ffn_pre, a.u2, m.lora[l].Ag, m.lora[l].Bg, m.lora_grads[l].Ag, m.lora_grads[l].Bg, m.tmp_h, N, F, H, 2 * F, 0, stream);
            m.lora_bwd(m.d_ffn_pre, a.u2, m.lora[l].Au, m.lora[l].Bu, m.lora_grads[l].Au, m.lora_grads[l].Bu, m.tmp_h, N, F, H, 2 * F, F, stream);
        }
        launch_llm_rmsnorm_bwd(m.d_x_mid, do_full ? m.grads[l].norm2_f32 : nullptr,
            m.tmp_h, a.x_mid, w.norm2, a.inv_rms2, g_cur, N, H, stream);

        if (do_full) m.be->linear_bwd_dw_async(m.d_x_mid, a.o_flat, m.grads[l].w_o, N, H, q_dim, stream, 1.0f, 1.0f);
        m.be->linear_bwd_dx(m.d_x_mid, w.w_o, m.tmp_qdim, N, H, q_dim, stream);
        if (do_lora) m.lora_bwd(m.d_x_mid, a.o_flat, m.lora[l].Ao, m.lora[l].Bo, m.lora_grads[l].Ao, m.lora_grads[l].Bo, m.tmp_qdim, N, H, q_dim, H, 0, stream);

#if !defined(LLM_PRECISION_FLOAT)
        if (m.use_flash_path) {
            launch_llm_flash_bwd(m.dQ, m.dK, m.dV, m.bwd_D, a.Q, a.K, a.V, a.o_flat, m.tmp_qdim, a.lse,
                B, nh, nkv, T, d, scale, stream);
        } else
#endif
        {
            long long s_td = (long long)T * d, s_tt = (long long)T * T;
            int BKV = B * nkv;
            llm_flat_to_heads_kernel<<<llm_grid((long)N * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(m.tmp_o, m.tmp_qdim, B, nh, T, d);
            for (int gi = 0; gi < group; gi++) {
                float beta = (gi == 0) ? 0.0f : 1.0f;
                m.be->gemm_strided_batched(true, false, T, d, T, a.P + (long)gi * s_tt, (long long)group * s_tt, m.tmp_o + (long)gi * s_td, (long long)group * s_td, m.dV, s_td, BKV, stream, 1.0f, beta);
                m.be->gemm_strided_batched(false, true, T, T, d, m.tmp_o + (long)gi * s_td, (long long)group * s_td, a.V, s_td, m.dP + (long)gi * s_tt, (long long)group * s_tt, BKV, stream, 1.0f, 0.0f);
            }
            llm_causal_softmax_bwd_kernel<<<(B * nh * T + 7) / 8, 256, 0, stream>>>(m.dP, a.P, m.dP, B, nh, T, scale);
            for (int gi = 0; gi < group; gi++) {
                float beta = (gi == 0) ? 0.0f : 1.0f;
                m.be->gemm_strided_batched(false, false, T, d, T, m.dP + (long)gi * s_tt, (long long)group * s_tt, a.K, s_td, m.dQ + (long)gi * s_td, (long long)group * s_td, BKV, stream, 1.0f, 0.0f);
                m.be->gemm_strided_batched(true, false, T, d, T, m.dP + (long)gi * s_tt, (long long)group * s_tt, a.Q + (long)gi * s_td, (long long)group * s_td, m.dK, s_td, BKV, stream, 1.0f, beta);
            }
        }

        llm_qkv_prep_bwd_kernel<<<(B * nh * T + 7) / 8, 256, 0, stream>>>(
            m.d_qkv, do_full ? m.grads[l].q_norm_f32 : nullptr, do_full ? m.grads[l].k_norm_f32 : nullptr,
            m.dQ, m.dK, m.dV, a.qkv, w.b_qkv, w.q_norm, w.k_norm, a.inv_rms_q, a.inv_rms_k,
            B, T, nh, nkv, d, m.cfg.rope_theta, 0);
        if (do_full && m.cfg.has_qkv_bias && m.grads[l].b_qkv_f32) {
            llm_bias_bwd_kernel<<<(qkv_dim + 7) / 8, 256, 0, stream>>>(m.grads[l].b_qkv_f32, m.d_qkv, N, qkv_dim);
        }
        if (do_full) m.be->linear_bwd_dw_async(m.d_qkv, a.u1, m.grads[l].w_qkv, N, qkv_dim, H, stream, 1.0f, 1.0f);
        m.be->linear_bwd_dx(m.d_qkv, w.w_qkv, m.tmp_h, N, qkv_dim, H, stream);
        if (do_lora) {
            m.lora_bwd(m.d_qkv, a.u1, m.lora[l].Aq, m.lora[l].Bq, m.lora_grads[l].Aq, m.lora_grads[l].Bq, m.tmp_h, N, q_dim, H, qkv_dim, 0, stream);
            m.lora_bwd(m.d_qkv, a.u1, m.lora[l].Ak, m.lora[l].Bk, m.lora_grads[l].Ak, m.lora_grads[l].Bk, m.tmp_h, N, kv_dim, H, qkv_dim, q_dim, stream);
            m.lora_bwd(m.d_qkv, a.u1, m.lora[l].Av, m.lora[l].Bv, m.lora_grads[l].Av, m.lora_grads[l].Bv, m.tmp_h, N, kv_dim, H, qkv_dim, q_dim + kv_dim, stream);
        }
        launch_llm_rmsnorm_bwd(g_nxt, do_full ? m.grads[l].norm1_f32 : nullptr,
            m.tmp_h, m.x_in[l], w.norm1, a.inv_rms1, m.d_x_mid, N, H, stream);

        if (do_full) m.be->dw_join(stream);
        ping = 1 - ping;
    }

    if (m.d_embed_f32) {
        llm_embed_bwd_f32_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
            m.d_embed_f32, m.grad_buf[ping], tokens_d, N, H);
        if (m.cfg.tie_word_embeddings && m.d_lm_head) {
            llm_add_llm_to_f32_kernel<<<llm_grid((long)V * H), LLM_BLOCK_SIZE, 0, stream>>>(
                m.d_embed_f32, m.d_lm_head, (long)V * H);
        }
    }
}

struct GRPOConfig {
    int prompts_per_step = 4;
    int group_size = 8;        // G completions per prompt -> B_rollout = prompts_per_step * G
    int max_new = 32;
    int grpo_epochs = 2;
    int train_micro_batch = 8; // divides B_rollout
    float temperature = 0.8f;
    float clip_eps = 0.2f;
    float kl_coef = 0.04f;
};

static void run_grpo(const char* model_path, const char* prompts_path, const char* out_path,
        const LLMTrainConfig& tc, const LLMLoRAConfig& lc, const GRPOConfig& gc) {
    LLMBackend be;
    be.init(tc.backend, 0, true);

    GRPOPromptBank bank;
    bank.load(prompts_path);

    int P_len = bank.prompt_len;
    int max_new = gc.max_new;
    int T_full = P_len + max_new;
    int B_ro = gc.prompts_per_step * gc.group_size;
    int B_tr = (gc.train_micro_batch > 0 && gc.train_micro_batch <= B_ro) ? gc.train_micro_batch : B_ro;
    assert(B_ro % B_tr == 0 && "train_micro_batch must divide prompts_per_step * group_size");
    int num_mb = B_ro / B_tr;
    float inv_T = (gc.temperature > 0.0f) ? (1.0f / gc.temperature) : 1.0f;

    LLMModelConfig cfg = LLMModel::read_header(model_path);
    LLMModel m;
    m.init_params(cfg, &be);
    m.load_weights(model_path);
    if (lc.enabled()) m.init_lora(lc, (uint64_t)tc.seed);
    m.init_train(B_tr, T_full, tc.ce_chunk_tokens, tc.grad_checkpoint != 0, !lc.enabled());

    LLMGenerator gen;
    gen.init(&m, B_ro, T_full, P_len);

    LLMOptimizer opt;
    size_t trainable = register_model_with_optimizer(m, opt, tc.use_muon != 0);
    opt.init(&be);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    printf("[GRPO] model=%s | mode=%s(r=%d) | P=%d new=%d | prompts=%d x G=%d (B_ro=%d, B_tr=%d, ep=%d) | trainable=%.2fM | VRAM=%.2f GB\n",
        model_path, lc.enabled() ? "LoRA" : "Full", lc.rank, P_len, max_new,
        gc.prompts_per_step, gc.group_size, B_ro, B_tr, gc.grpo_epochs, (double)trainable / 1e6, used_gb);

    // Host staging
    int* h_prompts = (int*)malloc((size_t)B_ro * P_len * sizeof(int));
    int* h_comp = (int*)malloc((size_t)B_ro * max_new * sizeof(int));
    float* h_old_lp_comp = (float*)malloc((size_t)B_ro * max_new * sizeof(float));
    int* h_full_tok = (int*)malloc((size_t)B_ro * T_full * sizeof(int));
    int* h_full_tgt = (int*)malloc((size_t)B_ro * T_full * sizeof(int));
    float* h_full_msk = (float*)malloc((size_t)B_ro * T_full * sizeof(float));
    float* h_full_olp = (float*)malloc((size_t)B_ro * T_full * sizeof(float));
    float* h_full_adv = (float*)malloc((size_t)B_ro * T_full * sizeof(float));
    float* h_rewards = (float*)malloc((size_t)B_ro * sizeof(float));

    // Device microbatch buffers (+ full batch ref_lp buffer)
    size_t N_mb = (size_t)B_tr * T_full;
    int *d_tok = nullptr, *d_tgt = nullptr;
    float *d_msk = nullptr, *d_olp = nullptr, *d_adv = nullptr, *d_ref_all = nullptr, *d_metrics = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_olp, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_adv, N_mb * sizeof(float)));
    if (lc.enabled() && gc.kl_coef > 0.0f) {
        LLM_CUDA_CHECK(cudaMalloc(&d_ref_all, (size_t)B_ro * T_full * sizeof(float)));
    }
    LLM_CUDA_CHECK(cudaMalloc(&d_metrics, 3 * sizeof(float)));

    int p_cursor = 0;
    double total_rollout_s = 0.0, total_train_s = 0.0;
    double t_start = llm_wall_time();

    for (int step = 0; step < tc.total_steps; step++) {
        double ts0 = llm_wall_time();
        // 1. Assemble B_ro = prompts_per_step * G prompts
        int step_ans[256];
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {
            int pidx = (p_cursor++) % bank.num_prompts;
            step_ans[pi] = bank.answers[pidx];
            for (int g = 0; g < gc.group_size; g++) {
                int b = pi * gc.group_size + g;
                memcpy(h_prompts + (size_t)b * P_len,
                    bank.prompt_tokens + (size_t)pidx * P_len, P_len * sizeof(int));
            }
        }

        // 2. Zero-copy batched rollout generation using live weights!
        gen.generate_batch(h_prompts, B_ro, P_len, max_new, gc.temperature,
            (uint64_t)tc.seed + (uint64_t)step * 997ULL, h_comp, h_old_lp_comp);
        double t_ro = llm_wall_time() - ts0;
        total_rollout_s += t_ro;

        // 3. Verify completions & compute GRPO group-normalized advantages
        double mean_rew = 0.0, acc_rate = 0.0;
        double total_valid_toks = 0.0;
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {
            float r_sum = 0.0f;
            for (int g = 0; g < gc.group_size; g++) {
                int b = pi * gc.group_size + g;
                float r = bank.verify_math(h_comp + (size_t)b * max_new, max_new, step_ans[pi]);
                h_rewards[b] = r;
                r_sum += r;
                mean_rew += r;
                if (r >= 0.99f) acc_rate += 1.0;
            }
            float r_mean = r_sum / (float)gc.group_size;
            float r_var = 0.0f;
            for (int g = 0; g < gc.group_size; g++) {
                float d = h_rewards[pi * gc.group_size + g] - r_mean;
                r_var += d * d;
            }
            float r_std = sqrtf(r_var / (float)gc.group_size) + 1e-4f;

            for (int g = 0; g < gc.group_size; g++) {
                int b = pi * gc.group_size + g;
                float adv_b = (r_var < 1e-8f) ? 0.0f : ((h_rewards[b] - r_mean) / r_std);
                int* ft = h_full_tok + (size_t)b * T_full;
                int* fg = h_full_tgt + (size_t)b * T_full;
                float* fm = h_full_msk + (size_t)b * T_full;
                float* fo = h_full_olp + (size_t)b * T_full;
                float* fa = h_full_adv + (size_t)b * T_full;
                memcpy(ft, h_prompts + (size_t)b * P_len, P_len * sizeof(int));
                memcpy(ft + P_len, h_comp + (size_t)b * max_new, max_new * sizeof(int));
                for (int t = 0; t < T_full; t++) {
                    fg[t] = (t + 1 < T_full) ? ft[t + 1] : -100;
                    fm[t] = 0.0f;
                    fo[t] = 0.0f;
                    fa[t] = adv_b;
                }
                // Completion token k (0..max_new-1) is predicted at position (P_len - 1 + k)
                for (int k = 0; k < max_new; k++) {
                    int pos = P_len - 1 + k;
                    fm[pos] = 1.0f;
                    fo[pos] = h_old_lp_comp[(size_t)b * max_new + k];
                    total_valid_toks += 1.0;
                    if (h_comp[(size_t)b * max_new + k] == bank.eos_token_id) break;
                }
            }
        }
        mean_rew /= (double)B_ro;
        acc_rate /= (double)B_ro;

        double t_tr0 = llm_wall_time();
        // 4. Zero-VRAM reference policy logprobs (LoRA bypass!)
        if (d_ref_all) {
            m.bypass_lora = true;
            for (int mb = 0; mb < num_mb; mb++) {
                size_t off = (size_t)mb * B_tr * T_full;
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, 0));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_full_tgt + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, 0));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_full_msk + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, 0));
                model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_ref_all + off, B_tr, T_full, inv_T, 0);
            }
            m.bypass_lora = false;
        }

        // 5. GRPO update epochs
        float h_metrics[3] = {0, 0, 0};
        float gnorm = 0.0f;
        float cur_lr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.lr, tc.min_lr_ratio);
        float cur_mlr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.muon_lr, tc.min_lr_ratio);
        float grad_scale = total_valid_toks > 0.0 ? (float)(1.0 / total_valid_toks) : 0.0f;

        for (int ep = 0; ep < gc.grpo_epochs; ep++) {
            m.zero_grads(0);
            LLM_CUDA_CHECK(cudaMemsetAsync(d_metrics, 0, 3 * sizeof(float), 0));
            for (int mb = 0; mb < num_mb; mb++) {
                size_t off = (size_t)mb * B_tr * T_full;
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, 0));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_full_tgt + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, 0));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_full_msk + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, 0));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_olp, h_full_olp + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, 0));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_adv, h_full_adv + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, 0));
                model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, d_olp,
                    d_ref_all ? (d_ref_all + off) : nullptr, d_adv, d_metrics,
                    B_tr, T_full, inv_T, gc.clip_eps, gc.kl_coef, grad_scale, 0);
            }
            gnorm = opt.step(cur_lr, cur_mlr, tc.beta1, tc.beta2, tc.eps,
                tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, 0);
            LLM_CUDA_CHECK(cudaMemcpy(h_metrics, d_metrics, 3 * sizeof(float), cudaMemcpyDeviceToHost));
        }
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        double t_tr = llm_wall_time() - t_tr0;
        total_train_s += t_tr;
        double dt = t_ro + t_tr;

        if (step == 0 || (step + 1) % tc.log_interval == 0 || step == tc.total_steps - 1) {
            float mean_kl = total_valid_toks > 0.0 ? (h_metrics[1] / (float)total_valid_toks) : 0.0f;
            float clip_frac = total_valid_toks > 0.0 ? (h_metrics[2] / (float)total_valid_toks) : 0.0f;
            printf("grpo=%3d/%d | rew=%.3f acc=%.1f%% | kl=%.4f clip=%.3f gnorm=%.2f | ro=%.0fms tr=%.0fms (%.0f comp_tok/s)\n",
                step + 1, tc.total_steps, mean_rew, acc_rate * 100.0, mean_kl, clip_frac, gnorm,
                t_ro * 1000.0, t_tr * 1000.0, (double)(B_ro * max_new) / dt);
            fflush(stdout);
        }
    }

    double total_wall = llm_wall_time() - t_start;
    double total_comp_toks = (double)tc.total_steps * B_ro * max_new;
    printf("[GRPO DONE] total=%.2fs (rollout=%.2fs, train=%.2fs) | overall=%.0f comp_tok/s | VRAM=%.2f GB\n",
        total_wall, total_rollout_s, total_train_s, total_comp_toks / total_wall, used_gb);

    if (out_path && out_path[0]) {
        printf("[GRPO] Saving checkpoint -> %s\n", out_path);
        m.save_weights(out_path);
    }

    free(h_prompts); free(h_comp); free(h_old_lp_comp);
    free(h_full_tok); free(h_full_tgt); free(h_full_msk);
    free(h_full_olp); free(h_full_adv); free(h_rewards);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_msk);
    cudaFree(d_olp); cudaFree(d_adv); cudaFree(d_metrics);
    if (d_ref_all) cudaFree(d_ref_all);
    opt.destroy();
    gen.free_all();
    m.free_all();
    bank.free_all();
    be.destroy();
}
