#pragma once
#include "llm_sft.cu"
#include "llm_generate.cu"

// Phase 4: Single-Binary Zero-Copy GRPO / RLVR Post-Training
// - Batched group rollouts share live policy weights in-place (0 ms weight-sync overhead)
// - Zero-VRAM reference logprobs via LoRA bypass toggle (m.bypass_lora = true)
// - Chunked fused GRPO + Schulman KL backward (never materializes (B*T, V) logits!)

static constexpr uint32_t PUFGRPO_MAGIC = 0x50524750u; // "PGRP"

static bool llm_parse_int_at(const char* buf, int pos, int i, long long* out_val, int* next_i) {
    int p = i;
    bool neg = false;
    if (p < pos && buf[p] == '-') {
        neg = true;
        p++;
    }
    if (p >= pos || buf[p] < '0' || buf[p] > '9') {
        *next_i = i + 1;
        return false;
    }
    long long val = 0;
    int digits = 0;
    while (p < pos) {
        if (buf[p] >= '0' && buf[p] <= '9') {
            if (digits < 15) val = val * 10 + (buf[p] - '0');
            digits++;
            p++;
        } else if (buf[p] == ',' && p + 1 < pos && buf[p + 1] >= '0' && buf[p + 1] <= '9') {
            p++;
        } else {
            break;
        }
    }
    bool is_non_int = false;
    if (p < pos && buf[p] == '.' && p + 1 < pos && buf[p + 1] >= '0' && buf[p + 1] <= '9') {
        p++;
        while (p < pos && buf[p] >= '0' && buf[p] <= '9') {
            if (buf[p] != '0') is_non_int = true;
            p++;
        }
    }
    *next_i = p;
    if (is_non_int || digits == 0 || digits > 15) return false;
    *out_val = neg ? -val : val;
    return true;
}

static bool llm_extract_gsm8k_answer(const char* buf, int pos, long long* out_val, int* has_hash_out) {
    int last_hash = -1;
    for (int i = 0; i + 3 < pos; i++) {
        if (buf[i] == '#' && buf[i + 1] == '#' && buf[i + 2] == '#' && buf[i + 3] == '#') {
            last_hash = i;
        }
    }
    if (last_hash >= 0) {
        if (has_hash_out) *has_hash_out = 1;
        int end = last_hash + 68;
        if (end > pos) end = pos;
        for (int i = last_hash + 4; i < end; i++) {
            bool is_neg_start = (buf[i] == '-' && i + 1 < pos && buf[i + 1] >= '0' && buf[i + 1] <= '9');
            bool is_dig_start = (buf[i] >= '0' && buf[i] <= '9');
            if (is_neg_start || is_dig_start) {
                long long val = 0;
                int ni = i;
                if (llm_parse_int_at(buf, pos, i, &val, &ni)) {
                    *out_val = val;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    if (has_hash_out) *has_hash_out = 0;
    bool found = false;
    long long last_val = 0;
    for (int i = 0; i < pos; ) {
        bool prev_num_ctx = (i > 0 && ((buf[i - 1] >= '0' && buf[i - 1] <= '9') || buf[i - 1] == ')'));
        bool is_neg_start = (!prev_num_ctx && buf[i] == '-' && i + 1 < pos && buf[i + 1] >= '0' && buf[i + 1] <= '9');
        bool is_dig_start = (buf[i] >= '0' && buf[i] <= '9');
        if (is_neg_start || is_dig_start) {
            long long val = 0;
            int ni = i;
            if (llm_parse_int_at(buf, pos, i, &val, &ni)) {
                last_val = val;
                found = true;
            } else {
                found = false; // non-integer decimal at tail supersedes earlier ints
            }
            i = (ni > i) ? ni : (i + 1);
        } else {
            i++;
        }
    }
    if (found) *out_val = last_val;
    return found;
}

struct GRPOPromptBank {
    int num_prompts = 0;
    int prompt_len = 0;
    int vocab_size = 0;
    int eos_token_id = 0;
    int pad_token_id = 0;
    int* prompt_tokens = nullptr; // (num_prompts, prompt_len) left-padded
    int* prompt_starts = nullptr; // (num_prompts,) index of first non-pad prompt token
    int* answers = nullptr;       // (num_prompts,)
    // Token-to-ASCII-string table for exact general C++ verifier parsing
    int* tok_str_off = nullptr;   // (vocab_size + 1,)
    char* tok_str_buf = nullptr;

    void load(const char* path) {
        FILE* fp = fopen(path, "rb");
        LLM_CHECK(fp != nullptr, "failed to open .pufgrpo prompt bank");
        uint32_t magic = 0, ver = 0;
        LLM_FREAD(&magic, 4, 1, fp);
        LLM_FREAD(&ver, 4, 1, fp);
        LLM_CHECK(magic == PUFGRPO_MAGIC && (ver == 1 || ver == 2), "bad .pufgrpo magic/version");
        LLM_FREAD(&num_prompts, 4, 1, fp);
        LLM_FREAD(&prompt_len, 4, 1, fp);
        LLM_FREAD(&vocab_size, 4, 1, fp);
        LLM_FREAD(&eos_token_id, 4, 1, fp);
        if (ver >= 2) {
            LLM_FREAD(&pad_token_id, 4, 1, fp);
        } else {
            pad_token_id = eos_token_id;
        }
        int str_bytes = 0;
        LLM_FREAD(&str_bytes, 4, 1, fp);
        LLM_CHECK(num_prompts > 0 && prompt_len > 0 && vocab_size > 0, "invalid .pufgrpo header");

        prompt_tokens = (int*)malloc((size_t)num_prompts * prompt_len * sizeof(int));
        prompt_starts = (int*)calloc((size_t)num_prompts, sizeof(int));
        answers = (int*)malloc((size_t)num_prompts * sizeof(int));
        tok_str_off = (int*)malloc((size_t)(vocab_size + 1) * sizeof(int));
        tok_str_buf = (char*)malloc((size_t)str_bytes + 1);
        LLM_CHECK(prompt_tokens && prompt_starts && answers && tok_str_off && tok_str_buf, "malloc failed in .pufgrpo");
        LLM_FREAD(prompt_tokens, sizeof(int), (size_t)num_prompts * prompt_len, fp);
        if (ver >= 2) {
            LLM_FREAD(prompt_starts, sizeof(int), (size_t)num_prompts, fp);
        }
        LLM_FREAD(answers, sizeof(int), (size_t)num_prompts, fp);
        LLM_FREAD(tok_str_off, sizeof(int), (size_t)(vocab_size + 1), fp);
        LLM_FREAD(tok_str_buf, 1, (size_t)str_bytes, fp);
        tok_str_buf[str_bytes] = '\0';
        fclose(fp);
    }

    int decode_tokens(const int* toks, int len, char* buf, int buf_cap) const {
        int pos = 0;
        int lim = buf_cap - 1;
        for (int i = 0; i < len && pos < lim; i++) {
            int tid = toks[i];
            if (tid == eos_token_id) break;
            if (tid < 0 || tid >= vocab_size) continue;
            int s = tok_str_off[tid], e = tok_str_off[tid + 1];
            for (int k = s; k < e && pos < lim; k++) buf[pos++] = tok_str_buf[k];
        }
        buf[pos] = '\0';
        return pos;
    }

    // Decode completion token slice to text and verify exact GSM8K integer answer!
    // Reward shaping:
    //   1.00 = exact integer match with `#### <ans>` format
    //   0.85 = exact integer match (fallback last integer without `####`)
    //   0.15 = produced `####` format but wrong/non-integer answer
    //   0.05 = produced an integer without `####`, wrong answer
    //   0.00 = no valid answer
    float verify_math(const int* comp_toks, int comp_len, int expected_ans,
            int* parsed_out = nullptr, int* exact_out = nullptr, int* hash_fmt_out = nullptr) const {
        char buf[8192];
        int pos = decode_tokens(comp_toks, comp_len, buf, (int)sizeof(buf));
        long long parsed = 0;
        int has_hash = 0;
        bool found = llm_extract_gsm8k_answer(buf, pos, &parsed, &has_hash);
        int exact = (found && parsed == (long long)expected_ans) ? 1 : 0;
        if (parsed_out) *parsed_out = found ? (int)parsed : -999999;
        if (exact_out) *exact_out = exact;
        if (hash_fmt_out) *hash_fmt_out = has_hash;
        if (exact && has_hash) return 1.0f;
        if (exact) return 0.85f;
        if (has_hash) return 0.15f;
        if (found) return 0.05f;
        return 0.0f;
    }

    void free_all() {
        free(prompt_tokens); free(prompt_starts); free(answers); free(tok_str_off); free(tok_str_buf);
        prompt_tokens = nullptr; prompt_starts = nullptr; answers = nullptr; tok_str_off = nullptr; tok_str_buf = nullptr;
    }
};

// Forward-only logprob extraction over chunk of logits (C, V) — 1-pass online softmax + uint4!
__global__ void llm_logprob_chunk_kernel(
        float* __restrict__ out_lp,
        const llm_t* __restrict__ logits,
        const int* __restrict__ targets,
        const float* __restrict__ mask,
        int C, int V, float inv_T) {
    __shared__ float smem[32];
#if !defined(LLM_PRECISION_FLOAT)
    __shared__ float smem2[32];
#endif
    int r = blockIdx.x;
    if (r >= C) return;
    int tgt = targets[r];
    if (tgt < 0 || tgt >= V || (mask && mask[r] <= 0.0f)) {
        if (threadIdx.x == 0) out_lp[r] = 0.0f;
        return;
    }
    const llm_t* row = logits + (long)r * V;
#if !defined(LLM_PRECISION_FLOAT)
    if ((V & 7) == 0) {
        int V8 = V >> 3;
        const uint4* r8 = (const uint4*)row;
        float inv_T_log2 = inv_T * LLM_LOG2E;
        float m_loc = -1e30f, s_loc = 0.0f;
        for (int i = threadIdx.x; i < V8; i += blockDim.x) {
            uint4 raw = __ldg(r8 + i);
            const __nv_bfloat162* p = (const __nv_bfloat162*)&raw;
            float vals[8], m_c = -1e30f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f = __bfloat1622float2(p[k]);
                vals[2 * k]     = f.x * inv_T_log2;
                vals[2 * k + 1] = f.y * inv_T_log2;
                m_c = fmaxf(m_c, fmaxf(vals[2 * k], vals[2 * k + 1]));
            }
            float m_new = fmaxf(m_loc, m_c);
            float alpha = (m_loc <= -1e29f) ? 0.0f : exp2f(m_loc - m_new);
            float es = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) es += exp2f(vals[j] - m_new);
            s_loc = s_loc * alpha + es;
            m_loc = m_new;
        }
        float m_blk = llm_block_max(m_loc, smem);
        float s_blk = llm_block_sum((m_loc <= -1e29f) ? 0.0f : (s_loc * exp2f(m_loc - m_blk)), smem2);
        if (threadIdx.x == 0) {
            float lse_nat = (m_blk + log2f(s_blk)) * (1.0f / LLM_LOG2E);
            out_lp[r] = __bfloat162float(row[tgt]) * inv_T - lse_nat;
        }
        return;
    }
#endif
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

// Fused Chunked GRPO + Schulman KL Backward (2-pass online softmax + 128-bit uint4 + exp2f!).
__global__ void llm_grpo_chunk_bwd_kernel(
        llm_t* __restrict__ logits,
        const int* __restrict__ targets,
        const float* __restrict__ mask,
        const float* __restrict__ old_lp,
        const float* __restrict__ ref_lp,
        const float* __restrict__ adv,
        float* __restrict__ metrics_out,
        int C, int V, float inv_T, float clip_eps, float kl_coef,
        float grad_scale_val, const float* __restrict__ grad_scale_d) {
    __shared__ float smem[32];
#if !defined(LLM_PRECISION_FLOAT)
    __shared__ float smem2[32];
#endif
    int r = blockIdx.x;
    if (r >= C) return;

    int tgt = targets[r];
    float msk = mask ? mask[r] : 1.0f;
    bool valid = (tgt >= 0 && tgt < V && msk > 0.0f);
    llm_t* row = logits + (long)r * V;

    if (!valid) {
#if !defined(LLM_PRECISION_FLOAT)
        if ((V & 7) == 0) {
            uint4 z = make_uint4(0, 0, 0, 0);
            uint4* r8 = (uint4*)row;
            int V8 = V >> 3;
            for (int v = threadIdx.x; v < V8; v += blockDim.x) r8[v] = z;
            return;
        }
#endif
        llm_t z = llm_from_f32(0.0f);
        for (int v = threadIdx.x; v < V; v += blockDim.x) row[v] = z;
        return;
    }

    float grad_scale = grad_scale_d ? grad_scale_d[0] : grad_scale_val;

#if !defined(LLM_PRECISION_FLOAT)
    if ((V & 7) == 0) {
        int V8 = V >> 3;
        uint4* r8 = (uint4*)row;
        float inv_T_log2 = inv_T * LLM_LOG2E;
        float m_loc = -1e30f, s_loc = 0.0f;
        for (int i = threadIdx.x; i < V8; i += blockDim.x) {
            uint4 raw = __ldg(r8 + i);
            const __nv_bfloat162* p = (const __nv_bfloat162*)&raw;
            float vals[8], m_c = -1e30f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f = __bfloat1622float2(p[k]);
                vals[2 * k]     = f.x * inv_T_log2;
                vals[2 * k + 1] = f.y * inv_T_log2;
                m_c = fmaxf(m_c, fmaxf(vals[2 * k], vals[2 * k + 1]));
            }
            float m_new = fmaxf(m_loc, m_c);
            float alpha = (m_loc <= -1e29f) ? 0.0f : exp2f(m_loc - m_new);
            float es = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) es += exp2f(vals[j] - m_new);
            s_loc = s_loc * alpha + es;
            m_loc = m_new;
        }
        float m_blk = llm_block_max(m_loc, smem);
        float s_blk = llm_block_sum((m_loc <= -1e29f) ? 0.0f : (s_loc * exp2f(m_loc - m_blk)), smem2);
        float lse_nat = (m_blk + log2f(s_blk)) * (1.0f / LLM_LOG2E);
        float inv_s = 1.0f / s_blk;
        float cur_lp = __bfloat162float(row[tgt]) * inv_T - lse_nat;

        float a = adv[r];
        float olp = old_lp[r];
        float log_ratio = fminf(fmaxf(cur_lp - olp, -10.0f), 10.0f);
        float ratio = __expf(log_ratio);
        bool clipped = (a > 0.0f && ratio > 1.0f + clip_eps) || (a < 0.0f && ratio < 1.0f - clip_eps);
        float d_pg_dlp = clipped ? 0.0f : (-ratio * a);

        float kl_val = 0.0f, d_kl_dlp = 0.0f;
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
        float g_lp_scaled = (d_pg_dlp + kl_coef * d_kl_dlp) * grad_scale * msk * inv_T;
        __syncthreads(); // ensure all threads finished reading row[tgt] before in-place overwrite
        int tgt8 = tgt >> 3, tgt_rem = tgt & 7;
        for (int i = threadIdx.x; i < V8; i += blockDim.x) {
            uint4 raw = r8[i];
            __nv_bfloat162* p = (__nv_bfloat162*)&raw;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f = __bfloat1622float2(p[k]);
                float p0 = exp2f(f.x * inv_T_log2 - m_blk) * inv_s;
                float p1 = exp2f(f.y * inv_T_log2 - m_blk) * inv_s;
                float d0 = ((i == tgt8 && 2 * k == tgt_rem) ? 1.0f : 0.0f) - p0;
                float d1 = ((i == tgt8 && 2 * k + 1 == tgt_rem) ? 1.0f : 0.0f) - p1;
                p[k] = __floats2bfloat162_rn(g_lp_scaled * d0, g_lp_scaled * d1);
            }
            r8[i] = raw;
        }
        return;
    }
#endif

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

    float g_lp_scaled = (d_pg_dlp + kl_coef * d_kl_dlp) * grad_scale * msk * inv_T;
    __syncthreads(); // ensure all threads finished reading row[tgt] before in-place overwrite
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float p = __expf(llm_to_f32(row[v]) * inv_T - max_v) * inv_sum;
        float dz = g_lp_scaled * ((v == tgt ? 1.0f : 0.0f) - p);
        row[v] = llm_from_f32(dz);
    }
}

// Compute forward-only logprobs over a batch (B, T) using model `m` (exact training forward path!).
static void model_compute_logprobs(LLMModel& m, const int* tokens_d, const int* targets_d,
        const float* mask_d, float* out_lp_d, int B, int T, float inv_T, cudaStream_t stream,
        const int* doc_ids_d = nullptr, const int* pos_ids_d = nullptr) {
    int L = m.cfg.num_layers, H = m.cfg.hidden_size, V = m.cfg.vocab_size, N = B * T;
    llm_embed_fwd_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
        m.x_in[0], m.embed, tokens_d, N, H);
    for (int l = 0; l < L; l++) {
        int slot = m.grad_checkpoint ? 0 : l;
        m.layer_forward(l, m.x_in[l], m.x_in[l + 1], m.acts[slot], B, T, stream, doc_ids_d, pos_ids_d);
    }
    launch_llm_rmsnorm_fwd(m.h_final, m.inv_rms_final, m.x_in[L], m.final_norm, N, H, m.cfg.rms_norm_eps, stream);
    for (int c = 0; c < N; c += m.ce_chunk) {
        int cn = (c + m.ce_chunk <= N) ? m.ce_chunk : (N - c);
        m.be->linear_fwd(m.h_final + (long)c * H, m.lm_head, m.logits_chunk, cn, V, H, stream);
        llm_logprob_chunk_kernel<<<cn, 512, 0, stream>>>(
            out_lp_d + c, m.logits_chunk, targets_d + c, mask_d + c, cn, V, inv_T);
    }
}

// Forward + GRPO Backward over one micro-batch (B, T) reusing LLMModel's shared layers_backward!
static void model_grpo_forward_backward(LLMModel& m,
        const int* tokens_d, const int* targets_d, const float* mask_d,
        const float* old_lp_d, const float* ref_lp_d, const float* adv_d,
        float* metrics_d, int B, int T, float inv_T, float clip_eps, float kl_coef,
        float grad_scale_val, const float* grad_scale_d, cudaStream_t stream,
        const int* doc_ids_d = nullptr, const int* pos_ids_d = nullptr) {
    int L = m.cfg.num_layers, H = m.cfg.hidden_size, V = m.cfg.vocab_size;
    int N = B * T;

    llm_embed_fwd_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
        m.x_in[0], m.embed, tokens_d, N, H);
    for (int l = 0; l < L; l++) {
        int slot = m.grad_checkpoint ? 0 : l;
        m.layer_forward(l, m.x_in[l], m.x_in[l + 1], m.acts[slot], B, T, stream, doc_ids_d, pos_ids_d);
    }
    launch_llm_rmsnorm_fwd(m.h_final, m.inv_rms_final, m.x_in[L], m.final_norm, N, H, m.cfg.rms_norm_eps, stream);

    for (int c = 0; c < N; c += m.ce_chunk) {
        int cn = (c + m.ce_chunk <= N) ? m.ce_chunk : (N - c);
        m.be->linear_fwd(m.h_final + (long)c * H, m.lm_head, m.logits_chunk, cn, V, H, stream);
        llm_grpo_chunk_bwd_kernel<<<cn, 512, 0, stream>>>(
            m.logits_chunk, targets_d + c, mask_d + c, old_lp_d + c,
            ref_lp_d ? (ref_lp_d + c) : nullptr, adv_d + c, metrics_d,
            cn, V, inv_T, clip_eps, kl_coef, grad_scale_val, grad_scale_d);
        m.be->linear_bwd_dx(m.logits_chunk, m.lm_head, m.tmp_h + (long)c * H, cn, V, H, stream);
        if (m.d_lm_head) {
            m.be->linear_bwd_dw(m.logits_chunk, m.h_final + (long)c * H, m.d_lm_head, cn, V, H, stream, 1.0f, 1.0f);
        }
    }

    m.layers_backward(tokens_d, B, T, stream, doc_ids_d, pos_ids_d);
}

struct GRPOConfig {
    int prompts_per_step = 4;
    int group_size = 8;        // G completions per prompt -> B_rollout = prompts_per_step * G
    int max_new = 32;
    int grpo_epochs = 2;
    int train_micro_batch = 8; // divides B_rollout
    float temperature = 0.8f;
    int top_k = 0;             // 0 = disabled (full vocab), >0 = exact GPU Top-k
    float top_p = 1.0f;        // 1.0 = disabled, (0,1) = exact GPU Top-p nucleus
    float clip_eps = 0.2f;
    float kl_coef = 0.04f;
};

static void run_grpo(const char* model_path, const char* prompts_path, const char* out_path,
        const LLMTrainConfig& tc, const LLMLoRAConfig& lc, const GRPOConfig& gc,
        const char* resume_path = "", const char* ckpt_out_path = "") {
    LLMBackend be;
    be.init(tc.backend, 0, true);

    GRPOPromptBank bank;
    bank.load(prompts_path);

    int P_len = bank.prompt_len;
    int max_new = gc.max_new;
    int T_full = P_len + max_new;
    int B_ro = gc.prompts_per_step * gc.group_size;
    int B_tr = (gc.train_micro_batch > 0 && gc.train_micro_batch <= B_ro) ? gc.train_micro_batch : B_ro;
    LLM_CHECK(B_ro % B_tr == 0, "train_micro_batch must divide prompts_per_step * group_size");
    int num_mb = B_ro / B_tr;
    float inv_T = (gc.temperature > 0.0f) ? (1.0f / gc.temperature) : 1.0f;

    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(model_path, &file_dtype);
    bool use_qlora = (tc.qlora != 0) || (file_dtype == PUFLLM_DTYPE_NF4);
    LLM_CHECK(!use_qlora || lc.enabled(), "GRPO QLoRA (--qlora=1 or NF4 model) requires --lora-rank > 0");
    LLMModel m;
    m.init_params(cfg, &be, use_qlora);
    m.load_weights(model_path);
    if (lc.enabled()) m.init_lora(lc, (uint64_t)tc.seed);
    m.init_train(B_tr, T_full, tc.ce_chunk_tokens, tc.grad_checkpoint != 0, !lc.enabled());

    // Reference policy for KL penalty:
    //  - LoRA mode: 0 extra VRAM via m.bypass_lora = true!
    //  - Full-weight mode: frozen contiguous weight snapshot (rebased in-place, 0 extra activations!)
    void* ref_param_base = nullptr;
    bool use_kl = (gc.kl_coef > 0.0f);
    if (use_kl && !lc.enabled()) {
        LLM_CUDA_CHECK(cudaMalloc(&ref_param_base, m.param_alloc.total_bytes));
        LLM_CUDA_CHECK(cudaMemcpy(ref_param_base, m.param_alloc.base, m.param_alloc.total_bytes, cudaMemcpyDeviceToDevice));
    }

    LLMGenerator gen;
    gen.init(&m, B_ro, T_full, P_len, tc.use_cudagraphs != 0);

    LLMOptimizer opt;
    size_t trainable = register_model_with_optimizer(m, opt, tc.use_muon != 0);
    opt.init(&be);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    const char* mode_str = use_qlora ? "QLoRA-NF4" : (lc.enabled() ? "LoRA" : "Full");
    printf("[GRPO] model=%s | mode=%s(r=%d) | P=%d new=%d | prompts=%d x G=%d (B_ro=%d, B_tr=%d, ep=%d, kl=%.3f) | trainable=%.2fM | VRAM=%.2f GB\n",
        model_path, mode_str, lc.rank, P_len, max_new,
        gc.prompts_per_step, gc.group_size, B_ro, B_tr, gc.grpo_epochs, gc.kl_coef, (double)trainable / 1e6, used_gb);

    // Host staging
    int* h_prompts = (int*)malloc((size_t)B_ro * P_len * sizeof(int));
    int* h_pstarts = (int*)malloc((size_t)B_ro * sizeof(int));
    int* h_comp = (int*)malloc((size_t)B_ro * max_new * sizeof(int));
    int* h_full_tok = (int*)malloc((size_t)B_ro * T_full * sizeof(int));
    int* h_full_tgt = (int*)malloc((size_t)B_ro * T_full * sizeof(int));
    int* h_full_doc = (int*)malloc((size_t)B_ro * T_full * sizeof(int));
    int* h_full_pos = (int*)malloc((size_t)B_ro * T_full * sizeof(int));
    float* h_full_msk = (float*)malloc((size_t)B_ro * T_full * sizeof(float));
    float* h_full_adv = (float*)malloc((size_t)B_ro * T_full * sizeof(float));
    float* h_rewards = (float*)malloc((size_t)B_ro * sizeof(float));

    // Device microbatch buffers (+ full batch old_lp & ref_lp buffers computed via exact training forward pass!)
    cudaStream_t grpo_stream = nullptr;
    LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&grpo_stream, cudaStreamNonBlocking));

    size_t N_mb = (size_t)B_tr * T_full;
    int *d_tok = nullptr, *d_tgt = nullptr, *d_doc = nullptr, *d_pos = nullptr;
    float *d_msk = nullptr, *d_olp_mb = nullptr, *d_olp_all = nullptr, *d_adv = nullptr;
    float *d_ref_mb = nullptr, *d_ref_all = nullptr, *d_metrics = nullptr, *d_grad_scale = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_doc, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_pos, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_olp_mb, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_olp_all, (size_t)B_ro * T_full * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_adv, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_grad_scale, sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_tok, 0, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_tgt, 0, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_doc, 0, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_pos, 0, N_mb * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_msk, 0, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_olp_mb, 0, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_adv, 0, N_mb * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_grad_scale, 0, sizeof(float)));
    if (use_kl) {
        LLM_CUDA_CHECK(cudaMalloc(&d_ref_all, (size_t)B_ro * T_full * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_ref_mb, N_mb * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemset(d_ref_mb, 0, N_mb * sizeof(float)));
    }
    LLM_CUDA_CHECK(cudaMalloc(&d_metrics, 3 * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_metrics, 0, 3 * sizeof(float)));

    // Optional CUDA Graph capture for old_lp, ref_lp, and GRPO forward+backward micro-steps!
    cudaGraphExec_t grpo_old_exec = nullptr;
    cudaGraphExec_t grpo_ref_exec = nullptr;
    cudaGraphExec_t grpo_fb_exec = nullptr;
    if (tc.use_cudagraphs != 0) {
        // 1. Live-policy old_lp graph (exact training forward pass -> epoch-0 ratio == 1.0000!)
        model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_olp_mb, B_tr, T_full, inv_T, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
        cudaGraph_t go = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(grpo_stream, cudaStreamCaptureModeRelaxed));
        model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_olp_mb, B_tr, T_full, inv_T, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamEndCapture(grpo_stream, &go));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&grpo_old_exec, go, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(go));

        // 2. Reference-policy logprob graph (bypass_lora for LoRA, ref_param_base for Full!)
        if (d_ref_all) {
            if (lc.enabled()) m.bypass_lora = true;
            else m.rebase_params(ref_param_base);
            model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_ref_mb, B_tr, T_full, inv_T, grpo_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
            cudaGraph_t gr = nullptr;
            LLM_CUDA_CHECK(cudaStreamBeginCapture(grpo_stream, cudaStreamCaptureModeRelaxed));
            model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_ref_mb, B_tr, T_full, inv_T, grpo_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamEndCapture(grpo_stream, &gr));
            LLM_CUDA_CHECK(cudaGraphInstantiate(&grpo_ref_exec, gr, nullptr, nullptr, 0));
            LLM_CUDA_CHECK(cudaGraphDestroy(gr));
            if (lc.enabled()) m.bypass_lora = false;
            else m.rebase_params(m.param_alloc.base);
        }

        // 3. GRPO forward + backward graph
        m.zero_grads(grpo_stream);
        model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, d_olp_mb, d_ref_mb, d_adv, d_metrics,
            B_tr, T_full, inv_T, gc.clip_eps, gc.kl_coef, 0.0f, d_grad_scale, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
        cudaGraph_t g2 = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(grpo_stream, cudaStreamCaptureModeRelaxed));
        model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, d_olp_mb, d_ref_mb, d_adv, d_metrics,
            B_tr, T_full, inv_T, gc.clip_eps, gc.kl_coef, 0.0f, d_grad_scale, grpo_stream, d_doc, d_pos);
        LLM_CUDA_CHECK(cudaStreamEndCapture(grpo_stream, &g2));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&grpo_fb_exec, g2, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(g2));
        m.zero_grads(grpo_stream);
        LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
    }

    int* prompt_perm = (int*)malloc((size_t)bank.num_prompts * sizeof(int));
    for (int i = 0; i < bank.num_prompts; i++) prompt_perm[i] = i;
    uint64_t shuf_rng = (uint64_t)tc.seed ^ 0x517CC1B727220A95ULL;
    if (tc.shuffle) llm_shuffle_indices(prompt_perm, bank.num_prompts, shuf_rng);

    int p_cursor = 0;
    int start_step = 0;
    uint32_t adapter_mode = use_qlora ? 2u : (lc.enabled() ? 1u : 0u);
    if (resume_path && resume_path[0]) {
        start_step = opt.load_checkpoint(resume_path, 1u, adapter_mode, lc, cfg,
            tc.use_muon != 0, &p_cursor, prompt_perm, bank.num_prompts, &shuf_rng);
        printf("[GRPO] Resumed from %s at step=%d/%d (opt_step=%d, cursor=%d)\n",
            resume_path, start_step, tc.total_steps, opt.step_count, p_cursor);
    }

    double total_rollout_s = 0.0, total_train_s = 0.0;
    double t_start = llm_wall_time();

    for (int step = start_step; step < tc.total_steps; step++) {
        double ts0 = llm_wall_time();
        // 1. Assemble B_ro = prompts_per_step * G left-padded prompts
        int step_ans[256];
        LLM_CHECK(gc.prompts_per_step <= 256, "prompts_per_step > 256");
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {
            if (p_cursor >= bank.num_prompts) {
                p_cursor = 0;
                if (tc.shuffle) llm_shuffle_indices(prompt_perm, bank.num_prompts, shuf_rng);
            }
            int pidx = prompt_perm[p_cursor++];
            step_ans[pi] = bank.answers[pidx];
            for (int g = 0; g < gc.group_size; g++) {
                int b = pi * gc.group_size + g;
                h_pstarts[b] = bank.prompt_starts[pidx];
                memcpy(h_prompts + (size_t)b * P_len,
                    bank.prompt_tokens + (size_t)pidx * P_len, P_len * sizeof(int));
            }
        }

        // 2. Zero-copy batched rollout generation using live weights (+ CUDA-graphed decode, Top-k/Top-p & EOS!)
        gen.generate_batch(h_prompts, B_ro, P_len, max_new, gc.temperature,
            (uint64_t)tc.seed + (uint64_t)step * 997ULL, h_comp, nullptr,
            h_pstarts, bank.eos_token_id, gc.top_k, gc.top_p);
        double t_ro = llm_wall_time() - ts0;
        total_rollout_s += t_ro;

        // 3. Verify completions & compute GRPO group-normalized advantages + left-pad masks
        double mean_rew = 0.0, acc_rate = 0.0, strict_rate = 0.0;
        double total_valid_toks = 0.0;
        for (int pi = 0; pi < gc.prompts_per_step; pi++) {
            float r_sum = 0.0f;
            for (int g = 0; g < gc.group_size; g++) {
                int b = pi * gc.group_size + g;
                int exact = 0, has_hash = 0;
                float r = bank.verify_math(h_comp + (size_t)b * max_new, max_new, step_ans[pi], nullptr, &exact, &has_hash);
                h_rewards[b] = r;
                r_sum += r;
                mean_rew += r;
                if (exact) acc_rate += 1.0;
                if (exact && has_hash) strict_rate += 1.0;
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
                int ps = h_pstarts[b];
                float adv_b = (r_var < 1e-8f) ? 0.0f : ((h_rewards[b] - r_mean) / r_std);
                int* ft = h_full_tok + (size_t)b * T_full;
                int* fg = h_full_tgt + (size_t)b * T_full;
                int* fd = h_full_doc + (size_t)b * T_full;
                int* fp = h_full_pos + (size_t)b * T_full;
                float* fm = h_full_msk + (size_t)b * T_full;
                float* fa = h_full_adv + (size_t)b * T_full;
                memcpy(ft, h_prompts + (size_t)b * P_len, P_len * sizeof(int));
                memcpy(ft + P_len, h_comp + (size_t)b * max_new, max_new * sizeof(int));
                for (int t = 0; t < T_full; t++) {
                    fg[t] = (t + 1 < T_full) ? ft[t + 1] : -100;
                    fd[t] = (t < ps) ? -1 : 0;
                    fp[t] = (t < ps) ? 0 : (t - ps);
                    fm[t] = 0.0f;
                    fa[t] = adv_b;
                }
                // Completion token k (0..max_new-1) is predicted at position (P_len - 1 + k)
                for (int k = 0; k < max_new; k++) {
                    int pos = P_len - 1 + k;
                    fm[pos] = 1.0f;
                    total_valid_toks += 1.0;
                    if (h_comp[(size_t)b * max_new + k] == bank.eos_token_id) break;
                }
            }
        }
        mean_rew /= (double)B_ro;
        acc_rate /= (double)B_ro;
        strict_rate /= (double)B_ro;

        double t_tr0 = llm_wall_time();
        // 4a. Compute exact old_lp using training forward pass (guarantees epoch-0 ratio == 1.0000!)
        for (int mb = 0; mb < num_mb; mb++) {
            size_t off = (size_t)mb * B_tr * T_full;
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_full_tgt + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_full_msk + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
            if (grpo_old_exec) {
                LLM_CUDA_CHECK(cudaGraphLaunch(grpo_old_exec, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_olp_all + off, d_olp_mb, N_mb * sizeof(float), cudaMemcpyDeviceToDevice, grpo_stream));
            } else {
                model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_olp_all + off, B_tr, T_full, inv_T, grpo_stream, d_doc, d_pos);
            }
        }

        // 4b. Reference policy logprobs (LoRA: bypass_lora; Full: frozen ref_param_base!)
        if (d_ref_all) {
            if (lc.enabled()) m.bypass_lora = true;
            else if (!grpo_ref_exec) m.rebase_params(ref_param_base);
            for (int mb = 0; mb < num_mb; mb++) {
                size_t off = (size_t)mb * B_tr * T_full;
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_full_tgt + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_full_msk + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                if (grpo_ref_exec) {
                    LLM_CUDA_CHECK(cudaGraphLaunch(grpo_ref_exec, grpo_stream));
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_ref_all + off, d_ref_mb, N_mb * sizeof(float), cudaMemcpyDeviceToDevice, grpo_stream));
                } else {
                    model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_ref_all + off, B_tr, T_full, inv_T, grpo_stream, d_doc, d_pos);
                }
            }
            if (lc.enabled()) m.bypass_lora = false;
            else if (!grpo_ref_exec) m.rebase_params(m.param_alloc.base);
        }

        // 5. GRPO update epochs
        float h_metrics[3] = {0, 0, 0};
        float gnorm = 0.0f;
        float cur_lr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.lr, tc.min_lr_ratio);
        float cur_mlr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.muon_lr, tc.min_lr_ratio);
        float grad_scale = total_valid_toks > 0.0 ? (float)(1.0 / total_valid_toks) : 0.0f;
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_grad_scale, &grad_scale, sizeof(float), cudaMemcpyHostToDevice, grpo_stream));

        for (int ep = 0; ep < gc.grpo_epochs; ep++) {
            m.zero_grads(grpo_stream);
            LLM_CUDA_CHECK(cudaMemsetAsync(d_metrics, 0, 3 * sizeof(float), grpo_stream));
            for (int mb = 0; mb < num_mb; mb++) {
                size_t off = (size_t)mb * B_tr * T_full;
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_full_tok + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_full_tgt + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_full_doc + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_full_pos + off, N_mb * sizeof(int), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_full_msk + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_adv, h_full_adv + off, N_mb * sizeof(float), cudaMemcpyHostToDevice, grpo_stream));
                if (grpo_fb_exec) {
                    LLM_CUDA_CHECK(cudaMemcpyAsync(d_olp_mb, d_olp_all + off, N_mb * sizeof(float), cudaMemcpyDeviceToDevice, grpo_stream));
                    if (d_ref_all) {
                        LLM_CUDA_CHECK(cudaMemcpyAsync(d_ref_mb, d_ref_all + off, N_mb * sizeof(float), cudaMemcpyDeviceToDevice, grpo_stream));
                    }
                    LLM_CUDA_CHECK(cudaGraphLaunch(grpo_fb_exec, grpo_stream));
                } else {
                    model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, d_olp_all + off,
                        d_ref_all ? (d_ref_all + off) : nullptr, d_adv, d_metrics,
                        B_tr, T_full, inv_T, gc.clip_eps, gc.kl_coef, grad_scale, nullptr, grpo_stream, d_doc, d_pos);
                }
            }
            gnorm = opt.step(cur_lr, cur_mlr, tc.beta1, tc.beta2, tc.eps,
                tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, grpo_stream);
            LLM_CUDA_CHECK(cudaMemcpyAsync(h_metrics, d_metrics, 3 * sizeof(float), cudaMemcpyDeviceToHost, grpo_stream));
            LLM_CUDA_CHECK(cudaStreamSynchronize(grpo_stream));
        }
        double t_tr = llm_wall_time() - t_tr0;
        total_train_s += t_tr;
        double dt = t_ro + t_tr;

        if (step == 0 || (step + 1) % tc.log_interval == 0 || step == tc.total_steps - 1) {
            float mean_kl = total_valid_toks > 0.0 ? (h_metrics[1] / (float)total_valid_toks) : 0.0f;
            float clip_frac = total_valid_toks > 0.0 ? (h_metrics[2] / (float)total_valid_toks) : 0.0f;
            printf("grpo=%3d/%d | rew=%.3f acc=%.1f%% (####=%.1f%%) | kl=%.4f clip=%.3f gnorm=%.2f | ro=%.0fms tr=%.0fms (%.0f comp_tok/s)\n",
                step + 1, tc.total_steps, mean_rew, acc_rate * 100.0, strict_rate * 100.0, mean_kl, clip_frac, gnorm,
                t_ro * 1000.0, t_tr * 1000.0, (double)(B_ro * max_new) / dt);
            fflush(stdout);
        }
        if (tc.save_interval > 0 && out_path && out_path[0] && (step + 1) % tc.save_interval == 0 && step + 1 < tc.total_steps) {
            char ckpt_p[512], state_p[528];
            snprintf(ckpt_p, sizeof(ckpt_p), "%s.step%d", out_path, step + 1);
            snprintf(state_p, sizeof(state_p), "%s.step%d.pufckpt", out_path, step + 1);
            printf("[GRPO] Saving periodic checkpoint -> %s (+ %s)\n", ckpt_p, state_p);
            m.save_weights(ckpt_p);
            opt.save_checkpoint(state_p, 1u, adapter_mode, lc, cfg, tc.use_muon != 0,
                step + 1, p_cursor, prompt_perm, bank.num_prompts, shuf_rng);
        }
    }

    double total_wall = llm_wall_time() - t_start;
    int ran_steps = tc.total_steps - start_step;
    double total_comp_toks = (double)(ran_steps > 0 ? ran_steps : 1) * B_ro * max_new;
    printf("[GRPO DONE] total=%.2fs (rollout=%.2fs, train=%.2fs) | overall=%.0f comp_tok/s | skipped=%d | VRAM=%.2f GB\n",
        total_wall, total_rollout_s, total_train_s, total_comp_toks / total_wall, opt.skipped_steps, used_gb);

    if (out_path && out_path[0]) {
        printf("[GRPO] Saving checkpoint -> %s\n", out_path);
        m.save_weights(out_path);
    }
    if (ckpt_out_path && ckpt_out_path[0]) {
        printf("[GRPO] Saving resumable optimizer state -> %s\n", ckpt_out_path);
        opt.save_checkpoint(ckpt_out_path, 1u, adapter_mode, lc, cfg, tc.use_muon != 0,
            tc.total_steps, p_cursor, prompt_perm, bank.num_prompts, shuf_rng);
    }

    free(prompt_perm);
    if (grpo_old_exec) cudaGraphExecDestroy(grpo_old_exec);
    if (grpo_ref_exec) cudaGraphExecDestroy(grpo_ref_exec);
    if (grpo_fb_exec) cudaGraphExecDestroy(grpo_fb_exec);
    cudaStreamDestroy(grpo_stream);
    free(h_prompts); free(h_pstarts); free(h_comp);
    free(h_full_tok); free(h_full_tgt); free(h_full_doc); free(h_full_pos);
    free(h_full_msk); free(h_full_adv); free(h_rewards);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_doc); cudaFree(d_pos); cudaFree(d_msk);
    cudaFree(d_olp_mb); cudaFree(d_olp_all); cudaFree(d_adv); cudaFree(d_metrics); cudaFree(d_grad_scale);
    if (d_ref_all) cudaFree(d_ref_all);
    if (d_ref_mb) cudaFree(d_ref_mb);
    if (ref_param_base) cudaFree(ref_param_base);
    opt.destroy();
    gen.free_all();
    m.free_all();
    bank.free_all();
    be.destroy();
}

static void run_eval_gsm8k(const char* model_path, const char* data_path,
        int B, int max_new, int limit, const char* backend_name, bool use_cudagraphs = true, bool qlora_flag = false) {
    LLMBackend be;
    be.init(backend_name, 0, true);

    GRPOPromptBank bank;
    bank.load(data_path);
    int N_eval = (limit > 0 && limit < bank.num_prompts) ? limit : bank.num_prompts;
    int P_len = bank.prompt_len;
    if (B > N_eval) B = N_eval;

    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(model_path, &file_dtype);
    bool use_qlora = qlora_flag || (file_dtype == PUFLLM_DTYPE_NF4);
    LLM_CHECK(cfg.vocab_size == bank.vocab_size, "eval_gsm8k vocab mismatch between model and .pufgrpo");
    LLMModel m;
    m.init_params(cfg, &be, use_qlora);
    m.load_weights(model_path);

    LLMGenerator gen;
    gen.init(&m, B, P_len + max_new, P_len, use_cudagraphs);

    int* h_prompts = (int*)malloc((size_t)B * P_len * sizeof(int));
    int* h_pstarts = (int*)malloc((size_t)B * sizeof(int));
    int* h_comp = (int*)malloc((size_t)B * max_new * sizeof(int));
    LLM_CHECK(h_prompts && h_pstarts && h_comp, "eval_gsm8k host alloc failed");

    int n_exact = 0, n_strict = 0, n_hash = 0;
    long long total_gen_toks = 0;
    double t0 = llm_wall_time();
    char sample_buf[8192];

    for (int base = 0; base < N_eval; base += B) {
        int cur_B = (base + B <= N_eval) ? B : (N_eval - base);
        for (int b = 0; b < cur_B; b++) {
            int idx = base + b;
            h_pstarts[b] = bank.prompt_starts[idx];
            memcpy(h_prompts + (size_t)b * P_len,
                bank.prompt_tokens + (size_t)idx * P_len, (size_t)P_len * sizeof(int));
        }
        gen.generate_batch(h_prompts, cur_B, P_len, max_new, 0.0f, 0ULL, h_comp, nullptr,
            h_pstarts, bank.eos_token_id);

        for (int b = 0; b < cur_B; b++) {
            int idx = base + b;
            const int* comp = h_comp + (size_t)b * max_new;
            int tok_len = max_new;
            for (int k = 0; k < max_new; k++) {
                if (comp[k] == bank.eos_token_id) { tok_len = k + 1; break; }
            }
            total_gen_toks += tok_len;
            int parsed = -999999, exact = 0, has_hash = 0;
            bank.verify_math(comp, max_new, bank.answers[idx], &parsed, &exact, &has_hash);
            if (exact) n_exact++;
            if (exact && has_hash) n_strict++;
            if (has_hash) n_hash++;
            if (idx < 3) {
                int slen = bank.decode_tokens(comp, max_new, sample_buf, (int)sizeof(sample_buf));
                for (int c = 0; c < slen; c++) if (sample_buf[c] == '\n' || sample_buf[c] == '\r') sample_buf[c] = ' ';
                if (slen > 180) { sample_buf[177] = '.'; sample_buf[178] = '.'; sample_buf[179] = '.'; sample_buf[180] = '\0'; }
                printf("  [sample %d] gold=%d parsed=%d exact=%d ####=%d len=%d | %s\n",
                    idx, bank.answers[idx], parsed, exact, has_hash, tok_len, sample_buf);
            }
        }
        int done = base + cur_B;
        if (done % (B * 2) == 0 || done == N_eval) {
            printf("  eval=%d/%d | exact=%.1f%% (%d/%d) | strict_####=%.1f%% (%d/%d) | hash_fmt=%.1f%%\n",
                done, N_eval, 100.0 * n_exact / done, n_exact, done,
                100.0 * n_strict / done, n_strict, done, 100.0 * n_hash / done);
        }
    }

    double wall = llm_wall_time() - t0;
    printf("[EVAL GSM8K] N=%d | exact_acc=%.2f%% (%d/%d) | strict_####_acc=%.2f%% (%d/%d) | hash_fmt=%.1f%% | avg_len=%.1f | wall=%.2fs | tok/s=%.0f\n",
        N_eval, 100.0 * n_exact / N_eval, n_exact, N_eval,
        100.0 * n_strict / N_eval, n_strict, N_eval,
        100.0 * n_hash / N_eval, (double)total_gen_toks / N_eval,
        wall, (double)total_gen_toks / wall);

    free(h_prompts); free(h_pstarts); free(h_comp);
    gen.free_all();
    m.free_all();
    bank.free_all();
    be.destroy();
}
