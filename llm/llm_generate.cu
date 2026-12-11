#pragma once
#include "llm_model.cu"
#include <curand_kernel.h>
#include <vector>

// Phase 3: High-Speed Autoregressive Generation
// - Parallel Prompt Prefill populating per-layer KV cache (L, 2, B, nkv, T_max, d)
//   with full left-padding mask support (variable-length batched prompts!)
// - Batched KV-cached decode with 4-warp Split-K FlashDecoding (supports d<=128, any GQA group)
// - Full-layer CUDA-Graphed decode loop with device-side pos/step/EOS tracking (zero per-token launch overhead!)
// - Greedy + 1-pass Gumbel-Max + exact GPU Top-k / Top-p (Nucleus) sampling + EOS early stopping

struct DecodeStepState {
    int pos;
    int step;
    int done_count;
    int _pad;
    uint64_t seed;
};

__global__ void llm_decode_advance_kernel(DecodeStepState* st) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        st->pos += 1;
        st->step += 1;
    }
}

__global__ void llm_build_leftpad_masks_kernel(int* __restrict__ doc_ids,
        int* __restrict__ pos_ids, const int* __restrict__ prompt_starts,
        int B, int P_len) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * P_len) return;
    int t = (int)(idx % P_len);
    int b = (int)(idx / P_len);
    int ps = prompt_starts ? prompt_starts[b] : 0;
    if (t < ps) {
        doc_ids[idx] = -1;
        pos_ids[idx] = 0;
    } else {
        doc_ids[idx] = 0;
        pos_ids[idx] = t - ps;
    }
}

__global__ void llm_build_prefill_gdn_spans_kernel(int* __restrict__ slot_off,
        int* __restrict__ slot_len, const int* __restrict__ prompt_starts,
        int B, int P_len) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int ps = prompt_starts ? prompt_starts[b] : 0;
    if (ps < 0) ps = 0;
    if (ps > P_len) ps = P_len;
    slot_off[b] = b * P_len + ps;
    slot_len[b] = P_len - ps;
}

// Copy prefill K, V (B, nkv, P_len, d) into KV cache slots [0..P_len-1] of layer l (stride T_max).
__global__ void llm_kv_store_prefill_kernel(
        llm_t* __restrict__ k_cache, llm_t* __restrict__ v_cache,
        const llm_t* __restrict__ K_src, const llm_t* __restrict__ V_src,
        int B, int nkv, int P_len, int T_max, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * nkv * P_len * d;
    if (idx >= total) return;
    int di = (int)(idx % d);
    long r = idx / d;
    int t = (int)(r % P_len);
    r /= P_len;
    int kvh = (int)(r % nkv);
    int b = (int)(r / nkv);
    long dst = (((long)b * nkv + kvh) * T_max + t) * d + di;
    k_cache[dst] = K_src[idx];
    v_cache[dst] = V_src[idx];
}

// Multi-turn chunked KV-cache append: copies K_src, V_src (B, nkv, C, d) into per-seq slots
// [start_pos[b] .. start_pos[b] + chunk_len[b] - 1] of layer l (stride T_max).
__global__ void llm_kv_store_append_kernel(
        llm_t* __restrict__ k_cache, llm_t* __restrict__ v_cache,
        const llm_t* __restrict__ K_src, const llm_t* __restrict__ V_src,
        const int* __restrict__ start_pos, const int* __restrict__ chunk_len,
        int B, int nkv, int C, int T_max, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * nkv * C * d;
    if (idx >= total) return;
    int di = (int)(idx % d);
    long r = idx / d;
    int t = (int)(r % C);
    r /= C;
    int kvh = (int)(r % nkv);
    int b = (int)(r / nkv);
    int clen = chunk_len[b];
    if (t >= clen) return;
    int pos = start_pos[b] + t;
    if (pos < 0 || pos >= T_max) return;
    long dst = (((long)b * nkv + kvh) * T_max + pos) * d + di;
    k_cache[dst] = K_src[idx];
    v_cache[dst] = V_src[idx];
}

// Fused Ragged-Varlen QKV prep + direct KV-cache append: processes ONLY the `N_tot` real tokens!
// Applies bias + optional QK-Norm + partial/full split-half RoPE at `tok_pos[i]`, writes Q (N_tot, nh, d),
// optional attn_gate_out (N_tot, nh*d), and directly appends K/V into k_cache/v_cache[tok_slot[i], kvh, tok_pos[i], d].
__global__ void llm_qkv_prep_varlen_append_kernel(
        llm_t* __restrict__ Q_var,           // (N_tot, nh, d)
        llm_t* __restrict__ k_cache,         // (max_B, nkv, T_max, d)
        llm_t* __restrict__ v_cache,         // (max_B, nkv, T_max, d)
        const llm_t* __restrict__ qkv,       // (N_tot, qkv_dim)
        const llm_t* __restrict__ b_qkv,
        const llm_t* __restrict__ q_norm_w,
        const llm_t* __restrict__ k_norm_w,
        const float* __restrict__ rope_inv_freq,
        const int* __restrict__ tok_slot,    // (N_tot,) slot index in [0..max_B-1]
        const int* __restrict__ tok_pos,     // (N_tot,) position in [0..T_max-1]
        int N_tot, int nh, int nkv, int T_max, int d, float rms_eps,
        llm_t* __restrict__ attn_gate_out = nullptr, int rotary_dim = 0, int norm_add_one = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N_tot * nh) return;

    int h = warp_id % nh;
    int i = warp_id / nh;
    int slot = tok_slot[i];
    int pos = tok_pos[i];
    bool do_kv = (h < nkv) && (pos >= 0 && pos < T_max);

    int q_dim = nh * d;
    int q_stride = attn_gate_out ? (2 * d) : d;
    int q_proj_dim = nh * q_stride;
    int kv_dim = nkv * d;
    int qkv_dim = q_proj_dim + 2 * kv_dim;
    int rot_d = (rotary_dim > 0 && rotary_dim <= d) ? rotary_dim : d;
    int rot_half = rot_d >> 1;

    const llm_t* q_src = qkv + (long)i * qkv_dim + (long)h * q_stride;
    const llm_t* k_src = qkv + (long)i * qkv_dim + q_proj_dim + (long)h * d;
    const llm_t* v_src = k_src + kv_dim;
    const llm_t* bq = b_qkv ? (b_qkv + (long)h * q_stride) : nullptr;
    const llm_t* bk = b_qkv ? (b_qkv + q_proj_dim + (long)h * d) : nullptr;
    const llm_t* bv = b_qkv ? (b_qkv + q_proj_dim + kv_dim + (long)h * d) : nullptr;

    llm_t* q_dst = Q_var + ((long)i * nh + h) * d;
    llm_t* k_dst = do_kv ? (k_cache + (((long)slot * nkv + h) * T_max + pos) * d) : nullptr;
    llm_t* v_dst = do_kv ? (v_cache + (((long)slot * nkv + h) * T_max + pos) * d) : nullptr;

    if (attn_gate_out != nullptr) {
        llm_t* g_dst = attn_gate_out + (long)i * q_dim + (long)h * d;
        const llm_t* g_src = q_src + d;
        for (int j = lane; j < d; j += 32) {
            float gv = llm_to_f32(g_src[j]) + (bq ? llm_to_f32(bq[d + j]) : 0.0f);
            g_dst[j] = llm_from_f32(gv);
        }
    }

    float rq = 1.0f, rk = 1.0f;
    if (q_norm_w != nullptr) {
        float ss_q = 0.0f, ss_k = 0.0f;
        for (int j = lane; j < d; j += 32) {
            float qv = llm_to_f32(q_src[j]) + (bq ? llm_to_f32(bq[j]) : 0.0f);
            ss_q += qv * qv;
            if (do_kv) {
                float kv = llm_to_f32(k_src[j]) + (bk ? llm_to_f32(bk[j]) : 0.0f);
                ss_k += kv * kv;
            }
        }
        rq = rsqrtf(llm_warp_sum(ss_q) / (float)d + rms_eps);
        if (do_kv) rk = rsqrtf(llm_warp_sum(ss_k) / (float)d + rms_eps);
    }

    float pos_f = (float)pos;
    for (int p = lane; p < rot_half; p += 32) {
        float ang = pos_f * rope_inv_freq[p];
        float sn, cs;
        __sincosf(ang, &sn, &cs);

        float q0 = llm_to_f32(q_src[p]) + (bq ? llm_to_f32(bq[p]) : 0.0f);
        float q1 = llm_to_f32(q_src[p + rot_half]) + (bq ? llm_to_f32(bq[p + rot_half]) : 0.0f);
        if (q_norm_w != nullptr) {
            if (norm_add_one) {
                q0 = llm_to_f32(llm_from_f32((q0 * rq) * (1.0f + llm_to_f32(q_norm_w[p]))));
                q1 = llm_to_f32(llm_from_f32((q1 * rq) * (1.0f + llm_to_f32(q_norm_w[p + rot_half]))));
            } else {
                q0 = llm_to_f32(llm_from_f32(q0 * rq)) * llm_to_f32(q_norm_w[p]);
                q1 = llm_to_f32(llm_from_f32(q1 * rq)) * llm_to_f32(q_norm_w[p + rot_half]);
            }
        }
        q_dst[p]            = llm_from_f32(q0 * cs - q1 * sn);
        q_dst[p + rot_half] = llm_from_f32(q1 * cs + q0 * sn);

        if (do_kv) {
            float k0 = llm_to_f32(k_src[p]) + (bk ? llm_to_f32(bk[p]) : 0.0f);
            float k1 = llm_to_f32(k_src[p + rot_half]) + (bk ? llm_to_f32(bk[p + rot_half]) : 0.0f);
            if (k_norm_w != nullptr) {
                if (norm_add_one) {
                    k0 = llm_to_f32(llm_from_f32((k0 * rk) * (1.0f + llm_to_f32(k_norm_w[p]))));
                    k1 = llm_to_f32(llm_from_f32((k1 * rk) * (1.0f + llm_to_f32(k_norm_w[p + rot_half]))));
                } else {
                    k0 = llm_to_f32(llm_from_f32(k0 * rk)) * llm_to_f32(k_norm_w[p]);
                    k1 = llm_to_f32(llm_from_f32(k1 * rk)) * llm_to_f32(k_norm_w[p + rot_half]);
                }
            }
            k_dst[p]            = llm_from_f32(k0 * cs - k1 * sn);
            k_dst[p + rot_half] = llm_from_f32(k1 * cs + k0 * sn);
        }
    }
    for (int j = rot_d + lane; j < d; j += 32) {
        float qv = llm_to_f32(q_src[j]) + (bq ? llm_to_f32(bq[j]) : 0.0f);
        if (q_norm_w != nullptr) {
            qv = norm_add_one ? ((qv * rq) * (1.0f + llm_to_f32(q_norm_w[j])))
                              : (llm_to_f32(llm_from_f32(qv * rq)) * llm_to_f32(q_norm_w[j]));
        }
        q_dst[j] = llm_from_f32(qv);
        if (do_kv) {
            float kv = llm_to_f32(k_src[j]) + (bk ? llm_to_f32(bk[j]) : 0.0f);
            if (k_norm_w != nullptr) {
                kv = norm_add_one ? ((kv * rk) * (1.0f + llm_to_f32(k_norm_w[j])))
                                  : (llm_to_f32(llm_from_f32(kv * rk)) * llm_to_f32(k_norm_w[j]));
            }
            k_dst[j] = llm_from_f32(kv);
        }
    }
    if (do_kv) {
        for (int j = lane; j < d; j += 32) {
            v_dst[j] = llm_from_f32(llm_to_f32(v_src[j]) + (bv ? llm_to_f32(bv[j]) : 0.0f));
        }
    }
}

// Tiled Shared-Memory Ragged-Varlen Causal Attention against full KV cache [0..start_pos[b]+t]!
// Reads Q from ragged (N_tot, nh, d) via slot_off[b] and writes out_flat (N_tot, nh*d).
// Each block handles BQ=8 consecutive query tokens (256 threads) sharing BK=16 K/V tiles in smem!
template <int D_ELEMS>
__global__ void __launch_bounds__(256) llm_flash_prefill_append_varlen_kernel(
        llm_t* __restrict__ out_flat,        // (N_tot, nh * d)
        const llm_t* __restrict__ Q_var,     // (N_tot, nh, d)
        const llm_t* __restrict__ k_cache,   // (max_B, nkv, T_max, d) shifted by slot_offset
        const llm_t* __restrict__ v_cache,   // (max_B, nkv, T_max, d) shifted by slot_offset
        const int* __restrict__ start_pos,   // (B,)
        const int* __restrict__ slot_off,    // (B,) starting token index in [0..N_tot-1]
        const int* __restrict__ slot_len,    // (B,) real token count for slot b
        int B, int nh, int nkv, int max_cl, int T_max, int d) {
    constexpr int BQ = 8;
    constexpr int BK = 16;
    __shared__ llm_t s_K[BK][D_ELEMS * 32];
    __shared__ llm_t s_V[BK][D_ELEMS * 32];

    int num_qt = (max_cl + BQ - 1) / BQ;
    int blk = blockIdx.x;
    int qt = blk % num_qt;
    int bh = blk / num_qt;
    int b = bh / nh;
    int h = bh % nh;
    if (b >= B) return;

    int clen = slot_len[b];
    int t_base = qt * BQ;
    if (t_base >= clen) return; // block-uniform early exit

    int off_b = slot_off[b];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = t_base + warp;
    bool active_q = (t < clen); // warp-uniform!

    int sp = start_pos[b];
    int max_t_blk = t_base + BQ - 1;
    if (max_t_blk >= clen) max_t_blk = clen - 1;
    int max_pos = sp + max_t_blk;
    if (max_pos >= T_max) max_pos = T_max - 1;

    int my_pos = sp + t;
    if (my_pos >= T_max) my_pos = T_max - 1;

    int kvh = h / (nh / nkv);
    const llm_t* k_bh = k_cache + ((long)b * nkv + kvh) * T_max * d;
    const llm_t* v_bh = v_cache + ((long)b * nkv + kvh) * T_max * d;

    float q_reg[D_ELEMS];
    float acc[D_ELEMS];
    if (active_q) {
        const llm_t* q_ptr = Q_var + ((long)(off_b + t) * nh + h) * d;
        #pragma unroll
        for (int c = 0; c < D_ELEMS; c++) {
            int di = lane + c * 32;
            q_reg[c] = (di < d) ? llm_to_f32(q_ptr[di]) : 0.0f;
            acc[c] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int c = 0; c < D_ELEMS; c++) { q_reg[c] = 0.0f; acc[c] = 0.0f; }
    }

    float scale_log2 = rsqrtf((float)d) * LLM_LOG2E;
    float m = -1e30f;
    float l = 0.0f;

    for (int k0 = 0; k0 <= max_pos; k0 += BK) {
        int tile_len = max_pos - k0 + 1;
        if (tile_len > BK) tile_len = BK;

        #pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            int r = warp * 2 + rr;
            if (r < tile_len) {
                const llm_t* kp = k_bh + (long)(k0 + r) * d;
                const llm_t* vp = v_bh + (long)(k0 + r) * d;
                #pragma unroll
                for (int c = 0; c < D_ELEMS; c++) {
                    int di = lane + c * 32;
                    if (di < d) {
                        s_K[r][di] = kp[di];
                        s_V[r][di] = vp[di];
                    }
                }
            }
        }
        __syncthreads();

        if (active_q) {
            int my_k_end = my_pos - k0 + 1;
            if (my_k_end > tile_len) my_k_end = tile_len;
            for (int kk = 0; kk < my_k_end; kk++) {
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < D_ELEMS; c++) {
                    int di = lane + c * 32;
                    if (di < d) dot += q_reg[c] * llm_to_f32(s_K[kk][di]);
                }
                dot = llm_warp_sum(dot) * scale_log2;

                float m_new = fmaxf(m, dot);
                float alpha = (m <= -1e29f) ? 0.0f : exp2f(m - m_new);
                float p = exp2f(dot - m_new);
                l = l * alpha + p;
                #pragma unroll
                for (int c = 0; c < D_ELEMS; c++) {
                    int di = lane + c * 32;
                    float vv = (di < d) ? llm_to_f32(s_V[kk][di]) : 0.0f;
                    acc[c] = acc[c] * alpha + p * vv;
                }
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (active_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        llm_t* out_p = out_flat + (long)(off_b + t) * (nh * d) + (long)h * d;
        #pragma unroll
        for (int c = 0; c < D_ELEMS; c++) {
            int di = lane + c * 32;
            if (di < d) out_p[di] = llm_from_f32(acc[c] * inv_l);
        }
    }
}

// Gather last real token hidden state from ragged `src` (N_tot, H) into `dst` (B, H).
__global__ void llm_gather_varlen_ragged_last_kernel(llm_t* __restrict__ dst,
        const llm_t* __restrict__ src, const int* __restrict__ slot_off,
        const int* __restrict__ slot_len, int B, int H) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * H) return;
    int h = (int)(idx % H);
    int b = (int)(idx / H);
    int cl = slot_len[b];
    if (cl <= 0) return;
    int last_i = slot_off[b] + cl - 1;
    dst[idx] = src[(long)last_i * H + h];
}

// Broadcast shared-prefix KV cache [0..prefix_len-1] from `src_slot` to all slots in `dst_mask` (or single `dst_slot`),
// across all L layers and both K & V in a single high-bandwidth pass!
__global__ void llm_kv_broadcast_prefix_kernel(
        llm_t* __restrict__ kv_cache,
        int L, int max_B, int nkv, int max_T, int d,
        int src_slot, uint64_t dst_mask, int prefix_len) {
    long total_per_slot = (long)L * 2 * nkv * prefix_len * d;
#if !defined(LLM_PRECISION_FLOAT)
    if ((d & 7) == 0) {
        long total8 = total_per_slot >> 3;
        long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total8) return;
        int d8 = d >> 3;
        int di8 = (int)(idx % d8);
        long r = idx / d8;
        int t = (int)(r % prefix_len);
        r /= prefix_len;
        int kvh = (int)(r % nkv);
        long lkv = r / nkv; // 0 .. 2*L-1
        long layer_base = lkv * (long)max_B * nkv * max_T * d8;
        long inner = ((long)kvh * max_T + t) * d8 + di8;
        uint4* kv8 = (uint4*)kv_cache;
        uint4 val = kv8[layer_base + (long)src_slot * nkv * max_T * d8 + inner];
        uint64_t m = dst_mask;
        while (m) {
            int dst = __ffsll((long long)m) - 1;
            m &= (m - 1);
            kv8[layer_base + (long)dst * nkv * max_T * d8 + inner] = val;
        }
        return;
    }
#endif
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_per_slot) return;
    int di = (int)(idx % d);
    long r = idx / d;
    int t = (int)(r % prefix_len);
    r /= prefix_len;
    int kvh = (int)(r % nkv);
    long lkv = r / nkv;
    long layer_base = lkv * (long)max_B * nkv * max_T * d;
    long inner = ((long)kvh * max_T + t) * d + di;
    llm_t val = kv_cache[layer_base + (long)src_slot * nkv * max_T * d + inner];
    uint64_t m = dst_mask;
    while (m) {
        int dst = __ffsll((long long)m) - 1;
        m &= (m - 1);
        kv_cache[layer_base + (long)dst * nkv * max_T * d + inner] = val;
    }
}

__global__ void llm_broadcast_h_slot_kernel(
        llm_t* __restrict__ h_buf, int H, int src_slot, uint64_t dst_mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    llm_t val = h_buf[(long)src_slot * H + i];
    uint64_t m = dst_mask;
    while (m) {
        int dst = __ffsll((long long)m) - 1;
        m &= (m - 1);
        h_buf[(long)dst * H + i] = val;
    }
}

// Gather hidden state at per-batch index (chunk_len[b] - 1) from (B, C, H) -> (B, H).
__global__ void llm_gather_varlen_last_kernel(llm_t* __restrict__ dst,
        const llm_t* __restrict__ src, const int* __restrict__ chunk_len,
        int B, int C, int H) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * H) return;
    int h = (int)(idx % H);
    int b = (int)(idx / H);
    int cl = chunk_len[b];
    if (cl <= 0) return;
    dst[idx] = src[((long)b * C + (cl - 1)) * H + h];
}

// Advance per-sequence KV positions for all non-finished sequences in multi-turn decode
__global__ void llm_mt_decode_advance_kernel(int* __restrict__ pos_b,
        unsigned char* __restrict__ finished, DecodeStepState* st, int B, int max_T) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        st->step += 1;
        for (int b = 0; b < B; b++) {
            if (!finished[b]) {
                if (pos_b[b] + 1 < max_T) {
                    pos_b[b] += 1;
                } else {
                    pos_b[b] = max_T;
                    finished[b] = 1;
                    st->done_count += 1;
                }
            }
        }
    }
}

// Single-token decode QKV prep: bias + optional QK-Norm(gamma / 1+gamma) + partial/full RoPE at effective position
// `pos - prompt_starts[b]`, writing Q_cur (B, nh, d), optional attn_gate_out (B, nh*d), and appending K/V into cache.
// Supports per-batch dynamic position `pos_b_d[b]` for variable-length multi-turn rollouts!
__global__ void llm_decode_qkv_append_kernel(
        llm_t* __restrict__ Q_cur,
        llm_t* __restrict__ k_cache, llm_t* __restrict__ v_cache,
        const llm_t* __restrict__ qkv, const llm_t* __restrict__ b_qkv,
        const llm_t* __restrict__ q_norm_w, const llm_t* __restrict__ k_norm_w,
        const float* __restrict__ rope_inv_freq, const int* __restrict__ prompt_starts,
        int B, int nh, int nkv, int T_max, int d,
        float rms_eps, int pos_val, const int* pos_d = nullptr,
        const int* pos_b_d = nullptr, const unsigned char* finished = nullptr,
        llm_t* __restrict__ attn_gate_out = nullptr, int rotary_dim = 0, int norm_add_one = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= B * nh) return;

    int h = warp_id % nh;
    int b = warp_id / nh;
    if (finished && finished[b]) return;
    int pos = pos_b_d ? pos_b_d[b] : (pos_d ? pos_d[0] : pos_val);
    if (pos < 0 || pos >= T_max) return;
    bool do_kv = (h < nkv);

    int q_dim = nh * d;
    int q_stride = attn_gate_out ? (2 * d) : d;
    int q_proj_dim = nh * q_stride;
    int kv_dim = nkv * d;
    int qkv_dim = q_proj_dim + 2 * kv_dim;
    int rot_d = (rotary_dim > 0 && rotary_dim <= d) ? rotary_dim : d;
    int rot_half = rot_d >> 1;

    const llm_t* q_src = qkv + (long)b * qkv_dim + (long)h * q_stride;
    const llm_t* k_src = qkv + (long)b * qkv_dim + q_proj_dim + (long)h * d;
    const llm_t* v_src = k_src + kv_dim;
    const llm_t* bq = b_qkv ? (b_qkv + (long)h * q_stride) : nullptr;
    const llm_t* bk = b_qkv ? (b_qkv + q_proj_dim + (long)h * d) : nullptr;
    const llm_t* bv = b_qkv ? (b_qkv + q_proj_dim + kv_dim + (long)h * d) : nullptr;

    llm_t* q_dst = Q_cur + ((long)b * nh + h) * d;
    llm_t* k_dst = k_cache + (((long)b * nkv + h) * T_max + pos) * d;
    llm_t* v_dst = v_cache + (((long)b * nkv + h) * T_max + pos) * d;

    if (attn_gate_out != nullptr) {
        llm_t* g_dst = attn_gate_out + (long)b * q_dim + (long)h * d;
        const llm_t* g_src = q_src + d;
        for (int i = lane; i < d; i += 32) {
            float gv = llm_to_f32(g_src[i]) + (bq ? llm_to_f32(bq[d + i]) : 0.0f);
            g_dst[i] = llm_from_f32(gv);
        }
    }

    float rq = 1.0f, rk = 1.0f;
    if (q_norm_w != nullptr) {
        float ss_q = 0.0f, ss_k = 0.0f;
        for (int i = lane; i < d; i += 32) {
            float qv = llm_to_f32(q_src[i]) + (bq ? llm_to_f32(bq[i]) : 0.0f);
            ss_q += qv * qv;
            if (do_kv) {
                float kv = llm_to_f32(k_src[i]) + (bk ? llm_to_f32(bk[i]) : 0.0f);
                ss_k += kv * kv;
            }
        }
        rq = rsqrtf(llm_warp_sum(ss_q) / (float)d + rms_eps);
        if (do_kv) rk = rsqrtf(llm_warp_sum(ss_k) / (float)d + rms_eps);
    }

    int ps = prompt_starts ? prompt_starts[b] : 0;
    float pos_eff = (float)(pos > ps ? (pos - ps) : 0);
    for (int p = lane; p < rot_half; p += 32) {
        float ang = pos_eff * rope_inv_freq[p];
        float sn, cs;
        __sincosf(ang, &sn, &cs);

        float q0 = llm_to_f32(q_src[p]) + (bq ? llm_to_f32(bq[p]) : 0.0f);
        float q1 = llm_to_f32(q_src[p + rot_half]) + (bq ? llm_to_f32(bq[p + rot_half]) : 0.0f);
        if (q_norm_w != nullptr) {
            if (norm_add_one) {
                q0 = llm_to_f32(llm_from_f32((q0 * rq) * (1.0f + llm_to_f32(q_norm_w[p]))));
                q1 = llm_to_f32(llm_from_f32((q1 * rq) * (1.0f + llm_to_f32(q_norm_w[p + rot_half]))));
            } else {
                q0 = llm_to_f32(llm_from_f32(q0 * rq)) * llm_to_f32(q_norm_w[p]);
                q1 = llm_to_f32(llm_from_f32(q1 * rq)) * llm_to_f32(q_norm_w[p + rot_half]);
            }
        }
        q_dst[p]            = llm_from_f32(q0 * cs - q1 * sn);
        q_dst[p + rot_half] = llm_from_f32(q1 * cs + q0 * sn);

        if (do_kv) {
            float k0 = llm_to_f32(k_src[p]) + (bk ? llm_to_f32(bk[p]) : 0.0f);
            float k1 = llm_to_f32(k_src[p + rot_half]) + (bk ? llm_to_f32(bk[p + rot_half]) : 0.0f);
            if (k_norm_w != nullptr) {
                if (norm_add_one) {
                    k0 = llm_to_f32(llm_from_f32((k0 * rk) * (1.0f + llm_to_f32(k_norm_w[p]))));
                    k1 = llm_to_f32(llm_from_f32((k1 * rk) * (1.0f + llm_to_f32(k_norm_w[p + rot_half]))));
                } else {
                    k0 = llm_to_f32(llm_from_f32(k0 * rk)) * llm_to_f32(k_norm_w[p]);
                    k1 = llm_to_f32(llm_from_f32(k1 * rk)) * llm_to_f32(k_norm_w[p + rot_half]);
                }
            }
            k_dst[p]            = llm_from_f32(k0 * cs - k1 * sn);
            k_dst[p + rot_half] = llm_from_f32(k1 * cs + k0 * sn);
        }
    }
    for (int i = rot_d + lane; i < d; i += 32) {
        float qv = llm_to_f32(q_src[i]) + (bq ? llm_to_f32(bq[i]) : 0.0f);
        if (q_norm_w != nullptr) {
            qv = norm_add_one ? ((qv * rq) * (1.0f + llm_to_f32(q_norm_w[i])))
                              : (llm_to_f32(llm_from_f32(qv * rq)) * llm_to_f32(q_norm_w[i]));
        }
        q_dst[i] = llm_from_f32(qv);
        if (do_kv) {
            float kv = llm_to_f32(k_src[i]) + (bk ? llm_to_f32(bk[i]) : 0.0f);
            if (k_norm_w != nullptr) {
                kv = norm_add_one ? ((kv * rk) * (1.0f + llm_to_f32(k_norm_w[i])))
                                  : (llm_to_f32(llm_from_f32(kv * rk)) * llm_to_f32(k_norm_w[i]));
            }
            k_dst[i] = llm_from_f32(kv);
        }
    }
    if (do_kv) {
        for (int i = lane; i < d; i += 32) {
            v_dst[i] = llm_from_f32(llm_to_f32(v_src[i]) + (bv ? llm_to_f32(bv[i]) : 0.0f));
        }
    }
}

// 4-Warp Split-K FlashDecoding kernel (supports D_ELEMS = d/32 <= 8 -> d up to 256, any GQA group!).
// When S == 1 (1 block per (b, h)), all 4 warps stripe over [0..pos] in parallel and merge in smem directly to out!
// When S > 1 (Split-K across S blocks per (b, h) for small B / long context), writes partial (m, l, acc) for merge kernel.
template <int D_ELEMS>
__global__ void __launch_bounds__(128) llm_flash_decode_kernel(
        llm_t* __restrict__ out_flat,        // (B, q_dim) used when S == 1
        float* __restrict__ part_acc,        // (B, nh, S, d) used when S > 1
        float* __restrict__ part_ml,         // (B, nh, S, 2) used when S > 1
        const llm_t* __restrict__ Q_cur,     // (B, nh, d)
        const llm_t* __restrict__ k_cache,   // (B, nkv, T_max, d)
        const llm_t* __restrict__ v_cache,   // (B, nkv, T_max, d)
        const int* __restrict__ prompt_starts, // (B,) optional left-pad offset
        int B, int nh, int nkv, int T_max, int d, int pos_val, int S,
        const int* pos_d = nullptr, const int* pos_b_d = nullptr,
        const unsigned char* finished = nullptr) {
    constexpr int WARPS = 4;
    __shared__ float s_m[WARPS];
    __shared__ float s_l[WARPS];
    __shared__ float s_acc[WARPS][D_ELEMS * 32]; // supports d up to 256

    int split_id = blockIdx.x % S;
    int bh = blockIdx.x / S;
    int b = bh / nh;
    int h = bh % nh;
    int kvh = h / (nh / nkv);

    int pos = pos_b_d ? pos_b_d[b] : (pos_d ? pos_d[0] : pos_val);
    if ((finished && finished[b]) || pos < 0 || pos >= T_max) {
        if (S > 1 && threadIdx.x == 0) {
            part_ml[((long)bh * S + split_id) * 2 + 0] = -1e30f;
            part_ml[((long)bh * S + split_id) * 2 + 1] = 0.0f;
        }
        return;
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const llm_t* q_ptr = Q_cur + (long)bh * d;
    const llm_t* k_bh = k_cache + ((long)b * nkv + kvh) * T_max * d;
    const llm_t* v_bh = v_cache + ((long)b * nkv + kvh) * T_max * d;

    float q_reg[D_ELEMS];
    float acc[D_ELEMS];
    #pragma unroll
    for (int c = 0; c < D_ELEMS; c++) {
        int di = lane + c * 32;
        q_reg[c] = (di < d) ? llm_to_f32(q_ptr[di]) : 0.0f;
        acc[c] = 0.0f;
    }

    int k_min = prompt_starts ? prompt_starts[b] : 0;
    if (k_min > pos) k_min = pos;
    int total_k = (pos + 1) - k_min;
    int chunk = (total_k + S - 1) / S;
    int k_beg = k_min + split_id * chunk;
    int k_end = min(pos + 1, k_beg + chunk);

    float scale_log2 = rsqrtf((float)d) * LLM_LOG2E;
    float m = -1e30f;
    float l = 0.0f;

    for (int k = k_beg + warp; k < k_end; k += WARPS) {
        const llm_t* kp = k_bh + (long)k * d;
        const llm_t* vp = v_bh + (long)k * d;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < D_ELEMS; c++) {
            int di = lane + c * 32;
            if (di < d) dot += q_reg[c] * llm_to_f32(kp[di]);
        }
        dot = llm_warp_sum(dot) * scale_log2;

        float m_new = fmaxf(m, dot);
        float alpha = (m <= -1e29f) ? 0.0f : exp2f(m - m_new);
        float p = exp2f(dot - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int c = 0; c < D_ELEMS; c++) {
            int di = lane + c * 32;
            float vv = (di < d) ? llm_to_f32(vp[di]) : 0.0f;
            acc[c] = acc[c] * alpha + p * vv;
        }
        m = m_new;
    }

    // Intra-block merge across the 4 warps
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (int c = 0; c < D_ELEMS; c++) {
        int di = lane + c * 32;
        if (di < d) s_acc[warp][di] = acc[c];
    }
    __syncthreads();

    if (warp == 0) {
        float m_blk = -1e30f;
        #pragma unroll
        for (int w = 0; w < WARPS; w++) m_blk = fmaxf(m_blk, s_m[w]);

        float l_blk = 0.0f;
        float w_scale[WARPS];
        #pragma unroll
        for (int w = 0; w < WARPS; w++) {
            w_scale[w] = (s_m[w] <= -1e29f) ? 0.0f : exp2f(s_m[w] - m_blk);
            l_blk += s_l[w] * w_scale[w];
        }

        if (S == 1) {
            float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
            llm_t* out_p = out_flat + (long)b * (nh * d) + (long)h * d;
            #pragma unroll
            for (int c = 0; c < D_ELEMS; c++) {
                int di = lane + c * 32;
                if (di < d) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < WARPS; w++) v += s_acc[w][di] * w_scale[w];
                    out_p[di] = llm_from_f32(v * inv_l);
                }
            }
        } else {
            if (lane == 0) {
                part_ml[((long)bh * S + split_id) * 2 + 0] = m_blk;
                part_ml[((long)bh * S + split_id) * 2 + 1] = l_blk;
            }
            float* dst_p = part_acc + ((long)bh * S + split_id) * d;
            #pragma unroll
            for (int c = 0; c < D_ELEMS; c++) {
                int di = lane + c * 32;
                if (di < d) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < WARPS; w++) v += s_acc[w][di] * w_scale[w];
                    dst_p[di] = v;
                }
            }
        }
    }
}

__global__ void llm_flash_decode_merge_kernel(
        llm_t* __restrict__ out_flat,
        const float* __restrict__ part_acc,
        const float* __restrict__ part_ml,
        int B, int nh, int d, int S) {
    int bh = blockIdx.x;
    if (bh >= B * nh) return;
    int b = bh / nh;
    int h = bh % nh;
    int tid = threadIdx.x;
    if (tid >= d) return;

    float m_max = -1e30f;
    for (int s = 0; s < S; s++) {
        m_max = fmaxf(m_max, part_ml[((long)bh * S + s) * 2 + 0]);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < S; s++) {
        float ms = part_ml[((long)bh * S + s) * 2 + 0];
        float ls = part_ml[((long)bh * S + s) * 2 + 1];
        if (ms > -1e29f) {
            float sc = exp2f(ms - m_max);
            l_sum += ls * sc;
            acc += part_acc[((long)bh * S + s) * d + tid] * sc;
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_flat[(long)b * (nh * d) + (long)h * d + tid] = llm_from_f32(acc * inv_l);
}

// Gather last token hidden state of each batch item: src (B, P, H) -> dst (B, H) at index P-1.
__global__ void llm_gather_last_tok_kernel(llm_t* __restrict__ dst,
        const llm_t* __restrict__ src, int B, int P, int H) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * H) return;
    int h = (int)(idx % H);
    int b = (int)(idx / H);
    dst[idx] = src[((long)b * P + (P - 1)) * H + h];
}

// Sampling kernel:
// - temperature <= 0: exact greedy argmax
// - temperature > 0, top_k <= 0, top_p >= 1: 1-pass Gumbel-Max over full vocab V
// - temperature > 0, (top_k > 0 || top_p < 1): 256-bin logit histogram + exact rank-sorted Top-k / Top-p CDF!
// Supports device-side step/seed/finished/done_count for zero-overhead CUDA-Graphed decoding!
__global__ void llm_sample_logits_kernel(
        int* __restrict__ cur_tok,
        int* __restrict__ out_tokens,
        float* __restrict__ out_logprob,
        unsigned char* __restrict__ finished,
        int* __restrict__ done_count_d,
        const llm_t* __restrict__ logits, int B, int V,
        float temperature, int top_k, float top_p,
        uint64_t seed_val, const uint64_t* seed_d,
        int step_val, const int* step_d,
        int max_new, int eos_token_id,
        const uint64_t* slot_seeds_d = nullptr) {
    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    __shared__ float s_sum[32];
    __shared__ int s_hist[256];
    __shared__ float s_phist[256];
    __shared__ float s_cand_v[512];
    __shared__ int s_cand_i[512];
    __shared__ float s_sort_v[512];
    __shared__ int s_sort_i[512];
    __shared__ int s_cand_n;

    int b = blockIdx.x;
    if (b >= B) return;
    int step = step_d ? step_d[0] : step_val;
    uint64_t seed = slot_seeds_d ? slot_seeds_d[b] : (seed_d ? seed_d[0] : seed_val);
    uint32_t rng_b = slot_seeds_d ? 0u : (uint32_t)b;

    if (finished && finished[b]) {
        if (threadIdx.x == 0) {
            cur_tok[b] = eos_token_id;
            if (out_tokens) out_tokens[b * max_new + step] = eos_token_id;
            if (out_logprob) out_logprob[out_tokens ? (b * max_new + step) : b] = 0.0f;
        }
        return;
    }

    const llm_t* row = logits + (long)b * V;

    // 1. Exact max logit (and greedy argmax)
    float max_l = -1e30f;
    int argmax_l = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float lv = llm_to_f32(row[v]);
        if (lv > max_l) { max_l = lv; argmax_l = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, max_l, off);
        int oi = __shfl_xor_sync(0xffffffff, argmax_l, off);
        if (ov > max_l || (ov == max_l && oi < argmax_l)) { max_l = ov; argmax_l = oi; }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    if (lane == 0) { s_val[warp] = max_l; s_idx[warp] = argmax_l; }
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < nwarps) ? s_val[lane] : -1e30f;
        int mi = (lane < nwarps) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, mv, off);
            int oi = __shfl_xor_sync(0xffffffff, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_val[0] = mv; s_idx[0] = mi; }
    }
    __syncthreads();
    float global_max = s_val[0];
    int chosen = s_idx[0];

    // 2. Sampling when temperature > 0
    if (temperature > 0.0f) {
        float inv_T = 1.0f / temperature;
        bool do_filter = (top_k > 0 && top_k < V) || (top_p > 0.0f && top_p < 1.0f);

        if (!do_filter) {
            // Exact 1-pass categorical sampling via Gumbel-Max
            float best_g = -1e30f;
            int best_v = 0;
            curandStatePhilox4_32_10_t rng;
            uint64_t rng_seq = ((uint64_t)rng_b << 32) | ((uint64_t)(uint32_t)step << 12) | (uint64_t)threadIdx.x;
            curand_init(seed, rng_seq, 0, &rng);
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                float u = curand_uniform(&rng);
                u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
                float gumbel = -logf(-logf(u));
                float score = llm_to_f32(row[v]) * inv_T + gumbel;
                if (score > best_g) { best_g = score; best_v = v; }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, best_g, off);
                int oi = __shfl_xor_sync(0xffffffff, best_v, off);
                if (ov > best_g || (ov == best_g && oi < best_v)) { best_g = ov; best_v = oi; }
            }
            if (lane == 0) { s_val[warp] = best_g; s_idx[warp] = best_v; }
            __syncthreads();
            if (warp == 0) {
                float mv = (lane < nwarps) ? s_val[lane] : -1e30f;
                int mi = (lane < nwarps) ? s_idx[lane] : 0;
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffff, mv, off);
                    int oi = __shfl_xor_sync(0xffffffff, mi, off);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                }
                if (lane == 0) s_idx[0] = mi;
            }
            __syncthreads();
            chosen = s_idx[0];
        } else {
            // Exact Top-k / Top-p via 256-bin logit-delta histogram + rank-sorted smem candidate pool!
            float max_s = global_max * inv_T;
            s_hist[threadIdx.x] = 0;
            s_phist[threadIdx.x] = 0.0f;
            __syncthreads();

            float sum_e_loc = 0.0f;
            int cnt255_loc = 0;
            float sum255_loc = 0.0f;
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                float z = llm_to_f32(row[v]) * inv_T;
                float e = __expf(z - max_s);
                sum_e_loc += e;
                int bin = (int)((max_s - z) * 16.0f);
                if (bin < 0) bin = 0;
                if (bin < 255) {
                    atomicAdd(&s_hist[bin], 1);
                    atomicAdd(&s_phist[bin], e);
                } else {
                    cnt255_loc += 1;
                    sum255_loc += e;
                }
            }
            float sum_e_all = llm_block_sum(sum_e_loc, s_sum);
            float sum255_all = llm_block_sum(sum255_loc, s_val);
            float cnt255_all = llm_block_sum((float)cnt255_loc, s_sum);
            if (threadIdx.x == 0) {
                s_hist[255] = (int)cnt255_all;
                s_phist[255] = sum255_all;
                s_val[0] = sum_e_all;
                int c_bin = 255, cum_cnt = 0;
                float cum_e = 0.0f;
                float p_target = (top_p > 0.0f && top_p < 1.0f) ? (top_p * sum_e_all) : 1e30f;
                int k_target = (top_k > 0 && top_k < V) ? top_k : V;
                bool has_k = (top_k > 0 && top_k < V);
                for (int bi = 0; bi < 256; bi++) {
                    cum_cnt += s_hist[bi];
                    cum_e += s_phist[bi];
                    c_bin = bi;
                    if (has_k ? (cum_cnt >= k_target) : (cum_e >= p_target)) break;
                }
                s_idx[0] = c_bin;
                s_idx[1] = cum_cnt;
                s_cand_n = 0;
            }
            __syncthreads();
            int c_bin = s_idx[0];
            int cum_cnt = s_idx[1];

            if (cum_cnt > 0 && cum_cnt <= 512) {
                for (int v = threadIdx.x; v < V; v += blockDim.x) {
                    float z = llm_to_f32(row[v]) * inv_T;
                    int bin = (int)((max_s - z) * 16.0f);
                    if (bin < 0) bin = 0;
                    else if (bin > 255) bin = 255;
                    if (bin <= c_bin) {
                        int slot = atomicAdd(&s_cand_n, 1);
                        if (slot < 512) {
                            s_cand_v[slot] = z;
                            s_cand_i[slot] = v;
                        }
                    }
                }
                __syncthreads();
                int M = s_cand_n < 512 ? s_cand_n : 512;

                // Exact deterministic parallel rank-sort descending by (val, -idx)
                for (int j = threadIdx.x; j < M; j += blockDim.x) {
                    float vj = s_cand_v[j];
                    int ij = s_cand_i[j];
                    int rank = 0;
                    for (int t = 0; t < M; t++) {
                        float vt = s_cand_v[t];
                        if (vt > vj || (vt == vj && s_cand_i[t] < ij)) rank++;
                    }
                    s_sort_v[rank] = vj;
                    s_sort_i[rank] = ij;
                }
                __syncthreads();

                if (threadIdx.x == 0) {
                    int keep = M;
                    if (top_k > 0 && top_k < keep) keep = top_k;
                    if (keep < 1) keep = 1;
                    float keep_sum = 0.0f;
                    for (int i = 0; i < keep; i++) keep_sum += __expf(s_sort_v[i] - max_s);
                    if (top_p > 0.0f && top_p < 1.0f) {
                        float denom = (top_k > 0 && top_k < V) ? keep_sum : s_val[0];
                        float p_cut = top_p * denom;
                        float acc = 0.0f;
                        int p_keep = keep;
                        for (int i = 0; i < keep; i++) {
                            acc += __expf(s_sort_v[i] - max_s);
                            if (acc >= p_cut) { p_keep = i + 1; break; }
                        }
                        keep = p_keep;
                        keep_sum = acc;
                    }
                    curandStatePhilox4_32_10_t rng;
                    uint64_t rng_seq = ((uint64_t)rng_b << 32) | ((uint64_t)(uint32_t)step << 12);
                    curand_init(seed, rng_seq, 0, &rng);
                    float u = curand_uniform(&rng);
                    float target = u * keep_sum;
                    float acc = 0.0f;
                    int pick = s_sort_i[keep - 1];
                    for (int i = 0; i < keep; i++) {
                        acc += __expf(s_sort_v[i] - max_s);
                        if (acc >= target) { pick = s_sort_i[i]; break; }
                    }
                    s_idx[0] = pick;
                }
                __syncthreads();
                chosen = s_idx[0];
            } else {
                // Fallback for wide flat distributions (>512 candidates in cutoff bin): thresholded Gumbel-Max
                float thresh = max_s - (float)(c_bin + 1) * 0.0625f;
                float best_g = -1e30f;
                int best_v = chosen;
                curandStatePhilox4_32_10_t rng;
                uint64_t rng_seq = ((uint64_t)rng_b << 32) | ((uint64_t)(uint32_t)step << 12) | (uint64_t)threadIdx.x;
                curand_init(seed, rng_seq, 0, &rng);
                for (int v = threadIdx.x; v < V; v += blockDim.x) {
                    float z = llm_to_f32(row[v]) * inv_T;
                    if (z >= thresh) {
                        float u = curand_uniform(&rng);
                        u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
                        float score = z - logf(-logf(u));
                        if (score > best_g) { best_g = score; best_v = v; }
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffff, best_g, off);
                    int oi = __shfl_xor_sync(0xffffffff, best_v, off);
                    if (ov > best_g || (ov == best_g && oi < best_v)) { best_g = ov; best_v = oi; }
                }
                if (lane == 0) { s_val[warp] = best_g; s_idx[warp] = best_v; }
                __syncthreads();
                if (warp == 0) {
                    float mv = (lane < nwarps) ? s_val[lane] : -1e30f;
                    int mi = (lane < nwarps) ? s_idx[lane] : chosen;
                    for (int off = 16; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0xffffffff, mv, off);
                        int oi = __shfl_xor_sync(0xffffffff, mi, off);
                        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                    }
                    if (lane == 0) s_idx[0] = mi;
                }
                __syncthreads();
                chosen = s_idx[0];
            }
        }
    }

    // 3. Exact log_prob of chosen token (if requested)
    if (out_logprob) {
        float inv_T = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        float m_scaled = global_max * inv_T;
        float sum_e = 0.0f;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            sum_e += __expf(llm_to_f32(row[v]) * inv_T - m_scaled);
        }
        sum_e = llm_block_sum(sum_e, s_sum);
        if (threadIdx.x == 0) {
            out_logprob[out_tokens ? (b * max_new + step) : b] = llm_to_f32(row[chosen]) * inv_T - (m_scaled + logf(sum_e));
        }
    }
    if (threadIdx.x == 0) {
        cur_tok[b] = chosen;
        if (out_tokens) out_tokens[b * max_new + step] = chosen;
        if (finished && eos_token_id >= 0 && chosen == eos_token_id) {
            finished[b] = 1;
            if (done_count_d) atomicAdd(done_count_d, 1);
        }
    }
}

struct LLMGenerator {
    LLMModel* m = nullptr;
    int max_B = 0;
    int max_T = 0;
    int max_splits = 8;
    int num_full_layers = 0;
    int num_lin_layers = 0;
    std::vector<int> layer_full_idx;
    std::vector<int> layer_lin_idx;

    LLMAllocator alloc;
    llm_t* kv_cache = nullptr;      // (num_full_layers, 2, max_B, nkv, max_T, d)
    llm_gdn_state_t* gdn_S_cache = nullptr; // (num_lin_layers, max_B, nv, dk, dv) FP16 (BF16) or FP32
    llm_t* gdn_conv_cache = nullptr;// (num_lin_layers, max_B, conv_dim, 3) causal conv1d state!
    llm_t* x_cur = nullptr;         // (max_B, H)
    llm_t* x_nxt = nullptr;         // (max_B, H)
    llm_t* u1 = nullptr;            // (max_B, H)
    llm_t* qkv = nullptr;           // (max_B, qkv_dim)
    llm_t* Q_cur = nullptr;         // (max_B, nh, d)
    llm_t* attn_gate = nullptr;     // (max_B, q_dim) optional (Qwen3.5)
    llm_t* o_flat = nullptr;        // (max_B, q_dim)
    // Decode GDN scratch (fused [qkv, z, ba] = in_all_dim!)
    llm_t* gdn_in_all = nullptr;    // (max_B, in_all_dim)
    llm_t* gdn_conv_out = nullptr;  // (max_B, conv_dim)
    llm_t* gdn_o = nullptr;         // (max_B, val_dim)
    llm_t* x_mid = nullptr;         // (max_B, H)
    llm_t* u2 = nullptr;            // (max_B, H)
    llm_t* ffn_pre = nullptr;       // (max_B, 2*F)
    llm_t* ffn_act = nullptr;       // (max_B, F)
    llm_t* tmp_h = nullptr;         // (max_B, H)
    llm_t* h_last = nullptr;        // (max_B, H)
    llm_t* logits = nullptr;        // (max_B, V)
    float* part_acc = nullptr;      // (max_B, nh, max_splits, d)
    float* part_ml = nullptr;       // (max_B, nh, max_splits, 2)
    // Prefill scratch (reused per layer -> tiny VRAM!)
    llm_t* pf_x = nullptr;          // (max_B * pf_max_T, H)
    llm_t* pf_u = nullptr;          // (max_B * pf_max_T, H)
    llm_t* pf_qkv = nullptr;        // (max_B * pf_max_T, qkv_dim)
    llm_t* pf_Q = nullptr;          // (max_B, nh, pf_max_T, d)
    llm_t* pf_K = nullptr;          // (max_B, nkv, pf_max_T, d)
    llm_t* pf_V = nullptr;          // (max_B, nkv, pf_max_T, d)
    llm_t* pf_attn_gate = nullptr;  // (max_B * pf_max_T, q_dim) optional
    float* pf_lse = nullptr;        // (max_B, nh, pf_max_T)
    llm_t* pf_P = nullptr;          // (max_B, nh, pf_max_T, pf_max_T) only if !use_flash
    llm_t* pf_tmp_o = nullptr;      // (max_B, nh, pf_max_T, d) only if !use_flash
    llm_t* pf_o = nullptr;          // (max_B * pf_max_T, q_dim)
    // Prefill GDN scratch (fused [qkv, z, ba] = in_all_dim + B=1 chunkwise TC scratch!)
    llm_t* pf_gdn_in_all = nullptr;   // (max_B * pf_max_T, in_all_dim)
    llm_t* pf_gdn_conv_out = nullptr; // (max_B * pf_max_T, conv_dim)
    llm_t* pf_gdn_o = nullptr;        // (max_B * pf_max_T, val_dim)
    int*   d_tail_span = nullptr;     // (2,) {off, len} for chunkwise prefill tail rem < 64
    LLMGDNChunkScratch pf_gdn_sc;
    llm_t* pf_xmid = nullptr;       // (max_B * pf_max_T, H)
    llm_t* pf_fpre = nullptr;       // (max_B * pf_max_T, 2*F)
    llm_t* pf_fact = nullptr;       // (max_B * pf_max_T, F)
    llm_t* pf_tmph = nullptr;       // (max_B * pf_max_T, H)
    llm_t* pf_lora_tmp = nullptr;   // (max_B * pf_max_T, 3*r)
    int*   pf_doc_ids = nullptr;    // (max_B * pf_max_T,)
    int*   pf_pos_ids = nullptr;    // (max_B * pf_max_T,)
    // Persistent device buffers for zero-malloc, CUDA-graphed batched generation
    int*   d_prompt = nullptr;       // (max_B * pf_max_T,)
    int*   d_cur = nullptr;          // (max_B,)
    int*   d_pstarts = nullptr;      // (max_B,)
    int*   d_pos_b = nullptr;        // (max_B,) per-seq KV position for multi-turn rollouts
    int*   d_chunk_len = nullptr;    // (max_B,) per-seq append chunk length for multi-turn prefill
    int*   d_slot_off = nullptr;     // (max_B,) per-seq token offset in ragged varlen prefill
    int*   pf_tok_slot = nullptr;    // (max_B * pf_max_T,) per-token slot index in ragged varlen prefill
    int*   d_out_tokens = nullptr;   // (max_B * max_T,)
    float* d_out_lp = nullptr;       // (max_B * max_T,)
    unsigned char* d_finished = nullptr; // (max_B,)
    DecodeStepState* d_state = nullptr;
    uint64_t* d_slot_seeds = nullptr;    // (max_B,) optional per-slot seeds for continuous batching

    cudaStream_t gen_stream = nullptr;
    cudaGraphExec_t decode_graph = nullptr;
    cudaGraphExec_t mt_decode_graph = nullptr;
    bool use_decode_graph = true;
    int g_B = -1, g_max_new = -1, g_top_k = -1, g_eos = -2;
    float g_temp = -1.0f, g_top_p = -1.0f;
    bool g_has_pstarts = false, g_has_lp = false, g_do_lora = false;
    int mt_g_B = -1, mt_g_max_turn = -1, mt_g_top_k = -1, mt_g_eos = -2;
    float mt_g_temp = -1.0f, mt_g_top_p = -1.0f;
    bool mt_g_do_lora = false, mt_g_has_slot_seeds = false;
    int pf_max_T = 0;

    bool use_flash = false;

    void init(LLMModel* model, int B_max, int T_max, int prefill_max_T = 0, bool enable_decode_graph = true) {
        m = model;
        max_B = B_max;
        max_T = T_max;
        max_splits = (m->be->sm_count >= 64) ? 16 : 8; // 16 splits keeps 142-SM L40S/H100 saturated at small B!
        int pf_T = (prefill_max_T > 0) ? prefill_max_T : T_max;
        pf_max_T = pf_T;
        use_decode_graph = enable_decode_graph;
        const auto& c = m->cfg;
        LLM_CHECK(c.head_dim <= 256, "LLMGenerator FlashDecoding supports head_dim <= 256");
        int L = c.num_layers, H = c.hidden_size, V = c.vocab_size;
        int nh = c.num_heads, nkv = c.num_kv_heads, d = c.head_dim;
        int q_dim = c.q_dim(), qkv_dim = c.qkv_dim(), F = c.intermediate_size;
        int conv_dim = c.lin_conv_dim(), val_dim = c.lin_val_dim(), in_all_dim = c.lin_in_all_dim();
        int nv = c.lin_num_v_heads, dk = c.lin_head_k_dim, dv = c.lin_head_v_dim;
        use_flash = m->be->use_ampere_fa && LLM_USE_BF16 && (d == 64 || d == 128 || d == 256);

        layer_full_idx.assign((size_t)L, -1);
        layer_lin_idx.assign((size_t)L, -1);
        num_full_layers = 0;
        num_lin_layers = 0;
        for (int l = 0; l < L; l++) {
            if (c.is_linear_layer(l)) layer_lin_idx[l] = num_lin_layers++;
            else                      layer_full_idx[l] = num_full_layers++;
        }

        size_t N_pf = (size_t)max_B * pf_T;
        if (num_full_layers > 0) {
            alloc.reg(&kv_cache, (size_t)num_full_layers * 2 * max_B * nkv * max_T * d);
        }
        if (num_lin_layers > 0) {
            alloc.reg(&gdn_S_cache, (size_t)num_lin_layers * max_B * nv * dk * dv);
            alloc.reg(&gdn_conv_cache, (size_t)num_lin_layers * max_B * conv_dim * 3);
            alloc.reg(&gdn_in_all, (size_t)max_B * in_all_dim);
            alloc.reg(&gdn_conv_out, (size_t)max_B * conv_dim);
            alloc.reg(&gdn_o, (size_t)max_B * val_dim);
            alloc.reg(&pf_gdn_in_all, N_pf * in_all_dim);
            alloc.reg(&pf_gdn_conv_out, N_pf * conv_dim);
            alloc.reg(&pf_gdn_o, N_pf * val_dim);
            alloc.reg(&d_tail_span, 2);
            pf_gdn_sc.init(1, pf_T, nv, dk, dv, false);
        }
        alloc.reg(&x_cur, (size_t)max_B * H);
        alloc.reg(&x_nxt, (size_t)max_B * H);
        alloc.reg(&u1, (size_t)max_B * H);
        if (num_full_layers > 0) {
            alloc.reg(&qkv, (size_t)max_B * qkv_dim);
            alloc.reg(&Q_cur, (size_t)max_B * nh * d);
            alloc.reg(&o_flat, (size_t)max_B * q_dim);
            alloc.reg(&part_acc, (size_t)max_B * nh * max_splits * d);
            alloc.reg(&part_ml, (size_t)max_B * nh * max_splits * 2);
            if (c.has_attn_gate) {
                alloc.reg(&attn_gate, (size_t)max_B * q_dim);
                alloc.reg(&pf_attn_gate, N_pf * q_dim);
            }
            alloc.reg(&pf_qkv, N_pf * qkv_dim);
            alloc.reg(&pf_Q, (size_t)max_B * nh * pf_T * d);
            alloc.reg(&pf_K, (size_t)max_B * nkv * pf_T * d);
            alloc.reg(&pf_V, (size_t)max_B * nkv * pf_T * d);
            if (use_flash) {
                alloc.reg(&pf_lse, (size_t)max_B * nh * pf_T);
            } else {
                alloc.reg(&pf_P, (size_t)max_B * nh * pf_T * pf_T);
                alloc.reg(&pf_tmp_o, (size_t)max_B * nh * pf_T * d);
            }
            alloc.reg(&pf_o, N_pf * q_dim);
        }
        alloc.reg(&x_mid, (size_t)max_B * H);
        alloc.reg(&u2, (size_t)max_B * H);
        alloc.reg(&ffn_pre, (size_t)max_B * 2 * F);
        alloc.reg(&ffn_act, (size_t)max_B * F);
        alloc.reg(&tmp_h, (size_t)max_B * H);
        alloc.reg(&h_last, (size_t)max_B * H);
        alloc.reg(&logits, (size_t)max_B * V);

        alloc.reg(&pf_x, N_pf * H);
        alloc.reg(&pf_u, N_pf * H);
        alloc.reg(&pf_xmid, N_pf * H);
        alloc.reg(&pf_fpre, N_pf * 2 * F);
        alloc.reg(&pf_fact, N_pf * F);
        alloc.reg(&pf_tmph, N_pf * H);
        alloc.reg(&pf_doc_ids, N_pf);
        alloc.reg(&pf_pos_ids, N_pf);
        if (m->lora_cfg.enabled()) {
            alloc.reg(&pf_lora_tmp, N_pf * 3 * m->lora_cfg.rank);
        }
        alloc.reg(&d_prompt, N_pf);
        alloc.reg(&d_cur, (size_t)max_B);
        alloc.reg(&d_pstarts, (size_t)max_B);
        alloc.reg(&d_pos_b, (size_t)max_B);
        alloc.reg(&d_chunk_len, (size_t)max_B);
        alloc.reg(&d_slot_off, (size_t)max_B);
        alloc.reg(&pf_tok_slot, N_pf);
        alloc.reg(&d_out_tokens, (size_t)max_B * max_T);
        alloc.reg(&d_out_lp, (size_t)max_B * max_T);
        alloc.reg(&d_finished, (size_t)max_B);
        alloc.reg(&d_state, 1);
        alloc.reg(&d_slot_seeds, (size_t)max_B);
        alloc.allocate(true);
        LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&gen_stream, cudaStreamNonBlocking));
    }

    void zero_gdn_slots(uint64_t slot_mask, cudaStream_t stream) {
        if (num_lin_layers == 0 || slot_mask == 0) return;
        const auto& c = m->cfg;
        size_t s_per_slot = (size_t)c.lin_num_v_heads * c.lin_head_k_dim * c.lin_head_v_dim;
        size_t c_per_slot = (size_t)c.lin_conv_dim() * 3;
        size_t total_s = (size_t)num_lin_layers * s_per_slot;
        size_t total_c = (size_t)num_lin_layers * c_per_slot;
        size_t max_n = (total_s > total_c) ? total_s : total_c;
        llm_gdn_zero_slots_kernel<<<llm_grid((long)max_n), LLM_BLOCK_SIZE, 0, stream>>>(
            gdn_S_cache, gdn_conv_cache, num_lin_layers, max_B, slot_mask, s_per_slot, c_per_slot);
    }

    void zero_all_gdn_state(cudaStream_t stream) {
        if (num_lin_layers == 0) return;
        const auto& c = m->cfg;
        size_t s_tot = (size_t)num_lin_layers * max_B * c.lin_num_v_heads * c.lin_head_k_dim * c.lin_head_v_dim;
        size_t c_tot = (size_t)num_lin_layers * max_B * c.lin_conv_dim() * 3;
        LLM_CUDA_CHECK(cudaMemsetAsync(gdn_S_cache, 0, s_tot * sizeof(llm_gdn_state_t), stream));
        LLM_CUDA_CHECK(cudaMemsetAsync(gdn_conv_cache, 0, c_tot * sizeof(llm_t), stream));
    }

    void lora_fwd_gen(const llm_t* X, const llm_t* A, const llm_t* B_w, llm_t* Y,
            int M, int Out, int In, int ld_Y, int col_off, cudaStream_t stream) {
        if (!A || !B_w || m->bypass_lora) return;
        int r = m->lora_cfg.rank;
        float sc = m->lora_cfg.scale();
        m->be->gemm_ex(false, true, M, r, In, X, In, A, In, pf_lora_tmp, r, stream, 1.0f, 0.0f);
        m->be->gemm_ex(false, true, M, Out, r, pf_lora_tmp, r, B_w, r, Y + col_off, ld_Y, stream, sc, 1.0f);
    }

    // Parallel prompt prefill: tokens_d (B, P_len) -> fills kv_cache[.., 0..P_len-1] & gdn state and computes logits (B, V) at P_len-1.
    // Supports left-padded variable-length prompts via optional prompt_starts_d (B,).
    void prefill(const int* tokens_d, int B, int P_len, cudaStream_t stream,
            const int* prompt_starts_d = nullptr) {
        const auto& c = m->cfg;
        int L = c.num_layers, H = c.hidden_size, V = c.vocab_size;
        int nh = c.num_heads, nkv = c.num_kv_heads, d = c.head_dim;
        int q_dim = c.q_dim(), q_proj_dim = c.q_proj_dim(), kv_dim = c.kv_dim(), qkv_dim = c.qkv_dim();
        int F = c.intermediate_size, group = c.group_size();
        int nk = c.lin_num_k_heads, nv = c.lin_num_v_heads, dk = c.lin_head_k_dim, dv = c.lin_head_v_dim;
        int conv_dim = c.lin_conv_dim(), val_dim = c.lin_val_dim(), in_all_dim = c.lin_in_all_dim();
        int N = B * P_len;
        float scale = 1.0f / sqrtf((float)d);
        size_t kv_layer_stride = (size_t)max_B * nkv * max_T * d;
        size_t gdn_S_layer_stride = (size_t)max_B * nv * dk * dv;
        size_t gdn_c_layer_stride = (size_t)max_B * conv_dim * 3;
        bool do_lora = m->lora_cfg.enabled() && !m->bypass_lora;

        const int* doc_ptr = nullptr;
        const int* pos_ptr = nullptr;
        if (prompt_starts_d != nullptr) {
            llm_build_leftpad_masks_kernel<<<llm_grid(N), LLM_BLOCK_SIZE, 0, stream>>>(
                pf_doc_ids, pf_pos_ids, prompt_starts_d, B, P_len);
            doc_ptr = pf_doc_ids;
            pos_ptr = pf_pos_ids;
        }
        bool use_chunk_pf = (num_lin_layers > 0 && B == 1 && P_len >= LLM_GDN_CHUNK && P_len <= pf_max_T && prompt_starts_d == nullptr);
        int T_chunks = use_chunk_pf ? ((P_len / LLM_GDN_CHUNK) * LLM_GDN_CHUNK) : 0;
        int T_rem = P_len - T_chunks;
        if (num_lin_layers > 0) {
            zero_all_gdn_state(stream);
            llm_build_prefill_gdn_spans_kernel<<<llm_grid(B), LLM_BLOCK_SIZE, 0, stream>>>(
                d_slot_off, d_chunk_len, prompt_starts_d, B, P_len);
            if (use_chunk_pf && T_rem > 0) {
                int h_tail[2] = {T_chunks, T_rem};
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tail_span, h_tail, 2 * sizeof(int), cudaMemcpyHostToDevice, stream));
            }
        }

        bool async_nf4 = m->is_qlora && (N > LLM_NF4_FUSED_MAX_B);
        if (async_nf4 && L > 0) m->nf4_prefetch(0, m->layer_first_q(0), stream);

        llm_embed_fwd_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
            pf_x, m->embed, tokens_d, N, H);

        for (int l = 0; l < L; l++) {
            const LLMLayerWeights& w = m->layers[l];
            launch_llm_rmsnorm_fwd(pf_u, nullptr, pf_x, w.norm1, N, H, c.rms_norm_eps, stream, c.norm_add_one);

            if (c.is_linear_layer(l)) {
                int li = layer_lin_idx[l];
                llm_gdn_state_t* S_layer = gdn_S_cache + (size_t)li * gdn_S_layer_stride;
                llm_t* conv_layer = gdn_conv_cache + (size_t)li * gdn_c_layer_stride;
                llm_t* pf_z_ptr  = pf_gdn_in_all + conv_dim;
                llm_t* pf_ba_ptr = pf_gdn_in_all + conv_dim + val_dim;

                if (async_nf4) {
                    m->nf4_wait(0, stream);
                    m->nf4_prefetch(1, w.q_in_z, stream);
                    m->be->gemm_ex(false, true, N, conv_dim, H, pf_u, H, m->q_dequant_buf[0], H, pf_gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                    m->nf4_wait(1, stream);
                    m->be->gemm_ex(false, true, N, val_dim, H, pf_u, H, m->q_dequant_buf[1], H, pf_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                    m->nf4_prefetch(1, w.q_out_proj, stream);
                    m->be->gemm_ex(false, true, N, 2 * nv, H, pf_u, H, w.w_in_ba, H, pf_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
                } else if (m->is_qlora) {
                    launch_llm_nf4_dequant(m->q_dequant_buf[0], w.q_in_qkv, stream);
                    m->be->gemm_ex(false, true, N, conv_dim, H, pf_u, H, m->q_dequant_buf[0], H, pf_gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                    launch_llm_nf4_dequant(m->q_dequant_buf[0], w.q_in_z, stream);
                    m->be->gemm_ex(false, true, N, val_dim, H, pf_u, H, m->q_dequant_buf[0], H, pf_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                    m->be->gemm_ex(false, true, N, 2 * nv, H, pf_u, H, w.w_in_ba, H, pf_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
                } else {
                    m->weight_linear_fwd(pf_u, w.w_in_all, w.q_in_qkv, pf_gdn_in_all, N, in_all_dim, H, stream, &w.fp8_in_all, max_B * pf_max_T);
                }
                if (do_lora) m->lora_gdn_in_fwd(pf_u, m->lora[l], pf_lora_tmp, pf_gdn_in_all, N, H, conv_dim, val_dim, in_all_dim, stream);

                llm_gdn_conv1d_silu_varlen_append_kernel<<<llm_grid((long)B * conv_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                    pf_gdn_conv_out, conv_layer, pf_gdn_in_all, w.w_conv1d, d_slot_off, d_chunk_len, B, conv_dim, in_all_dim);
                if (use_chunk_pf) {
                    launch_llm_gdn_chunk_fwd(m->be, pf_gdn_sc, pf_gdn_conv_out, pf_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                        nullptr, 1, T_chunks, nk, nv, dk, dv, false, S_layer, stream, in_all_dim);
                    llm_gdn_rmsnorm_gated_fwd_from_chunk_kernel<<<(T_chunks * nv + 7) / 8, 256, 0, stream>>>(
                        pf_gdn_o, nullptr, pf_gdn_sc.O, pf_z_ptr, w.gdn_norm, 1, T_chunks, T_chunks, nv, dv, c.rms_norm_eps, in_all_dim);
                    if (T_rem > 0) {
                        launch_llm_gdn_recurrent(pf_gdn_o, S_layer, pf_gdn_conv_out, pf_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                            d_tail_span, d_tail_span + 1, 1, nk, nv, dk, dv, stream, nullptr, in_all_dim);
                        llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(T_rem * nv + 7) / 8, 256, 0, stream>>>(
                            pf_gdn_o + (size_t)T_chunks * val_dim, pf_gdn_o + (size_t)T_chunks * val_dim,
                            pf_z_ptr + (size_t)T_chunks * in_all_dim, w.gdn_norm, T_rem, nv, dv, c.rms_norm_eps, in_all_dim);
                    }
                } else {
                    launch_llm_gdn_recurrent(pf_gdn_o, S_layer, pf_gdn_conv_out, pf_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                        d_slot_off, d_chunk_len, B, nk, nv, dk, dv, stream, nullptr, in_all_dim);
                    llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(N * nv + 7) / 8, 256, 0, stream>>>(
                        pf_gdn_o, pf_gdn_o, pf_z_ptr, w.gdn_norm, N, nv, dv, c.rms_norm_eps, in_all_dim);
                }

                if (async_nf4) {
                    m->nf4_wait(1, stream);
                    m->nf4_prefetch(0, w.q_gate_up, stream);
                    m->be->linear_fwd(pf_gdn_o, m->q_dequant_buf[1], pf_tmph, N, H, val_dim, stream);
                } else {
                    m->weight_linear_fwd(pf_gdn_o, w.w_out_proj, w.q_out_proj, pf_tmph, N, H, val_dim, stream, &w.fp8_out_proj, max_B * pf_max_T);
                }
                if (do_lora) lora_fwd_gen(pf_gdn_o, m->lora[l].A_out, m->lora[l].B_out, pf_tmph, N, H, val_dim, H, 0, stream);
                launch_llm_add_rmsnorm_fwd(pf_xmid, pf_u, nullptr, pf_x, pf_tmph, w.norm2, N, H, c.rms_norm_eps, stream, c.norm_add_one);
            } else {
                int fi = layer_full_idx[l];
                llm_t* k_layer = kv_cache + ((size_t)fi * 2 + 0) * kv_layer_stride;
                llm_t* v_layer = kv_cache + ((size_t)fi * 2 + 1) * kv_layer_stride;

                if (async_nf4) {
                    m->nf4_wait(0, stream);
                    m->nf4_prefetch(1, w.q_o, stream);
                    m->be->linear_fwd(pf_u, m->q_dequant_buf[0], pf_qkv, N, qkv_dim, H, stream);
                } else {
                    m->weight_linear_fwd(pf_u, w.w_qkv, w.q_qkv, pf_qkv, N, qkv_dim, H, stream, &w.fp8_qkv, max_B * pf_max_T);
                }
                if (do_lora) {
                    m->lora_qkv_fwd(pf_u, m->lora[l], pf_lora_tmp, pf_qkv, N, H, q_proj_dim, kv_dim, stream);
                }
                llm_qkv_prep_fwd_kernel<<<(B * nh * P_len + 7) / 8, 256, 0, stream>>>(
                    pf_Q, pf_K, pf_V, nullptr, nullptr, pf_qkv, w.b_qkv, w.q_norm, w.k_norm,
                    m->rope_inv_freq, pos_ptr, B, P_len, nh, nkv, d, c.rms_norm_eps, 0,
                    c.has_attn_gate ? pf_attn_gate : nullptr, c.eff_rotary_dim(), c.norm_add_one);
                llm_kv_store_prefill_kernel<<<llm_grid((long)B * nkv * P_len * d), LLM_BLOCK_SIZE, 0, stream>>>(
                    k_layer, v_layer, pf_K, pf_V, B, nkv, P_len, max_T, d);

#if !defined(LLM_PRECISION_FLOAT)
                if (use_flash) {
                    launch_llm_flash_fwd(pf_o, pf_lse, pf_Q, pf_K, pf_V, doc_ptr, B, nh, nkv, P_len, d, scale, stream);
                } else
#endif
                {
                    long long s_td = (long long)P_len * d;
                    long long s_tt = (long long)P_len * P_len;
                    int BKV = B * nkv;
                    for (int g = 0; g < group; g++) {
                        m->be->gemm_strided_batched(false, true, P_len, P_len, d,
                            pf_Q + (long)g * s_td, (long long)group * s_td,
                            pf_K, s_td, pf_P + (long)g * s_tt, (long long)group * s_tt,
                            BKV, stream, scale, 0.0f);
                    }
                    llm_causal_softmax_fwd_kernel<<<(B * nh * P_len + 7) / 8, 256, 0, stream>>>(
                        pf_P, pf_P, doc_ptr, B, nh, P_len);
                    for (int g = 0; g < group; g++) {
                        m->be->gemm_strided_batched(false, false, P_len, d, P_len,
                            pf_P + (long)g * s_tt, (long long)group * s_tt,
                            pf_V, s_td, pf_tmp_o + (long)g * s_td, (long long)group * s_td,
                            BKV, stream, 1.0f, 0.0f);
                    }
                    llm_heads_to_flat_kernel<<<llm_grid((long)N * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                        pf_o, pf_tmp_o, B, nh, P_len, d);
                }

                if (c.has_attn_gate) {
                    llm_attn_gate_fwd_kernel<<<llm_grid((long)N * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                        pf_o, pf_o, pf_attn_gate, (long)N * q_dim);
                }

                if (async_nf4) {
                    m->nf4_wait(1, stream);
                    m->nf4_prefetch(0, w.q_gate_up, stream);
                    m->be->linear_fwd(pf_o, m->q_dequant_buf[1], pf_tmph, N, H, q_dim, stream);
                } else {
                    m->weight_linear_fwd(pf_o, w.w_o, w.q_o, pf_tmph, N, H, q_dim, stream, &w.fp8_o, max_B * pf_max_T);
                }
                if (do_lora) lora_fwd_gen(pf_o, m->lora[l].Ao, m->lora[l].Bo, pf_tmph, N, H, q_dim, H, 0, stream);
                launch_llm_add_rmsnorm_fwd(pf_xmid, pf_u, nullptr, pf_x, pf_tmph, w.norm2, N, H, c.rms_norm_eps, stream, c.norm_add_one);
            }

            if (async_nf4) {
                m->nf4_wait(0, stream);
                m->nf4_prefetch(1, w.q_down, stream);
                m->be->linear_fwd(pf_u, m->q_dequant_buf[0], pf_fpre, N, 2 * F, H, stream);
            } else {
                m->weight_linear_fwd(pf_u, w.w_gate_up, w.q_gate_up, pf_fpre, N, 2 * F, H, stream, &w.fp8_gate_up, max_B * pf_max_T);
            }
            if (do_lora) {
                m->lora_gu_fwd(pf_u, m->lora[l], pf_lora_tmp, pf_fpre, N, H, F, stream);
            }
            llm_swiglu_fwd_kernel<<<llm_swiglu_grid(N, F), LLM_BLOCK_SIZE, 0, stream>>>(pf_fact, pf_fpre, N, F);
            if (async_nf4) {
                m->nf4_wait(1, stream);
                if (l + 1 < L) m->nf4_prefetch(0, m->layer_first_q(l + 1), stream);
                m->be->linear_fwd(pf_fact, m->q_dequant_buf[1], pf_tmph, N, H, F, stream);
            } else {
                m->weight_linear_fwd(pf_fact, w.w_down, w.q_down, pf_tmph, N, H, F, stream, &w.fp8_down, max_B * pf_max_T);
            }
            if (do_lora) lora_fwd_gen(pf_fact, m->lora[l].Ad, m->lora[l].Bd, pf_tmph, N, H, F, H, 0, stream);
            llm_add_tensors_kernel<<<llm_vec8_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(pf_x, pf_xmid, pf_tmph, (long)N * H);
        }

        // Only compute final RMSNorm + LM Head on the last prompt token!
        llm_gather_last_tok_kernel<<<llm_grid((long)B * H), LLM_BLOCK_SIZE, 0, stream>>>(tmp_h, pf_x, B, P_len, H);
        launch_llm_rmsnorm_fwd(h_last, nullptr, tmp_h, m->final_norm, B, H, c.rms_norm_eps, stream, c.norm_add_one);
        m->be->linear_fwd(h_last, m->lm_head, logits, B, V, H, stream);
    }

    // Single-token decode step at position `pos` (or dynamic `*pos_d` / per-seq `pos_b_d`!).
    void decode_step(const int* cur_tokens_d, int B, int pos, cudaStream_t stream,
            const int* prompt_starts_d = nullptr, const int* pos_d = nullptr,
            const int* pos_b_d = nullptr, const unsigned char* finished_d = nullptr) {
        const auto& c = m->cfg;
        int L = c.num_layers, H = c.hidden_size, V = c.vocab_size;
        int nh = c.num_heads, nkv = c.num_kv_heads, d = c.head_dim;
        int q_dim = c.q_dim(), q_proj_dim = c.q_proj_dim(), kv_dim = c.kv_dim(), qkv_dim = c.qkv_dim();
        int F = c.intermediate_size;
        int nk = c.lin_num_k_heads, nv = c.lin_num_v_heads, dk = c.lin_head_k_dim, dv = c.lin_head_v_dim;
        int conv_dim = c.lin_conv_dim(), val_dim = c.lin_val_dim(), in_all_dim = c.lin_in_all_dim();
        size_t kv_layer_stride = (size_t)max_B * nkv * max_T * d;
        size_t gdn_S_layer_stride = (size_t)max_B * nv * dk * dv;
        size_t gdn_c_layer_stride = (size_t)max_B * conv_dim * 3;
        bool do_lora = m->lora_cfg.enabled() && !m->bypass_lora;
        bool async_nf4 = m->is_qlora && (B > LLM_NF4_FUSED_MAX_B);

        int S = 1;
        int ref_pos = (pos_d || pos_b_d) ? max_T : pos;
        if (B * nh < 2 * m->be->sm_count && ref_pos >= 32) S = 4;
        if (B * nh < m->be->sm_count && ref_pos >= 256) S = 8;
        if (B * nh * 2 < m->be->sm_count && ref_pos >= 512) S = 16;
        if (S > max_splits) S = max_splits;

        if (async_nf4 && L > 0) m->nf4_prefetch(0, m->layer_first_q(0), stream);

        llm_embed_fwd_kernel<<<llm_grid((long)B * H), LLM_BLOCK_SIZE, 0, stream>>>(x_cur, m->embed, cur_tokens_d, B, H);

        for (int l = 0; l < L; l++) {
            const LLMLayerWeights& w = m->layers[l];
            launch_llm_rmsnorm_fwd(u1, nullptr, x_cur, w.norm1, B, H, c.rms_norm_eps, stream, c.norm_add_one);

            if (c.is_linear_layer(l)) {
                int li = layer_lin_idx[l];
                llm_gdn_state_t* S_layer = gdn_S_cache + (size_t)li * gdn_S_layer_stride;
                llm_t* conv_layer = gdn_conv_cache + (size_t)li * gdn_c_layer_stride;
                llm_t* dec_z_ptr  = gdn_in_all + conv_dim;
                llm_t* dec_ba_ptr = gdn_in_all + conv_dim + val_dim;

                if (async_nf4) {
                    m->nf4_wait(0, stream);
                    m->nf4_prefetch(1, w.q_in_z, stream);
                    m->be->gemm_ex(false, true, B, conv_dim, H, u1, H, m->q_dequant_buf[0], H, gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                    m->nf4_wait(1, stream);
                    m->be->gemm_ex(false, true, B, val_dim, H, u1, H, m->q_dequant_buf[1], H, dec_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                    m->nf4_prefetch(1, w.q_out_proj, stream);
                    m->be->gemm_ex(false, true, B, 2 * nv, H, u1, H, w.w_in_ba, H, dec_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
                } else if (m->is_qlora) {
                    launch_llm_nf4_dequant(m->q_dequant_buf[0], w.q_in_qkv, stream);
                    m->be->gemm_ex(false, true, B, conv_dim, H, u1, H, m->q_dequant_buf[0], H, gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                    launch_llm_nf4_dequant(m->q_dequant_buf[0], w.q_in_z, stream);
                    m->be->gemm_ex(false, true, B, val_dim, H, u1, H, m->q_dequant_buf[0], H, dec_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                    m->be->gemm_ex(false, true, B, 2 * nv, H, u1, H, w.w_in_ba, H, dec_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
                } else {
                    m->weight_linear_fwd(u1, w.w_in_all, w.q_in_qkv, gdn_in_all, B, in_all_dim, H, stream, &w.fp8_in_all, max_B);
                }
                if (do_lora) m->lora_gdn_in_fwd(u1, m->lora[l], pf_lora_tmp, gdn_in_all, B, H, conv_dim, val_dim, in_all_dim, stream);

                llm_gdn_conv1d_silu_decode_kernel<<<llm_grid((long)B * conv_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                    gdn_conv_out, conv_layer, gdn_in_all, w.w_conv1d, B, conv_dim, finished_d, in_all_dim);
                launch_llm_gdn_recurrent(gdn_o, S_layer, gdn_conv_out, dec_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                    nullptr, nullptr, B, nk, nv, dk, dv, stream, finished_d, in_all_dim);
                llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(B * nv + 7) / 8, 256, 0, stream>>>(
                    gdn_o, gdn_o, dec_z_ptr, w.gdn_norm, B, nv, dv, c.rms_norm_eps, in_all_dim);

                if (async_nf4) {
                    m->nf4_wait(1, stream);
                    m->nf4_prefetch(0, w.q_gate_up, stream);
                    m->be->linear_fwd(gdn_o, m->q_dequant_buf[1], tmp_h, B, H, val_dim, stream);
                } else {
                    m->weight_linear_fwd(gdn_o, w.w_out_proj, w.q_out_proj, tmp_h, B, H, val_dim, stream, &w.fp8_out_proj, max_B);
                }
                if (do_lora) lora_fwd_gen(gdn_o, m->lora[l].A_out, m->lora[l].B_out, tmp_h, B, H, val_dim, H, 0, stream);
                launch_llm_add_rmsnorm_fwd(x_mid, u2, nullptr, x_cur, tmp_h, w.norm2, B, H, c.rms_norm_eps, stream, c.norm_add_one);
            } else {
                int fi = layer_full_idx[l];
                llm_t* k_layer = kv_cache + ((size_t)fi * 2 + 0) * kv_layer_stride;
                llm_t* v_layer = kv_cache + ((size_t)fi * 2 + 1) * kv_layer_stride;

                if (async_nf4) {
                    m->nf4_wait(0, stream);
                    m->nf4_prefetch(1, w.q_o, stream);
                    m->be->linear_fwd(u1, m->q_dequant_buf[0], qkv, B, qkv_dim, H, stream);
                } else {
                    m->weight_linear_fwd(u1, w.w_qkv, w.q_qkv, qkv, B, qkv_dim, H, stream, &w.fp8_qkv, max_B);
                }
                if (do_lora) {
                    m->lora_qkv_fwd(u1, m->lora[l], pf_lora_tmp, qkv, B, H, q_proj_dim, kv_dim, stream);
                }
                llm_decode_qkv_append_kernel<<<(B * nh + 7) / 8, 256, 0, stream>>>(
                    Q_cur, k_layer, v_layer, qkv, w.b_qkv, w.q_norm, w.k_norm,
                    m->rope_inv_freq, prompt_starts_d, B, nh, nkv, max_T, d, c.rms_norm_eps,
                    pos, pos_d, pos_b_d, finished_d,
                    c.has_attn_gate ? attn_gate : nullptr, c.eff_rotary_dim(), c.norm_add_one);

                if (d <= 64) {
                    llm_flash_decode_kernel<2><<<B * nh * S, 128, 0, stream>>>(
                        o_flat, part_acc, part_ml, Q_cur, k_layer, v_layer, prompt_starts_d,
                        B, nh, nkv, max_T, d, pos, S, pos_d, pos_b_d, finished_d);
                } else if (d <= 128) {
                    llm_flash_decode_kernel<4><<<B * nh * S, 128, 0, stream>>>(
                        o_flat, part_acc, part_ml, Q_cur, k_layer, v_layer, prompt_starts_d,
                        B, nh, nkv, max_T, d, pos, S, pos_d, pos_b_d, finished_d);
                } else {
                    llm_flash_decode_kernel<8><<<B * nh * S, 128, 0, stream>>>(
                        o_flat, part_acc, part_ml, Q_cur, k_layer, v_layer, prompt_starts_d,
                        B, nh, nkv, max_T, d, pos, S, pos_d, pos_b_d, finished_d);
                }
                if (S > 1) {
                    llm_flash_decode_merge_kernel<<<B * nh, d, 0, stream>>>(
                        o_flat, part_acc, part_ml, B, nh, d, S);
                }
                if (c.has_attn_gate) {
                    llm_attn_gate_fwd_kernel<<<llm_grid((long)B * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                        o_flat, o_flat, attn_gate, (long)B * q_dim);
                }

                if (async_nf4) {
                    m->nf4_wait(1, stream);
                    m->nf4_prefetch(0, w.q_gate_up, stream);
                    m->be->linear_fwd(o_flat, m->q_dequant_buf[1], tmp_h, B, H, q_dim, stream);
                } else {
                    m->weight_linear_fwd(o_flat, w.w_o, w.q_o, tmp_h, B, H, q_dim, stream, &w.fp8_o, max_B);
                }
                if (do_lora) lora_fwd_gen(o_flat, m->lora[l].Ao, m->lora[l].Bo, tmp_h, B, H, q_dim, H, 0, stream);
                launch_llm_add_rmsnorm_fwd(x_mid, u2, nullptr, x_cur, tmp_h, w.norm2, B, H, c.rms_norm_eps, stream, c.norm_add_one);
            }

            if (async_nf4) {
                m->nf4_wait(0, stream);
                m->nf4_prefetch(1, w.q_down, stream);
                m->be->linear_fwd(u2, m->q_dequant_buf[0], ffn_pre, B, 2 * F, H, stream);
            } else {
                m->weight_linear_fwd(u2, w.w_gate_up, w.q_gate_up, ffn_pre, B, 2 * F, H, stream, &w.fp8_gate_up, max_B);
            }
            if (do_lora) {
                m->lora_gu_fwd(u2, m->lora[l], pf_lora_tmp, ffn_pre, B, H, F, stream);
            }
            llm_swiglu_fwd_kernel<<<llm_swiglu_grid(B, F), LLM_BLOCK_SIZE, 0, stream>>>(ffn_act, ffn_pre, B, F);
            if (async_nf4) {
                m->nf4_wait(1, stream);
                if (l + 1 < L) m->nf4_prefetch(0, m->layer_first_q(l + 1), stream);
                m->be->linear_fwd(ffn_act, m->q_dequant_buf[1], tmp_h, B, H, F, stream);
            } else {
                m->weight_linear_fwd(ffn_act, w.w_down, w.q_down, tmp_h, B, H, F, stream, &w.fp8_down, max_B);
            }
            if (do_lora) lora_fwd_gen(ffn_act, m->lora[l].Ad, m->lora[l].Bd, tmp_h, B, H, F, H, 0, stream);
            llm_add_tensors_kernel<<<llm_vec8_grid((long)B * H), LLM_BLOCK_SIZE, 0, stream>>>(x_cur, x_mid, tmp_h, (long)B * H);
        }

        launch_llm_rmsnorm_fwd(h_last, nullptr, x_cur, m->final_norm, B, H, c.rms_norm_eps, stream, c.norm_add_one);
        m->be->linear_fwd(h_last, m->lm_head, logits, B, V, H, stream);
    }

    // Ragged-Varlen Multi-Turn KV/GDN-cache append: processes ONLY the `N_tot = sum(h_slot_len)` real tokens
    // (zero padding waste across finished or uneven slots!) with fused QKV-prep-append & async NF4 overlap!
    void prefill_append_ragged(const int* h_toks, const int* h_tok_slot, const int* h_pos_ids,
            const int* h_start_pos, const int* h_slot_off, const int* h_slot_len,
            int B, int N_tot, int max_cl, cudaStream_t stream, int slot_offset = 0) {
        LLM_CHECK(slot_offset >= 0 && slot_offset + B <= max_B && N_tot > 0 && N_tot <= max_B * pf_max_T,
            "prefill_append_ragged exceeds max_B / pf_max_T");
        const auto& c = m->cfg;
        int L = c.num_layers, H = c.hidden_size;
        int nh = c.num_heads, nkv = c.num_kv_heads, d = c.head_dim;
        int q_dim = c.q_dim(), q_proj_dim = c.q_proj_dim(), kv_dim = c.kv_dim(), qkv_dim = c.qkv_dim();
        int F = c.intermediate_size;
        int nk = c.lin_num_k_heads, nv = c.lin_num_v_heads, dk = c.lin_head_k_dim, dv = c.lin_head_v_dim;
        int conv_dim = c.lin_conv_dim(), val_dim = c.lin_val_dim(), in_all_dim = c.lin_in_all_dim();
        size_t kv_layer_stride = (size_t)max_B * nkv * max_T * d;
        size_t kv_slot_stride = (size_t)nkv * max_T * d;
        size_t gdn_S_slot_stride = (size_t)nv * dk * dv;
        size_t gdn_c_slot_stride = (size_t)conv_dim * 3;
        bool do_lora = m->lora_cfg.enabled() && !m->bypass_lora;
        bool async_nf4 = m->is_qlora && (N_tot > LLM_NF4_FUSED_MAX_B);

        LLM_CUDA_CHECK(cudaMemcpyAsync(d_prompt, h_toks, (size_t)N_tot * sizeof(int), cudaMemcpyHostToDevice, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(pf_tok_slot, h_tok_slot, (size_t)N_tot * sizeof(int), cudaMemcpyHostToDevice, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(pf_pos_ids, h_pos_ids, (size_t)N_tot * sizeof(int), cudaMemcpyHostToDevice, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos_b, h_start_pos, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_slot_off, h_slot_off, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_chunk_len, h_slot_len, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));

        bool use_chunk_pf = (num_lin_layers > 0 && B == 1 && N_tot >= LLM_GDN_CHUNK && N_tot <= pf_max_T
            && h_slot_off[0] == 0 && h_slot_len[0] == N_tot);
        int T_chunks = use_chunk_pf ? ((N_tot / LLM_GDN_CHUNK) * LLM_GDN_CHUNK) : 0;
        int T_rem = N_tot - T_chunks;
        if (use_chunk_pf && T_rem > 0) {
            int h_tail[2] = {T_chunks, T_rem};
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tail_span, h_tail, 2 * sizeof(int), cudaMemcpyHostToDevice, stream));
        }

        if (async_nf4 && L > 0) m->nf4_prefetch(0, m->layer_first_q(0), stream);

        llm_embed_fwd_kernel<<<llm_grid((long)N_tot * H), LLM_BLOCK_SIZE, 0, stream>>>(
            pf_x, m->embed, d_prompt, N_tot, H);

        int num_qt = (max_cl + 7) / 8;
        for (int l = 0; l < L; l++) {
            const LLMLayerWeights& w = m->layers[l];
            launch_llm_rmsnorm_fwd(pf_u, nullptr, pf_x, w.norm1, N_tot, H, c.rms_norm_eps, stream, c.norm_add_one);

            if (c.is_linear_layer(l)) {
                int li = layer_lin_idx[l];
                llm_gdn_state_t* S_layer = gdn_S_cache + ((size_t)li * max_B + (size_t)slot_offset) * gdn_S_slot_stride;
                llm_t* conv_layer = gdn_conv_cache + ((size_t)li * max_B + (size_t)slot_offset) * gdn_c_slot_stride;
                llm_t* pf_z_ptr  = pf_gdn_in_all + conv_dim;
                llm_t* pf_ba_ptr = pf_gdn_in_all + conv_dim + val_dim;

                if (async_nf4) {
                    m->nf4_wait(0, stream);
                    m->nf4_prefetch(1, w.q_in_z, stream);
                    m->be->gemm_ex(false, true, N_tot, conv_dim, H, pf_u, H, m->q_dequant_buf[0], H, pf_gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                    m->nf4_wait(1, stream);
                    m->be->gemm_ex(false, true, N_tot, val_dim, H, pf_u, H, m->q_dequant_buf[1], H, pf_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                    m->nf4_prefetch(1, w.q_out_proj, stream);
                    m->be->gemm_ex(false, true, N_tot, 2 * nv, H, pf_u, H, w.w_in_ba, H, pf_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
                } else if (m->is_qlora) {
                    launch_llm_nf4_dequant(m->q_dequant_buf[0], w.q_in_qkv, stream);
                    m->be->gemm_ex(false, true, N_tot, conv_dim, H, pf_u, H, m->q_dequant_buf[0], H, pf_gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                    launch_llm_nf4_dequant(m->q_dequant_buf[0], w.q_in_z, stream);
                    m->be->gemm_ex(false, true, N_tot, val_dim, H, pf_u, H, m->q_dequant_buf[0], H, pf_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                    m->be->gemm_ex(false, true, N_tot, 2 * nv, H, pf_u, H, w.w_in_ba, H, pf_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
                } else {
                    m->weight_linear_fwd(pf_u, w.w_in_all, w.q_in_qkv, pf_gdn_in_all, N_tot, in_all_dim, H, stream, &w.fp8_in_all, max_B * pf_max_T);
                }
                if (do_lora) m->lora_gdn_in_fwd(pf_u, m->lora[l], pf_lora_tmp, pf_gdn_in_all, N_tot, H, conv_dim, val_dim, in_all_dim, stream);

                llm_gdn_conv1d_silu_varlen_append_kernel<<<llm_grid((long)B * conv_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                    pf_gdn_conv_out, conv_layer, pf_gdn_in_all, w.w_conv1d, d_slot_off, d_chunk_len, B, conv_dim, in_all_dim);
                if (use_chunk_pf) {
                    launch_llm_gdn_chunk_fwd(m->be, pf_gdn_sc, pf_gdn_conv_out, pf_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                        nullptr, 1, T_chunks, nk, nv, dk, dv, false, S_layer, stream, in_all_dim);
                    llm_gdn_rmsnorm_gated_fwd_from_chunk_kernel<<<(T_chunks * nv + 7) / 8, 256, 0, stream>>>(
                        pf_gdn_o, nullptr, pf_gdn_sc.O, pf_z_ptr, w.gdn_norm, 1, T_chunks, T_chunks, nv, dv, c.rms_norm_eps, in_all_dim);
                    if (T_rem > 0) {
                        launch_llm_gdn_recurrent(pf_gdn_o, S_layer, pf_gdn_conv_out, pf_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                            d_tail_span, d_tail_span + 1, 1, nk, nv, dk, dv, stream, nullptr, in_all_dim);
                        llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(T_rem * nv + 7) / 8, 256, 0, stream>>>(
                            pf_gdn_o + (size_t)T_chunks * val_dim, pf_gdn_o + (size_t)T_chunks * val_dim,
                            pf_z_ptr + (size_t)T_chunks * in_all_dim, w.gdn_norm, T_rem, nv, dv, c.rms_norm_eps, in_all_dim);
                    }
                } else {
                    launch_llm_gdn_recurrent(pf_gdn_o, S_layer, pf_gdn_conv_out, pf_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                        d_slot_off, d_chunk_len, B, nk, nv, dk, dv, stream, nullptr, in_all_dim);
                    llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(N_tot * nv + 7) / 8, 256, 0, stream>>>(
                        pf_gdn_o, pf_gdn_o, pf_z_ptr, w.gdn_norm, N_tot, nv, dv, c.rms_norm_eps, in_all_dim);
                }

                if (async_nf4) {
                    m->nf4_wait(1, stream);
                    m->nf4_prefetch(0, w.q_gate_up, stream);
                    m->be->linear_fwd(pf_gdn_o, m->q_dequant_buf[1], pf_tmph, N_tot, H, val_dim, stream);
                } else {
                    m->weight_linear_fwd(pf_gdn_o, w.w_out_proj, w.q_out_proj, pf_tmph, N_tot, H, val_dim, stream, &w.fp8_out_proj, max_B * pf_max_T);
                }
                if (do_lora) lora_fwd_gen(pf_gdn_o, m->lora[l].A_out, m->lora[l].B_out, pf_tmph, N_tot, H, val_dim, H, 0, stream);
                launch_llm_add_rmsnorm_fwd(pf_xmid, pf_u, nullptr, pf_x, pf_tmph, w.norm2, N_tot, H, c.rms_norm_eps, stream, c.norm_add_one);
            } else {
                int fi = layer_full_idx[l];
                llm_t* k_layer_base = kv_cache + ((size_t)fi * 2 + 0) * kv_layer_stride;
                llm_t* v_layer_base = kv_cache + ((size_t)fi * 2 + 1) * kv_layer_stride;
                llm_t* k_layer = k_layer_base + (size_t)slot_offset * kv_slot_stride;
                llm_t* v_layer = v_layer_base + (size_t)slot_offset * kv_slot_stride;

                if (async_nf4) {
                    m->nf4_wait(0, stream);
                    m->nf4_prefetch(1, w.q_o, stream);
                    m->be->linear_fwd(pf_u, m->q_dequant_buf[0], pf_qkv, N_tot, qkv_dim, H, stream);
                } else {
                    m->weight_linear_fwd(pf_u, w.w_qkv, w.q_qkv, pf_qkv, N_tot, qkv_dim, H, stream, &w.fp8_qkv, max_B * pf_max_T);
                }
                if (do_lora) {
                    m->lora_qkv_fwd(pf_u, m->lora[l], pf_lora_tmp, pf_qkv, N_tot, H, q_proj_dim, kv_dim, stream);
                }
                llm_qkv_prep_varlen_append_kernel<<<(N_tot * nh + 7) / 8, 256, 0, stream>>>(
                    pf_Q, k_layer_base, v_layer_base, pf_qkv, w.b_qkv, w.q_norm, w.k_norm,
                    m->rope_inv_freq, pf_tok_slot, pf_pos_ids, N_tot, nh, nkv, max_T, d, c.rms_norm_eps,
                    c.has_attn_gate ? pf_attn_gate : nullptr, c.eff_rotary_dim(), c.norm_add_one);

                if (d <= 64) {
                    llm_flash_prefill_append_varlen_kernel<2><<<B * nh * num_qt, 256, 0, stream>>>(
                        pf_o, pf_Q, k_layer, v_layer, d_pos_b, d_slot_off, d_chunk_len, B, nh, nkv, max_cl, max_T, d);
                } else if (d <= 128) {
                    llm_flash_prefill_append_varlen_kernel<4><<<B * nh * num_qt, 256, 0, stream>>>(
                        pf_o, pf_Q, k_layer, v_layer, d_pos_b, d_slot_off, d_chunk_len, B, nh, nkv, max_cl, max_T, d);
                } else {
                    llm_flash_prefill_append_varlen_kernel<8><<<B * nh * num_qt, 256, 0, stream>>>(
                        pf_o, pf_Q, k_layer, v_layer, d_pos_b, d_slot_off, d_chunk_len, B, nh, nkv, max_cl, max_T, d);
                }
                if (c.has_attn_gate) {
                    llm_attn_gate_fwd_kernel<<<llm_grid((long)N_tot * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                        pf_o, pf_o, pf_attn_gate, (long)N_tot * q_dim);
                }

                if (async_nf4) {
                    m->nf4_wait(1, stream);
                    m->nf4_prefetch(0, w.q_gate_up, stream);
                    m->be->linear_fwd(pf_o, m->q_dequant_buf[1], pf_tmph, N_tot, H, q_dim, stream);
                } else {
                    m->weight_linear_fwd(pf_o, w.w_o, w.q_o, pf_tmph, N_tot, H, q_dim, stream, &w.fp8_o, max_B * pf_max_T);
                }
                if (do_lora) lora_fwd_gen(pf_o, m->lora[l].Ao, m->lora[l].Bo, pf_tmph, N_tot, H, q_dim, H, 0, stream);
                launch_llm_add_rmsnorm_fwd(pf_xmid, pf_u, nullptr, pf_x, pf_tmph, w.norm2, N_tot, H, c.rms_norm_eps, stream, c.norm_add_one);
            }

            if (async_nf4) {
                m->nf4_wait(0, stream);
                m->nf4_prefetch(1, w.q_down, stream);
                m->be->linear_fwd(pf_u, m->q_dequant_buf[0], pf_fpre, N_tot, 2 * F, H, stream);
            } else {
                m->weight_linear_fwd(pf_u, w.w_gate_up, w.q_gate_up, pf_fpre, N_tot, 2 * F, H, stream, &w.fp8_gate_up, max_B * pf_max_T);
            }
            if (do_lora) {
                m->lora_gu_fwd(pf_u, m->lora[l], pf_lora_tmp, pf_fpre, N_tot, H, F, stream);
            }
            llm_swiglu_fwd_kernel<<<llm_swiglu_grid(N_tot, F), LLM_BLOCK_SIZE, 0, stream>>>(pf_fact, pf_fpre, N_tot, F);
            if (async_nf4) {
                m->nf4_wait(1, stream);
                if (l + 1 < L) m->nf4_prefetch(0, m->layer_first_q(l + 1), stream);
                m->be->linear_fwd(pf_fact, m->q_dequant_buf[1], pf_tmph, N_tot, H, F, stream);
            } else {
                m->weight_linear_fwd(pf_fact, w.w_down, w.q_down, pf_tmph, N_tot, H, F, stream, &w.fp8_down, max_B * pf_max_T);
            }
            if (do_lora) lora_fwd_gen(pf_fact, m->lora[l].Ad, m->lora[l].Bd, pf_tmph, N_tot, H, F, H, 0, stream);
            llm_add_tensors_kernel<<<llm_vec8_grid((long)N_tot * H), LLM_BLOCK_SIZE, 0, stream>>>(pf_x, pf_xmid, pf_tmph, (long)N_tot * H);
        }

        // Persist last-token hidden state per sequence (cl == 0 leaves previous chunk's tmp_h[b] intact!)
        llm_gather_varlen_ragged_last_kernel<<<llm_grid((long)B * H), LLM_BLOCK_SIZE, 0, stream>>>(
            tmp_h + (size_t)slot_offset * H, pf_x, d_slot_off, d_chunk_len, B, H);
    }

    void broadcast_prefix_kv(int src_slot, uint64_t dst_mask, int prefix_len, bool copy_tmp_h, cudaStream_t stream) {
        if (dst_mask == 0 || prefix_len <= 0) return;
        const auto& c = m->cfg;
        if (num_full_layers > 0) {
            long total = (long)num_full_layers * 2 * c.num_kv_heads * prefix_len * c.head_dim;
            long grid_n = (!LLM_USE_BF16 || (c.head_dim & 7) != 0) ? total : (total >> 3);
            llm_kv_broadcast_prefix_kernel<<<llm_grid(grid_n), LLM_BLOCK_SIZE, 0, stream>>>(
                kv_cache, num_full_layers, max_B, c.num_kv_heads, max_T, c.head_dim,
                src_slot, dst_mask, prefix_len);
        }
        if (num_lin_layers > 0) {
            size_t s_per_slot = (size_t)c.lin_num_v_heads * c.lin_head_k_dim * c.lin_head_v_dim;
            size_t c_per_slot = (size_t)c.lin_conv_dim() * 3;
            size_t total_s = (size_t)num_lin_layers * s_per_slot;
            size_t total_c = (size_t)num_lin_layers * c_per_slot;
            size_t max_n = (total_s > total_c) ? total_s : total_c;
            llm_gdn_broadcast_state_kernel<<<llm_grid((long)max_n), LLM_BLOCK_SIZE, 0, stream>>>(
                gdn_S_cache, gdn_conv_cache, num_lin_layers, max_B, src_slot, dst_mask, s_per_slot, c_per_slot);
        }
        if (copy_tmp_h) {
            llm_broadcast_h_slot_kernel<<<llm_grid(c.hidden_size), LLM_BLOCK_SIZE, 0, stream>>>(
                tmp_h, c.hidden_size, src_slot, dst_mask);
        }
    }

    // Host-only cublasLt FP8 plan warmup before CUDA-Graph capture (zero GPU state touched!)
    void warmup_fp8_decode_plans(int B) const {
        if (m->is_fp8_lora || !m->use_fp8 || !m->fp8_ctx.hw_fp8) return;
        const auto& c = m->cfg;
        int H = c.hidden_size, q_dim = c.q_dim(), qkv_dim = c.qkv_dim(), F = c.intermediate_size;
        if (B % 16 == 0) {
            cublasLtMatmulDesc_t d = m->fp8_ctx.get_desc(&m->fp8_ctx.sc_b->scale);
            m->fp8_ctx.get_shape_plan(m->be, d, B, qkv_dim, H);
            m->fp8_ctx.get_shape_plan(m->be, d, B, H, q_dim);
            m->fp8_ctx.get_shape_plan(m->be, d, B, 2 * F, H);
            m->fp8_ctx.get_shape_plan(m->be, d, B, H, F);
        }
    }

    // Sync any unsynced tokens in `traj_toks[b][kv_synced[b]..end]` into KV cache (chunked in <= pf_max_T!)
    // and generate up to `max_turn_tokens` for every active sequence!
    // Supports automatic shared-prefix KV reuse (live-slot + fresh-batch LCP) and CUDA-Graphed decode.
    void generate_turn_batch(
            std::vector<std::vector<int>>& traj_toks,
            std::vector<int>& kv_synced,
            const std::vector<unsigned char>& ep_done,
            int B, int max_turn_tokens,
            float temperature, uint64_t seed, int eos_token_id,
            int top_k, float top_p,
            std::vector<std::vector<int>>& out_turn_toks,
            const uint64_t* slot_seeds_h = nullptr) {
        LLM_CHECK(B <= max_B && max_turn_tokens > 0, "invalid generate_turn_batch args");
        out_turn_toks.assign((size_t)B, {});

        // 0. Automatic Shared-Prefix KV Reuse (100% mathematically identical via causal attention!)
        // 0a. If a fresh slot (kv_synced==0) shares a prefix >= 32 with an ALREADY-synced live slot,
        //     copy that prefix directly (clamped to lim-1 so the remaining suffix sets tmp_h[b]!).
        bool did_sync = false;
        if (B <= 64) {
            for (int b = 0; b < B; b++) {
                if (ep_done[b] || kv_synced[b] != 0) continue;
                int lim_b = ((int)traj_toks[b].size() < max_T) ? (int)traj_toks[b].size() : max_T;
                if (lim_b <= 32) continue;
                int best_src = -1, best_len = 31;
                for (int s = 0; s < B; s++) {
                    if (s == b || ep_done[s] || kv_synced[s] < 32) continue;
                    int cap = kv_synced[s];
                    if (lim_b - 1 < cap) cap = lim_b - 1;
                    int k = 0;
                    while (k < cap && traj_toks[b][(size_t)k] == traj_toks[s][(size_t)k]) k++;
                    // For DeltaNet layers, recurrent state is at kv_synced[s], so live-slot reuse requires full match!
                    if (num_lin_layers > 0 && k != kv_synced[s]) continue;
                    if (k > best_len) { best_len = k; best_src = s; }
                }
                if (best_src >= 0) {
                    broadcast_prefix_kv(best_src, 1ULL << b, best_len, false, gen_stream);
                    kv_synced[b] = best_len;
                    did_sync = true;
                }
            }

            // 0b. If >= 2 fresh slots remain with kv_synced==0, compute their longest common prefix,
            //     prefill it ONCE at B=1 into fresh[0], and broadcast KV + GDN state (+ tmp_h) to all fresh slots!
            std::vector<int> fresh;
            for (int b = 0; b < B; b++) {
                if (!ep_done[b] && kv_synced[b] == 0 && !traj_toks[b].empty()) fresh.push_back(b);
            }
            if (fresh.size() >= 2) {
                int src = fresh[0];
                int lcp = ((int)traj_toks[src].size() < max_T) ? (int)traj_toks[src].size() : max_T;
                for (size_t fi = 1; fi < fresh.size(); fi++) {
                    int b = fresh[fi];
                    int lim = ((int)traj_toks[b].size() < max_T) ? (int)traj_toks[b].size() : max_T;
                    if (lim < lcp) lcp = lim;
                    int k = 0;
                    while (k < lcp && traj_toks[src][(size_t)k] == traj_toks[b][(size_t)k]) k++;
                    lcp = k;
                }
                if (lcp >= 32) {
                    if (num_lin_layers > 0) zero_gdn_slots(1ULL << src, gen_stream);
                    int pos = 0;
                    while (pos < lcp) {
                        int C = (lcp - pos <= pf_max_T) ? (lcp - pos) : pf_max_T;
                        std::vector<int> h_ts((size_t)C, src);
                        std::vector<int> h_pi((size_t)C);
                        for (int t = 0; t < C; t++) h_pi[(size_t)t] = pos + t;
                        int sp1 = pos, off1 = 0, cl1 = C;
                        prefill_append_ragged(traj_toks[src].data() + pos, h_ts.data(), h_pi.data(),
                            &sp1, &off1, &cl1, 1, C, C, gen_stream, src);
                        pos += C;
                    }
                    uint64_t dmask = 0ULL;
                    for (size_t fi = 1; fi < fresh.size(); fi++) dmask |= (1ULL << fresh[fi]);
                    broadcast_prefix_kv(src, dmask, lcp, true, gen_stream);
                    for (int b : fresh) kv_synced[b] = lcp;
                    did_sync = true;
                }
            }
        }

        // Zero DeltaNet state for any remaining fresh slots (kv_synced == 0) before ragged prefill!
        if (num_lin_layers > 0) {
            if (B <= 64) {
                uint64_t zmask = 0ULL;
                for (int b = 0; b < B; b++) {
                    if (!ep_done[b] && kv_synced[b] == 0 && !traj_toks[b].empty()) zmask |= (1ULL << b);
                }
                if (zmask) zero_gdn_slots(zmask, gen_stream);
            } else {
                const auto& c = m->cfg;
                size_t s_per = (size_t)c.lin_num_v_heads * c.lin_head_k_dim * c.lin_head_v_dim;
                size_t c_per = (size_t)c.lin_conv_dim() * 3;
                for (int b = 0; b < B; b++) {
                    if (!ep_done[b] && kv_synced[b] == 0 && !traj_toks[b].empty()) {
                        for (int li = 0; li < num_lin_layers; li++) {
                            LLM_CUDA_CHECK(cudaMemsetAsync(gdn_S_cache + ((size_t)li * max_B + b) * s_per, 0, s_per * sizeof(llm_gdn_state_t), gen_stream));
                            LLM_CUDA_CHECK(cudaMemsetAsync(gdn_conv_cache + ((size_t)li * max_B + b) * c_per, 0, c_per * sizeof(llm_t), gen_stream));
                        }
                    }
                }
            }
        }

        // 1. Ragged-Varlen chunked KV-cache sync (packs ONLY real unsynced tokens — ZERO padding waste!)
        while (true) {
            int max_rem = 0;
            for (int b = 0; b < B; b++) {
                if (ep_done[b]) continue;
                int lim = ((int)traj_toks[b].size() < max_T) ? (int)traj_toks[b].size() : max_T;
                int rem = lim - kv_synced[b];
                if (rem > max_rem) max_rem = rem;
            }
            if (max_rem == 0) break;
            did_sync = true;
            int C_lim = (max_rem <= pf_max_T) ? max_rem : pf_max_T;
            std::vector<int> h_toks;
            std::vector<int> h_tslot;
            std::vector<int> h_pids;
            std::vector<int> h_sp((size_t)B, 0);
            std::vector<int> h_off((size_t)B, 0);
            std::vector<int> h_cl((size_t)B, 0);
            int cur_off = 0, max_cl = 0;
            for (int b = 0; b < B; b++) {
                if (ep_done[b]) continue;
                int lim = ((int)traj_toks[b].size() < max_T) ? (int)traj_toks[b].size() : max_T;
                int rem = lim - kv_synced[b];
                int take = (rem <= C_lim) ? rem : C_lim;
                h_sp[b] = kv_synced[b];
                h_off[b] = cur_off;
                h_cl[b] = take;
                if (take > max_cl) max_cl = take;
                for (int t = 0; t < take; t++) {
                    h_toks.push_back(traj_toks[b][(size_t)(kv_synced[b] + t)]);
                    h_tslot.push_back(b);
                    h_pids.push_back(kv_synced[b] + t);
                }
                cur_off += take;
            }
            if (cur_off > 0) {
                prefill_append_ragged(h_toks.data(), h_tslot.data(), h_pids.data(),
                    h_sp.data(), h_off.data(), h_cl.data(), B, cur_off, max_cl, gen_stream, 0);
                for (int b = 0; b < B; b++) kv_synced[b] += h_cl[b];
            }
        }
        if (did_sync) {
            const auto& c = m->cfg;
            launch_llm_rmsnorm_fwd(h_last, nullptr, tmp_h, m->final_norm, B, c.hidden_size, c.rms_norm_eps, gen_stream, c.norm_add_one);
            m->be->linear_fwd(h_last, m->lm_head, logits, B, c.vocab_size, c.hidden_size, gen_stream);
        }

        // 2. Initialize per-turn finished flags & per-sequence KV positions
        std::vector<unsigned char> h_fin((size_t)B, 0);
        int init_done = 0;
        for (int b = 0; b < B; b++) {
            if (ep_done[b] || kv_synced[b] >= max_T) {
                h_fin[b] = 1;
                init_done++;
            }
        }
        if (init_done >= B) {
            LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));
            return;
        }
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_finished, h_fin.data(), (size_t)B, cudaMemcpyHostToDevice, gen_stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos_b, kv_synced.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice, gen_stream));
        const uint64_t* sseeds_ptr = nullptr;
        if (slot_seeds_h) {
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_slot_seeds, slot_seeds_h, (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice, gen_stream));
            sseeds_ptr = d_slot_seeds;
        }

        DecodeStepState h_st{};
        h_st.pos = 0;
        h_st.step = 0;
        h_st.done_count = init_done;
        h_st.seed = seed;
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_state, &h_st, sizeof(DecodeStepState), cudaMemcpyHostToDevice, gen_stream));

        // Sample step 0 from logits produced by prefill_append_chunk (d_state->step stays 0 so first advance sets it to 1!)
        llm_sample_logits_kernel<<<B, 256, 0, gen_stream>>>(
            d_cur, d_out_tokens, nullptr, d_finished, &d_state->done_count,
            logits, B, m->cfg.vocab_size, temperature, top_k, top_p,
            seed, &d_state->seed, 0, &d_state->step, max_turn_tokens, eos_token_id, sseeds_ptr);

        // Capture/reuse full-layer Multi-Turn CUDA Graph (all L layers + LM head + advance + sample)
        bool do_lora = m->lora_cfg.enabled() && !m->bypass_lora;
        bool has_ss = (sseeds_ptr != nullptr);
        bool can_graph = use_decode_graph && (max_turn_tokens > 1);
        if (can_graph) {
            bool need_capture = (mt_decode_graph == nullptr) || mt_g_B != B || mt_g_max_turn != max_turn_tokens
                || mt_g_top_k != top_k || mt_g_eos != eos_token_id || mt_g_temp != temperature
                || mt_g_top_p != top_p || mt_g_do_lora != do_lora || mt_g_has_slot_seeds != has_ss;
            if (need_capture) {
                if (mt_decode_graph) { cudaGraphExecDestroy(mt_decode_graph); mt_decode_graph = nullptr; }
                warmup_fp8_decode_plans(B);
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));
                cudaGraph_t g = nullptr;
                LLM_CUDA_CHECK(cudaStreamBeginCapture(gen_stream, cudaStreamCaptureModeRelaxed));
                decode_step(d_cur, B, 0, gen_stream, nullptr, nullptr, d_pos_b, d_finished);
                llm_mt_decode_advance_kernel<<<1, 1, 0, gen_stream>>>(d_pos_b, d_finished, d_state, B, max_T);
                llm_sample_logits_kernel<<<B, 256, 0, gen_stream>>>(
                    d_cur, d_out_tokens, nullptr, d_finished, &d_state->done_count,
                    logits, B, m->cfg.vocab_size, temperature, top_k, top_p,
                    seed, &d_state->seed, 1, &d_state->step, max_turn_tokens, eos_token_id, sseeds_ptr);
                LLM_CUDA_CHECK(cudaStreamEndCapture(gen_stream, &g));
                LLM_CUDA_CHECK(cudaGraphInstantiate(&mt_decode_graph, g, nullptr, nullptr, 0));
                LLM_CUDA_CHECK(cudaGraphDestroy(g));
                mt_g_B = B; mt_g_max_turn = max_turn_tokens; mt_g_top_k = top_k; mt_g_eos = eos_token_id;
                mt_g_temp = temperature; mt_g_top_p = top_p; mt_g_do_lora = do_lora; mt_g_has_slot_seeds = has_ss;
            }
        }

        int executed_steps = max_turn_tokens;
        for (int step = 1; step < max_turn_tokens; step++) {
            // Check EOS completion on every step (costs ~10us vs ~10-25ms per wasted 36-layer decode step!)
            if (eos_token_id >= 0 && (step == 1 || step >= 2)) {
                int h_done = 0;
                LLM_CUDA_CHECK(cudaMemcpyAsync(&h_done, &d_state->done_count, sizeof(int), cudaMemcpyDeviceToHost, gen_stream));
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));
                if (h_done >= B) {
                    executed_steps = step;
                    break;
                }
            }
            if (can_graph && mt_decode_graph) {
                LLM_CUDA_CHECK(cudaGraphLaunch(mt_decode_graph, gen_stream));
            } else {
                decode_step(d_cur, B, 0, gen_stream, nullptr, nullptr, d_pos_b, d_finished);
                llm_mt_decode_advance_kernel<<<1, 1, 0, gen_stream>>>(d_pos_b, d_finished, d_state, B, max_T);
                llm_sample_logits_kernel<<<B, 256, 0, gen_stream>>>(
                    d_cur, d_out_tokens, nullptr, d_finished, &d_state->done_count,
                    logits, B, m->cfg.vocab_size, temperature, top_k, top_p,
                    seed, &d_state->seed, 1, &d_state->step, max_turn_tokens, eos_token_id, sseeds_ptr);
            }
        }
        LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));

        std::vector<int> h_out((size_t)B * max_turn_tokens);
        LLM_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out_tokens, (size_t)B * max_turn_tokens * sizeof(int), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(kv_synced.data(), d_pos_b, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));

        for (int b = 0; b < B; b++) {
            if (h_fin[b]) continue;
            for (int s = 0; s < executed_steps; s++) {
                if ((int)traj_toks[b].size() >= max_T) break;
                int tid = h_out[(size_t)b * max_turn_tokens + s];
                out_turn_toks[b].push_back(tid);
                traj_toks[b].push_back(tid);
                if (eos_token_id >= 0 && tid == eos_token_id) break;
            }
        }
    }

    // Generate up to `max_new` tokens for a batch of prompts (B, P_len) on host.
    // Supports left-padding (`h_prompt_starts`), EOS early stopping (`eos_token_id >= 0`),
    // Top-k (`top_k > 0`), Top-p (`0 < top_p < 1`), and full-layer CUDA-Graphed decode!
    // Returns decode time in seconds.
    double generate_batch(const int* h_prompts, int B, int P_len, int max_new,
            float temperature, uint64_t seed, int* h_out_tokens, float* h_out_logprobs = nullptr,
            const int* h_prompt_starts = nullptr, int eos_token_id = -1,
            int top_k = 0, float top_p = 1.0f) {
        LLM_CHECK(B <= max_B && P_len <= pf_max_T && P_len + max_new <= max_T,
            "generate_batch exceeds generator max_B / pf_max_T / max_T");
        const int* pstarts_ptr = nullptr;
        if (h_prompt_starts) {
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_pstarts, h_prompt_starts, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, gen_stream));
            pstarts_ptr = d_pstarts;
        }
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_prompt, h_prompts, (size_t)B * P_len * sizeof(int), cudaMemcpyHostToDevice, gen_stream));
        LLM_CUDA_CHECK(cudaMemsetAsync(d_finished, 0, (size_t)B, gen_stream));

        DecodeStepState h_st;
        h_st.pos = P_len;
        h_st.step = 0;
        h_st.done_count = 0;
        h_st._pad = 0;
        h_st.seed = seed;
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_state, &h_st, sizeof(DecodeStepState), cudaMemcpyHostToDevice, gen_stream));

        float* lp_ptr = h_out_logprobs ? d_out_lp : nullptr;
        unsigned char* fin_ptr = (eos_token_id >= 0) ? d_finished : nullptr;
        int* done_ptr = (eos_token_id >= 0) ? &d_state->done_count : nullptr;

        // Prefill + step 0
        prefill(d_prompt, B, P_len, gen_stream, pstarts_ptr);
        llm_sample_logits_kernel<<<B, 256, 0, gen_stream>>>(
            d_cur, d_out_tokens, lp_ptr, fin_ptr, done_ptr,
            logits, B, m->cfg.vocab_size, temperature, top_k, top_p,
            seed, &d_state->seed, 0, &d_state->step, max_new, eos_token_id);

        // Advance step to 1 (pos stays at P_len for first decode_step!)
        h_st.pos = P_len;
        h_st.step = 1;
        LLM_CUDA_CHECK(cudaMemcpyAsync(&d_state->step, &h_st.step, sizeof(int), cudaMemcpyHostToDevice, gen_stream));

        // Ensure cached CUDA Graph matches current decode signature (reused across all GRPO steps & eval batches!)
        bool do_lora = m->lora_cfg.enabled() && !m->bypass_lora;
        bool has_ps = (pstarts_ptr != nullptr);
        bool has_lp = (lp_ptr != nullptr);
        bool can_graph = use_decode_graph && (max_new > 1);
        if (can_graph) {
            bool need_capture = (decode_graph == nullptr) || g_B != B || g_max_new != max_new
                || g_top_k != top_k || g_eos != eos_token_id || g_temp != temperature
                || g_top_p != top_p || g_has_pstarts != has_ps || g_has_lp != has_lp || g_do_lora != do_lora;
            if (need_capture) {
                if (decode_graph) { cudaGraphExecDestroy(decode_graph); decode_graph = nullptr; }
                warmup_fp8_decode_plans(B);
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));
                cudaGraph_t g = nullptr;
                LLM_CUDA_CHECK(cudaStreamBeginCapture(gen_stream, cudaStreamCaptureModeRelaxed));
                decode_step(d_cur, B, P_len, gen_stream, pstarts_ptr, &d_state->pos);
                llm_sample_logits_kernel<<<B, 256, 0, gen_stream>>>(
                    d_cur, d_out_tokens, lp_ptr, fin_ptr, done_ptr,
                    logits, B, m->cfg.vocab_size, temperature, top_k, top_p,
                    seed, &d_state->seed, 1, &d_state->step, max_new, eos_token_id);
                llm_decode_advance_kernel<<<1, 1, 0, gen_stream>>>(d_state);
                LLM_CUDA_CHECK(cudaStreamEndCapture(gen_stream, &g));
                LLM_CUDA_CHECK(cudaGraphInstantiate(&decode_graph, g, nullptr, nullptr, 0));
                LLM_CUDA_CHECK(cudaGraphDestroy(g));
                g_B = B; g_max_new = max_new; g_top_k = top_k; g_eos = eos_token_id;
                g_temp = temperature; g_top_p = top_p; g_has_pstarts = has_ps;
                g_has_lp = has_lp; g_do_lora = do_lora;
            }
        }

        LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));
        double t0 = llm_wall_time();
        int executed_steps = max_new;
        for (int step = 1; step < max_new; step++) {
            if (eos_token_id >= 0 && (step == 1 || (step & 7) == 0)) {
                int h_done = 0;
                LLM_CUDA_CHECK(cudaMemcpyAsync(&h_done, &d_state->done_count, sizeof(int), cudaMemcpyDeviceToHost, gen_stream));
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));
                if (h_done >= B) {
                    executed_steps = step;
                    break;
                }
            }
            if (can_graph && decode_graph) {
                LLM_CUDA_CHECK(cudaGraphLaunch(decode_graph, gen_stream));
            } else {
                decode_step(d_cur, B, P_len + step - 1, gen_stream, pstarts_ptr, &d_state->pos);
                llm_sample_logits_kernel<<<B, 256, 0, gen_stream>>>(
                    d_cur, d_out_tokens, lp_ptr, fin_ptr, done_ptr,
                    logits, B, m->cfg.vocab_size, temperature, top_k, top_p,
                    seed, &d_state->seed, step, &d_state->step, max_new, eos_token_id);
                llm_decode_advance_kernel<<<1, 1, 0, gen_stream>>>(d_state);
            }
        }
        LLM_CUDA_CHECK(cudaStreamSynchronize(gen_stream));
        double dt = llm_wall_time() - t0;

        LLM_CUDA_CHECK(cudaMemcpy(h_out_tokens, d_out_tokens, (size_t)B * max_new * sizeof(int), cudaMemcpyDeviceToHost));
        if (h_out_logprobs) {
            LLM_CUDA_CHECK(cudaMemcpy(h_out_logprobs, d_out_lp, (size_t)B * max_new * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (executed_steps < max_new) {
            for (int b = 0; b < B; b++) {
                for (int s = executed_steps; s < max_new; s++) {
                    h_out_tokens[b * max_new + s] = eos_token_id;
                    if (h_out_logprobs) h_out_logprobs[b * max_new + s] = 0.0f;
                }
            }
        }
        return dt;
    }

    void free_all() {
        if (decode_graph) { cudaGraphExecDestroy(decode_graph); decode_graph = nullptr; }
        if (mt_decode_graph) { cudaGraphExecDestroy(mt_decode_graph); mt_decode_graph = nullptr; }
        if (gen_stream) { cudaStreamDestroy(gen_stream); gen_stream = nullptr; }
        pf_gdn_sc.free_all();
        alloc.free_all();
    }
};
