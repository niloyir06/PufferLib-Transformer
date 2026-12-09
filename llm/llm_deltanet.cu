#pragma once
#include "llm_kernels.cu"

// ============================================================================
// Qwen3.5 Gated DeltaNet Linear Attention Engine (FP32 & BF16)
//   1. Causal Depthwise 1D Conv + SiLU (k=4, doc_id-aware training + state-cached rollout)
//   2. QK L2-Norm + beta=sigmoid(b) + g=-exp(A_log)*softplus(a+dt_bias) (fwd & bwd)
//   3. Exact Chunkwise WY/UT Gated Delta-Rule (C=64, doc_id-aware fwd & analytical bwd)
//   4. Fused Recurrent Gated Delta-Rule (T=1 CUDA-Graph decode & varlen prefill-append)
//   5. Qwen3_5RMSNormGated (w * rmsnorm(o) * silu(z), fwd & bwd)
// ============================================================================

static constexpr int LLM_GDN_CHUNK = 64;

// Helper: numerically stable softplus and sigmoid
__device__ __forceinline__ float llm_softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float llm_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ----------------------------------------------------------------------------
// 1. Causal Depthwise 1D Conv + SiLU (k = 4)
// ----------------------------------------------------------------------------

// Training forward: x (B, T, C), w (C, 4) -> y (B, T, C). Zero-pads across doc_ids boundaries!
__global__ void llm_gdn_conv1d_silu_fwd_kernel(
        llm_t* __restrict__ y,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        const int* __restrict__ doc_ids,
        int B, int T, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * T * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    long bt = idx / C;
    int t = (int)(bt % T);
    int b = (int)(bt / T);

    int d_cur = doc_ids ? doc_ids[bt] : 0;
    if (d_cur < 0) {
        y[idx] = llm_from_f32(0.0f);
        return;
    }

    const llm_t* wc = w + (long)c * 4;
    float u = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int st = t - (3 - j);
        if (st >= 0) {
            long sbt = (long)b * T + st;
            if (!doc_ids || doc_ids[sbt] == d_cur) {
                u += llm_to_f32(x[sbt * C + c]) * llm_to_f32(wc[j]);
            }
        }
    }
    float s = llm_sigmoid_f32(u);
    y[idx] = llm_from_f32(u * s);
}

// Training backward Step 1: dy -> du (in-place or into d_conv_pre), recomputing u from x & w
__global__ void llm_gdn_conv1d_silu_bwd_du_kernel(
        llm_t* __restrict__ du_out,
        const llm_t* __restrict__ dy,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        const int* __restrict__ doc_ids,
        int B, int T, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * T * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    long bt = idx / C;
    int t = (int)(bt % T);
    int b = (int)(bt / T);

    int d_cur = doc_ids ? doc_ids[bt] : 0;
    if (d_cur < 0) {
        du_out[idx] = llm_from_f32(0.0f);
        return;
    }
    const llm_t* wc = w + (long)c * 4;
    float u = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int st = t - (3 - j);
        if (st >= 0) {
            long sbt = (long)b * T + st;
            if (!doc_ids || doc_ids[sbt] == d_cur) {
                u += llm_to_f32(x[sbt * C + c]) * llm_to_f32(wc[j]);
            }
        }
    }
    float s = llm_sigmoid_f32(u);
    float dsilu = s * (1.0f + u * (1.0f - s));
    du_out[idx] = llm_from_f32(llm_to_f32(dy[idx]) * dsilu);
}

// Training backward Step 2a: du -> dx (zero atomics!)
__global__ void llm_gdn_conv1d_bwd_dx_kernel(
        llm_t* __restrict__ dx,
        const llm_t* __restrict__ du,
        const llm_t* __restrict__ w,
        const int* __restrict__ doc_ids,
        int B, int T, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * T * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    long bt = idx / C;
    int t = (int)(bt % T);
    int b = (int)(bt / T);

    int d_cur = doc_ids ? doc_ids[bt] : 0;
    if (d_cur < 0) {
        dx[idx] = llm_from_f32(0.0f);
        return;
    }
    const llm_t* wc = w + (long)c * 4;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int dt = t + (3 - j);
        if (dt < T) {
            long dbt = (long)b * T + dt;
            if (!doc_ids || doc_ids[dbt] == d_cur) {
                acc += llm_to_f32(du[dbt * C + c]) * llm_to_f32(wc[j]);
            }
        }
    }
    dx[idx] = llm_from_f32(acc);
}

// Training backward Step 2b: deterministic zero-atomic dw_f32[c, 0..3] (1 warp per channel c!)
__global__ void llm_gdn_conv1d_bwd_dw_kernel(
        float* __restrict__ dw_f32,
        const llm_t* __restrict__ du,
        const llm_t* __restrict__ x,
        const int* __restrict__ doc_ids,
        int B, int T, int C) {
    int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (c >= C) return;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    long N = (long)B * T;
    for (long bt = lane; bt < N; bt += 32) {
        int d_cur = doc_ids ? doc_ids[bt] : 0;
        if (d_cur < 0) continue;
        int t = (int)(bt % T);
        int b = (int)(bt / T);
        float duv = llm_to_f32(du[bt * C + c]);
        if (t >= 3) {
            long s0 = (long)b * T + (t - 3);
            if (!doc_ids || doc_ids[s0] == d_cur) g0 += duv * llm_to_f32(x[s0 * C + c]);
        }
        if (t >= 2) {
            long s1 = (long)b * T + (t - 2);
            if (!doc_ids || doc_ids[s1] == d_cur) g1 += duv * llm_to_f32(x[s1 * C + c]);
        }
        if (t >= 1) {
            long s2 = (long)b * T + (t - 1);
            if (!doc_ids || doc_ids[s2] == d_cur) g2 += duv * llm_to_f32(x[s2 * C + c]);
        }
        g3 += duv * llm_to_f32(x[bt * C + c]);
    }
    g0 = llm_warp_sum(g0);
    g1 = llm_warp_sum(g1);
    g2 = llm_warp_sum(g2);
    g3 = llm_warp_sum(g3);
    if (lane == 0) {
        dw_f32[(long)c * 4 + 0] += g0;
        dw_f32[(long)c * 4 + 1] += g1;
        dw_f32[(long)c * 4 + 2] += g2;
        dw_f32[(long)c * 4 + 3] += g3;
    }
}

// Inference decode (T=1): updates conv_state (B, C, 3) in place and writes y (B, C)!
__global__ void llm_gdn_conv1d_silu_decode_kernel(
        llm_t* __restrict__ y,
        llm_t* __restrict__ conv_state,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        int B, int C,
        const unsigned char* __restrict__ finished = nullptr) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    int b = (int)(idx / C);
    if (finished && finished[b]) return;

    llm_t* st = conv_state + ((long)b * C + c) * 3;
    float s0 = llm_to_f32(st[0]);
    float s1 = llm_to_f32(st[1]);
    float s2 = llm_to_f32(st[2]);
    float xcur = llm_to_f32(x[idx]);
    const llm_t* wc = w + (long)c * 4;
    float u = s0 * llm_to_f32(wc[0]) + s1 * llm_to_f32(wc[1]) + s2 * llm_to_f32(wc[2]) + xcur * llm_to_f32(wc[3]);
    st[0] = llm_from_f32(s1);
    st[1] = llm_from_f32(s2);
    st[2] = llm_from_f32(xcur);
    y[idx] = llm_from_f32(u * llm_sigmoid_f32(u));
}

// Inference ragged varlen prefill-append: updates conv_state[slot, c, 0..2] in registers across slot_len[b]!
__global__ void llm_gdn_conv1d_silu_varlen_append_kernel(
        llm_t* __restrict__ y,
        llm_t* __restrict__ conv_state,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        const int* __restrict__ slot_off,
        const int* __restrict__ slot_len,
        int B, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    int b = (int)(idx / C);
    int len = slot_len[b];
    if (len <= 0) return;
    int off = slot_off[b];

    llm_t* st = conv_state + ((long)b * C + c) * 3;
    float s0 = llm_to_f32(st[0]);
    float s1 = llm_to_f32(st[1]);
    float s2 = llm_to_f32(st[2]);
    const llm_t* wc = w + (long)c * 4;
    float w0 = llm_to_f32(wc[0]), w1 = llm_to_f32(wc[1]), w2 = llm_to_f32(wc[2]), w3 = llm_to_f32(wc[3]);
    for (int t = 0; t < len; t++) {
        long row = (long)(off + t) * C + c;
        float xcur = llm_to_f32(x[row]);
        float u = s0 * w0 + s1 * w1 + s2 * w2 + xcur * w3;
        s0 = s1; s1 = s2; s2 = xcur;
        y[row] = llm_from_f32(u * llm_sigmoid_f32(u));
    }
    st[0] = llm_from_f32(s0);
    st[1] = llm_from_f32(s1);
    st[2] = llm_from_f32(s2);
}

// ----------------------------------------------------------------------------
// 2. QK L2-Norm + Gate Prep (beta, g) — Training Fwd & Bwd
// ----------------------------------------------------------------------------

// Unpacks conv_out (B*T, 2*nk*dk + nv*dv) and ba (B*T, 2*nv) into FP32 padded-T tensors:
//   Q (B, nv, T_pad, dk), K (B, nv, T_pad, dk), V (B, nv, T_pad, dv),
//   beta (B, nv, T_pad), g (B, nv, T_pad)
// 1 warp per (b, vh, t) head-token!
__global__ void llm_gdn_prep_fwd_kernel(
        float* __restrict__ Q_f32,
        float* __restrict__ K_f32,
        float* __restrict__ V_f32,
        float* __restrict__ beta_f32,
        float* __restrict__ g_f32,
        const llm_t* __restrict__ conv_out,
        const llm_t* __restrict__ ba,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nk, int nv, int dk, int dv) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total_warps = (long)B * nv * T_pad;
    if (warp_id >= total_warps) return;

    int t = warp_id % T_pad;
    int bvh = warp_id / T_pad;
    int vh = bvh % nv;
    int b = bvh / nv;

    long qk_off = ((long)bvh * T_pad + t) * dk;
    long v_off  = ((long)bvh * T_pad + t) * dv;
    long sc_off = (long)bvh * T_pad + t;

    bool pad_tok = (t >= T) || (doc_ids != nullptr && doc_ids[(long)b * T + t] < 0);
    if (pad_tok) {
        for (int i = lane; i < dk; i += 32) { Q_f32[qk_off + i] = 0.0f; K_f32[qk_off + i] = 0.0f; }
        for (int i = lane; i < dv; i += 32) V_f32[v_off + i] = 0.0f;
        if (lane == 0) { beta_f32[sc_off] = 0.0f; g_f32[sc_off] = 0.0f; }
        return;
    }

    int v_per_k = nv / nk;
    int kh = vh / v_per_k;
    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;
    long bt = (long)b * T + t;

    const llm_t* row = conv_out + bt * conv_dim;
    const llm_t* q_src = row + (long)kh * dk;
    const llm_t* k_src = row + key_dim + (long)kh * dk;
    const llm_t* v_src = row + 2 * key_dim + (long)vh * dv;

    float sq = 0.0f, sk = 0.0f;
    for (int i = lane; i < dk; i += 32) {
        float qv = llm_to_f32(q_src[i]);
        float kv = llm_to_f32(k_src[i]);
        sq += qv * qv;
        sk += kv * kv;
    }
    float inv_q = rsqrtf(llm_warp_sum(sq) + 1e-6f) * rsqrtf((float)dk);
    float inv_k = rsqrtf(llm_warp_sum(sk) + 1e-6f);
    for (int i = lane; i < dk; i += 32) {
        Q_f32[qk_off + i] = llm_to_f32(q_src[i]) * inv_q;
        K_f32[qk_off + i] = llm_to_f32(k_src[i]) * inv_k;
    }
    for (int i = lane; i < dv; i += 32) {
        V_f32[v_off + i] = llm_to_f32(v_src[i]);
    }
    if (lane == 0) {
        float b_val = llm_to_f32(ba[bt * (2 * nv) + vh]);
        float a_val = llm_to_f32(ba[bt * (2 * nv) + nv + vh]);
        beta_f32[sc_off] = llm_sigmoid_f32(b_val);
        g_f32[sc_off] = -expf(A_log[vh]) * llm_softplus_f32(a_val + dt_bias[vh]);
    }
}

// Backward of QK L2-Norm + head repeat + beta/g prep -> d_conv_out, d_ba, d_A_log, d_dt_bias
// 1 warp per (b, kh, t) for Q/K (reduces over v_per_k V-heads cleanly with zero atomics!)
__global__ void llm_gdn_prep_bwd_qk_kernel(
        llm_t* __restrict__ d_conv_out,
        const float* __restrict__ dQ_f32,
        const float* __restrict__ dK_f32,
        const llm_t* __restrict__ conv_out,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nk, int nv, int dk, int dv) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total_warps = (long)B * nk * T;
    if (warp_id >= total_warps) return;

    int t = warp_id % T;
    int bkh = warp_id / T;
    int kh = bkh % nk;
    int b = bkh / nk;
    long bt = (long)b * T + t;

    int v_per_k = nv / nk;
    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;

    llm_t* dq_dst = d_conv_out + bt * conv_dim + (long)kh * dk;
    llm_t* dk_dst = d_conv_out + bt * conv_dim + key_dim + (long)kh * dk;
    if (doc_ids != nullptr && doc_ids[bt] < 0) {
        for (int i = lane; i < dk; i += 32) { dq_dst[i] = llm_from_f32(0.0f); dk_dst[i] = llm_from_f32(0.0f); }
        return;
    }

    const llm_t* q_src = conv_out + bt * conv_dim + (long)kh * dk;
    const llm_t* k_src = conv_out + bt * conv_dim + key_dim + (long)kh * dk;

    float sq = 0.0f, sk = 0.0f, dot_q = 0.0f, dot_k = 0.0f;
    for (int i = lane; i < dk; i += 32) {
        float qv = llm_to_f32(q_src[i]);
        float kv = llm_to_f32(k_src[i]);
        sq += qv * qv;
        sk += kv * kv;
        float dq_sum = 0.0f, dk_sum = 0.0f;
        for (int r = 0; r < v_per_k; r++) {
            int vh = kh * v_per_k + r;
            long off = (((long)b * nv + vh) * T_pad + t) * dk + i;
            dq_sum += dQ_f32[off];
            dk_sum += dK_f32[off];
        }
        dot_q += dq_sum * qv;
        dot_k += dk_sum * kv;
    }
    sq = llm_warp_sum(sq);
    sk = llm_warp_sum(sk);
    dot_q = llm_warp_sum(dot_q);
    dot_k = llm_warp_sum(dot_k);

    float rq = rsqrtf(sq + 1e-6f);
    float rk = rsqrtf(sk + 1e-6f);
    float q_sc = rsqrtf((float)dk);
    float rq_s = rq * q_sc;
    float rq3_dot = rq_s * (rq * rq) * dot_q;
    float rk3_dot = rk * (rk * rk) * dot_k;

    for (int i = lane; i < dk; i += 32) {
        float qv = llm_to_f32(q_src[i]);
        float kv = llm_to_f32(k_src[i]);
        float dq_sum = 0.0f, dk_sum = 0.0f;
        for (int r = 0; r < v_per_k; r++) {
            int vh = kh * v_per_k + r;
            long off = (((long)b * nv + vh) * T_pad + t) * dk + i;
            dq_sum += dQ_f32[off];
            dk_sum += dK_f32[off];
        }
        dq_dst[i] = llm_from_f32(rq_s * dq_sum - rq3_dot * qv);
        dk_dst[i] = llm_from_f32(rk * dk_sum - rk3_dot * kv);
    }
}

// Backward copy of dV_f32 -> d_conv_out V slice + d_ba (beta & a)
__global__ void llm_gdn_prep_bwd_v_ba_kernel(
        llm_t* __restrict__ d_conv_out,
        llm_t* __restrict__ d_ba,
        const float* __restrict__ dV_f32,
        const float* __restrict__ d_beta_f32,
        const float* __restrict__ d_g_f32,
        const llm_t* __restrict__ ba,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nk, int nv, int dk, int dv) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total_warps = (long)B * nv * T;
    if (warp_id >= total_warps) return;

    int t = warp_id % T;
    int bvh = warp_id / T;
    int vh = bvh % nv;
    int b = bvh / nv;
    long bt = (long)b * T + t;

    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;
    llm_t* dv_dst = d_conv_out + bt * conv_dim + 2 * key_dim + (long)vh * dv;

    if (doc_ids != nullptr && doc_ids[bt] < 0) {
        for (int i = lane; i < dv; i += 32) dv_dst[i] = llm_from_f32(0.0f);
        if (lane == 0) {
            d_ba[bt * (2 * nv) + vh] = llm_from_f32(0.0f);
            d_ba[bt * (2 * nv) + nv + vh] = llm_from_f32(0.0f);
        }
        return;
    }

    long v_off = ((long)bvh * T_pad + t) * dv;
    for (int i = lane; i < dv; i += 32) dv_dst[i] = llm_from_f32(dV_f32[v_off + i]);
    if (lane == 0) {
        long sc_off = (long)bvh * T_pad + t;
        float b_val = llm_to_f32(ba[bt * (2 * nv) + vh]);
        float a_val = llm_to_f32(ba[bt * (2 * nv) + nv + vh]);
        float sig_b = llm_sigmoid_f32(b_val);
        float u = a_val + dt_bias[vh];
        float A = expf(A_log[vh]);
        d_ba[bt * (2 * nv) + vh]      = llm_from_f32(d_beta_f32[sc_off] * sig_b * (1.0f - sig_b));
        d_ba[bt * (2 * nv) + nv + vh] = llm_from_f32(d_g_f32[sc_off] * (-A * llm_sigmoid_f32(u)));
    }
}

// Deterministic zero-atomic reduction for d_A_log[vh] and d_dt_bias[vh] (1 warp per V-head!)
__global__ void llm_gdn_bwd_alog_dtbias_kernel(
        float* __restrict__ d_A_log,
        float* __restrict__ d_dt_bias,
        const float* __restrict__ d_g_f32,
        const llm_t* __restrict__ ba,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv) {
    int vh = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (vh >= nv) return;

    float A = expf(A_log[vh]);
    float dtb = dt_bias[vh];
    float acc_a = 0.0f, acc_dt = 0.0f;
    long BT = (long)B * T;
    for (long bt = lane; bt < BT; bt += 32) {
        if (doc_ids != nullptr && doc_ids[bt] < 0) continue;
        int b = (int)(bt / T), t = (int)(bt % T);
        float dg = d_g_f32[((long)b * nv + vh) * T_pad + t];
        float u = llm_to_f32(ba[bt * (2 * nv) + nv + vh]) + dtb;
        acc_a  += dg * (-A * llm_softplus_f32(u));
        acc_dt += dg * (-A * llm_sigmoid_f32(u));
    }
    acc_a = llm_warp_sum(acc_a);
    acc_dt = llm_warp_sum(acc_dt);
    if (lane == 0) {
        if (d_A_log)   d_A_log[vh]   += acc_a;
        if (d_dt_bias) d_dt_bias[vh] += acc_dt;
    }
}

// ----------------------------------------------------------------------------
// 3. Exact Chunkwise WY/UT Gated Delta-Rule (C = 64, doc_id-aware Fwd & Bwd)
// ----------------------------------------------------------------------------

// Workspace buffers for chunkwise WY/UT Gated DeltaNet (shared across layers — 1 copy in model!)
struct LLMGDNChunkScratch {
    LLMAllocator alloc;
    float *Q = nullptr, *K = nullptr, *V = nullptr;       // (B, nv, T_pad, dk/dv)
    float *beta = nullptr, *g = nullptr, *G = nullptr;    // (B, nv, T_pad)
    float *chunk_decay = nullptr;                         // (B, nv, NC)
    float *k_beta = nullptr, *v_beta = nullptr;           // (B, nv, T_pad, dk/dv)
    float *k_beta_g = nullptr, *q_g = nullptr, *k_g = nullptr; // (B, nv, T_pad, dk)
    float *L_ut = nullptr, *M_inv = nullptr, *A_qk = nullptr;  // (B, nv, NC, 64, 64)
    float *U = nullptr, *W = nullptr, *v_new = nullptr;   // (B, nv, T_pad, dv/dk/dv)
    float *O = nullptr;                                   // (B, nv, T_pad, dv)
    float *S_ckpt = nullptr;                              // (B, nv, NC, dk, dv)
    float *S_cur = nullptr;                               // (B, nv, dk, dv)
    // Backward scratch (only allocated when training!)
    float *dO = nullptr, *dS = nullptr;                   // (B, nv, T_pad, dv) & (B, nv, dk, dv)
    float *d_q_g = nullptr, *d_k_g = nullptr, *d_w = nullptr; // (B, nv, T_pad, dk)
    float *d_v_new = nullptr, *d_v_beta = nullptr;        // (B, nv, T_pad, dv)
    float *d_k_beta_g = nullptr, *d_k_beta = nullptr;     // (B, nv, T_pad, dk)
    float *d_L_ut = nullptr, *d_A_qk = nullptr;           // (B, nv, NC, 64, 64)
    float *d_chunk_decay = nullptr;                       // (B, nv, NC)
    float *dQ = nullptr, *dK = nullptr, *dV = nullptr;    // (B, nv, T_pad, dk/dv)
    float *d_beta = nullptr, *d_g = nullptr;              // (B, nv, T_pad)

    int cap_B = 0, cap_T_pad = 0, cap_nv = 0, cap_dk = 0, cap_dv = 0;

    void init(int B, int T, int nv, int dk, int dv, bool for_training) {
        cap_B = B;
        cap_T_pad = ((T + LLM_GDN_CHUNK - 1) / LLM_GDN_CHUNK) * LLM_GDN_CHUNK;
        cap_nv = nv; cap_dk = dk; cap_dv = dv;
        size_t BNV = (size_t)B * nv;
        size_t NC = (size_t)(cap_T_pad / LLM_GDN_CHUNK);
        size_t BT = BNV * cap_T_pad;
        size_t CC = BNV * NC * LLM_GDN_CHUNK * LLM_GDN_CHUNK;

        alloc.reg(&Q, BT * dk);
        alloc.reg(&K, BT * dk);
        alloc.reg(&V, BT * dv);
        alloc.reg(&beta, BT);
        alloc.reg(&g, BT);
        alloc.reg(&G, BT);
        alloc.reg(&chunk_decay, BNV * NC);
        alloc.reg(&k_beta, BT * dk);
        alloc.reg(&v_beta, BT * dv);
        alloc.reg(&k_beta_g, BT * dk);
        alloc.reg(&q_g, BT * dk);
        alloc.reg(&k_g, BT * dk);
        alloc.reg(&L_ut, CC);
        alloc.reg(&M_inv, CC);
        alloc.reg(&A_qk, CC);
        alloc.reg(&U, BT * dv);
        alloc.reg(&W, BT * dk);
        alloc.reg(&v_new, BT * dv);
        alloc.reg(&O, BT * dv);
        alloc.reg(&S_cur, BNV * dk * dv);
        if (for_training) {
            alloc.reg(&S_ckpt, BNV * NC * dk * dv);
            alloc.reg(&dO, BT * dv);
            alloc.reg(&dS, BNV * dk * dv);
            alloc.reg(&d_q_g, BT * dk);
            alloc.reg(&d_k_g, BT * dk);
            alloc.reg(&d_w, BT * dk);
            alloc.reg(&d_v_new, BT * dv);
            alloc.reg(&d_v_beta, BT * dv);
            alloc.reg(&d_k_beta_g, BT * dk);
            alloc.reg(&d_k_beta, BT * dk);
            alloc.reg(&d_L_ut, CC);
            alloc.reg(&d_A_qk, CC);
            alloc.reg(&d_chunk_decay, BNV * NC);
            alloc.reg(&dQ, BT * dk);
            alloc.reg(&dK, BT * dk);
            alloc.reg(&dV, BT * dv);
            alloc.reg(&d_beta, BT);
            alloc.reg(&d_g, BT);
        }
        alloc.allocate(true);
    }

    void free_all() { alloc.free_all(); }
};

// Device helper: returns document id of token t in batch b, treating out-of-range as -1 always, else 0 when doc_ids==null.
__device__ __forceinline__ int llm_gdn_doc_at(const int* doc_ids, int b, int T, int t) {
    if (t < 0 || t >= T) return -1;
    if (doc_ids == nullptr) return 0;
    return doc_ids[(long)b * T + t];
}

// Compute G (per-chunk doc-aware cumsum of g), chunk_decay, k_beta, v_beta, k_beta_g, q_g, k_g.
// Grid: B * nv * NC blocks, Block: 64 threads (1 thread per token i in chunk c!).
__global__ void llm_gdn_chunk_prep_kernel(
        float* __restrict__ G_out,
        float* __restrict__ chunk_decay_out,
        float* __restrict__ k_beta_out,
        float* __restrict__ v_beta_out,
        float* __restrict__ k_beta_g_out,
        float* __restrict__ q_g_out,
        float* __restrict__ k_g_out,
        const float* __restrict__ Q,
        const float* __restrict__ K,
        const float* __restrict__ V,
        const float* __restrict__ beta,
        const float* __restrict__ g,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv, int dk, int dv, int has_init_state) {
    constexpr int C = LLM_GDN_CHUNK;
    int NC = T_pad / C;
    int cid = blockIdx.x;
    int c = cid % NC;
    int bvh = cid / NC;
    int b = bvh / nv;
    int i = threadIdx.x; // 0..63

    __shared__ int s_doc[C];
    __shared__ float s_g[C];
    __shared__ float s_G[C];
    __shared__ uint8_t s_from_prev[C];
    __shared__ uint8_t s_to_end[C];

    int t = c * C + i;
    long sc_idx = (long)bvh * T_pad + t;
    s_doc[i] = llm_gdn_doc_at(doc_ids, b, T, t);
    s_g[i] = g[sc_idx];
    __syncthreads();

    if (i == 0) {
        int prev_d = (c > 0) ? llm_gdn_doc_at(doc_ids, b, T, c * C - 1) : (has_init_state ? 0 : -1);
        float acc = 0.0f;
        for (int k = 0; k < C; k++) {
            int dk_id = s_doc[k];
            if (dk_id < 0) {
                acc = 0.0f;
                s_G[k] = 0.0f;
                s_from_prev[k] = 0;
            } else {
                if (k == 0 || dk_id != s_doc[k - 1]) acc = s_g[k];
                else acc += s_g[k];
                s_G[k] = acc;
                s_from_prev[k] = (k == 0) ? (uint8_t)(dk_id == prev_d) : (uint8_t)(s_from_prev[k - 1] && dk_id == s_doc[k - 1]);
            }
        }
        int last_d = s_doc[C - 1];
        for (int k = C - 1; k >= 0; k--) {
            if (last_d < 0) s_to_end[k] = 0;
            else if (k == C - 1) s_to_end[k] = 1;
            else s_to_end[k] = (uint8_t)(s_to_end[k + 1] && s_doc[k] == last_d);
        }
        chunk_decay_out[cid] = (s_from_prev[C - 1] && last_d >= 0) ? expf(s_G[C - 1]) : 0.0f;
    }
    __syncthreads();

    float Gi = s_G[i];
    G_out[sc_idx] = Gi;
    float bi = beta[sc_idx];
    float eg_prev = s_from_prev[i] ? expf(Gi) : 0.0f;
    float eg_end  = s_to_end[i]    ? expf(s_G[C - 1] - Gi) : 0.0f;

    long qk_off = sc_idx * dk;
    for (int d = 0; d < dk; d++) {
        float kv = K[qk_off + d];
        float qv = Q[qk_off + d];
        float kb = kv * bi;
        k_beta_out[qk_off + d]   = kb;
        k_beta_g_out[qk_off + d] = kb * eg_prev;
        q_g_out[qk_off + d]      = qv * eg_prev;
        k_g_out[qk_off + d]      = kv * eg_end;
    }
    long v_off = sc_idx * dv;
    for (int d = 0; d < dv; d++) {
        v_beta_out[v_off + d] = V[v_off + d] * bi;
    }
}

// Mask L_ut (strict lower) & A_qk (lower incl.) with exp(G[i]-G[j]) & same_doc, and invert (I + L_ut) -> M_inv!
// Grid: B * nv * NC blocks, Block: 64 threads.
__global__ void llm_gdn_chunk_ut_invert_kernel(
        float* __restrict__ L_ut,
        float* __restrict__ M_inv,
        float* __restrict__ A_qk,
        const float* __restrict__ G,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv) {
    constexpr int C = LLM_GDN_CHUNK;
    int NC = T_pad / C;
    int cid = blockIdx.x;
    int c = cid % NC;
    int bvh = cid / NC;
    int b = bvh / nv;
    int tid = threadIdx.x; // 0..63

    __shared__ int s_doc[C];
    __shared__ float s_G[C];
    __shared__ float s_L[C][C];
    __shared__ float s_Inv[C][C];

    int t = c * C + tid;
    s_doc[tid] = llm_gdn_doc_at(doc_ids, b, T, t);
    s_G[tid] = G[(long)bvh * T_pad + t];
    __syncthreads();

    long mat_base = (long)cid * C * C;
    // Mask rows: each thread tid processes column j = tid across all rows i = 0..63!
    int dj = s_doc[tid];
    float Gj = s_G[tid];
    for (int i = 0; i < C; i++) {
        int di = s_doc[i];
        bool same = (di >= 0 && di == dj);
        float decay = (same && tid <= i) ? expf(s_G[i] - Gj) : 0.0f;
        float a_val = (same && tid <= i) ? (A_qk[mat_base + i * C + tid] * decay) : 0.0f;
        float l_val = (same && tid < i)  ? (L_ut[mat_base + i * C + tid] * decay) : 0.0f;
        A_qk[mat_base + i * C + tid] = a_val;
        L_ut[mat_base + i * C + tid] = l_val;
        s_L[i][tid] = l_val;
        s_Inv[i][tid] = (i == tid) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Forward substitution for (I + L) * M_inv = I:
    // For row i = 1..63, thread j (= tid) solves M_inv[i, j] = -sum_{m=j..i-1} L[i, m] * M_inv[m, j]
    for (int i = 1; i < C; i++) {
        if (tid < i) {
            float sum = 0.0f;
            for (int m = tid; m < i; m++) {
                sum += s_L[i][m] * s_Inv[m][tid];
            }
            s_Inv[i][tid] = -sum;
        }
        __syncthreads();
    }

    for (int i = 0; i < C; i++) {
        M_inv[mat_base + i * C + tid] = s_Inv[i][tid];
    }
}

// Scale each head's (dk x dv) state matrix S[bh] by chunk_decay[bh * NC + c]
__global__ void llm_gdn_scale_state_kernel(
        float* __restrict__ S,
        const float* __restrict__ chunk_decay,
        int BNV, int NC, int c, int dkd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)BNV * dkd;
    if (idx >= total) return;
    int bh = (int)(idx / dkd);
    S[idx] *= chunk_decay[(long)bh * NC + c];
}

// Copy state slice S_cur (BNV, dkd) -> S_ckpt[bh, c, :] (BNV, NC, dkd)
__global__ void llm_gdn_save_state_ckpt_kernel(
        float* __restrict__ S_ckpt,
        const float* __restrict__ S_cur,
        int BNV, int NC, int c, int dkd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)BNV * dkd;
    if (idx >= total) return;
    int bh = (int)(idx / dkd);
    int off = (int)(idx % dkd);
    S_ckpt[((long)bh * NC + c) * dkd + off] = S_cur[idx];
}

// Copy U[bh, c] -> v_new[bh, c] (one chunk across all BNV heads)
__global__ void llm_gdn_copy_chunk_kernel(
        float* __restrict__ dst, const float* __restrict__ src,
        int BNV, int T_pad, int c, int dv) {
    constexpr int C = LLM_GDN_CHUNK;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long chunk_elems = (long)C * dv;
    long total = (long)BNV * chunk_elems;
    if (idx >= total) return;
    int bh = (int)(idx / chunk_elems);
    long rem = idx % chunk_elems;
    long off = ((long)bh * T_pad + (long)c * C) * dv + rem;
    dst[off] = src[off];
}

// Compute d_chunk_decay[bh, c] = sum_{i} dS[bh, i] * S_ckpt[bh, c, i] (1 block per bh!)
__global__ void llm_gdn_dchunk_decay_kernel(
        float* __restrict__ d_chunk_decay,
        const float* __restrict__ dS,
        const float* __restrict__ S_ckpt,
        int BNV, int NC, int c, int dkd) {
    __shared__ float smem[32];
    int bh = blockIdx.x;
    if (bh >= BNV) return;
    const float* ds_p = dS + (long)bh * dkd;
    const float* s_p  = S_ckpt + ((long)bh * NC + c) * dkd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dkd; i += blockDim.x) acc += ds_p[i] * s_p[i];
    acc = llm_block_sum(acc, smem);
    if (threadIdx.x == 0) d_chunk_decay[(long)bh * NC + c] = acc;
}

// Clean 2-phase dG accumulation + pairwise decay scaling of d_L_ut & d_A_qk (zero overwrite hazard!)
__global__ void llm_gdn_chunk_bwd_dg_and_scale_kernel(
        float* __restrict__ d_L_ut,
        float* __restrict__ d_A_qk,
        float* __restrict__ d_g_out,
        const float* __restrict__ L_ut,
        const float* __restrict__ A_qk,
        const float* __restrict__ G,
        const float* __restrict__ chunk_decay,
        const float* __restrict__ d_chunk_decay,
        const float* __restrict__ d_q_g,
        const float* __restrict__ q_g,
        const float* __restrict__ d_k_g,
        const float* __restrict__ k_g,
        const float* __restrict__ d_k_beta_g,
        const float* __restrict__ k_beta_g,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv, int dk, int has_init_state) {
    constexpr int C = LLM_GDN_CHUNK;
    int NC = T_pad / C;
    int cid = blockIdx.x;
    int c = cid % NC;
    int bvh = cid / NC;
    int b = bvh / nv;
    int i = threadIdx.x; // 0..63

    __shared__ int s_doc[C];
    __shared__ float s_G[C];
    __shared__ float s_dG[C];
    __shared__ uint8_t s_from_prev[C];
    __shared__ uint8_t s_to_end[C];

    int t = c * C + i;
    long sc_idx = (long)bvh * T_pad + t;
    s_doc[i] = llm_gdn_doc_at(doc_ids, b, T, t);
    s_G[i] = G[sc_idx];
    __syncthreads();

    if (i == 0) {
        int prev_d = (c > 0) ? llm_gdn_doc_at(doc_ids, b, T, c * C - 1) : (has_init_state ? 0 : -1);
        for (int k = 0; k < C; k++) {
            int dk_id = s_doc[k];
            if (dk_id < 0) s_from_prev[k] = 0;
            else s_from_prev[k] = (k == 0) ? (uint8_t)(dk_id == prev_d) : (uint8_t)(s_from_prev[k - 1] && dk_id == s_doc[k - 1]);
        }
        int last_d = s_doc[C - 1];
        for (int k = C - 1; k >= 0; k--) {
            if (last_d < 0) s_to_end[k] = 0;
            else if (k == C - 1) s_to_end[k] = 1;
            else s_to_end[k] = (uint8_t)(s_to_end[k + 1] && s_doc[k] == last_d);
        }
    }
    __syncthreads();

    long mat_base = (long)cid * C * C;
    int di = s_doc[i];
    float Gi = s_G[i];

    // Phase 1: read unmodified d_L_ut and d_A_qk to compute exact dG[i] from BOTH row i (+) and col i (-)!
    float dG_i = 0.0f;
    for (int j = 0; j < C; j++) {
        int dj = s_doc[j];
        if (di >= 0 && di == dj) {
            if (j < i)  dG_i += d_L_ut[mat_base + i * C + j] * L_ut[mat_base + i * C + j];
            if (j <= i) dG_i += d_A_qk[mat_base + i * C + j] * A_qk[mat_base + i * C + j];
            if (j > i)  dG_i -= d_L_ut[mat_base + j * C + i] * L_ut[mat_base + j * C + i];
            if (j >= i) dG_i -= d_A_qk[mat_base + j * C + i] * A_qk[mat_base + j * C + i];
        }
    }
    // Add dG from q_g, k_beta_g, k_g, and chunk_decay!
    long qk_off = sc_idx * dk;
    float dot_q_kb = 0.0f, dot_kg = 0.0f;
    for (int d = 0; d < dk; d++) {
        dot_q_kb += d_q_g[qk_off + d] * q_g[qk_off + d]
                  + d_k_beta_g[qk_off + d] * k_beta_g[qk_off + d];
        dot_kg   += d_k_g[qk_off + d] * k_g[qk_off + d];
    }
    if (s_from_prev[i]) dG_i += dot_q_kb;
    if (s_to_end[i])    dG_i -= dot_kg;
    s_dG[i] = dG_i;
    __syncthreads();

    // Add G[C-1] contributions (from all k_g with s_to_end[k] AND from chunk_decay)!
    // And do reverse doc-aware suffix sum dG -> dg!
    if (i == 0) {
        float extra_last = 0.0f;
        for (int k = 0; k < C; k++) {
            if (s_to_end[k]) {
                long koff = ((long)bvh * T_pad + c * C + k) * dk;
                float dk_dot = 0.0f;
                for (int d = 0; d < dk; d++) dk_dot += d_k_g[koff + d] * k_g[koff + d];
                extra_last += dk_dot;
            }
        }
        if (s_from_prev[C - 1] && s_doc[C - 1] >= 0) {
            extra_last += d_chunk_decay[cid] * chunk_decay[cid];
        }
        s_dG[C - 1] += extra_last;

        // Reverse suffix sum of s_dG -> d_g (resetting at doc boundaries!)
        float suf = 0.0f;
        for (int k = C - 1; k >= 0; k--) {
            int dk_id = s_doc[k];
            if (dk_id < 0) {
                suf = 0.0f;
                d_g_out[(long)bvh * T_pad + c * C + k] = 0.0f;
            } else {
                if (k == C - 1 || dk_id != s_doc[k + 1]) suf = s_dG[k];
                else suf += s_dG[k];
                d_g_out[(long)bvh * T_pad + c * C + k] = suf;
            }
        }
    }
    __syncthreads();

    // Phase 2: now safely overwrite d_L_ut and d_A_qk with decay-scaled d_L_raw and d_A_raw!
    for (int j = 0; j < C; j++) {
        int dj = s_doc[j];
        bool same = (di >= 0 && di == dj);
        float decay = (same && j <= i) ? expf(Gi - s_G[j]) : 0.0f;
        d_L_ut[mat_base + i * C + j] = (same && j < i)  ? (d_L_ut[mat_base + i * C + j] * decay) : 0.0f;
        d_A_qk[mat_base + i * C + j] = (same && j <= i) ? (d_A_qk[mat_base + i * C + j] * decay) : 0.0f;
    }
}

// Finalize dQ, dK, dV, d_beta from chunkwise intermediate gradients!
// Grid: B * nv * NC blocks, Block: 64 threads.
__global__ void llm_gdn_chunk_bwd_finalize_qkvb_kernel(
        float* __restrict__ dQ_out,
        float* __restrict__ dK_out,
        float* __restrict__ dV_out,
        float* __restrict__ d_beta_out,
        const float* __restrict__ d_q_g,
        const float* __restrict__ d_k_g,
        const float* __restrict__ d_k_beta_g,
        const float* __restrict__ d_k_beta_from_L,
        const float* __restrict__ d_v_beta,
        const float* __restrict__ K,
        const float* __restrict__ V,
        const float* __restrict__ beta,
        const float* __restrict__ G,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv, int dk, int dv, int has_init_state) {
    constexpr int C = LLM_GDN_CHUNK;
    int NC = T_pad / C;
    int cid = blockIdx.x;
    int c = cid % NC;
    int bvh = cid / NC;
    int b = bvh / nv;
    int i = threadIdx.x;

    __shared__ int s_doc[C];
    __shared__ float s_G[C];
    __shared__ uint8_t s_from_prev[C];
    __shared__ uint8_t s_to_end[C];

    int t = c * C + i;
    long sc_idx = (long)bvh * T_pad + t;
    s_doc[i] = llm_gdn_doc_at(doc_ids, b, T, t);
    s_G[i] = G[sc_idx];
    __syncthreads();

    if (i == 0) {
        int prev_d = (c > 0) ? llm_gdn_doc_at(doc_ids, b, T, c * C - 1) : (has_init_state ? 0 : -1);
        for (int k = 0; k < C; k++) {
            int dk_id = s_doc[k];
            if (dk_id < 0) s_from_prev[k] = 0;
            else s_from_prev[k] = (k == 0) ? (uint8_t)(dk_id == prev_d) : (uint8_t)(s_from_prev[k - 1] && dk_id == s_doc[k - 1]);
        }
        int last_d = s_doc[C - 1];
        for (int k = C - 1; k >= 0; k--) {
            if (last_d < 0) s_to_end[k] = 0;
            else if (k == C - 1) s_to_end[k] = 1;
            else s_to_end[k] = (uint8_t)(s_to_end[k + 1] && s_doc[k] == last_d);
        }
    }
    __syncthreads();

    float bi = beta[sc_idx];
    float eg_prev = s_from_prev[i] ? expf(s_G[i]) : 0.0f;
    float eg_end  = s_to_end[i]    ? expf(s_G[C - 1] - s_G[i]) : 0.0f;

    float d_beta_acc = 0.0f;
    long qk_off = sc_idx * dk;
    for (int d = 0; d < dk; d++) {
        dQ_out[qk_off + d] += d_q_g[qk_off + d] * eg_prev;
        float dkb = d_k_beta_from_L[qk_off + d] + d_k_beta_g[qk_off + d] * eg_prev;
        dK_out[qk_off + d] += d_k_g[qk_off + d] * eg_end + dkb * bi;
        d_beta_acc += dkb * K[qk_off + d];
    }
    long v_off = sc_idx * dv;
    for (int d = 0; d < dv; d++) {
        float dvb = d_v_beta[v_off + d];
        dV_out[v_off + d] = dvb * bi;
        d_beta_acc += dvb * V[v_off + d];
    }
    d_beta_out[sc_idx] = d_beta_acc;
}

// Orchestrate full chunkwise WY/UT Gated Delta-Rule Forward!
// Writes O_f32 (B, nv, T_pad, dv) and optionally updates S_state (B, nv, dk, dv) if io_state != nullptr.
static void launch_llm_gdn_chunk_fwd(
        const LLMBackend* be,
        LLMGDNChunkScratch& sc,
        const llm_t* conv_out, const llm_t* ba,
        const float* A_log, const float* dt_bias,
        const int* doc_ids,
        int B, int T, int nk, int nv, int dk, int dv,
        bool save_ckpt_for_bwd, float* io_state, cudaStream_t stream) {
    constexpr int C = LLM_GDN_CHUNK;
    int T_pad = ((T + C - 1) / C) * C;
    int NC = T_pad / C;
    int BNV = B * nv;
    int total_chunks = BNV * NC;
    int dkd = dk * dv;

    // 1. QK L2-norm + beta + g prep
    int prep_warps = BNV * T_pad;
    llm_gdn_prep_fwd_kernel<<<(prep_warps + 7) / 8, 256, 0, stream>>>(
        sc.Q, sc.K, sc.V, sc.beta, sc.g, conv_out, ba, A_log, dt_bias, doc_ids,
        B, T, T_pad, nk, nv, dk, dv);

    // 2. Per-chunk cumsum G, chunk_decay, k_beta, v_beta, k_beta_g, q_g, k_g
    int has_init = (io_state != nullptr) ? 1 : 0;
    llm_gdn_chunk_prep_kernel<<<total_chunks, C, 0, stream>>>(
        sc.G, sc.chunk_decay, sc.k_beta, sc.v_beta, sc.k_beta_g, sc.q_g, sc.k_g,
        sc.Q, sc.K, sc.V, sc.beta, sc.g, doc_ids, B, T, T_pad, nv, dk, dv, has_init);

    // 3. Intra-chunk Gram matrices (batched across all BNV * NC chunks in 2 cuBLAS calls!)
    long long str_ck = (long long)C * dk;
    long long str_cv = (long long)C * dv;
    long long str_cc = (long long)C * C;
    be->gemm_strided_batched_f32(false, true, C, C, dk, sc.k_beta, str_ck, sc.K, str_ck, sc.L_ut, str_cc, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched_f32(false, true, C, C, dk, sc.Q,      str_ck, sc.K, str_ck, sc.A_qk, str_cc, total_chunks, stream, 1.0f, 0.0f);

    // 4. Apply causal/same-doc decay mask & invert (I + L_ut) -> M_inv
    llm_gdn_chunk_ut_invert_kernel<<<total_chunks, C, 0, stream>>>(
        sc.L_ut, sc.M_inv, sc.A_qk, sc.G, doc_ids, B, T, T_pad, nv);

    // 5. UT solve: U = M_inv @ v_beta, W = M_inv @ k_beta_g (2 batched cuBLAS calls!)
    be->gemm_strided_batched_f32(false, false, C, dv, C, sc.M_inv, str_cc, sc.v_beta,   str_cv, sc.U, str_cv, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched_f32(false, false, C, dk, C, sc.M_inv, str_cc, sc.k_beta_g, str_ck, sc.W, str_ck, total_chunks, stream, 1.0f, 0.0f);

    // 6. Initialize S_cur (from io_state or zero)
    if (io_state) {
        LLM_CUDA_CHECK(cudaMemcpyAsync(sc.S_cur, io_state, (size_t)BNV * dkd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
        LLM_CUDA_CHECK(cudaMemsetAsync(sc.S_cur, 0, (size_t)BNV * dkd * sizeof(float), stream));
    }

    // 7. Sequential inter-chunk scan across c = 0 .. NC - 1 (batched across BNV heads!)
    long long str_head_k = (long long)T_pad * dk;
    long long str_head_v = (long long)T_pad * dv;
    long long str_head_cc = (long long)NC * C * C;
    long long str_S = (long long)dkd;

    for (int c = 0; c < NC; c++) {
        if (save_ckpt_for_bwd) {
            llm_gdn_save_state_ckpt_kernel<<<llm_grid((long)BNV * dkd), LLM_BLOCK_SIZE, 0, stream>>>(
                sc.S_ckpt, sc.S_cur, BNV, NC, c, dkd);
        }
        long off_k  = (long)c * C * dk;
        long off_v  = (long)c * C * dv;
        long off_cc = (long)c * C * C;

        // v_new[c] = U[c] - W[c] @ S_cur
        llm_gdn_copy_chunk_kernel<<<llm_grid((long)BNV * C * dv), LLM_BLOCK_SIZE, 0, stream>>>(
            sc.v_new, sc.U, BNV, T_pad, c, dv);
        be->gemm_strided_batched_f32(false, false, C, dv, dk,
            sc.W + off_k, str_head_k, sc.S_cur, str_S, sc.v_new + off_v, str_head_v, BNV, stream, -1.0f, 1.0f);

        // O[c] = q_g[c] @ S_cur + A_qk[c] @ v_new[c]
        be->gemm_strided_batched_f32(false, false, C, dv, dk,
            sc.q_g + off_k, str_head_k, sc.S_cur, str_S, sc.O + off_v, str_head_v, BNV, stream, 1.0f, 0.0f);
        be->gemm_strided_batched_f32(false, false, C, dv, C,
            sc.A_qk + off_cc, str_head_cc, sc.v_new + off_v, str_head_v, sc.O + off_v, str_head_v, BNV, stream, 1.0f, 1.0f);

        // S_cur = chunk_decay[c] * S_cur + k_g[c]^T @ v_new[c]
        if (c + 1 < NC || io_state != nullptr) {
            llm_gdn_scale_state_kernel<<<llm_grid((long)BNV * dkd), LLM_BLOCK_SIZE, 0, stream>>>(
                sc.S_cur, sc.chunk_decay, BNV, NC, c, dkd);
            be->gemm_strided_batched_f32(true, false, dk, dv, C,
                sc.k_g + off_k, str_head_k, sc.v_new + off_v, str_head_v, sc.S_cur, str_S, BNV, stream, 1.0f, 1.0f);
        }
    }

    if (io_state) {
        LLM_CUDA_CHECK(cudaMemcpyAsync(io_state, sc.S_cur, (size_t)BNV * dkd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
}

// Orchestrate exact reverse-mode Chunkwise WY/UT Gated Delta-Rule Backward!
// Assumes sc holds forward intermediates (from launch_llm_gdn_chunk_fwd with save_ckpt_for_bwd=true)
// and sc.dO (B, nv, T_pad, dv) is populated (zero-padded for t >= T).
static void launch_llm_gdn_chunk_bwd(
        const LLMBackend* be,
        LLMGDNChunkScratch& sc,
        llm_t* d_conv_out, llm_t* d_ba,
        float* d_A_log_f32, float* d_dt_bias_f32,
        const llm_t* conv_out, const llm_t* ba,
        const float* A_log, const float* dt_bias,
        const int* doc_ids,
        int B, int T, int nk, int nv, int dk, int dv, cudaStream_t stream) {
    constexpr int C = LLM_GDN_CHUNK;
    int T_pad = ((T + C - 1) / C) * C;
    int NC = T_pad / C;
    int BNV = B * nv;
    int total_chunks = BNV * NC;
    int dkd = dk * dv;

    long long str_head_k = (long long)T_pad * dk;
    long long str_head_v = (long long)T_pad * dv;
    long long str_head_cc = (long long)NC * C * C;
    long long str_S = (long long)dkd;
    long long str_S_ckpt = (long long)NC * dkd;

    LLM_CUDA_CHECK(cudaMemsetAsync(sc.dS, 0, (size_t)BNV * dkd * sizeof(float), stream));

    // 1. Reverse inter-chunk scan c = NC - 1 .. 0
    for (int c = NC - 1; c >= 0; c--) {
        long off_k  = (long)c * C * dk;
        long off_v  = (long)c * C * dv;
        long off_cc = (long)c * C * C;
        const float* S_c = sc.S_ckpt + (long)c * dkd;

        // d_q_g[c] = dO[c] @ S_c^T
        be->gemm_strided_batched_f32(false, true, C, dk, dv,
            sc.dO + off_v, str_head_v, S_c, str_S_ckpt, sc.d_q_g + off_k, str_head_k, BNV, stream, 1.0f, 0.0f);

        // d_A_qk[c] = dO[c] @ v_new[c]^T
        be->gemm_strided_batched_f32(false, true, C, C, dv,
            sc.dO + off_v, str_head_v, sc.v_new + off_v, str_head_v, sc.d_A_qk + off_cc, str_head_cc, BNV, stream, 1.0f, 0.0f);

        // d_v_new[c] = A_qk[c]^T @ dO[c] + k_g[c] @ dS
        be->gemm_strided_batched_f32(true, false, C, dv, C,
            sc.A_qk + off_cc, str_head_cc, sc.dO + off_v, str_head_v, sc.d_v_new + off_v, str_head_v, BNV, stream, 1.0f, 0.0f);
        if (c + 1 < NC) {
            be->gemm_strided_batched_f32(false, false, C, dv, dk,
                sc.k_g + off_k, str_head_k, sc.dS, str_S, sc.d_v_new + off_v, str_head_v, BNV, stream, 1.0f, 1.0f);
            // d_k_g[c] = v_new[c] @ dS^T
            be->gemm_strided_batched_f32(false, true, C, dk, dv,
                sc.v_new + off_v, str_head_v, sc.dS, str_S, sc.d_k_g + off_k, str_head_k, BNV, stream, 1.0f, 0.0f);
            // d_chunk_decay[c] = sum(dS * S_c)
            llm_gdn_dchunk_decay_kernel<<<BNV, 256, 0, stream>>>(sc.d_chunk_decay, sc.dS, sc.S_ckpt, BNV, NC, c, dkd);
        } else {
            // Last chunk has no S_{NC} consumer in training -> d_k_g[NC-1] = 0, d_chunk_decay[NC-1] = 0!
            // Zero per-head chunk slice via beta=0 GEMM or small memset? Use a tiny zero kernel!
            be->gemm_strided_batched_f32(false, true, C, dk, dv,
                sc.v_new + off_v, str_head_v, sc.dS, str_S, sc.d_k_g + off_k, str_head_k, BNV, stream, 0.0f, 0.0f);
            llm_gdn_dchunk_decay_kernel<<<BNV, 256, 0, stream>>>(sc.d_chunk_decay, sc.dS, sc.S_ckpt, BNV, NC, c, dkd);
        }

        // d_w[c] = -(d_v_new[c] @ S_c^T)
        be->gemm_strided_batched_f32(false, true, C, dk, dv,
            sc.d_v_new + off_v, str_head_v, S_c, str_S_ckpt, sc.d_w + off_k, str_head_k, BNV, stream, -1.0f, 0.0f);

        // Propagate dS -> chunk c-1: dS = chunk_decay[c] * dS + q_g[c]^T @ dO[c] - W[c]^T @ d_v_new[c]
        if (c > 0) {
            llm_gdn_scale_state_kernel<<<llm_grid((long)BNV * dkd), LLM_BLOCK_SIZE, 0, stream>>>(
                sc.dS, sc.chunk_decay, BNV, NC, c, dkd);
            be->gemm_strided_batched_f32(true, false, dk, dv, C,
                sc.q_g + off_k, str_head_k, sc.dO + off_v, str_head_v, sc.dS, str_S, BNV, stream, 1.0f, 1.0f);
            be->gemm_strided_batched_f32(true, false, dk, dv, C,
                sc.W + off_k, str_head_k, sc.d_v_new + off_v, str_head_v, sc.dS, str_S, BNV, stream, -1.0f, 1.0f);
        }
    }

    // 2. Backprop through UT solve across ALL BNV * NC chunks in parallel!
    long long str_ck = (long long)C * dk;
    long long str_cv = (long long)C * dv;
    long long str_cc = (long long)C * C;
    // d_v_beta = M_inv^T @ d_v_new ; d_k_beta_g = M_inv^T @ d_w
    be->gemm_strided_batched_f32(true, false, C, dv, C, sc.M_inv, str_cc, sc.d_v_new, str_cv, sc.d_v_beta,   str_cv, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched_f32(true, false, C, dk, C, sc.M_inv, str_cc, sc.d_w,     str_ck, sc.d_k_beta_g, str_ck, total_chunks, stream, 1.0f, 0.0f);
    // d_L_ut = -(d_v_beta @ U^T + d_k_beta_g @ W^T)
    be->gemm_strided_batched_f32(false, true, C, C, dv, sc.d_v_beta,   str_cv, sc.U, str_cv, sc.d_L_ut, str_cc, total_chunks, stream, -1.0f, 0.0f);
    be->gemm_strided_batched_f32(false, true, C, C, dk, sc.d_k_beta_g, str_ck, sc.W, str_ck, sc.d_L_ut, str_cc, total_chunks, stream, -1.0f, 1.0f);

    // 3. Accumulate exact d_g (via reverse doc-aware suffix sum) and scale d_L_ut/d_A_qk -> d_L_raw/d_A_raw!
    llm_gdn_chunk_bwd_dg_and_scale_kernel<<<total_chunks, C, 0, stream>>>(
        sc.d_L_ut, sc.d_A_qk, sc.d_g, sc.L_ut, sc.A_qk, sc.G, sc.chunk_decay, sc.d_chunk_decay,
        sc.d_q_g, sc.q_g, sc.d_k_g, sc.k_g, sc.d_k_beta_g, sc.k_beta_g, doc_ids,
        B, T, T_pad, nv, dk, 0);

    // 4. Intra-chunk Gram matrix backward (batched cuBLAS across all BNV * NC chunks!)
    // d_k_beta_from_L = d_L_raw @ K ; dK = d_L_raw^T @ k_beta + d_A_raw^T @ Q ; dQ = d_A_raw @ K
    be->gemm_strided_batched_f32(false, false, C, dk, C, sc.d_L_ut, str_cc, sc.K,      str_ck, sc.d_k_beta, str_ck, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched_f32(true,  false, C, dk, C, sc.d_L_ut, str_cc, sc.k_beta, str_ck, sc.dK,       str_ck, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched_f32(true,  false, C, dk, C, sc.d_A_qk, str_cc, sc.Q,      str_ck, sc.dK,       str_ck, total_chunks, stream, 1.0f, 1.0f);
    be->gemm_strided_batched_f32(false, false, C, dk, C, sc.d_A_qk, str_cc, sc.K,      str_ck, sc.dQ,       str_ck, total_chunks, stream, 1.0f, 0.0f);

    // 5. Combine inter-chunk + intra-chunk into final dQ, dK, dV, d_beta
    llm_gdn_chunk_bwd_finalize_qkvb_kernel<<<total_chunks, C, 0, stream>>>(
        sc.dQ, sc.dK, sc.dV, sc.d_beta, sc.d_q_g, sc.d_k_g, sc.d_k_beta_g, sc.d_k_beta, sc.d_v_beta,
        sc.K, sc.V, sc.beta, sc.G, doc_ids, B, T, T_pad, nv, dk, dv, 0);

    // 6. Backprop through QK L2-norm + head repeat + beta/g prep -> d_conv_out, d_ba, d_A_log, d_dt_bias
    int qk_warps = B * nk * T;
    llm_gdn_prep_bwd_qk_kernel<<<(qk_warps + 7) / 8, 256, 0, stream>>>(
        d_conv_out, sc.dQ, sc.dK, conv_out, doc_ids, B, T, T_pad, nk, nv, dk, dv);
    int v_warps = B * nv * T;
    llm_gdn_prep_bwd_v_ba_kernel<<<(v_warps + 7) / 8, 256, 0, stream>>>(
        d_conv_out, d_ba, sc.dV, sc.d_beta, sc.d_g, ba, A_log, dt_bias, doc_ids, B, T, T_pad, nk, nv, dk, dv);
    if (d_A_log_f32 || d_dt_bias_f32) {
        llm_gdn_bwd_alog_dtbias_kernel<<<nv, 32, 0, stream>>>(
            d_A_log_f32, d_dt_bias_f32, sc.d_g, ba, A_log, dt_bias, doc_ids, B, T, T_pad, nv);
    }
}

// ----------------------------------------------------------------------------
// 4. Fused Register-Resident Recurrent Gated Delta-Rule (Decode & Varlen Prefill!)
// ----------------------------------------------------------------------------

// Supports arbitrary dk <= 128, dv <= 128, updating FP32 state S (B, nv, dk, dv) in place!
// Grid: (B * nv, dv / 32) blocks, Block: 128 threads (thread i owns row i of S[b, vh, i, v0..v0+31]!).
// Works for BOTH T=1 decode (slot_off == nullptr) AND ragged varlen prefill-append (slot_off/slot_len != nullptr)!
// Zero temporary chunk memory, 100% CUDA-Graph safe!
template <int BV>
__global__ void __launch_bounds__(128) llm_gdn_recurrent_kernel(
        llm_t* __restrict__ o_out,           // (N_tot, nv * dv) flat output (or (B, nv * dv) for decode)
        float* __restrict__ S_state,         // (B, nv, dk, dv) FP32 recurrent state (updated in place!)
        const llm_t* __restrict__ conv_out,  // (N_tot, 2*nk*dk + nv*dv)
        const llm_t* __restrict__ ba,        // (N_tot, 2*nv)
        const float* __restrict__ A_log,     // (nv,) FP32
        const float* __restrict__ dt_bias,   // (nv,) FP32
        const int* __restrict__ slot_off,    // nullptr -> T=1 decode (off=b, len=1); else ragged per-slot off
        const int* __restrict__ slot_len,    // nullptr -> len=1; else ragged per-slot len
        int B, int nk, int nv, int dk, int dv,
        const unsigned char* __restrict__ finished = nullptr) {
    int bvh = blockIdx.x;
    int v_blk = blockIdx.y;
    int v0 = v_blk * BV;
    if (bvh >= B * nv || v0 >= dv) return;

    int b = bvh / nv;
    if (finished && finished[b]) return;
    int vh = bvh % nv;
    int v_per_k = nv / nk;
    int kh = vh / v_per_k;
    int tid = threadIdx.x; // 0..127 (row in dk)
    int warp = tid >> 5;
    int lane = tid & 31;

    int off = slot_off ? slot_off[b] : b;
    int len = slot_len ? slot_len[b] : 1;
    if (len <= 0) return;

    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;
    float A_val = expf(A_log[vh]);
    float dtb = dt_bias[vh];
    float q_scale = rsqrtf((float)dk);

    float* S_base = S_state + ((long)b * nv + vh) * dk * dv;
    float s_reg[BV];
    if (tid < dk) {
        const float* sr = S_base + (long)tid * dv + v0;
        #pragma unroll
        for (int c = 0; c < BV; c++) s_reg[c] = (v0 + c < dv) ? sr[c] : 0.0f;
    } else {
        #pragma unroll
        for (int c = 0; c < BV; c++) s_reg[c] = 0.0f;
    }

    __shared__ float s_red[4][BV];
    __shared__ float s_vec[BV];
    __shared__ float s_norm[4];
    __shared__ float s_norm2[4];

    for (int step = 0; step < len; step++) {
        long row_idx = off + step;
        const llm_t* crow = conv_out + row_idx * conv_dim;
        float qv = (tid < dk) ? llm_to_f32(crow[(long)kh * dk + tid]) : 0.0f;
        float kv = (tid < dk) ? llm_to_f32(crow[key_dim + (long)kh * dk + tid]) : 0.0f;

        // Block-wide L2 norm of q and k across 128 threads
        float sq = llm_warp_sum(qv * qv);
        float sk = llm_warp_sum(kv * kv);
        if (lane == 0) { s_norm[warp] = sq; s_norm2[warp] = sk; }
        __syncthreads();
        float inv_q = rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;
        float inv_k = rsqrtf(s_norm2[0] + s_norm2[1] + s_norm2[2] + s_norm2[3] + 1e-6f);
        qv *= inv_q;
        kv *= inv_k;

        float b_val = llm_to_f32(ba[row_idx * (2 * nv) + vh]);
        float a_val = llm_to_f32(ba[row_idx * (2 * nv) + nv + vh]);
        float beta_t = llm_sigmoid_f32(b_val);
        float decay_t = expf(-A_val * llm_softplus_f32(a_val + dtb));

        // 1. Decay S and compute kv_mem[0..BV-1] = sum_i S[i, c] * k[i]
        #pragma unroll
        for (int c = 0; c < BV; c++) {
            s_reg[c] *= decay_t;
            float p = llm_warp_sum(s_reg[c] * kv);
            if (lane == 0) s_red[warp][c] = p;
        }
        __syncthreads();

        // 2. Compute delta[c] = (v[c] - kv_mem[c]) * beta_t
        if (tid < BV && v0 + tid < dv) {
            float kv_mem = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            float v_val = llm_to_f32(crow[2 * key_dim + (long)vh * dv + v0 + tid]);
            s_vec[tid] = (v_val - kv_mem) * beta_t;
        }
        __syncthreads();

        // 3. Update S[i, c] += k[i] * delta[c] and compute o[c] = sum_i S[i, c] * q[i]
        #pragma unroll
        for (int c = 0; c < BV; c++) {
            s_reg[c] = fmaf(kv, s_vec[c], s_reg[c]);
            float po = llm_warp_sum(s_reg[c] * qv);
            if (lane == 0) s_red[warp][c] = po;
        }
        __syncthreads();

        if (tid < BV && v0 + tid < dv) {
            float o_val = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            o_out[row_idx * val_dim + (long)vh * dv + v0 + tid] = llm_from_f32(o_val);
        }
        __syncthreads();
    }

    if (tid < dk) {
        float* sr = S_base + (long)tid * dv + v0;
        #pragma unroll
        for (int c = 0; c < BV; c++) if (v0 + c < dv) sr[c] = s_reg[c];
    }
}

static inline void launch_llm_gdn_recurrent(
        llm_t* o_out, float* S_state,
        const llm_t* conv_out, const llm_t* ba,
        const float* A_log, const float* dt_bias,
        const int* slot_off, const int* slot_len,
        int B, int nk, int nv, int dk, int dv, cudaStream_t stream,
        const unsigned char* finished = nullptr) {
    constexpr int BV = 32;
    dim3 grid(B * nv, (dv + BV - 1) / BV);
    llm_gdn_recurrent_kernel<BV><<<grid, 128, 0, stream>>>(
        o_out, S_state, conv_out, ba, A_log, dt_bias, slot_off, slot_len, B, nk, nv, dk, dv, finished);
}

// ----------------------------------------------------------------------------
// 5. Qwen3_5RMSNormGated (standard w, NOT 1+w!): y = w * rmsnorm(o) * silu(z)
// ----------------------------------------------------------------------------

// Forward from FP32 O_f32 (B, nv, T_pad, dv) + llm_t z (B*T, nv*dv) -> llm_t out (B*T, nv*dv)
// (Also has a flat llm_t overload for rollout decode/prefill where O is already (N_tot, nv*dv)!)
__global__ void llm_gdn_rmsnorm_gated_fwd_from_f32_kernel(
        llm_t* __restrict__ out,
        float* __restrict__ inv_rms_out, // (B*T*nv,) optional for backward
        const float* __restrict__ O_f32, // (B, nv, T_pad, dv)
        const llm_t* __restrict__ z,     // (B*T, nv*dv)
        const llm_t* __restrict__ w,     // (dv,) standard weight (initialized to 1, NOT 1+w!)
        int B, int T, int T_pad, int nv, int dv, float eps) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)B * T * nv;
    if (warp_id >= total) return;

    int vh = (int)(warp_id % nv);
    long bt = warp_id / nv;
    int t = (int)(bt % T);
    int b = (int)(bt / T);

    const float* o_src = O_f32 + (((long)b * nv + vh) * T_pad + t) * dv;
    const llm_t* z_src = z + bt * (nv * dv) + (long)vh * dv;
    llm_t* y_dst = out + bt * (nv * dv) + (long)vh * dv;

    float ss = 0.0f;
    for (int i = lane; i < dv; i += 32) {
        float v = o_src[i];
        ss += v * v;
    }
    float inv_rms = rsqrtf(llm_warp_sum(ss) / (float)dv + eps);
    if (lane == 0 && inv_rms_out) inv_rms_out[warp_id] = inv_rms;

    for (int i = lane; i < dv; i += 32) {
        float xn = llm_to_f32(llm_from_f32(o_src[i] * inv_rms));
        float zv = llm_to_f32(z_src[i]);
        float sz = zv * llm_sigmoid_f32(zv);
        y_dst[i] = llm_from_f32(llm_to_f32(w[i]) * xn * sz);
    }
}

__global__ void llm_gdn_rmsnorm_gated_fwd_flat_kernel(
        llm_t* __restrict__ out,
        const llm_t* __restrict__ O_flat, // (N, nv*dv)
        const llm_t* __restrict__ z,      // (N, nv*dv)
        const llm_t* __restrict__ w,      // (dv,)
        int N, int nv, int dv, float eps) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)N * nv;
    if (warp_id >= total) return;

    long base = (long)warp_id * dv;
    float ss = 0.0f;
    for (int i = lane; i < dv; i += 32) {
        float v = llm_to_f32(O_flat[base + i]);
        ss += v * v;
    }
    float inv_rms = rsqrtf(llm_warp_sum(ss) / (float)dv + eps);
    for (int i = lane; i < dv; i += 32) {
        float xn = llm_to_f32(llm_from_f32(llm_to_f32(O_flat[base + i]) * inv_rms));
        float zv = llm_to_f32(z[base + i]);
        float sz = zv * llm_sigmoid_f32(zv);
        out[base + i] = llm_from_f32(llm_to_f32(w[i]) * xn * sz);
    }
}

// Backward of Qwen3_5RMSNormGated -> dO_f32 (B, nv, T_pad, dv), dz (B*T, nv*dv), d_w_f32 (dv,)
__global__ void llm_gdn_rmsnorm_gated_bwd_kernel(
        float* __restrict__ dO_f32,      // (B, nv, T_pad, dv) — caller zeroes padding t >= T!
        llm_t* __restrict__ dz,          // (B*T, nv*dv)
        float* __restrict__ d_w_f32,     // (dv,) optional (atomicAdd)
        const llm_t* __restrict__ dy,    // (B*T, nv*dv)
        const float* __restrict__ O_f32, // (B, nv, T_pad, dv)
        const llm_t* __restrict__ z,     // (B*T, nv*dv)
        const llm_t* __restrict__ w,     // (dv,)
        const float* __restrict__ inv_rms_in,
        int B, int T, int T_pad, int nv, int dv) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)B * T * nv;
    if (warp_id >= total) return;

    int vh = (int)(warp_id % nv);
    long bt = warp_id / nv;
    int t = (int)(bt % T);
    int b = (int)(bt / T);

    const float* o_src = O_f32 + (((long)b * nv + vh) * T_pad + t) * dv;
    float* do_dst = dO_f32 + (((long)b * nv + vh) * T_pad + t) * dv;
    const llm_t* z_src = z + bt * (nv * dv) + (long)vh * dv;
    const llm_t* dy_src = dy + bt * (nv * dv) + (long)vh * dv;
    llm_t* dz_dst = dz + bt * (nv * dv) + (long)vh * dv;

    float r = inv_rms_in[warp_id];
    float dot = 0.0f;
    for (int i = lane; i < dv; i += 32) {
        float ov = o_src[i];
        float zv = llm_to_f32(z_src[i]);
        float sig = llm_sigmoid_f32(zv);
        float sz = zv * sig;
        float dyv = llm_to_f32(dy_src[i]);
        float wv = llm_to_f32(w[i]);
        dot += (dyv * wv * sz) * ov;
        if (d_w_f32) atomicAdd(&d_w_f32[i], dyv * (ov * r) * sz);
        float dsilu = sig * (1.0f + zv * (1.0f - sig));
        dz_dst[i] = llm_from_f32(dyv * wv * (ov * r) * dsilu);
    }
    dot = llm_warp_sum(dot);
    float coeff = (r * r / (float)dv) * dot;
    for (int i = lane; i < dv; i += 32) {
        float ov = o_src[i];
        float zv = llm_to_f32(z_src[i]);
        float sz = zv * llm_sigmoid_f32(zv);
        float gd = llm_to_f32(dy_src[i]) * llm_to_f32(w[i]) * sz;
        do_dst[i] = r * (gd - coeff * ov);
    }
}

// Broadcast FP32 GDN state (num_lin, max_B, s_elems) & BF16 conv_state (num_lin, max_B, c_elems)
// from src_slot to all slots set in dst_mask across all linear layers in one pass!
__global__ void llm_gdn_broadcast_state_kernel(
        float* __restrict__ S_state,
        llm_t* __restrict__ conv_state,
        int num_lin, int max_B, int src_slot, uint64_t dst_mask,
        size_t s_elems_per_slot, size_t c_elems_per_slot) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_s = (size_t)num_lin * s_elems_per_slot;
    if (idx < total_s) {
        size_t li = idx / s_elems_per_slot;
        size_t e  = idx % s_elems_per_slot;
        size_t layer_base = li * (size_t)max_B * s_elems_per_slot;
        float sv = S_state[layer_base + (size_t)src_slot * s_elems_per_slot + e];
        uint64_t m = dst_mask;
        while (m) {
            int dst = __ffsll((long long)m) - 1;
            m &= (m - 1);
            S_state[layer_base + (size_t)dst * s_elems_per_slot + e] = sv;
        }
    }
    size_t total_c = (size_t)num_lin * c_elems_per_slot;
    if (idx < total_c) {
        size_t li = idx / c_elems_per_slot;
        size_t e  = idx % c_elems_per_slot;
        size_t layer_base = li * (size_t)max_B * c_elems_per_slot;
        llm_t cv = conv_state[layer_base + (size_t)src_slot * c_elems_per_slot + e];
        uint64_t m = dst_mask;
        while (m) {
            int dst = __ffsll((long long)m) - 1;
            m &= (m - 1);
            conv_state[layer_base + (size_t)dst * c_elems_per_slot + e] = cv;
        }
    }
}

// Zero FP32 GDN state & BF16 conv_state for all slots set in slot_mask across all linear layers!
__global__ void llm_gdn_zero_slots_kernel(
        float* __restrict__ S_state,
        llm_t* __restrict__ conv_state,
        int num_lin, int max_B, uint64_t slot_mask,
        size_t s_elems_per_slot, size_t c_elems_per_slot) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_s = (size_t)num_lin * s_elems_per_slot;
    if (idx < total_s) {
        size_t li = idx / s_elems_per_slot;
        size_t e  = idx % s_elems_per_slot;
        size_t layer_base = li * (size_t)max_B * s_elems_per_slot;
        uint64_t m = slot_mask;
        while (m) {
            int s = __ffsll((long long)m) - 1;
            m &= (m - 1);
            S_state[layer_base + (size_t)s * s_elems_per_slot + e] = 0.0f;
        }
    }
    size_t total_c = (size_t)num_lin * c_elems_per_slot;
    if (idx < total_c) {
        size_t li = idx / c_elems_per_slot;
        size_t e  = idx % c_elems_per_slot;
        size_t layer_base = li * (size_t)max_B * c_elems_per_slot;
        uint64_t m = slot_mask;
        while (m) {
            int s = __ffsll((long long)m) - 1;
            m &= (m - 1);
            conv_state[layer_base + (size_t)s * c_elems_per_slot + e] = llm_from_f32(0.0f);
        }
    }
}
