#pragma once
#include "llm_kernels.cu"
#ifndef LLM_PRECISION_FLOAT
#include <cuda_fp16.h>
#endif

// ============================================================================
// Qwen3.5 Gated DeltaNet Linear Attention Engine (FP32 & High-Speed BF16-TC)
//   1. Causal Depthwise 1D Conv + SiLU (k=4, doc_id-aware + strided in_all)
//   2. QK L2-Norm + beta=sigmoid(b) + g=-exp(A_log)*softplus(a+dt_bias)
//   3. Fused Flash-Linear-Attention (FLA) Chunkwise WY/UT Gated Delta-Rule (C=64):
//      - BF16 Tensor-Core batched GEMMs (362 TFLOPS on L40S) + exact FP32 scalars
//      - 1-launch persistent BF16-TC inter-chunk fwd & bwd scan kernels (FP32 S/dS in regs!)
//      - Pure FP32 exact path retained when compiled with -DLLM_PRECISION_FLOAT
//   4. 100%-Coalesced Zero-Shuffle Recurrent Gated Delta-Rule (FP16 state in BF16 builds)
//   5. Qwen3_5RMSNormGated (w * rmsnorm(o) * silu(z), strided z support)
// ============================================================================

static constexpr int LLM_GDN_CHUNK = 64;

#ifdef LLM_PRECISION_FLOAT
using llm_gdn_state_t = float;
__device__ __forceinline__ float llm_gdn_st_to_f32(float x) { return x; }
__device__ __forceinline__ float llm_gdn_st_from_f32(float x) { return x; }
#else
using llm_gdn_state_t = __half;
__device__ __forceinline__ float llm_gdn_st_to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ __half llm_gdn_st_from_f32(float x) { return __float2half_rn(x); }
#endif

__device__ __forceinline__ float llm_softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float llm_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ----------------------------------------------------------------------------
// 1. Causal Depthwise 1D Conv + SiLU (k = 4, supports strided fused in_all!)
// ----------------------------------------------------------------------------

__global__ void llm_gdn_conv1d_silu_fwd_kernel(
        llm_t* __restrict__ y,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        const int* __restrict__ doc_ids,
        int B, int T, int C, int x_stride = 0) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * T * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    long bt = idx / C;
    int t = (int)(bt % T);
    int b = (int)(bt / T);
    int xs = (x_stride > 0) ? x_stride : C;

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
                u += llm_to_f32(x[sbt * xs + c]) * llm_to_f32(wc[j]);
            }
        }
    }
    float s = llm_sigmoid_f32(u);
    y[idx] = llm_from_f32(u * s);
}

__global__ void llm_gdn_conv1d_silu_bwd_du_kernel(
        llm_t* __restrict__ du_out,
        const llm_t* __restrict__ dy,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        const int* __restrict__ doc_ids,
        int B, int T, int C, int x_stride = 0) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * T * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    long bt = idx / C;
    int t = (int)(bt % T);
    int b = (int)(bt / T);
    int xs = (x_stride > 0) ? x_stride : C;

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
                u += llm_to_f32(x[sbt * xs + c]) * llm_to_f32(wc[j]);
            }
        }
    }
    float s = llm_sigmoid_f32(u);
    float dsilu = s * (1.0f + u * (1.0f - s));
    du_out[idx] = llm_from_f32(llm_to_f32(dy[idx]) * dsilu);
}

__global__ void llm_gdn_conv1d_bwd_dx_kernel(
        llm_t* __restrict__ dx,
        const llm_t* __restrict__ du,
        const llm_t* __restrict__ w,
        const int* __restrict__ doc_ids,
        int B, int T, int C, int dx_stride = 0) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * T * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    long bt = idx / C;
    int t = (int)(bt % T);
    int b = (int)(bt / T);
    int dxs = (dx_stride > 0) ? dx_stride : C;

    int d_cur = doc_ids ? doc_ids[bt] : 0;
    if (d_cur < 0) {
        dx[bt * dxs + c] = llm_from_f32(0.0f);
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
    dx[bt * dxs + c] = llm_from_f32(acc);
}

__global__ void llm_gdn_conv1d_bwd_dw_kernel(
        float* __restrict__ dw_f32,
        const llm_t* __restrict__ du,
        const llm_t* __restrict__ x,
        const int* __restrict__ doc_ids,
        int B, int T, int C, int x_stride = 0) {
    int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (c >= C) return;
    int xs = (x_stride > 0) ? x_stride : C;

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
            if (!doc_ids || doc_ids[s0] == d_cur) g0 += duv * llm_to_f32(x[s0 * xs + c]);
        }
        if (t >= 2) {
            long s1 = (long)b * T + (t - 2);
            if (!doc_ids || doc_ids[s1] == d_cur) g1 += duv * llm_to_f32(x[s1 * xs + c]);
        }
        if (t >= 1) {
            long s2 = (long)b * T + (t - 1);
            if (!doc_ids || doc_ids[s2] == d_cur) g2 += duv * llm_to_f32(x[s2 * xs + c]);
        }
        g3 += duv * llm_to_f32(x[bt * xs + c]);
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

__global__ void llm_gdn_conv1d_silu_decode_kernel(
        llm_t* __restrict__ y,
        llm_t* __restrict__ conv_state,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        int B, int C,
        const unsigned char* __restrict__ finished = nullptr,
        int x_stride = 0) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    int b = (int)(idx / C);
    if (finished && finished[b]) return;
    int xs = (x_stride > 0) ? x_stride : C;

    llm_t* st = conv_state + ((long)b * C + c) * 3;
    float s0 = llm_to_f32(st[0]);
    float s1 = llm_to_f32(st[1]);
    float s2 = llm_to_f32(st[2]);
    float xcur = llm_to_f32(x[(long)b * xs + c]);
    const llm_t* wc = w + (long)c * 4;
    float u = s0 * llm_to_f32(wc[0]) + s1 * llm_to_f32(wc[1]) + s2 * llm_to_f32(wc[2]) + xcur * llm_to_f32(wc[3]);
    st[0] = llm_from_f32(s1);
    st[1] = llm_from_f32(s2);
    st[2] = llm_from_f32(xcur);
    y[idx] = llm_from_f32(u * llm_sigmoid_f32(u));
}

__global__ void llm_gdn_conv1d_silu_varlen_append_kernel(
        llm_t* __restrict__ y,
        llm_t* __restrict__ conv_state,
        const llm_t* __restrict__ x,
        const llm_t* __restrict__ w,
        const int* __restrict__ slot_off,
        const int* __restrict__ slot_len,
        int B, int C, int x_stride = 0) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * C;
    if (idx >= total) return;
    int c = (int)(idx % C);
    int b = (int)(idx / C);
    int len = slot_len[b];
    if (len <= 0) return;
    int off = slot_off[b];
    int xs = (x_stride > 0) ? x_stride : C;

    llm_t* st = conv_state + ((long)b * C + c) * 3;
    float s0 = llm_to_f32(st[0]);
    float s1 = llm_to_f32(st[1]);
    float s2 = llm_to_f32(st[2]);
    const llm_t* wc = w + (long)c * 4;
    float w0 = llm_to_f32(wc[0]), w1 = llm_to_f32(wc[1]), w2 = llm_to_f32(wc[2]), w3 = llm_to_f32(wc[3]);
    for (int t = 0; t < len; t++) {
        long r_in  = (long)(off + t) * xs + c;
        long r_out = (long)(off + t) * C + c;
        float xcur = llm_to_f32(x[r_in]);
        float u = s0 * w0 + s1 * w1 + s2 * w2 + xcur * w3;
        s0 = s1; s1 = s2; s2 = xcur;
        y[r_out] = llm_from_f32(u * llm_sigmoid_f32(u));
    }
    st[0] = llm_from_f32(s0);
    st[1] = llm_from_f32(s1);
    st[2] = llm_from_f32(s2);
}

// ----------------------------------------------------------------------------
// 2. QK L2-Norm + Gate Prep (beta, g) — Training/Prefill Fwd & Bwd
// ----------------------------------------------------------------------------

__global__ void llm_gdn_prep_fwd_kernel(
        llm_t* __restrict__ Q_out,
        llm_t* __restrict__ K_out,
        llm_t* __restrict__ V_out,
        float* __restrict__ beta_f32,
        float* __restrict__ g_f32,
        const llm_t* __restrict__ conv_out,
        const llm_t* __restrict__ ba,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nk, int nv, int dk, int dv, int ba_stride = 0) {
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
        for (int i = lane; i < dk; i += 32) { Q_out[qk_off + i] = llm_from_f32(0.0f); K_out[qk_off + i] = llm_from_f32(0.0f); }
        for (int i = lane; i < dv; i += 32) V_out[v_off + i] = llm_from_f32(0.0f);
        if (lane == 0) { beta_f32[sc_off] = 0.0f; g_f32[sc_off] = 0.0f; }
        return;
    }

    int v_per_k = nv / nk;
    int kh = vh / v_per_k;
    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;
    int bas = (ba_stride > 0) ? ba_stride : (2 * nv);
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
        Q_out[qk_off + i] = llm_from_f32(llm_to_f32(q_src[i]) * inv_q);
        K_out[qk_off + i] = llm_from_f32(llm_to_f32(k_src[i]) * inv_k);
    }
    for (int i = lane; i < dv; i += 32) {
        V_out[v_off + i] = v_src[i];
    }
    if (lane == 0) {
        float b_val = llm_to_f32(ba[bt * bas + vh]);
        float a_val = llm_to_f32(ba[bt * bas + nv + vh]);
        beta_f32[sc_off] = llm_sigmoid_f32(b_val);
        g_f32[sc_off]    = -expf(A_log[vh]) * llm_softplus_f32(a_val + dt_bias[vh]);
    }
}

__global__ void llm_gdn_prep_bwd_qk_kernel(
        llm_t* __restrict__ d_conv_out,
        const llm_t* __restrict__ dQ_in,
        const llm_t* __restrict__ dK_in,
        const llm_t* __restrict__ conv_out,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nk, int nv, int dk, int dv) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)B * nk * T;
    if (warp_id >= total) return;

    int t = warp_id % T;
    int bkh = warp_id / T;
    int kh = bkh % nk;
    int b = bkh / nk;
    long bt = (long)b * T + t;

    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;
    const llm_t* row = conv_out + bt * conv_dim;
    const llm_t* q_src = row + (long)kh * dk;
    const llm_t* k_src = row + key_dim + (long)kh * dk;
    llm_t* dq_dst = d_conv_out + bt * conv_dim + (long)kh * dk;
    llm_t* dk_dst = d_conv_out + bt * conv_dim + key_dim + (long)kh * dk;

    if (doc_ids != nullptr && doc_ids[bt] < 0) {
        for (int i = lane; i < dk; i += 32) {
            dq_dst[i] = llm_from_f32(0.0f);
            dk_dst[i] = llm_from_f32(0.0f);
        }
        return;
    }

    int v_per_k = nv / nk;
    float q_scale = rsqrtf((float)dk);
    float sq = 0.0f, sk = 0.0f;
    float dot_q = 0.0f, dot_k = 0.0f;
    for (int i = lane; i < dk; i += 32) {
        float qv = llm_to_f32(q_src[i]);
        float kv = llm_to_f32(k_src[i]);
        sq += qv * qv;
        sk += kv * kv;
        float gq = 0.0f, gk = 0.0f;
        for (int m = 0; m < v_per_k; m++) {
            int vh = kh * v_per_k + m;
            long off = (((long)b * nv + vh) * T_pad + t) * dk + i;
            gq += llm_to_f32(dQ_in[off]);
            gk += llm_to_f32(dK_in[off]);
        }
        dot_q += gq * qv;
        dot_k += gk * kv;
    }
    float inv_q = rsqrtf(llm_warp_sum(sq) + 1e-6f);
    float inv_k = rsqrtf(llm_warp_sum(sk) + 1e-6f);
    dot_q = llm_warp_sum(dot_q);
    dot_k = llm_warp_sum(dot_k);
    float cq = (inv_q * inv_q) * dot_q;
    float ck = (inv_k * inv_k) * dot_k;

    for (int i = lane; i < dk; i += 32) {
        float qv = llm_to_f32(q_src[i]);
        float kv = llm_to_f32(k_src[i]);
        float gq = 0.0f, gk = 0.0f;
        for (int m = 0; m < v_per_k; m++) {
            int vh = kh * v_per_k + m;
            long off = (((long)b * nv + vh) * T_pad + t) * dk + i;
            gq += llm_to_f32(dQ_in[off]);
            gk += llm_to_f32(dK_in[off]);
        }
        dq_dst[i] = llm_from_f32(q_scale * inv_q * (gq - cq * qv));
        dk_dst[i] = llm_from_f32(inv_k * (gk - ck * kv));
    }
}

__global__ void llm_gdn_prep_bwd_v_ba_kernel(
        llm_t* __restrict__ d_conv_out,
        llm_t* __restrict__ d_ba,
        const llm_t* __restrict__ dV_in,
        const float* __restrict__ d_beta_f32,
        const float* __restrict__ d_g_f32,
        const llm_t* __restrict__ ba,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nk, int nv, int dk, int dv,
        int ba_stride = 0, int dba_stride = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)B * nv * T;
    if (warp_id >= total) return;

    int t = warp_id % T;
    int bvh = warp_id / T;
    int vh = bvh % nv;
    int b = bvh / nv;
    long bt = (long)b * T + t;

    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;
    int bas  = (ba_stride  > 0) ? ba_stride  : (2 * nv);
    int dbas = (dba_stride > 0) ? dba_stride : (2 * nv);
    llm_t* dv_dst = d_conv_out + bt * conv_dim + 2 * key_dim + (long)vh * dv;

    if (doc_ids != nullptr && doc_ids[bt] < 0) {
        for (int i = lane; i < dv; i += 32) dv_dst[i] = llm_from_f32(0.0f);
        if (lane == 0) {
            d_ba[bt * dbas + vh] = llm_from_f32(0.0f);
            d_ba[bt * dbas + nv + vh] = llm_from_f32(0.0f);
        }
        return;
    }

    long v_off = ((long)bvh * T_pad + t) * dv;
    for (int i = lane; i < dv; i += 32) dv_dst[i] = dV_in[v_off + i];
    if (lane == 0) {
        long sc_off = (long)bvh * T_pad + t;
        float b_val = llm_to_f32(ba[bt * bas + vh]);
        float a_val = llm_to_f32(ba[bt * bas + nv + vh]);
        float sig_b = llm_sigmoid_f32(b_val);
        float u = a_val + dt_bias[vh];
        float A = expf(A_log[vh]);
        d_ba[bt * dbas + vh]      = llm_from_f32(d_beta_f32[sc_off] * sig_b * (1.0f - sig_b));
        d_ba[bt * dbas + nv + vh] = llm_from_f32(d_g_f32[sc_off] * (-A * llm_sigmoid_f32(u)));
    }
}

__global__ void llm_gdn_bwd_alog_dtbias_kernel(
        float* __restrict__ d_A_log,
        float* __restrict__ d_dt_bias,
        const float* __restrict__ d_g_f32,
        const llm_t* __restrict__ ba,
        const float* __restrict__ A_log,
        const float* __restrict__ dt_bias,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv, int ba_stride = 0) {
    int vh = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (vh >= nv) return;
    int bas = (ba_stride > 0) ? ba_stride : (2 * nv);

    float A = expf(A_log[vh]);
    float dtb = dt_bias[vh];
    float acc_a = 0.0f, acc_dt = 0.0f;
    long BT = (long)B * T;
    for (long bt = lane; bt < BT; bt += 32) {
        if (doc_ids != nullptr && doc_ids[bt] < 0) continue;
        int b = (int)(bt / T), t = (int)(bt % T);
        float dg = d_g_f32[((long)b * nv + vh) * T_pad + t];
        float u = llm_to_f32(ba[bt * bas + nv + vh]) + dtb;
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
// 3. Fused Flash-Linear-Attention (FLA) Chunkwise WY/UT Gated Delta-Rule (C=64)
// ----------------------------------------------------------------------------

struct LLMGDNChunkScratch {
    LLMAllocator alloc;
    // Matrix tensors in llm_t (BF16 Tensor-Core fast path in BF16 builds, exact FP32 in FP32 builds!)
    llm_t *Q = nullptr, *K = nullptr, *V = nullptr;       // (B, nv, T_pad, dk/dv)
    llm_t *k_beta = nullptr, *v_beta = nullptr;           // (B, nv, T_pad, dk/dv)
    llm_t *k_beta_g = nullptr, *q_g = nullptr, *k_g = nullptr; // (B, nv, T_pad, dk)
    llm_t *L_ut = nullptr, *M_inv = nullptr, *A_qk = nullptr;  // (B, nv, NC, 64, 64)
    llm_t *U = nullptr, *W = nullptr;                     // (B, nv, T_pad, dv/dk)
    llm_t *v_new = nullptr, *O = nullptr;                 // (B, nv, T_pad, dv)
    llm_t *S_ckpt = nullptr;                              // (B, nv, NC, dk, dv)
    // Scalar decay / gate / recurrent state buffers ALWAYS in exact FP32!
    float *beta = nullptr, *g = nullptr, *G = nullptr;    // (B, nv, T_pad)
    float *chunk_decay = nullptr;                         // (B, nv, NC)
    float *S_cur = nullptr;                               // (B, nv, dk, dv) FP32 fallback
    // Backward scratch (only allocated when for_training == true)
    llm_t *dO = nullptr;                                  // (B, nv, T_pad, dv)
    llm_t *dS_ckpt = nullptr;                             // (B, nv, NC, dk, dv)
    float *dS = nullptr;                                  // (B, nv, dk, dv) FP32 fallback
    llm_t *d_q_g = nullptr, *d_k_g = nullptr, *d_w = nullptr; // (B, nv, T_pad, dk)
    llm_t *d_v_new = nullptr, *d_v_beta = nullptr;        // (B, nv, T_pad, dv)
    llm_t *d_k_beta_g = nullptr, *d_k_beta = nullptr;     // (B, nv, T_pad, dk)
    llm_t *d_L_ut = nullptr, *d_A_qk = nullptr;           // (B, nv, NC, 64, 64)
    float *d_chunk_decay = nullptr;                       // (B, nv, NC) FP32
    llm_t *dQ = nullptr, *dK = nullptr, *dV = nullptr;    // (B, nv, T_pad, dk/dv)
    float *d_beta = nullptr, *d_g = nullptr;              // (B, nv, T_pad) FP32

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
            alloc.reg(&dS_ckpt, BNV * NC * dk * dv);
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

__device__ __forceinline__ int llm_gdn_doc_at(const int* doc_ids, int b, int T, int t) {
    if (t < 0 || t >= T) return -1;
    if (doc_ids == nullptr) return 0;
    return doc_ids[(long)b * T + t];
}

__global__ void llm_gdn_chunk_prep_kernel(
        float* __restrict__ G_out,
        float* __restrict__ chunk_decay_out,
        llm_t* __restrict__ k_beta_out,
        llm_t* __restrict__ v_beta_out,
        llm_t* __restrict__ k_beta_g_out,
        llm_t* __restrict__ q_g_out,
        llm_t* __restrict__ k_g_out,
        const llm_t* __restrict__ Q,
        const llm_t* __restrict__ K,
        const llm_t* __restrict__ V,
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
    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31 -> 100% coalesced across d!

    __shared__ int s_doc[C];
    __shared__ float s_g[C];
    __shared__ float s_G[C];
    __shared__ float s_beta[C];
    __shared__ float s_eg_prev[C];
    __shared__ float s_eg_end[C];

    long chunk_sc_base = (long)bvh * T_pad + (long)c * C;
    if (tid < C) {
        int t = c * C + tid;
        s_doc[tid] = llm_gdn_doc_at(doc_ids, b, T, t);
        s_g[tid] = g[chunk_sc_base + tid];
        s_beta[tid] = beta[chunk_sc_base + tid];
    }
    __syncthreads();

    if (tid == 0) {
        int prev_d = (c > 0) ? llm_gdn_doc_at(doc_ids, b, T, c * C - 1) : (has_init_state ? 0 : -1);
        float acc = 0.0f;
        uint8_t fp[C], te[C];
        for (int k = 0; k < C; k++) {
            int dk_id = s_doc[k];
            if (dk_id < 0) {
                acc = 0.0f;
                s_G[k] = 0.0f;
                fp[k] = 0;
            } else {
                if (k == 0 || dk_id != s_doc[k - 1]) acc = s_g[k];
                else acc += s_g[k];
                s_G[k] = acc;
                fp[k] = (k == 0) ? (uint8_t)(dk_id == prev_d) : (uint8_t)(fp[k - 1] && dk_id == s_doc[k - 1]);
            }
        }
        int last_d = s_doc[C - 1];
        for (int k = C - 1; k >= 0; k--) {
            if (last_d < 0) te[k] = 0;
            else if (k == C - 1) te[k] = 1;
            else te[k] = (uint8_t)(te[k + 1] && s_doc[k] == last_d);
        }
        float g_last = s_G[C - 1];
        chunk_decay_out[cid] = (fp[C - 1] && last_d >= 0) ? expf(g_last) : 0.0f;
        for (int k = 0; k < C; k++) {
            s_eg_prev[k] = fp[k] ? expf(s_G[k]) : 0.0f;
            s_eg_end[k]  = te[k] ? expf(g_last - s_G[k]) : 0.0f;
        }
    }
    __syncthreads();

    if (tid < C) G_out[chunk_sc_base + tid] = s_G[tid];

    for (int i = warp; i < C; i += 8) {
        long sc_idx = chunk_sc_base + i;
        float bi = s_beta[i];
        float eg_prev = s_eg_prev[i];
        float eg_end  = s_eg_end[i];
        long qk_off = sc_idx * dk;
        for (int d = lane; d < dk; d += 32) {
            float kv = llm_to_f32(K[qk_off + d]);
            float qv = llm_to_f32(Q[qk_off + d]);
            float kb = kv * bi;
            k_beta_out[qk_off + d]   = llm_from_f32(kb);
            k_beta_g_out[qk_off + d] = llm_from_f32(kb * eg_prev);
            q_g_out[qk_off + d]      = llm_from_f32(qv * eg_prev);
            k_g_out[qk_off + d]      = llm_from_f32(kv * eg_end);
        }
        long v_off = sc_idx * dv;
        for (int d = lane; d < dv; d += 32) {
            v_beta_out[v_off + d] = llm_from_f32(llm_to_f32(V[v_off + d]) * bi);
        }
    }
}

__global__ void llm_gdn_chunk_ut_invert_kernel(
        llm_t* __restrict__ L_ut,
        llm_t* __restrict__ M_inv,
        llm_t* __restrict__ A_qk,
        const float* __restrict__ G,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv) {
    constexpr int C = LLM_GDN_CHUNK;
    int NC = T_pad / C;
    int cid = blockIdx.x;
    int c = cid % NC;
    int bvh = cid / NC;
    int b = bvh / nv;
    int tid = threadIdx.x; // 0..255

    __shared__ int s_doc[C];
    __shared__ float s_G[C];
    __shared__ float s_L[C][C + 1];   // +1 padding eliminates 32-way SMEM bank conflicts!
    __shared__ float s_Inv[C][C + 1];

    if (tid < C) {
        int t = c * C + tid;
        s_doc[tid] = llm_gdn_doc_at(doc_ids, b, T, t);
        s_G[tid] = G[(long)bvh * T_pad + t];
    }
    __syncthreads();

    long mat_base = (long)cid * C * C;
    // 100% coalesced 256-thread load/scale/store of A_qk & L_ut (16 elements/thread)
    for (int idx = tid; idx < C * C; idx += 256) {
        int i = idx >> 6;
        int j = idx & 63;
        int di = s_doc[i];
        int dj = s_doc[j];
        bool same = (di >= 0 && di == dj);
        float decay = (same && j <= i) ? expf(s_G[i] - s_G[j]) : 0.0f;
        float a_val = (same && j <= i) ? (llm_to_f32(A_qk[mat_base + idx]) * decay) : 0.0f;
        float l_val = (same && j < i)  ? (llm_to_f32(L_ut[mat_base + idx]) * decay) : 0.0f;
        A_qk[mat_base + idx] = llm_from_f32(a_val);
        L_ut[mat_base + idx] = llm_from_f32(l_val);
        s_L[i][j] = l_val;
        s_Inv[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Exact FP32 forward substitution for (I + L) * M_inv = I (bank-conflict-free!)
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

    // 100% coalesced 256-thread store of M_inv
    for (int idx = tid; idx < C * C; idx += 256) {
        int i = idx >> 6;
        int j = idx & 63;
        M_inv[mat_base + idx] = llm_from_f32(s_Inv[i][j]);
    }
}

#if !defined(LLM_PRECISION_FLOAT)
// ----------------------------------------------------------------------------
// 3a. Fused 1-Launch Persistent BF16 Tensor-Core Inter-Chunk Forward Scan!
//     Replaces 7*NC = 224 launches/layer with 1 kernel launch + FP32 S in regs!
//     SMEM: 32 KB (fits 2-3 blocks/SM on L40S, 0 spills, 362 TFLOPS BF16-TC).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) llm_gdn_chunk_scan_fwd_tc_kernel(
        __nv_bfloat16* __restrict__ O_out,        // (BNV, T_pad, dv)
        __nv_bfloat16* __restrict__ v_new_out,    // (BNV, T_pad, dv)
        __nv_bfloat16* __restrict__ S_ckpt_out,   // (BNV, NC, dk, dv) optional
        llm_gdn_state_t* __restrict__ io_state,   // (BNV, dk, dv) optional (prefill)
        const __nv_bfloat16* __restrict__ U_in,   // (BNV, T_pad, dv)
        const __nv_bfloat16* __restrict__ W_in,   // (BNV, T_pad, dk)
        const __nv_bfloat16* __restrict__ q_g_in, // (BNV, T_pad, dk)
        const __nv_bfloat16* __restrict__ k_g_in, // (BNV, T_pad, dk)
        const __nv_bfloat16* __restrict__ A_qk_in,// (BNV, NC, 64, 64)
        const float* __restrict__ chunk_decay,    // (BNV, NC)
        int BNV, int NC, int T_pad, int dk, int dv) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int C = LLM_GDN_CHUNK; // 64
    constexpr int BV = 32;
    constexpr int S_LD = 40;         // padded stride for [dk, 32] (bank-conflict-free!)
    constexpr int MAT_LD = 136;      // padded stride for [64, 128]

    int bvh = blockIdx.x;
    int v0 = blockIdx.y * BV;
    if (bvh >= BNV || v0 >= dv) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..3
    int lane = tid & 31;
    int r0 = lane >> 2;    // 0..7
    int r8 = r0 + 8;       // 8..15
    int c0 = (lane & 3) << 1; // 0, 2, 4, 6

    __shared__ __nv_bfloat16 s_S[128 * S_LD];     // 10.0 KB
    __shared__ __nv_bfloat16 s_mat[64 * MAT_LD];  // 17.0 KB
    __shared__ __nv_bfloat16 s_vnew[64 * S_LD];   // 5.0 KB

    // S_reg[kt][vt][0..3]: warp w owns rows k_base + kt*16 + {r0, r8} of S[dk, v0..v0+31]
    float S_reg[2][4][4];
    int k_warp = warp * 32;
    if (io_state != nullptr) {
        const llm_gdn_state_t* st_b = io_state + (long)bvh * dk * dv + v0;
        #pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            int kr0 = k_warp + kt * 16 + r0;
            int kr8 = k_warp + kt * 16 + r8;
            #pragma unroll
            for (int vt = 0; vt < 4; vt++) {
                int vc = vt * 8 + c0;
                S_reg[kt][vt][0] = (kr0 < dk && v0 + vc + 0 < dv) ? llm_gdn_st_to_f32(st_b[(long)kr0 * dv + vc + 0]) : 0.0f;
                S_reg[kt][vt][1] = (kr0 < dk && v0 + vc + 1 < dv) ? llm_gdn_st_to_f32(st_b[(long)kr0 * dv + vc + 1]) : 0.0f;
                S_reg[kt][vt][2] = (kr8 < dk && v0 + vc + 0 < dv) ? llm_gdn_st_to_f32(st_b[(long)kr8 * dv + vc + 0]) : 0.0f;
                S_reg[kt][vt][3] = (kr8 < dk && v0 + vc + 1 < dv) ? llm_gdn_st_to_f32(st_b[(long)kr8 * dv + vc + 1]) : 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 2; kt++)
            #pragma unroll
            for (int vt = 0; vt < 4; vt++)
                S_reg[kt][vt][0] = S_reg[kt][vt][1] = S_reg[kt][vt][2] = S_reg[kt][vt][3] = 0.0f;
    }

    int nk_tiles = dk >> 4; // dk / 16 (4 for dk=64, 8 for dk=128)
    int q_row0 = warp * 16 + r0;
    int q_row8 = warp * 16 + r8;
    int dkd = dk * dv;

    for (int c = 0; c < NC; c++) {
        // 1. Stage FP32 S_reg -> BF16 s_S (+ optional S_ckpt)
        __nv_bfloat16* ck_b = S_ckpt_out ? (S_ckpt_out + ((long)bvh * NC + c) * dkd + v0) : nullptr;
        #pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            int kr0 = k_warp + kt * 16 + r0;
            int kr8 = k_warp + kt * 16 + r8;
            if (kr0 < dk) {
                #pragma unroll
                for (int vt = 0; vt < 4; vt++) {
                    int vc = vt * 8 + c0;
                    unsigned p0 = llm_fa_pack_f2(S_reg[kt][vt][0], S_reg[kt][vt][1]);
                    unsigned p8 = llm_fa_pack_f2(S_reg[kt][vt][2], S_reg[kt][vt][3]);
                    *(unsigned*)(s_S + kr0 * S_LD + vc) = p0;
                    *(unsigned*)(s_S + kr8 * S_LD + vc) = p8;
                    if (ck_b && v0 + vc + 1 < dv) {
                        *(unsigned*)(ck_b + (long)kr0 * dv + vc) = p0;
                        *(unsigned*)(ck_b + (long)kr8 * dv + vc) = p8;
                    }
                }
            }
        }
        __syncthreads();

        long off_k = ((long)bvh * T_pad + (long)c * C) * dk;
        long off_v = ((long)bvh * T_pad + (long)c * C) * dv + v0;

        // 2. Load W[c] (64 x dk) into s_mat & compute v_new = U[c] - W[c] @ s_S
        {
            const __nv_bfloat16* Wc = W_in + off_k;
            int tot_w2 = (C * dk) >> 1;
            for (int idx = tid; idx < tot_w2; idx += 128) {
                int r = (idx << 1) / dk;
                int col = (idx << 1) % dk;
                *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Wc + (long)r * dk + col);
            }
        }
        __syncthreads();

        float acc[4][4];
        #pragma unroll
        for (int vt = 0; vt < 4; vt++) acc[vt][0] = acc[vt][1] = acc[vt][2] = acc[vt][3] = 0.0f;

        for (int kt = 0; kt < nk_tiles; kt++) {
            int kc = kt * 16;
            unsigned a0 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + kc + c0);
            unsigned a1 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + kc + c0);
            unsigned a2 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + kc + c0 + 8);
            unsigned a3 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + kc + c0 + 8);
            #pragma unroll
            for (int vt = 0; vt < 4; vt++) {
                int ncol = vt * 8 + r0;
                unsigned b0 = llm_fa_pack_b2(s_S[(kc + c0) * S_LD + ncol], s_S[(kc + c0 + 1) * S_LD + ncol]);
                unsigned b1 = llm_fa_pack_b2(s_S[(kc + c0 + 8) * S_LD + ncol], s_S[(kc + c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(acc[vt][0], acc[vt][1], acc[vt][2], acc[vt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // v_new = U - acc -> store to s_vnew AND HBM v_new_out!
        const __nv_bfloat16* Uc = U_in + off_v;
        __nv_bfloat16* vnc = v_new_out + off_v;
        #pragma unroll
        for (int vt = 0; vt < 4; vt++) {
            int vc = vt * 8 + c0;
            float u00 = (v0 + vc + 0 < dv) ? __bfloat162float(Uc[(long)q_row0 * dv + vc + 0]) : 0.0f;
            float u01 = (v0 + vc + 1 < dv) ? __bfloat162float(Uc[(long)q_row0 * dv + vc + 1]) : 0.0f;
            float u80 = (v0 + vc + 0 < dv) ? __bfloat162float(Uc[(long)q_row8 * dv + vc + 0]) : 0.0f;
            float u81 = (v0 + vc + 1 < dv) ? __bfloat162float(Uc[(long)q_row8 * dv + vc + 1]) : 0.0f;
            unsigned p0 = llm_fa_pack_f2(u00 - acc[vt][0], u01 - acc[vt][1]);
            unsigned p8 = llm_fa_pack_f2(u80 - acc[vt][2], u81 - acc[vt][3]);
            *(unsigned*)(s_vnew + q_row0 * S_LD + vc) = p0;
            *(unsigned*)(s_vnew + q_row8 * S_LD + vc) = p8;
            if (v0 + vc + 1 < dv) {
                *(unsigned*)(vnc + (long)q_row0 * dv + vc) = p0;
                *(unsigned*)(vnc + (long)q_row8 * dv + vc) = p8;
            }
        }
        __syncthreads();

        // 3. Load q_g[c] (64 x dk) -> s_mat & compute O_inter = q_g[c] @ s_S
        {
            const __nv_bfloat16* Qc = q_g_in + off_k;
            int tot_w2 = (C * dk) >> 1;
            for (int idx = tid; idx < tot_w2; idx += 128) {
                int r = (idx << 1) / dk;
                int col = (idx << 1) % dk;
                *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Qc + (long)r * dk + col);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int vt = 0; vt < 4; vt++) acc[vt][0] = acc[vt][1] = acc[vt][2] = acc[vt][3] = 0.0f;
        for (int kt = 0; kt < nk_tiles; kt++) {
            int kc = kt * 16;
            unsigned a0 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + kc + c0);
            unsigned a1 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + kc + c0);
            unsigned a2 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + kc + c0 + 8);
            unsigned a3 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + kc + c0 + 8);
            #pragma unroll
            for (int vt = 0; vt < 4; vt++) {
                int ncol = vt * 8 + r0;
                unsigned b0 = llm_fa_pack_b2(s_S[(kc + c0) * S_LD + ncol], s_S[(kc + c0 + 1) * S_LD + ncol]);
                unsigned b1 = llm_fa_pack_b2(s_S[(kc + c0 + 8) * S_LD + ncol], s_S[(kc + c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(acc[vt][0], acc[vt][1], acc[vt][2], acc[vt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // 4. Load A_qk[c] (64 x 64) -> s_mat & accumulate O += A_qk[c] @ s_vnew -> write O_out[c]!
        {
            const __nv_bfloat16* Ac = A_qk_in + ((long)bvh * NC + c) * (C * C);
            int tot_a2 = (C * C) >> 1;
            for (int idx = tid; idx < tot_a2; idx += 128) {
                int r = (idx << 1) / C;
                int col = (idx << 1) % C;
                *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Ac + r * C + col);
            }
        }
        __syncthreads();

        for (int mt = 0; mt < 4; mt++) {
            int mc = mt * 16;
            unsigned a0 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + mc + c0);
            unsigned a1 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + mc + c0);
            unsigned a2 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + mc + c0 + 8);
            unsigned a3 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + mc + c0 + 8);
            #pragma unroll
            for (int vt = 0; vt < 4; vt++) {
                int ncol = vt * 8 + r0;
                unsigned b0 = llm_fa_pack_b2(s_vnew[(mc + c0) * S_LD + ncol], s_vnew[(mc + c0 + 1) * S_LD + ncol]);
                unsigned b1 = llm_fa_pack_b2(s_vnew[(mc + c0 + 8) * S_LD + ncol], s_vnew[(mc + c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(acc[vt][0], acc[vt][1], acc[vt][2], acc[vt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        __nv_bfloat16* Oc = O_out + off_v;
        #pragma unroll
        for (int vt = 0; vt < 4; vt++) {
            int vc = vt * 8 + c0;
            if (v0 + vc + 1 < dv) {
                *(unsigned*)(Oc + (long)q_row0 * dv + vc) = llm_fa_pack_f2(acc[vt][0], acc[vt][1]);
                *(unsigned*)(Oc + (long)q_row8 * dv + vc) = llm_fa_pack_f2(acc[vt][2], acc[vt][3]);
            }
        }

        // 5. Decay S_reg *= chunk_decay[c] and accumulate S_reg += k_g[c]^T @ s_vnew in FP32 regs!
        if (c + 1 < NC || io_state != nullptr) {
            __syncthreads();
            {
                const __nv_bfloat16* Kc = k_g_in + off_k;
                int tot_w2 = (C * dk) >> 1;
                for (int idx = tid; idx < tot_w2; idx += 128) {
                    int r = (idx << 1) / dk;
                    int col = (idx << 1) % dk;
                    *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Kc + (long)r * dk + col);
                }
            }
            __syncthreads();

            float dec = chunk_decay[(long)bvh * NC + c];
            #pragma unroll
            for (int kt = 0; kt < 2; kt++) {
                int kr0 = k_warp + kt * 16 + r0;
                int kr8 = k_warp + kt * 16 + r8;
                #pragma unroll
                for (int vt = 0; vt < 4; vt++) {
                    S_reg[kt][vt][0] *= dec; S_reg[kt][vt][1] *= dec;
                    S_reg[kt][vt][2] *= dec; S_reg[kt][vt][3] *= dec;
                }
                if (kr0 < dk) {
                    for (int mt = 0; mt < 4; mt++) {
                        int mc = mt * 16;
                        // A = k_g^T[kr, mc + c0..c0+15] = s_mat[(mc + t) * MAT_LD + kr]
                        unsigned a0 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + kr0], s_mat[(mc + c0 + 1) * MAT_LD + kr0]);
                        unsigned a1 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + kr8], s_mat[(mc + c0 + 1) * MAT_LD + kr8]);
                        unsigned a2 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + kr0], s_mat[(mc + c0 + 9) * MAT_LD + kr0]);
                        unsigned a3 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + kr8], s_mat[(mc + c0 + 9) * MAT_LD + kr8]);
                        #pragma unroll
                        for (int vt = 0; vt < 4; vt++) {
                            int ncol = vt * 8 + r0;
                            unsigned b0 = llm_fa_pack_b2(s_vnew[(mc + c0) * S_LD + ncol], s_vnew[(mc + c0 + 1) * S_LD + ncol]);
                            unsigned b1 = llm_fa_pack_b2(s_vnew[(mc + c0 + 8) * S_LD + ncol], s_vnew[(mc + c0 + 9) * S_LD + ncol]);
                            llm_fa_mma16x8(S_reg[kt][vt][0], S_reg[kt][vt][1], S_reg[kt][vt][2], S_reg[kt][vt][3],
                                a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (io_state != nullptr) {
        llm_gdn_state_t* st_b = io_state + (long)bvh * dk * dv + v0;
        #pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            int kr0 = k_warp + kt * 16 + r0;
            int kr8 = k_warp + kt * 16 + r8;
            if (kr0 < dk) {
                #pragma unroll
                for (int vt = 0; vt < 4; vt++) {
                    int vc = vt * 8 + c0;
                    if (v0 + vc + 0 < dv) {
                        st_b[(long)kr0 * dv + vc + 0] = llm_gdn_st_from_f32(S_reg[kt][vt][0]);
                        st_b[(long)kr8 * dv + vc + 0] = llm_gdn_st_from_f32(S_reg[kt][vt][2]);
                    }
                    if (v0 + vc + 1 < dv) {
                        st_b[(long)kr0 * dv + vc + 1] = llm_gdn_st_from_f32(S_reg[kt][vt][1]);
                        st_b[(long)kr8 * dv + vc + 1] = llm_gdn_st_from_f32(S_reg[kt][vt][3]);
                    }
                }
            }
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// 3b. Fused 1-Launch Persistent BF16 Tensor-Core Inter-Chunk Backward Scan!
//     Computes d_v_new, dS_ckpt, and d_chunk_decay across c = NC-1..0 with dS in FP32 regs!
//     Follow with 4 giant batched BF16-TC GEMMs for d_q_g, d_A_qk, d_w, d_k_g.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) llm_gdn_chunk_scan_bwd_tc_kernel(
        __nv_bfloat16* __restrict__ d_v_new_out,  // (BNV, T_pad, dv)
        __nv_bfloat16* __restrict__ dS_ckpt_out,  // (BNV, NC, dk, dv)
        float* __restrict__ d_chunk_decay_out,    // (BNV, NC) caller zeroes before launch!
        const __nv_bfloat16* __restrict__ dO_in,  // (BNV, T_pad, dv)
        const __nv_bfloat16* __restrict__ S_ckpt, // (BNV, NC, dk, dv)
        const __nv_bfloat16* __restrict__ A_qk_in,// (BNV, NC, 64, 64)
        const __nv_bfloat16* __restrict__ q_g_in, // (BNV, T_pad, dk)
        const __nv_bfloat16* __restrict__ k_g_in, // (BNV, T_pad, dk)
        const __nv_bfloat16* __restrict__ W_in,   // (BNV, T_pad, dk)
        const float* __restrict__ chunk_decay,    // (BNV, NC)
        int BNV, int NC, int T_pad, int dk, int dv) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int C = LLM_GDN_CHUNK;
    constexpr int BV = 32;
    constexpr int S_LD = 40;
    constexpr int MAT_LD = 136;

    int bvh = blockIdx.x;
    int v0 = blockIdx.y * BV;
    if (bvh >= BNV || v0 >= dv) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    __shared__ __nv_bfloat16 s_S[128 * S_LD];     // 10.0 KB (dS in BF16)
    __shared__ __nv_bfloat16 s_mat[64 * MAT_LD];  // 17.0 KB
    __shared__ __nv_bfloat16 s_buf[64 * S_LD];    // 5.0 KB (dO then d_v_new)
    __shared__ float s_dc_red[4];

    float dS_reg[2][4][4];
    #pragma unroll
    for (int kt = 0; kt < 2; kt++)
        #pragma unroll
        for (int vt = 0; vt < 4; vt++)
            dS_reg[kt][vt][0] = dS_reg[kt][vt][1] = dS_reg[kt][vt][2] = dS_reg[kt][vt][3] = 0.0f;

    int nk_tiles = dk >> 4;
    int k_warp = warp * 32;
    int q_row0 = warp * 16 + r0;
    int q_row8 = warp * 16 + r8;
    int dkd = dk * dv;

    for (int c = NC - 1; c >= 0; c--) {
        // 1. Store dS_reg -> s_S & dS_ckpt[c], and accumulate d_chunk_decay[c] = sum(dS_reg * S_ckpt[c])
        __nv_bfloat16* dck_b = dS_ckpt_out + ((long)bvh * NC + c) * dkd + v0;
        const __nv_bfloat16* sck_b = S_ckpt + ((long)bvh * NC + c) * dkd + v0;
        float dc_loc = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            int kr0 = k_warp + kt * 16 + r0;
            int kr8 = k_warp + kt * 16 + r8;
            if (kr0 < dk) {
                #pragma unroll
                for (int vt = 0; vt < 4; vt++) {
                    int vc = vt * 8 + c0;
                    unsigned p0 = llm_fa_pack_f2(dS_reg[kt][vt][0], dS_reg[kt][vt][1]);
                    unsigned p8 = llm_fa_pack_f2(dS_reg[kt][vt][2], dS_reg[kt][vt][3]);
                    *(unsigned*)(s_S + kr0 * S_LD + vc) = p0;
                    *(unsigned*)(s_S + kr8 * S_LD + vc) = p8;
                    if (v0 + vc + 1 < dv) {
                        *(unsigned*)(dck_b + (long)kr0 * dv + vc) = p0;
                        *(unsigned*)(dck_b + (long)kr8 * dv + vc) = p8;
                        if (c + 1 < NC) {
                            unsigned sp0 = *(const unsigned*)(sck_b + (long)kr0 * dv + vc);
                            unsigned sp8 = *(const unsigned*)(sck_b + (long)kr8 * dv + vc);
                            float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&sp0);
                            float2 f8 = __bfloat1622float2(*(const __nv_bfloat162*)&sp8);
                            dc_loc += dS_reg[kt][vt][0] * f0.x + dS_reg[kt][vt][1] * f0.y
                                    + dS_reg[kt][vt][2] * f8.x + dS_reg[kt][vt][3] * f8.y;
                        }
                    }
                }
            }
        }
        if (c + 1 < NC) {
            dc_loc = llm_warp_sum(dc_loc);
            if (lane == 0) s_dc_red[warp] = dc_loc;
            __syncthreads();
            if (tid == 0) {
                atomicAdd(&d_chunk_decay_out[(long)bvh * NC + c],
                    s_dc_red[0] + s_dc_red[1] + s_dc_red[2] + s_dc_red[3]);
            }
        }
        __syncthreads();

        long off_k = ((long)bvh * T_pad + (long)c * C) * dk;
        long off_v = ((long)bvh * T_pad + (long)c * C) * dv + v0;

        // 2. Load dO[c] (64 x 32) -> s_buf, A_qk[c] (64 x 64) -> s_mat
        {
            const __nv_bfloat16* dOc = dO_in + off_v;
            int tot_v2 = (C * BV) >> 1;
            for (int idx = tid; idx < tot_v2; idx += 128) {
                int r = (idx << 1) / BV;
                int col = (idx << 1) % BV;
                *(unsigned*)(s_buf + r * S_LD + col) = (v0 + col + 1 < dv)
                    ? *(const unsigned*)(dOc + (long)r * dv + col) : 0u;
            }
            const __nv_bfloat16* Ac = A_qk_in + ((long)bvh * NC + c) * (C * C);
            int tot_a2 = (C * C) >> 1;
            for (int idx = tid; idx < tot_a2; idx += 128) {
                int r = (idx << 1) / C;
                int col = (idx << 1) % C;
                *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Ac + r * C + col);
            }
        }
        __syncthreads();

        // 3. dvn = A_qk[c]^T @ dO[c]
        float dvn[4][4];
        #pragma unroll
        for (int vt = 0; vt < 4; vt++) dvn[vt][0] = dvn[vt][1] = dvn[vt][2] = dvn[vt][3] = 0.0f;

        for (int mt = 0; mt < 4; mt++) {
            int mc = mt * 16;
            // A = A_qk^T[q_row, mc + c0..c0+15] = s_mat[(mc + t) * MAT_LD + q_row]
            unsigned a0 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + q_row0], s_mat[(mc + c0 + 1) * MAT_LD + q_row0]);
            unsigned a1 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + q_row8], s_mat[(mc + c0 + 1) * MAT_LD + q_row8]);
            unsigned a2 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + q_row0], s_mat[(mc + c0 + 9) * MAT_LD + q_row0]);
            unsigned a3 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + q_row8], s_mat[(mc + c0 + 9) * MAT_LD + q_row8]);
            #pragma unroll
            for (int vt = 0; vt < 4; vt++) {
                int ncol = vt * 8 + r0;
                unsigned b0 = llm_fa_pack_b2(s_buf[(mc + c0) * S_LD + ncol], s_buf[(mc + c0 + 1) * S_LD + ncol]);
                unsigned b1 = llm_fa_pack_b2(s_buf[(mc + c0 + 8) * S_LD + ncol], s_buf[(mc + c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(dvn[vt][0], dvn[vt][1], dvn[vt][2], dvn[vt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // 4. If c < NC - 1: dvn += k_g[c] @ s_S
        if (c + 1 < NC) {
            __syncthreads();
            const __nv_bfloat16* Kc = k_g_in + off_k;
            int tot_w2 = (C * dk) >> 1;
            for (int idx = tid; idx < tot_w2; idx += 128) {
                int r = (idx << 1) / dk;
                int col = (idx << 1) % dk;
                *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Kc + (long)r * dk + col);
            }
            __syncthreads();

            for (int kt = 0; kt < nk_tiles; kt++) {
                int kc = kt * 16;
                unsigned a0 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + kc + c0);
                unsigned a1 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + kc + c0);
                unsigned a2 = *(const unsigned*)(s_mat + q_row0 * MAT_LD + kc + c0 + 8);
                unsigned a3 = *(const unsigned*)(s_mat + q_row8 * MAT_LD + kc + c0 + 8);
                #pragma unroll
                for (int vt = 0; vt < 4; vt++) {
                    int ncol = vt * 8 + r0;
                    unsigned b0 = llm_fa_pack_b2(s_S[(kc + c0) * S_LD + ncol], s_S[(kc + c0 + 1) * S_LD + ncol]);
                    unsigned b1 = llm_fa_pack_b2(s_S[(kc + c0 + 8) * S_LD + ncol], s_S[(kc + c0 + 9) * S_LD + ncol]);
                    llm_fa_mma16x8(dvn[vt][0], dvn[vt][1], dvn[vt][2], dvn[vt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        // Write d_v_new[c] to HBM!
        __nv_bfloat16* dvnc = d_v_new_out + off_v;
        #pragma unroll
        for (int vt = 0; vt < 4; vt++) {
            int vc = vt * 8 + c0;
            if (v0 + vc + 1 < dv) {
                *(unsigned*)(dvnc + (long)q_row0 * dv + vc) = llm_fa_pack_f2(dvn[vt][0], dvn[vt][1]);
                *(unsigned*)(dvnc + (long)q_row8 * dv + vc) = llm_fa_pack_f2(dvn[vt][2], dvn[vt][3]);
            }
        }

        // 5. Propagate dS_reg -> chunk c - 1: dS = dec * dS + q_g^T @ dO - W^T @ d_v_new
        if (c > 0) {
            __syncthreads();
            {
                const __nv_bfloat16* Qc = q_g_in + off_k;
                int tot_w2 = (C * dk) >> 1;
                for (int idx = tid; idx < tot_w2; idx += 128) {
                    int r = (idx << 1) / dk;
                    int col = (idx << 1) % dk;
                    *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Qc + (long)r * dk + col);
                }
            }
            __syncthreads();

            float dec = chunk_decay[(long)bvh * NC + c];
            #pragma unroll
            for (int kt = 0; kt < 2; kt++) {
                int kr0 = k_warp + kt * 16 + r0;
                int kr8 = k_warp + kt * 16 + r8;
                #pragma unroll
                for (int vt = 0; vt < 4; vt++) {
                    dS_reg[kt][vt][0] *= dec; dS_reg[kt][vt][1] *= dec;
                    dS_reg[kt][vt][2] *= dec; dS_reg[kt][vt][3] *= dec;
                }
                if (kr0 < dk) {
                    for (int mt = 0; mt < 4; mt++) {
                        int mc = mt * 16;
                        unsigned a0 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + kr0], s_mat[(mc + c0 + 1) * MAT_LD + kr0]);
                        unsigned a1 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + kr8], s_mat[(mc + c0 + 1) * MAT_LD + kr8]);
                        unsigned a2 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + kr0], s_mat[(mc + c0 + 9) * MAT_LD + kr0]);
                        unsigned a3 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + kr8], s_mat[(mc + c0 + 9) * MAT_LD + kr8]);
                        #pragma unroll
                        for (int vt = 0; vt < 4; vt++) {
                            int ncol = vt * 8 + r0;
                            unsigned b0 = llm_fa_pack_b2(s_buf[(mc + c0) * S_LD + ncol], s_buf[(mc + c0 + 1) * S_LD + ncol]);
                            unsigned b1 = llm_fa_pack_b2(s_buf[(mc + c0 + 8) * S_LD + ncol], s_buf[(mc + c0 + 9) * S_LD + ncol]);
                            llm_fa_mma16x8(dS_reg[kt][vt][0], dS_reg[kt][vt][1], dS_reg[kt][vt][2], dS_reg[kt][vt][3],
                                a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
            __syncthreads();

            // Stage negated dvn into s_buf so dS_reg += W^T @ (-d_v_new) with zero extra regs!
            #pragma unroll
            for (int vt = 0; vt < 4; vt++) {
                int vc = vt * 8 + c0;
                *(unsigned*)(s_buf + q_row0 * S_LD + vc) = llm_fa_pack_f2(-dvn[vt][0], -dvn[vt][1]);
                *(unsigned*)(s_buf + q_row8 * S_LD + vc) = llm_fa_pack_f2(-dvn[vt][2], -dvn[vt][3]);
            }
            {
                const __nv_bfloat16* Wc = W_in + off_k;
                int tot_w2 = (C * dk) >> 1;
                for (int idx = tid; idx < tot_w2; idx += 128) {
                    int r = (idx << 1) / dk;
                    int col = (idx << 1) % dk;
                    *(unsigned*)(s_mat + r * MAT_LD + col) = *(const unsigned*)(Wc + (long)r * dk + col);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kt = 0; kt < 2; kt++) {
                int kr0 = k_warp + kt * 16 + r0;
                int kr8 = k_warp + kt * 16 + r8;
                if (kr0 < dk) {
                    for (int mt = 0; mt < 4; mt++) {
                        int mc = mt * 16;
                        unsigned a0 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + kr0], s_mat[(mc + c0 + 1) * MAT_LD + kr0]);
                        unsigned a1 = llm_fa_pack_b2(s_mat[(mc + c0) * MAT_LD + kr8], s_mat[(mc + c0 + 1) * MAT_LD + kr8]);
                        unsigned a2 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + kr0], s_mat[(mc + c0 + 9) * MAT_LD + kr0]);
                        unsigned a3 = llm_fa_pack_b2(s_mat[(mc + c0 + 8) * MAT_LD + kr8], s_mat[(mc + c0 + 9) * MAT_LD + kr8]);
                        #pragma unroll
                        for (int vt = 0; vt < 4; vt++) {
                            int ncol = vt * 8 + r0;
                            unsigned b0 = llm_fa_pack_b2(s_buf[(mc + c0) * S_LD + ncol], s_buf[(mc + c0 + 1) * S_LD + ncol]);
                            unsigned b1 = llm_fa_pack_b2(s_buf[(mc + c0 + 8) * S_LD + ncol], s_buf[(mc + c0 + 9) * S_LD + ncol]);
                            llm_fa_mma16x8(dS_reg[kt][vt][0], dS_reg[kt][vt][1], dS_reg[kt][vt][2], dS_reg[kt][vt][3],
                                a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}
#endif // !defined(LLM_PRECISION_FLOAT)

// Portable FP32 helper kernels (used in FP32 builds or pre-Ampere GPUs)
__global__ void llm_gdn_scale_state_kernel(
        float* __restrict__ S, const float* __restrict__ chunk_decay, int BNV, int NC, int c, int dkd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)BNV * dkd) return;
    int bh = (int)(idx / dkd);
    S[idx] *= chunk_decay[(long)bh * NC + c];
}

__global__ void llm_gdn_save_state_ckpt_kernel(
        llm_t* __restrict__ S_ckpt, const float* __restrict__ S_cur, int BNV, int NC, int c, int dkd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)BNV * dkd) return;
    int bh = (int)(idx / dkd);
    int off = (int)(idx % dkd);
    S_ckpt[((long)bh * NC + c) * dkd + off] = llm_from_f32(S_cur[idx]);
}

__global__ void llm_gdn_copy_chunk_kernel(
        llm_t* __restrict__ dst, const llm_t* __restrict__ src, int BNV, int T_pad, int c, int dv) {
    constexpr int C = LLM_GDN_CHUNK;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long chunk_elems = (long)C * dv;
    if (idx >= (long)BNV * chunk_elems) return;
    int bh = (int)(idx / chunk_elems);
    long rem = idx % chunk_elems;
    long off = ((long)bh * T_pad + (long)c * C) * dv + rem;
    dst[off] = src[off];
}

__global__ void llm_gdn_dchunk_decay_kernel(
        float* __restrict__ d_chunk_decay, const float* __restrict__ dS,
        const llm_t* __restrict__ S_ckpt, int BNV, int NC, int c, int dkd) {
    __shared__ float smem[32];
    int bh = blockIdx.x;
    if (bh >= BNV) return;
    const float* ds_p = dS + (long)bh * dkd;
    const llm_t* s_p  = S_ckpt + ((long)bh * NC + c) * dkd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dkd; i += blockDim.x) acc += ds_p[i] * llm_to_f32(s_p[i]);
    acc = llm_block_sum(acc, smem);
    if (threadIdx.x == 0) d_chunk_decay[(long)bh * NC + c] = acc;
}

__global__ void llm_gdn_chunk_bwd_dg_and_scale_kernel(
        llm_t* __restrict__ d_L_ut,
        llm_t* __restrict__ d_A_qk,
        float* __restrict__ d_g_out,
        const llm_t* __restrict__ L_ut,
        const llm_t* __restrict__ A_qk,
        const float* __restrict__ G,
        const float* __restrict__ chunk_decay,
        const float* __restrict__ d_chunk_decay,
        const llm_t* __restrict__ d_q_g,
        const llm_t* __restrict__ q_g,
        const llm_t* __restrict__ d_k_g,
        const llm_t* __restrict__ k_g,
        const llm_t* __restrict__ d_k_beta_g,
        const llm_t* __restrict__ k_beta_g,
        const int* __restrict__ doc_ids,
        int B, int T, int T_pad, int nv, int dk, int has_init_state) {
    constexpr int C = LLM_GDN_CHUNK;
    int NC = T_pad / C;
    int cid = blockIdx.x;
    int c = cid % NC;
    int bvh = cid / NC;
    int b = bvh / nv;
    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31 -> 100% coalesced!

    __shared__ int s_doc[C];
    __shared__ float s_G[C];
    __shared__ float s_dG[C];
    __shared__ float s_dot_kg[C];
    __shared__ uint8_t s_from_prev[C];
    __shared__ uint8_t s_to_end[C];

    long chunk_sc_base = (long)bvh * T_pad + (long)c * C;
    if (tid < C) {
        int t = c * C + tid;
        s_doc[tid] = llm_gdn_doc_at(doc_ids, b, T, t);
        s_G[tid] = G[chunk_sc_base + tid];
        s_dG[tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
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

    // 1. 100% coalesced dot products over d = lane, lane+32, ... for tokens i = warp, warp+8, ...
    for (int i = warp; i < C; i += 8) {
        long qk_off = (chunk_sc_base + i) * dk;
        float dot_q_kb = 0.0f, dot_kg = 0.0f;
        for (int d = lane; d < dk; d += 32) {
            dot_q_kb += llm_to_f32(d_q_g[qk_off + d]) * llm_to_f32(q_g[qk_off + d])
                      + llm_to_f32(d_k_beta_g[qk_off + d]) * llm_to_f32(k_beta_g[qk_off + d]);
            dot_kg   += llm_to_f32(d_k_g[qk_off + d]) * llm_to_f32(k_g[qk_off + d]);
        }
        dot_q_kb = llm_warp_sum(dot_q_kb);
        dot_kg   = llm_warp_sum(dot_kg);
        if (lane == 0) {
            float v = 0.0f;
            if (s_from_prev[i]) v += dot_q_kb;
            if (s_to_end[i])    v -= dot_kg;
            s_dG[i] = v;
            s_dot_kg[i] = dot_kg;
        }
    }
    __syncthreads();

    // 2. Single-pass 100% coalesced scan of d_L_ut & d_A_qk: accumulates row/col dG AND scales in-place!
    long mat_base = (long)cid * C * C;
    for (int i = warp; i < C; i += 8) {
        int di = s_doc[i];
        float Gi = s_G[i];
        float row_acc = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < 2; jj++) {
            int j = lane + jj * 32;
            int dj = s_doc[j];
            bool same = (di >= 0 && di == dj);
            long idx = mat_base + i * C + j;
            if (same && j <= i) {
                float dA_v = llm_to_f32(d_A_qk[idx]);
                float dL_v = llm_to_f32(d_L_ut[idx]);
                if (j < i) {
                    float prod = dL_v * llm_to_f32(L_ut[idx]) + dA_v * llm_to_f32(A_qk[idx]);
                    row_acc += prod;
                    atomicAdd(&s_dG[j], -prod);
                }
                float decay = expf(Gi - s_G[j]);
                d_L_ut[idx] = llm_from_f32((j < i) ? (dL_v * decay) : 0.0f);
                d_A_qk[idx] = llm_from_f32(dA_v * decay);
            } else {
                d_L_ut[idx] = llm_from_f32(0.0f);
                d_A_qk[idx] = llm_from_f32(0.0f);
            }
        }
        row_acc = llm_warp_sum(row_acc);
        if (lane == 0 && row_acc != 0.0f) atomicAdd(&s_dG[i], row_acc);
    }
    __syncthreads();

    // 3. Fast 64-element suffix sum in SMEM (zero global reads!)
    if (tid == 0) {
        float extra_last = 0.0f;
        for (int k = 0; k < C; k++) {
            if (s_to_end[k]) extra_last += s_dot_kg[k];
        }
        if (s_from_prev[C - 1] && s_doc[C - 1] >= 0) {
            extra_last += d_chunk_decay[cid] * chunk_decay[cid];
        }
        s_dG[C - 1] += extra_last;

        float suf = 0.0f;
        for (int k = C - 1; k >= 0; k--) {
            int dk_id = s_doc[k];
            if (dk_id < 0) {
                suf = 0.0f;
                d_g_out[chunk_sc_base + k] = 0.0f;
            } else {
                if (k == C - 1 || dk_id != s_doc[k + 1]) suf = s_dG[k];
                else suf += s_dG[k];
                d_g_out[chunk_sc_base + k] = suf;
            }
        }
    }
}

__global__ void llm_gdn_chunk_bwd_finalize_qkvb_kernel(
        llm_t* __restrict__ dQ_out,
        llm_t* __restrict__ dK_out,
        llm_t* __restrict__ dV_out,
        float* __restrict__ d_beta_out,
        const llm_t* __restrict__ d_q_g,
        const llm_t* __restrict__ d_k_g,
        const llm_t* __restrict__ d_k_beta_g,
        const llm_t* __restrict__ d_k_beta_from_L,
        const llm_t* __restrict__ d_v_beta,
        const llm_t* __restrict__ K,
        const llm_t* __restrict__ V,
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
    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31 -> 100% coalesced!

    __shared__ int s_doc[C];
    __shared__ float s_G[C];
    __shared__ float s_beta[C];
    __shared__ float s_eg_prev[C];
    __shared__ float s_eg_end[C];

    long chunk_sc_base = (long)bvh * T_pad + (long)c * C;
    if (tid < C) {
        int t = c * C + tid;
        s_doc[tid] = llm_gdn_doc_at(doc_ids, b, T, t);
        s_G[tid] = G[chunk_sc_base + tid];
        s_beta[tid] = beta[chunk_sc_base + tid];
    }
    __syncthreads();

    if (tid == 0) {
        int prev_d = (c > 0) ? llm_gdn_doc_at(doc_ids, b, T, c * C - 1) : (has_init_state ? 0 : -1);
        uint8_t fp[C], te[C];
        for (int k = 0; k < C; k++) {
            int dk_id = s_doc[k];
            if (dk_id < 0) fp[k] = 0;
            else fp[k] = (k == 0) ? (uint8_t)(dk_id == prev_d) : (uint8_t)(fp[k - 1] && dk_id == s_doc[k - 1]);
        }
        int last_d = s_doc[C - 1];
        for (int k = C - 1; k >= 0; k--) {
            if (last_d < 0) te[k] = 0;
            else if (k == C - 1) te[k] = 1;
            else te[k] = (uint8_t)(te[k + 1] && s_doc[k] == last_d);
        }
        float g_last = s_G[C - 1];
        for (int k = 0; k < C; k++) {
            s_eg_prev[k] = fp[k] ? expf(s_G[k]) : 0.0f;
            s_eg_end[k]  = te[k] ? expf(g_last - s_G[k]) : 0.0f;
        }
    }
    __syncthreads();

    for (int i = warp; i < C; i += 8) {
        long sc_idx = chunk_sc_base + i;
        float bi = s_beta[i];
        float eg_prev = s_eg_prev[i];
        float eg_end  = s_eg_end[i];
        long qk_off = sc_idx * dk;
        float db = 0.0f;
        for (int d = lane; d < dk; d += 32) {
            float dkb_tot = llm_to_f32(d_k_beta_from_L[qk_off + d]) + llm_to_f32(d_k_beta_g[qk_off + d]) * eg_prev;
            float kv = llm_to_f32(K[qk_off + d]);
            db += dkb_tot * kv;
            dQ_out[qk_off + d] = llm_from_f32(llm_to_f32(dQ_out[qk_off + d]) + llm_to_f32(d_q_g[qk_off + d]) * eg_prev);
            dK_out[qk_off + d] = llm_from_f32(llm_to_f32(dK_out[qk_off + d]) + dkb_tot * bi + llm_to_f32(d_k_g[qk_off + d]) * eg_end);
        }
        long v_off = sc_idx * dv;
        for (int d = lane; d < dv; d += 32) {
            float dvb = llm_to_f32(d_v_beta[v_off + d]);
            db += dvb * llm_to_f32(V[v_off + d]);
            dV_out[v_off + d] = llm_from_f32(dvb * bi);
        }
        db = llm_warp_sum(db);
        if (lane == 0) d_beta_out[sc_idx] = db;
    }
}

static void launch_llm_gdn_chunk_fwd(
        const LLMBackend* be,
        LLMGDNChunkScratch& sc,
        const llm_t* conv_out, const llm_t* ba,
        const float* A_log, const float* dt_bias,
        const int* doc_ids,
        int B, int T, int nk, int nv, int dk, int dv,
        bool save_ckpt_for_bwd, llm_gdn_state_t* io_state, cudaStream_t stream,
        int ba_stride = 0) {
    constexpr int C = LLM_GDN_CHUNK;
    int T_pad = ((T + C - 1) / C) * C;
    int NC = T_pad / C;
    int BNV = B * nv;
    int total_chunks = BNV * NC;
    int has_init = (io_state != nullptr) ? 1 : 0;

    // 1. QK L2-norm + repeat_interleave + beta/g prep
    int prep_warps = BNV * T_pad;
    llm_gdn_prep_fwd_kernel<<<(prep_warps + 7) / 8, 256, 0, stream>>>(
        sc.Q, sc.K, sc.V, sc.beta, sc.g, conv_out, ba, A_log, dt_bias, doc_ids,
        B, T, T_pad, nk, nv, dk, dv, ba_stride);

    // 2. Per-chunk doc-aware G cumsum, chunk_decay, k_beta, v_beta, k_beta_g, q_g, k_g (256-thread coalesced!)
    llm_gdn_chunk_prep_kernel<<<total_chunks, 256, 0, stream>>>(
        sc.G, sc.chunk_decay, sc.k_beta, sc.v_beta, sc.k_beta_g, sc.q_g, sc.k_g,
        sc.Q, sc.K, sc.V, sc.beta, sc.g, doc_ids, B, T, T_pad, nv, dk, dv, has_init);

    // 3. Intra-chunk Gram matrices (BF16-TC in BF16 builds, exact FP32 in FP32 builds!)
    long long str_ck = (long long)C * dk;
    long long str_cv = (long long)C * dv;
    long long str_cc = (long long)C * C;
    be->gemm_strided_batched(false, true, C, C, dk, sc.k_beta, str_ck, sc.K, str_ck, sc.L_ut, str_cc, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched(false, true, C, C, dk, sc.Q,      str_ck, sc.K, str_ck, sc.A_qk, str_cc, total_chunks, stream, 1.0f, 0.0f);

    // 4. Causal/same-doc decay mask & exact FP32 (I + L_ut)^{-1} -> M_inv (256-thread coalesced!)
    llm_gdn_chunk_ut_invert_kernel<<<total_chunks, 256, 0, stream>>>(
        sc.L_ut, sc.M_inv, sc.A_qk, sc.G, doc_ids, B, T, T_pad, nv);

    // 5. UT solve: U = M_inv @ v_beta, W = M_inv @ k_beta_g
    be->gemm_strided_batched(false, false, C, dv, C, sc.M_inv, str_cc, sc.v_beta,   str_cv, sc.U, str_cv, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched(false, false, C, dk, C, sc.M_inv, str_cc, sc.k_beta_g, str_ck, sc.W, str_ck, total_chunks, stream, 1.0f, 0.0f);

    // 6. Inter-chunk scan across c = 0 .. NC - 1
#if !defined(LLM_PRECISION_FLOAT)
    LLM_CHECK(be->sm >= 80 && (dk % 16 == 0) && dk <= 128 && (dv % 2 == 0) && dv <= 128,
        "BF16 GDN chunk scan requires sm>=80, dk%16==0<=128, dv%2==0<=128");
    dim3 grid(BNV, (dv + 31) / 32);
    llm_gdn_chunk_scan_fwd_tc_kernel<<<grid, 128, 0, stream>>>(
        sc.O, sc.v_new, save_ckpt_for_bwd ? sc.S_ckpt : nullptr, io_state,
        sc.U, sc.W, sc.q_g, sc.k_g, sc.A_qk, sc.chunk_decay, BNV, NC, T_pad, dk, dv);
#else
    // Exact FP32 path (-DLLM_PRECISION_FLOAT builds)
    int dkd = dk * dv;
    if (io_state) {
        LLM_CUDA_CHECK(cudaMemcpyAsync(sc.S_cur, io_state, (size_t)BNV * dkd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
        LLM_CUDA_CHECK(cudaMemsetAsync(sc.S_cur, 0, (size_t)BNV * dkd * sizeof(float), stream));
    }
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

        llm_gdn_copy_chunk_kernel<<<llm_grid((long)BNV * C * dv), LLM_BLOCK_SIZE, 0, stream>>>(
            sc.v_new, sc.U, BNV, T_pad, c, dv);
        be->gemm_strided_batched_f32(false, false, C, dv, dk,
            sc.W + off_k, str_head_k, sc.S_cur, str_S, sc.v_new + off_v, str_head_v, BNV, stream, -1.0f, 1.0f);
        be->gemm_strided_batched_f32(false, false, C, dv, dk,
            sc.q_g + off_k, str_head_k, sc.S_cur, str_S, sc.O + off_v, str_head_v, BNV, stream, 1.0f, 0.0f);
        be->gemm_strided_batched_f32(false, false, C, dv, C,
            sc.A_qk + off_cc, str_head_cc, sc.v_new + off_v, str_head_v, sc.O + off_v, str_head_v, BNV, stream, 1.0f, 1.0f);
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
#endif
}

static void launch_llm_gdn_chunk_bwd(
        const LLMBackend* be,
        LLMGDNChunkScratch& sc,
        llm_t* d_conv_out, llm_t* d_ba,
        float* d_A_log_f32, float* d_dt_bias_f32,
        const llm_t* conv_out, const llm_t* ba,
        const float* A_log, const float* dt_bias,
        const int* doc_ids,
        int B, int T, int nk, int nv, int dk, int dv, cudaStream_t stream,
        int ba_stride = 0, int dba_stride = 0) {
    constexpr int C = LLM_GDN_CHUNK;
    int T_pad = ((T + C - 1) / C) * C;
    int NC = T_pad / C;
    int BNV = B * nv;
    int total_chunks = BNV * NC;
    int dkd = dk * dv;

    long long str_ck = (long long)C * dk;
    long long str_cv = (long long)C * dv;
    long long str_cc = (long long)C * C;
    long long str_S = (long long)dkd;

    // 1. Reverse inter-chunk scan c = NC - 1 .. 0
#if !defined(LLM_PRECISION_FLOAT)
    LLM_CHECK(be->sm >= 80 && (dk % 16 == 0) && dk <= 128 && (dv % 2 == 0) && dv <= 128,
        "BF16 GDN chunk bwd scan requires sm>=80, dk%16==0<=128, dv%2==0<=128");
    LLM_CUDA_CHECK(cudaMemsetAsync(sc.d_chunk_decay, 0, (size_t)total_chunks * sizeof(float), stream));
    dim3 grid(BNV, (dv + 31) / 32);
    llm_gdn_chunk_scan_bwd_tc_kernel<<<grid, 128, 0, stream>>>(
        sc.d_v_new, sc.dS_ckpt, sc.d_chunk_decay,
        sc.dO, sc.S_ckpt, sc.A_qk, sc.q_g, sc.k_g, sc.W, sc.chunk_decay, BNV, NC, T_pad, dk, dv);
    // 4 giant batched BF16-TC cuBLAS GEMMs across ALL BNV * NC chunks simultaneously!
    be->gemm_strided_batched(false, true, C, dk, dv, sc.dO,      str_cv, sc.S_ckpt,  str_S,  sc.d_q_g,  str_ck, total_chunks, stream,  1.0f, 0.0f);
    be->gemm_strided_batched(false, true, C, C,  dv, sc.dO,      str_cv, sc.v_new,   str_cv, sc.d_A_qk, str_cc, total_chunks, stream,  1.0f, 0.0f);
    be->gemm_strided_batched(false, true, C, dk, dv, sc.d_v_new, str_cv, sc.S_ckpt,  str_S,  sc.d_w,    str_ck, total_chunks, stream, -1.0f, 0.0f);
    be->gemm_strided_batched(false, true, C, dk, dv, sc.v_new,   str_cv, sc.dS_ckpt, str_S,  sc.d_k_g,  str_ck, total_chunks, stream,  1.0f, 0.0f);
#else
    long long str_head_k = (long long)T_pad * dk;
    long long str_head_v = (long long)T_pad * dv;
    long long str_head_cc = (long long)NC * C * C;
    long long str_S_ckpt = (long long)NC * dkd;
    LLM_CUDA_CHECK(cudaMemsetAsync(sc.dS, 0, (size_t)BNV * dkd * sizeof(float), stream));

    for (int c = NC - 1; c >= 0; c--) {
        long off_k  = (long)c * C * dk;
        long off_v  = (long)c * C * dv;
        long off_cc = (long)c * C * C;
        const float* S_c = sc.S_ckpt + (long)c * dkd;

        be->gemm_strided_batched_f32(false, true, C, dk, dv,
            sc.dO + off_v, str_head_v, S_c, str_S_ckpt, sc.d_q_g + off_k, str_head_k, BNV, stream, 1.0f, 0.0f);
        be->gemm_strided_batched_f32(false, true, C, C, dv,
            sc.dO + off_v, str_head_v, sc.v_new + off_v, str_head_v, sc.d_A_qk + off_cc, str_head_cc, BNV, stream, 1.0f, 0.0f);
        be->gemm_strided_batched_f32(true, false, C, dv, C,
            sc.A_qk + off_cc, str_head_cc, sc.dO + off_v, str_head_v, sc.d_v_new + off_v, str_head_v, BNV, stream, 1.0f, 0.0f);
        if (c + 1 < NC) {
            be->gemm_strided_batched_f32(false, false, C, dv, dk,
                sc.k_g + off_k, str_head_k, sc.dS, str_S, sc.d_v_new + off_v, str_head_v, BNV, stream, 1.0f, 1.0f);
            be->gemm_strided_batched_f32(false, true, C, dk, dv,
                sc.v_new + off_v, str_head_v, sc.dS, str_S, sc.d_k_g + off_k, str_head_k, BNV, stream, 1.0f, 0.0f);
            llm_gdn_dchunk_decay_kernel<<<BNV, 256, 0, stream>>>(sc.d_chunk_decay, sc.dS, sc.S_ckpt, BNV, NC, c, dkd);
        } else {
            be->gemm_strided_batched_f32(false, true, C, dk, dv,
                sc.v_new + off_v, str_head_v, sc.dS, str_S, sc.d_k_g + off_k, str_head_k, BNV, stream, 0.0f, 0.0f);
            llm_gdn_dchunk_decay_kernel<<<BNV, 256, 0, stream>>>(sc.d_chunk_decay, sc.dS, sc.S_ckpt, BNV, NC, c, dkd);
        }
        be->gemm_strided_batched_f32(false, true, C, dk, dv,
            sc.d_v_new + off_v, str_head_v, S_c, str_S_ckpt, sc.d_w + off_k, str_head_k, BNV, stream, -1.0f, 0.0f);
        if (c > 0) {
            llm_gdn_scale_state_kernel<<<llm_grid((long)BNV * dkd), LLM_BLOCK_SIZE, 0, stream>>>(
                sc.dS, sc.chunk_decay, BNV, NC, c, dkd);
            be->gemm_strided_batched_f32(true, false, dk, dv, C,
                sc.q_g + off_k, str_head_k, sc.dO + off_v, str_head_v, sc.dS, str_S, BNV, stream, 1.0f, 1.0f);
            be->gemm_strided_batched_f32(true, false, dk, dv, C,
                sc.W + off_k, str_head_k, sc.d_v_new + off_v, str_head_v, sc.dS, str_S, BNV, stream, -1.0f, 1.0f);
        }
    }
#endif

    // 2. Backprop through UT solve across ALL BNV * NC chunks in parallel!
    be->gemm_strided_batched(true, false, C, dv, C, sc.M_inv, str_cc, sc.d_v_new, str_cv, sc.d_v_beta,   str_cv, total_chunks, stream,  1.0f, 0.0f);
    be->gemm_strided_batched(true, false, C, dk, C, sc.M_inv, str_cc, sc.d_w,     str_ck, sc.d_k_beta_g, str_ck, total_chunks, stream,  1.0f, 0.0f);
    be->gemm_strided_batched(false, true, C, C, dv, sc.d_v_beta,   str_cv, sc.U, str_cv, sc.d_L_ut, str_cc, total_chunks, stream, -1.0f, 0.0f);
    be->gemm_strided_batched(false, true, C, C, dk, sc.d_k_beta_g, str_ck, sc.W, str_ck, sc.d_L_ut, str_cc, total_chunks, stream, -1.0f, 1.0f);

    // 3. Exact FP32 d_g suffix sum & single-pass coalesced decay scaling of d_L_ut / d_A_qk
    llm_gdn_chunk_bwd_dg_and_scale_kernel<<<total_chunks, 256, 0, stream>>>(
        sc.d_L_ut, sc.d_A_qk, sc.d_g, sc.L_ut, sc.A_qk, sc.G, sc.chunk_decay, sc.d_chunk_decay,
        sc.d_q_g, sc.q_g, sc.d_k_g, sc.k_g, sc.d_k_beta_g, sc.k_beta_g, doc_ids,
        B, T, T_pad, nv, dk, 0);

    // 4. Intra-chunk Gram matrix backward (batched Tensor-Core GEMMs!)
    be->gemm_strided_batched(false, false, C, dk, C, sc.d_L_ut, str_cc, sc.K,      str_ck, sc.d_k_beta, str_ck, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched(true,  false, C, dk, C, sc.d_L_ut, str_cc, sc.k_beta, str_ck, sc.dK,       str_ck, total_chunks, stream, 1.0f, 0.0f);
    be->gemm_strided_batched(true,  false, C, dk, C, sc.d_A_qk, str_cc, sc.Q,      str_ck, sc.dK,       str_ck, total_chunks, stream, 1.0f, 1.0f);
    be->gemm_strided_batched(false, false, C, dk, C, sc.d_A_qk, str_cc, sc.K,      str_ck, sc.dQ,       str_ck, total_chunks, stream, 1.0f, 0.0f);

    // 5. Combine inter-chunk + intra-chunk into final dQ, dK, dV, d_beta (256-thread coalesced!)
    llm_gdn_chunk_bwd_finalize_qkvb_kernel<<<total_chunks, 256, 0, stream>>>(
        sc.dQ, sc.dK, sc.dV, sc.d_beta, sc.d_q_g, sc.d_k_g, sc.d_k_beta_g, sc.d_k_beta, sc.d_v_beta,
        sc.K, sc.V, sc.beta, sc.G, doc_ids, B, T, T_pad, nv, dk, dv, 0);

    // 6. Backprop through QK L2-norm + head repeat + beta/g prep -> d_conv_out, d_ba, d_A_log, d_dt_bias
    int qk_warps = B * nk * T;
    llm_gdn_prep_bwd_qk_kernel<<<(qk_warps + 7) / 8, 256, 0, stream>>>(
        d_conv_out, sc.dQ, sc.dK, conv_out, doc_ids, B, T, T_pad, nk, nv, dk, dv);
    int v_warps = B * nv * T;
    llm_gdn_prep_bwd_v_ba_kernel<<<(v_warps + 7) / 8, 256, 0, stream>>>(
        d_conv_out, d_ba, sc.dV, sc.d_beta, sc.d_g, ba, A_log, dt_bias, doc_ids, B, T, T_pad, nk, nv, dk, dv, ba_stride, dba_stride);
    if (d_A_log_f32 || d_dt_bias_f32) {
        llm_gdn_bwd_alog_dtbias_kernel<<<nv, 32, 0, stream>>>(
            d_A_log_f32, d_dt_bias_f32, sc.d_g, ba, A_log, dt_bias, doc_ids, B, T, T_pad, nv, ba_stride);
    }
}

// ----------------------------------------------------------------------------
// 4. 100%-Coalesced Zero-Shuffle Recurrent Gated Delta-Rule (Decode & Varlen!)
//    - lane (0..31) owns column v0 + lane -> 100% coalesced 64B/128B HBM transactions!
//    - warp (0..3) owns 32 rows of dk -> ZERO warp shuffles in matrix-vector loops!
//    - FP16 state storage in BF16 builds (2x less HBM bandwidth & VRAM) with FP32 reg math!
// ----------------------------------------------------------------------------

template <int BV>
__global__ void __launch_bounds__(128) llm_gdn_recurrent_kernel(
        llm_t* __restrict__ o_out,                // (N_tot, nv * dv) flat output
        llm_gdn_state_t* __restrict__ S_state,    // (B, nv, dk, dv) FP16 (BF16 build) or FP32
        const llm_t* __restrict__ conv_out,       // (N_tot, 2*nk*dk + nv*dv)
        const llm_t* __restrict__ ba,             // (N_tot, ba_stride)
        const float* __restrict__ A_log,          // (nv,) FP32
        const float* __restrict__ dt_bias,        // (nv,) FP32
        const int* __restrict__ slot_off,         // nullptr -> T=1 decode
        const int* __restrict__ slot_len,         // nullptr -> len=1
        int B, int nk, int nv, int dk, int dv,
        const unsigned char* __restrict__ finished = nullptr,
        int ba_stride = 0) {
    int bvh = blockIdx.x;
    int v_blk = blockIdx.y;
    int v0 = v_blk * BV;
    if (bvh >= B * nv || v0 >= dv) return;

    int b = bvh / nv;
    if (finished && finished[b]) return;
    int vh = bvh % nv;
    int v_per_k = nv / nk;
    int kh = vh / v_per_k;
    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;   // 0..3 -> owns rows k = warp*32 .. warp*32+31
    int lane = tid & 31;   // 0..31 -> owns col v = v0 + lane!

    int off = slot_off ? slot_off[b] : b;
    int len = slot_len ? slot_len[b] : 1;
    if (len <= 0) return;

    int key_dim = nk * dk;
    int val_dim = nv * dv;
    int conv_dim = 2 * key_dim + val_dim;
    int bas = (ba_stride > 0) ? ba_stride : (2 * nv);
    float A_val = expf(A_log[vh]);
    float dtb = dt_bias[vh];
    float q_scale = rsqrtf((float)dk);

    llm_gdn_state_t* S_base = S_state + ((long)b * nv + vh) * dk * dv;
    int k_base = warp * 32;
    int v_col = v0 + lane;
    bool v_valid = (v_col < dv);

    // 100% coalesced HBM load across lane=0..31!
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        int k = k_base + r;
        s_reg[r] = (k < dk && v_valid) ? llm_gdn_st_to_f32(S_base[(long)k * dv + v_col]) : 0.0f;
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4][32]; // zero bank conflicts!
    __shared__ float s_norm_q[4];
    __shared__ float s_norm_k[4];
    __shared__ float s_beta;
    __shared__ float s_decay;

    for (int step = 0; step < len; step++) {
        long row_idx = off + step;
        const llm_t* crow = conv_out + row_idx * conv_dim;
        float qv = (tid < dk) ? llm_to_f32(crow[(long)kh * dk + tid]) : 0.0f;
        float kv = (tid < dk) ? llm_to_f32(crow[key_dim + (long)kh * dk + tid]) : 0.0f;

        float sq = llm_warp_sum(qv * qv);
        float sk = llm_warp_sum(kv * kv);
        if (lane == 0) { s_norm_q[warp] = sq; s_norm_k[warp] = sk; }
        if (tid == 0) {
            float b_val = llm_to_f32(ba[row_idx * bas + vh]);
            float a_val = llm_to_f32(ba[row_idx * bas + nv + vh]);
            s_beta  = llm_sigmoid_f32(b_val);
            s_decay = expf(-A_val * llm_softplus_f32(a_val + dtb));
        }
        __syncthreads();

        float inv_q = rsqrtf(s_norm_q[0] + s_norm_q[1] + s_norm_q[2] + s_norm_q[3] + 1e-6f) * q_scale;
        float inv_k = rsqrtf(s_norm_k[0] + s_norm_k[1] + s_norm_k[2] + s_norm_k[3] + 1e-6f);
        s_q[tid] = qv * inv_q;
        s_k[tid] = kv * inv_k;
        __syncthreads();

        float decay_t = s_decay;
        float beta_t = s_beta;

        // 1. Decay S and compute kv_mem_part = sum_{r=0..31} S[k, v] * k[k] (0 shuffles, pure FMA!)
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            float sv = s_reg[r] * decay_t;
            s_reg[r] = sv;
            kv_part = fmaf(sv, s_k[k_base + r], kv_part);
        }
        s_red[warp][lane] = kv_part;
        __syncthreads();

        float kv_mem = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        float v_val = v_valid ? llm_to_f32(crow[2 * key_dim + (long)vh * dv + v_col]) : 0.0f;
        float delta = (v_val - kv_mem) * beta_t;

        // 2. Rank-1 update S[k, v] += k[k] * delta and compute o_part = sum_{r=0..31} S[k, v] * q[k]
        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; r++) {
            float sv = fmaf(s_k[k_base + r], delta, s_reg[r]);
            s_reg[r] = sv;
            o_part = fmaf(sv, s_q[k_base + r], o_part);
        }
        s_red[warp][lane] = o_part;
        __syncthreads();

        if (warp == 0 && v_valid) {
            float o_val = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            o_out[row_idx * val_dim + (long)vh * dv + v_col] = llm_from_f32(o_val);
        }
        if (step + 1 < len) __syncthreads();
    }

    // 100% coalesced HBM store across lane=0..31!
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        int k = k_base + r;
        if (k < dk && v_valid) S_base[(long)k * dv + v_col] = llm_gdn_st_from_f32(s_reg[r]);
    }
}

static inline void launch_llm_gdn_recurrent(
        llm_t* o_out, llm_gdn_state_t* S_state,
        const llm_t* conv_out, const llm_t* ba,
        const float* A_log, const float* dt_bias,
        const int* slot_off, const int* slot_len,
        int B, int nk, int nv, int dk, int dv, cudaStream_t stream,
        const unsigned char* finished = nullptr, int ba_stride = 0) {
    constexpr int BV = 32;
    dim3 grid(B * nv, (dv + BV - 1) / BV);
    llm_gdn_recurrent_kernel<BV><<<grid, 128, 0, stream>>>(
        o_out, S_state, conv_out, ba, A_log, dt_bias, slot_off, slot_len, B, nk, nv, dk, dv, finished, ba_stride);
}

// ----------------------------------------------------------------------------
// 5. Qwen3_5RMSNormGated (standard w, NOT 1+w!): y = w * rmsnorm(o) * silu(z)
// ----------------------------------------------------------------------------

__global__ void llm_gdn_rmsnorm_gated_fwd_from_chunk_kernel(
        llm_t* __restrict__ out,
        float* __restrict__ inv_rms_out, // (B*T*nv,) optional for backward
        const llm_t* __restrict__ O_in,  // (B, nv, T_pad, dv)
        const llm_t* __restrict__ z,     // (B*T, z_stride)
        const llm_t* __restrict__ w,     // (dv,) standard weight (NOT 1+w!)
        int B, int T, int T_pad, int nv, int dv, float eps, int z_stride = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)B * T * nv;
    if (warp_id >= total) return;

    int vh = (int)(warp_id % nv);
    long bt = warp_id / nv;
    int t = (int)(bt % T);
    int b = (int)(bt / T);
    int zs = (z_stride > 0) ? z_stride : (nv * dv);

    const llm_t* o_src = O_in + (((long)b * nv + vh) * T_pad + t) * dv;
    const llm_t* z_src = z + bt * zs + (long)vh * dv;
    llm_t* y_dst = out + bt * (nv * dv) + (long)vh * dv;

    float ss = 0.0f;
    for (int i = lane; i < dv; i += 32) {
        float v = llm_to_f32(o_src[i]);
        ss += v * v;
    }
    float inv_rms = rsqrtf(llm_warp_sum(ss) / (float)dv + eps);
    if (lane == 0 && inv_rms_out) inv_rms_out[warp_id] = inv_rms;

    for (int i = lane; i < dv; i += 32) {
        float xn = llm_to_f32(llm_from_f32(llm_to_f32(o_src[i]) * inv_rms));
        float zv = llm_to_f32(z_src[i]);
        float sz = zv * llm_sigmoid_f32(zv);
        y_dst[i] = llm_from_f32(llm_to_f32(w[i]) * xn * sz);
    }
}

__global__ void llm_gdn_rmsnorm_gated_fwd_flat_kernel(
        llm_t* __restrict__ out,
        const llm_t* __restrict__ O_flat, // (N, nv*dv)
        const llm_t* __restrict__ z,      // (N, z_stride)
        const llm_t* __restrict__ w,      // (dv,)
        int N, int nv, int dv, float eps, int z_stride = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)N * nv;
    if (warp_id >= total) return;

    int vh = (int)(warp_id % nv);
    long row = warp_id / nv;
    int zs = (z_stride > 0) ? z_stride : (nv * dv);
    long o_base = (long)warp_id * dv;
    const llm_t* z_src = z + row * zs + (long)vh * dv;

    float ss = 0.0f;
    for (int i = lane; i < dv; i += 32) {
        float v = llm_to_f32(O_flat[o_base + i]);
        ss += v * v;
    }
    float inv_rms = rsqrtf(llm_warp_sum(ss) / (float)dv + eps);
    for (int i = lane; i < dv; i += 32) {
        float xn = llm_to_f32(llm_from_f32(llm_to_f32(O_flat[o_base + i]) * inv_rms));
        float zv = llm_to_f32(z_src[i]);
        float sz = zv * llm_sigmoid_f32(zv);
        out[o_base + i] = llm_from_f32(llm_to_f32(w[i]) * xn * sz);
    }
}

__global__ void llm_gdn_rmsnorm_gated_bwd_kernel(
        llm_t* __restrict__ dO_out,      // (B, nv, T_pad, dv) — caller zeroes padding t >= T!
        llm_t* __restrict__ dz,          // (B*T, dz_stride)
        float* __restrict__ d_w_f32,     // (dv,) optional (atomicAdd)
        const llm_t* __restrict__ dy,    // (B*T, nv*dv)
        const llm_t* __restrict__ O_in,  // (B, nv, T_pad, dv)
        const llm_t* __restrict__ z,     // (B*T, z_stride)
        const llm_t* __restrict__ w,     // (dv,)
        const float* __restrict__ inv_rms_in,
        int B, int T, int T_pad, int nv, int dv,
        int z_stride = 0, int dz_stride = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long total = (long)B * T * nv;
    if (warp_id >= total) return;

    int vh = (int)(warp_id % nv);
    long bt = warp_id / nv;
    int t = (int)(bt % T);
    int b = (int)(bt / T);
    int zs  = (z_stride  > 0) ? z_stride  : (nv * dv);
    int dzs = (dz_stride > 0) ? dz_stride : (nv * dv);

    const llm_t* o_src = O_in + (((long)b * nv + vh) * T_pad + t) * dv;
    llm_t* do_dst = dO_out + (((long)b * nv + vh) * T_pad + t) * dv;
    const llm_t* z_src = z + bt * zs + (long)vh * dv;
    const llm_t* dy_src = dy + bt * (nv * dv) + (long)vh * dv;
    llm_t* dz_dst = dz + bt * dzs + (long)vh * dv;

    float r = inv_rms_in[warp_id];
    float dot = 0.0f;
    for (int i = lane; i < dv; i += 32) {
        float ov = llm_to_f32(o_src[i]);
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
        float ov = llm_to_f32(o_src[i]);
        float zv = llm_to_f32(z_src[i]);
        float sz = zv * llm_sigmoid_f32(zv);
        float gd = llm_to_f32(dy_src[i]) * llm_to_f32(w[i]) * sz;
        do_dst[i] = llm_from_f32(r * (gd - coeff * ov));
    }
}

// Broadcast GDN state (num_lin, max_B, s_elems) & conv_state (num_lin, max_B, c_elems)
__global__ void llm_gdn_broadcast_state_kernel(
        llm_gdn_state_t* __restrict__ S_state,
        llm_t* __restrict__ conv_state,
        int num_lin, int max_B, int src_slot, uint64_t dst_mask,
        size_t s_elems_per_slot, size_t c_elems_per_slot) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_s = (size_t)num_lin * s_elems_per_slot;
    if (idx < total_s) {
        size_t li = idx / s_elems_per_slot;
        size_t e  = idx % s_elems_per_slot;
        size_t layer_base = li * (size_t)max_B * s_elems_per_slot;
        llm_gdn_state_t sv = S_state[layer_base + (size_t)src_slot * s_elems_per_slot + e];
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

__global__ void llm_gdn_zero_slots_kernel(
        llm_gdn_state_t* __restrict__ S_state,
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
            S_state[layer_base + (size_t)s * s_elems_per_slot + e] = llm_gdn_st_from_f32(0.0f);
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
