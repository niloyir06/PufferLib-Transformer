#pragma once
#include "llm_backend.cu"

static constexpr int LLM_BLOCK_SIZE = 256;
static constexpr float LLM_LOG2E = 1.4426950408889634f;

static inline int llm_grid(long n, int block = LLM_BLOCK_SIZE) {
    return (int)((n + block - 1) / block);
}

__device__ __forceinline__ float llm_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ float llm_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

__device__ __forceinline__ float llm_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = llm_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) out = llm_warp_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float llm_block_max(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = llm_warp_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -1e30f;
    if (warp == 0) out = llm_warp_max(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    return smem[0];
}

// ============================================================================
// 1. Token Embedding Forward & Backward
// ============================================================================

__global__ void llm_embed_fwd_kernel(llm_t* __restrict__ out,
        const llm_t* __restrict__ table, const int* __restrict__ tokens,
        int N, int H) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * H;
    if (idx >= total) return;
    int row = (int)(idx / H);
    int col = (int)(idx % H);
    int tok = tokens[row];
    out[idx] = table[(long)tok * H + col];
}

// Accumulates embedding gradients into FP32 buffer (atomicAdd) for full precision.
__global__ void llm_embed_bwd_f32_kernel(float* __restrict__ d_table_f32,
        const llm_t* __restrict__ d_out, const int* __restrict__ tokens,
        int N, int H) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * H;
    if (idx >= total) return;
    int row = (int)(idx / H);
    int col = (int)(idx % H);
    int tok = tokens[row];
    atomicAdd(&d_table_f32[(long)tok * H + col], llm_to_f32(d_out[idx]));
}

__global__ void llm_add_llm_to_f32_kernel(float* __restrict__ dst_f32,
        const llm_t* __restrict__ src, long n) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst_f32[idx] += llm_to_f32(src[idx]);
}

__global__ void llm_add_tensors_kernel(llm_t* __restrict__ dst,
        const llm_t* __restrict__ a, const llm_t* __restrict__ b, long n) {
#if !defined(LLM_PRECISION_FLOAT)
    long idx8 = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long base = idx8 * 8;
    if (base + 7 < n) {
        uint4 va = __ldg(((const uint4*)a) + idx8);
        uint4 vb = __ldg(((const uint4*)b) + idx8);
        __nv_bfloat162* pa = (__nv_bfloat162*)&va;
        __nv_bfloat162* pb = (__nv_bfloat162*)&vb;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 fa = __bfloat1622float2(pa[k]);
            float2 fb = __bfloat1622float2(pb[k]);
            pa[k] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        }
        ((uint4*)dst)[idx8] = va;
    } else {
        for (long i = base; i < n; i++) {
            dst[i] = llm_from_f32(llm_to_f32(a[i]) + llm_to_f32(b[i]));
        }
    }
#else
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = a[idx] + b[idx];
#endif
}

static inline int llm_vec8_grid(long n) {
#if !defined(LLM_PRECISION_FLOAT)
    return llm_grid((n + 7) / 8);
#else
    return llm_grid(n);
#endif
}

// ============================================================================
// 2. Learnable RMSNorm (with gamma) + Fused Residual Add (128-bit vectorized BF16)
// ============================================================================

__global__ void llm_rmsnorm_fwd_kernel(llm_t* __restrict__ out,
        float* __restrict__ inv_rms_out, const llm_t* __restrict__ x,
        const llm_t* __restrict__ gamma, int N, int H, float eps, int add_one = 0) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    if (row >= N) return;
    const llm_t* xr = x + (long)row * H;
    llm_t* yr = out + (long)row * H;

    float ss = 0.0f;
#if !defined(LLM_PRECISION_FLOAT)
    if ((H & 7) == 0) {
        int H8 = H >> 3;
        const uint4* x8 = (const uint4*)xr;
        const uint4* g8 = (const uint4*)gamma;
        uint4* y8 = (uint4*)yr;
        for (int i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 vx = __ldg(x8 + i);
            const __nv_bfloat162* px = (const __nv_bfloat162*)&vx;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f = __bfloat1622float2(px[k]);
                ss += f.x * f.x + f.y * f.y;
            }
        }
        ss = llm_block_sum(ss, smem);
        float inv_rms = rsqrtf(ss / (float)H + eps);
        if (threadIdx.x == 0 && inv_rms_out) inv_rms_out[row] = inv_rms;
        for (int i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 vx = __ldg(x8 + i);
            uint4 vg = __ldg(g8 + i);
            __nv_bfloat162* px = (__nv_bfloat162*)&vx;
            const __nv_bfloat162* pg = (const __nv_bfloat162*)&vg;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 fx = __bfloat1622float2(px[k]);
                float2 fg = __bfloat1622float2(pg[k]);
                if (add_one) {
                    // Qwen3.5 zero-centered RMSNorm: (x * inv_rms * (1 + w)).to(bf16) in FP32!
                    px[k] = __floats2bfloat162_rn((fx.x * inv_rms) * (1.0f + fg.x), (fx.y * inv_rms) * (1.0f + fg.y));
                } else {
                    __nv_bfloat162 xn = __floats2bfloat162_rn(fx.x * inv_rms, fx.y * inv_rms);
                    float2 fxn = __bfloat1622float2(xn);
                    px[k] = __floats2bfloat162_rn(fxn.x * fg.x, fxn.y * fg.y);
                }
            }
            y8[i] = vx;
        }
        return;
    }
#endif
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = llm_to_f32(xr[i]);
        ss += v * v;
    }
    ss = llm_block_sum(ss, smem);
    float inv_rms = rsqrtf(ss / (float)H + eps);
    if (threadIdx.x == 0 && inv_rms_out) inv_rms_out[row] = inv_rms;

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = llm_to_f32(xr[i]) * inv_rms;
        if (add_one) {
            yr[i] = llm_from_f32(v * (1.0f + llm_to_f32(gamma[i])));
        } else {
            float xn = llm_to_f32(llm_from_f32(v));
            yr[i] = llm_from_f32(xn * llm_to_f32(gamma[i]));
        }
    }
}

__global__ void llm_add_rmsnorm_fwd_kernel(llm_t* __restrict__ sum_out,
        llm_t* __restrict__ norm_out, float* __restrict__ inv_rms_out,
        const llm_t* __restrict__ a, const llm_t* __restrict__ b,
        const llm_t* __restrict__ gamma, int N, int H, float eps, int add_one = 0) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    if (row >= N) return;
    const llm_t* ar = a + (long)row * H;
    const llm_t* br = b + (long)row * H;
    llm_t* sr = sum_out + (long)row * H;
    llm_t* nr = norm_out + (long)row * H;

    float ss = 0.0f;
#if !defined(LLM_PRECISION_FLOAT)
    if ((H & 7) == 0) {
        int H8 = H >> 3;
        const uint4* a8 = (const uint4*)ar;
        const uint4* b8 = (const uint4*)br;
        const uint4* g8 = (const uint4*)gamma;
        uint4* s8 = (uint4*)sr;
        uint4* n8 = (uint4*)nr;
        for (int i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 va = __ldg(a8 + i);
            uint4 vb = __ldg(b8 + i);
            __nv_bfloat162* pa = (__nv_bfloat162*)&va;
            const __nv_bfloat162* pb = (const __nv_bfloat162*)&vb;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 fa = __bfloat1622float2(pa[k]);
                float2 fb = __bfloat1622float2(pb[k]);
                pa[k] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
                float2 fs = __bfloat1622float2(pa[k]);
                ss += fs.x * fs.x + fs.y * fs.y;
            }
            s8[i] = va;
        }
        ss = llm_block_sum(ss, smem);
        float inv_rms = rsqrtf(ss / (float)H + eps);
        if (threadIdx.x == 0 && inv_rms_out) inv_rms_out[row] = inv_rms;
        for (int i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 vs = s8[i];
            uint4 vg = __ldg(g8 + i);
            __nv_bfloat162* ps = (__nv_bfloat162*)&vs;
            const __nv_bfloat162* pg = (const __nv_bfloat162*)&vg;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 fs = __bfloat1622float2(ps[k]);
                float2 fg = __bfloat1622float2(pg[k]);
                if (add_one) {
                    ps[k] = __floats2bfloat162_rn((fs.x * inv_rms) * (1.0f + fg.x), (fs.y * inv_rms) * (1.0f + fg.y));
                } else {
                    __nv_bfloat162 xn = __floats2bfloat162_rn(fs.x * inv_rms, fs.y * inv_rms);
                    float2 fxn = __bfloat1622float2(xn);
                    ps[k] = __floats2bfloat162_rn(fxn.x * fg.x, fxn.y * fg.y);
                }
            }
            n8[i] = vs;
        }
        return;
    }
#endif
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float s = llm_to_f32(ar[i]) + llm_to_f32(br[i]);
        llm_t sb = llm_from_f32(s);
        sr[i] = sb;
        float sf = llm_to_f32(sb);
        ss += sf * sf;
    }
    ss = llm_block_sum(ss, smem);
    float inv_rms = rsqrtf(ss / (float)H + eps);
    if (threadIdx.x == 0 && inv_rms_out) inv_rms_out[row] = inv_rms;

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float sf = llm_to_f32(sr[i]);
        if (add_one) {
            nr[i] = llm_from_f32((sf * inv_rms) * (1.0f + llm_to_f32(gamma[i])));
        } else {
            float xn = llm_to_f32(llm_from_f32(sf * inv_rms));
            nr[i] = llm_from_f32(xn * llm_to_f32(gamma[i]));
        }
    }
}

// RMSNorm backward dx (+ optional residual skip gradient add) — 1 block per row.
__global__ void llm_rmsnorm_bwd_dx_kernel(llm_t* __restrict__ dx_out,
        const llm_t* __restrict__ dy, const llm_t* __restrict__ x,
        const llm_t* __restrict__ gamma, const float* __restrict__ inv_rms,
        const llm_t* __restrict__ grad_res, int N, int H, int add_one = 0) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    if (row >= N) return;
    const llm_t* dyr = dy + (long)row * H;
    const llm_t* xr = x + (long)row * H;
    const llm_t* rr = grad_res ? (grad_res + (long)row * H) : nullptr;
    llm_t* dxr = dx_out + (long)row * H;
    float r = inv_rms[row];
    float g_off = add_one ? 1.0f : 0.0f;

    float dot = 0.0f;
#if !defined(LLM_PRECISION_FLOAT)
    if ((H & 7) == 0) {
        int H8 = H >> 3;
        const uint4* dy8 = (const uint4*)dyr;
        const uint4* x8 = (const uint4*)xr;
        const uint4* g8 = (const uint4*)gamma;
        const uint4* r8 = rr ? (const uint4*)rr : nullptr;
        uint4* dx8 = (uint4*)dxr;
        for (int i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 vdy = __ldg(dy8 + i), vx = __ldg(x8 + i), vg = __ldg(g8 + i);
            const __nv_bfloat162* pdy = (const __nv_bfloat162*)&vdy;
            const __nv_bfloat162* px = (const __nv_bfloat162*)&vx;
            const __nv_bfloat162* pg = (const __nv_bfloat162*)&vg;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 fdy = __bfloat1622float2(pdy[k]);
                float2 fx = __bfloat1622float2(px[k]);
                float2 fg = __bfloat1622float2(pg[k]);
                dot += (fdy.x * (fg.x + g_off)) * fx.x + (fdy.y * (fg.y + g_off)) * fx.y;
            }
        }
        dot = llm_block_sum(dot, smem);
        float coeff = (r * r / (float)H) * dot;
        for (int i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 vdy = __ldg(dy8 + i), vx = __ldg(x8 + i), vg = __ldg(g8 + i);
            uint4 vr = r8 ? __ldg(r8 + i) : make_uint4(0, 0, 0, 0);
            __nv_bfloat162* pdy = (__nv_bfloat162*)&vdy;
            const __nv_bfloat162* px = (const __nv_bfloat162*)&vx;
            const __nv_bfloat162* pg = (const __nv_bfloat162*)&vg;
            const __nv_bfloat162* pr = (const __nv_bfloat162*)&vr;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 fdy = __bfloat1622float2(pdy[k]);
                float2 fx = __bfloat1622float2(px[k]);
                float2 fg = __bfloat1622float2(pg[k]);
                float d0 = r * (fdy.x * (fg.x + g_off) - coeff * fx.x);
                float d1 = r * (fdy.y * (fg.y + g_off) - coeff * fx.y);
                if (r8) {
                    float2 fr = __bfloat1622float2(pr[k]);
                    d0 += fr.x; d1 += fr.y;
                }
                pdy[k] = __floats2bfloat162_rn(d0, d1);
            }
            dx8[i] = vdy;
        }
        return;
    }
#endif
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float gd = llm_to_f32(dyr[i]) * (llm_to_f32(gamma[i]) + g_off);
        dot += gd * llm_to_f32(xr[i]);
    }
    dot = llm_block_sum(dot, smem);
    float coeff = (r * r / (float)H) * dot;

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float gd = llm_to_f32(dyr[i]) * (llm_to_f32(gamma[i]) + g_off);
        float dx = r * (gd - coeff * llm_to_f32(xr[i]));
        if (rr) dx += llm_to_f32(rr[i]);
        dxr[i] = llm_from_f32(dx);
    }
}

// Deterministic zero-atomic d_gamma reduction: 1 warp per column i, accumulates into d_gamma_f32.
__global__ void llm_rmsnorm_bwd_dgamma_kernel(float* __restrict__ d_gamma_f32,
        const llm_t* __restrict__ dy, const llm_t* __restrict__ x,
        const float* __restrict__ inv_rms, int N, int H) {
    int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (col >= H) return;
    float acc = 0.0f;
    for (int row = lane; row < N; row += 32) {
        float xn = llm_to_f32(x[(long)row * H + col]) * inv_rms[row];
        acc += llm_to_f32(dy[(long)row * H + col]) * xn;
    }
    acc = llm_warp_sum(acc);
    if (lane == 0) {
        d_gamma_f32[col] += acc;
    }
}

static inline void launch_llm_rmsnorm_fwd(llm_t* out, float* inv_rms, const llm_t* x,
        const llm_t* gamma, int N, int H, float eps, cudaStream_t stream, int add_one = 0) {
    int blk = (H <= 256) ? 128 : 256;
    llm_rmsnorm_fwd_kernel<<<N, blk, 0, stream>>>(out, inv_rms, x, gamma, N, H, eps, add_one);
}

static inline void launch_llm_add_rmsnorm_fwd(llm_t* sum_out, llm_t* norm_out, float* inv_rms,
        const llm_t* a, const llm_t* b, const llm_t* gamma,
        int N, int H, float eps, cudaStream_t stream, int add_one = 0) {
    int blk = (H <= 256) ? 128 : 256;
    llm_add_rmsnorm_fwd_kernel<<<N, blk, 0, stream>>>(sum_out, norm_out, inv_rms, a, b, gamma, N, H, eps, add_one);
}

static inline void launch_llm_rmsnorm_bwd(llm_t* dx_out, float* d_gamma_f32,
        const llm_t* dy, const llm_t* x, const llm_t* gamma, const float* inv_rms,
        const llm_t* grad_res, int N, int H, cudaStream_t stream, int add_one = 0) {
    int blk = (H <= 256) ? 128 : 256;
    llm_rmsnorm_bwd_dx_kernel<<<N, blk, 0, stream>>>(dx_out, dy, x, gamma, inv_rms, grad_res, N, H, add_one);
    if (d_gamma_f32) {
        int warps_per_blk = 8;
        int grid = (H + warps_per_blk - 1) / warps_per_blk;
        llm_rmsnorm_bwd_dgamma_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
            d_gamma_f32, dy, x, inv_rms, N, H);
    }
}

// ============================================================================
// 3. Fused QKV Bias + Optional Learnable QK-Norm + Split-Half RoPE (Fwd & Bwd)
// ============================================================================

// Layout: qkv_in (B*T, q_proj_dim + 2*kv_dim) -> Q (B, nh, T, d), K (B, nkv, T, d), V (B, nkv, T, d).
// Supports optional Qwen3.5 2x gated q_proj (unpacking [q_h(d), gate_h(d)] -> attn_gate_out),
// partial RoPE (rotary_dim <= d), and zero-centered (1 + w) QK-Norm!
// 1 warp per (b, h, t) head vector (supports d up to 256 cleanly).
__global__ void llm_qkv_prep_fwd_kernel(
        llm_t* __restrict__ Q, llm_t* __restrict__ K, llm_t* __restrict__ V,
        float* __restrict__ inv_rms_q, float* __restrict__ inv_rms_k,
        const llm_t* __restrict__ qkv, const llm_t* __restrict__ b_qkv,
        const llm_t* __restrict__ q_norm_w, const llm_t* __restrict__ k_norm_w,
        const float* __restrict__ rope_inv_freq, const int* __restrict__ pos_ids,
        int B, int T, int nh, int nkv, int d, float rms_eps, int pos_offset,
        llm_t* __restrict__ attn_gate_out = nullptr, int rotary_dim = 0, int norm_add_one = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_heads = B * nh * T;
    if (warp_id >= total_heads) return;

    int t = warp_id % T;
    int bh = warp_id / T;
    int h = bh % nh;
    int b = bh / nh;
    int bt = b * T + t;
    bool do_kv = (h < nkv);

    int q_dim = nh * d;
    int q_stride = attn_gate_out ? (2 * d) : d;
    int q_proj_dim = nh * q_stride;
    int kv_dim = nkv * d;
    int qkv_dim = q_proj_dim + 2 * kv_dim;
    int rot_d = (rotary_dim > 0 && rotary_dim <= d) ? rotary_dim : d;
    int rot_half = rot_d >> 1;

    const llm_t* q_src = qkv + (long)bt * qkv_dim + (long)h * q_stride;
    const llm_t* k_src = qkv + (long)bt * qkv_dim + q_proj_dim + (long)h * d;
    const llm_t* v_src = k_src + kv_dim;
    const llm_t* bq = b_qkv ? (b_qkv + (long)h * q_stride) : nullptr;
    const llm_t* bk = b_qkv ? (b_qkv + q_proj_dim + (long)h * d) : nullptr;
    const llm_t* bv = b_qkv ? (b_qkv + q_proj_dim + kv_dim + (long)h * d) : nullptr;

    llm_t* q_dst = Q + (((long)b * nh + h) * T + t) * d;
    llm_t* k_dst = K + (((long)b * nkv + h) * T + t) * d;
    llm_t* v_dst = V + (((long)b * nkv + h) * T + t) * d;

    if (attn_gate_out != nullptr) {
        const llm_t* g_src = q_src + d;
        const llm_t* bg = bq ? (bq + d) : nullptr;
        llm_t* g_dst = attn_gate_out + (long)bt * q_dim + (long)h * d;
        for (int i = lane; i < d; i += 32) {
            g_dst[i] = bg ? llm_from_f32(llm_to_f32(g_src[i]) + llm_to_f32(bg[i])) : g_src[i];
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
        if (lane == 0 && inv_rms_q) inv_rms_q[((long)b * nh + h) * T + t] = rq;
        if (do_kv) {
            rk = rsqrtf(llm_warp_sum(ss_k) / (float)d + rms_eps);
            if (lane == 0 && inv_rms_k) inv_rms_k[((long)b * nkv + h) * T + t] = rk;
        }
    }

    int pos_i = pos_ids ? pos_ids[bt] : (pos_offset + t);
    float pos = (float)(pos_i > 0 ? pos_i : 0);

    auto apply_qknorm = [&](float x, float r, const llm_t* nw, int idx) -> float {
        if (!nw) return x;
        if (norm_add_one) return llm_to_f32(llm_from_f32((x * r) * (1.0f + llm_to_f32(nw[idx]))));
        return llm_to_f32(llm_from_f32(x * r)) * llm_to_f32(nw[idx]);
    };

    // Rotary slice [0 .. rot_d - 1]
    for (int p = lane; p < rot_half; p += 32) {
        float ang = pos * rope_inv_freq[p];
        float sn, cs;
        __sincosf(ang, &sn, &cs);

        float q0 = apply_qknorm(llm_to_f32(q_src[p]) + (bq ? llm_to_f32(bq[p]) : 0.0f), rq, q_norm_w, p);
        float q1 = apply_qknorm(llm_to_f32(q_src[p + rot_half]) + (bq ? llm_to_f32(bq[p + rot_half]) : 0.0f), rq, q_norm_w, p + rot_half);
        q_dst[p]            = llm_from_f32(q0 * cs - q1 * sn);
        q_dst[p + rot_half] = llm_from_f32(q1 * cs + q0 * sn);

        if (do_kv) {
            float k0 = apply_qknorm(llm_to_f32(k_src[p]) + (bk ? llm_to_f32(bk[p]) : 0.0f), rk, k_norm_w, p);
            float k1 = apply_qknorm(llm_to_f32(k_src[p + rot_half]) + (bk ? llm_to_f32(bk[p + rot_half]) : 0.0f), rk, k_norm_w, p + rot_half);
            k_dst[p]            = llm_from_f32(k0 * cs - k1 * sn);
            k_dst[p + rot_half] = llm_from_f32(k1 * cs + k0 * sn);
        }
    }
    // Pass-through slice [rot_d .. d - 1] (only active when partial RoPE rot_d < d!)
    for (int i = rot_d + lane; i < d; i += 32) {
        float qv = apply_qknorm(llm_to_f32(q_src[i]) + (bq ? llm_to_f32(bq[i]) : 0.0f), rq, q_norm_w, i);
        q_dst[i] = llm_from_f32(qv);
        if (do_kv) {
            float kv = apply_qknorm(llm_to_f32(k_src[i]) + (bk ? llm_to_f32(bk[i]) : 0.0f), rk, k_norm_w, i);
            k_dst[i] = llm_from_f32(kv);
        }
    }
    if (do_kv) {
        for (int i = lane; i < d; i += 32) {
            float vv = llm_to_f32(v_src[i]) + (bv ? llm_to_f32(bv[i]) : 0.0f);
            v_dst[i] = llm_from_f32(vv);
        }
    }
}

// Backward: split-half (partial) RoPE bwd + optional QK-Norm bwd (regular or 1+w) + optional d_attn_gate repack!
__global__ void llm_qkv_prep_bwd_kernel(
        llm_t* __restrict__ d_qkv,
        float* __restrict__ d_q_norm_f32, float* __restrict__ d_k_norm_f32,
        const llm_t* __restrict__ dQ, const llm_t* __restrict__ dK, const llm_t* __restrict__ dV,
        const llm_t* __restrict__ qkv, const llm_t* __restrict__ b_qkv,
        const llm_t* __restrict__ q_norm_w, const llm_t* __restrict__ k_norm_w,
        const float* __restrict__ inv_rms_q, const float* __restrict__ inv_rms_k,
        const float* __restrict__ rope_inv_freq, const int* __restrict__ pos_ids,
        int B, int T, int nh, int nkv, int d, int pos_offset,
        const llm_t* __restrict__ d_attn_gate = nullptr, int rotary_dim = 0, int norm_add_one = 0) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_heads = B * nh * T;
    if (warp_id >= total_heads) return;

    int t = warp_id % T;
    int bh = warp_id / T;
    int h = bh % nh;
    int b = bh / nh;
    int bt = b * T + t;
    bool do_kv = (h < nkv);

    int q_dim = nh * d;
    int q_stride = d_attn_gate ? (2 * d) : d;
    int q_proj_dim = nh * q_stride;
    int kv_dim = nkv * d;
    int qkv_dim = q_proj_dim + 2 * kv_dim;
    int rot_d = (rotary_dim > 0 && rotary_dim <= d) ? rotary_dim : d;
    int rot_half = rot_d >> 1;
    float g_off = norm_add_one ? 1.0f : 0.0f;

    const llm_t* dq_src = dQ + (((long)b * nh + h) * T + t) * d;
    const llm_t* dk_src = dK + (((long)b * nkv + h) * T + t) * d;
    const llm_t* dv_src = dV + (((long)b * nkv + h) * T + t) * d;

    const llm_t* q_src = qkv + (long)bt * qkv_dim + (long)h * q_stride;
    const llm_t* k_src = qkv + (long)bt * qkv_dim + q_proj_dim + (long)h * d;
    const llm_t* bq = b_qkv ? (b_qkv + (long)h * q_stride) : nullptr;
    const llm_t* bk = b_qkv ? (b_qkv + q_proj_dim + (long)h * d) : nullptr;

    llm_t* dq_dst = d_qkv + (long)bt * qkv_dim + (long)h * q_stride;
    llm_t* dk_dst = d_qkv + (long)bt * qkv_dim + q_proj_dim + (long)h * d;
    llm_t* dv_dst = dk_dst + kv_dim;

    if (d_attn_gate != nullptr) {
        const llm_t* dg_src = d_attn_gate + (long)bt * q_dim + (long)h * d;
        llm_t* dg_dst = dq_dst + d;
        for (int i = lane; i < d; i += 32) dg_dst[i] = dg_src[i];
    }

    int pos_i = pos_ids ? pos_ids[bt] : (pos_offset + t);
    float pos = (float)(pos_i > 0 ? pos_i : 0);

    if (q_norm_w == nullptr) {
        for (int p = lane; p < rot_half; p += 32) {
            float ang = pos * rope_inv_freq[p];
            float sn, cs;
            __sincosf(ang, &sn, &cs);

            float dq0 = llm_to_f32(dq_src[p]);
            float dq1 = llm_to_f32(dq_src[p + rot_half]);
            dq_dst[p]            = llm_from_f32(dq0 * cs + dq1 * sn);
            dq_dst[p + rot_half] = llm_from_f32(-dq0 * sn + dq1 * cs);

            if (do_kv) {
                float dk0 = llm_to_f32(dk_src[p]);
                float dk1 = llm_to_f32(dk_src[p + rot_half]);
                dk_dst[p]            = llm_from_f32(dk0 * cs + dk1 * sn);
                dk_dst[p + rot_half] = llm_from_f32(-dk0 * sn + dk1 * cs);
            }
        }
        for (int i = rot_d + lane; i < d; i += 32) {
            dq_dst[i] = dq_src[i];
            if (do_kv) dk_dst[i] = dk_src[i];
        }
        if (do_kv) {
            for (int i = lane; i < d; i += 32) dv_dst[i] = dv_src[i];
        }
        return;
    }

    // QK-Norm path (Qwen3 / Qwen3.5): Partial RoPE bwd -> RMSNorm bwd
    float rq = inv_rms_q[((long)b * nh + h) * T + t];
    float rk = do_kv ? inv_rms_k[((long)b * nkv + h) * T + t] : 0.0f;

    float dot_q = 0.0f, dot_k = 0.0f;
    for (int p = lane; p < rot_half; p += 32) {
        float ang = pos * rope_inv_freq[p];
        float sn, cs;
        __sincosf(ang, &sn, &cs);

        float dq0 = llm_to_f32(dq_src[p]);
        float dq1 = llm_to_f32(dq_src[p + rot_half]);
        float gq0 = dq0 * cs + dq1 * sn;
        float gq1 = -dq0 * sn + dq1 * cs;
        float q0 = llm_to_f32(q_src[p]) + (bq ? llm_to_f32(bq[p]) : 0.0f);
        float q1 = llm_to_f32(q_src[p + rot_half]) + (bq ? llm_to_f32(bq[p + rot_half]) : 0.0f);
        dot_q += (gq0 * (llm_to_f32(q_norm_w[p]) + g_off)) * q0
               + (gq1 * (llm_to_f32(q_norm_w[p + rot_half]) + g_off)) * q1;
        if (d_q_norm_f32) {
            atomicAdd(&d_q_norm_f32[p], gq0 * q0 * rq);
            atomicAdd(&d_q_norm_f32[p + rot_half], gq1 * q1 * rq);
        }
        if (do_kv) {
            float dk0 = llm_to_f32(dk_src[p]);
            float dk1 = llm_to_f32(dk_src[p + rot_half]);
            float gk0 = dk0 * cs + dk1 * sn;
            float gk1 = -dk0 * sn + dk1 * cs;
            float k0 = llm_to_f32(k_src[p]) + (bk ? llm_to_f32(bk[p]) : 0.0f);
            float k1 = llm_to_f32(k_src[p + rot_half]) + (bk ? llm_to_f32(bk[p + rot_half]) : 0.0f);
            dot_k += (gk0 * (llm_to_f32(k_norm_w[p]) + g_off)) * k0
                   + (gk1 * (llm_to_f32(k_norm_w[p + rot_half]) + g_off)) * k1;
            if (d_k_norm_f32) {
                atomicAdd(&d_k_norm_f32[p], gk0 * k0 * rk);
                atomicAdd(&d_k_norm_f32[p + rot_half], gk1 * k1 * rk);
            }
        }
    }
    for (int i = rot_d + lane; i < d; i += 32) {
        float gqi = llm_to_f32(dq_src[i]);
        float qi = llm_to_f32(q_src[i]) + (bq ? llm_to_f32(bq[i]) : 0.0f);
        dot_q += (gqi * (llm_to_f32(q_norm_w[i]) + g_off)) * qi;
        if (d_q_norm_f32) atomicAdd(&d_q_norm_f32[i], gqi * qi * rq);
        if (do_kv) {
            float gki = llm_to_f32(dk_src[i]);
            float ki = llm_to_f32(k_src[i]) + (bk ? llm_to_f32(bk[i]) : 0.0f);
            dot_k += (gki * (llm_to_f32(k_norm_w[i]) + g_off)) * ki;
            if (d_k_norm_f32) atomicAdd(&d_k_norm_f32[i], gki * ki * rk);
        }
    }
    dot_q = llm_warp_sum(dot_q);
    float cq = (rq * rq / (float)d) * dot_q;
    float ck = 0.0f;
    if (do_kv) {
        dot_k = llm_warp_sum(dot_k);
        ck = (rk * rk / (float)d) * dot_k;
    }

    for (int p = lane; p < rot_half; p += 32) {
        float ang = pos * rope_inv_freq[p];
        float sn, cs;
        __sincosf(ang, &sn, &cs);

        float dq0 = llm_to_f32(dq_src[p]);
        float dq1 = llm_to_f32(dq_src[p + rot_half]);
        float gq0 = (dq0 * cs + dq1 * sn) * (llm_to_f32(q_norm_w[p]) + g_off);
        float gq1 = (-dq0 * sn + dq1 * cs) * (llm_to_f32(q_norm_w[p + rot_half]) + g_off);
        float q0 = llm_to_f32(q_src[p]) + (bq ? llm_to_f32(bq[p]) : 0.0f);
        float q1 = llm_to_f32(q_src[p + rot_half]) + (bq ? llm_to_f32(bq[p + rot_half]) : 0.0f);
        dq_dst[p]            = llm_from_f32(rq * (gq0 - cq * q0));
        dq_dst[p + rot_half] = llm_from_f32(rq * (gq1 - cq * q1));

        if (do_kv) {
            float dk0 = llm_to_f32(dk_src[p]);
            float dk1 = llm_to_f32(dk_src[p + rot_half]);
            float gk0 = (dk0 * cs + dk1 * sn) * (llm_to_f32(k_norm_w[p]) + g_off);
            float gk1 = (-dk0 * sn + dk1 * cs) * (llm_to_f32(k_norm_w[p + rot_half]) + g_off);
            float k0 = llm_to_f32(k_src[p]) + (bk ? llm_to_f32(bk[p]) : 0.0f);
            float k1 = llm_to_f32(k_src[p + rot_half]) + (bk ? llm_to_f32(bk[p + rot_half]) : 0.0f);
            dk_dst[p]            = llm_from_f32(rk * (gk0 - ck * k0));
            dk_dst[p + rot_half] = llm_from_f32(rk * (gk1 - ck * k1));
        }
    }
    for (int i = rot_d + lane; i < d; i += 32) {
        float gqi = llm_to_f32(dq_src[i]) * (llm_to_f32(q_norm_w[i]) + g_off);
        float qi = llm_to_f32(q_src[i]) + (bq ? llm_to_f32(bq[i]) : 0.0f);
        dq_dst[i] = llm_from_f32(rq * (gqi - cq * qi));
        if (do_kv) {
            float gki = llm_to_f32(dk_src[i]) * (llm_to_f32(k_norm_w[i]) + g_off);
            float ki = llm_to_f32(k_src[i]) + (bk ? llm_to_f32(bk[i]) : 0.0f);
            dk_dst[i] = llm_from_f32(rk * (gki - ck * ki));
        }
    }
    if (do_kv) {
        for (int i = lane; i < d; i += 32) dv_dst[i] = dv_src[i];
    }
}

// Qwen3.5 Full-Attention Sigmoid Output Gate: out = o_flat * sigmoid(gate)
__global__ void llm_attn_gate_fwd_kernel(llm_t* __restrict__ out,
        const llm_t* __restrict__ o_flat, const llm_t* __restrict__ gate, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = llm_to_f32(gate[i]);
        float s = 1.0f / (1.0f + expf(-g));
        out[i] = llm_from_f32(llm_to_f32(o_flat[i]) * s);
    }
}

__global__ void llm_attn_gate_bwd_kernel(llm_t* __restrict__ d_o_flat, llm_t* __restrict__ d_gate,
        const llm_t* __restrict__ d_out, const llm_t* __restrict__ o_flat,
        const llm_t* __restrict__ gate, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float dy = llm_to_f32(d_out[i]);
        float o = llm_to_f32(o_flat[i]);
        float g = llm_to_f32(gate[i]);
        float s = 1.0f / (1.0f + expf(-g));
        d_o_flat[i] = llm_from_f32(dy * s);
        d_gate[i]   = llm_from_f32(dy * o * s * (1.0f - s));
    }
}

// Deterministic zero-atomic bias gradient reduction: d_bias[c] += sum_r d_y[r, c]
__global__ void llm_bias_bwd_kernel(float* __restrict__ d_bias_f32,
        const llm_t* __restrict__ dy, int N, int C) {
    int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (col >= C) return;
    float acc = 0.0f;
    for (int r = lane; r < N; r += 32) {
        acc += llm_to_f32(dy[(long)r * C + col]);
    }
    acc = llm_warp_sum(acc);
    if (lane == 0) d_bias_f32[col] += acc;
}

// ============================================================================
// 4. Portable Base Attention (Causal Softmax + Head Transpose; any d, FP32/BF16)
// ============================================================================

__global__ void llm_causal_softmax_fwd_kernel(llm_t* __restrict__ P,
        const llm_t* __restrict__ S, const int* __restrict__ doc_ids,
        int B, int nh, int T) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= B * nh * T) return;
    int q = row % T;
    int b = row / (nh * T);
    const llm_t* sr = S + (long)row * T;
    llm_t* pr = P + (long)row * T;
    const int* db = doc_ids ? (doc_ids + (long)b * T) : nullptr;
    int dq = db ? db[q] : 0;

    if (dq < 0) {
        llm_t z = llm_from_f32(0.0f);
        for (int k = lane; k < T; k += 32) pr[k] = z;
        return;
    }

    float m = -1e30f;
    for (int k = lane; k <= q; k += 32) {
        if (!db || db[k] == dq) m = fmaxf(m, llm_to_f32(sr[k]));
    }
    m = llm_warp_max(m);

    float sum = 0.0f;
    for (int k = lane; k <= q; k += 32) {
        if (!db || db[k] == dq) sum += __expf(llm_to_f32(sr[k]) - m);
    }
    float total_sum = llm_warp_sum(sum);
    float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;

    for (int k = lane; k < T; k += 32) {
        bool ok = (k <= q) && (!db || db[k] == dq);
        pr[k] = ok ? llm_from_f32(__expf(llm_to_f32(sr[k]) - m) * inv_sum) : llm_from_f32(0.0f);
    }
}

__global__ void llm_causal_softmax_bwd_kernel(llm_t* __restrict__ dS,
        const llm_t* __restrict__ P, const llm_t* __restrict__ dP,
        const int* __restrict__ doc_ids,
        int B, int nh, int T, float scale) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= B * nh * T) return;
    int q = row % T;
    int b = row / (nh * T);
    const llm_t* pr = P + (long)row * T;
    const llm_t* dpr = dP + (long)row * T;
    llm_t* dsr = dS + (long)row * T;
    const int* db = doc_ids ? (doc_ids + (long)b * T) : nullptr;
    int dq = db ? db[q] : 0;

    if (dq < 0) {
        llm_t z = llm_from_f32(0.0f);
        for (int k = lane; k < T; k += 32) dsr[k] = z;
        return;
    }

    float dot = 0.0f;
    for (int k = lane; k <= q; k += 32) {
        if (!db || db[k] == dq) dot += llm_to_f32(pr[k]) * llm_to_f32(dpr[k]);
    }
    dot = llm_warp_sum(dot);

    for (int k = lane; k < T; k += 32) {
        bool ok = (k <= q) && (!db || db[k] == dq);
        dsr[k] = ok ? llm_from_f32(scale * llm_to_f32(pr[k]) * (llm_to_f32(dpr[k]) - dot))
                    : llm_from_f32(0.0f);
    }
}

__global__ void llm_heads_to_flat_kernel(llm_t* __restrict__ dst,
        const llm_t* __restrict__ src, int B, int nh, int T, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int q_dim = nh * d;
    long total = (long)B * T * q_dim;
    if (idx >= total) return;
    int c = (int)(idx % q_dim);
    int bt = (int)(idx / q_dim);
    int t = bt % T;
    int b = bt / T;
    int h = c / d;
    int di = c % d;
    dst[idx] = src[(((long)b * nh + h) * T + t) * d + di];
}

__global__ void llm_flat_to_heads_kernel(llm_t* __restrict__ dst,
        const llm_t* __restrict__ src, int B, int nh, int T, int d) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int q_dim = nh * d;
    long total = (long)B * T * q_dim;
    if (idx >= total) return;
    int c = (int)(idx % q_dim);
    int bt = (int)(idx / q_dim);
    int t = bt % T;
    int b = bt / T;
    int h = c / d;
    int di = c % d;
    dst[(((long)b * nh + h) * T + t) * d + di] = src[idx];
}

// ============================================================================
// 5. Ampere Fast Path: BF16 Tensor Core FlashAttention-2 (d=64 & d=128, GQA/MQA)
// ============================================================================

#if !defined(LLM_PRECISION_FLOAT)

__device__ __forceinline__ unsigned llm_fa_pack_f2(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ unsigned llm_fa_pack_b2(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 p = __halves2bfloat162(a, b);
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ void llm_fa_mma16x8(
        float& d0, float& d1, float& d2, float& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void llm_fa_frags_to_A(
        unsigned a[4], const float c0[4], const float c1[4]) {
    a[0] = llm_fa_pack_f2(c0[0], c0[1]);
    a[1] = llm_fa_pack_f2(c0[2], c0[3]);
    a[2] = llm_fa_pack_f2(c1[0], c1[1]);
    a[3] = llm_fa_pack_f2(c1[2], c1[3]);
}

__device__ __forceinline__ unsigned llm_fa_ld_b2_safe(
        const __nv_bfloat16* base, long row_stride, int row, int col, int R, int C) {
    if (row >= R || col >= C) return 0u;
    return *(const unsigned*)(base + (long)row * row_stride + col);
}

__device__ __forceinline__ void llm_fa_st_f2_safe(
        __nv_bfloat16* base, long row_stride, int row, int col, int R, int C,
        float x, float y) {
    if (row < R && col < C) {
        *(unsigned*)(base + (long)row * row_stride + col) = llm_fa_pack_f2(x, y);
    }
}

__global__ void llm_flash_bwd_pre_D_kernel(float* __restrict__ D_out,
        const __nv_bfloat16* __restrict__ o_flat,
        const __nv_bfloat16* __restrict__ do_flat,
        int B, int T, int nh, int d) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= B * nh * T) return;
    int t = warp_id % T;
    int bh = warp_id / T;
    int h = bh % nh;
    int b = bh / nh;
    int q_dim = nh * d;
    const __nv_bfloat16* op = o_flat + ((long)b * T + t) * q_dim + (long)h * d;
    const __nv_bfloat16* dop = do_flat + ((long)b * T + t) * q_dim + (long)h * d;
    float s = 0.0f;
    for (int i = lane; i < d; i += 32) {
        s += __bfloat162float(op[i]) * __bfloat162float(dop[i]);
    }
    s = llm_warp_sum(s);
    if (lane == 0) D_out[(long)bh * T + t] = s;
}

// Causal FlashAttention-2 Forward (Ampere BF16 Tensor Cores, base-2 exp2f, d=64 or d=128).
template <int D_PAD, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) llm_flash_attn_fwd_kernel(
        __nv_bfloat16* __restrict__ o_flat,
        float* __restrict__ lse_out,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const int* __restrict__ doc_ids,
        int B, int nh, int nkv, int T, int d, float scale) {
    constexpr int NK = D_PAD / 16;
    constexpr int NCOLS = D_PAD / 8;
    constexpr int S_LD = D_PAD + 8;
    float scale_log2 = scale * LLM_LOG2E;

    __shared__ __nv_bfloat16 s_K[16 * S_LD];
    __shared__ __nv_bfloat16 s_V[16 * S_LD];
    __shared__ int s_doc[16];

    int n_tiles = (T + 15) >> 4;
    int n_qgroups = (n_tiles + WARPS - 1) / WARPS;
    int qg = blockIdx.x % n_qgroups;
    int bh = blockIdx.x / n_qgroups;
    int b = bh / nh;
    int h = bh % nh;
    int group = nh / nkv;
    int bkv = b * nkv + (h / group);
    int q_dim = nh * d;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int q_tile = qg * WARPS + warp;
    int q_start = q_tile * 16;
    bool q_active = q_tile < n_tiles;

    const __nv_bfloat16* Q_bh = Q + (long)bh * T * d;
    const __nv_bfloat16* K_bh = K + (long)bkv * T * d;
    const __nv_bfloat16* V_bh = V + (long)bkv * T * d;

    unsigned q_frags[NK][4];
    #pragma unroll
    for (int ks = 0; ks < NK; ks++) {
        int ko = ks * 16;
        q_frags[ks][0] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0, T, d);
        q_frags[ks][1] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0, T, d);
        q_frags[ks][2] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0 + 8, T, d);
        q_frags[ks][3] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0 + 8, T, d);
    }

    int q0 = q_start + r0;
    int q8 = q_start + r8;
    int q_end = min(q_start + 15, T - 1);
    const int* doc_b = doc_ids ? (doc_ids + (long)b * T) : nullptr;
    int dq0 = (q0 < T) ? (doc_b ? doc_b[q0] : 0) : -1;
    int dq8 = (q8 < T) ? (doc_b ? doc_b[q8] : 0) : -1;

    float o_acc[NCOLS][4];
    #pragma unroll
    for (int nc = 0; nc < NCOLS; nc++) {
        o_acc[nc][0] = 0.0f; o_acc[nc][1] = 0.0f;
        o_acc[nc][2] = 0.0f; o_acc[nc][3] = 0.0f;
    }
    float m0 = -1e30f, m8 = -1e30f;
    float l0 = 0.0f, l8 = 0.0f;

    int blk_q_max = min(T - 1, (qg * WARPS + WARPS) * 16 - 1);
    int max_kv_tile = min(n_tiles - 1, blk_q_max >> 4);

    for (int j = 0; j <= max_kv_tile; j++) {
        int k_start = j * 16;
        constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2);
        #pragma unroll
        for (int idx = tid; idx < PAIRS_PER_TILE; idx += WARPS * 32) {
            int kr = idx / (D_PAD / 2);
            int kc = (idx % (D_PAD / 2)) * 2;
            *(unsigned*)&s_K[kr * S_LD + kc] = llm_fa_ld_b2_safe(K_bh, d, k_start + kr, kc, T, d);
            *(unsigned*)&s_V[kr * S_LD + kc] = llm_fa_ld_b2_safe(V_bh, d, k_start + kr, kc, T, d);
        }
        if (tid < 16) {
            int ki = k_start + tid;
            s_doc[tid] = (ki < T) ? (doc_b ? doc_b[ki] : 0) : -1;
        }
        __syncthreads();

        if (q_active && k_start <= q_end) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < NK; ks++) {
                int ko = ks * 16;
                unsigned b0_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0];
                unsigned b1_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0 + 8];
                llm_fa_mma16x8(s0[0], s0[1], s0[2], s0[3],
                    q_frags[ks][0], q_frags[ks][1], q_frags[ks][2], q_frags[ks][3],
                    b0_0, b1_0);
                unsigned b0_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0];
                unsigned b1_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0 + 8];
                llm_fa_mma16x8(s1[0], s1[1], s1[2], s1[3],
                    q_frags[ks][0], q_frags[ks][1], q_frags[ks][2], q_frags[ks][3],
                    b0_1, b1_1);
            }

            int kc0 = k_start + c0, kc1 = kc0 + 1, kc8 = kc0 + 8, kc9 = kc0 + 9;
            int dk0 = s_doc[c0], dk1 = s_doc[c0 + 1], dk8 = s_doc[c0 + 8], dk9 = s_doc[c0 + 9];
            bool ok00 = (kc0 <= q0) && (dq0 >= 0) && (dk0 == dq0);
            bool ok01 = (kc1 <= q0) && (dq0 >= 0) && (dk1 == dq0);
            bool ok10 = (kc8 <= q0) && (dq0 >= 0) && (dk8 == dq0);
            bool ok11 = (kc9 <= q0) && (dq0 >= 0) && (dk9 == dq0);
            bool ok02 = (kc0 <= q8) && (dq8 >= 0) && (dk0 == dq8);
            bool ok03 = (kc1 <= q8) && (dq8 >= 0) && (dk1 == dq8);
            bool ok12 = (kc8 <= q8) && (dq8 >= 0) && (dk8 == dq8);
            bool ok13 = (kc9 <= q8) && (dq8 >= 0) && (dk9 == dq8);

            s0[0] = ok00 ? s0[0] * scale_log2 : -1e30f;
            s0[1] = ok01 ? s0[1] * scale_log2 : -1e30f;
            s1[0] = ok10 ? s1[0] * scale_log2 : -1e30f;
            s1[1] = ok11 ? s1[1] * scale_log2 : -1e30f;
            s0[2] = ok02 ? s0[2] * scale_log2 : -1e30f;
            s0[3] = ok03 ? s0[3] * scale_log2 : -1e30f;
            s1[2] = ok12 ? s1[2] * scale_log2 : -1e30f;
            s1[3] = ok13 ? s1[3] * scale_log2 : -1e30f;

            float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            float rm8 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm8 = fmaxf(rm8, __shfl_xor_sync(0xffffffff, rm8, 1));
            rm8 = fmaxf(rm8, __shfl_xor_sync(0xffffffff, rm8, 2));

            float m0n = fmaxf(m0, rm0);
            float m8n = fmaxf(m8, rm8);
            float a0 = (m0 <= -1e29f) ? 0.0f : exp2f(m0 - m0n);
            float a8 = (m8 <= -1e29f) ? 0.0f : exp2f(m8 - m8n);

            s0[0] = ok00 ? exp2f(s0[0] - m0n) : 0.0f;
            s0[1] = ok01 ? exp2f(s0[1] - m0n) : 0.0f;
            s1[0] = ok10 ? exp2f(s1[0] - m0n) : 0.0f;
            s1[1] = ok11 ? exp2f(s1[1] - m0n) : 0.0f;
            s0[2] = ok02 ? exp2f(s0[2] - m8n) : 0.0f;
            s0[3] = ok03 ? exp2f(s0[3] - m8n) : 0.0f;
            s1[2] = ok12 ? exp2f(s1[2] - m8n) : 0.0f;
            s1[3] = ok13 ? exp2f(s1[3] - m8n) : 0.0f;

            float t0 = s0[0] + s0[1] + s1[0] + s1[1];
            float t8 = s0[2] + s0[3] + s1[2] + s1[3];
            t0 += __shfl_xor_sync(0xffffffff, t0, 1);
            t0 += __shfl_xor_sync(0xffffffff, t0, 2);
            t8 += __shfl_xor_sync(0xffffffff, t8, 1);
            t8 += __shfl_xor_sync(0xffffffff, t8, 2);

            l0 = l0 * a0 + t0;
            l8 = l8 * a8 + t8;
            m0 = m0n;
            m8 = m8n;

            unsigned pA[4];
            llm_fa_frags_to_A(pA, s0, s1);
            #pragma unroll
            for (int nc = 0; nc < NCOLS; nc++) {
                o_acc[nc][0] *= a0; o_acc[nc][1] *= a0;
                o_acc[nc][2] *= a8; o_acc[nc][3] *= a8;
                int ncol = nc * 8 + r0;
                unsigned vb0 = llm_fa_pack_b2(s_V[c0 * S_LD + ncol], s_V[(c0 + 1) * S_LD + ncol]);
                unsigned vb1 = llm_fa_pack_b2(s_V[(c0 + 8) * S_LD + ncol], s_V[(c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(o_acc[nc][0], o_acc[nc][1], o_acc[nc][2], o_acc[nc][3],
                    pA[0], pA[1], pA[2], pA[3], vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (q_active) {
        float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv8 = (l8 > 0.0f) ? (1.0f / l8) : 0.0f;
        __nv_bfloat16* O_bh = o_flat + (long)b * T * q_dim + (long)h * d;
        #pragma unroll
        for (int nc = 0; nc < NCOLS; nc++) {
            int col = nc * 8 + c0;
            llm_fa_st_f2_safe(O_bh, q_dim, q0, col, T, d, o_acc[nc][0] * inv0, o_acc[nc][1] * inv0);
            llm_fa_st_f2_safe(O_bh, q_dim, q8, col, T, d, o_acc[nc][2] * inv8, o_acc[nc][3] * inv8);
        }
        if ((lane & 3) == 0) {
            if (q0 < T) lse_out[(long)bh * T + q0] = (l0 > 0.0f) ? (m0 + log2f(l0)) : 0.0f;
            if (q8 < T) lse_out[(long)bh * T + q8] = (l8 > 0.0f) ? (m8 + log2f(l8)) : 0.0f;
        }
    }
}

// Deterministic FlashAttention-2 Backward Pass 1 (dK, dV) — zero atomics, GQA/MQA, d=64 or d=128.
// For D_PAD=128, keeps K_own/V_own in smem (2 warps/blk -> 26 KB smem) to guarantee 0 register spills!
template <int D_PAD, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) llm_flash_attn_bwd_dkv_kernel(
        __nv_bfloat16* __restrict__ dK,
        __nv_bfloat16* __restrict__ dV,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const __nv_bfloat16* __restrict__ do_flat,
        const float* __restrict__ lse,
        const float* __restrict__ D_in,
        const int* __restrict__ doc_ids,
        int B, int nh, int nkv, int T, int d, float scale) {
    constexpr int NK = D_PAD / 16;
    constexpr int NCOLS = D_PAD / 8;
    constexpr int S_LD = D_PAD + 8;
    constexpr bool KV_IN_SMEM = (D_PAD >= 128);
    float scale_log2 = scale * LLM_LOG2E;

    __shared__ __nv_bfloat16 s_Q[16 * S_LD];
    __shared__ __nv_bfloat16 s_dO[16 * S_LD];
    __shared__ __nv_bfloat16 s_Kown[KV_IN_SMEM ? (WARPS * 16 * S_LD) : 1];
    __shared__ __nv_bfloat16 s_Vown[KV_IN_SMEM ? (WARPS * 16 * S_LD) : 1];
    __shared__ float s_lse[16];
    __shared__ float s_D[16];
    __shared__ int s_doc[16];

    int n_tiles = (T + 15) >> 4;
    int n_kgroups = (n_tiles + WARPS - 1) / WARPS;
    int kg = blockIdx.x % n_kgroups;
    int bkv = blockIdx.x / n_kgroups;
    int b = bkv / nkv;
    int kvh = bkv % nkv;
    int group = nh / nkv;
    int q_dim = nh * d;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int kv_tile = kg * WARPS + warp;
    int k_start = kv_tile * 16;
    bool k_active = kv_tile < n_tiles;

    const __nv_bfloat16* K_bh = K + (long)bkv * T * d;
    const __nv_bfloat16* V_bh = V + (long)bkv * T * d;

    unsigned k_frags[KV_IN_SMEM ? 1 : NK][4];
    unsigned v_frags[KV_IN_SMEM ? 1 : NK][4];
    if constexpr (KV_IN_SMEM) {
        __nv_bfloat16* my_K = s_Kown + warp * 16 * S_LD;
        __nv_bfloat16* my_V = s_Vown + warp * 16 * S_LD;
        constexpr int PAIRS = 16 * (D_PAD / 2);
        for (int idx = lane; idx < PAIRS; idx += 32) {
            int kr = idx / (D_PAD / 2);
            int kc = (idx % (D_PAD / 2)) * 2;
            *(unsigned*)&my_K[kr * S_LD + kc] = llm_fa_ld_b2_safe(K_bh, d, k_start + kr, kc, T, d);
            *(unsigned*)&my_V[kr * S_LD + kc] = llm_fa_ld_b2_safe(V_bh, d, k_start + kr, kc, T, d);
        }
        __syncwarp();
    } else {
        #pragma unroll
        for (int ks = 0; ks < NK; ks++) {
            int ko = ks * 16;
            k_frags[ks][0] = llm_fa_ld_b2_safe(K_bh, d, k_start + r0, ko + c0, T, d);
            k_frags[ks][1] = llm_fa_ld_b2_safe(K_bh, d, k_start + r8, ko + c0, T, d);
            k_frags[ks][2] = llm_fa_ld_b2_safe(K_bh, d, k_start + r0, ko + c0 + 8, T, d);
            k_frags[ks][3] = llm_fa_ld_b2_safe(K_bh, d, k_start + r8, ko + c0 + 8, T, d);
            v_frags[ks][0] = llm_fa_ld_b2_safe(V_bh, d, k_start + r0, ko + c0, T, d);
            v_frags[ks][1] = llm_fa_ld_b2_safe(V_bh, d, k_start + r8, ko + c0, T, d);
            v_frags[ks][2] = llm_fa_ld_b2_safe(V_bh, d, k_start + r0, ko + c0 + 8, T, d);
            v_frags[ks][3] = llm_fa_ld_b2_safe(V_bh, d, k_start + r8, ko + c0 + 8, T, d);
        }
    }

    int k0 = k_start + r0;
    int k8 = k_start + r8;
    const int* doc_b = doc_ids ? (doc_ids + (long)b * T) : nullptr;
    int dk0 = (k0 < T) ? (doc_b ? doc_b[k0] : 0) : -1;
    int dk8 = (k8 < T) ? (doc_b ? doc_b[k8] : 0) : -1;

    float dk_acc[NCOLS][4], dv_acc[NCOLS][4];
    #pragma unroll
    for (int nc = 0; nc < NCOLS; nc++) {
        dk_acc[nc][0] = 0.0f; dk_acc[nc][1] = 0.0f;
        dk_acc[nc][2] = 0.0f; dk_acc[nc][3] = 0.0f;
        dv_acc[nc][0] = 0.0f; dv_acc[nc][1] = 0.0f;
        dv_acc[nc][2] = 0.0f; dv_acc[nc][3] = 0.0f;
    }

    for (int g = 0; g < group; g++) {
        int h = kvh * group + g;
        int bh = b * nh + h;
        const __nv_bfloat16* Q_bh = Q + (long)bh * T * d;
        const __nv_bfloat16* dO_bh = do_flat + (long)b * T * q_dim + (long)h * d;
        const float* lse_bh = lse + (long)bh * T;
        const float* D_bh = D_in + (long)bh * T;

        for (int i = kg * WARPS; i < n_tiles; i++) {
            int q_start = i * 16;
            constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2);
            #pragma unroll
            for (int idx = tid; idx < PAIRS_PER_TILE; idx += WARPS * 32) {
                int qr = idx / (D_PAD / 2);
                int qc = (idx % (D_PAD / 2)) * 2;
                *(unsigned*)&s_Q[qr * S_LD + qc] = llm_fa_ld_b2_safe(Q_bh, d, q_start + qr, qc, T, d);
                *(unsigned*)&s_dO[qr * S_LD + qc] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + qr, qc, T, d);
            }
            if (tid < 16) {
                int qi = q_start + tid;
                s_lse[tid] = (qi < T) ? lse_bh[qi] : 0.0f;
                s_D[tid] = (qi < T) ? D_bh[qi] : 0.0f;
                s_doc[tid] = (qi < T) ? (doc_b ? doc_b[qi] : 0) : -1;
            }
            __syncthreads();

            if (k_active && i >= kv_tile) {
                float st0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float st1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dpt0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dpt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ks = 0; ks < NK; ks++) {
                    int ko = ks * 16;
                    unsigned ka0, ka1, ka2, ka3, va0, va1, va2, va3;
                    if constexpr (KV_IN_SMEM) {
                        const __nv_bfloat16* my_K = s_Kown + warp * 16 * S_LD;
                        const __nv_bfloat16* my_V = s_Vown + warp * 16 * S_LD;
                        ka0 = *(const unsigned*)&my_K[r0 * S_LD + ko + c0];
                        ka1 = *(const unsigned*)&my_K[r8 * S_LD + ko + c0];
                        ka2 = *(const unsigned*)&my_K[r0 * S_LD + ko + c0 + 8];
                        ka3 = *(const unsigned*)&my_K[r8 * S_LD + ko + c0 + 8];
                        va0 = *(const unsigned*)&my_V[r0 * S_LD + ko + c0];
                        va1 = *(const unsigned*)&my_V[r8 * S_LD + ko + c0];
                        va2 = *(const unsigned*)&my_V[r0 * S_LD + ko + c0 + 8];
                        va3 = *(const unsigned*)&my_V[r8 * S_LD + ko + c0 + 8];
                    } else {
                        ka0 = k_frags[ks][0]; ka1 = k_frags[ks][1]; ka2 = k_frags[ks][2]; ka3 = k_frags[ks][3];
                        va0 = v_frags[ks][0]; va1 = v_frags[ks][1]; va2 = v_frags[ks][2]; va3 = v_frags[ks][3];
                    }
                    unsigned qb0_0 = *(const unsigned*)&s_Q[r0 * S_LD + ko + c0];
                    unsigned qb1_0 = *(const unsigned*)&s_Q[r0 * S_LD + ko + c0 + 8];
                    unsigned qb0_1 = *(const unsigned*)&s_Q[r8 * S_LD + ko + c0];
                    unsigned qb1_1 = *(const unsigned*)&s_Q[r8 * S_LD + ko + c0 + 8];
                    llm_fa_mma16x8(st0[0], st0[1], st0[2], st0[3], ka0, ka1, ka2, ka3, qb0_0, qb1_0);
                    llm_fa_mma16x8(st1[0], st1[1], st1[2], st1[3], ka0, ka1, ka2, ka3, qb0_1, qb1_1);

                    unsigned ob0_0 = *(const unsigned*)&s_dO[r0 * S_LD + ko + c0];
                    unsigned ob1_0 = *(const unsigned*)&s_dO[r0 * S_LD + ko + c0 + 8];
                    unsigned ob0_1 = *(const unsigned*)&s_dO[r8 * S_LD + ko + c0];
                    unsigned ob1_1 = *(const unsigned*)&s_dO[r8 * S_LD + ko + c0 + 8];
                    llm_fa_mma16x8(dpt0[0], dpt0[1], dpt0[2], dpt0[3], va0, va1, va2, va3, ob0_0, ob1_0);
                    llm_fa_mma16x8(dpt1[0], dpt1[1], dpt1[2], dpt1[3], va0, va1, va2, va3, ob0_1, ob1_1);
                }

                int qc0 = q_start + c0, qc1 = qc0 + 1, qc8 = qc0 + 8, qc9 = qc0 + 9;
                float lc0 = s_lse[c0], lc1 = s_lse[c0 + 1];
                float lc8 = s_lse[c0 + 8], lc9 = s_lse[c0 + 9];
                float dc0 = s_D[c0], dc1 = s_D[c0 + 1];
                float dc8 = s_D[c0 + 8], dc9 = s_D[c0 + 9];

                int dqc0 = s_doc[c0], dqc1 = s_doc[c0 + 1], dqc8 = s_doc[c0 + 8], dqc9 = s_doc[c0 + 9];
                bool ok00 = (k0 <= qc0) && (dk0 >= 0) && (dqc0 == dk0);
                bool ok01 = (k0 <= qc1) && (dk0 >= 0) && (dqc1 == dk0);
                bool ok10 = (k0 <= qc8) && (dk0 >= 0) && (dqc8 == dk0);
                bool ok11 = (k0 <= qc9) && (dk0 >= 0) && (dqc9 == dk0);
                bool ok02 = (k8 <= qc0) && (dk8 >= 0) && (dqc0 == dk8);
                bool ok03 = (k8 <= qc1) && (dk8 >= 0) && (dqc1 == dk8);
                bool ok12 = (k8 <= qc8) && (dk8 >= 0) && (dqc8 == dk8);
                bool ok13 = (k8 <= qc9) && (dk8 >= 0) && (dqc9 == dk8);

                float pt0[4], pt1[4], dst0[4], dst1[4];
                pt0[0] = ok00 ? exp2f(st0[0] * scale_log2 - lc0) : 0.0f;
                pt0[1] = ok01 ? exp2f(st0[1] * scale_log2 - lc1) : 0.0f;
                pt1[0] = ok10 ? exp2f(st1[0] * scale_log2 - lc8) : 0.0f;
                pt1[1] = ok11 ? exp2f(st1[1] * scale_log2 - lc9) : 0.0f;
                pt0[2] = ok02 ? exp2f(st0[2] * scale_log2 - lc0) : 0.0f;
                pt0[3] = ok03 ? exp2f(st0[3] * scale_log2 - lc1) : 0.0f;
                pt1[2] = ok12 ? exp2f(st1[2] * scale_log2 - lc8) : 0.0f;
                pt1[3] = ok13 ? exp2f(st1[3] * scale_log2 - lc9) : 0.0f;

                dst0[0] = ok00 ? scale * pt0[0] * (dpt0[0] - dc0) : 0.0f;
                dst0[1] = ok01 ? scale * pt0[1] * (dpt0[1] - dc1) : 0.0f;
                dst1[0] = ok10 ? scale * pt1[0] * (dpt1[0] - dc8) : 0.0f;
                dst1[1] = ok11 ? scale * pt1[1] * (dpt1[1] - dc9) : 0.0f;
                dst0[2] = ok02 ? scale * pt0[2] * (dpt0[2] - dc0) : 0.0f;
                dst0[3] = ok03 ? scale * pt0[3] * (dpt0[3] - dc1) : 0.0f;
                dst1[2] = ok12 ? scale * pt1[2] * (dpt1[2] - dc8) : 0.0f;
                dst1[3] = ok13 ? scale * pt1[3] * (dpt1[3] - dc9) : 0.0f;

                unsigned ptA[4], dstA[4];
                llm_fa_frags_to_A(ptA, pt0, pt1);
                llm_fa_frags_to_A(dstA, dst0, dst1);
                #pragma unroll
                for (int nc = 0; nc < NCOLS; nc++) {
                    int ncol = nc * 8 + r0;
                    unsigned dob0 = llm_fa_pack_b2(s_dO[c0 * S_LD + ncol], s_dO[(c0 + 1) * S_LD + ncol]);
                    unsigned dob1 = llm_fa_pack_b2(s_dO[(c0 + 8) * S_LD + ncol], s_dO[(c0 + 9) * S_LD + ncol]);
                    llm_fa_mma16x8(dv_acc[nc][0], dv_acc[nc][1], dv_acc[nc][2], dv_acc[nc][3],
                        ptA[0], ptA[1], ptA[2], ptA[3], dob0, dob1);

                    unsigned qb0 = llm_fa_pack_b2(s_Q[c0 * S_LD + ncol], s_Q[(c0 + 1) * S_LD + ncol]);
                    unsigned qb1 = llm_fa_pack_b2(s_Q[(c0 + 8) * S_LD + ncol], s_Q[(c0 + 9) * S_LD + ncol]);
                    llm_fa_mma16x8(dk_acc[nc][0], dk_acc[nc][1], dk_acc[nc][2], dk_acc[nc][3],
                        dstA[0], dstA[1], dstA[2], dstA[3], qb0, qb1);
                }
            }
            __syncthreads();
        }
    }

    if (k_active) {
        __nv_bfloat16* dK_bh = dK + (long)bkv * T * d;
        __nv_bfloat16* dV_bh = dV + (long)bkv * T * d;
        #pragma unroll
        for (int nc = 0; nc < NCOLS; nc++) {
            int col = nc * 8 + c0;
            llm_fa_st_f2_safe(dK_bh, d, k0, col, T, d, dk_acc[nc][0], dk_acc[nc][1]);
            llm_fa_st_f2_safe(dK_bh, d, k8, col, T, d, dk_acc[nc][2], dk_acc[nc][3]);
            llm_fa_st_f2_safe(dV_bh, d, k0, col, T, d, dv_acc[nc][0], dv_acc[nc][1]);
            llm_fa_st_f2_safe(dV_bh, d, k8, col, T, d, dv_acc[nc][2], dv_acc[nc][3]);
        }
    }
}

// Deterministic FlashAttention-2 Backward Pass 2 (dQ) — zero atomics, d=64 or d=128.
template <int D_PAD, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) llm_flash_attn_bwd_dq_kernel(
        __nv_bfloat16* __restrict__ dQ,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const __nv_bfloat16* __restrict__ do_flat,
        const float* __restrict__ lse,
        const float* __restrict__ D_in,
        const int* __restrict__ doc_ids,
        int B, int nh, int nkv, int T, int d, float scale) {
    constexpr int NK = D_PAD / 16;
    constexpr int NCOLS = D_PAD / 8;
    constexpr int S_LD = D_PAD + 8;
    constexpr bool Q_IN_SMEM = (D_PAD >= 128);
    float scale_log2 = scale * LLM_LOG2E;

    __shared__ __nv_bfloat16 s_K[16 * S_LD];
    __shared__ __nv_bfloat16 s_V[16 * S_LD];
    __shared__ __nv_bfloat16 s_Qown[Q_IN_SMEM ? (WARPS * 16 * S_LD) : 1];
    __shared__ __nv_bfloat16 s_dOown[Q_IN_SMEM ? (WARPS * 16 * S_LD) : 1];
    __shared__ int s_doc[16];

    int n_tiles = (T + 15) >> 4;
    int n_qgroups = (n_tiles + WARPS - 1) / WARPS;
    int qg = blockIdx.x % n_qgroups;
    int bh = blockIdx.x / n_qgroups;
    int b = bh / nh;
    int h = bh % nh;
    int group = nh / nkv;
    int bkv = b * nkv + (h / group);
    int q_dim = nh * d;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int q_tile = qg * WARPS + warp;
    int q_start = q_tile * 16;
    bool q_active = q_tile < n_tiles;

    const __nv_bfloat16* Q_bh = Q + (long)bh * T * d;
    const __nv_bfloat16* K_bh = K + (long)bkv * T * d;
    const __nv_bfloat16* V_bh = V + (long)bkv * T * d;
    const __nv_bfloat16* dO_bh = do_flat + (long)b * T * q_dim + (long)h * d;
    const float* lse_bh = lse + (long)bh * T;
    const float* D_bh = D_in + (long)bh * T;

    unsigned q_frags[Q_IN_SMEM ? 1 : NK][4];
    unsigned do_frags[Q_IN_SMEM ? 1 : NK][4];
    if constexpr (Q_IN_SMEM) {
        __nv_bfloat16* my_Q = s_Qown + warp * 16 * S_LD;
        __nv_bfloat16* my_dO = s_dOown + warp * 16 * S_LD;
        constexpr int PAIRS = 16 * (D_PAD / 2);
        for (int idx = lane; idx < PAIRS; idx += 32) {
            int qr = idx / (D_PAD / 2);
            int qc = (idx % (D_PAD / 2)) * 2;
            *(unsigned*)&my_Q[qr * S_LD + qc] = llm_fa_ld_b2_safe(Q_bh, d, q_start + qr, qc, T, d);
            *(unsigned*)&my_dO[qr * S_LD + qc] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + qr, qc, T, d);
        }
        __syncwarp();
    } else {
        #pragma unroll
        for (int ks = 0; ks < NK; ks++) {
            int ko = ks * 16;
            q_frags[ks][0] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0, T, d);
            q_frags[ks][1] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0, T, d);
            q_frags[ks][2] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0 + 8, T, d);
            q_frags[ks][3] = llm_fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0 + 8, T, d);
            do_frags[ks][0] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + r0, ko + c0, T, d);
            do_frags[ks][1] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + r8, ko + c0, T, d);
            do_frags[ks][2] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + r0, ko + c0 + 8, T, d);
            do_frags[ks][3] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + r8, ko + c0 + 8, T, d);
        }
    }

    int q0 = q_start + r0;
    int q8 = q_start + r8;
    const int* doc_b = doc_ids ? (doc_ids + (long)b * T) : nullptr;
    int dq0 = (q0 < T) ? (doc_b ? doc_b[q0] : 0) : -1;
    int dq8 = (q8 < T) ? (doc_b ? doc_b[q8] : 0) : -1;
    float lse0 = (q0 < T) ? lse_bh[q0] : 0.0f;
    float lse8 = (q8 < T) ? lse_bh[q8] : 0.0f;
    float D0 = (q0 < T) ? D_bh[q0] : 0.0f;
    float D8 = (q8 < T) ? D_bh[q8] : 0.0f;
    int q_end = min(q_start + 15, T - 1);

    float dq_acc[NCOLS][4];
    #pragma unroll
    for (int nc = 0; nc < NCOLS; nc++) {
        dq_acc[nc][0] = 0.0f; dq_acc[nc][1] = 0.0f;
        dq_acc[nc][2] = 0.0f; dq_acc[nc][3] = 0.0f;
    }

    int blk_q_max = min(T - 1, (qg * WARPS + WARPS) * 16 - 1);
    int max_kv_tile = min(n_tiles - 1, blk_q_max >> 4);

    for (int j = 0; j <= max_kv_tile; j++) {
        int k_start = j * 16;
        constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2);
        #pragma unroll
        for (int idx = tid; idx < PAIRS_PER_TILE; idx += WARPS * 32) {
            int kr = idx / (D_PAD / 2);
            int kc = (idx % (D_PAD / 2)) * 2;
            *(unsigned*)&s_K[kr * S_LD + kc] = llm_fa_ld_b2_safe(K_bh, d, k_start + kr, kc, T, d);
            *(unsigned*)&s_V[kr * S_LD + kc] = llm_fa_ld_b2_safe(V_bh, d, k_start + kr, kc, T, d);
        }
        if (tid < 16) {
            int ki = k_start + tid;
            s_doc[tid] = (ki < T) ? (doc_b ? doc_b[ki] : 0) : -1;
        }
        __syncthreads();

        if (q_active && k_start <= q_end) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < NK; ks++) {
                int ko = ks * 16;
                unsigned qa0, qa1, qa2, qa3, oa0, oa1, oa2, oa3;
                if constexpr (Q_IN_SMEM) {
                    const __nv_bfloat16* my_Q = s_Qown + warp * 16 * S_LD;
                    const __nv_bfloat16* my_dO = s_dOown + warp * 16 * S_LD;
                    qa0 = *(const unsigned*)&my_Q[r0 * S_LD + ko + c0];
                    qa1 = *(const unsigned*)&my_Q[r8 * S_LD + ko + c0];
                    qa2 = *(const unsigned*)&my_Q[r0 * S_LD + ko + c0 + 8];
                    qa3 = *(const unsigned*)&my_Q[r8 * S_LD + ko + c0 + 8];
                    oa0 = *(const unsigned*)&my_dO[r0 * S_LD + ko + c0];
                    oa1 = *(const unsigned*)&my_dO[r8 * S_LD + ko + c0];
                    oa2 = *(const unsigned*)&my_dO[r0 * S_LD + ko + c0 + 8];
                    oa3 = *(const unsigned*)&my_dO[r8 * S_LD + ko + c0 + 8];
                } else {
                    qa0 = q_frags[ks][0]; qa1 = q_frags[ks][1]; qa2 = q_frags[ks][2]; qa3 = q_frags[ks][3];
                    oa0 = do_frags[ks][0]; oa1 = do_frags[ks][1]; oa2 = do_frags[ks][2]; oa3 = do_frags[ks][3];
                }
                unsigned kb0_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0];
                unsigned kb1_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0 + 8];
                unsigned kb0_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0];
                unsigned kb1_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0 + 8];
                llm_fa_mma16x8(s0[0], s0[1], s0[2], s0[3], qa0, qa1, qa2, qa3, kb0_0, kb1_0);
                llm_fa_mma16x8(s1[0], s1[1], s1[2], s1[3], qa0, qa1, qa2, qa3, kb0_1, kb1_1);

                unsigned vb0_0 = *(const unsigned*)&s_V[r0 * S_LD + ko + c0];
                unsigned vb1_0 = *(const unsigned*)&s_V[r0 * S_LD + ko + c0 + 8];
                unsigned vb0_1 = *(const unsigned*)&s_V[r8 * S_LD + ko + c0];
                unsigned vb1_1 = *(const unsigned*)&s_V[r8 * S_LD + ko + c0 + 8];
                llm_fa_mma16x8(dp0[0], dp0[1], dp0[2], dp0[3], oa0, oa1, oa2, oa3, vb0_0, vb1_0);
                llm_fa_mma16x8(dp1[0], dp1[1], dp1[2], dp1[3], oa0, oa1, oa2, oa3, vb0_1, vb1_1);
            }

            int kc0 = k_start + c0, kc1 = kc0 + 1, kc8 = kc0 + 8, kc9 = kc0 + 9;
            int dk0 = s_doc[c0], dk1 = s_doc[c0 + 1], dk8 = s_doc[c0 + 8], dk9 = s_doc[c0 + 9];
            bool ok00 = (kc0 <= q0) && (dq0 >= 0) && (dk0 == dq0);
            bool ok01 = (kc1 <= q0) && (dq0 >= 0) && (dk1 == dq0);
            bool ok10 = (kc8 <= q0) && (dq0 >= 0) && (dk8 == dq0);
            bool ok11 = (kc9 <= q0) && (dq0 >= 0) && (dk9 == dq0);
            bool ok02 = (kc0 <= q8) && (dq8 >= 0) && (dk0 == dq8);
            bool ok03 = (kc1 <= q8) && (dq8 >= 0) && (dk1 == dq8);
            bool ok12 = (kc8 <= q8) && (dq8 >= 0) && (dk8 == dq8);
            bool ok13 = (kc9 <= q8) && (dq8 >= 0) && (dk9 == dq8);

            float ds0[4], ds1[4];
            ds0[0] = ok00 ? scale * exp2f(s0[0] * scale_log2 - lse0) * (dp0[0] - D0) : 0.0f;
            ds0[1] = ok01 ? scale * exp2f(s0[1] * scale_log2 - lse0) * (dp0[1] - D0) : 0.0f;
            ds1[0] = ok10 ? scale * exp2f(s1[0] * scale_log2 - lse0) * (dp1[0] - D0) : 0.0f;
            ds1[1] = ok11 ? scale * exp2f(s1[1] * scale_log2 - lse0) * (dp1[1] - D0) : 0.0f;
            ds0[2] = ok02 ? scale * exp2f(s0[2] * scale_log2 - lse8) * (dp0[2] - D8) : 0.0f;
            ds0[3] = ok03 ? scale * exp2f(s0[3] * scale_log2 - lse8) * (dp0[3] - D8) : 0.0f;
            ds1[2] = ok12 ? scale * exp2f(s1[2] * scale_log2 - lse8) * (dp1[2] - D8) : 0.0f;
            ds1[3] = ok13 ? scale * exp2f(s1[3] * scale_log2 - lse8) * (dp1[3] - D8) : 0.0f;

            unsigned dsA[4];
            llm_fa_frags_to_A(dsA, ds0, ds1);
            #pragma unroll
            for (int nc = 0; nc < NCOLS; nc++) {
                int ncol = nc * 8 + r0;
                unsigned kb0 = llm_fa_pack_b2(s_K[c0 * S_LD + ncol], s_K[(c0 + 1) * S_LD + ncol]);
                unsigned kb1 = llm_fa_pack_b2(s_K[(c0 + 8) * S_LD + ncol], s_K[(c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(dq_acc[nc][0], dq_acc[nc][1], dq_acc[nc][2], dq_acc[nc][3],
                    dsA[0], dsA[1], dsA[2], dsA[3], kb0, kb1);
            }
        }
        __syncthreads();
    }

    if (q_active) {
        __nv_bfloat16* dQ_bh = dQ + (long)bh * T * d;
        #pragma unroll
        for (int nc = 0; nc < NCOLS; nc++) {
            int col = nc * 8 + c0;
            llm_fa_st_f2_safe(dQ_bh, d, q0, col, T, d, dq_acc[nc][0], dq_acc[nc][1]);
            llm_fa_st_f2_safe(dQ_bh, d, q8, col, T, d, dq_acc[nc][2], dq_acc[nc][3]);
        }
    }
}

// High-Occupancy 2-Warp Split-D FlashAttention-2 Backward (dK, dV) for D_PAD=256 (Qwen3.5!):
// Eliminates 100% of register spills (128 acc regs/warp vs 256), splits S^T/dP^T across warps,
// and doubles cooperative HBM load parallelism with the exact same ~36 KB SMEM!
__global__ void __launch_bounds__(64) llm_flash_attn_bwd_dkv_d256_kernel(
        __nv_bfloat16* __restrict__ dK,
        __nv_bfloat16* __restrict__ dV,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const __nv_bfloat16* __restrict__ do_flat,
        const float* __restrict__ lse,
        const float* __restrict__ D_in,
        const int* __restrict__ doc_ids,
        int B, int nh, int nkv, int T, int d, float scale) {
    constexpr int D_PAD = 256;
    constexpr int NK = D_PAD / 16;    // 16
    constexpr int HALF_COLS = 16;     // 128 cols / 8 per warp!
    constexpr int S_LD = D_PAD + 8;   // 264
    float scale_log2 = scale * LLM_LOG2E;

    __shared__ __nv_bfloat16 s_Q[16 * S_LD];
    __shared__ __nv_bfloat16 s_dO[16 * S_LD];
    __shared__ __nv_bfloat16 s_Kown[16 * S_LD];
    __shared__ __nv_bfloat16 s_Vown[16 * S_LD];
    __shared__ float s_st[32 * 8];
    __shared__ float s_dpt[32 * 8];
    __shared__ float s_lse[16];
    __shared__ float s_D[16];
    __shared__ int s_doc[16];

    int n_tiles = (T + 15) >> 4;
    int kv_tile = blockIdx.x % n_tiles;
    int bkv = blockIdx.x / n_tiles;
    int b = bkv / nkv;
    int kvh = bkv % nkv;
    int group = nh / nkv;
    int q_dim = nh * d;

    int tid = threadIdx.x; // 0..63
    int warp = tid >> 5;   // 0 or 1
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int k_start = kv_tile * 16;
    const __nv_bfloat16* K_bh = K + (long)bkv * T * d;
    const __nv_bfloat16* V_bh = V + (long)bkv * T * d;

    constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2); // 2048
    #pragma unroll
    for (int idx = tid; idx < PAIRS_PER_TILE; idx += 64) {
        int kr = idx >> 7;
        int kc = (idx & 127) << 1;
        *(unsigned*)&s_Kown[kr * S_LD + kc] = llm_fa_ld_b2_safe(K_bh, d, k_start + kr, kc, T, d);
        *(unsigned*)&s_Vown[kr * S_LD + kc] = llm_fa_ld_b2_safe(V_bh, d, k_start + kr, kc, T, d);
    }
    __syncthreads();

    int k0 = k_start + r0;
    int k8 = k_start + r8;
    const int* doc_b = doc_ids ? (doc_ids + (long)b * T) : nullptr;
    int dk0 = (k0 < T) ? (doc_b ? doc_b[k0] : 0) : -1;
    int dk8 = (k8 < T) ? (doc_b ? doc_b[k8] : 0) : -1;

    float dk_acc[HALF_COLS][4], dv_acc[HALF_COLS][4];
    #pragma unroll
    for (int nc = 0; nc < HALF_COLS; nc++) {
        dk_acc[nc][0] = dk_acc[nc][1] = dk_acc[nc][2] = dk_acc[nc][3] = 0.0f;
        dv_acc[nc][0] = dv_acc[nc][1] = dv_acc[nc][2] = dv_acc[nc][3] = 0.0f;
    }

    int col_base = warp * 128;
    for (int g = 0; g < group; g++) {
        int h = kvh * group + g;
        int bh = b * nh + h;
        const __nv_bfloat16* Q_bh = Q + (long)bh * T * d;
        const __nv_bfloat16* dO_bh = do_flat + (long)b * T * q_dim + (long)h * d;
        const float* lse_bh = lse + (long)bh * T;
        const float* D_bh = D_in + (long)bh * T;

        for (int i = kv_tile; i < n_tiles; i++) {
            int q_start = i * 16;
            #pragma unroll
            for (int idx = tid; idx < PAIRS_PER_TILE; idx += 64) {
                int qr = idx >> 7;
                int qc = (idx & 127) << 1;
                *(unsigned*)&s_Q[qr * S_LD + qc] = llm_fa_ld_b2_safe(Q_bh, d, q_start + qr, qc, T, d);
                *(unsigned*)&s_dO[qr * S_LD + qc] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + qr, qc, T, d);
            }
            if (tid < 16) {
                int qi = q_start + tid;
                s_lse[tid] = (qi < T) ? lse_bh[qi] : 0.0f;
                s_D[tid] = (qi < T) ? D_bh[qi] : 0.0f;
                s_doc[tid] = (qi < T) ? (doc_b ? doc_b[qi] : 0) : -1;
            }
            __syncthreads();

            float st0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float st1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dpt0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dpt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            if (warp == 0) {
                #pragma unroll
                for (int ks = 0; ks < NK; ks++) {
                    int ko = ks * 16;
                    unsigned ka0 = *(const unsigned*)&s_Kown[r0 * S_LD + ko + c0];
                    unsigned ka1 = *(const unsigned*)&s_Kown[r8 * S_LD + ko + c0];
                    unsigned ka2 = *(const unsigned*)&s_Kown[r0 * S_LD + ko + c0 + 8];
                    unsigned ka3 = *(const unsigned*)&s_Kown[r8 * S_LD + ko + c0 + 8];
                    unsigned qb0_0 = *(const unsigned*)&s_Q[r0 * S_LD + ko + c0];
                    unsigned qb1_0 = *(const unsigned*)&s_Q[r0 * S_LD + ko + c0 + 8];
                    unsigned qb0_1 = *(const unsigned*)&s_Q[r8 * S_LD + ko + c0];
                    unsigned qb1_1 = *(const unsigned*)&s_Q[r8 * S_LD + ko + c0 + 8];
                    llm_fa_mma16x8(st0[0], st0[1], st0[2], st0[3], ka0, ka1, ka2, ka3, qb0_0, qb1_0);
                    llm_fa_mma16x8(st1[0], st1[1], st1[2], st1[3], ka0, ka1, ka2, ka3, qb0_1, qb1_1);
                }
                s_st[lane * 8 + 0] = st0[0]; s_st[lane * 8 + 1] = st0[1];
                s_st[lane * 8 + 2] = st0[2]; s_st[lane * 8 + 3] = st0[3];
                s_st[lane * 8 + 4] = st1[0]; s_st[lane * 8 + 5] = st1[1];
                s_st[lane * 8 + 6] = st1[2]; s_st[lane * 8 + 7] = st1[3];
            } else {
                #pragma unroll
                for (int ks = 0; ks < NK; ks++) {
                    int ko = ks * 16;
                    unsigned va0 = *(const unsigned*)&s_Vown[r0 * S_LD + ko + c0];
                    unsigned va1 = *(const unsigned*)&s_Vown[r8 * S_LD + ko + c0];
                    unsigned va2 = *(const unsigned*)&s_Vown[r0 * S_LD + ko + c0 + 8];
                    unsigned va3 = *(const unsigned*)&s_Vown[r8 * S_LD + ko + c0 + 8];
                    unsigned ob0_0 = *(const unsigned*)&s_dO[r0 * S_LD + ko + c0];
                    unsigned ob1_0 = *(const unsigned*)&s_dO[r0 * S_LD + ko + c0 + 8];
                    unsigned ob0_1 = *(const unsigned*)&s_dO[r8 * S_LD + ko + c0];
                    unsigned ob1_1 = *(const unsigned*)&s_dO[r8 * S_LD + ko + c0 + 8];
                    llm_fa_mma16x8(dpt0[0], dpt0[1], dpt0[2], dpt0[3], va0, va1, va2, va3, ob0_0, ob1_0);
                    llm_fa_mma16x8(dpt1[0], dpt1[1], dpt1[2], dpt1[3], va0, va1, va2, va3, ob0_1, ob1_1);
                }
                s_dpt[lane * 8 + 0] = dpt0[0]; s_dpt[lane * 8 + 1] = dpt0[1];
                s_dpt[lane * 8 + 2] = dpt0[2]; s_dpt[lane * 8 + 3] = dpt0[3];
                s_dpt[lane * 8 + 4] = dpt1[0]; s_dpt[lane * 8 + 5] = dpt1[1];
                s_dpt[lane * 8 + 6] = dpt1[2]; s_dpt[lane * 8 + 7] = dpt1[3];
            }
            __syncthreads();

            if (warp == 0) {
                dpt0[0] = s_dpt[lane * 8 + 0]; dpt0[1] = s_dpt[lane * 8 + 1];
                dpt0[2] = s_dpt[lane * 8 + 2]; dpt0[3] = s_dpt[lane * 8 + 3];
                dpt1[0] = s_dpt[lane * 8 + 4]; dpt1[1] = s_dpt[lane * 8 + 5];
                dpt1[2] = s_dpt[lane * 8 + 6]; dpt1[3] = s_dpt[lane * 8 + 7];
            } else {
                st0[0] = s_st[lane * 8 + 0]; st0[1] = s_st[lane * 8 + 1];
                st0[2] = s_st[lane * 8 + 2]; st0[3] = s_st[lane * 8 + 3];
                st1[0] = s_st[lane * 8 + 4]; st1[1] = s_st[lane * 8 + 5];
                st1[2] = s_st[lane * 8 + 6]; st1[3] = s_st[lane * 8 + 7];
            }

            int qc0 = q_start + c0, qc1 = qc0 + 1, qc8 = qc0 + 8, qc9 = qc0 + 9;
            float lc0 = s_lse[c0], lc1 = s_lse[c0 + 1], lc8 = s_lse[c0 + 8], lc9 = s_lse[c0 + 9];
            float dc0 = s_D[c0],   dc1 = s_D[c0 + 1],   dc8 = s_D[c0 + 8],   dc9 = s_D[c0 + 9];
            int dqc0 = s_doc[c0], dqc1 = s_doc[c0 + 1], dqc8 = s_doc[c0 + 8], dqc9 = s_doc[c0 + 9];

            bool ok00 = (k0 <= qc0) && (dk0 >= 0) && (dqc0 == dk0);
            bool ok01 = (k0 <= qc1) && (dk0 >= 0) && (dqc1 == dk0);
            bool ok10 = (k0 <= qc8) && (dk0 >= 0) && (dqc8 == dk0);
            bool ok11 = (k0 <= qc9) && (dk0 >= 0) && (dqc9 == dk0);
            bool ok02 = (k8 <= qc0) && (dk8 >= 0) && (dqc0 == dk8);
            bool ok03 = (k8 <= qc1) && (dk8 >= 0) && (dqc1 == dk8);
            bool ok12 = (k8 <= qc8) && (dk8 >= 0) && (dqc8 == dk8);
            bool ok13 = (k8 <= qc9) && (dk8 >= 0) && (dqc9 == dk8);

            float pt0[4], pt1[4], dst0[4], dst1[4];
            pt0[0] = ok00 ? exp2f(st0[0] * scale_log2 - lc0) : 0.0f;
            pt0[1] = ok01 ? exp2f(st0[1] * scale_log2 - lc1) : 0.0f;
            pt1[0] = ok10 ? exp2f(st1[0] * scale_log2 - lc8) : 0.0f;
            pt1[1] = ok11 ? exp2f(st1[1] * scale_log2 - lc9) : 0.0f;
            pt0[2] = ok02 ? exp2f(st0[2] * scale_log2 - lc0) : 0.0f;
            pt0[3] = ok03 ? exp2f(st0[3] * scale_log2 - lc1) : 0.0f;
            pt1[2] = ok12 ? exp2f(st1[2] * scale_log2 - lc8) : 0.0f;
            pt1[3] = ok13 ? exp2f(st1[3] * scale_log2 - lc9) : 0.0f;

            dst0[0] = ok00 ? scale * pt0[0] * (dpt0[0] - dc0) : 0.0f;
            dst0[1] = ok01 ? scale * pt0[1] * (dpt0[1] - dc1) : 0.0f;
            dst1[0] = ok10 ? scale * pt1[0] * (dpt1[0] - dc8) : 0.0f;
            dst1[1] = ok11 ? scale * pt1[1] * (dpt1[1] - dc9) : 0.0f;
            dst0[2] = ok02 ? scale * pt0[2] * (dpt0[2] - dc0) : 0.0f;
            dst0[3] = ok03 ? scale * pt0[3] * (dpt0[3] - dc1) : 0.0f;
            dst1[2] = ok12 ? scale * pt1[2] * (dpt1[2] - dc8) : 0.0f;
            dst1[3] = ok13 ? scale * pt1[3] * (dpt1[3] - dc9) : 0.0f;

            unsigned ptA[4], dstA[4];
            llm_fa_frags_to_A(ptA, pt0, pt1);
            llm_fa_frags_to_A(dstA, dst0, dst1);
            #pragma unroll
            for (int nc = 0; nc < HALF_COLS; nc++) {
                int ncol = col_base + nc * 8 + r0;
                unsigned dob0 = llm_fa_pack_b2(s_dO[c0 * S_LD + ncol], s_dO[(c0 + 1) * S_LD + ncol]);
                unsigned dob1 = llm_fa_pack_b2(s_dO[(c0 + 8) * S_LD + ncol], s_dO[(c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(dv_acc[nc][0], dv_acc[nc][1], dv_acc[nc][2], dv_acc[nc][3],
                    ptA[0], ptA[1], ptA[2], ptA[3], dob0, dob1);

                unsigned qb0 = llm_fa_pack_b2(s_Q[c0 * S_LD + ncol], s_Q[(c0 + 1) * S_LD + ncol]);
                unsigned qb1 = llm_fa_pack_b2(s_Q[(c0 + 8) * S_LD + ncol], s_Q[(c0 + 9) * S_LD + ncol]);
                llm_fa_mma16x8(dk_acc[nc][0], dk_acc[nc][1], dk_acc[nc][2], dk_acc[nc][3],
                    dstA[0], dstA[1], dstA[2], dstA[3], qb0, qb1);
            }
            __syncthreads();
        }
    }

    __nv_bfloat16* dK_bh = dK + (long)bkv * T * d;
    __nv_bfloat16* dV_bh = dV + (long)bkv * T * d;
    #pragma unroll
    for (int nc = 0; nc < HALF_COLS; nc++) {
        int col = col_base + nc * 8 + c0;
        llm_fa_st_f2_safe(dK_bh, d, k0, col, T, d, dk_acc[nc][0], dk_acc[nc][1]);
        llm_fa_st_f2_safe(dK_bh, d, k8, col, T, d, dk_acc[nc][2], dk_acc[nc][3]);
        llm_fa_st_f2_safe(dV_bh, d, k0, col, T, d, dv_acc[nc][0], dv_acc[nc][1]);
        llm_fa_st_f2_safe(dV_bh, d, k8, col, T, d, dv_acc[nc][2], dv_acc[nc][3]);
    }
}

// High-Occupancy 2-Warp Split-D FlashAttention-2 Backward (dQ) for D_PAD=256 (Qwen3.5!)
__global__ void __launch_bounds__(64) llm_flash_attn_bwd_dq_d256_kernel(
        __nv_bfloat16* __restrict__ dQ,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const __nv_bfloat16* __restrict__ do_flat,
        const float* __restrict__ lse,
        const float* __restrict__ D_in,
        const int* __restrict__ doc_ids,
        int B, int nh, int nkv, int T, int d, float scale) {
    constexpr int D_PAD = 256;
    constexpr int NK = D_PAD / 16;
    constexpr int HALF_COLS = 16;
    constexpr int S_LD = D_PAD + 8;
    float scale_log2 = scale * LLM_LOG2E;

    __shared__ __nv_bfloat16 s_K[16 * S_LD];
    __shared__ __nv_bfloat16 s_V[16 * S_LD];
    __shared__ __nv_bfloat16 s_Qown[16 * S_LD];
    __shared__ __nv_bfloat16 s_dOown[16 * S_LD];
    __shared__ float s_s[32 * 8];
    __shared__ float s_dp[32 * 8];
    __shared__ int s_doc[16];

    int n_tiles = (T + 15) >> 4;
    int q_tile = blockIdx.x % n_tiles;
    int bh = blockIdx.x / n_tiles;
    int b = bh / nh;
    int h = bh % nh;
    int group = nh / nkv;
    int bkv = b * nkv + (h / group);
    int q_dim = nh * d;

    int tid = threadIdx.x; // 0..63
    int warp = tid >> 5;   // 0 or 1
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int q_start = q_tile * 16;
    const __nv_bfloat16* Q_bh = Q + (long)bh * T * d;
    const __nv_bfloat16* K_bh = K + (long)bkv * T * d;
    const __nv_bfloat16* V_bh = V + (long)bkv * T * d;
    const __nv_bfloat16* dO_bh = do_flat + (long)b * T * q_dim + (long)h * d;
    const float* lse_bh = lse + (long)bh * T;
    const float* D_bh = D_in + (long)bh * T;

    constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2);
    #pragma unroll
    for (int idx = tid; idx < PAIRS_PER_TILE; idx += 64) {
        int qr = idx >> 7;
        int qc = (idx & 127) << 1;
        *(unsigned*)&s_Qown[qr * S_LD + qc] = llm_fa_ld_b2_safe(Q_bh, d, q_start + qr, qc, T, d);
        *(unsigned*)&s_dOown[qr * S_LD + qc] = llm_fa_ld_b2_safe(dO_bh, q_dim, q_start + qr, qc, T, d);
    }
    __syncthreads();

    int q0 = q_start + r0;
    int q8 = q_start + r8;
    const int* doc_b = doc_ids ? (doc_ids + (long)b * T) : nullptr;
    int dq0 = (q0 < T) ? (doc_b ? doc_b[q0] : 0) : -1;
    int dq8 = (q8 < T) ? (doc_b ? doc_b[q8] : 0) : -1;
    float lse0 = (q0 < T) ? lse_bh[q0] : 0.0f;
    float lse8 = (q8 < T) ? lse_bh[q8] : 0.0f;
    float D0 = (q0 < T) ? D_bh[q0] : 0.0f;
    float D8 = (q8 < T) ? D_bh[q8] : 0.0f;

    float dq_acc[HALF_COLS][4];
    #pragma unroll
    for (int nc = 0; nc < HALF_COLS; nc++) {
        dq_acc[nc][0] = dq_acc[nc][1] = dq_acc[nc][2] = dq_acc[nc][3] = 0.0f;
    }

    int col_base = warp * 128;
    for (int j = 0; j <= q_tile; j++) {
        int k_start = j * 16;
        #pragma unroll
        for (int idx = tid; idx < PAIRS_PER_TILE; idx += 64) {
            int kr = idx >> 7;
            int kc = (idx & 127) << 1;
            *(unsigned*)&s_K[kr * S_LD + kc] = llm_fa_ld_b2_safe(K_bh, d, k_start + kr, kc, T, d);
            *(unsigned*)&s_V[kr * S_LD + kc] = llm_fa_ld_b2_safe(V_bh, d, k_start + kr, kc, T, d);
        }
        if (tid < 16) {
            int ki = k_start + tid;
            s_doc[tid] = (ki < T) ? (doc_b ? doc_b[ki] : 0) : -1;
        }
        __syncthreads();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (warp == 0) {
            #pragma unroll
            for (int ks = 0; ks < NK; ks++) {
                int ko = ks * 16;
                unsigned qa0 = *(const unsigned*)&s_Qown[r0 * S_LD + ko + c0];
                unsigned qa1 = *(const unsigned*)&s_Qown[r8 * S_LD + ko + c0];
                unsigned qa2 = *(const unsigned*)&s_Qown[r0 * S_LD + ko + c0 + 8];
                unsigned qa3 = *(const unsigned*)&s_Qown[r8 * S_LD + ko + c0 + 8];
                unsigned kb0_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0];
                unsigned kb1_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0 + 8];
                unsigned kb0_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0];
                unsigned kb1_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0 + 8];
                llm_fa_mma16x8(s0[0], s0[1], s0[2], s0[3], qa0, qa1, qa2, qa3, kb0_0, kb1_0);
                llm_fa_mma16x8(s1[0], s1[1], s1[2], s1[3], qa0, qa1, qa2, qa3, kb0_1, kb1_1);
            }
            s_s[lane * 8 + 0] = s0[0]; s_s[lane * 8 + 1] = s0[1];
            s_s[lane * 8 + 2] = s0[2]; s_s[lane * 8 + 3] = s0[3];
            s_s[lane * 8 + 4] = s1[0]; s_s[lane * 8 + 5] = s1[1];
            s_s[lane * 8 + 6] = s1[2]; s_s[lane * 8 + 7] = s1[3];
        } else {
            #pragma unroll
            for (int ks = 0; ks < NK; ks++) {
                int ko = ks * 16;
                unsigned oa0 = *(const unsigned*)&s_dOown[r0 * S_LD + ko + c0];
                unsigned oa1 = *(const unsigned*)&s_dOown[r8 * S_LD + ko + c0];
                unsigned oa2 = *(const unsigned*)&s_dOown[r0 * S_LD + ko + c0 + 8];
                unsigned oa3 = *(const unsigned*)&s_dOown[r8 * S_LD + ko + c0 + 8];
                unsigned vb0_0 = *(const unsigned*)&s_V[r0 * S_LD + ko + c0];
                unsigned vb1_0 = *(const unsigned*)&s_V[r0 * S_LD + ko + c0 + 8];
                unsigned vb0_1 = *(const unsigned*)&s_V[r8 * S_LD + ko + c0];
                unsigned vb1_1 = *(const unsigned*)&s_V[r8 * S_LD + ko + c0 + 8];
                llm_fa_mma16x8(dp0[0], dp0[1], dp0[2], dp0[3], oa0, oa1, oa2, oa3, vb0_0, vb1_0);
                llm_fa_mma16x8(dp1[0], dp1[1], dp1[2], dp1[3], oa0, oa1, oa2, oa3, vb0_1, vb1_1);
            }
            s_dp[lane * 8 + 0] = dp0[0]; s_dp[lane * 8 + 1] = dp0[1];
            s_dp[lane * 8 + 2] = dp0[2]; s_dp[lane * 8 + 3] = dp0[3];
            s_dp[lane * 8 + 4] = dp1[0]; s_dp[lane * 8 + 5] = dp1[1];
            s_dp[lane * 8 + 6] = dp1[2]; s_dp[lane * 8 + 7] = dp1[3];
        }
        __syncthreads();

        if (warp == 0) {
            dp0[0] = s_dp[lane * 8 + 0]; dp0[1] = s_dp[lane * 8 + 1];
            dp0[2] = s_dp[lane * 8 + 2]; dp0[3] = s_dp[lane * 8 + 3];
            dp1[0] = s_dp[lane * 8 + 4]; dp1[1] = s_dp[lane * 8 + 5];
            dp1[2] = s_dp[lane * 8 + 6]; dp1[3] = s_dp[lane * 8 + 7];
        } else {
            s0[0] = s_s[lane * 8 + 0]; s0[1] = s_s[lane * 8 + 1];
            s0[2] = s_s[lane * 8 + 2]; s0[3] = s_s[lane * 8 + 3];
            s1[0] = s_s[lane * 8 + 4]; s1[1] = s_s[lane * 8 + 5];
            s1[2] = s_s[lane * 8 + 6]; s1[3] = s_s[lane * 8 + 7];
        }

        int kc0 = k_start + c0, kc1 = kc0 + 1, kc8 = kc0 + 8, kc9 = kc0 + 9;
        int dk0 = s_doc[c0], dk1 = s_doc[c0 + 1], dk8 = s_doc[c0 + 8], dk9 = s_doc[c0 + 9];
        bool ok00 = (kc0 <= q0) && (dq0 >= 0) && (dk0 == dq0);
        bool ok01 = (kc1 <= q0) && (dq0 >= 0) && (dk1 == dq0);
        bool ok10 = (kc8 <= q0) && (dq0 >= 0) && (dk8 == dq0);
        bool ok11 = (kc9 <= q0) && (dq0 >= 0) && (dk9 == dq0);
        bool ok02 = (kc0 <= q8) && (dq8 >= 0) && (dk0 == dq8);
        bool ok03 = (kc1 <= q8) && (dq8 >= 0) && (dk1 == dq8);
        bool ok12 = (kc8 <= q8) && (dq8 >= 0) && (dk8 == dq8);
        bool ok13 = (kc9 <= q8) && (dq8 >= 0) && (dk9 == dq8);

        float ds0[4], ds1[4];
        ds0[0] = ok00 ? scale * exp2f(s0[0] * scale_log2 - lse0) * (dp0[0] - D0) : 0.0f;
        ds0[1] = ok01 ? scale * exp2f(s0[1] * scale_log2 - lse0) * (dp0[1] - D0) : 0.0f;
        ds1[0] = ok10 ? scale * exp2f(s1[0] * scale_log2 - lse0) * (dp1[0] - D0) : 0.0f;
        ds1[1] = ok11 ? scale * exp2f(s1[1] * scale_log2 - lse0) * (dp1[1] - D0) : 0.0f;
        ds0[2] = ok02 ? scale * exp2f(s0[2] * scale_log2 - lse8) * (dp0[2] - D8) : 0.0f;
        ds0[3] = ok03 ? scale * exp2f(s0[3] * scale_log2 - lse8) * (dp0[3] - D8) : 0.0f;
        ds1[2] = ok12 ? scale * exp2f(s1[2] * scale_log2 - lse8) * (dp1[2] - D8) : 0.0f;
        ds1[3] = ok13 ? scale * exp2f(s1[3] * scale_log2 - lse8) * (dp1[3] - D8) : 0.0f;

        unsigned dsA[4];
        llm_fa_frags_to_A(dsA, ds0, ds1);
        #pragma unroll
        for (int nc = 0; nc < HALF_COLS; nc++) {
            int ncol = col_base + nc * 8 + r0;
            unsigned kb0 = llm_fa_pack_b2(s_K[c0 * S_LD + ncol], s_K[(c0 + 1) * S_LD + ncol]);
            unsigned kb1 = llm_fa_pack_b2(s_K[(c0 + 8) * S_LD + ncol], s_K[(c0 + 9) * S_LD + ncol]);
            llm_fa_mma16x8(dq_acc[nc][0], dq_acc[nc][1], dq_acc[nc][2], dq_acc[nc][3],
                dsA[0], dsA[1], dsA[2], dsA[3], kb0, kb1);
        }
        __syncthreads();
    }

    __nv_bfloat16* dQ_bh = dQ + (long)bh * T * d;
    #pragma unroll
    for (int nc = 0; nc < HALF_COLS; nc++) {
        int col = col_base + nc * 8 + c0;
        llm_fa_st_f2_safe(dQ_bh, d, q0, col, T, d, dq_acc[nc][0], dq_acc[nc][1]);
        llm_fa_st_f2_safe(dQ_bh, d, q8, col, T, d, dq_acc[nc][2], dq_acc[nc][3]);
    }
}

static inline void launch_llm_flash_fwd(
        __nv_bfloat16* o_flat, float* lse, const __nv_bfloat16* Q,
        const __nv_bfloat16* K, const __nv_bfloat16* V, const int* doc_ids,
        int B, int nh, int nkv, int T, int d, float scale, cudaStream_t stream) {
    int n_tiles = (T + 15) >> 4;
    if (d <= 64) {
        int n_qgroups = (n_tiles + 3) >> 2;
        llm_flash_attn_fwd_kernel<64, 4><<<B * nh * n_qgroups, 128, 0, stream>>>(
            o_flat, lse, Q, K, V, doc_ids, B, nh, nkv, T, d, scale);
    } else if (d <= 128) {
        int n_qgroups = (n_tiles + 3) >> 2;
        llm_flash_attn_fwd_kernel<128, 4><<<B * nh * n_qgroups, 128, 0, stream>>>(
            o_flat, lse, Q, K, V, doc_ids, B, nh, nkv, T, d, scale);
    } else {
        int n_qgroups = (n_tiles + 1) >> 1;
        llm_flash_attn_fwd_kernel<256, 2><<<B * nh * n_qgroups, 64, 0, stream>>>(
            o_flat, lse, Q, K, V, doc_ids, B, nh, nkv, T, d, scale);
    }
}

static inline void launch_llm_flash_bwd(
        __nv_bfloat16* dQ, __nv_bfloat16* dK, __nv_bfloat16* dV, float* bwd_D,
        const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
        const __nv_bfloat16* o_flat, const __nv_bfloat16* do_flat, const float* lse,
        const int* doc_ids,
        int B, int nh, int nkv, int T, int d, float scale, cudaStream_t stream) {
    int warps_per_blk = 8;
    llm_flash_bwd_pre_D_kernel<<<(B * nh * T + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
        bwd_D, o_flat, do_flat, B, T, nh, d);
    int n_tiles = (T + 15) >> 4;
    if (d <= 64) {
        int n_groups = (n_tiles + 3) >> 2;
        llm_flash_attn_bwd_dkv_kernel<64, 4><<<B * nkv * n_groups, 128, 0, stream>>>(
            dK, dV, Q, K, V, do_flat, lse, bwd_D, doc_ids, B, nh, nkv, T, d, scale);
        llm_flash_attn_bwd_dq_kernel<64, 4><<<B * nh * n_groups, 128, 0, stream>>>(
            dQ, Q, K, V, do_flat, lse, bwd_D, doc_ids, B, nh, nkv, T, d, scale);
    } else if (d <= 128) {
        // WARPS=2 for D_PAD=128 keeps smem=26KB (fits default 48KB smem, 0 spills!)
        int n_groups = (n_tiles + 1) >> 1;
        llm_flash_attn_bwd_dkv_kernel<128, 2><<<B * nkv * n_groups, 64, 0, stream>>>(
            dK, dV, Q, K, V, do_flat, lse, bwd_D, doc_ids, B, nh, nkv, T, d, scale);
        llm_flash_attn_bwd_dq_kernel<128, 2><<<B * nh * n_groups, 64, 0, stream>>>(
            dQ, Q, K, V, do_flat, lse, bwd_D, doc_ids, B, nh, nkv, T, d, scale);
    } else {
        // 2-Warp Split-D for D_PAD=256: 0 spills, 2x load parallelism, 36 KB smem!
        llm_flash_attn_bwd_dkv_d256_kernel<<<B * nkv * n_tiles, 64, 0, stream>>>(
            dK, dV, Q, K, V, do_flat, lse, bwd_D, doc_ids, B, nh, nkv, T, d, scale);
        llm_flash_attn_bwd_dq_d256_kernel<<<B * nh * n_tiles, 64, 0, stream>>>(
            dQ, Q, K, V, do_flat, lse, bwd_D, doc_ids, B, nh, nkv, T, d, scale);
    }
}
#endif

// ============================================================================
// 6. SwiGLU Forward & Backward (128-bit vectorized BF16, fused [gate | up])
// ============================================================================

__device__ __forceinline__ float llm_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ void llm_swiglu_fwd_kernel(llm_t* __restrict__ dst,
        const llm_t* __restrict__ pre, int N, int F) {
#if !defined(LLM_PRECISION_FLOAT)
    if ((F & 7) == 0) {
        int F8 = F >> 3;
        long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
        long total = (long)N * F8;
        if (idx >= total) return;
        int col8 = (int)(idx % F8);
        int row = (int)(idx / F8);
        const uint4* pr = (const uint4*)(pre + (long)row * 2 * F);
        uint4 vg = __ldg(pr + col8);
        uint4 vu = __ldg(pr + F8 + col8);
        __nv_bfloat162* pg = (__nv_bfloat162*)&vg;
        const __nv_bfloat162* pu = (const __nv_bfloat162*)&vu;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 fg = __bfloat1622float2(pg[k]);
            float2 fu = __bfloat1622float2(pu[k]);
            pg[k] = __floats2bfloat162_rn(
                (fg.x * llm_sigmoid(fg.x)) * fu.x,
                (fg.y * llm_sigmoid(fg.y)) * fu.y);
        }
        ((uint4*)dst)[idx] = vg;
        return;
    }
#endif
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * F;
    if (idx >= total) return;
    int col = (int)(idx % F);
    int row = (int)(idx / F);
    const llm_t* pr = pre + (long)row * 2 * F;
    float g = llm_to_f32(pr[col]);
    float u = llm_to_f32(pr[F + col]);
    dst[idx] = llm_from_f32((g * llm_sigmoid(g)) * u);
}

__global__ void llm_swiglu_bwd_kernel(llm_t* __restrict__ dpre,
        const llm_t* __restrict__ dy, const llm_t* __restrict__ pre,
        int N, int F) {
#if !defined(LLM_PRECISION_FLOAT)
    if ((F & 7) == 0) {
        int F8 = F >> 3;
        long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
        long total = (long)N * F8;
        if (idx >= total) return;
        int col8 = (int)(idx % F8);
        int row = (int)(idx / F8);
        const uint4* pr = (const uint4*)(pre + (long)row * 2 * F);
        uint4* dpr = (uint4*)(dpre + (long)row * 2 * F);
        uint4 vg = __ldg(pr + col8);
        uint4 vu = __ldg(pr + F8 + col8);
        uint4 vd = __ldg(((const uint4*)dy) + idx);
        __nv_bfloat162* pg = (__nv_bfloat162*)&vg;
        __nv_bfloat162* pu = (__nv_bfloat162*)&vu;
        const __nv_bfloat162* pd = (const __nv_bfloat162*)&vd;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 fg = __bfloat1622float2(pg[k]);
            float2 fu = __bfloat1622float2(pu[k]);
            float2 fd = __bfloat1622float2(pd[k]);
            float s0 = llm_sigmoid(fg.x), s1 = llm_sigmoid(fg.y);
            pg[k] = __floats2bfloat162_rn(
                fd.x * fu.x * s0 * (1.0f + fg.x * (1.0f - s0)),
                fd.y * fu.y * s1 * (1.0f + fg.y * (1.0f - s1)));
            pu[k] = __floats2bfloat162_rn(fd.x * fg.x * s0, fd.y * fg.y * s1);
        }
        dpr[col8] = vg;
        dpr[F8 + col8] = vu;
        return;
    }
#endif
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * F;
    if (idx >= total) return;
    int col = (int)(idx % F);
    int row = (int)(idx / F);
    const llm_t* pr = pre + (long)row * 2 * F;
    llm_t* dpr = dpre + (long)row * 2 * F;
    float g = llm_to_f32(pr[col]);
    float u = llm_to_f32(pr[F + col]);
    float d = llm_to_f32(dy[idx]);
    float s = llm_sigmoid(g);
    dpr[col]     = llm_from_f32(d * u * s * (1.0f + g * (1.0f - s)));
    dpr[F + col] = llm_from_f32(d * g * s);
}

static inline int llm_swiglu_grid(int N, int F) {
#if !defined(LLM_PRECISION_FLOAT)
    if ((F & 7) == 0) return llm_grid((long)N * (F >> 3));
#endif
    return llm_grid((long)N * F);
}

// ============================================================================
// 7. Chunked Fused LM-Head Cross-Entropy (2-pass online softmax + 128-bit uint4 + exp2f!)
// ============================================================================

// Device-pointer grad_scale_d allows 100% CUDA Graph capture with dynamic valid token counts!
__global__ void llm_ce_chunk_kernel(llm_t* __restrict__ logits,
        const int* __restrict__ targets, const float* __restrict__ loss_mask,
        float* __restrict__ loss_sum_out, int C, int V,
        float grad_scale_val, const float* __restrict__ grad_scale_d, bool do_bwd) {
    __shared__ float smem[32];
#if !defined(LLM_PRECISION_FLOAT)
    __shared__ float smem2[32];
#endif
    int r = blockIdx.x;
    if (r >= C) return;

    int tgt = targets[r];
    float msk = loss_mask ? loss_mask[r] : 1.0f;
    bool valid = (tgt >= 0 && tgt < V && msk > 0.0f);
    llm_t* row = logits + (long)r * V;

    if (!valid) {
        if (do_bwd) {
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
        }
        return;
    }

    float gscale = grad_scale_d ? grad_scale_d[0] : grad_scale_val;

#if !defined(LLM_PRECISION_FLOAT)
    if ((V & 7) == 0) {
        // Online 1-pass (max_log2, sum_exp2) with 128-bit uint4 loads -> cuts HBM reads by 33%!
        int V8 = V >> 3;
        uint4* r8 = (uint4*)row;
        float m_loc = -1e30f;
        float s_loc = 0.0f;
        for (int i = threadIdx.x; i < V8; i += blockDim.x) {
            uint4 raw = __ldg(r8 + i);
            const __nv_bfloat162* p = (const __nv_bfloat162*)&raw;
            float vals[8];
            float m_chunk = -1e30f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f = __bfloat1622float2(p[k]);
                vals[2 * k]     = f.x * LLM_LOG2E;
                vals[2 * k + 1] = f.y * LLM_LOG2E;
                m_chunk = fmaxf(m_chunk, fmaxf(vals[2 * k], vals[2 * k + 1]));
            }
            float m_new = fmaxf(m_loc, m_chunk);
            float alpha = (m_loc <= -1e29f) ? 0.0f : exp2f(m_loc - m_new);
            float e_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) e_sum += exp2f(vals[j] - m_new);
            s_loc = s_loc * alpha + e_sum;
            m_loc = m_new;
        }

        // Block-wide online softmax reduction across threads
        float m_blk = llm_block_max(m_loc, smem);
        float s_adj = (m_loc <= -1e29f) ? 0.0f : (s_loc * exp2f(m_loc - m_blk));
        float s_blk = llm_block_sum(s_adj, smem2);
        float lse_nat = (m_blk + log2f(s_blk)) * (1.0f / LLM_LOG2E);
        float inv_s = 1.0f / s_blk;

        if (threadIdx.x == 0 && loss_sum_out) {
            float tgt_logit = __bfloat162float(row[tgt]);
            atomicAdd(loss_sum_out, (lse_nat - tgt_logit) * msk);
        }

        if (do_bwd) {
            __syncthreads(); // ensure thread 0 finished reading row[tgt] before in-place overwrite
            float sc = gscale * msk;
            int tgt8 = tgt >> 3;
            int tgt_rem = tgt & 7;
            for (int i = threadIdx.x; i < V8; i += blockDim.x) {
                uint4 raw = r8[i];
                __nv_bfloat162* p = (__nv_bfloat162*)&raw;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float2 f = __bfloat1622float2(p[k]);
                    float p0 = exp2f(f.x * LLM_LOG2E - m_blk) * inv_s;
                    float p1 = exp2f(f.y * LLM_LOG2E - m_blk) * inv_s;
                    if (i == tgt8) {
                        if (2 * k == tgt_rem) p0 -= 1.0f;
                        if (2 * k + 1 == tgt_rem) p1 -= 1.0f;
                    }
                    p[k] = __floats2bfloat162_rn(p0 * sc, p1 * sc);
                }
                r8[i] = raw;
            }
        }
        return;
    }
#endif

    float max_v = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        max_v = fmaxf(max_v, llm_to_f32(row[v]));
    }
    max_v = llm_block_max(max_v, smem);

    float sum_exp = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        sum_exp += __expf(llm_to_f32(row[v]) - max_v);
    }
    sum_exp = llm_block_sum(sum_exp, smem);
    float lse = max_v + logf(sum_exp);
    float inv_sum = 1.0f / sum_exp;

    if (threadIdx.x == 0 && loss_sum_out) {
        float tgt_logit = llm_to_f32(row[tgt]);
        atomicAdd(loss_sum_out, (lse - tgt_logit) * msk);
    }

    if (do_bwd) {
        __syncthreads(); // ensure thread 0 finished reading row[tgt] before in-place overwrite
        float sc = gscale * msk;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float p = __expf(llm_to_f32(row[v]) - max_v) * inv_sum;
            float g = (v == tgt) ? (p - 1.0f) * sc : p * sc;
            row[v] = llm_from_f32(g);
        }
    }
}

// ============================================================================
// Active-Token Row Gather / Scatter (for skipping masked tokens in lm_head)
// ============================================================================

// dst[i, 0..H-1] = src[indices[i], 0..H-1]   (grid = n_rows, block = 256)
__global__ void llm_gather_rows_kernel(
        llm_t* __restrict__ dst,
        const llm_t* __restrict__ src,
        const int* __restrict__ indices,
        int n_rows, int H) {
    int i = blockIdx.x;
    if (i >= n_rows) return;
    int r = indices[i];
    llm_t* drow = dst + (long)i * H;
    const llm_t* srow = src + (long)r * H;
#if !defined(LLM_PRECISION_FLOAT)
    if ((H & 7) == 0) {
        int H8 = H >> 3;
        uint4* d8 = (uint4*)drow;
        const uint4* s8 = (const uint4*)srow;
        for (int j = threadIdx.x; j < H8; j += blockDim.x) d8[j] = __ldg(s8 + j);
        return;
    }
#else
    if ((H & 3) == 0) {
        int H4 = H >> 2;
        uint4* d4 = (uint4*)drow;
        const uint4* s4 = (const uint4*)srow;
        for (int j = threadIdx.x; j < H4; j += blockDim.x) d4[j] = __ldg(s4 + j);
        return;
    }
#endif
    for (int j = threadIdx.x; j < H; j += blockDim.x) drow[j] = srow[j];
}

// dst[indices[i], 0..H-1] = src[i, 0..H-1]   (indices are unique; caller zeros dst first)
__global__ void llm_scatter_rows_kernel(
        llm_t* __restrict__ dst,
        const llm_t* __restrict__ src,
        const int* __restrict__ indices,
        int n_rows, int H) {
    int i = blockIdx.x;
    if (i >= n_rows) return;
    int r = indices[i];
    llm_t* drow = dst + (long)r * H;
    const llm_t* srow = src + (long)i * H;
#if !defined(LLM_PRECISION_FLOAT)
    if ((H & 7) == 0) {
        int H8 = H >> 3;
        uint4* d8 = (uint4*)drow;
        const uint4* s8 = (const uint4*)srow;
        for (int j = threadIdx.x; j < H8; j += blockDim.x) d8[j] = __ldg(s8 + j);
        return;
    }
#else
    if ((H & 3) == 0) {
        int H4 = H >> 2;
        uint4* d4 = (uint4*)drow;
        const uint4* s4 = (const uint4*)srow;
        for (int j = threadIdx.x; j < H4; j += blockDim.x) d4[j] = __ldg(s4 + j);
        return;
    }
#endif
    for (int j = threadIdx.x; j < H; j += blockDim.x) drow[j] = srow[j];
}
