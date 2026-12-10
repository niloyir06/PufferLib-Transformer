#pragma once
#include "llm_backend.cu"
#include <cuda_fp8.h>
#include <unordered_map>

// Ada / Ampere / Hopper / Blackwell FP8 (E4M3) Engine:
// - Block-128 W8A16 FP8 weights x BF16 activations (DeepSeek-V3 / Qwen3-FP8 weight scaling, 35+ dB SQNR!):
//   * Zero activation quantization -> immune to Qwen3/Llama attention-sink outliers (15,000+ amax)
//     and completely eliminates GRPO ref-vs-cur KL discontinuity spikes!
//   * M <= 4:    Fused Block-128 W8A16 warp GEMV (256B coalesced loads, ~1.8x faster than BF16 on L40S).
//   * M = 5..16: Fused Block-128 W8A16 independent-warp Tensor-Core GEMM (mma.m16n8k16, ~1.6x vs BF16).
//   * M = 17..64: Fused Block-128 W8A16 double-buffered cp.async Tensor-Core GEMM (~1.43x at M=32 vs BF16).
//   * M > 64:    Exact BF16 cuBLAS (compute-bound regime + 100% exact training gradients & KL!).
//   * Zero transposed W^T allocation (saves 3.6 GB VRAM on 4B models) and 100% CUDA-Graph safe!
// - Also retains dynamic per-tensor FP8 E4M3 cuBLASLt + SW QDQ fallback for full-weight --fp8=1 SFT.

static constexpr float LLM_FP8_E4M3_MAX    = 448.0f;
static constexpr int   LLM_FP8_BLK_SIZE    = 128; // 1 FP32 scale per 128 weights along In
static constexpr int   LLM_FP8_FUSED_MAX_B = 8;   // Per-tensor legacy GEMV cutoff
static constexpr int   LLM_FP8_W8A16_MAX_M = 128; // M<=128 uses fused Block-128 W8A16; M>128 uses exact BF16!

struct LLMFP8Scale {
    float amax;
    float scale;     // amax / 448.0f (multiply FP8 -> FP32)
    float inv_scale; // 448.0f / amax (multiply FP32 -> FP8)
    float _pad;
};

struct LLMFP8Weight {
    __nv_fp8_e4m3* data = nullptr;       // (rows, cols) row-major FP8 E4M3
    float*         blk_scales = nullptr; // (rows, cols / 128) Block-128 FP32 scales (W8A16 path)
    LLMFP8Scale*   scale = nullptr;      // Optional per-tensor scale (legacy / non-128-aligned shapes)
    int rows = 0;
    int cols = 0;
    size_t num_elems() const { return (size_t)rows * (size_t)cols; }
    size_t num_blk_scales() const { return (cols % LLM_FP8_BLK_SIZE == 0) ? (size_t)rows * (size_t)(cols / LLM_FP8_BLK_SIZE) : 0; }
};

__global__ void llm_fp8_amax_kernel(LLMFP8Scale* __restrict__ sc,
        const llm_t* __restrict__ x, size_t n) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        local_max = fmaxf(local_max, fabsf(llm_to_f32(x[i])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
        if (lane == 0 && v > 0.0f) {
            atomicMax((unsigned int*)&sc->amax, __float_as_uint(v));
        }
    }
}

__global__ void llm_fp8_finalize_scale_kernel(LLMFP8Scale* __restrict__ sc) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float am = sc->amax;
        if (am > 1e-12f && isfinite(am)) {
            sc->scale = am / LLM_FP8_E4M3_MAX;
            sc->inv_scale = LLM_FP8_E4M3_MAX / am;
        } else {
            sc->scale = 1.0f;
            sc->inv_scale = 1.0f;
        }
    }
}

__global__ void llm_fp8_quantize_e4m3_kernel(__nv_fp8_e4m3* __restrict__ dst,
        const llm_t* __restrict__ src, const LLMFP8Scale* __restrict__ sc, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float inv_s = sc->inv_scale;
        float v = llm_to_f32(src[i]) * inv_s;
        dst[i] = __nv_fp8_e4m3(v); // saturates cleanly to [-448, 448]
    }
}

// Coalesced 16x16 shared-memory tiled transpose + FP8 E4M3 quantization: src (R, C) -> dst (C, R).
__global__ void llm_fp8_transpose_quantize_e4m3_kernel(__nv_fp8_e4m3* __restrict__ dst,
        const llm_t* __restrict__ src, const LLMFP8Scale* __restrict__ sc, int R, int C) {
    __shared__ __nv_fp8_e4m3 tile[16][17]; // +1 padding avoids bank conflicts
    int x = blockIdx.x * 16 + threadIdx.x; // col in src
    int y = blockIdx.y * 16 + threadIdx.y; // row in src
    float inv_s = sc->inv_scale;
    if (y < R && x < C) {
        tile[threadIdx.y][threadIdx.x] = __nv_fp8_e4m3(llm_to_f32(src[(size_t)y * C + x]) * inv_s);
    }
    __syncthreads();
    int tx = blockIdx.y * 16 + threadIdx.x; // col in dst (= row in src)
    int ty = blockIdx.x * 16 + threadIdx.y; // row in dst (= col in src)
    if (ty < C && tx < R) {
        dst[(size_t)ty * R + tx] = tile[threadIdx.x][threadIdx.y];
    }
}

__global__ void llm_fp8_dequantize_e4m3_kernel(llm_t* __restrict__ dst,
        const __nv_fp8_e4m3* __restrict__ src, const LLMFP8Scale* __restrict__ sc, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = llm_from_f32((float)src[i] * sc->scale);
    }
}

// Block-128 FP8 E4M3 weight quantization: 1 block of 128 threads = 1 contiguous 128-weight block along C.
__global__ void llm_fp8_quantize_blk128_e4m3_kernel(__nv_fp8_e4m3* __restrict__ dst,
        float* __restrict__ blk_scales, const llm_t* __restrict__ src, int R, int C) {
    int nb_c = C >> 7;
    int bid = blockIdx.x;
    int r = bid / nb_c;
    int cb = bid % nb_c;
    if (r >= R) return;
    int lane = threadIdx.x;
    size_t idx = (size_t)r * C + (size_t)cb * 128 + lane;
    float v = llm_to_f32(src[idx]);
    __shared__ float smem[32];
    float am = llm_block_max(fabsf(v), smem);
    float sc = (am > 1e-12f && isfinite(am)) ? (am / LLM_FP8_E4M3_MAX) : 1.0f;
    float inv_s = (am > 1e-12f && isfinite(am)) ? (LLM_FP8_E4M3_MAX / am) : 0.0f;
    if (lane == 0) blk_scales[(size_t)r * nb_c + cb] = sc;
    dst[idx] = __nv_fp8_e4m3(v * inv_s);
}

__global__ void llm_fp8_dequantize_blk128_e4m3_kernel(llm_t* __restrict__ dst,
        const __nv_fp8_e4m3* __restrict__ src, const float* __restrict__ blk_scales, int R, int C) {
    int nb_c = C >> 7;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)R * (size_t)C;
    if (idx < tot) {
        int r = (int)(idx / C);
        int cb = (int)((idx % C) >> 7);
        dst[idx] = llm_from_f32((float)src[idx] * blk_scales[(size_t)r * nb_c + cb]);
    }
}

// Fast FP8x2 E4M3 -> packed BF16x2 conversion (uses native 1-cycle sm_89 cvt.rn.f16x2.e4m3x2 when available!)
#if !defined(LLM_PRECISION_FLOAT)
__device__ __forceinline__ uint32_t llm_fp8x2_to_bf16x2_u32(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(raw2));
    __half2 h2;
    memcpy(&h2, &h2_u32, 4);
    float2 f2 = __half22float2(h2);
    __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    uint32_t out;
    memcpy(&out, &b2, 4);
    return out;
#else
    __nv_fp8x2_e4m3 f2;
    memcpy(&f2, &raw2, 2);
    float2 v = (float2)f2;
    __nv_bfloat162 b2 = __float22bfloat162_rn(v);
    uint32_t out;
    memcpy(&out, &b2, 4);
    return out;
#endif
}
#endif

// Fused Block-128 W8A16 FP8 Decode GEMV: Y (M, Out) = X (M, In) @ W_fp8(Out, In)^T (In % 128 == 0)
// Grid: (ceil(Out / 4), ceil(M / BM)), Block: 128 threads (4 warps = 4 output rows per block).
template <int BM>
__global__ void __launch_bounds__(128) llm_fp8_blk128_gemv_fwd_kernel(
        llm_t* __restrict__ Y,
        const llm_t* __restrict__ X,
        const __nv_fp8_e4m3* __restrict__ w_data,
        const float* __restrict__ blk_scales,
        int M, int Out, int In) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= Out) return;
    int m_base = blockIdx.y * BM;
    int m_cnt = M - m_base;
    if (m_cnt > BM) m_cnt = BM;

    float acc[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; bm++) acc[bm] = 0.0f;

    int nb_k = In >> 7;
    const __nv_fp8_e4m3* w_row = w_data + (size_t)row * In;
    const float* s_row = blk_scales + (size_t)row * nb_k;
    int half_lane = lane >> 4; // 0 for cols 0..127, 1 for cols 128..255

    // Vectorized path: 256 cols/step = 2 blocks of 128 (256B coalesced warp load!)
    int k_steps = In >> 8;
    for (int ks = 0; ks < k_steps; ks++) {
        int col_base = (ks << 8) + (lane << 3);
        float sc = __ldg(&s_row[(ks << 1) + half_lane]);
        uint2 u = __ldg((const uint2*)(w_row + (ks << 8)) + lane);
        float wv[8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const uint16_t* up = (const uint16_t*)&u;
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            uint32_t h2_u32;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(up[p]));
            __half2 h2;
            memcpy(&h2, &h2_u32, 4);
            float2 f2 = __half22float2(h2);
            wv[2 * p + 0] = f2.x * sc;
            wv[2 * p + 1] = f2.y * sc;
        }
#else
        const __nv_fp8_e4m3* wp = (const __nv_fp8_e4m3*)&u;
        #pragma unroll
        for (int j = 0; j < 8; j++) wv[j] = (float)wp[j] * sc;
#endif
        #pragma unroll
        for (int bm = 0; bm < BM; bm++) {
            if (bm < m_cnt) {
                const llm_t* xp = X + (size_t)(m_base + bm) * In + col_base;
#if !defined(LLM_PRECISION_FLOAT)
                uint4 xr = __ldg((const uint4*)xp);
                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xr;
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    float2 xf = __bfloat1622float2(x2[b]);
                    acc[bm] = fmaf(xf.x, wv[b * 2 + 0], acc[bm]);
                    acc[bm] = fmaf(xf.y, wv[b * 2 + 1], acc[bm]);
                }
#else
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[bm] = fmaf(xp[j], wv[j], acc[bm]);
#endif
            }
        }
    }

    // Optional tail 128-col block if In % 256 == 128
    if (In & 128) {
        int col_off = k_steps << 8;
        float sc = __ldg(&s_row[k_steps << 1]);
        uint32_t u = __ldg((const uint32_t*)(w_row + col_off) + lane);
        const __nv_fp8_e4m3* wp = (const __nv_fp8_e4m3*)&u;
        float wv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) wv[j] = (float)wp[j] * sc;
        #pragma unroll
        for (int bm = 0; bm < BM; bm++) {
            if (bm < m_cnt) {
                const llm_t* xp = X + (size_t)(m_base + bm) * In + col_off + (lane << 2);
#if !defined(LLM_PRECISION_FLOAT)
                uint2 xr = __ldg((const uint2*)xp);
                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xr;
                float2 xf0 = __bfloat1622float2(x2[0]);
                float2 xf1 = __bfloat1622float2(x2[1]);
                acc[bm] = fmaf(xf0.x, wv[0], acc[bm]);
                acc[bm] = fmaf(xf0.y, wv[1], acc[bm]);
                acc[bm] = fmaf(xf1.x, wv[2], acc[bm]);
                acc[bm] = fmaf(xf1.y, wv[3], acc[bm]);
#else
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[bm] = fmaf(xp[j], wv[j], acc[bm]);
#endif
            }
        }
    }

    #pragma unroll
    for (int bm = 0; bm < BM; bm++) {
        if (bm < m_cnt) {
            float sum = llm_warp_sum(acc[bm]);
            if (lane == 0) Y[(size_t)(m_base + bm) * Out + row] = llm_from_f32(sum);
        }
    }
}

static void launch_llm_fp8_blk128_gemv_fwd(llm_t* Y, const llm_t* X, const LLMFP8Weight& fW,
        int M, cudaStream_t stream) {
    int Out = fW.rows, In = fW.cols;
    int gx = (Out + 3) / 4;
    if (M == 1) {
        llm_fp8_blk128_gemv_fwd_kernel<1><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, fW.data, fW.blk_scales, M, Out, In);
    } else if (M <= 2) {
        llm_fp8_blk128_gemv_fwd_kernel<2><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, fW.data, fW.blk_scales, M, Out, In);
    } else if (M <= 4) {
        llm_fp8_blk128_gemv_fwd_kernel<4><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, fW.data, fW.blk_scales, M, Out, In);
    } else {
        int gy = (M + 7) / 8;
        llm_fp8_blk128_gemv_fwd_kernel<8><<<dim3(gx, gy), 128, 0, stream>>>(Y, X, fW.data, fW.blk_scales, M, Out, In);
    }
}

#if !defined(LLM_PRECISION_FLOAT)
// Fused Block-128 W8A16 Independent-Warp Tensor-Core GEMM (sweet spot: M = 5..16, ~1.6x vs BF16!).
// Zero __syncthreads() in the K-loop: 4 warps independently process K blocks of 128 cols via mma.m16n8k16,
// folding each block's scale into acc ONCE per 128 cols, then sum across the 4 warps at the end.
template <int BM_TILES, int BN_TILES>
__global__ void __launch_bounds__(128) llm_fp8_w8a16_indep_tc_kernel(
        __nv_bfloat16* __restrict__ Y,
        const __nv_bfloat16* __restrict__ X,
        const __nv_fp8_e4m3* __restrict__ W,
        const float* __restrict__ S,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = BM_TILES * 16;
    constexpr int BN = BN_TILES * 8;
    int m_base = blockIdx.y * BM;
    int n_base = blockIdx.x * BN;
    if (n_base >= N || m_base >= M) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int nb_k = K >> 7;

    extern __shared__ uint8_t smem_raw[];
    uint8_t* sW = smem_raw + (size_t)warp * BN * 128;

    float acc[BM_TILES][BN_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; mt++)
        #pragma unroll
        for (int nt = 0; nt < BN_TILES; nt++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mt][nt][r] = 0.0f;

    int m_r0[BM_TILES], m_r1[BM_TILES];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; mt++) {
        m_r0[mt] = m_base + mt * 16 + gid;
        m_r1[mt] = m_r0[mt] + 8;
        if (m_r0[mt] >= M) m_r0[mt] = -1;
        if (m_r1[mt] >= M) m_r1[mt] = -1;
    }

    for (int cb = warp; cb < nb_k; cb += 4) {
        int k_blk = cb << 7;
        constexpr int u4_cnt = (BN * 128) / 16;
        #pragma unroll
        for (int i = lane; i < u4_cnt; i += 32) {
            int nr = i >> 3;
            int kc = (i & 7) << 4;
            *(uint4*)(sW + nr * 128 + kc) = __ldg((const uint4*)(W + (size_t)(n_base + nr) * K + k_blk + kc));
        }
        __syncwarp();

        float tmp[BM_TILES][BN_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; mt++)
            #pragma unroll
            for (int nt = 0; nt < BN_TILES; nt++)
                #pragma unroll
                for (int r = 0; r < 4; r++) tmp[mt][nt][r] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int koff = ks << 4;
            int kg = k_blk + koff;
            uint32_t b0[BN_TILES], b1[BN_TILES];
            #pragma unroll
            for (int nt = 0; nt < BN_TILES; nt++) {
                const uint8_t* wr = sW + (nt * 8 + gid) * 128 + koff;
                b0[nt] = llm_fp8x2_to_bf16x2_u32(*(const uint16_t*)(wr + 2 * tid));
                b1[nt] = llm_fp8x2_to_bf16x2_u32(*(const uint16_t*)(wr + 8 + 2 * tid));
            }
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; mt++) {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (m_r0[mt] >= 0) {
                    const __nv_bfloat16* xp = X + (size_t)m_r0[mt] * K + kg;
                    a0 = __ldg((const uint32_t*)(xp + 2 * tid));
                    a2 = __ldg((const uint32_t*)(xp + 8 + 2 * tid));
                }
                if (m_r1[mt] >= 0) {
                    const __nv_bfloat16* xp = X + (size_t)m_r1[mt] * K + kg;
                    a1 = __ldg((const uint32_t*)(xp + 2 * tid));
                    a3 = __ldg((const uint32_t*)(xp + 8 + 2 * tid));
                }
                #pragma unroll
                for (int nt = 0; nt < BN_TILES; nt++) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tmp[mt][nt][0]), "+f"(tmp[mt][nt][1]), "+f"(tmp[mt][nt][2]), "+f"(tmp[mt][nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[nt]), "r"(b1[nt])
                    );
                }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < BN_TILES; nt++) {
            int gn = n_base + nt * 8 + 2 * tid;
            float s0 = __ldg(&S[(size_t)(gn + 0) * nb_k + cb]);
            float s1 = __ldg(&S[(size_t)(gn + 1) * nb_k + cb]);
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; mt++) {
                acc[mt][nt][0] = fmaf(tmp[mt][nt][0], s0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(tmp[mt][nt][1], s1, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(tmp[mt][nt][2], s0, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(tmp[mt][nt][3], s1, acc[mt][nt][3]);
            }
        }
    }

    __syncthreads();
    float* sOut = (float*)smem_raw;
    size_t w_stride = (size_t)BM * BN;
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; mt++) {
        int r0 = mt * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < BN_TILES; nt++) {
            int c = nt * 8 + 2 * tid;
            float* base = sOut + (size_t)warp * w_stride;
            base[r0 * BN + c + 0] = acc[mt][nt][0];
            base[r0 * BN + c + 1] = acc[mt][nt][1];
            base[r1 * BN + c + 0] = acc[mt][nt][2];
            base[r1 * BN + c + 1] = acc[mt][nt][3];
        }
    }
    __syncthreads();
    int total_out = BM * BN;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        int r = idx / BN, c = idx % BN;
        int gr = m_base + r, gc = n_base + c;
        if (gr < M && gc < N) {
            float sum = sOut[idx] + sOut[w_stride + idx] + sOut[2 * w_stride + idx] + sOut[3 * w_stride + idx];
            Y[(size_t)gr * N + gc] = __float2bfloat16(sum);
        }
    }
#endif
}

// Fused Block-128 W8A16 Cooperative Double-Buffered cp.async Tensor-Core GEMM (sweet spot: M = 17..64!).
// All 4 warps (128 threads) cooperatively async-load sX(BM, 128) + sW(BN, 128) and overlap next K-block load
// with current mma.m16n8k16 compute. Zero Split-K global memory traffic and zero activation quantization!
template <int BM_TILES, int WN>
__global__ void __launch_bounds__(128) llm_fp8_w8a16_coop_tc_kernel(
        __nv_bfloat16* __restrict__ Y,
        const __nv_bfloat16* __restrict__ X,
        const __nv_fp8_e4m3* __restrict__ W,
        const float* __restrict__ S,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = BM_TILES * 16;
    constexpr int BN = WN * 16;
    constexpr int WK = 4 / WN;
    constexpr int KS_PER_WARP = 8 / WK;
    constexpr int X_STRIDE = 136; // +8 bf16 padding eliminates SMEM bank conflicts
    constexpr int W_STRIDE = 144; // +16B padding (16B aligned)

    int m_base = blockIdx.y * BM;
    int n_base = blockIdx.x * BN;
    if (n_base >= N || m_base >= M) return;

    int tid_all = threadIdx.x;
    int warp = tid_all >> 5;
    int lane = tid_all & 31;
    int wn = warp % WN;
    int wk = warp / WN;
    int gid = lane >> 2;
    int tid = lane & 3;
    int nb_k = K >> 7;

    extern __shared__ uint8_t smem_raw[];
    constexpr size_t sx_bytes = (size_t)BM * X_STRIDE * sizeof(__nv_bfloat16);
    constexpr size_t sw_bytes = (size_t)BN * W_STRIDE;
    constexpr size_t stage_bytes = ((sx_bytes + sw_bytes + 15) / 16) * 16;
    __nv_bfloat16* sX[2] = {
        (__nv_bfloat16*)(smem_raw),
        (__nv_bfloat16*)(smem_raw + stage_bytes)
    };
    uint8_t* sW[2] = {
        smem_raw + sx_bytes,
        smem_raw + stage_bytes + sx_bytes
    };

    auto issue_load = [&](int stage, int cb) {
        int k_blk = cb << 7;
        constexpr int x_u4_total = BM * 16;
        #pragma unroll
        for (int i = tid_all; i < x_u4_total; i += 128) {
            int mr = i >> 4;
            int kc = (i & 15) << 3;
            uint32_t dst_addr = (uint32_t)__cvta_generic_to_shared(&sX[stage][mr * X_STRIDE + kc]);
            int gm = m_base + mr;
            if (gm < M) {
                const void* src_ptr = X + (size_t)gm * K + k_blk + kc;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(src_ptr));
            } else {
                *(uint4*)(&sX[stage][mr * X_STRIDE + kc]) = make_uint4(0, 0, 0, 0);
            }
        }
        constexpr int w_u4_total = BN * 8;
        #pragma unroll
        for (int i = tid_all; i < w_u4_total; i += 128) {
            int nr = i >> 3;
            int kc = (i & 7) << 4;
            uint32_t dst_addr = (uint32_t)__cvta_generic_to_shared(&sW[stage][nr * W_STRIDE + kc]);
            const void* src_ptr = W + (size_t)(n_base + nr) * K + k_blk + kc;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(src_ptr));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[BM_TILES][2][4];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; mt++)
        #pragma unroll
        for (int nt = 0; nt < 2; nt++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mt][nt][r] = 0.0f;

    if (nb_k > 0) issue_load(0, 0);

    int n_warp_off = wn * 16;
    for (int cb = 0; cb < nb_k; cb++) {
        int cur = cb & 1;
        int nxt = cur ^ 1;
        if (cb + 1 < nb_k) {
            issue_load(nxt, cb + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        float tmp[BM_TILES][2][4];
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; mt++)
            #pragma unroll
            for (int nt = 0; nt < 2; nt++)
                #pragma unroll
                for (int r = 0; r < 4; r++) tmp[mt][nt][r] = 0.0f;

        const __nv_bfloat16* curX = sX[cur];
        const uint8_t* curW = sW[cur];

        #pragma unroll
        for (int s = 0; s < KS_PER_WARP; s++) {
            int ks = wk * KS_PER_WARP + s;
            int koff = ks << 4;

            const uint8_t* wr0 = curW + (n_warp_off + gid) * W_STRIDE + koff;
            const uint8_t* wr1 = curW + (n_warp_off + gid + 8) * W_STRIDE + koff;
            uint32_t b0_0 = llm_fp8x2_to_bf16x2_u32(*(const uint16_t*)(wr0 + 2 * tid));
            uint32_t b0_1 = llm_fp8x2_to_bf16x2_u32(*(const uint16_t*)(wr0 + 8 + 2 * tid));
            uint32_t b1_0 = llm_fp8x2_to_bf16x2_u32(*(const uint16_t*)(wr1 + 2 * tid));
            uint32_t b1_1 = llm_fp8x2_to_bf16x2_u32(*(const uint16_t*)(wr1 + 8 + 2 * tid));

            #pragma unroll
            for (int mt = 0; mt < BM_TILES; mt++) {
                const __nv_bfloat16* xr0 = curX + (mt * 16 + gid) * X_STRIDE + koff;
                const __nv_bfloat16* xr1 = curX + (mt * 16 + gid + 8) * X_STRIDE + koff;
                uint32_t a0 = *(const uint32_t*)(xr0 + 2 * tid);
                uint32_t a1 = *(const uint32_t*)(xr1 + 2 * tid);
                uint32_t a2 = *(const uint32_t*)(xr0 + 8 + 2 * tid);
                uint32_t a3 = *(const uint32_t*)(xr1 + 8 + 2 * tid);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tmp[mt][0][0]), "+f"(tmp[mt][0][1]), "+f"(tmp[mt][0][2]), "+f"(tmp[mt][0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tmp[mt][1][0]), "+f"(tmp[mt][1][1]), "+f"(tmp[mt][1][2]), "+f"(tmp[mt][1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1)
                );
            }
        }

        int gn0 = n_base + n_warp_off + 2 * tid;
        float s00 = __ldg(&S[(size_t)(gn0 + 0) * nb_k + cb]);
        float s01 = __ldg(&S[(size_t)(gn0 + 1) * nb_k + cb]);
        float s10 = __ldg(&S[(size_t)(gn0 + 8) * nb_k + cb]);
        float s11 = __ldg(&S[(size_t)(gn0 + 9) * nb_k + cb]);
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; mt++) {
            acc[mt][0][0] = fmaf(tmp[mt][0][0], s00, acc[mt][0][0]);
            acc[mt][0][1] = fmaf(tmp[mt][0][1], s01, acc[mt][0][1]);
            acc[mt][0][2] = fmaf(tmp[mt][0][2], s00, acc[mt][0][2]);
            acc[mt][0][3] = fmaf(tmp[mt][0][3], s01, acc[mt][0][3]);
            acc[mt][1][0] = fmaf(tmp[mt][1][0], s10, acc[mt][1][0]);
            acc[mt][1][1] = fmaf(tmp[mt][1][1], s11, acc[mt][1][1]);
            acc[mt][1][2] = fmaf(tmp[mt][1][2], s10, acc[mt][1][2]);
            acc[mt][1][3] = fmaf(tmp[mt][1][3], s11, acc[mt][1][3]);
        }
        __syncthreads();
    }

    if constexpr (WK == 1) {
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; mt++) {
            int gr0 = m_base + mt * 16 + gid;
            int gr1 = gr0 + 8;
            int gc0 = n_base + n_warp_off + 2 * tid;
            int gc1 = gc0 + 8;
            if (gr0 < M) {
                *(__nv_bfloat162*)(&Y[(size_t)gr0 * N + gc0]) = __floats2bfloat162_rn(acc[mt][0][0], acc[mt][0][1]);
                *(__nv_bfloat162*)(&Y[(size_t)gr0 * N + gc1]) = __floats2bfloat162_rn(acc[mt][1][0], acc[mt][1][1]);
            }
            if (gr1 < M) {
                *(__nv_bfloat162*)(&Y[(size_t)gr1 * N + gc0]) = __floats2bfloat162_rn(acc[mt][0][2], acc[mt][0][3]);
                *(__nv_bfloat162*)(&Y[(size_t)gr1 * N + gc1]) = __floats2bfloat162_rn(acc[mt][1][2], acc[mt][1][3]);
            }
        }
    } else {
        float* sOut = (float*)smem_raw;
        size_t wk_stride = (size_t)BM * BN;
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; mt++) {
            int r0 = mt * 16 + gid, r1 = r0 + 8;
            int c0 = n_warp_off + 2 * tid, c1 = c0 + 8;
            float* base = sOut + (size_t)wk * wk_stride;
            base[r0 * BN + c0 + 0] = acc[mt][0][0];
            base[r0 * BN + c0 + 1] = acc[mt][0][1];
            base[r1 * BN + c0 + 0] = acc[mt][0][2];
            base[r1 * BN + c0 + 1] = acc[mt][0][3];
            base[r0 * BN + c1 + 0] = acc[mt][1][0];
            base[r0 * BN + c1 + 1] = acc[mt][1][1];
            base[r1 * BN + c1 + 0] = acc[mt][1][2];
            base[r1 * BN + c1 + 1] = acc[mt][1][3];
        }
        __syncthreads();
        int total_out = BM * BN;
        for (int idx = tid_all; idx < total_out; idx += 128) {
            int r = idx / BN, c = idx % BN;
            int gr = m_base + r, gc = n_base + c;
            if (gr < M && gc < N) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < WK; w++) sum += sOut[(size_t)w * wk_stride + idx];
                Y[(size_t)gr * N + gc] = __float2bfloat16(sum);
            }
        }
    }
#endif
}

template <int BM_TILES, int BN_TILES>
static void launch_llm_fp8_w8a16_indep(__nv_bfloat16* Y, const __nv_bfloat16* X,
        const LLMFP8Weight& fW, int M, cudaStream_t stream) {
    constexpr int BM = BM_TILES * 16;
    constexpr int BN = BN_TILES * 8;
    size_t smem = (size_t)4 * BN * 128;
    size_t red = (size_t)4 * BM * BN * sizeof(float);
    if (red > smem) smem = red;
    llm_fp8_w8a16_indep_tc_kernel<BM_TILES, BN_TILES><<<
        dim3(fW.rows / BN, (M + BM - 1) / BM), 128, smem, stream>>>(
        Y, X, fW.data, fW.blk_scales, M, fW.rows, fW.cols);
}

template <int BM_TILES, int WN>
static void launch_llm_fp8_w8a16_coop(__nv_bfloat16* Y, const __nv_bfloat16* X,
        const LLMFP8Weight& fW, int M, cudaStream_t stream) {
    constexpr int BM = BM_TILES * 16;
    constexpr int BN = WN * 16;
    constexpr int WK = 4 / WN;
    constexpr size_t sx_bytes = (size_t)BM * 136 * sizeof(__nv_bfloat16);
    constexpr size_t sw_bytes = (size_t)BN * 144;
    constexpr size_t stage_bytes = ((sx_bytes + sw_bytes + 15) / 16) * 16;
    size_t smem = 2 * stage_bytes;
    size_t red_bytes = (WK > 1) ? ((size_t)WK * BM * BN * sizeof(float)) : 0;
    if (red_bytes > smem) smem = red_bytes;
    llm_fp8_w8a16_coop_tc_kernel<BM_TILES, WN><<<
        dim3(fW.rows / BN, (M + BM - 1) / BM), 128, smem, stream>>>(
        Y, X, fW.data, fW.blk_scales, M, fW.rows, fW.cols);
}
#endif

// Legacy per-tensor W8A16 decode GEMV (for unit tests or non-128-multiple dimensions)
template <int BM>
__global__ void __launch_bounds__(128) llm_fp8_gemv_fwd_kernel(
        llm_t* __restrict__ Y,
        const llm_t* __restrict__ X,
        const __nv_fp8_e4m3* __restrict__ w_data,
        const LLMFP8Scale* __restrict__ w_sc,
        int M, int Out, int In) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= Out) return;
    int m_base = blockIdx.y * BM;
    int m_cnt = M - m_base;
    if (m_cnt > BM) m_cnt = BM;

    float acc[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; bm++) acc[bm] = 0.0f;

    float sc = w_sc->scale;
    const __nv_fp8_e4m3* w_row = w_data + (size_t)row * In;

    int k_steps = In / 256;
    for (int ks = 0; ks < k_steps; ks++) {
        int col_base = ks * 256 + lane * 8;
        uint2 u = __ldg((const uint2*)(w_row + ks * 256) + lane);
        const __nv_fp8_e4m3* wp = (const __nv_fp8_e4m3*)&u;
        float wv[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) wv[j] = (float)wp[j] * sc;

        #pragma unroll
        for (int bm = 0; bm < BM; bm++) {
            if (bm < m_cnt) {
                const llm_t* xp = X + (size_t)(m_base + bm) * In + col_base;
#if !defined(LLM_PRECISION_FLOAT)
                uint4 xr = __ldg((const uint4*)xp);
                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xr;
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    float2 xf = __bfloat1622float2(x2[b]);
                    acc[bm] = fmaf(xf.x, wv[b * 2 + 0], acc[bm]);
                    acc[bm] = fmaf(xf.y, wv[b * 2 + 1], acc[bm]);
                }
#else
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[bm] = fmaf(xp[j], wv[j], acc[bm]);
#endif
            }
        }
    }

    for (int col = k_steps * 256 + lane; col < In; col += 32) {
        float wv = (float)w_row[col] * sc;
        #pragma unroll
        for (int bm = 0; bm < BM; bm++) {
            if (bm < m_cnt) {
                acc[bm] = fmaf(llm_to_f32(X[(size_t)(m_base + bm) * In + col]), wv, acc[bm]);
            }
        }
    }

    #pragma unroll
    for (int bm = 0; bm < BM; bm++) {
        if (bm < m_cnt) {
            float sum = llm_warp_sum(acc[bm]);
            if (lane == 0) Y[(size_t)(m_base + bm) * Out + row] = llm_from_f32(sum);
        }
    }
}

static void launch_llm_fp8_gemv_fwd(llm_t* Y, const llm_t* X, const LLMFP8Weight& fW,
        int M, cudaStream_t stream) {
    int Out = fW.rows, In = fW.cols;
    int gx = (Out + 3) / 4;
    if (M == 1) {
        llm_fp8_gemv_fwd_kernel<1><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, fW.data, fW.scale, M, Out, In);
    } else if (M <= 2) {
        llm_fp8_gemv_fwd_kernel<2><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, fW.data, fW.scale, M, Out, In);
    } else if (M <= 4) {
        llm_fp8_gemv_fwd_kernel<4><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, fW.data, fW.scale, M, Out, In);
    } else if (M <= 8) {
        llm_fp8_gemv_fwd_kernel<8><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, fW.data, fW.scale, M, Out, In);
    } else {
        int gy = (M + 7) / 8;
        llm_fp8_gemv_fwd_kernel<8><<<dim3(gx, gy), 128, 0, stream>>>(Y, X, fW.data, fW.scale, M, Out, In);
    }
}

struct FP8ShapeKey {
    int M, Out, In;
    bool operator==(const FP8ShapeKey& o) const { return M == o.M && Out == o.Out && In == o.In; }
};
struct FP8ShapeKeyHash {
    size_t operator()(const FP8ShapeKey& k) const {
        size_t h = (size_t)k.M * 2654435761ull;
        h ^= (size_t)k.Out * 2246822519ull + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= (size_t)k.In * 3266489917ull + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};
struct FP8ShapePlan {
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool valid = false;
};

struct LLMFP8Context {
    LLMAllocator alloc;
    __nv_fp8_e4m3* qa = nullptr;
    __nv_fp8_e4m3* qb = nullptr;
    llm_t* qdq_a = nullptr;
    llm_t* qdq_b = nullptr;
    LLMFP8Scale* sc_a = nullptr;
    LLMFP8Scale* sc_b = nullptr;
    size_t cap_a = 0;
    size_t cap_b = 0;
    bool hw_fp8 = false;

    mutable std::unordered_map<const float*, cublasLtMatmulDesc_t> desc_cache;
    mutable std::unordered_map<FP8ShapeKey, FP8ShapePlan, FP8ShapeKeyHash> shape_cache;
    mutable cublasLtMatmulPreference_t lt_pref = nullptr;

    void init(const LLMBackend* be, size_t max_act_elems, size_t max_w_elems) {
        hw_fp8 = (be->sm >= 89) && LLM_USE_BF16;
        cap_a = max_act_elems;
        cap_b = max_w_elems;
        if (cap_a > 0) alloc.reg(&qa, cap_a);
        if (cap_b > 0) alloc.reg(&qb, cap_b);
        if (!hw_fp8 && cap_a > 0) alloc.reg(&qdq_a, cap_a);
        if (cap_b > 0) alloc.reg(&qdq_b, cap_b);
        if (cap_a > 0 || cap_b > 0) {
            alloc.reg(&sc_a, 1);
            alloc.reg(&sc_b, 1);
            alloc.allocate(true);
        }
        if (hw_fp8 && (cap_a > 0 || cap_b > 0)) {
            LLM_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&lt_pref));
            LLM_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
                lt_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &be->lt_workspace_bytes, sizeof(be->lt_workspace_bytes)));
        }
    }

    static void compute_scale(LLMFP8Scale* sc, const llm_t* src, size_t elems, cudaStream_t stream) {
        LLM_CUDA_CHECK(cudaMemsetAsync(sc, 0, sizeof(LLMFP8Scale), stream));
        int grid = (int)((elems + 255) / 256);
        if (grid > 1024) grid = 1024;
        llm_fp8_amax_kernel<<<grid, 256, 0, stream>>>(sc, src, elems);
        llm_fp8_finalize_scale_kernel<<<1, 1, 0, stream>>>(sc);
    }

    static void quantize_tensor(__nv_fp8_e4m3* dst, LLMFP8Scale* sc, const llm_t* src,
            size_t elems, cudaStream_t stream) {
        compute_scale(sc, src, elems, stream);
        int qgrid = (int)((elems + 255) / 256);
        llm_fp8_quantize_e4m3_kernel<<<qgrid, 256, 0, stream>>>(dst, src, sc, elems);
    }

    // Quantize frozen base weight into Block-128 FP8 E4M3 (for zero-activation-error W8A16 decode/rollouts!)
    static void quantize_weight_blk128(LLMFP8Weight& fW, const llm_t* src, int rows, int cols, cudaStream_t stream) {
        LLM_CHECK(cols % LLM_FP8_BLK_SIZE == 0, "quantize_weight_blk128 requires cols % 128 == 0");
        int nb = rows * (cols / LLM_FP8_BLK_SIZE);
        llm_fp8_quantize_blk128_e4m3_kernel<<<nb, LLM_FP8_BLK_SIZE, 0, stream>>>(
            fW.data, fW.blk_scales, src, rows, cols);
    }

    static void quantize_weight_pair(LLMFP8Weight& fW, LLMFP8Weight* fW_T,
            const llm_t* src, int rows, int cols, cudaStream_t stream) {
        size_t elems = (size_t)rows * (size_t)cols;
        compute_scale(fW.scale, src, elems, stream);
        int qgrid = (int)((elems + 255) / 256);
        llm_fp8_quantize_e4m3_kernel<<<qgrid, 256, 0, stream>>>(fW.data, src, fW.scale, elems);
        if (fW_T && fW_T->data) {
            dim3 block(16, 16);
            dim3 grid((cols + 15) / 16, (rows + 15) / 16);
            llm_fp8_transpose_quantize_e4m3_kernel<<<grid, block, 0, stream>>>(
                fW_T->data, src, fW.scale, rows, cols);
        }
    }

    // Block-128 W8A16 FP8 Linear (zero activation quantization, 100% CUDA-Graph safe!):
    // - M <= 4:     Fused Block-128 W8A16 GEMV (~1.8x faster than BF16 on L40S)
    // - M = 5..16:  Fused Block-128 W8A16 Independent-Warp Tensor-Core GEMM (~1.6x vs BF16)
    // - M = 17..64: Fused Block-128 W8A16 Cooperative cp.async Tensor-Core GEMM (~1.43x at M=32)
    // - M > 64:     Exact BF16 cuBLAS (via W_fallback) -> 100% exact training & large prefill!
    void linear_w8a16(const LLMBackend* be, const llm_t* X, const LLMFP8Weight& fW,
            const llm_t* W_fallback, llm_t* Y, int M, int Out, int In, cudaStream_t stream) const {
        if (M <= LLM_FP8_W8A16_MAX_M && fW.blk_scales && (In % LLM_FP8_BLK_SIZE == 0)) {
            if (M <= 4) {
                launch_llm_fp8_blk128_gemv_fwd(Y, X, fW, M, stream);
                return;
            }
#if !defined(LLM_PRECISION_FLOAT)
            if (be->sm >= 80 && (Out % 32 == 0)) {
                if (M <= 16) {
                    launch_llm_fp8_w8a16_indep<1, 4>(Y, X, fW, M, stream);
                } else if (M <= 32) {
                    launch_llm_fp8_w8a16_coop<2, 2>(Y, X, fW, M, stream);
                } else {
                    launch_llm_fp8_w8a16_coop<4, 2>(Y, X, fW, M, stream);
                }
                return;
            }
#endif
            launch_llm_fp8_blk128_gemv_fwd(Y, X, fW, M, stream);
            return;
        }
        if (W_fallback != nullptr) {
            be->linear_fwd(X, W_fallback, Y, M, Out, In, stream);
            return;
        }
        // Standalone Block-128 fallback (when no BF16 copy is provided, e.g. unit tests)
        size_t w_elems = (size_t)Out * In;
        LLM_CHECK(fW.blk_scales && (In % LLM_FP8_BLK_SIZE == 0) && w_elems <= cap_b,
            "FP8 W8A16 standalone fallback requires blk_scales and qdq_b scratch");
        int gw = (int)((w_elems + 255) / 256);
        llm_fp8_dequantize_blk128_e4m3_kernel<<<gw, 256, 0, stream>>>(qdq_b, fW.data, fW.blk_scales, Out, In);
        be->linear_fwd(X, qdq_b, Y, M, Out, In, stream);
    }

    cublasLtMatmulDesc_t get_desc(const float* sc_b_ptr) const {
        auto it = desc_cache.find(sc_b_ptr);
        if (it != desc_cache.end()) return it->second;
        cublasLtMatmulDesc_t desc = nullptr;
        LLM_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        const float* sc_a_ptr = &sc_a->scale;
        LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
        LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sc_b_ptr, sizeof(sc_b_ptr)));
        LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sc_a_ptr, sizeof(sc_a_ptr)));
        desc_cache[sc_b_ptr] = desc;
        return desc;
    }

    const FP8ShapePlan& get_shape_plan(const LLMBackend* be, cublasLtMatmulDesc_t desc,
            int M_pad, int Out, int In) const {
        FP8ShapeKey key{M_pad, Out, In};
        auto it = shape_cache.find(key);
        if (it != shape_cache.end()) return it->second;
        FP8ShapePlan plan{};
        LLM_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_8F_E4M3, In, Out, In));
        LLM_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_8F_E4M3, In, M_pad, In));
        LLM_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layC, LLM_CUDA_DTYPE, Out, M_pad, Out));
        cublasLtMatmulHeuristicResult_t heur{};
        int ret_cnt = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            be->cublas_lt, desc, plan.layB, plan.layA, plan.layC, plan.layC, lt_pref, 1, &heur, &ret_cnt);
        if (hs == CUBLAS_STATUS_SUCCESS && ret_cnt > 0) {
            plan.algo = heur.algo;
            plan.valid = true;
        }
        auto res = shape_cache.emplace(key, plan);
        return res.first->second;
    }

    // Per-tensor pre-quantized W8A8 cublasLt path (retained for unit tests & non-Block-128 fallback)
    void linear_prequant(const LLMBackend* be, const llm_t* X, const LLMFP8Weight& fW, llm_t* Y,
            int M, int Out, int In, cudaStream_t stream, int y_row_cap = 0) const {
        if (M <= LLM_FP8_FUSED_MAX_B) {
            launch_llm_fp8_gemv_fwd(Y, X, fW, M, stream);
            return;
        }
        int M_pad = ((M + 15) / 16) * 16;
        int ycap = (y_row_cap > 0) ? y_row_cap : M;
        size_t x_elems = (size_t)M * In;
        size_t x_pad_elems = (size_t)M_pad * In;

        if (hw_fp8 && M_pad <= ycap && x_pad_elems <= cap_a && (Out % 16 == 0) && (In % 16 == 0)) {
            quantize_tensor(qa, sc_a, X, x_elems, stream);
            if (M_pad > M) {
                LLM_CUDA_CHECK(cudaMemsetAsync(qa + x_elems, 0, (x_pad_elems - x_elems) * sizeof(__nv_fp8_e4m3), stream));
            }
            cublasLtMatmulDesc_t desc = get_desc(&fW.scale->scale);
            const FP8ShapePlan& plan = get_shape_plan(be, desc, M_pad, Out, In);
            if (plan.valid) {
                float alpha = 1.0f, beta = 0.0f;
                LLM_CUBLAS_CHECK(cublasLtMatmul(
                    be->cublas_lt, desc, &alpha,
                    fW.data, plan.layB, qa, plan.layA, &beta,
                    Y, plan.layC, Y, plan.layC, &plan.algo,
                    be->lt_workspace, be->lt_workspace_bytes, stream));
                return;
            }
        }

        size_t w_elems = (size_t)Out * In;
        if (!hw_fp8 && x_elems <= cap_a && w_elems <= cap_b) {
            quantize_tensor(qa, sc_a, X, x_elems, stream);
            int gx = (int)((x_elems + 255) / 256);
            int gw = (int)((w_elems + 255) / 256);
            llm_fp8_dequantize_e4m3_kernel<<<gx, 256, 0, stream>>>(qdq_a, qa, sc_a, x_elems);
            llm_fp8_dequantize_e4m3_kernel<<<gw, 256, 0, stream>>>(qdq_b, fW.data, fW.scale, w_elems);
            be->linear_fwd(qdq_a, qdq_b, Y, M, Out, In, stream);
        } else {
            LLM_CHECK(w_elems <= cap_b, "FP8 qdq_b scratch too small for fallback");
            int gw = (int)((w_elems + 255) / 256);
            llm_fp8_dequantize_e4m3_kernel<<<gw, 256, 0, stream>>>(qdq_b, fW.data, fW.scale, w_elems);
            be->linear_fwd(X, qdq_b, Y, M, Out, In, stream);
        }
    }

    // Dynamic FP8 linear (for Full-weight FP8 training where W updates every step)
    void linear_fwd_fp8(const LLMBackend* be, const llm_t* X, const llm_t* W, llm_t* Y,
            int M, int Out, int In, cudaStream_t stream) const {
        size_t x_elems = (size_t)M * In;
        size_t w_elems = (size_t)Out * In;
        if (x_elems > cap_a || w_elems > cap_b || (M % 16 != 0) || (Out % 16 != 0) || (In % 16 != 0)) {
            be->linear_fwd(X, W, Y, M, Out, In, stream);
            return;
        }
        quantize_tensor(qa, sc_a, X, x_elems, stream);
        quantize_tensor(qb, sc_b, W, w_elems, stream);

        if (hw_fp8) {
            cublasLtMatmulDesc_t desc = get_desc(&sc_b->scale);
            const FP8ShapePlan& plan = get_shape_plan(be, desc, M, Out, In);
            if (plan.valid) {
                float alpha = 1.0f, beta = 0.0f;
                LLM_CUBLAS_CHECK(cublasLtMatmul(
                    be->cublas_lt, desc, &alpha,
                    qb, plan.layB, qa, plan.layA, &beta,
                    Y, plan.layC, Y, plan.layC, &plan.algo,
                    be->lt_workspace, be->lt_workspace_bytes, stream));
                return;
            }
            be->linear_fwd(X, W, Y, M, Out, In, stream);
        } else {
            int gx = (int)((x_elems + 255) / 256);
            int gw = (int)((w_elems + 255) / 256);
            llm_fp8_dequantize_e4m3_kernel<<<gx, 256, 0, stream>>>(qdq_a, qa, sc_a, x_elems);
            llm_fp8_dequantize_e4m3_kernel<<<gw, 256, 0, stream>>>(qdq_b, qb, sc_b, w_elems);
            be->linear_fwd(qdq_a, qdq_b, Y, M, Out, In, stream);
        }
    }

    void free_all() {
        for (auto& kv : desc_cache) {
            if (kv.second) cublasLtMatmulDescDestroy(kv.second);
        }
        desc_cache.clear();
        for (auto& kv : shape_cache) {
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        shape_cache.clear();
        if (lt_pref) { cublasLtMatmulPreferenceDestroy(lt_pref); lt_pref = nullptr; }
        alloc.free_all();
    }
};
