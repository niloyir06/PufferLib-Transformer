#pragma once
#include "llm_kernels.cu"

// 4-bit NormalFloat (NF4) QLoRA Kernels (Dettmers et al., 2023)
// - Exact 16-level NF4 codebook, blocksize = 64 per-block FP32 absmax scale (4.5 bits/param)
// - Fast GPU quantize (1 warp / 64 weights), vectorized uint4 dequant (32 weights/thread),
//   and fused W4A16 decode GEMM/GEMV (reads 4-bit weights once directly from VRAM for small B!)

static constexpr int LLM_NF4_BLOCK = 64;
static constexpr int LLM_NF4_FUSED_MAX_B = 4; // M<=4 uses warp-LUT fused W4A16 GEMV; M>4 uses async dq_stream + Tensor Core cuBLAS!

// Exact bitsandbytes NF4 16-level codebook
__device__ __constant__ float c_nf4_lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f
};

// Exact midpoints between adjacent NF4 levels for nearest-neighbor quantization
__device__ __constant__ float c_nf4_mid[15] = {
    -0.8480964004993439f,
    -0.6106329262256622f,
    -0.4599952697753906f,
    -0.33967943489551544f,
    -0.23460740596055984f,
    -0.13791173323988914f,
    -0.045525018125772476f,
     0.03979014977812767f,
     0.1202552504837513f,
     0.2035212516784668f,
     0.2920137718319893f,
     0.3893125355243683f,
     0.5016634166240692f,
     0.6427869200706482f,
     0.8614784181118011f
};

struct LLMNF4Weight {
    uint8_t* data = nullptr;    // (rows * cols / 2,) packed pairs: low nibble = even, high nibble = odd
    float*   scales = nullptr;  // (rows * cols / 64,) per-64-element FP32 absmax scale
    int      rows = 0;          // Out
    int      cols = 0;          // In (multiple of 64)

    size_t num_elems() const { return (size_t)rows * (size_t)cols; }
    size_t num_bytes() const { return num_elems() / 2; }
    size_t num_blocks() const { return num_elems() / LLM_NF4_BLOCK; }
};

__device__ __forceinline__ uint8_t llm_nf4_encode_val(float x) {
    // 4-step binary search over 15 midpoints -> exact nearest NF4 code in [0..15]
    int idx = (x >= c_nf4_mid[7]) ? 8 : 0;
    idx += (x >= c_nf4_mid[idx + 3]) ? 4 : 0;
    idx += (x >= c_nf4_mid[idx + 1]) ? 2 : 0;
    idx += (x >= c_nf4_mid[idx + 0]) ? 1 : 0;
    return (uint8_t)idx;
}

// Quantize flat (rows * cols) llm_t tensor -> NF4 (packed uint8 + per-64 FP32 absmax scale).
// 1 warp (32 lanes) processes 1 NF4 block (64 weights = 32 packed bytes).
__global__ void llm_nf4_quantize_kernel(
        uint8_t* __restrict__ out_data,
        float* __restrict__ out_scales,
        const llm_t* __restrict__ src,
        long num_blocks) {
    long blk = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (blk >= num_blocks) return;
    int lane = threadIdx.x & 31;

    long base = blk * LLM_NF4_BLOCK + (long)lane * 2;
    float v0 = llm_to_f32(src[base + 0]);
    float v1 = llm_to_f32(src[base + 1]);

    float amax = fmaxf(fabsf(v0), fabsf(v1));
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    if (lane == 0) out_scales[blk] = amax;

    float inv_scale = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
    uint8_t q0 = llm_nf4_encode_val(v0 * inv_scale);
    uint8_t q1 = llm_nf4_encode_val(v1 * inv_scale);
    out_data[blk * 32 + lane] = (uint8_t)(q0 | (q1 << 4));
}

// High-bandwidth coalesced NF4 -> llm_t dequantization (8 weights/thread + warp-register LUT!).
// - 100% coalesced: 32 lanes read 128B (uint32/lane) and write 512B contiguous (uint4/lane in BF16)
// - Zero constant-cache serialization: 16-entry NF4 codebook lives in lane registers via __shfl_sync!
__global__ void llm_nf4_dequant_kernel(
        llm_t* __restrict__ dst,
        const uint8_t* __restrict__ data,
        const float* __restrict__ scales,
        long num_chunks8) {
    long c = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long c_safe = (c < num_chunks8) ? c : 0;

    // Load 16-entry NF4 LUT into warp registers once (lanes 0..15 and 16..31 each hold all 16 levels)
    float my_lut = c_nf4_lut[threadIdx.x & 15];

    // Chunk c covers weights [8*c .. 8*c + 7], all sharing scale[c >> 3]!
    float sc = __ldg(scales + (c_safe >> 3));
    uint32_t u = __ldg((const uint32_t*)data + c_safe);

    float vals[8];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        uint32_t byte_v = (u >> (b * 8)) & 0xFFu;
        vals[2 * b + 0] = __shfl_sync(0xffffffff, my_lut, (int)(byte_v & 0xFu), 16) * sc;
        vals[2 * b + 1] = __shfl_sync(0xffffffff, my_lut, (int)((byte_v >> 4) & 0xFu), 16) * sc;
    }

    if (c >= num_chunks8) return;
#if !defined(LLM_PRECISION_FLOAT)
    uint4 out_v;
    __nv_bfloat162* p = (__nv_bfloat162*)&out_v;
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        p[b] = __floats2bfloat162_rn(vals[2 * b + 0], vals[2 * b + 1]);
    }
    ((uint4*)dst)[c] = out_v;
#else
    float4* dst4 = (float4*)dst;
    dst4[2 * c + 0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
    dst4[2 * c + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
#endif
}

// Fused W4A16 Decode GEMM/GEMV: Y (M, Out) = X (M, In) @ W_nf4(Out, In)^T
// Designed for small M (1..16) during autoregressive decode so 4-bit weights are read ONCE from VRAM!
// Grid: (ceil(Out / 4), ceil(M / BM)), Block: 128 threads (4 warps = 4 output rows per block).
// Each warp streams across In in steps of 256 weights (32 lanes x 8 weights = 4 packed bytes/lane = 4 NF4 blocks).
template <int BM>
__global__ void __launch_bounds__(128) llm_nf4_gemv_fwd_kernel(
        llm_t* __restrict__ Y,
        const llm_t* __restrict__ X,
        const uint8_t* __restrict__ w_data,
        const float* __restrict__ w_scales,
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

    // Load 16-entry NF4 codebook into warp registers once (lanes 0..15 & 16..31 each hold all 16 levels).
    // Note `row` is warp-uniform, so all 32 lanes are active here -> zero constant-cache serialization!
    float my_lut = c_nf4_lut[lane & 15];

    const uint8_t* w_row = w_data + ((long)row * In) / 2;
    const float* s_row = w_scales + ((long)row * In) / LLM_NF4_BLOCK;

    // Process 256 columns per step: each lane reads 4 packed bytes (8 weights),
    // which all fall inside ONE 64-element block (lane / 8 selects block 0..3 within the 256-col tile!).
    int k_steps = In / 256;
    int blk_in_tile = lane >> 3; // 0..3
    for (int ks = 0; ks < k_steps; ks++) {
        int col_base = ks * 256 + lane * 8;
        uint32_t u = __ldg((const uint32_t*)(w_row + (ks * 128)) + lane);
        float sc = __ldg(s_row + ks * 4 + blk_in_tile);

        float wv[8];
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            uint32_t byte_v = (u >> (b * 8)) & 0xFFu;
            wv[b * 2 + 0] = __shfl_sync(0xffffffff, my_lut, (int)(byte_v & 0xFu), 16) * sc;
            wv[b * 2 + 1] = __shfl_sync(0xffffffff, my_lut, (int)((byte_v >> 4) & 0xFu), 16) * sc;
        }

        #pragma unroll
        for (int bm = 0; bm < BM; bm++) {
            if (bm < m_cnt) {
                const llm_t* xp = X + (long)(m_base + bm) * In + col_base;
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
                for (int j = 0; j < 8; j++) {
                    acc[bm] = fmaf(xp[j], wv[j], acc[bm]);
                }
#endif
            }
        }
    }

    // Handle tail columns if In is a multiple of 64 but not 256 (e.g., In = 896 = 3*256 + 128!)
    int rem_start = k_steps * 256;
    for (int k_blk = rem_start; k_blk < In; k_blk += LLM_NF4_BLOCK) {
        int col = k_blk + lane * 2;
        uint8_t byte_v = __ldg(w_row + (col / 2));
        float sc = __ldg(s_row + (k_blk / LLM_NF4_BLOCK));
        float w0 = __shfl_sync(0xffffffff, my_lut, (int)(byte_v & 0xFu), 16) * sc;
        float w1 = __shfl_sync(0xffffffff, my_lut, (int)((byte_v >> 4) & 0xFu), 16) * sc;
        #pragma unroll
        for (int bm = 0; bm < BM; bm++) {
            if (bm < m_cnt) {
                const llm_t* xp = X + (long)(m_base + bm) * In + col;
                acc[bm] = fmaf(llm_to_f32(xp[0]), w0, acc[bm]);
                acc[bm] = fmaf(llm_to_f32(xp[1]), w1, acc[bm]);
            }
        }
    }

    // Warp reduce each acc[bm]
    #pragma unroll
    for (int bm = 0; bm < BM; bm++) {
        if (bm < m_cnt) {
            float sum = llm_warp_sum(acc[bm]);
            if (lane == 0) {
                Y[(long)(m_base + bm) * Out + row] = llm_from_f32(sum);
            }
        }
    }
}

static void launch_llm_nf4_quantize(const LLMNF4Weight& qW, const llm_t* src, cudaStream_t stream) {
    LLM_CHECK(qW.cols % LLM_NF4_BLOCK == 0, "NF4 weight cols must be divisible by 64");
    long num_blocks = (long)qW.num_blocks();
    int warps_per_blk = 8;
    int grid = (int)((num_blocks + warps_per_blk - 1) / warps_per_blk);
    llm_nf4_quantize_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(qW.data, qW.scales, src, num_blocks);
}

static void launch_llm_nf4_dequant(llm_t* dst, const LLMNF4Weight& qW, cudaStream_t stream) {
    LLM_CHECK(qW.cols % LLM_NF4_BLOCK == 0, "NF4 weight cols must be divisible by 64");
    long num_chunks8 = (long)(qW.num_elems() / 8);
    int grid = (int)((num_chunks8 + 255) / 256);
    llm_nf4_dequant_kernel<<<grid, 256, 0, stream>>>(dst, qW.data, qW.scales, num_chunks8);
}

static void launch_llm_nf4_gemv_fwd(llm_t* Y, const llm_t* X, const LLMNF4Weight& qW,
        int M, cudaStream_t stream) {
    LLM_CHECK(qW.cols % LLM_NF4_BLOCK == 0, "NF4 weight cols must be divisible by 64");
    int Out = qW.rows, In = qW.cols;
    int gx = (Out + 3) / 4;
    if (M == 1) {
        llm_nf4_gemv_fwd_kernel<1><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, qW.data, qW.scales, M, Out, In);
    } else if (M <= 2) {
        llm_nf4_gemv_fwd_kernel<2><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, qW.data, qW.scales, M, Out, In);
    } else if (M <= 4) {
        llm_nf4_gemv_fwd_kernel<4><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, qW.data, qW.scales, M, Out, In);
    } else if (M <= 8) {
        llm_nf4_gemv_fwd_kernel<8><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, qW.data, qW.scales, M, Out, In);
    } else if (M <= 16) {
        llm_nf4_gemv_fwd_kernel<16><<<dim3(gx, 1), 128, 0, stream>>>(Y, X, qW.data, qW.scales, M, Out, In);
    } else {
        int gy = (M + 7) / 8;
        llm_nf4_gemv_fwd_kernel<8><<<dim3(gx, gy), 128, 0, stream>>>(Y, X, qW.data, qW.scales, M, Out, In);
    }
}
