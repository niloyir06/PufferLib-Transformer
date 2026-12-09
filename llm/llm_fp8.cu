#pragma once
#include "llm_backend.cu"
#include <cuda_fp8.h>
#include <unordered_map>

// Ada / Hopper / Blackwell FP8 (E4M3) Quantization, Fused W8A16 Decode, and Cached cuBLASLt Engine
// - Per-tensor dynamic absmax scaling into __nv_fp8_e4m3 (max finite = 448.0f), zero CPU sync!
// - Pre-quantized FP8 base weights (W and W^T) for LoRA: quantizes frozen weights ONCE at load time,
//   hitting native sm>=89 TN FP8 Tensor Cores in BOTH forward and backward dX (733 TFLOPS on L40S)!
// - Cached cublasLt descriptors & heuristic algos -> zero per-call CPU overhead & 100% CUDA-Graph safe!
// - Fused W8A16 FP8 decode GEMV kernel for small M (1..8) -> reads 1-byte FP8 weights directly from VRAM!
// - Clean software QDQ E4M3 fallback on sm < 89 (Ampere) exercising the exact same plumbing & math!

static constexpr float LLM_FP8_E4M3_MAX = 448.0f;
static constexpr int   LLM_FP8_FUSED_MAX_B = 8; // M<=8 uses fused W8A16 FP8 GEMV; M>8 uses FP8 Tensor Cores!

struct LLMFP8Scale {
    float amax;
    float scale;     // amax / 448.0f (multiply FP8 -> FP32)
    float inv_scale; // 448.0f / amax (multiply FP32 -> FP8)
    float _pad;
};

struct LLMFP8Weight {
    __nv_fp8_e4m3* data = nullptr;   // (rows, cols) row-major FP8 E4M3
    LLMFP8Scale*   scale = nullptr;  // device per-tensor scale (shared with transposed twin)
    int rows = 0;
    int cols = 0;
    size_t num_elems() const { return (size_t)rows * (size_t)cols; }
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

// Fused W8A16 FP8 Decode GEMV/GEMM: Y (M, Out) = X (M, In) @ W_fp8(Out, In)^T
// Designed for small M (1..8) so 1-byte FP8 weights are read ONCE directly from VRAM (zero BF16 round-trip!).
// Grid: (ceil(Out / 4), ceil(M / BM)), Block: 128 threads (4 warps = 4 output rows per block).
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

    // Fast vectorized path: 256 cols/step (8 bytes = uint2 per lane -> 256B coalesced per warp!)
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

    // Tail columns (handles any In not divisible by 256)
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
    llm_t* qdq_a = nullptr; // Used on sm < 89 software QDQ fallback OR unaligned fallback
    llm_t* qdq_b = nullptr;
    LLMFP8Scale* sc_a = nullptr;
    LLMFP8Scale* sc_b = nullptr;
    size_t cap_a = 0;
    size_t cap_b = 0;
    bool hw_fp8 = false;

    // Host caches for zero-overhead, CUDA-Graph-safe cublasLt FP8 execution on sm >= 89!
    mutable std::unordered_map<const float*, cublasLtMatmulDesc_t> desc_cache;
    mutable std::unordered_map<FP8ShapeKey, FP8ShapePlan, FP8ShapeKeyHash> shape_cache;
    mutable cublasLtMatmulPreference_t lt_pref = nullptr;

    void init(const LLMBackend* be, size_t max_act_elems, size_t max_w_elems) {
        hw_fp8 = (be->sm >= 89) && LLM_USE_BF16;
        cap_a = max_act_elems;
        cap_b = max_w_elems;
        alloc.reg(&qa, cap_a);
        alloc.reg(&qb, cap_b);
        if (!hw_fp8) {
            alloc.reg(&qdq_a, cap_a);
        }
        // Always keep qdq_b so any unaligned edge shape can safely fall back to dequant + cuBLAS
        alloc.reg(&qdq_b, cap_b);
        alloc.reg(&sc_a, 1);
        alloc.reg(&sc_b, 1);
        alloc.allocate(true);
        if (hw_fp8) {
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

    // Lookup or create cached cublasLtMatmulDesc_t for a given device weight-scale pointer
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

    // Lookup or create cached cublasLt layouts + heuristic algo for TN shape (M_pad, Out, In)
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

    // Pre-quantized FP8 linear (used by FP8 LoRA forward, backward dX via W^T, prefill, and decode!):
    // - M <= 8: fused W8A16 FP8 decode GEMV (reads 1-byte FP8 weights directly from VRAM, zero BF16 round-trip!)
    // - M > 8:  cached sm>=89 FP8 Tensor Cores (pads ragged M up to align16 when y_row_cap allows!)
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

        // Software QDQ E4M3 fallback (sm < 89) OR unaligned shape fallback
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

    // Dynamic FP8 linear (for Full-weight FP8 training where W updates every step!)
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
