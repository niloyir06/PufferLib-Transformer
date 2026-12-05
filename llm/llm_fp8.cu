#pragma once
#include "llm_backend.cu"
#include <cuda_fp8.h>

// Ada / Hopper / Blackwell FP8 (E4M3) Quantization & cuBLASLt Tensor Core Linear Path
// - Per-tensor dynamic absmax scaling into __nv_fp8_e4m3 (max finite = 448.0f), zero CPU sync!
// - Hardware FP8 Tensor Core cublasLtMatmul on sm >= 89 (Ada/Hopper/Blackwell)
// - Clean software QDQ E4M3 fallback on sm < 89 (Ampere) for exact numerical validation

static constexpr float LLM_FP8_E4M3_MAX = 448.0f;

struct LLMFP8Scale {
    float amax;
    float scale;     // amax / 448.0f (multiply FP8 -> FP32)
    float inv_scale; // 448.0f / amax (multiply FP32 -> FP8)
    float _pad;
};

__global__ void llm_fp8_amax_kernel(LLMFP8Scale* __restrict__ sc,
        const llm_t* __restrict__ x, size_t n) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        local_max = fmaxf(local_max, fabsf(llm_to_f32(x[i])));
    }
    // Warp + block max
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
            // Positive float atomicMax via uint32 bit-cast (monotone for IEEE754 non-negative floats!)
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

__global__ void llm_fp8_dequantize_e4m3_kernel(llm_t* __restrict__ dst,
        const __nv_fp8_e4m3* __restrict__ src, const LLMFP8Scale* __restrict__ sc, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = llm_from_f32((float)src[i] * sc->scale);
    }
}

struct LLMFP8Context {
    LLMAllocator alloc;
    __nv_fp8_e4m3* qa = nullptr;
    __nv_fp8_e4m3* qb = nullptr;
    llm_t* qdq_a = nullptr; // Used only on sm < 89 software QDQ fallback
    llm_t* qdq_b = nullptr;
    LLMFP8Scale* sc_a = nullptr;
    LLMFP8Scale* sc_b = nullptr;
    size_t cap_a = 0;
    size_t cap_b = 0;
    bool hw_fp8 = false;

    void init(const LLMBackend* be, size_t max_act_elems, size_t max_w_elems) {
        hw_fp8 = (be->sm >= 89) && LLM_USE_BF16;
        cap_a = max_act_elems;
        cap_b = max_w_elems;
        alloc.reg(&qa, cap_a);
        alloc.reg(&qb, cap_b);
        if (!hw_fp8) {
            alloc.reg(&qdq_a, cap_a);
            alloc.reg(&qdq_b, cap_b);
        }
        alloc.reg(&sc_a, 1);
        alloc.reg(&sc_b, 1);
        alloc.allocate(true);
    }

    static void quantize_tensor(__nv_fp8_e4m3* dst, LLMFP8Scale* sc, const llm_t* src,
            size_t elems, cudaStream_t stream) {
        LLM_CUDA_CHECK(cudaMemsetAsync(sc, 0, sizeof(LLMFP8Scale), stream));
        int grid = (int)((elems + 255) / 256);
        if (grid > 1024) grid = 1024;
        llm_fp8_amax_kernel<<<grid, 256, 0, stream>>>(sc, src, elems);
        llm_fp8_finalize_scale_kernel<<<1, 1, 0, stream>>>(sc);
        int qgrid = (int)((elems + 255) / 256);
        llm_fp8_quantize_e4m3_kernel<<<qgrid, 256, 0, stream>>>(dst, src, sc, elems);
    }

    // Hardware FP8 Tensor Core GEMM (sm >= 89): row-major C (M, N) = A(M, K) @ B(N, K)^T
    // Note: cuBLASLt FP8 requires TN layout in column-major -> B_rm(N, K) is KxN col-major (OP_T -> NxK),
    // A_rm(M, K) is KxM col-major (OP_N -> KxM), so C^T(N, M) = B_cm^T(N, K) @ A_cm(K, M)!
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
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
            LLM_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
            int8_t fast_accum = 1;
            const float* sc_b_ptr = &sc_b->scale;
            const float* sc_a_ptr = &sc_a->scale;
            LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
            LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
            LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
            LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sc_b_ptr, sizeof(sc_b_ptr)));
            LLM_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sc_a_ptr, sizeof(sc_a_ptr)));

            LLM_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, In, Out, In));
            LLM_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, In, M, In));
            LLM_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layC, LLM_CUDA_DTYPE, Out, M, Out));

            float alpha = 1.0f, beta = 0.0f;
            cublasLtMatmulPreference_t pref = nullptr;
            LLM_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            LLM_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &be->lt_workspace_bytes, sizeof(be->lt_workspace_bytes)));
            cublasLtMatmulHeuristicResult_t heur{};
            int ret_cnt = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                be->cublas_lt, desc, layB, layA, layC, layC, pref, 1, &heur, &ret_cnt);
            if (hs == CUBLAS_STATUS_SUCCESS && ret_cnt > 0) {
                LLM_CUBLAS_CHECK(cublasLtMatmul(
                    be->cublas_lt, desc, &alpha,
                    qb, layB, qa, layA, &beta,
                    Y, layC, Y, layC, &heur.algo,
                    be->lt_workspace, be->lt_workspace_bytes, stream));
            } else {
                // Clean fallback if heuristic unavailable for unusual dims
                be->linear_fwd(X, W, Y, M, Out, In, stream);
            }
            cublasLtMatmulPreferenceDestroy(pref);
            cublasLtMatrixLayoutDestroy(layB);
            cublasLtMatrixLayoutDestroy(layA);
            cublasLtMatrixLayoutDestroy(layC);
            cublasLtMatmulDescDestroy(desc);
        } else {
            // Software QDQ E4M3 emulation on Ampere (sm < 89): exact FP8 E4M3 quantization noise validation!
            int gx = (int)((x_elems + 255) / 256);
            int gw = (int)((w_elems + 255) / 256);
            llm_fp8_dequantize_e4m3_kernel<<<gx, 256, 0, stream>>>(qdq_a, qa, sc_a, x_elems);
            llm_fp8_dequantize_e4m3_kernel<<<gw, 256, 0, stream>>>(qdq_b, qb, sc_b, w_elems);
            be->linear_fwd(qdq_a, qdq_b, Y, M, Out, In, stream);
        }
    }

    void free_all() {
        alloc.free_all();
        cap_a = 0;
        cap_b = 0;
    }
};
