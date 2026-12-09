#pragma once
#include "llm_config.h"

// Automatic GPU capability detection & backend dispatch table.
// Portable Base runs on any CUDA GPU (sm_80+); Ampere fast path activates on sm_80/86.
// Hooks for Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/120) slot in here cleanly.

enum LLMBackendKind {
    LLM_BACKEND_BASE = 0,
    LLM_BACKEND_AMPERE_80 = 1,
    LLM_BACKEND_AMPERE_86 = 2,
    LLM_BACKEND_ADA_89 = 3,
    LLM_BACKEND_HOPPER_90 = 4,
    LLM_BACKEND_BLACKWELL_100 = 5,
};

struct LLMBackend {
    LLMBackendKind kind = LLM_BACKEND_BASE;
    const char* name = "base";
    int device_id = 0;
    int sm = 0;
    int sm_count = 0;
    int max_smem_per_block = 0;
    int max_smem_optin = 0;
    size_t vram_bytes = 0;

    // Dispatch flags selected from GPU capabilities (or --backend override)
    bool use_ampere_fa = false;   // Fused Ampere BF16 Tensor Core FlashAttention-2 (d<=128)
    bool use_cp_async = false;    // Ampere cp.async shared-memory async prefetch
    bool use_cublaslt = false;    // cuBLASLt heuristic GEMMs (BF16; FP8 hook for sm>=89)
    bool use_fp8 = false;         // Reserved for Ada/Hopper/Blackwell server path
    bool overlap_dw = true;       // Side-stream dW // dX overlap

    cublasHandle_t cublas = nullptr;
    cublasHandle_t cublas_dw = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* lt_workspace = nullptr;
    void* dw_workspace = nullptr;
    size_t lt_workspace_bytes = 32ull * 1024ull * 1024ull;
    size_t dw_workspace_bytes = 8ull * 1024ull * 1024ull;

    cudaStream_t dw_stream = nullptr;
    cudaEvent_t ev_dw_start = nullptr;
    cudaEvent_t ev_dw_done = nullptr;

    void init(const char* override_name = "auto", int dev = 0, bool verbose = true) {
        device_id = dev;
        LLM_CUDA_CHECK(cudaSetDevice(dev));
        cudaDeviceProp prop{};
        LLM_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        sm = prop.major * 10 + prop.minor;
        sm_count = prop.multiProcessorCount;
        max_smem_per_block = (int)prop.sharedMemPerBlock;
        max_smem_optin = (int)prop.sharedMemPerBlockOptin;
        vram_bytes = prop.totalGlobalMem;

        bool force_base = (override_name && strcmp(override_name, "base") == 0);
        bool force_ampere = (override_name && strcmp(override_name, "ampere") == 0);

        if (force_base) {
            kind = LLM_BACKEND_BASE;
            name = "base";
            use_ampere_fa = false;
            use_cp_async = false;
            use_cublaslt = false;
        } else if (force_ampere || sm >= 80) {
            if (sm == 80) {
                kind = LLM_BACKEND_AMPERE_80;
                name = "ampere_sm80";
            } else if (sm == 86 || sm == 87 || force_ampere) {
                kind = LLM_BACKEND_AMPERE_86;
                name = "ampere_sm86";
            } else if (sm == 89) {
                kind = LLM_BACKEND_ADA_89;
                name = "ada_sm89_ampere_compat";
            } else if (sm == 90) {
                kind = LLM_BACKEND_HOPPER_90;
                name = "hopper_sm90_ampere_compat";
            } else {
                kind = LLM_BACKEND_BLACKWELL_100;
                name = "blackwell_ampere_compat";
            }
            use_ampere_fa = LLM_USE_BF16 && (sm >= 80);
            use_cp_async = (sm >= 80);
            use_cublaslt = true;
            use_fp8 = false; // Enabled in future Ada/Hopper/Blackwell pass
        } else {
            kind = LLM_BACKEND_BASE;
            name = "base";
        }

        LLM_CUBLAS_CHECK(cublasCreate(&cublas));
        LLM_CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));
        LLM_CUBLAS_CHECK(cublasLtCreate(&cublas_lt));
        LLM_CUDA_CHECK(cudaMalloc(&lt_workspace, lt_workspace_bytes));
        LLM_CUBLAS_CHECK(cublasSetWorkspace(cublas, lt_workspace, lt_workspace_bytes));

        LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&dw_stream, cudaStreamNonBlocking));
        LLM_CUBLAS_CHECK(cublasCreate(&cublas_dw));
        LLM_CUBLAS_CHECK(cublasSetMathMode(cublas_dw, CUBLAS_DEFAULT_MATH));
        LLM_CUDA_CHECK(cudaMalloc(&dw_workspace, dw_workspace_bytes));
        LLM_CUBLAS_CHECK(cublasSetWorkspace(cublas_dw, dw_workspace, dw_workspace_bytes));
        LLM_CUBLAS_CHECK(cublasSetStream(cublas_dw, dw_stream));
        LLM_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dw_start, cudaEventDisableTiming));
        LLM_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dw_done, cudaEventDisableTiming));

        if (verbose) {
            printf("[puffer_llm] GPU=%s (sm_%d, %d SMs, %.1f GB VRAM) -> backend=%s (fa=%d, cp_async=%d, lt=%d, dtype=%s)\n",
                prop.name, sm, sm_count, (double)vram_bytes / (1024.0 * 1024.0 * 1024.0),
                name, (int)use_ampere_fa, (int)use_cp_async, (int)use_cublaslt,
                LLM_USE_BF16 ? "bf16" : "fp32");
        }
    }

    void destroy() {
        if (ev_dw_start) cudaEventDestroy(ev_dw_start);
        if (ev_dw_done) cudaEventDestroy(ev_dw_done);
        if (cublas_dw) cublasDestroy(cublas_dw);
        if (dw_workspace) cudaFree(dw_workspace);
        if (dw_stream) cudaStreamDestroy(dw_stream);
        if (lt_workspace) cudaFree(lt_workspace);
        if (cublas_lt) cublasLtDestroy(cublas_lt);
        if (cublas) cublasDestroy(cublas);
        cublas = nullptr;
        cublas_dw = nullptr;
        cublas_lt = nullptr;
        lt_workspace = nullptr;
        dw_workspace = nullptr;
        dw_stream = nullptr;
        ev_dw_start = nullptr;
        ev_dw_done = nullptr;
    }

    // Row-major GEMM with explicit leading dimensions (enables zero-copy LoRA slice updates!).
    void gemm_ex(bool trans_a, bool trans_b, int M, int N, int K,
            const llm_t* A, int lda_rm, const llm_t* B, int ldb_rm,
            llm_t* C, int ldc_rm,
            cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) const {
        if (M == 0 || N == 0 || K == 0) return;
        cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        LLM_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        LLM_CUBLAS_CHECK(cublasGemmEx(
            cublas, op_b, op_a,
            N, M, K,
            &alpha,
            B, LLM_CUDA_DTYPE, ldb_rm,
            A, LLM_CUDA_DTYPE, lda_rm,
            &beta,
            C, LLM_CUDA_DTYPE, ldc_rm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major GEMM: C (M, N) = alpha * op(A) @ op(B) + beta * C
    // Implemented via column-major identity: C^T (N, M) = op(B)^T @ op(A)^T.
    void gemm(bool trans_a, bool trans_b, int M, int N, int K,
            const llm_t* A, const llm_t* B, llm_t* C,
            cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) const {
        int lda = trans_a ? M : K;
        int ldb = trans_b ? K : N;
        gemm_ex(trans_a, trans_b, M, N, K, A, lda, B, ldb, C, N, stream, alpha, beta);
    }

    // Convenience wrappers for row-major Linear: Y (M, Out) = X (M, In) @ W (Out, In)^T
    void linear_fwd(const llm_t* X, const llm_t* W, llm_t* Y,
            int M, int Out, int In, cudaStream_t stream,
            float alpha = 1.0f, float beta = 0.0f) const {
        gemm(false, true, M, Out, In, X, W, Y, stream, alpha, beta);
    }

    // dX (M, In) = dY (M, Out) @ W (Out, In)
    void linear_bwd_dx(const llm_t* dY, const llm_t* W, llm_t* dX,
            int M, int Out, int In, cudaStream_t stream,
            float alpha = 1.0f, float beta = 0.0f) const {
        gemm(false, false, M, In, Out, dY, W, dX, stream, alpha, beta);
    }

    // Row-major GEMM with FP32 output C (exact FP32 gradient accumulation for BF16/FP32 inputs!).
    void gemm_ex_f32out(bool trans_a, bool trans_b, int M, int N, int K,
            const llm_t* A, int lda_rm, const llm_t* B, int ldb_rm,
            float* C, int ldc_rm,
            cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) const {
        if (M == 0 || N == 0 || K == 0) return;
        cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        LLM_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        LLM_CUBLAS_CHECK(cublasGemmEx(
            cublas, op_b, op_a,
            N, M, K,
            &alpha,
            B, LLM_CUDA_DTYPE, ldb_rm,
            A, LLM_CUDA_DTYPE, lda_rm,
            &beta,
            C, CUDA_R_32F, ldc_rm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major gemm_ex on dedicated cublas_dw + dw_stream with FP32 output C (concurrent FP32 dW!).
    void gemm_ex_dw_f32out(bool trans_a, bool trans_b, int M, int N, int K,
            const llm_t* A, int lda_rm, const llm_t* B, int ldb_rm,
            float* C, int ldc_rm,
            cudaStream_t main_stream, float alpha = 1.0f, float beta = 0.0f) const {
        if (M == 0 || N == 0 || K == 0) return;
        if (!overlap_dw) {
            gemm_ex_f32out(trans_a, trans_b, M, N, K, A, lda_rm, B, ldb_rm, C, ldc_rm, main_stream, alpha, beta);
            return;
        }
        cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        LLM_CUBLAS_CHECK(cublasGemmEx(
            cublas_dw, op_b, op_a,
            N, M, K,
            &alpha,
            B, LLM_CUDA_DTYPE, ldb_rm,
            A, LLM_CUDA_DTYPE, lda_rm,
            &beta,
            C, CUDA_R_32F, ldc_rm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // dW (Out, In, FP32) = dY^T (Out, M) @ X (M, In)
    void linear_bwd_dw(const llm_t* dY, const llm_t* X, float* dW,
            int M, int Out, int In, cudaStream_t stream,
            float alpha = 1.0f, float beta = 1.0f) const {
        gemm_ex_f32out(true, false, Out, In, M, dY, Out, X, In, dW, In, stream, alpha, beta);
    }

    // Fork dw_stream to wait on main_stream's current point (works both eagerly & inside CUDA Graphs!)
    void dw_fork(cudaStream_t main_stream) const {
        if (!overlap_dw) return;
        LLM_CUDA_CHECK(cudaEventRecord(ev_dw_start, main_stream));
        LLM_CUDA_CHECK(cudaStreamWaitEvent(dw_stream, ev_dw_start, 0));
    }

    // Side-stream async FP32 dW overlap (waits on main stream event, runs dW on dedicated cublas_dw + dw_stream)
    void linear_bwd_dw_async(const llm_t* dY, const llm_t* X, float* dW,
            int M, int Out, int In, cudaStream_t main_stream,
            float alpha = 1.0f, float beta = 1.0f) const {
        if (!overlap_dw) {
            linear_bwd_dw(dY, X, dW, M, Out, In, main_stream, alpha, beta);
            return;
        }
        dw_fork(main_stream);
        gemm_ex_dw_f32out(true, false, Out, In, M, dY, Out, X, In, dW, In, main_stream, alpha, beta);
    }

    void dw_join(cudaStream_t main_stream) const {
        if (!overlap_dw) return;
        LLM_CUDA_CHECK(cudaEventRecord(ev_dw_done, dw_stream));
        LLM_CUDA_CHECK(cudaStreamWaitEvent(main_stream, ev_dw_done, 0));
    }

    // Strided-batched GEMM for portable base attention (FP32 or --backend=base):
    // C_i (M, N) = alpha * op(A_i) @ op(B_i) + beta * C_i
    void gemm_strided_batched(bool trans_a, bool trans_b, int M, int N, int K,
            const llm_t* A, long long stride_a,
            const llm_t* B, long long stride_b,
            llm_t* C, long long stride_c,
            int batch_count, cudaStream_t stream,
            float alpha = 1.0f, float beta = 0.0f) const {
        cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        int lda = trans_a ? M : K;
        int ldb = trans_b ? K : N;
        int ldc = N;
        LLM_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        LLM_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, op_b, op_a,
            N, M, K,
            &alpha,
            B, LLM_CUDA_DTYPE, ldb, stride_b,
            A, LLM_CUDA_DTYPE, lda, stride_a,
            &beta,
            C, LLM_CUDA_DTYPE, ldc, stride_c,
            batch_count,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // FP32 Strided-batched GEMM (used by exact FP32 Gated DeltaNet chunkwise WY/UT algorithm!)
    void gemm_strided_batched_f32(bool trans_a, bool trans_b, int M, int N, int K,
            const float* A, long long stride_a,
            const float* B, long long stride_b,
            float* C, long long stride_c,
            int batch_count, cudaStream_t stream,
            float alpha = 1.0f, float beta = 0.0f) const {
        if (M == 0 || N == 0 || K == 0 || batch_count == 0) return;
        cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        int lda = trans_a ? M : K;
        int ldb = trans_b ? K : N;
        int ldc = N;
        LLM_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        LLM_CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, op_b, op_a,
            N, M, K,
            &alpha,
            B, ldb, stride_b,
            A, lda, stride_a,
            &beta,
            C, ldc, stride_c,
            batch_count));
    }
};
