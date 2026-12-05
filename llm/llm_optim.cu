#pragma once
#include "llm_model.cu"
#include <vector>

// Hybrid Optimizer for PufferLib-LLM:
//  - FP32-master AdamW for all trainable tensors (LoRA, 1D norms/biases, embeddings, and full weights)
//  - Optional Muon (Newton-Schulz-5 orthogonalized momentum) for 2D hidden matrices in full-weight mode
//  - Global L2 gradient-norm clipping + cosine LR schedule with linear warmup

struct LLMParamEntry {
    llm_t* weight = nullptr;      // Device weight (BF16 or FP32)
    float* grad_f32 = nullptr;    // Device grad in FP32 (exact grad accumulation for all params!)
    size_t elems = 0;
    int rows = 0, cols = 0;       // 2D shape for Muon (0 = 1D / AdamW only)
    bool decay = true;            // Weight decay (false for 1D norms/biases)
    bool use_muon = false;
};

__global__ void llm_grad_norm_sq_llm_kernel(float* __restrict__ out_sq,
        const llm_t* __restrict__ g, size_t n) {
    __shared__ float smem[32];
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = llm_to_f32(g[i]);
        acc += v * v;
    }
    acc = llm_block_sum(acc, smem);
    if (threadIdx.x == 0) atomicAdd(out_sq, acc);
}

__global__ void llm_grad_norm_sq_f32_kernel(float* __restrict__ out_sq,
        unsigned int* __restrict__ nonfinite_flag,
        const float* __restrict__ g, size_t n) {
    __shared__ float smem[32];
    float acc = 0.0f;
    unsigned int bad = 0u;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = g[i];
        if (!isfinite(v)) bad = 1u;
        acc += v * v;
    }
    acc = llm_block_sum(acc, smem);
    if (bad && nonfinite_flag) atomicOr(nonfinite_flag, 1u);
    if (threadIdx.x == 0) atomicAdd(out_sq, acc);
}

__global__ void llm_init_master_kernel(float* __restrict__ master,
        const llm_t* __restrict__ w, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) master[i] = llm_to_f32(w[i]);
}

__global__ void llm_adamw_step_llm_grad_kernel(llm_t* __restrict__ w,
        float* __restrict__ master, float* __restrict__ m, float* __restrict__ v,
        const llm_t* __restrict__ g, size_t n,
        float lr, float beta1, float beta2, float inv_bc1, float inv_bc2,
        float eps, float wd, float grad_clip_scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gf = llm_to_f32(g[i]) * grad_clip_scale;
    float wi = master[i];
    if (wd > 0.0f) wi *= (1.0f - lr * wd);
    float mi = beta1 * m[i] + (1.0f - beta1) * gf;
    float vi = beta2 * v[i] + (1.0f - beta2) * gf * gf;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    wi -= lr * m_hat / (sqrtf(v_hat) + eps);
    master[i] = wi;
    w[i] = llm_from_f32(wi);
}

__global__ void llm_adamw_step_f32_grad_kernel(llm_t* __restrict__ w,
        float* __restrict__ master, float* __restrict__ m, float* __restrict__ v,
        const float* __restrict__ g, size_t n,
        float lr, float beta1, float beta2, float inv_bc1, float inv_bc2,
        float eps, float wd, float grad_clip_scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gf = g[i] * grad_clip_scale;
    float wi = master[i];
    if (wd > 0.0f) wi *= (1.0f - lr * wd);
    float mi = beta1 * m[i] + (1.0f - beta1) * gf;
    float vi = beta2 * v[i] + (1.0f - beta2) * gf * gf;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    wi -= lr * m_hat / (sqrtf(v_hat) + eps);
    master[i] = wi;
    w[i] = llm_from_f32(wi);
}

// Muon Nesterov momentum update from FP32 grad: buf = mu*buf + g; out = mu*buf + g (cast to llm_t for NS5 GEMMs)
__global__ void llm_muon_momentum_kernel(float* __restrict__ buf, llm_t* __restrict__ X_out,
        const float* __restrict__ g, size_t n, float mu, float grad_clip_scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gf = g[i] * grad_clip_scale;
    float bi = mu * buf[i] + gf;
    buf[i] = bi;
    X_out[i] = llm_from_f32(mu * bi + gf);
}

// Zero-CPU-sync device scaling by 1 / (sqrt(*norm_sq_d) + 1e-7f)
__global__ void llm_scale_llm_by_norm_sq_kernel(llm_t* __restrict__ x,
        const float* __restrict__ norm_sq_d, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float inv_norm = rsqrtf(fmaxf(norm_sq_d[0], 0.0f) + 1e-14f);
        x[i] = llm_from_f32(llm_to_f32(x[i]) * inv_norm);
    }
}

// B = b * A + c * A2 (used inside Newton-Schulz-5: X <- a*X + (b*A + c*A^2)*X)
__global__ void llm_ns_poly_kernel(llm_t* __restrict__ B, const llm_t* __restrict__ A,
        const llm_t* __restrict__ A2, size_t n, float b_coef, float c_coef) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) B[i] = llm_from_f32(b_coef * llm_to_f32(A[i]) + c_coef * llm_to_f32(A2[i]));
}

__global__ void llm_muon_apply_kernel(llm_t* __restrict__ w, float* __restrict__ master,
        const llm_t* __restrict__ X, size_t n, float lr_scaled, float wd, float base_lr) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float wi = master[i];
    if (wd > 0.0f) wi *= (1.0f - base_lr * wd);
    wi -= lr_scaled * llm_to_f32(X[i]);
    master[i] = wi;
    w[i] = llm_from_f32(wi);
}

struct LLMOptimizer {
    LLMBackend* be = nullptr;
    std::vector<LLMParamEntry> entries;
    std::vector<float*> masters;
    std::vector<float*> m_bufs;
    std::vector<float*> v_bufs;
    LLMAllocator state_alloc;

    // Muon NS5 scratch (allocated only if any entry uses Muon)
    LLMAllocator muon_scratch_alloc;
    llm_t* ns_X = nullptr;
    llm_t* ns_X2 = nullptr;
    llm_t* ns_A = nullptr;
    llm_t* ns_A2 = nullptr;
    llm_t* ns_B = nullptr;
    float* norm_sq_d = nullptr;
    unsigned int* nonfinite_d = nullptr;

    int step_count = 0;
    int skipped_steps = 0;

    void add_param(llm_t* w, float* g_f32, size_t elems,
            int rows, int cols, bool decay, bool muon) {
        entries.push_back({w, g_f32, elems, rows, cols, decay, muon});
    }

    void init(LLMBackend* backend) {
        be = backend;
        int np = (int)entries.size();
        masters.resize(np, nullptr);
        m_bufs.resize(np, nullptr);
        v_bufs.resize(np, nullptr);

        size_t max_muon_elems = 0;
        size_t max_muon_s = 0;
        for (int i = 0; i < np; i++) {
            state_alloc.reg(&masters[i], entries[i].elems);
            state_alloc.reg(&m_bufs[i], entries[i].elems);
            if (!entries[i].use_muon) {
                state_alloc.reg(&v_bufs[i], entries[i].elems);
            } else {
                max_muon_elems = max_muon_elems > entries[i].elems ? max_muon_elems : entries[i].elems;
                size_t s = (size_t)(entries[i].rows < entries[i].cols ? entries[i].rows : entries[i].cols);
                max_muon_s = max_muon_s > s ? max_muon_s : s;
            }
        }
        state_alloc.reg(&norm_sq_d, 1);
        state_alloc.reg(&nonfinite_d, 1);
        state_alloc.allocate(true);

        // Initialize FP32 master weights from loaded device weights
        for (int i = 0; i < np; i++) {
            llm_init_master_kernel<<<llm_grid((long)entries[i].elems), LLM_BLOCK_SIZE>>>(
                masters[i], entries[i].weight, entries[i].elems);
        }

        if (max_muon_elems > 0) {
            muon_scratch_alloc.reg(&ns_X, max_muon_elems);
            muon_scratch_alloc.reg(&ns_X2, max_muon_elems);
            muon_scratch_alloc.reg(&ns_A, max_muon_s * max_muon_s);
            muon_scratch_alloc.reg(&ns_A2, max_muon_s * max_muon_s);
            muon_scratch_alloc.reg(&ns_B, max_muon_s * max_muon_s);
            muon_scratch_alloc.allocate(true);
        }
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
    }

    static float cosine_lr(int step, int warmup, int total, float base_lr, float min_ratio) {
        if (warmup > 0 && step < warmup) {
            return base_lr * ((float)(step + 1) / (float)warmup);
        }
        if (total <= warmup) return base_lr;
        float progress = (float)(step - warmup) / (float)(total - warmup);
        if (progress > 1.0f) progress = 1.0f;
        float cos_val = 0.5f * (1.0f + cosf(3.1415926535f * progress));
        return base_lr * (min_ratio + (1.0f - min_ratio) * cos_val);
    }

    // Performs global grad-norm clipping + NaN/Inf skip guard + FP32-master AdamW/Muon step.
    // Returns global grad norm (or NaN/Inf if step was safely skipped).
    float step(float lr, float muon_lr, float beta1, float beta2, float eps,
            float wd, float max_grad_norm, float muon_mu, cudaStream_t stream) {
        LLM_CUDA_CHECK(cudaMemsetAsync(norm_sq_d, 0, sizeof(float), stream));
        LLM_CUDA_CHECK(cudaMemsetAsync(nonfinite_d, 0, sizeof(unsigned int), stream));

        int np = (int)entries.size();
        for (int i = 0; i < np; i++) {
            const auto& e = entries[i];
            int blocks = (int)((e.elems + LLM_BLOCK_SIZE - 1) / LLM_BLOCK_SIZE);
            if (blocks > 512) blocks = 512;
            llm_grad_norm_sq_f32_kernel<<<blocks, LLM_BLOCK_SIZE, 0, stream>>>(
                norm_sq_d, nonfinite_d, e.grad_f32, e.elems);
        }
        float h_norm_sq = 0.0f;
        unsigned int h_nonfinite = 0u;
        LLM_CUDA_CHECK(cudaMemcpyAsync(&h_norm_sq, norm_sq_d, sizeof(float), cudaMemcpyDeviceToHost, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(&h_nonfinite, nonfinite_d, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
        LLM_CUDA_CHECK(cudaStreamSynchronize(stream));
        float gnorm = sqrtf(h_norm_sq);

        if (h_nonfinite != 0u || !isfinite(h_norm_sq) || !isfinite(gnorm)) {
            skipped_steps++;
            fprintf(stderr, "[OPTIM WARNING] Non-finite gradient detected (gnorm=%.4g, flag=%u) — skipping step (total skipped=%d)\n",
                gnorm, h_nonfinite, skipped_steps);
            return NAN;
        }

        step_count++;
        float clip_scale = (max_grad_norm > 0.0f && gnorm > max_grad_norm)
            ? (max_grad_norm / (gnorm + 1e-6f)) : 1.0f;

        float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)step_count));
        float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)step_count));

        for (int i = 0; i < np; i++) {
            const auto& e = entries[i];
            float wdi = e.decay ? wd : 0.0f;
            if (!e.use_muon) {
                int g = llm_grid((long)e.elems);
                llm_adamw_step_f32_grad_kernel<<<g, LLM_BLOCK_SIZE, 0, stream>>>(
                    e.weight, masters[i], m_bufs[i], v_bufs[i], e.grad_f32, e.elems,
                    lr, beta1, beta2, inv_bc1, inv_bc2, eps, wdi, clip_scale);
            } else {
                // Muon: Nesterov momentum + device-side Frobenius normalize (0 CPU syncs!) + 5-step NS
                int R = e.rows, C = e.cols;
                int g = llm_grid((long)e.elems);
                llm_muon_momentum_kernel<<<g, LLM_BLOCK_SIZE, 0, stream>>>(
                    m_bufs[i], ns_X, e.grad_f32, e.elems, muon_mu, clip_scale);
                LLM_CUDA_CHECK(cudaMemsetAsync(norm_sq_d, 0, sizeof(float), stream));
                int nb = g > 512 ? 512 : g;
                llm_grad_norm_sq_llm_kernel<<<nb, LLM_BLOCK_SIZE, 0, stream>>>(norm_sq_d, ns_X, e.elems);
                llm_scale_llm_by_norm_sq_kernel<<<g, LLM_BLOCK_SIZE, 0, stream>>>(ns_X, norm_sq_d, e.elems);

                // NS5 coefficients (Jordan / Keller Muon standard)
                const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
                bool tall = (R > C);
                int S = tall ? C : R;
                llm_t* cur = ns_X;
                llm_t* nxt = ns_X2;
                for (int it = 0; it < 5; it++) {
                    if (!tall) {
                        // A = X @ X^T (R, R)
                        be->gemm(false, true, R, R, C, cur, cur, ns_A, stream, 1.0f, 0.0f);
                        be->gemm(false, false, R, R, R, ns_A, ns_A, ns_A2, stream, 1.0f, 0.0f);
                        llm_ns_poly_kernel<<<llm_grid((long)S * S), LLM_BLOCK_SIZE, 0, stream>>>(
                            ns_B, ns_A, ns_A2, (size_t)S * S, b_c, c_c);
                        // nxt = a*cur + B @ cur
                        LLM_CUDA_CHECK(cudaMemcpyAsync(nxt, cur, e.elems * sizeof(llm_t), cudaMemcpyDeviceToDevice, stream));
                        be->gemm(false, false, R, C, R, ns_B, cur, nxt, stream, 1.0f, a_c);
                    } else {
                        // A = X^T @ X (C, C)
                        be->gemm(true, false, C, C, R, cur, cur, ns_A, stream, 1.0f, 0.0f);
                        be->gemm(false, false, C, C, C, ns_A, ns_A, ns_A2, stream, 1.0f, 0.0f);
                        llm_ns_poly_kernel<<<llm_grid((long)S * S), LLM_BLOCK_SIZE, 0, stream>>>(
                            ns_B, ns_A, ns_A2, (size_t)S * S, b_c, c_c);
                        // nxt = a*cur + cur @ B
                        LLM_CUDA_CHECK(cudaMemcpyAsync(nxt, cur, e.elems * sizeof(llm_t), cudaMemcpyDeviceToDevice, stream));
                        be->gemm(false, false, R, C, C, cur, ns_B, nxt, stream, 1.0f, a_c);
                    }
                    llm_t* tmp = cur; cur = nxt; nxt = tmp;
                }
                float aspect_scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
                llm_muon_apply_kernel<<<g, LLM_BLOCK_SIZE, 0, stream>>>(
                    e.weight, masters[i], cur, e.elems, muon_lr * aspect_scale, wdi, muon_lr);
            }
        }
        return gnorm;
    }

    void destroy() {
        state_alloc.free_all();
        muon_scratch_alloc.free_all();
        entries.clear();
        masters.clear();
        m_bufs.clear();
        v_bufs.clear();
    }
};
