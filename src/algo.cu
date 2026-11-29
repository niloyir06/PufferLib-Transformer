// PufferNet model API + architecture
// Writing custom nets in 4.0+ requires a fair bit of code because you are
// responsible for defining your own activation and gradient buffers.
// You usually only ever need a custom Encoder.
typedef void (*init_weights_fn)(void* weights, ulong* seed, cudaStream_t stream);
typedef void (*reg_params_fn)(void* weights, Allocator* alloc);
typedef void (*reg_train_fn)(void* weights, void* buf, Allocator* acts, Allocator* grads, int B_TT);
typedef void (*reg_rollout_fn)(void* weights, void* buf, Allocator* alloc, int B);
typedef void* (*create_weights_fn)(void* self);
typedef Prec (*forward_fn)(void* weights, void* activations, Prec input, cudaStream_t stream);
typedef void (*encoder_backward_fn)(void* weights, void* activations,
    Prec grad, cudaStream_t stream);
typedef Prec (*decoder_backward_fn)(void* weights, void* activations,
    Float grad_logits, Float grad_logstd, Float grad_value, cudaStream_t stream);
typedef Prec (*network_forward_fn)(void* weights, Prec x,
    Prec kv_cache, Int ep_start, int t, void* activations, cudaStream_t stream);
typedef Prec (*network_forward_train_fn)(void* weights, Prec x,
    Prec terminals, Prec init_kv, Int init_ep_start, void* activations, cudaStream_t stream);
typedef Prec (*network_backward_fn)(void* weights,
    Prec grad, void* activations, cudaStream_t stream);

struct Encoder {
    forward_fn forward;
    encoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int in_dim, out_dim;
    size_t activation_size;  // sizeof(EncoderActivations) or custom override
};

struct EncoderWeights {
    Prec weight;
    int in_dim, out_dim;
};

struct EncoderActivations {
    Prec out, saved_input, wgrad_scratch;
};

struct Decoder {
    forward_fn forward;
    decoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden_dim, output_dim;
    bool continuous;
    size_t activation_size;
};

struct DecoderWeights {
    Prec weight, logstd;
    int hidden_dim, output_dim;
    bool continuous;
};

struct DecoderActivations {
    Prec out, grad_out, saved_input, grad_input, wgrad_scratch, logstd_scratch;
};

struct Network {
    network_forward_fn forward;
    network_forward_train_fn forward_train;
    network_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden, num_layers, num_heads, num_kv_heads, ffn_dim, horizon;
    bool use_swiglu, kv_carry;
    size_t activation_size;
};

// Side-stream dW (mm_tn) overlaps dX (mm_nn) on main during linear bwd.
thread_local cudaEvent_t g_main_ready = NULL;
thread_local cudaStream_t g_dw_stream = NULL;
thread_local cudaEvent_t g_dw_done = NULL;

// Concurrent streams need separate scratch buffers.
struct CublasStream {
    cudaStream_t stream;
    cublasHandle_t handle;
    void* workspace;
};
constexpr int CUBLAS_MAX_STREAMS = 8;
thread_local CublasStream g_cublas_streams[CUBLAS_MAX_STREAMS];
thread_local int g_num_cublas_streams = 0;

// Initialize on the calling thread before capturing any GEMMs on this stream.
void cublas_init_stream(cudaStream_t stream) {
    assert(g_num_cublas_streams < CUBLAS_MAX_STREAMS);
    const size_t ws_bytes = 4 * 1024 * 1024;
    CublasStream* cs = &g_cublas_streams[g_num_cublas_streams++];
    cs->stream = stream;
    cublasCreate(&cs->handle);
    cudaMalloc(&cs->workspace, ws_bytes);
    // Set the stream first: cublasSetStream resets the workspace.
    cublasSetStream(cs->handle, stream);
    cublasSetWorkspace(cs->handle, cs->workspace, ws_bytes);
    cublasSetMathMode(cs->handle, CUBLAS_DEFAULT_MATH);
}

static cublasHandle_t cublas_handle(cudaStream_t stream) {
    int i = 0;
    while (i < g_num_cublas_streams && g_cublas_streams[i].stream != stream) i++;
    assert(i < g_num_cublas_streams);
    return g_cublas_streams[i].handle;
}

void cublas_init_handle() {
    // Evaluation creates another trainer on this thread with new streams.
    g_num_cublas_streams = 0;
    cublas_init_stream(0);
    cudaStreamCreateWithFlags(&g_dw_stream, cudaStreamNonBlocking);
    cublas_init_stream(g_dw_stream);
    cudaEventCreateWithFlags(&g_dw_done, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&g_main_ready, cudaEventDisableTiming);
}

// Dense row-major GEMM: C = alpha * op_a(A) @ op_b(B) + beta * C
static void cublasGemmExDense(cublasOperation_t op_a, cublasOperation_t op_b,
        int M, int N, int K, void* A, void* B, void* C,
        cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) {
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    cublasGemmEx(cublas_handle(stream), op_b, op_a, N, M, K, &alpha,
        B, CUBLAS_PRECISION, ldb, A, CUBLAS_PRECISION, lda, &beta,
        C, CUBLAS_PRECISION, N, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

// Row-major strided batched GEMM with explicit row-strides (ld = cols in memory).
static void cublasGemmStridedBatchedExStrided(cublasOperation_t op_a,
        cublasOperation_t op_b, int M, int N, int K,
        void* A, int lda, long long stride_a,
        void* B, int ldb, long long stride_b,
        void* C, int ldc, long long stride_c, int batch_count,
        cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) {
    cublasGemmStridedBatchedEx(cublas_handle(stream), op_b, op_a,
        N, M, K, &alpha,
        B, CUBLAS_PRECISION, ldb, stride_b,
        A, CUBLAS_PRECISION, lda, stride_a,
        &beta,
        C, CUBLAS_PRECISION, ldc, stride_c,
        batch_count, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

// Dense row-major strided batched GEMM: C[i] = alpha * op_a(A[i]) @ op_b(B[i]) + beta * C[i]
static void cublasGemmStridedBatchedExDense(cublasOperation_t op_a,
        cublasOperation_t op_b, int M, int N, int K,
        void* A, long long stride_a, void* B, long long stride_b,
        void* C, long long stride_c, int batch_count,
        cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) {
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    cublasGemmStridedBatchedExStrided(op_a, op_b, M, N, K,
        A, lda, stride_a, B, ldb, stride_b, C, N, stride_c,
        batch_count, stream, alpha, beta);
}

// out(...,N) = alpha * a(...,K) @ b(N,K)^T + beta * out: leading dims folded into M
void puf_mm(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-2];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_T, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(M,N) = alpha * a(...,M)^T @ b(...,N) + beta * out: leading dims folded into K
void puf_mm_tn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = a->shape[ndim(a->shape)-1];
    int K = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(...,N) = alpha * a(...,K) @ b(K,N) + beta * out: leading dims folded into M
void puf_mm_nn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// Queue dW (mm_tn) on side stream once inputs are ready on main. Per-layer
// wgrad buffers are disjoint so multiple dWs can queue; puf_dw_join before muon.
void puf_mm_tn_async_after(Prec* a, Prec* b, Prec* out, cudaStream_t main_stream) {
    cudaEventRecord(g_main_ready, main_stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    puf_mm_tn(a, b, out, g_dw_stream);
}

void puf_dw_join(cudaStream_t consumer) {
    cudaEventRecord(g_dw_done, g_dw_stream);
    cudaStreamWaitEvent(consumer, g_dw_done, 0);
}

// Weight init (needs cast, grid_size, numel/ndim from pufferl substrate).
__global__ void uniform_scale_kernel(float* data, float bound, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] * 2.0f * bound - bound;
    }
}

// Uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
void puf_kaiming_init(Prec* dst,
        float gain, ulong seed, cudaStream_t stream) {
    assert(ndim(dst->shape) == 2);
    long rows = dst->shape[0], cols = dst->shape[1];
    assert(rows > 0 && cols > 0);
    long n = rows * cols;
    float bound = gain / sqrtf((float)cols);
    float* buf;
    cudaMalloc(&buf, n * sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateUniform(gen, buf, n);
    curandDestroyGenerator(gen);
    uniform_scale_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(buf, bound, n);
    cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dst->data, buf, n);
    cudaFree(buf);
}

__device__ __forceinline__ float sigmoid(float x) {
    float z = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

__device__ __forceinline__ float lerp(float a, float b, float w) {
    float diff = b - a;
    return (fabsf(w) < 0.5f) ? a + w * diff : b - diff * (1.0f - w);
}

// Transformer kernels (Pre-RMSNorm, QK-Norm, RoPE, Causal+Episode MHA, ReLU² FFN)
constexpr float PUF_RMS_EPS = 1e-6f;
constexpr float PUF_ROPE_NEG_2LN_BASE = -18.420680743952367f; // -2 * ln(10000)
constexpr int PUF_MAX_PAIR_CHUNKS = 4; // 4 * 32 pairs = 256 head dim
constexpr int PUF_MAX_RMS_CHUNKS  = 8; // 8 * 32 pairs = 512 hidden dim in regs

static int warp_grid(int n_warps) {
    return (n_warps + 7) / 8;
}

static int pair_sub_width(int d) {
    int dp = d / 2;
    if (dp <= 4) return 4;
    if (dp <= 8) return 8;
    if (dp <= 16) return 16;
    return 32;
}

static int sub_grid(int n_items, int sub) {
    int items_per_block = BLOCK_SIZE / sub;
    return (n_items + items_per_block - 1) / items_per_block;
}

__device__ __forceinline__ float2 ld_pair(const precision_t* ptr, int p) {
#ifdef PRECISION_FLOAT
    return __ldg((const float2*)(ptr + 2 * p));
#else
    return __bfloat1622float2(__ldg((const __nv_bfloat162*)(ptr + 2 * p)));
#endif
}

__device__ __forceinline__ void st_pair(precision_t* ptr, int p, float x, float y) {
#ifdef PRECISION_FLOAT
    ((float2*)ptr)[p] = make_float2(x, y);
#else
    ((__nv_bfloat162*)ptr)[p] = __floats2bfloat162_rn(x, y);
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ float sub_reduce_sum(float v, int sub) {
    if (sub >= 32) v += __shfl_xor_sync(0xffffffff, v, 16);
    if (sub >= 16) v += __shfl_xor_sync(0xffffffff, v, 8);
    if (sub >= 8)  v += __shfl_xor_sync(0xffffffff, v, 4);
    if (sub >= 4)  v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

// Parameter-free RMSNorm (single-pass pair-vectorized, register-resident via CHUNKS).
template<int CHUNKS>
__global__ void rmsnorm_fwd_kernel(precision_t* __restrict__ out,
        precision_t* __restrict__ x_copy, float* __restrict__ inv_rms_out,
        const precision_t* __restrict__ x, int N_rows, int H, int sub) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < N_rows;
    int hp = H >> 1;

    const precision_t* xr = active ? (x + (long)row * H) : NULL;
    precision_t* orow = active ? (out + (long)row * H) : NULL;
    precision_t* xcr = (active && x_copy) ? (x_copy + (long)row * H) : NULL;

    float2 reg[CHUNKS > 0 ? CHUNKS : 1];
    float ss = 0.0f;
    if (active) {
        if constexpr (CHUNKS > 0) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < hp) {
                    float2 v = ld_pair(xr, p);
                    reg[c] = v;
                    if (xcr) st_pair(xcr, p, v.x, v.y);
                    ss += v.x * v.x + v.y * v.y;
                }
            }
        } else {
            for (int p = lane; p < hp; p += sub) {
                float2 v = ld_pair(xr, p);
                if (xcr) st_pair(xcr, p, v.x, v.y);
                ss += v.x * v.x + v.y * v.y;
            }
        }
    }
    float inv_rms = rsqrtf(sub_reduce_sum(ss, sub) / (float)H + PUF_RMS_EPS);
    if (active) {
        if (inv_rms_out && lane == 0) {
            inv_rms_out[row] = inv_rms;
        }
        if constexpr (CHUNKS > 0) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < hp) {
                    st_pair(orow, p, reg[c].x * inv_rms, reg[c].y * inv_rms);
                }
            }
        } else {
            for (int p = lane; p < hp; p += sub) {
                float2 v = ld_pair(xr, p);
                st_pair(orow, p, v.x * inv_rms, v.y * inv_rms);
            }
        }
    }
}

// Fused residual add + parameter-free RMSNorm (single-pass pair-vectorized).
template<int CHUNKS>
__global__ void add_rmsnorm_fwd_kernel(precision_t* __restrict__ sum_out,
        precision_t* __restrict__ norm_out, float* __restrict__ inv_rms_out,
        const precision_t* __restrict__ a, const precision_t* __restrict__ b,
        int N_rows, int H, int sub) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < N_rows;
    int hp = H >> 1;

    const precision_t* ar = active ? (a + (long)row * H) : NULL;
    const precision_t* br = active ? (b + (long)row * H) : NULL;
    precision_t* sr = active ? (sum_out + (long)row * H) : NULL;
    precision_t* nr = active ? (norm_out + (long)row * H) : NULL;

    float2 reg[CHUNKS > 0 ? CHUNKS : 1];
    float ss = 0.0f;
    if (active) {
        if constexpr (CHUNKS > 0) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < hp) {
                    float2 va = ld_pair(ar, p);
                    float2 vb = ld_pair(br, p);
                    float2 s = make_float2(va.x + vb.x, va.y + vb.y);
                    st_pair(sr, p, s.x, s.y);
                    reg[c] = s;
                    ss += s.x * s.x + s.y * s.y;
                }
            }
        } else {
            for (int p = lane; p < hp; p += sub) {
                float2 va = ld_pair(ar, p);
                float2 vb = ld_pair(br, p);
                float2 s = make_float2(va.x + vb.x, va.y + vb.y);
                st_pair(sr, p, s.x, s.y);
                ss += s.x * s.x + s.y * s.y;
            }
        }
    }
    float inv_rms = rsqrtf(sub_reduce_sum(ss, sub) / (float)H + PUF_RMS_EPS);
    if (active) {
        if (inv_rms_out && lane == 0) {
            inv_rms_out[row] = inv_rms;
        }
        if constexpr (CHUNKS > 0) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < hp) {
                    st_pair(nr, p, reg[c].x * inv_rms, reg[c].y * inv_rms);
                }
            }
        } else {
            for (int p = lane; p < hp; p += sub) {
                float2 s = ld_pair(sr, p);
                st_pair(nr, p, s.x * inv_rms, s.y * inv_rms);
            }
        }
    }
}

// RMSNorm backward + optional skip-connection gradient add (single-pass pair-vectorized).
template<int CHUNKS>
__global__ void rmsnorm_bwd_add_kernel(precision_t* __restrict__ dx_out,
        const precision_t* __restrict__ dy, const precision_t* __restrict__ x,
        const float* __restrict__ inv_rms, const precision_t* __restrict__ grad_res,
        int N_rows, int H, int sub) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < N_rows;
    int hp = H >> 1;

    const precision_t* dyr = active ? (dy + (long)row * H) : NULL;
    const precision_t* xr  = active ? (x + (long)row * H) : NULL;
    const precision_t* rr  = (active && grad_res) ? (grad_res + (long)row * H) : NULL;
    precision_t* dxr = active ? (dx_out + (long)row * H) : NULL;
    float r = active ? inv_rms[row] : 0.0f;

    float2 dy_reg[CHUNKS > 0 ? CHUNKS : 1];
    float2 x_reg[CHUNKS > 0 ? CHUNKS : 1];
    float dot = 0.0f;
    if (active) {
        if constexpr (CHUNKS > 0) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < hp) {
                    float2 gd = ld_pair(dyr, p);
                    float2 vx = ld_pair(xr, p);
                    dy_reg[c] = gd;
                    x_reg[c] = vx;
                    dot += gd.x * vx.x + gd.y * vx.y;
                }
            }
        } else {
            for (int p = lane; p < hp; p += sub) {
                float2 gd = ld_pair(dyr, p);
                float2 vx = ld_pair(xr, p);
                dot += gd.x * vx.x + gd.y * vx.y;
            }
        }
    }
    dot = sub_reduce_sum(dot, sub);
    if (active) {
        float c_coeff = (r * r / (float)H) * dot;
        if constexpr (CHUNKS > 0) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < hp) {
                    float dx0 = r * (dy_reg[c].x - c_coeff * x_reg[c].x);
                    float dx1 = r * (dy_reg[c].y - c_coeff * x_reg[c].y);
                    if (rr) {
                        float2 vr = ld_pair(rr, p);
                        dx0 += vr.x;
                        dx1 += vr.y;
                    }
                    st_pair(dxr, p, dx0, dx1);
                }
            }
        } else {
            for (int p = lane; p < hp; p += sub) {
                float2 gd = ld_pair(dyr, p);
                float2 vx = ld_pair(xr, p);
                float dx0 = r * (gd.x - c_coeff * vx.x);
                float dx1 = r * (gd.y - c_coeff * vx.y);
                if (rr) {
                    float2 vr = ld_pair(rr, p);
                    dx0 += vr.x;
                    dx1 += vr.y;
                }
                st_pair(dxr, p, dx0, dx1);
            }
        }
    }
}

static void launch_rmsnorm_fwd(precision_t* out, precision_t* x_copy, float* inv_rms_out,
        const precision_t* x, int N_rows, int H, cudaStream_t stream) {
    int sub = pair_sub_width(H);
    int chunks = ((H >> 1) + sub - 1) / sub;
    int g = sub_grid(N_rows, sub);
    if (chunks == 1) rmsnorm_fwd_kernel<1><<<g, BLOCK_SIZE, 0, stream>>>(out, x_copy, inv_rms_out, x, N_rows, H, sub);
    else if (chunks == 2) rmsnorm_fwd_kernel<2><<<g, BLOCK_SIZE, 0, stream>>>(out, x_copy, inv_rms_out, x, N_rows, H, sub);
    else if (chunks <= 4) rmsnorm_fwd_kernel<4><<<g, BLOCK_SIZE, 0, stream>>>(out, x_copy, inv_rms_out, x, N_rows, H, sub);
    else if (chunks <= 8) rmsnorm_fwd_kernel<8><<<g, BLOCK_SIZE, 0, stream>>>(out, x_copy, inv_rms_out, x, N_rows, H, sub);
    else rmsnorm_fwd_kernel<0><<<g, BLOCK_SIZE, 0, stream>>>(out, x_copy, inv_rms_out, x, N_rows, H, sub);
}

static void launch_add_rmsnorm_fwd(precision_t* sum_out, precision_t* norm_out, float* inv_rms_out,
        const precision_t* a, const precision_t* b, int N_rows, int H, cudaStream_t stream) {
    int sub = pair_sub_width(H);
    int chunks = ((H >> 1) + sub - 1) / sub;
    int g = sub_grid(N_rows, sub);
    if (chunks == 1) add_rmsnorm_fwd_kernel<1><<<g, BLOCK_SIZE, 0, stream>>>(sum_out, norm_out, inv_rms_out, a, b, N_rows, H, sub);
    else if (chunks == 2) add_rmsnorm_fwd_kernel<2><<<g, BLOCK_SIZE, 0, stream>>>(sum_out, norm_out, inv_rms_out, a, b, N_rows, H, sub);
    else if (chunks <= 4) add_rmsnorm_fwd_kernel<4><<<g, BLOCK_SIZE, 0, stream>>>(sum_out, norm_out, inv_rms_out, a, b, N_rows, H, sub);
    else if (chunks <= 8) add_rmsnorm_fwd_kernel<8><<<g, BLOCK_SIZE, 0, stream>>>(sum_out, norm_out, inv_rms_out, a, b, N_rows, H, sub);
    else add_rmsnorm_fwd_kernel<0><<<g, BLOCK_SIZE, 0, stream>>>(sum_out, norm_out, inv_rms_out, a, b, N_rows, H, sub);
}

static void launch_rmsnorm_bwd_add(precision_t* dx_out, const precision_t* dy, const precision_t* x,
        const float* inv_rms, const precision_t* grad_res, int N_rows, int H, cudaStream_t stream) {
    int sub = pair_sub_width(H);
    int chunks = ((H >> 1) + sub - 1) / sub;
    int g = sub_grid(N_rows, sub);
    if (chunks == 1) rmsnorm_bwd_add_kernel<1><<<g, BLOCK_SIZE, 0, stream>>>(dx_out, dy, x, inv_rms, grad_res, N_rows, H, sub);
    else if (chunks == 2) rmsnorm_bwd_add_kernel<2><<<g, BLOCK_SIZE, 0, stream>>>(dx_out, dy, x, inv_rms, grad_res, N_rows, H, sub);
    else if (chunks <= 4) rmsnorm_bwd_add_kernel<4><<<g, BLOCK_SIZE, 0, stream>>>(dx_out, dy, x, inv_rms, grad_res, N_rows, H, sub);
    else if (chunks <= 8) rmsnorm_bwd_add_kernel<8><<<g, BLOCK_SIZE, 0, stream>>>(dx_out, dy, x, inv_rms, grad_res, N_rows, H, sub);
    else rmsnorm_bwd_add_kernel<0><<<g, BLOCK_SIZE, 0, stream>>>(dx_out, dy, x, inv_rms, grad_res, N_rows, H, sub);
}

// Monotonic episode id per sequence row over [0..T_kv-1] where T_kv = T + kv_offset.
// When kv_offset > 0: prefix [0..kv_offset-1] has -1 if < init_ep_start else 0;
// current [kv_offset..T_kv-1] starts at 0 if continuing (init_ep_start < kv_offset && term[0]==0)
// else 1, and increments on every terminal[t] != 0 for t > 0. Always non-decreasing!
__global__ void ep_id_from_terminals_kernel(int* __restrict__ ep_id,
        const precision_t* __restrict__ terminals,
        const int* __restrict__ init_ep_start, int B, int T, int kv_offset) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) {
        return;
    }
    int T_kv = T + kv_offset;
    int* ep_seq = ep_id + (long)b * T_kv;
    const precision_t* term = terminals ? (terminals + (long)b * T) : NULL;
    int ep = 0;
    if (kv_offset > 0) {
        int pstart = init_ep_start ? init_ep_start[b] : kv_offset;
        for (int k = 0; k < kv_offset; k++) {
            ep_seq[k] = (k >= pstart) ? 0 : -1;
        }
        if (pstart >= kv_offset || (term != NULL && to_float(term[0]) != 0.0f)) {
            ep = 1;
        }
        ep_seq[kv_offset] = ep;
        for (int t = 1; t < T; t++) {
            if (term != NULL && to_float(term[t]) != 0.0f) {
                ep++;
            }
            ep_seq[kv_offset + t] = ep;
        }
    } else {
        for (int t = 0; t < T; t++) {
            if (t > 0 && term != NULL && to_float(term[t]) != 0.0f) {
                ep++;
            }
            ep_seq[t] = ep;
        }
    }
}

// Load cached KV prefix for layer l from init_kv (B, L, 2, nh, T, d) into
// K_dst/V_dst (B, nh, 2*T, d) slots [0..T-1].
__global__ void kv_load_prefix_kernel(
        precision_t* __restrict__ K_dst, precision_t* __restrict__ V_dst,
        const precision_t* __restrict__ init_kv,
        int B, int L, int l, int nh, int T, int d) {
    int dp = d >> 1;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * nh * T * dp;
    if (idx >= total) {
        return;
    }
    int p = (int)(idx % dp);
    long r = idx / dp;
    int k = (int)(r % T);
    r /= T;
    int h = (int)(r % nh);
    int b = (int)(r / nh);

    int T_kv = 2 * T;
    long dst_off = (((long)b * nh + h) * T_kv + k) * d;
    long src_k = (((((long)b * L + l) * 2 + 0) * nh + h) * T + k) * d;
    long src_v = (((((long)b * L + l) * 2 + 1) * nh + h) * T + k) * d;
    float2 kv = ld_pair(init_kv + src_k, p);
    float2 vv = ld_pair(init_kv + src_v, p);
    st_pair(K_dst + dst_off, p, kv.x, kv.y);
    st_pair(V_dst + dst_off, p, vv.x, vv.y);
}

// Rollover end-of-horizon KV cache: copy cur [T..2T-1] -> prev [0..T-1],
// rotating K by -T*theta_p so prev always holds exact RoPE positions [0..T-1].
__global__ void kv_rollover_kernel(precision_t* __restrict__ kv_cache,
        int L, int B, int nh, int T, int d) {
    int dp = d >> 1;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)L * B * nh * T * dp;
    if (idx >= total) {
        return;
    }
    int p = (int)(idx % dp);
    long r = idx / dp;
    int k = (int)(r % T);
    r /= T;
    int h = (int)(r % nh);
    r /= nh;
    int b = (int)(r % B);
    int l = (int)(r / B);

    int T_cap = 2 * T;
    long layer_stride = (long)B * nh * T_cap * d;
    precision_t* k_layer = kv_cache + ((long)l * 2) * layer_stride;
    precision_t* v_layer = k_layer + layer_stride;
    long bh_base = ((long)b * nh + h) * T_cap * d;

    float2 kv = ld_pair(k_layer + bh_base + (long)(T + k) * d, p);
    float ang = -(float)T * __expf((PUF_ROPE_NEG_2LN_BASE / (float)d) * (float)p);
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    st_pair(k_layer + bh_base + (long)k * d, p,
        kv.x * cs - kv.y * sn, kv.x * sn + kv.y * cs);

    float2 vv = ld_pair(v_layer + bh_base + (long)(T + k) * d, p);
    st_pair(v_layer + bh_base + (long)k * d, p, vv.x, vv.y);
}

// Snapshot prev KV [0..T-1] from policy kv_cache (L, 2, B, nh, 2*T, d)
// into agent-major rollout init_kv (B, L, 2, nh, T, d).
__global__ void kv_snapshot_to_rollout_kernel(
        precision_t* __restrict__ dst_init_kv,
        const precision_t* __restrict__ src_kv_cache,
        int L, int B, int nh, int T, int d) {
    int dp = d >> 1;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * L * 2 * nh * T * dp;
    if (idx >= total) {
        return;
    }
    int p = (int)(idx % dp);
    long r = idx / dp;
    int k = (int)(r % T);
    r /= T;
    int h = (int)(r % nh);
    r /= nh;
    int kv = (int)(r & 1);
    r >>= 1;
    int l = (int)(r % L);
    int b = (int)(r / L);

    int T_cap = 2 * T;
    long layer_stride = (long)B * nh * T_cap * d;
    long src_off = ((long)l * 2 + kv) * layer_stride + (((long)b * nh + h) * T_cap + k) * d;
    long dst_off = (((((long)b * L + l) * 2 + kv) * nh + h) * T + k) * d;
    float2 v = ld_pair(src_kv_cache + src_off, p);
    st_pair(dst_init_kv + dst_off, p, v.x, v.y);
}

// Split (B*T, H + 2*H_kv) -> Q (B, nh, T, d), K/V (B, nkv, T+kv_offset, d) at [kv_offset..kv_offset+T-1]
// with fused QK-Norm + adjacent-pair RoPE at position (kv_offset + t). Supports MHA/GQA/MQA.
template<int CHUNKS>
__global__ void qkv_prep_train_kernel(
        precision_t* __restrict__ Q, precision_t* __restrict__ K,
        precision_t* __restrict__ V, float* __restrict__ inv_rms_q,
        float* __restrict__ inv_rms_k, const precision_t* __restrict__ qkv,
        int B, int T, int nh, int nkv, int d, int sub, int kv_offset) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < B * T * nh;

    int H = nh * d;
    int H_kv = nkv * d;
    int qkv_dim = H + 2 * H_kv;
    int dp = d >> 1;
    int T_kv = T + kv_offset;
    int t = active ? (row % T) : 0;
    int bh = active ? (row / T) : 0;
    int h = bh % nh;
    int b = bh / nh;
    int bt = b * T + t;
    bool do_kv = active && (h < nkv);

    const precision_t* q_src = qkv + (long)bt * qkv_dim + h * d;
    const precision_t* k_src = qkv + (long)bt * qkv_dim + H + h * d;
    const precision_t* v_src = k_src + H_kv;
    precision_t* q_dst = Q + (((long)b * nh + h) * T + t) * d;
    precision_t* k_dst = K + (((long)b * nkv + h) * T_kv + kv_offset + t) * d;
    precision_t* v_dst = V + (((long)b * nkv + h) * T_kv + kv_offset + t) * d;
    long rms_q_idx = ((long)b * nh + h) * T + t;
    long rms_k_idx = ((long)b * nkv + h) * T + t;

    float2 qr[CHUNKS], kr[CHUNKS];
    float ss_q = 0.0f, ss_k = 0.0f;
    if (active) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; c++) {
            int p = c * sub + lane;
            if (p < dp) {
                float2 qv = ld_pair(q_src, p);
                qr[c] = qv;
                ss_q += qv.x * qv.x + qv.y * qv.y;
                if (do_kv) {
                    float2 kv = ld_pair(k_src, p);
                    kr[c] = kv;
                    ss_k += kv.x * kv.x + kv.y * kv.y;
                }
            }
        }
    }
    float rq = rsqrtf(sub_reduce_sum(ss_q, sub) / (float)d + PUF_RMS_EPS);
    float rk = rsqrtf(sub_reduce_sum(ss_k, sub) / (float)d + PUF_RMS_EPS);
    if (active && lane == 0) {
        inv_rms_q[rms_q_idx] = rq;
        if (do_kv) {
            inv_rms_k[rms_k_idx] = rk;
        }
    }

    if (active) {
        float inv_d = PUF_ROPE_NEG_2LN_BASE / (float)d;
        float pos = (float)(kv_offset + t);
        #pragma unroll
        for (int c = 0; c < CHUNKS; c++) {
            int p = c * sub + lane;
            if (p < dp) {
                float ang = pos * __expf(inv_d * (float)p);
                float sn, cs;
                __sincosf(ang, &sn, &cs);
                float q0 = qr[c].x * rq, q1 = qr[c].y * rq;
                st_pair(q_dst, p, q0 * cs - q1 * sn, q0 * sn + q1 * cs);
                if (do_kv) {
                    float k0 = kr[c].x * rk, k1 = kr[c].y * rk;
                    st_pair(k_dst, p, k0 * cs - k1 * sn, k0 * sn + k1 * cs);
                    float2 vv = ld_pair(v_src, p);
                    st_pair(v_dst, p, vv.x, vv.y);
                }
            }
        }
    }
}

// Fused RoPE-bwd + QK-Norm-bwd + repack dQ (B, nh, T, d), dK/dV (B, nkv, T, d) -> d_qkv (B*T, H + 2*H_kv).
template<int CHUNKS>
__global__ void qkv_prep_bwd_kernel(precision_t* __restrict__ d_qkv,
        const precision_t* __restrict__ dQ, const precision_t* __restrict__ dK,
        const precision_t* __restrict__ dV, const precision_t* __restrict__ qkv,
        const float* __restrict__ inv_rms_q, const float* __restrict__ inv_rms_k,
        int B, int T, int nh, int nkv, int d, int sub, int kv_offset) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < B * T * nh;

    int H = nh * d;
    int H_kv = nkv * d;
    int qkv_dim = H + 2 * H_kv;
    int dp = d >> 1;
    int t = active ? (row % T) : 0;
    int bh = active ? (row / T) : 0;
    int h = bh % nh;
    int b = bh / nh;
    int bt = b * T + t;
    bool do_kv = active && (h < nkv);

    const precision_t* q_src = qkv + (long)bt * qkv_dim + h * d;
    const precision_t* k_src = qkv + (long)bt * qkv_dim + H + h * d;
    precision_t* dq_dst = d_qkv + (long)bt * qkv_dim + h * d;
    precision_t* dk_dst = d_qkv + (long)bt * qkv_dim + H + h * d;
    precision_t* dv_dst = dk_dst + H_kv;
    const precision_t* dq_src = dQ + (((long)b * nh + h) * T + t) * d;
    const precision_t* dk_src = dK + (((long)b * nkv + h) * T + t) * d;
    const precision_t* dv_src = dV + (((long)b * nkv + h) * T + t) * d;
    long rms_q_idx = ((long)b * nh + h) * T + t;
    long rms_k_idx = ((long)b * nkv + h) * T + t;

    float rq = active ? inv_rms_q[rms_q_idx] : 0.0f;
    float rk = do_kv ? inv_rms_k[rms_k_idx] : 0.0f;
    float2 dqn[CHUNKS], dkn[CHUNKS], qr[CHUNKS], kr[CHUNKS];
    float dot_q = 0.0f, dot_k = 0.0f;
    float inv_d = PUF_ROPE_NEG_2LN_BASE / (float)d;
    float pos = (float)(kv_offset + t);
    if (active) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; c++) {
            int p = c * sub + lane;
            if (p < dp) {
                float2 dq = ld_pair(dq_src, p);
                float2 qv = ld_pair(q_src, p);
                float ang = pos * __expf(inv_d * (float)p);
                float sn, cs;
                __sincosf(ang, &sn, &cs);
                float2 gq = make_float2(dq.x * cs + dq.y * sn, -dq.x * sn + dq.y * cs);
                dqn[c] = gq;
                qr[c] = qv;
                dot_q += gq.x * qv.x + gq.y * qv.y;
                if (do_kv) {
                    float2 dk = ld_pair(dk_src, p);
                    float2 kv = ld_pair(k_src, p);
                    float2 gk = make_float2(dk.x * cs + dk.y * sn, -dk.x * sn + dk.y * cs);
                    dkn[c] = gk;
                    kr[c] = kv;
                    dot_k += gk.x * kv.x + gk.y * kv.y;
                }
            }
        }
    }
    dot_q = sub_reduce_sum(dot_q, sub);
    dot_k = sub_reduce_sum(dot_k, sub);
    float cq = (rq * rq / (float)d) * dot_q;
    float ck = (rk * rk / (float)d) * dot_k;
    if (active) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; c++) {
            int p = c * sub + lane;
            if (p < dp) {
                st_pair(dq_dst, p, rq * (dqn[c].x - cq * qr[c].x),
                    rq * (dqn[c].y - cq * qr[c].y));
                if (do_kv) {
                    st_pair(dk_dst, p, rk * (dkn[c].x - ck * kr[c].x),
                        rk * (dkn[c].y - ck * kr[c].y));
                    float2 dv = ld_pair(dv_src, p);
                    st_pair(dv_dst, p, dv.x, dv.y);
                }
            }
        }
    }
}

static void launch_qkv_prep_train(precision_t* Q, precision_t* K, precision_t* V,
        float* inv_rms_q, float* inv_rms_k, const precision_t* qkv,
        int B, int T, int nh, int nkv, int d, int kv_offset, cudaStream_t stream) {
    int sub = pair_sub_width(d);
    int chunks = ((d >> 1) + sub - 1) / sub;
    int g = sub_grid(B * T * nh, sub);
    if (chunks == 1) qkv_prep_train_kernel<1><<<g, BLOCK_SIZE, 0, stream>>>(Q, K, V, inv_rms_q, inv_rms_k, qkv, B, T, nh, nkv, d, sub, kv_offset);
    else if (chunks == 2) qkv_prep_train_kernel<2><<<g, BLOCK_SIZE, 0, stream>>>(Q, K, V, inv_rms_q, inv_rms_k, qkv, B, T, nh, nkv, d, sub, kv_offset);
    else qkv_prep_train_kernel<4><<<g, BLOCK_SIZE, 0, stream>>>(Q, K, V, inv_rms_q, inv_rms_k, qkv, B, T, nh, nkv, d, sub, kv_offset);
}

static void launch_qkv_prep_bwd(precision_t* d_qkv, const precision_t* dQ, const precision_t* dK,
        const precision_t* dV, const precision_t* qkv, const float* inv_rms_q, const float* inv_rms_k,
        int B, int T, int nh, int nkv, int d, int kv_offset, cudaStream_t stream) {
    int sub = pair_sub_width(d);
    int chunks = ((d >> 1) + sub - 1) / sub;
    int g = sub_grid(B * T * nh, sub);
    if (chunks == 1) qkv_prep_bwd_kernel<1><<<g, BLOCK_SIZE, 0, stream>>>(d_qkv, dQ, dK, dV, qkv, inv_rms_q, inv_rms_k, B, T, nh, nkv, d, sub, kv_offset);
    else if (chunks == 2) qkv_prep_bwd_kernel<2><<<g, BLOCK_SIZE, 0, stream>>>(d_qkv, dQ, dK, dV, qkv, inv_rms_q, inv_rms_k, B, T, nh, nkv, d, sub, kv_offset);
    else qkv_prep_bwd_kernel<4><<<g, BLOCK_SIZE, 0, stream>>>(d_qkv, dQ, dK, dV, qkv, inv_rms_q, inv_rms_k, B, T, nh, nkv, d, sub, kv_offset);
}

// Causal + episode-masked softmax over S (B, nh, T, T_kv) -> P (B, nh, T, T_kv).
__global__ void attn_softmax_fwd_kernel(precision_t* __restrict__ P,
        const precision_t* __restrict__ S, const int* __restrict__ ep_id,
        int B, int nh, int T, int kv_offset) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= B * nh * T) {
        return;
    }
    int T_kv = T + kv_offset;
    int q = row % T;
    int b = row / (nh * T);
    int q_lim = kv_offset + q;
    const int* ep = ep_id + (long)b * T_kv;
    int q_ep = ep[q_lim];
    const precision_t* sr = S + (long)row * T_kv;
    precision_t* pr = P + (long)row * T_kv;

    float m = -1e30f;
    for (int k = lane; k <= q_lim; k += 32) {
        if (ep[k] == q_ep) {
            m = fmaxf(m, to_float(sr[k]));
        }
    }
    m = warp_reduce_max(m);

    float sum = 0.0f;
    for (int k = lane; k <= q_lim; k += 32) {
        if (ep[k] == q_ep) {
            sum += __expf(to_float(sr[k]) - m);
        }
    }
    float inv_sum = 1.0f / warp_reduce_sum(sum);

    for (int k = lane; k < T_kv; k += 32) {
        if (k <= q_lim && ep[k] == q_ep) {
            pr[k] = from_float(__expf(to_float(sr[k]) - m) * inv_sum);
        } else {
            pr[k] = from_float(0.0f);
        }
    }
}

// Softmax backward (in-place or out-of-place): dS = scale * P * (dP - dot(P, dP)).
__global__ void attn_softmax_bwd_kernel(precision_t* __restrict__ dS,
        const precision_t* __restrict__ P, const precision_t* __restrict__ dP,
        const int* __restrict__ ep_id, int B, int nh, int T, int kv_offset, float scale) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= B * nh * T) {
        return;
    }
    int T_kv = T + kv_offset;
    int q = row % T;
    int b = row / (nh * T);
    int q_lim = kv_offset + q;
    const int* ep = ep_id + (long)b * T_kv;
    int q_ep = ep[q_lim];
    const precision_t* pr = P + (long)row * T_kv;
    const precision_t* dpr = dP + (long)row * T_kv;
    precision_t* dsr = dS + (long)row * T_kv;

    float dot = 0.0f;
    for (int k = lane; k <= q_lim; k += 32) {
        if (ep[k] == q_ep) {
            dot += to_float(pr[k]) * to_float(dpr[k]);
        }
    }
    dot = warp_reduce_sum(dot);

    for (int k = lane; k < T_kv; k += 32) {
        if (k <= q_lim && ep[k] == q_ep) {
            dsr[k] = from_float(scale * to_float(pr[k]) * (to_float(dpr[k]) - dot));
        } else {
            dsr[k] = from_float(0.0f);
        }
    }
}

// Transpose heads: (B, nh, T, d) -> (B*T, nh*d).
__global__ void heads_to_flat_kernel(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, int B, int nh, int T, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int H = nh * d;
    int total = B * T * H;
    if (idx >= total) {
        return;
    }
    int c = idx % H;
    int bt = idx / H;
    int t = bt % T;
    int b = bt / T;
    int h = c / d;
    int di = c % d;
    dst[idx] = src[(((long)b * nh + h) * T + t) * d + di];
}

// Transpose heads: (B*T, nh*d) -> (B, nh, T, d).
__global__ void flat_to_heads_kernel(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, int B, int nh, int T, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int H = nh * d;
    int total = B * T * H;
    if (idx >= total) {
        return;
    }
    int c = idx % H;
    int bt = idx / H;
    int t = bt % T;
    int b = bt / T;
    int h = c / d;
    int di = c % d;
    dst[(((long)b * nh + h) * T + t) * d + di] = src[idx];
}

// Shared-KV GQA/MQA rollout decode for d <= 64 (CHUNKS == 1), G query heads per KV head.
// Each sub-warp owns 1 (b, kvh), writes K/V once, and loads every cached K/V token ONCE
// for all G query heads in registers -> Gx DRAM bandwidth reduction!
constexpr float PUF_LOG2E = 1.4426950408889634f;

template<int G>
__global__ void __launch_bounds__(128) attn_rollout_decode_gqa_kernel(precision_t* __restrict__ out,
        precision_t* __restrict__ k_cache, precision_t* __restrict__ v_cache,
        const precision_t* __restrict__ qkv, const int* __restrict__ ep_start,
        int B, int nh, int nkv, int T_cap, int d, int pos, int sub) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < B * nkv;

    int H = nh * d;
    int H_kv = nkv * d;
    int qkv_dim = H + 2 * H_kv;
    int dp = d >> 1;
    int b = active ? (row / nkv) : 0;
    int kvh = active ? (row % nkv) : 0;
    int h_base = kvh * G;

    const precision_t* qkv_b = qkv + (long)b * qkv_dim;
    const precision_t* k_src = qkv_b + H + kvh * d;
    const precision_t* v_src = k_src + H_kv;
    precision_t* k_bh = k_cache + ((long)b * nkv + kvh) * T_cap * d;
    precision_t* v_bh = v_cache + ((long)b * nkv + kvh) * T_cap * d;

    float inv_d = PUF_ROPE_NEG_2LN_BASE / (float)d;
    float sn = 0.0f, cs = 1.0f;
    if (active && lane < dp) {
        float ang = (float)pos * __expf(inv_d * (float)lane);
        __sincosf(ang, &sn, &cs);
    }

    // QK-Norm + RoPE + store K/V once for this KV head
    float2 kv_in = (active && lane < dp) ? ld_pair(k_src, lane) : make_float2(0.0f, 0.0f);
    float ss_k = kv_in.x * kv_in.x + kv_in.y * kv_in.y;
    float rk = rsqrtf(sub_reduce_sum(ss_k, sub) / (float)d + PUF_RMS_EPS);
    if (active && lane < dp) {
        float k0 = kv_in.x * rk, k1 = kv_in.y * rk;
        st_pair(k_bh + (long)pos * d, lane, k0 * cs - k1 * sn, k0 * sn + k1 * cs);
        float2 vv = ld_pair(v_src, lane);
        st_pair(v_bh + (long)pos * d, lane, vv.x, vv.y);
    }

    // QK-Norm + RoPE all G query heads into registers
    float2 q_reg[G], acc[G];
    float m[G], l_sum[G];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        float2 qv = (active && lane < dp)
            ? ld_pair(qkv_b + (h_base + g) * d, lane) : make_float2(0.0f, 0.0f);
        float ss_q = qv.x * qv.x + qv.y * qv.y;
        float rq = rsqrtf(sub_reduce_sum(ss_q, sub) / (float)d + PUF_RMS_EPS);
        float q0 = qv.x * rq, q1 = qv.y * rq;
        float qr0 = q0 * cs - q1 * sn, qr1 = q0 * sn + q1 * cs;
        q_reg[g] = (active && lane < dp)
            ? make_float2(to_float(from_float(qr0)), to_float(from_float(qr1)))
            : make_float2(0.0f, 0.0f);
        acc[g] = make_float2(0.0f, 0.0f);
        m[g] = -1e30f;
        l_sum[g] = 0.0f;
    }
    __syncwarp();

    int start = active ? ep_start[b] : pos;
    int warp_start = start;
    warp_start = min(warp_start, __shfl_xor_sync(0xffffffff, warp_start, 16));
    warp_start = min(warp_start, __shfl_xor_sync(0xffffffff, warp_start, 8));
    warp_start = min(warp_start, __shfl_xor_sync(0xffffffff, warp_start, 4));
    float scale_log2 = rsqrtf((float)d) * PUF_LOG2E;

    int k = warp_start;
    for (; k + 3 <= pos; k += 4) {
        bool v0 = active && (k >= start);
        bool v1 = active && (k + 1 >= start);
        bool v2 = active && (k + 2 >= start);
        bool v3 = active && (k + 3 >= start);

        // Load 4 K vectors ONCE for all G query heads!
        float2 kv0 = make_float2(0.0f, 0.0f), kv1 = make_float2(0.0f, 0.0f);
        float2 kv2 = make_float2(0.0f, 0.0f), kv3 = make_float2(0.0f, 0.0f);
        if (v3 && lane < dp) {
            const precision_t* k0p = k_bh + (long)k * d;
            if (v0) kv0 = ld_pair(k0p, lane);
            if (v1) kv1 = ld_pair(k0p + d, lane);
            if (v2) kv2 = ld_pair(k0p + 2 * d, lane);
            kv3 = ld_pair(k0p + 3 * d, lane);
        }

        // Load 4 V vectors ONCE for all G query heads!
        float2 vv0 = make_float2(0.0f, 0.0f), vv1 = make_float2(0.0f, 0.0f);
        float2 vv2 = make_float2(0.0f, 0.0f), vv3 = make_float2(0.0f, 0.0f);
        if (v3 && lane < dp) {
            const precision_t* v0p = v_bh + (long)k * d;
            if (v0) vv0 = ld_pair(v0p, lane);
            if (v1) vv1 = ld_pair(v0p + d, lane);
            if (v2) vv2 = ld_pair(v0p + 2 * d, lane);
            vv3 = ld_pair(v0p + 3 * d, lane);
        }

        #pragma unroll
        for (int g = 0; g < G; g++) {
            float2 qv = q_reg[g];
            float d0 = v0 ? (qv.x * kv0.x + qv.y * kv0.y) : 0.0f;
            float d1 = v1 ? (qv.x * kv1.x + qv.y * kv1.y) : 0.0f;
            float d2 = v2 ? (qv.x * kv2.x + qv.y * kv2.y) : 0.0f;
            float d3 = v3 ? (qv.x * kv3.x + qv.y * kv3.y) : 0.0f;
            d0 = v0 ? sub_reduce_sum(d0, sub) * scale_log2 : -1e30f;
            d1 = v1 ? sub_reduce_sum(d1, sub) * scale_log2 : -1e30f;
            d2 = v2 ? sub_reduce_sum(d2, sub) * scale_log2 : -1e30f;
            d3 = v3 ? sub_reduce_sum(d3, sub) * scale_log2 : -1e30f;
            if (v3) {
                float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                float m_new = fmaxf(m[g], m_blk);
                float alpha = (m[g] <= -1e29f) ? 0.0f : exp2f(m[g] - m_new);
                float p0 = v0 ? exp2f(d0 - m_new) : 0.0f;
                float p1 = v1 ? exp2f(d1 - m_new) : 0.0f;
                float p2 = v2 ? exp2f(d2 - m_new) : 0.0f;
                float p3 = exp2f(d3 - m_new);
                l_sum[g] = l_sum[g] * alpha + p0 + p1 + p2 + p3;
                acc[g] = make_float2(
                    acc[g].x * alpha + p0 * vv0.x + p1 * vv1.x + p2 * vv2.x + p3 * vv3.x,
                    acc[g].y * alpha + p0 * vv0.y + p1 * vv1.y + p2 * vv2.y + p3 * vv3.y);
                m[g] = m_new;
            }
        }
    }
    for (; k <= pos; k++) {
        bool valid_k = active && (k >= start);
        float2 kv = (valid_k && lane < dp) ? ld_pair(k_bh + (long)k * d, lane) : make_float2(0.0f, 0.0f);
        float2 vv = (valid_k && lane < dp) ? ld_pair(v_bh + (long)k * d, lane) : make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float dot = valid_k ? (q_reg[g].x * kv.x + q_reg[g].y * kv.y) : 0.0f;
            dot = sub_reduce_sum(dot, sub) * scale_log2;
            if (valid_k) {
                float m_new = fmaxf(m[g], dot);
                float alpha = (m[g] <= -1e29f) ? 0.0f : exp2f(m[g] - m_new);
                float pv = exp2f(dot - m_new);
                l_sum[g] = l_sum[g] * alpha + pv;
                acc[g] = make_float2(acc[g].x * alpha + pv * vv.x, acc[g].y * alpha + pv * vv.y);
                m[g] = m_new;
            }
        }
    }

    if (active && lane < dp) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float inv_l = 1.0f / l_sum[g];
            precision_t* out_bh = out + (long)b * H + (h_base + g) * d;
            st_pair(out_bh, lane, acc[g].x * inv_l, acc[g].y * inv_l);
        }
    }
}

// General rollout decode (MHA group==1 or fallback for d > 64 / group > 8).
template<int CHUNKS>
__global__ void attn_rollout_decode_kernel(precision_t* __restrict__ out,
        precision_t* __restrict__ k_cache, precision_t* __restrict__ v_cache,
        const precision_t* __restrict__ qkv, const int* __restrict__ ep_start,
        int B, int nh, int nkv, int T_cap, int d, int pos, int sub) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < B * nkv;

    int H = nh * d;
    int H_kv = nkv * d;
    int qkv_dim = H + 2 * H_kv;
    int group = nh / nkv;
    int dp = d >> 1;
    int b = active ? (row / nkv) : 0;
    int kvh = active ? (row % nkv) : 0;

    const precision_t* qkv_b = qkv + (long)b * qkv_dim;
    const precision_t* k_src = qkv_b + H + kvh * d;
    const precision_t* v_src = k_src + H_kv;
    precision_t* k_bh = k_cache + ((long)b * nkv + kvh) * T_cap * d;
    precision_t* v_bh = v_cache + ((long)b * nkv + kvh) * T_cap * d;

    float2 kr[CHUNKS];
    float ss_k = 0.0f;
    if (active) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; c++) {
            int p = c * sub + lane;
            if (p < dp) {
                float2 kv = ld_pair(k_src, p);
                kr[c] = kv;
                ss_k += kv.x * kv.x + kv.y * kv.y;
            }
        }
    }
    float rk = rsqrtf(sub_reduce_sum(ss_k, sub) / (float)d + PUF_RMS_EPS);
    float inv_d = PUF_ROPE_NEG_2LN_BASE / (float)d;
    #pragma unroll
    for (int c = 0; c < CHUNKS; c++) {
        int p = c * sub + lane;
        if (active && p < dp) {
            float ang = (float)pos * __expf(inv_d * (float)p);
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            float k0 = kr[c].x * rk, k1 = kr[c].y * rk;
            st_pair(k_bh + (long)pos * d, p, k0 * cs - k1 * sn, k0 * sn + k1 * cs);
            float2 vv = ld_pair(v_src, p);
            st_pair(v_bh + (long)pos * d, p, vv.x, vv.y);
        }
    }
    __syncwarp();

    int start = active ? ep_start[b] : pos;
    int warp_start = start;
    warp_start = min(warp_start, __shfl_xor_sync(0xffffffff, warp_start, 16));
    warp_start = min(warp_start, __shfl_xor_sync(0xffffffff, warp_start, 8));
    warp_start = min(warp_start, __shfl_xor_sync(0xffffffff, warp_start, 4));
    float scale_log2 = rsqrtf((float)d) * PUF_LOG2E;

    for (int g = 0; g < group; g++) {
        int h = kvh * group + g;
        const precision_t* q_src = qkv_b + h * d;
        float2 qr[CHUNKS], q_reg[CHUNKS], acc[CHUNKS];
        float ss_q = 0.0f;
        if (active) {
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < dp) {
                    float2 qv = ld_pair(q_src, p);
                    qr[c] = qv;
                    ss_q += qv.x * qv.x + qv.y * qv.y;
                }
            }
        }
        float rq = rsqrtf(sub_reduce_sum(ss_q, sub) / (float)d + PUF_RMS_EPS);
        #pragma unroll
        for (int c = 0; c < CHUNKS; c++) {
            q_reg[c] = make_float2(0.0f, 0.0f);
            acc[c] = make_float2(0.0f, 0.0f);
            int p = c * sub + lane;
            if (active && p < dp) {
                float ang = (float)pos * __expf(inv_d * (float)p);
                float sn, cs;
                __sincosf(ang, &sn, &cs);
                float q0 = qr[c].x * rq, q1 = qr[c].y * rq;
                float qr0 = q0 * cs - q1 * sn, qr1 = q0 * sn + q1 * cs;
                q_reg[c] = make_float2(to_float(from_float(qr0)), to_float(from_float(qr1)));
            }
        }

        float m = -1e30f;
        float l_sum = 0.0f;
        int k = warp_start;
        for (; k + 3 <= pos; k += 4) {
            bool v0 = active && (k >= start);
            bool v1 = active && (k + 1 >= start);
            bool v2 = active && (k + 2 >= start);
            bool v3 = active && (k + 3 >= start);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (v3) {
                const precision_t* k0p = k_bh + (long)k * d;
                const precision_t* k1p = k0p + d;
                const precision_t* k2p = k1p + d;
                const precision_t* k3p = k2p + d;
                #pragma unroll
                for (int c = 0; c < CHUNKS; c++) {
                    int p = c * sub + lane;
                    if (p < dp) {
                        float2 qv = q_reg[c];
                        if (v0) { float2 kv = ld_pair(k0p, p); d0 += qv.x * kv.x + qv.y * kv.y; }
                        if (v1) { float2 kv = ld_pair(k1p, p); d1 += qv.x * kv.x + qv.y * kv.y; }
                        if (v2) { float2 kv = ld_pair(k2p, p); d2 += qv.x * kv.x + qv.y * kv.y; }
                        float2 kv3 = ld_pair(k3p, p); d3 += qv.x * kv3.x + qv.y * kv3.y;
                    }
                }
            }
            d0 = v0 ? sub_reduce_sum(d0, sub) * scale_log2 : -1e30f;
            d1 = v1 ? sub_reduce_sum(d1, sub) * scale_log2 : -1e30f;
            d2 = v2 ? sub_reduce_sum(d2, sub) * scale_log2 : -1e30f;
            d3 = v3 ? sub_reduce_sum(d3, sub) * scale_log2 : -1e30f;
            if (v3) {
                float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                float m_new = fmaxf(m, m_blk);
                float alpha = (m <= -1e29f) ? 0.0f : exp2f(m - m_new);
                float p0 = v0 ? exp2f(d0 - m_new) : 0.0f;
                float p1 = v1 ? exp2f(d1 - m_new) : 0.0f;
                float p2 = v2 ? exp2f(d2 - m_new) : 0.0f;
                float p3 = exp2f(d3 - m_new);
                l_sum = l_sum * alpha + p0 + p1 + p2 + p3;
                const precision_t* v0p = v_bh + (long)k * d;
                const precision_t* v1p = v0p + d;
                const precision_t* v2p = v1p + d;
                const precision_t* v3p = v2p + d;
                #pragma unroll
                for (int c = 0; c < CHUNKS; c++) {
                    int p = c * sub + lane;
                    if (p < dp) {
                        float ax = acc[c].x * alpha;
                        float ay = acc[c].y * alpha;
                        if (v0) { float2 vv = ld_pair(v0p, p); ax += p0 * vv.x; ay += p0 * vv.y; }
                        if (v1) { float2 vv = ld_pair(v1p, p); ax += p1 * vv.x; ay += p1 * vv.y; }
                        if (v2) { float2 vv = ld_pair(v2p, p); ax += p2 * vv.x; ay += p2 * vv.y; }
                        float2 vv3 = ld_pair(v3p, p);
                        acc[c] = make_float2(ax + p3 * vv3.x, ay + p3 * vv3.y);
                    }
                }
                m = m_new;
            }
        }
        for (; k <= pos; k++) {
            bool valid_k = active && k >= start;
            const precision_t* kk = k_bh + (long)k * d;
            const precision_t* vv = v_bh + (long)k * d;
            float dot = 0.0f;
            if (valid_k) {
                #pragma unroll
                for (int c = 0; c < CHUNKS; c++) {
                    int p = c * sub + lane;
                    if (p < dp) {
                        float2 kv = ld_pair(kk, p);
                        dot += q_reg[c].x * kv.x + q_reg[c].y * kv.y;
                    }
                }
            }
            dot = sub_reduce_sum(dot, sub) * scale_log2;
            if (valid_k) {
                float m_new = fmaxf(m, dot);
                float alpha = (m <= -1e29f) ? 0.0f : exp2f(m - m_new);
                float pv = exp2f(dot - m_new);
                l_sum = l_sum * alpha + pv;
                #pragma unroll
                for (int c = 0; c < CHUNKS; c++) {
                    int p = c * sub + lane;
                    if (p < dp) {
                        float2 vp = ld_pair(vv, p);
                        acc[c] = make_float2(acc[c].x * alpha + pv * vp.x,
                            acc[c].y * alpha + pv * vp.y);
                    }
                }
                m = m_new;
            }
        }

        if (active) {
            float inv_l = 1.0f / l_sum;
            precision_t* out_bh = out + (long)b * H + h * d;
            #pragma unroll
            for (int c = 0; c < CHUNKS; c++) {
                int p = c * sub + lane;
                if (p < dp) {
                    st_pair(out_bh, p, acc[c].x * inv_l, acc[c].y * inv_l);
                }
            }
        }
    }
}

static void launch_attn_rollout_decode(precision_t* out, precision_t* k_cache,
        precision_t* v_cache, const precision_t* qkv, const int* ep_start,
        int B, int nh, int nkv, int T_cap, int d, int pos, cudaStream_t stream) {
    int sub = pair_sub_width(d);
    int chunks = ((d >> 1) + sub - 1) / sub;
    int group = nh / nkv;
    int g = sub_grid(B * nkv, sub);
    int g128 = (B * nkv * sub + 127) / 128;
    if (chunks == 1 && group == 2) {
        attn_rollout_decode_gqa_kernel<2><<<g128, 128, 0, stream>>>(
            out, k_cache, v_cache, qkv, ep_start, B, nh, nkv, T_cap, d, pos, sub);
    } else if (chunks == 1 && group == 4) {
        attn_rollout_decode_gqa_kernel<4><<<g128, 128, 0, stream>>>(
            out, k_cache, v_cache, qkv, ep_start, B, nh, nkv, T_cap, d, pos, sub);
    } else if (chunks == 1 && group == 8) {
        attn_rollout_decode_gqa_kernel<8><<<g128, 128, 0, stream>>>(
            out, k_cache, v_cache, qkv, ep_start, B, nh, nkv, T_cap, d, pos, sub);
    } else if (chunks == 1) {
        attn_rollout_decode_kernel<1><<<g, BLOCK_SIZE, 0, stream>>>(
            out, k_cache, v_cache, qkv, ep_start, B, nh, nkv, T_cap, d, pos, sub);
    } else if (chunks == 2) {
        attn_rollout_decode_kernel<2><<<g, BLOCK_SIZE, 0, stream>>>(
            out, k_cache, v_cache, qkv, ep_start, B, nh, nkv, T_cap, d, pos, sub);
    } else {
        attn_rollout_decode_kernel<4><<<g, BLOCK_SIZE, 0, stream>>>(
            out, k_cache, v_cache, qkv, ep_start, B, nh, nkv, T_cap, d, pos, sub);
    }
}

// Vectorized 128-bit ReLU^2 forward (8x BF16 or 4x FP32 per thread).
__global__ void relu2_fwd_kernel(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, int n) {
#ifdef PRECISION_FLOAT
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx4 * 4;
    if (base + 3 < n) {
        float4 v = __ldg(((const float4*)src) + idx4);
        v.x = v.x > 0.0f ? v.x * v.x : 0.0f;
        v.y = v.y > 0.0f ? v.y * v.y : 0.0f;
        v.z = v.z > 0.0f ? v.z * v.z : 0.0f;
        v.w = v.w > 0.0f ? v.w * v.w : 0.0f;
        ((float4*)dst)[idx4] = v;
    } else {
        for (int i = base; i < n; i++) {
            float v = src[i];
            dst[i] = v > 0.0f ? v * v : 0.0f;
        }
    }
#else
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx8 * 8;
    if (base + 7 < n) {
        uint4 raw = __ldg(((const uint4*)src) + idx8);
        __nv_bfloat162* b2 = (__nv_bfloat162*)&raw;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 f = __bfloat1622float2(b2[k]);
            f.x = f.x > 0.0f ? f.x * f.x : 0.0f;
            f.y = f.y > 0.0f ? f.y * f.y : 0.0f;
            b2[k] = __floats2bfloat162_rn(f.x, f.y);
        }
        ((uint4*)dst)[idx8] = raw;
    } else {
        for (int i = base; i < n; i++) {
            float v = to_float(src[i]);
            dst[i] = from_float(v > 0.0f ? v * v : 0.0f);
        }
    }
#endif
}

__global__ void relu2_bwd_kernel(precision_t* __restrict__ dx,
        const precision_t* __restrict__ dy, const precision_t* __restrict__ pre,
        int n) {
#ifdef PRECISION_FLOAT
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx4 * 4;
    if (base + 3 < n) {
        float4 p = __ldg(((const float4*)pre) + idx4);
        float4 g = __ldg(((const float4*)dy) + idx4);
        float4 o;
        o.x = p.x > 0.0f ? 2.0f * p.x * g.x : 0.0f;
        o.y = p.y > 0.0f ? 2.0f * p.y * g.y : 0.0f;
        o.z = p.z > 0.0f ? 2.0f * p.z * g.z : 0.0f;
        o.w = p.w > 0.0f ? 2.0f * p.w * g.w : 0.0f;
        ((float4*)dx)[idx4] = o;
    } else {
        for (int i = base; i < n; i++) {
            float v = pre[i];
            dx[i] = v > 0.0f ? 2.0f * v * dy[i] : 0.0f;
        }
    }
#else
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx8 * 8;
    if (base + 7 < n) {
        uint4 rp = __ldg(((const uint4*)pre) + idx8);
        uint4 rg = __ldg(((const uint4*)dy) + idx8);
        __nv_bfloat162* bp = (__nv_bfloat162*)&rp;
        __nv_bfloat162* bg = (__nv_bfloat162*)&rg;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 fp = __bfloat1622float2(bp[k]);
            float2 fg = __bfloat1622float2(bg[k]);
            float o0 = fp.x > 0.0f ? 2.0f * fp.x * fg.x : 0.0f;
            float o1 = fp.y > 0.0f ? 2.0f * fp.y * fg.y : 0.0f;
            bp[k] = __floats2bfloat162_rn(o0, o1);
        }
        ((uint4*)dx)[idx8] = rp;
    } else {
        for (int i = base; i < n; i++) {
            float v = to_float(pre[i]);
            dx[i] = from_float(v > 0.0f ? 2.0f * v * to_float(dy[i]) : 0.0f);
        }
    }
#endif
}

static int relu2_grid(int n) {
#ifdef PRECISION_FLOAT
    return grid_size((n + 3) / 4);
#else
    return grid_size((n + 7) / 8);
#endif
}

// Pair-vectorized SwiGLU forward: pre (N, 2*F) = [gate | up] -> dst (N, F) = silu(gate) * up.
__global__ void swiglu_fwd_kernel(precision_t* __restrict__ dst,
        const precision_t* __restrict__ pre, int N_rows, int F) {
    int fp = F >> 1;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N_rows * fp;
    if (idx >= total) {
        return;
    }
    int p = (int)(idx % fp);
    int row = (int)(idx / fp);
    const precision_t* pr = pre + (long)row * 2 * F;
    float2 g = ld_pair(pr, p);
    float2 u = ld_pair(pr + F, p);
    float y0 = (g.x * sigmoid(g.x)) * u.x;
    float y1 = (g.y * sigmoid(g.y)) * u.y;
    st_pair(dst + (long)row * F, p, y0, y1);
}

// Pair-vectorized SwiGLU backward: dy (N, F), pre (N, 2*F) -> dpre (N, 2*F) = [dgate | dup].
__global__ void swiglu_bwd_kernel(precision_t* __restrict__ dpre,
        const precision_t* __restrict__ dy, const precision_t* __restrict__ pre,
        int N_rows, int F) {
    int fp = F >> 1;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N_rows * fp;
    if (idx >= total) {
        return;
    }
    int p = (int)(idx % fp);
    int row = (int)(idx / fp);
    const precision_t* pr = pre + (long)row * 2 * F;
    precision_t* dpr = dpre + (long)row * 2 * F;
    float2 g = ld_pair(pr, p);
    float2 u = ld_pair(pr + F, p);
    float2 d = ld_pair(dy + (long)row * F, p);
    float s0 = sigmoid(g.x);
    float s1 = sigmoid(g.y);
    float dg0 = d.x * u.x * s0 * (1.0f + g.x * (1.0f - s0));
    float dg1 = d.y * u.y * s1 * (1.0f + g.y * (1.0f - s1));
    float du0 = d.x * g.x * s0;
    float du1 = d.y * g.y * s1;
    st_pair(dpr, p, dg0, dg1);
    st_pair(dpr + F, p, du0, du1);
}

#if !defined(PRECISION_FLOAT)
// Fused Ampere BF16 Tensor Core FlashAttention-2 (d <= 64):
// - Forward: single kernel computes O_flat (B*T, H) + LSE (B, nh, T); zero T*T memory.
// - Backward: deterministic 2-pass (dKV + dQ) with zero atomics & zero T*T memory.
constexpr int FA_WARPS = 4;

__device__ __forceinline__ unsigned fa_pack_f2(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ unsigned fa_pack_b2(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 p = __halves2bfloat162(a, b);
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ void fa_mma16x8(
        float& d0, float& d1, float& d2, float& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fa_frags_to_A(
        unsigned a[4], const float c0[4], const float c1[4]) {
    a[0] = fa_pack_f2(c0[0], c0[1]);
    a[1] = fa_pack_f2(c0[2], c0[3]);
    a[2] = fa_pack_f2(c1[0], c1[1]);
    a[3] = fa_pack_f2(c1[2], c1[3]);
}

__device__ __forceinline__ unsigned fa_ld_b2_safe(
        const __nv_bfloat16* base, long row_stride, int row, int col, int R, int C) {
    if (row >= R || col >= C) {
        return 0u;
    }
    return *(const unsigned*)(base + (long)row * row_stride + col);
}

__device__ __forceinline__ void fa_st_f2_safe(
        __nv_bfloat16* base, long row_stride, int row, int col, int R, int C,
        float x, float y) {
    if (row < R && col < C) {
        *(unsigned*)(base + (long)row * row_stride + col) = fa_pack_f2(x, y);
    }
}

// Compute D[b, h, t] = sum_d O_flat[b, t, h, d] * dO_flat[b, t, h, d].
__global__ void flash_bwd_pre_D_kernel(float* __restrict__ D_out,
        const precision_t* __restrict__ o_flat,
        const precision_t* __restrict__ do_flat,
        int B, int T, int nh, int d, int sub) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / sub;
    int lane = tid & (sub - 1);
    bool active = row < B * T * nh;
    int H = nh * d;
    int dp = d >> 1;
    int h = active ? (row % nh) : 0;
    int bt = active ? (row / nh) : 0;
    int t = bt % T;
    int b = bt / T;

    const precision_t* op = o_flat + (long)bt * H + h * d;
    const precision_t* dop = do_flat + (long)bt * H + h * d;
    float s = 0.0f;
    if (active) {
        for (int p = lane; p < dp; p += sub) {
            float2 ov = ld_pair(op, p);
            float2 dv = ld_pair(dop, p);
            s += ov.x * dv.x + ov.y * dv.y;
        }
    }
    s = sub_reduce_sum(s, sub);
    if (active && lane == 0) {
        D_out[((long)b * nh + h) * T + t] = s;
    }
}

template <int D_PAD, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) flash_attn_fwd_kernel(
        __nv_bfloat16* __restrict__ o_flat,
        float* __restrict__ lse_out,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const int* __restrict__ ep_id,
        int B, int nh, int nkv, int T, int kv_offset, int d, float scale) {
    constexpr int NK = (D_PAD + 15) / 16;
    constexpr int NCOLS = D_PAD / 8;
    constexpr int S_LD = D_PAD + 8;
    float scale_log2 = scale * PUF_LOG2E;

    __shared__ __nv_bfloat16 s_K[16 * S_LD];
    __shared__ __nv_bfloat16 s_V[16 * S_LD];
    __shared__ int s_ep_k[16];

    int T_kv = T + kv_offset;
    int n_q_tiles = (T + 15) >> 4;
    int n_kv_tiles = (T_kv + 15) >> 4;
    int n_qgroups = (n_q_tiles + WARPS - 1) / WARPS;
    int qg = blockIdx.x % n_qgroups;
    int bh = blockIdx.x / n_qgroups;
    int b = bh / nh;
    int h = bh % nh;
    int group = nh / nkv;
    int bkv = b * nkv + (h / group);
    int H = nh * d;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int q_tile = qg * WARPS + warp;
    int q_start = q_tile * 16;
    bool q_active = q_tile < n_q_tiles;

    const __nv_bfloat16* Q_bh = Q + (long)bh * T * d;
    const __nv_bfloat16* K_bh = K + (long)bkv * T_kv * d;
    const __nv_bfloat16* V_bh = V + (long)bkv * T_kv * d;
    const int* ep_k_seq = ep_id + (long)b * T_kv;
    const int* ep_q_seq = ep_k_seq + kv_offset;

    // Load Q tile into registers once.
    unsigned q_frags[NK][4];
    #pragma unroll
    for (int ks = 0; ks < NK; ks++) {
        int ko = ks * 16;
        q_frags[ks][0] = fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0, T, d);
        q_frags[ks][1] = fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0, T, d);
        q_frags[ks][2] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0 + 8, T, d);
        q_frags[ks][3] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0 + 8, T, d);
    }

    int q0 = q_start + r0;
    int q8 = q_start + r8;
    int q0_lim = q0 + kv_offset;
    int q8_lim = q8 + kv_offset;
    int ep_q0 = (q0 < T) ? ep_q_seq[q0] : -3;
    int ep_q8 = (q8 < T) ? ep_q_seq[q8] : -3;
    int ep_q_min = q_active ? ep_q_seq[q_start] : 0;
    int ep_q_max = q_active ? ep_q_seq[min(q_start + 15, T - 1)] : -3;
    int q_end_lim = min(q_start + 15, T - 1) + kv_offset;

    float o_acc[NCOLS][4];
    #pragma unroll
    for (int nc = 0; nc < NCOLS; nc++) {
        o_acc[nc][0] = 0.0f; o_acc[nc][1] = 0.0f;
        o_acc[nc][2] = 0.0f; o_acc[nc][3] = 0.0f;
    }
    float m0 = -1e30f, m8 = -1e30f;
    float l0 = 0.0f, l8 = 0.0f;

    int blk_q_max = min(T - 1, (qg * WARPS + WARPS) * 16 - 1);
    int max_kv_tile = min(n_kv_tiles - 1, (blk_q_max + kv_offset) >> 4);
    int blk_ep_q_min = ep_q_seq[min(qg * WARPS * 16, T - 1)];

    for (int j = 0; j <= max_kv_tile; j++) {
        int k_start = j * 16;
        int ep_k_max = ep_k_seq[min(k_start + 15, T_kv - 1)];
        if (ep_k_max < blk_ep_q_min) {
            continue;
        }
        int ep_k_min = ep_k_seq[k_start];

        // Cooperative load K_j, V_j (16 x D_PAD) + ep_k into smem.
        constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2);
        #pragma unroll
        for (int idx = tid; idx < PAIRS_PER_TILE; idx += WARPS * 32) {
            int kr = idx / (D_PAD / 2);
            int kc = (idx % (D_PAD / 2)) * 2;
            *(unsigned*)&s_K[kr * S_LD + kc] = fa_ld_b2_safe(K_bh, d, k_start + kr, kc, T_kv, d);
            *(unsigned*)&s_V[kr * S_LD + kc] = fa_ld_b2_safe(V_bh, d, k_start + kr, kc, T_kv, d);
        }
        if (tid < 16) {
            s_ep_k[tid] = (k_start + tid < T_kv) ? ep_k_seq[k_start + tid] : -2;
        }
        __syncthreads();

        if (q_active && k_start <= q_end_lim && ep_k_max >= ep_q_min && ep_k_min <= ep_q_max) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < NK; ks++) {
                int ko = ks * 16;
                unsigned b0_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0];
                unsigned b1_0 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_K[r0 * S_LD + ko + c0 + 8];
                fa_mma16x8(s0[0], s0[1], s0[2], s0[3],
                    q_frags[ks][0], q_frags[ks][1], q_frags[ks][2], q_frags[ks][3],
                    b0_0, b1_0);
                unsigned b0_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0];
                unsigned b1_1 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_K[r8 * S_LD + ko + c0 + 8];
                fa_mma16x8(s1[0], s1[1], s1[2], s1[3],
                    q_frags[ks][0], q_frags[ks][1], q_frags[ks][2], q_frags[ks][3],
                    b0_1, b1_1);
            }

            int kc0 = k_start + c0, kc1 = kc0 + 1, kc8 = kc0 + 8, kc9 = kc0 + 9;
            int ek0 = s_ep_k[c0], ek1 = s_ep_k[c0 + 1];
            int ek8 = s_ep_k[c0 + 8], ek9 = s_ep_k[c0 + 9];

            bool ok00 = (kc0 <= q0_lim) && (ek0 == ep_q0);
            bool ok01 = (kc1 <= q0_lim) && (ek1 == ep_q0);
            bool ok10 = (kc8 <= q0_lim) && (ek8 == ep_q0);
            bool ok11 = (kc9 <= q0_lim) && (ek9 == ep_q0);
            bool ok02 = (kc0 <= q8_lim) && (ek0 == ep_q8);
            bool ok03 = (kc1 <= q8_lim) && (ek1 == ep_q8);
            bool ok12 = (kc8 <= q8_lim) && (ek8 == ep_q8);
            bool ok13 = (kc9 <= q8_lim) && (ek9 == ep_q8);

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
            fa_frags_to_A(pA, s0, s1);
            #pragma unroll
            for (int nc = 0; nc < NCOLS; nc++) {
                o_acc[nc][0] *= a0; o_acc[nc][1] *= a0;
                o_acc[nc][2] *= a8; o_acc[nc][3] *= a8;
                int ncol = nc * 8 + r0;
                unsigned vb0 = fa_pack_b2(s_V[c0 * S_LD + ncol], s_V[(c0 + 1) * S_LD + ncol]);
                unsigned vb1 = fa_pack_b2(s_V[(c0 + 8) * S_LD + ncol], s_V[(c0 + 9) * S_LD + ncol]);
                fa_mma16x8(o_acc[nc][0], o_acc[nc][1], o_acc[nc][2], o_acc[nc][3],
                    pA[0], pA[1], pA[2], pA[3], vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (q_active) {
        float inv0 = 1.0f / l0;
        float inv8 = 1.0f / l8;
        __nv_bfloat16* O_bh = o_flat + (long)b * T * H + h * d;
        #pragma unroll
        for (int nc = 0; nc < NCOLS; nc++) {
            int col = nc * 8 + c0;
            fa_st_f2_safe(O_bh, H, q0, col, T, d, o_acc[nc][0] * inv0, o_acc[nc][1] * inv0);
            fa_st_f2_safe(O_bh, H, q8, col, T, d, o_acc[nc][2] * inv8, o_acc[nc][3] * inv8);
        }
        if ((lane & 3) == 0) {
            if (q0 < T) lse_out[(long)bh * T + q0] = m0 + log2f(l0);
            if (q8 < T) lse_out[(long)bh * T + q8] = m8 + log2f(l8);
        }
    }
}

// Deterministic FlashAttention-2 backward pass 1: computes dK_cur, dV_cur (zero atomics).
// Supports GQA/MQA: loads K, V once per KV head and accumulates across all group Q heads!
template <int D_PAD, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) flash_attn_bwd_dkv_kernel(
        __nv_bfloat16* __restrict__ dK,
        __nv_bfloat16* __restrict__ dV,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const __nv_bfloat16* __restrict__ do_flat,
        const float* __restrict__ lse,
        const float* __restrict__ D_in,
        const int* __restrict__ ep_id,
        int B, int nh, int nkv, int T, int kv_offset, int d, float scale) {
    constexpr int NK = (D_PAD + 15) / 16;
    constexpr int NCOLS = D_PAD / 8;
    constexpr int S_LD = D_PAD + 8;
    float scale_log2 = scale * PUF_LOG2E;

    __shared__ __nv_bfloat16 s_Q[16 * S_LD];
    __shared__ __nv_bfloat16 s_dO[16 * S_LD];
    __shared__ float s_lse[16];
    __shared__ float s_D[16];
    __shared__ int s_ep_q[16];

    int T_kv = T + kv_offset;
    int n_tiles = (T + 15) >> 4;
    int n_kgroups = (n_tiles + WARPS - 1) / WARPS;
    int kg = blockIdx.x % n_kgroups;
    int bkv = blockIdx.x / n_kgroups;
    int b = bkv / nkv;
    int kvh = bkv % nkv;
    int group = nh / nkv;
    int H = nh * d;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int kv_tile = kg * WARPS + warp;
    int k_start = kv_tile * 16;
    bool k_active = kv_tile < n_tiles;

    const __nv_bfloat16* K_bh = K + ((long)bkv * T_kv + kv_offset) * d;
    const __nv_bfloat16* V_bh = V + ((long)bkv * T_kv + kv_offset) * d;
    const int* ep_seq = ep_id + (long)b * T_kv + kv_offset;

    unsigned k_frags[NK][4], v_frags[NK][4];
    #pragma unroll
    for (int ks = 0; ks < NK; ks++) {
        int ko = ks * 16;
        k_frags[ks][0] = fa_ld_b2_safe(K_bh, d, k_start + r0, ko + c0, T, d);
        k_frags[ks][1] = fa_ld_b2_safe(K_bh, d, k_start + r8, ko + c0, T, d);
        k_frags[ks][2] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(K_bh, d, k_start + r0, ko + c0 + 8, T, d);
        k_frags[ks][3] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(K_bh, d, k_start + r8, ko + c0 + 8, T, d);
        v_frags[ks][0] = fa_ld_b2_safe(V_bh, d, k_start + r0, ko + c0, T, d);
        v_frags[ks][1] = fa_ld_b2_safe(V_bh, d, k_start + r8, ko + c0, T, d);
        v_frags[ks][2] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(V_bh, d, k_start + r0, ko + c0 + 8, T, d);
        v_frags[ks][3] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(V_bh, d, k_start + r8, ko + c0 + 8, T, d);
    }

    int k0 = k_start + r0;
    int k8 = k_start + r8;
    int ep_k0 = (k0 < T) ? ep_seq[k0] : -2;
    int ep_k8 = (k8 < T) ? ep_seq[k8] : -2;
    int ep_k_min = k_active ? ep_seq[k_start] : 0;
    int ep_k_max = k_active ? ep_seq[min(k_start + 15, T - 1)] : -3;
    int blk_ep_k_max = ep_seq[min((kg * WARPS + WARPS) * 16 - 1, T - 1)];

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
        const __nv_bfloat16* dO_bh = do_flat + (long)b * T * H + h * d;
        const float* lse_bh = lse + (long)bh * T;
        const float* D_bh = D_in + (long)bh * T;

        for (int i = kg * WARPS; i < n_tiles; i++) {
            int q_start = i * 16;
            int ep_q_min = ep_seq[q_start];
            if (ep_q_min > blk_ep_k_max) {
                break;
            }
            int ep_q_max = ep_seq[min(q_start + 15, T - 1)];

            constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2);
            #pragma unroll
            for (int idx = tid; idx < PAIRS_PER_TILE; idx += WARPS * 32) {
                int qr = idx / (D_PAD / 2);
                int qc = (idx % (D_PAD / 2)) * 2;
                *(unsigned*)&s_Q[qr * S_LD + qc] = fa_ld_b2_safe(Q_bh, d, q_start + qr, qc, T, d);
                *(unsigned*)&s_dO[qr * S_LD + qc] = fa_ld_b2_safe(dO_bh, H, q_start + qr, qc, T, d);
            }
            if (tid < 16) {
                int qi = q_start + tid;
                s_lse[tid] = (qi < T) ? lse_bh[qi] : 0.0f;
                s_D[tid] = (qi < T) ? D_bh[qi] : 0.0f;
                s_ep_q[tid] = (qi < T) ? ep_seq[qi] : -3;
            }
            __syncthreads();

            if (k_active && i >= kv_tile && ep_q_min <= ep_k_max && ep_k_min <= ep_q_max) {
                float st0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float st1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dpt0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dpt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ks = 0; ks < NK; ks++) {
                    int ko = ks * 16;
                    unsigned qb0_0 = *(const unsigned*)&s_Q[r0 * S_LD + ko + c0];
                    unsigned qb1_0 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_Q[r0 * S_LD + ko + c0 + 8];
                    unsigned qb0_1 = *(const unsigned*)&s_Q[r8 * S_LD + ko + c0];
                    unsigned qb1_1 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_Q[r8 * S_LD + ko + c0 + 8];
                    fa_mma16x8(st0[0], st0[1], st0[2], st0[3],
                        k_frags[ks][0], k_frags[ks][1], k_frags[ks][2], k_frags[ks][3],
                        qb0_0, qb1_0);
                    fa_mma16x8(st1[0], st1[1], st1[2], st1[3],
                        k_frags[ks][0], k_frags[ks][1], k_frags[ks][2], k_frags[ks][3],
                        qb0_1, qb1_1);

                    unsigned ob0_0 = *(const unsigned*)&s_dO[r0 * S_LD + ko + c0];
                    unsigned ob1_0 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_dO[r0 * S_LD + ko + c0 + 8];
                    unsigned ob0_1 = *(const unsigned*)&s_dO[r8 * S_LD + ko + c0];
                    unsigned ob1_1 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_dO[r8 * S_LD + ko + c0 + 8];
                    fa_mma16x8(dpt0[0], dpt0[1], dpt0[2], dpt0[3],
                        v_frags[ks][0], v_frags[ks][1], v_frags[ks][2], v_frags[ks][3],
                        ob0_0, ob1_0);
                    fa_mma16x8(dpt1[0], dpt1[1], dpt1[2], dpt1[3],
                        v_frags[ks][0], v_frags[ks][1], v_frags[ks][2], v_frags[ks][3],
                        ob0_1, ob1_1);
                }

                int qc0 = q_start + c0, qc1 = qc0 + 1, qc8 = qc0 + 8, qc9 = qc0 + 9;
                int eq0 = s_ep_q[c0], eq1 = s_ep_q[c0 + 1];
                int eq8 = s_ep_q[c0 + 8], eq9 = s_ep_q[c0 + 9];
                float lc0 = s_lse[c0], lc1 = s_lse[c0 + 1];
                float lc8 = s_lse[c0 + 8], lc9 = s_lse[c0 + 9];
                float dc0 = s_D[c0], dc1 = s_D[c0 + 1];
                float dc8 = s_D[c0 + 8], dc9 = s_D[c0 + 9];

                float pt0[4], pt1[4], dst0[4], dst1[4];
                bool ok00 = (k0 <= qc0) && (ep_k0 == eq0);
                bool ok01 = (k0 <= qc1) && (ep_k0 == eq1);
                bool ok10 = (k0 <= qc8) && (ep_k0 == eq8);
                bool ok11 = (k0 <= qc9) && (ep_k0 == eq9);
                bool ok02 = (k8 <= qc0) && (ep_k8 == eq0);
                bool ok03 = (k8 <= qc1) && (ep_k8 == eq1);
                bool ok12 = (k8 <= qc8) && (ep_k8 == eq8);
                bool ok13 = (k8 <= qc9) && (ep_k8 == eq9);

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
                fa_frags_to_A(ptA, pt0, pt1);
                fa_frags_to_A(dstA, dst0, dst1);
                #pragma unroll
                for (int nc = 0; nc < NCOLS; nc++) {
                    int ncol = nc * 8 + r0;
                    unsigned dob0 = fa_pack_b2(s_dO[c0 * S_LD + ncol], s_dO[(c0 + 1) * S_LD + ncol]);
                    unsigned dob1 = fa_pack_b2(s_dO[(c0 + 8) * S_LD + ncol], s_dO[(c0 + 9) * S_LD + ncol]);
                    fa_mma16x8(dv_acc[nc][0], dv_acc[nc][1], dv_acc[nc][2], dv_acc[nc][3],
                        ptA[0], ptA[1], ptA[2], ptA[3], dob0, dob1);

                    unsigned qb0 = fa_pack_b2(s_Q[c0 * S_LD + ncol], s_Q[(c0 + 1) * S_LD + ncol]);
                    unsigned qb1 = fa_pack_b2(s_Q[(c0 + 8) * S_LD + ncol], s_Q[(c0 + 9) * S_LD + ncol]);
                    fa_mma16x8(dk_acc[nc][0], dk_acc[nc][1], dk_acc[nc][2], dk_acc[nc][3],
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
            fa_st_f2_safe(dK_bh, d, k0, col, T, d, dk_acc[nc][0], dk_acc[nc][1]);
            fa_st_f2_safe(dK_bh, d, k8, col, T, d, dk_acc[nc][2], dk_acc[nc][3]);
            fa_st_f2_safe(dV_bh, d, k0, col, T, d, dv_acc[nc][0], dv_acc[nc][1]);
            fa_st_f2_safe(dV_bh, d, k8, col, T, d, dv_acc[nc][2], dv_acc[nc][3]);
        }
    }
}

// Deterministic FlashAttention-2 backward pass 2: computes dQ over full [0..T_kv-1] (zero atomics).
template <int D_PAD, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) flash_attn_bwd_dq_kernel(
        __nv_bfloat16* __restrict__ dQ,
        const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const __nv_bfloat16* __restrict__ do_flat,
        const float* __restrict__ lse,
        const float* __restrict__ D_in,
        const int* __restrict__ ep_id,
        int B, int nh, int nkv, int T, int kv_offset, int d, float scale) {
    constexpr int NK = (D_PAD + 15) / 16;
    constexpr int NCOLS = D_PAD / 8;
    constexpr int S_LD = D_PAD + 8;
    float scale_log2 = scale * PUF_LOG2E;

    __shared__ __nv_bfloat16 s_K[16 * S_LD];
    __shared__ __nv_bfloat16 s_V[16 * S_LD];
    __shared__ int s_ep_k[16];

    int T_kv = T + kv_offset;
    int n_q_tiles = (T + 15) >> 4;
    int n_kv_tiles = (T_kv + 15) >> 4;
    int n_qgroups = (n_q_tiles + WARPS - 1) / WARPS;
    int qg = blockIdx.x % n_qgroups;
    int bh = blockIdx.x / n_qgroups;
    int b = bh / nh;
    int h = bh % nh;
    int group = nh / nkv;
    int bkv = b * nkv + (h / group);
    int H = nh * d;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = lane >> 2;
    int r8 = r0 + 8;
    int c0 = (lane & 3) << 1;

    int q_tile = qg * WARPS + warp;
    int q_start = q_tile * 16;
    bool q_active = q_tile < n_q_tiles;

    const __nv_bfloat16* Q_bh = Q + (long)bh * T * d;
    const __nv_bfloat16* K_bh = K + (long)bkv * T_kv * d;
    const __nv_bfloat16* V_bh = V + (long)bkv * T_kv * d;
    const __nv_bfloat16* dO_bh = do_flat + (long)b * T * H + h * d;
    const float* lse_bh = lse + (long)bh * T;
    const float* D_bh = D_in + (long)bh * T;
    const int* ep_k_seq = ep_id + (long)b * T_kv;
    const int* ep_q_seq = ep_k_seq + kv_offset;

    unsigned q_frags[NK][4], do_frags[NK][4];
    #pragma unroll
    for (int ks = 0; ks < NK; ks++) {
        int ko = ks * 16;
        q_frags[ks][0] = fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0, T, d);
        q_frags[ks][1] = fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0, T, d);
        q_frags[ks][2] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(Q_bh, d, q_start + r0, ko + c0 + 8, T, d);
        q_frags[ks][3] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(Q_bh, d, q_start + r8, ko + c0 + 8, T, d);
        do_frags[ks][0] = fa_ld_b2_safe(dO_bh, H, q_start + r0, ko + c0, T, d);
        do_frags[ks][1] = fa_ld_b2_safe(dO_bh, H, q_start + r8, ko + c0, T, d);
        do_frags[ks][2] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(dO_bh, H, q_start + r0, ko + c0 + 8, T, d);
        do_frags[ks][3] = (D_PAD == 8) ? 0u : fa_ld_b2_safe(dO_bh, H, q_start + r8, ko + c0 + 8, T, d);
    }

    int q0 = q_start + r0;
    int q8 = q_start + r8;
    int q0_lim = q0 + kv_offset;
    int q8_lim = q8 + kv_offset;
    int ep_q0 = (q0 < T) ? ep_q_seq[q0] : -3;
    int ep_q8 = (q8 < T) ? ep_q_seq[q8] : -3;
    float lse0 = (q0 < T) ? lse_bh[q0] : 0.0f;
    float lse8 = (q8 < T) ? lse_bh[q8] : 0.0f;
    float D0 = (q0 < T) ? D_bh[q0] : 0.0f;
    float D8 = (q8 < T) ? D_bh[q8] : 0.0f;
    int ep_q_min = q_active ? ep_q_seq[q_start] : 0;
    int ep_q_max = q_active ? ep_q_seq[min(q_start + 15, T - 1)] : -3;
    int q_end_lim = min(q_start + 15, T - 1) + kv_offset;
    int blk_ep_q_min = ep_q_seq[min(qg * WARPS * 16, T - 1)];

    float dq_acc[NCOLS][4];
    #pragma unroll
    for (int nc = 0; nc < NCOLS; nc++) {
        dq_acc[nc][0] = 0.0f; dq_acc[nc][1] = 0.0f;
        dq_acc[nc][2] = 0.0f; dq_acc[nc][3] = 0.0f;
    }

    int blk_q_max = min(T - 1, (qg * WARPS + WARPS) * 16 - 1);
    int max_kv_tile = min(n_kv_tiles - 1, (blk_q_max + kv_offset) >> 4);
    for (int j = 0; j <= max_kv_tile; j++) {
        int k_start = j * 16;
        int ep_k_max = ep_k_seq[min(k_start + 15, T_kv - 1)];
        if (ep_k_max < blk_ep_q_min) {
            continue;
        }
        int ep_k_min = ep_k_seq[k_start];

        constexpr int PAIRS_PER_TILE = 16 * (D_PAD / 2);
        #pragma unroll
        for (int idx = tid; idx < PAIRS_PER_TILE; idx += WARPS * 32) {
            int kr = idx / (D_PAD / 2);
            int kc = (idx % (D_PAD / 2)) * 2;
            *(unsigned*)&s_K[kr * S_LD + kc] = fa_ld_b2_safe(K_bh, d, k_start + kr, kc, T_kv, d);
            *(unsigned*)&s_V[kr * S_LD + kc] = fa_ld_b2_safe(V_bh, d, k_start + kr, kc, T_kv, d);
        }
        if (tid < 16) {
            s_ep_k[tid] = (k_start + tid < T_kv) ? ep_k_seq[k_start + tid] : -2;
        }
        __syncthreads();

        if (q_active && k_start <= q_end_lim && ep_k_max >= ep_q_min && ep_k_min <= ep_q_max) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < NK; ks++) {
                int ko = ks * 16;
                unsigned kb0_0 = *(const unsigned*)&s_K[r0 * S_LD + ko + c0];
                unsigned kb1_0 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_K[r0 * S_LD + ko + c0 + 8];
                unsigned kb0_1 = *(const unsigned*)&s_K[r8 * S_LD + ko + c0];
                unsigned kb1_1 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_K[r8 * S_LD + ko + c0 + 8];
                fa_mma16x8(s0[0], s0[1], s0[2], s0[3],
                    q_frags[ks][0], q_frags[ks][1], q_frags[ks][2], q_frags[ks][3],
                    kb0_0, kb1_0);
                fa_mma16x8(s1[0], s1[1], s1[2], s1[3],
                    q_frags[ks][0], q_frags[ks][1], q_frags[ks][2], q_frags[ks][3],
                    kb0_1, kb1_1);

                unsigned vb0_0 = *(const unsigned*)&s_V[r0 * S_LD + ko + c0];
                unsigned vb1_0 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_V[r0 * S_LD + ko + c0 + 8];
                unsigned vb0_1 = *(const unsigned*)&s_V[r8 * S_LD + ko + c0];
                unsigned vb1_1 = (D_PAD == 8) ? 0u : *(const unsigned*)&s_V[r8 * S_LD + ko + c0 + 8];
                fa_mma16x8(dp0[0], dp0[1], dp0[2], dp0[3],
                    do_frags[ks][0], do_frags[ks][1], do_frags[ks][2], do_frags[ks][3],
                    vb0_0, vb1_0);
                fa_mma16x8(dp1[0], dp1[1], dp1[2], dp1[3],
                    do_frags[ks][0], do_frags[ks][1], do_frags[ks][2], do_frags[ks][3],
                    vb0_1, vb1_1);
            }

            int kc0 = k_start + c0, kc1 = kc0 + 1, kc8 = kc0 + 8, kc9 = kc0 + 9;
            int ek0 = s_ep_k[c0], ek1 = s_ep_k[c0 + 1];
            int ek8 = s_ep_k[c0 + 8], ek9 = s_ep_k[c0 + 9];

            bool ok00 = (kc0 <= q0_lim) && (ek0 == ep_q0);
            bool ok01 = (kc1 <= q0_lim) && (ek1 == ep_q0);
            bool ok10 = (kc8 <= q0_lim) && (ek8 == ep_q0);
            bool ok11 = (kc9 <= q0_lim) && (ek9 == ep_q0);
            bool ok02 = (kc0 <= q8_lim) && (ek0 == ep_q8);
            bool ok03 = (kc1 <= q8_lim) && (ek1 == ep_q8);
            bool ok12 = (kc8 <= q8_lim) && (ek8 == ep_q8);
            bool ok13 = (kc9 <= q8_lim) && (ek9 == ep_q8);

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
            fa_frags_to_A(dsA, ds0, ds1);
            #pragma unroll
            for (int nc = 0; nc < NCOLS; nc++) {
                int ncol = nc * 8 + r0;
                unsigned kb0 = fa_pack_b2(s_K[c0 * S_LD + ncol], s_K[(c0 + 1) * S_LD + ncol]);
                unsigned kb1 = fa_pack_b2(s_K[(c0 + 8) * S_LD + ncol], s_K[(c0 + 9) * S_LD + ncol]);
                fa_mma16x8(dq_acc[nc][0], dq_acc[nc][1], dq_acc[nc][2], dq_acc[nc][3],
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
            fa_st_f2_safe(dQ_bh, d, q0, col, T, d, dq_acc[nc][0], dq_acc[nc][1]);
            fa_st_f2_safe(dQ_bh, d, q8, col, T, d, dq_acc[nc][2], dq_acc[nc][3]);
        }
    }
}

template <int D_PAD>
static void dispatch_flash_fwd_w(
        precision_t* o_flat, float* lse, const precision_t* Q,
        const precision_t* K, const precision_t* V, const int* ep_id,
        int B, int nh, int nkv, int T, int kv_offset, int d, float scale, cudaStream_t stream) {
    int n_tiles = (T + 15) >> 4;
    if (n_tiles <= 1) {
        flash_attn_fwd_kernel<D_PAD, 1><<<B * nh, 32, 0, stream>>>(
            o_flat, lse, Q, K, V, ep_id, B, nh, nkv, T, kv_offset, d, scale);
    } else if (n_tiles <= 2) {
        flash_attn_fwd_kernel<D_PAD, 2><<<B * nh, 64, 0, stream>>>(
            o_flat, lse, Q, K, V, ep_id, B, nh, nkv, T, kv_offset, d, scale);
    } else {
        int n_qgroups = (n_tiles + 3) >> 2;
        flash_attn_fwd_kernel<D_PAD, 4><<<B * nh * n_qgroups, 128, 0, stream>>>(
            o_flat, lse, Q, K, V, ep_id, B, nh, nkv, T, kv_offset, d, scale);
    }
}

static void launch_flash_attn_fwd(
        precision_t* o_flat, float* lse, const precision_t* Q,
        const precision_t* K, const precision_t* V, const int* ep_id,
        int B, int nh, int nkv, int T, int kv_offset, int d, float scale, cudaStream_t stream) {
    if (d <= 8) dispatch_flash_fwd_w<8>(o_flat, lse, Q, K, V, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
    else if (d <= 16) dispatch_flash_fwd_w<16>(o_flat, lse, Q, K, V, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
    else if (d <= 32) dispatch_flash_fwd_w<32>(o_flat, lse, Q, K, V, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
    else dispatch_flash_fwd_w<64>(o_flat, lse, Q, K, V, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
}

template <int D_PAD>
static void dispatch_flash_bwd_w(
        precision_t* dQ, precision_t* dK, precision_t* dV, float* bwd_D,
        const precision_t* Q, const precision_t* K, const precision_t* V,
        const precision_t* do_flat, const float* lse, const int* ep_id,
        int B, int nh, int nkv, int T, int kv_offset, int d, float scale, cudaStream_t stream) {
    int n_tiles = (T + 15) >> 4;
    if (n_tiles <= 1) {
        flash_attn_bwd_dkv_kernel<D_PAD, 1><<<B * nkv, 32, 0, stream>>>(
            dK, dV, Q, K, V, do_flat, lse, bwd_D, ep_id, B, nh, nkv, T, kv_offset, d, scale);
        flash_attn_bwd_dq_kernel<D_PAD, 1><<<B * nh, 32, 0, stream>>>(
            dQ, Q, K, V, do_flat, lse, bwd_D, ep_id, B, nh, nkv, T, kv_offset, d, scale);
    } else if (n_tiles <= 2) {
        flash_attn_bwd_dkv_kernel<D_PAD, 2><<<B * nkv, 64, 0, stream>>>(
            dK, dV, Q, K, V, do_flat, lse, bwd_D, ep_id, B, nh, nkv, T, kv_offset, d, scale);
        flash_attn_bwd_dq_kernel<D_PAD, 2><<<B * nh, 64, 0, stream>>>(
            dQ, Q, K, V, do_flat, lse, bwd_D, ep_id, B, nh, nkv, T, kv_offset, d, scale);
    } else {
        int n_groups = (n_tiles + 3) >> 2;
        flash_attn_bwd_dkv_kernel<D_PAD, 4><<<B * nkv * n_groups, 128, 0, stream>>>(
            dK, dV, Q, K, V, do_flat, lse, bwd_D, ep_id, B, nh, nkv, T, kv_offset, d, scale);
        flash_attn_bwd_dq_kernel<D_PAD, 4><<<B * nh * n_groups, 128, 0, stream>>>(
            dQ, Q, K, V, do_flat, lse, bwd_D, ep_id, B, nh, nkv, T, kv_offset, d, scale);
    }
}

static void launch_flash_attn_bwd(
        precision_t* dQ, precision_t* dK, precision_t* dV, float* bwd_D,
        const precision_t* Q, const precision_t* K, const precision_t* V,
        const precision_t* o_flat, const precision_t* do_flat,
        const float* lse, const int* ep_id,
        int B, int nh, int nkv, int T, int kv_offset, int d, float scale, cudaStream_t stream) {
    int sub = pair_sub_width(d);
    flash_bwd_pre_D_kernel<<<sub_grid(B * T * nh, sub), BLOCK_SIZE, 0, stream>>>(
        bwd_D, o_flat, do_flat, B, T, nh, d, sub);
    if (d <= 8) dispatch_flash_bwd_w<8>(dQ, dK, dV, bwd_D, Q, K, V, do_flat, lse, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
    else if (d <= 16) dispatch_flash_bwd_w<16>(dQ, dK, dV, bwd_D, Q, K, V, do_flat, lse, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
    else if (d <= 32) dispatch_flash_bwd_w<32>(dQ, dK, dV, bwd_D, Q, K, V, do_flat, lse, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
    else dispatch_flash_bwd_w<64>(dQ, dK, dV, bwd_D, Q, K, V, do_flat, lse, ep_id, B, nh, nkv, T, kv_offset, d, scale, stream);
}
#endif

__global__ void sum_rows_to_precision_kernel(precision_t* __restrict__ dst,
        const float* __restrict__ src, int R, int C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) {
        return;
    }
    float sum = 0.0f;
    for (int r = 0; r < R; r++) {
        sum += src[r * C + col];
    }
    dst[col] = from_float(sum);
}

__global__ void assemble_decoder_grad(
        precision_t* __restrict__ dst, const float* __restrict__ grad_logits,
        const float* __restrict__ grad_value, int B_TT, int od, int od_plus_1) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B_TT * od_plus_1) {
        return;
    }
    int row = idx / od_plus_1, col = idx % od_plus_1;
    dst[idx] = from_float((col < od) ? grad_logits[row * od + col] : grad_value[row]);
}

Prec encoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    // Train acts register saved_input; rollout acts leave it null.
    if (a->saved_input.data) {
        puf_copy(&a->saved_input, &input, stream);
    }
    puf_mm(&input, &ew->weight, &a->out, stream);
    return a->out;
}

void encoder_backward(void* w, void* activations, Prec grad, cudaStream_t stream) {
    EncoderActivations* a = (EncoderActivations*)activations;
    // Last layer before join: nothing left on main to overlap, so sync dW.
    puf_mm_tn(&grad, &a->saved_input, &a->wgrad_scratch, stream);
}

void encoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    Prec wt = {
        .data = ew->weight.data,
        .shape = {ew->out_dim, ew->in_dim},
    };
    puf_kaiming_init(&wt, sqrtf(2.0f), (*seed)++, stream);
}

void encoder_reg_params(void* w, Allocator* alloc) {
    EncoderWeights* ew = (EncoderWeights*)w;
    ew->weight = {.shape = {ew->out_dim, ew->in_dim}};
    alloc_register(alloc, &ew->weight);
}

void encoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    *a = (EncoderActivations){
        .out =              {.shape = {B_TT, ew->out_dim}},
        .saved_input =      {.shape = {B_TT, ew->in_dim}},
        .wgrad_scratch =    {.shape = {ew->out_dim, ew->in_dim}},
    };
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->saved_input);
    alloc_register(grads, &a->wgrad_scratch);
}

void encoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    a->out = {.shape = {B, ew->out_dim}};
    alloc_register(alloc, &a->out);
}

void* encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    EncoderWeights* ew = (EncoderWeights*)calloc(1, sizeof(EncoderWeights));
    ew->in_dim = e->in_dim; ew->out_dim = e->out_dim;
    return ew;
}

Prec decoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    if (a->saved_input.data) {
        puf_copy(&a->saved_input, &input, stream);
    }
    puf_mm(&input, &dw->weight, &a->out, stream);
    return a->out;
}

void decoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    Prec wt = {
        .data = dw->weight.data,
        .shape = {dw->output_dim + 1, dw->hidden_dim},
    };
    puf_kaiming_init(&wt, 1.0f, (*seed)++, stream);
}

void decoder_reg_params(void* w, Allocator* alloc) {
    DecoderWeights* dw = (DecoderWeights*)w;
    dw->weight = {.shape = {dw->output_dim + 1, dw->hidden_dim}};
    alloc_register(alloc, &dw->weight);
    if (dw->continuous) {
        dw->logstd = {.shape = {1, dw->output_dim}};
        alloc_register(alloc,&dw->logstd);
    }
}

void decoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int od1 = dw->output_dim + 1;
    *a = (DecoderActivations){
        .out =              {.shape = {B_TT, od1}},
        .grad_out =         {.shape = {B_TT, od1}},
        .saved_input =      {.shape = {B_TT, dw->hidden_dim}},
        .grad_input =       {.shape = {B_TT, dw->hidden_dim}},
        .wgrad_scratch =    {.shape = {od1, dw->hidden_dim}},
        .logstd_scratch =   {.shape = {1, dw->output_dim}},
    };
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->saved_input);
    alloc_register(acts, &a->grad_out);
    alloc_register(acts, &a->grad_input);
    alloc_register(grads, &a->wgrad_scratch);
    if (dw->continuous) {
        alloc_register(grads, &a->logstd_scratch);
    }
}

void decoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    a->out = {.shape = {B, dw->output_dim + 1}};
    alloc_register(alloc, &a->out);
}

void* decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    DecoderWeights* dw = (DecoderWeights*)calloc(1, sizeof(DecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->continuous = d->continuous;
    return dw;
}

Prec decoder_backward(void* w, void* activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int B_TT = a->saved_input.shape[0];
    int od = dw->output_dim, od1 = od + 1;
    assemble_decoder_grad<<<grid_size(B_TT * od1), BLOCK_SIZE, 0, stream>>>(
        a->grad_out.data, grad_logits.data, grad_value.data, B_TT, od, od1);
    // dW // dX: weight grad on side stream, dX on main (needed for residual chain).
    puf_mm_tn_async_after(&a->grad_out, &a->saved_input, &a->wgrad_scratch, stream);
    if (dw->continuous && grad_logstd.data != NULL) {
        sum_rows_to_precision_kernel<<<grid_size(dw->output_dim), BLOCK_SIZE, 0, stream>>>(
            a->logstd_scratch.data, grad_logstd.data, B_TT, dw->output_dim);
    }
    puf_mm_nn(&a->grad_out, &dw->weight, &a->grad_input, stream);
    return a->grad_input;
}

struct TransformerWeights {
    int hidden, num_layers, num_heads, num_kv_heads, ffn_dim, horizon;
    bool use_swiglu, kv_carry;
    Prec* w_qkv;   // [num_layers] (H + 2*H_kv, H)
    Prec* w_o;     // [num_layers] (H, H)
    Prec* w_up;    // [num_layers] (use_swiglu ? 2*d_ff : d_ff, H)
    Prec* w_down;  // [num_layers] (H, d_ff)
};

struct TransformerActivations {
    // Rollout buffers
    Prec r_res, r_norm, r_qkv, r_attn_out, r_proj, r_ffn_pre, r_ffn;
    // Training per-layer saved activations
    Prec* x_in;            // [L+1] (B_TT, H); x_in[L] = final pre-norm residual
    Prec* u1;              // [L+1] (B_TT, H); u1[L] = final RMSNorm output
    Float* inv_rms_attn;   // [L+1] (B_TT,)
    Prec* qkv;             // [L] (B_TT, H + 2*H_kv)
    Prec* Q;               // [L] (B, nh, T, d)
    Prec* K;               // [L] (B, nkv, T_kv, d)
    Prec* V;               // [L] (B, nkv, T_kv, d)
    Float* inv_rms_q;      // [L] (B, nh, T)
    Float* inv_rms_k;      // [L] (B, nkv, T)
    Prec* P;               // [L] (B, nh, T, T_kv) (fallback path only)
    Float* lse;            // [L] (B, nh, T) (flash path only)
    Prec* o_flat;          // [L] (B_TT, H)
    Prec* x_mid;           // [L] (B_TT, H)
    Prec* u2;              // [L] (B_TT, H)
    Float* inv_rms_ffn;    // [L] (B_TT,)
    Prec* ffn_pre;         // [L] (B_TT, ffn_up_dim)
    Prec* ffn_act;         // [L] (B_TT, d_ff)
    // Training shared scratch (reused per layer; disjoint within a layer for async dW)
    Int ep_id;             // (B, T_kv)
    Float bwd_D;           // (B, nh, T) (flash path only)
    Prec tmp_o;            // (B, nh, T, d) (fallback path only)
    Prec tmp_proj;         // (B_TT, H)
    Prec grad_buf[2];      // ping-pong (B_TT, H)
    Prec d_x_mid;          // (B_TT, H)
    Prec d_ffn_act;        // (B_TT, d_ff)
    Prec d_ffn_pre;        // (B_TT, ffn_up_dim)
    Prec d_qkv;            // (B_TT, H + 2*H_kv)
    Prec dQ, dK, dV, dP;   // (B, nh/nkv, T, d) / (B, nh, T, T_kv)
    // Per-layer weight gradients (registered in grads)
    Prec* wgrad_qkv;
    Prec* wgrad_o;
    Prec* wgrad_up;
    Prec* wgrad_down;
};

void transformer_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    TransformerWeights* m = (TransformerWeights*)w;
    float res_gain = 1.0f / sqrtf(2.0f * (float)m->num_layers);
    for (int i = 0; i < m->num_layers; i++) {
        puf_kaiming_init(&m->w_qkv[i], 1.0f, (*seed)++, stream);
        puf_kaiming_init(&m->w_o[i], res_gain, (*seed)++, stream);
        puf_kaiming_init(&m->w_up[i], m->use_swiglu ? 1.0f : sqrtf(2.0f), (*seed)++, stream);
        puf_kaiming_init(&m->w_down[i], res_gain, (*seed)++, stream);
    }
}

void transformer_reg_params(void* w, Allocator* alloc) {
    TransformerWeights* m = (TransformerWeights*)w;
    int H = m->hidden, F = m->ffn_dim, d = H / m->num_heads;
    int qkv_dim = H + 2 * m->num_kv_heads * d;
    int F_up = m->use_swiglu ? 2 * F : F;
    for (int i = 0; i < m->num_layers; i++) {
        m->w_qkv[i]  = {.shape = {qkv_dim, H}};
        m->w_o[i]    = {.shape = {H, H}};
        m->w_up[i]   = {.shape = {F_up, H}};
        m->w_down[i] = {.shape = {H, F}};
        alloc_register(alloc, &m->w_qkv[i]);
        alloc_register(alloc, &m->w_o[i]);
        alloc_register(alloc, &m->w_up[i]);
        alloc_register(alloc, &m->w_down[i]);
    }
}

void transformer_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    TransformerWeights* m = (TransformerWeights*)w;
    TransformerActivations* a = (TransformerActivations*)activations;
    int L = m->num_layers, H = m->hidden, nh = m->num_heads, nkv = m->num_kv_heads;
    int d = H / nh, F = m->ffn_dim, TT = m->horizon, B = B_TT / TT;
    int qkv_dim = H + 2 * nkv * d;
    int F_up = m->use_swiglu ? 2 * F : F;
    int T_kv = m->kv_carry ? 2 * TT : TT;

    a->x_in         = (Prec*)calloc(L + 1, sizeof(Prec));
    a->u1           = (Prec*)calloc(L + 1, sizeof(Prec));
    a->inv_rms_attn = (Float*)calloc(L + 1, sizeof(Float));
    a->qkv          = (Prec*)calloc(L, sizeof(Prec));
    a->Q            = (Prec*)calloc(L, sizeof(Prec));
    a->K            = (Prec*)calloc(L, sizeof(Prec));
    a->V            = (Prec*)calloc(L, sizeof(Prec));
    a->inv_rms_q    = (Float*)calloc(L, sizeof(Float));
    a->inv_rms_k    = (Float*)calloc(L, sizeof(Float));
    a->P            = (Prec*)calloc(L, sizeof(Prec));
    a->lse          = (Float*)calloc(L, sizeof(Float));
    a->o_flat       = (Prec*)calloc(L, sizeof(Prec));
    a->x_mid        = (Prec*)calloc(L, sizeof(Prec));
    a->u2           = (Prec*)calloc(L, sizeof(Prec));
    a->inv_rms_ffn  = (Float*)calloc(L, sizeof(Float));
    a->ffn_pre      = (Prec*)calloc(L, sizeof(Prec));
    a->ffn_act      = (Prec*)calloc(L, sizeof(Prec));
    a->wgrad_qkv    = (Prec*)calloc(L, sizeof(Prec));
    a->wgrad_o      = (Prec*)calloc(L, sizeof(Prec));
    a->wgrad_up     = (Prec*)calloc(L, sizeof(Prec));
    a->wgrad_down   = (Prec*)calloc(L, sizeof(Prec));

    for (int i = 0; i <= L; i++) {
        a->x_in[i]         = {.shape = {B_TT, H}};
        a->u1[i]           = {.shape = {B_TT, H}};
        a->inv_rms_attn[i] = {.shape = {B_TT}};
        alloc_register(acts, &a->x_in[i]);
        alloc_register(acts, &a->u1[i]);
        alloc_register(acts, &a->inv_rms_attn[i]);
    }
    bool use_flash = USE_BF16 && (d <= 64);
    for (int i = 0; i < L; i++) {
        a->qkv[i]         = {.shape = {B_TT, qkv_dim}};
        a->Q[i]           = {.shape = {B, nh, TT, d}};
        a->K[i]           = {.shape = {B, nkv, T_kv, d}};
        a->V[i]           = {.shape = {B, nkv, T_kv, d}};
        a->inv_rms_q[i]   = {.shape = {B, nh, TT}};
        a->inv_rms_k[i]   = {.shape = {B, nkv, TT}};
        a->o_flat[i]      = {.shape = {B_TT, H}};
        a->x_mid[i]       = {.shape = {B_TT, H}};
        a->u2[i]          = {.shape = {B_TT, H}};
        a->inv_rms_ffn[i] = {.shape = {B_TT}};
        a->ffn_pre[i]     = {.shape = {B_TT, F_up}};
        a->ffn_act[i]     = {.shape = {B_TT, F}};
        alloc_register(acts, &a->qkv[i]);
        alloc_register(acts, &a->Q[i]);
        alloc_register(acts, &a->K[i]);
        alloc_register(acts, &a->V[i]);
        alloc_register(acts, &a->inv_rms_q[i]);
        alloc_register(acts, &a->inv_rms_k[i]);
        if (use_flash) {
            a->lse[i] = {.shape = {B, nh, TT}};
            alloc_register(acts, &a->lse[i]);
        } else {
            a->P[i] = {.shape = {B, nh, TT, T_kv}};
            alloc_register(acts, &a->P[i]);
        }
        alloc_register(acts, &a->o_flat[i]);
        alloc_register(acts, &a->x_mid[i]);
        alloc_register(acts, &a->u2[i]);
        alloc_register(acts, &a->inv_rms_ffn[i]);
        alloc_register(acts, &a->ffn_pre[i]);
        alloc_register(acts, &a->ffn_act[i]);

        // Registration order MUST match transformer_reg_params!
        a->wgrad_qkv[i]  = {.shape = {qkv_dim, H}};
        a->wgrad_o[i]    = {.shape = {H, H}};
        a->wgrad_up[i]   = {.shape = {F_up, H}};
        a->wgrad_down[i] = {.shape = {H, F}};
        alloc_register(grads, &a->wgrad_qkv[i]);
        alloc_register(grads, &a->wgrad_o[i]);
        alloc_register(grads, &a->wgrad_up[i]);
        alloc_register(grads, &a->wgrad_down[i]);
    }

    a->ep_id       = {.shape = {B, T_kv}};
    a->tmp_proj    = {.shape = {B_TT, H}};
    a->grad_buf[0] = {.shape = {B_TT, H}};
    a->grad_buf[1] = {.shape = {B_TT, H}};
    a->d_x_mid     = {.shape = {B_TT, H}};
    a->d_ffn_act   = {.shape = {B_TT, F}};
    a->d_ffn_pre   = {.shape = {B_TT, F_up}};
    a->d_qkv       = {.shape = {B_TT, qkv_dim}};
    a->dQ          = {.shape = {B, nh, TT, d}};
    a->dK          = {.shape = {B, nkv, TT, d}};
    a->dV          = {.shape = {B, nkv, TT, d}};
    alloc_register(acts, &a->ep_id);
    if (use_flash) {
        a->bwd_D = {.shape = {B, nh, TT}};
        alloc_register(acts, &a->bwd_D);
    } else {
        a->tmp_o = {.shape = {B, nh, TT, d}};
        a->dP    = {.shape = {B, nh, TT, T_kv}};
        alloc_register(acts, &a->tmp_o);
        alloc_register(acts, &a->dP);
    }
    alloc_register(acts, &a->tmp_proj);
    alloc_register(acts, &a->grad_buf[0]);
    alloc_register(acts, &a->grad_buf[1]);
    alloc_register(acts, &a->d_x_mid);
    alloc_register(acts, &a->d_ffn_act);
    alloc_register(acts, &a->d_ffn_pre);
    alloc_register(acts, &a->d_qkv);
    alloc_register(acts, &a->dQ);
    alloc_register(acts, &a->dK);
    alloc_register(acts, &a->dV);
}

void transformer_reg_rollout(void* weights, void* activations,
        Allocator* alloc, int B_inf) {
    TransformerWeights* w = (TransformerWeights*)weights;
    TransformerActivations* a = (TransformerActivations*)activations;
    int H = w->hidden, F = w->ffn_dim, d = H / w->num_heads;
    int qkv_dim = H + 2 * w->num_kv_heads * d;
    a->r_res      = {.shape = {B_inf, H}};
    a->r_norm     = {.shape = {B_inf, H}};
    a->r_qkv      = {.shape = {B_inf, qkv_dim}};
    a->r_attn_out = {.shape = {B_inf, H}};
    a->r_proj     = {.shape = {B_inf, H}};
    a->r_ffn      = {.shape = {B_inf, F}};
    alloc_register(alloc, &a->r_res);
    alloc_register(alloc, &a->r_norm);
    alloc_register(alloc, &a->r_qkv);
    alloc_register(alloc, &a->r_attn_out);
    alloc_register(alloc, &a->r_proj);
    if (w->use_swiglu) {
        a->r_ffn_pre = {.shape = {B_inf, 2 * F}};
        alloc_register(alloc, &a->r_ffn_pre);
    }
    alloc_register(alloc, &a->r_ffn);
}

void* transformer_create_weights(void* self) {
    Network* n = (Network*)self;
    assert(n->num_layers >= 1 && "num_layers must be >= 1");
    assert(n->num_heads >= 1 && n->hidden % n->num_heads == 0
        && "hidden_size must be divisible by num_heads");
    int nkv = n->num_kv_heads > 0 ? n->num_kv_heads : n->num_heads;
    assert(nkv >= 1 && nkv <= n->num_heads && (n->num_heads % nkv) == 0
        && "num_kv_heads must divide num_heads");
    int d = n->hidden / n->num_heads;
    assert(d >= 2 && (d % 2) == 0 && d <= 64 * PUF_MAX_PAIR_CHUNKS
        && "d_head must be even and <= 256");
    TransformerWeights* tw = (TransformerWeights*)calloc(1, sizeof(TransformerWeights));
    tw->hidden = n->hidden;
    tw->num_layers = n->num_layers;
    tw->num_heads = n->num_heads;
    tw->num_kv_heads = nkv;
    tw->ffn_dim = n->ffn_dim;
    tw->horizon = n->horizon;
    tw->use_swiglu = n->use_swiglu;
    tw->kv_carry = n->kv_carry;
    tw->w_qkv  = (Prec*)calloc(n->num_layers, sizeof(Prec));
    tw->w_o    = (Prec*)calloc(n->num_layers, sizeof(Prec));
    tw->w_up   = (Prec*)calloc(n->num_layers, sizeof(Prec));
    tw->w_down = (Prec*)calloc(n->num_layers, sizeof(Prec));
    return tw;
}

Prec transformer_forward(void* w, Prec x, Prec kv_cache, Int ep_start, int t,
        void* activations, cudaStream_t stream) {
    TransformerWeights* m = (TransformerWeights*)w;
    TransformerActivations* a = (TransformerActivations*)activations;
    int B = (int)x.shape[0];
    int H = m->hidden, nh = m->num_heads, nkv = m->num_kv_heads, d = H / nh;
    int H_kv = nkv * d;
    int kv_offset = m->kv_carry ? m->horizon : 0;
    int T_cap = m->horizon + kv_offset;
    int pos = kv_offset + t;
    int F = m->ffn_dim;
    long kv_layer_stride = (long)B * T_cap * H_kv;

    launch_rmsnorm_fwd(a->r_norm.data, NULL, NULL, x.data, B, H, stream);

    for (int l = 0; l < m->num_layers; l++) {
        precision_t* k_layer = kv_cache.data + ((long)l * 2) * kv_layer_stride;
        precision_t* v_layer = k_layer + kv_layer_stride;
        const precision_t* res_in = (l == 0) ? x.data : a->r_res.data;
        puf_mm(&a->r_norm, &m->w_qkv[l], &a->r_qkv, stream);
        launch_attn_rollout_decode(a->r_attn_out.data, k_layer, v_layer,
            a->r_qkv.data, ep_start.data, B, nh, nkv, T_cap, d, pos, stream);
        puf_mm(&a->r_attn_out, &m->w_o[l], &a->r_proj, stream);
        launch_add_rmsnorm_fwd(a->r_res.data, a->r_norm.data, NULL,
            res_in, a->r_proj.data, B, H, stream);

        if (m->use_swiglu) {
            puf_mm(&a->r_norm, &m->w_up[l], &a->r_ffn_pre, stream);
            swiglu_fwd_kernel<<<grid_size(B * (F >> 1)), BLOCK_SIZE, 0, stream>>>(
                a->r_ffn.data, a->r_ffn_pre.data, B, F);
        } else {
            puf_mm(&a->r_norm, &m->w_up[l], &a->r_ffn, stream);
            relu2_fwd_kernel<<<relu2_grid(B * F), BLOCK_SIZE, 0, stream>>>(
                a->r_ffn.data, a->r_ffn.data, B * F);
        }
        puf_mm(&a->r_ffn, &m->w_down[l], &a->r_proj, stream);
        // After last layer, r_norm is the Final RMSNorm output for Decoder.
        launch_add_rmsnorm_fwd(a->r_res.data, a->r_norm.data, NULL,
            a->r_res.data, a->r_proj.data, B, H, stream);
    }
    return a->r_norm;
}

Prec transformer_forward_train(void* w, Prec x, Prec terminals,
        Prec init_kv, Int init_ep_start, void* activations, cudaStream_t stream) {
    TransformerWeights* m = (TransformerWeights*)w;
    TransformerActivations* a = (TransformerActivations*)activations;
    int B = (int)x.shape[0], T = (int)x.shape[1], H = m->hidden;
    int nh = m->num_heads, nkv = m->num_kv_heads, group = nh / nkv;
    int d = H / nh, F = m->ffn_dim, L = m->num_layers;
    int kv_offset = m->kv_carry ? T : 0;
    int T_kv = T + kv_offset;
    int B_TT = B * T, BH = B * nh, BKV = B * nkv;
    long long s_td = (long long)T * d;
    long long s_tkvd = (long long)T_kv * d;
    long long s_ttkv = (long long)T * T_kv;
    float scale = 1.0f / sqrtf((float)d);

    ep_id_from_terminals_kernel<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(
        a->ep_id.data, terminals.data, m->kv_carry ? init_ep_start.data : NULL,
        B, T, kv_offset);

    launch_rmsnorm_fwd(a->u1[0].data, a->x_in[0].data, a->inv_rms_attn[0].data,
        x.data, B_TT, H, stream);

    for (int l = 0; l < L; l++) {
        puf_mm(&a->u1[l], &m->w_qkv[l], &a->qkv[l], stream);
        if (m->kv_carry && init_kv.data != NULL) {
            kv_load_prefix_kernel<<<grid_size((long)B * nkv * T * (d >> 1)), BLOCK_SIZE, 0, stream>>>(
                a->K[l].data, a->V[l].data, init_kv.data, B, L, l, nkv, T, d);
        }
        launch_qkv_prep_train(a->Q[l].data, a->K[l].data, a->V[l].data,
            a->inv_rms_q[l].data, a->inv_rms_k[l].data, a->qkv[l].data,
            B, T, nh, nkv, d, kv_offset, stream);

#if !defined(PRECISION_FLOAT)
        if (d <= 64) {
            launch_flash_attn_fwd(a->o_flat[l].data, a->lse[l].data,
                a->Q[l].data, a->K[l].data, a->V[l].data, a->ep_id.data,
                B, nh, nkv, T, kv_offset, d, scale, stream);
        } else
#endif
        {
            // S = scale * Q @ K^T -> dP (T, T_kv); Softmax(S) -> P[l]; O = P[l] @ V -> tmp_o.
            for (int g = 0; g < group; g++) {
                cublasGemmStridedBatchedExDense(CUBLAS_OP_N, CUBLAS_OP_T, T, T_kv, d,
                    a->Q[l].data + (long)g * s_td, (long long)group * s_td,
                    a->K[l].data, s_tkvd,
                    a->dP.data + (long)g * s_ttkv, (long long)group * s_ttkv,
                    BKV, stream, scale, 0.0f);
            }
            attn_softmax_fwd_kernel<<<warp_grid(BH * T), BLOCK_SIZE, 0, stream>>>(
                a->P[l].data, a->dP.data, a->ep_id.data, B, nh, T, kv_offset);
            for (int g = 0; g < group; g++) {
                cublasGemmStridedBatchedExDense(CUBLAS_OP_N, CUBLAS_OP_N, T, d, T_kv,
                    a->P[l].data + (long)g * s_ttkv, (long long)group * s_ttkv,
                    a->V[l].data, s_tkvd,
                    a->tmp_o.data + (long)g * s_td, (long long)group * s_td,
                    BKV, stream, 1.0f, 0.0f);
            }
            heads_to_flat_kernel<<<grid_size(B_TT * H), BLOCK_SIZE, 0, stream>>>(
                a->o_flat[l].data, a->tmp_o.data, B, nh, T, d);
        }
        puf_mm(&a->o_flat[l], &m->w_o[l], &a->tmp_proj, stream);
        launch_add_rmsnorm_fwd(a->x_mid[l].data, a->u2[l].data, a->inv_rms_ffn[l].data,
            a->x_in[l].data, a->tmp_proj.data, B_TT, H, stream);

        puf_mm(&a->u2[l], &m->w_up[l], &a->ffn_pre[l], stream);
        if (m->use_swiglu) {
            swiglu_fwd_kernel<<<grid_size(B_TT * (F >> 1)), BLOCK_SIZE, 0, stream>>>(
                a->ffn_act[l].data, a->ffn_pre[l].data, B_TT, F);
        } else {
            relu2_fwd_kernel<<<relu2_grid(B_TT * F), BLOCK_SIZE, 0, stream>>>(
                a->ffn_act[l].data, a->ffn_pre[l].data, B_TT * F);
        }
        puf_mm(&a->ffn_act[l], &m->w_down[l], &a->tmp_proj, stream);
        launch_add_rmsnorm_fwd(a->x_in[l + 1].data, a->u1[l + 1].data, a->inv_rms_attn[l + 1].data,
            a->x_mid[l].data, a->tmp_proj.data, B_TT, H, stream);
    }
    return {.data = a->u1[L].data, .shape = {B, T, H}};
}

Prec transformer_backward(void* w, Prec grad, void* activations, cudaStream_t stream) {
    TransformerWeights* m = (TransformerWeights*)w;
    TransformerActivations* a = (TransformerActivations*)activations;
    int B = (int)grad.shape[0], T = (int)grad.shape[1], H = m->hidden;
    int nh = m->num_heads, nkv = m->num_kv_heads, group = nh / nkv;
    int d = H / nh, F = m->ffn_dim;
    int kv_offset = m->kv_carry ? T : 0;
    int T_kv = T + kv_offset;
    int B_TT = B * T, BH = B * nh, BKV = B * nkv;
    long long s_td = (long long)T * d;
    long long s_tkvd = (long long)T_kv * d;
    long long s_ttkv = (long long)T * T_kv;
    float scale = 1.0f / sqrtf((float)d);
    int L = m->num_layers;

    // Final RMSNorm backward -> grad_buf[0]
    launch_rmsnorm_bwd_add(a->grad_buf[0].data, grad.data, a->x_in[L].data,
        a->inv_rms_attn[L].data, NULL, B_TT, H, stream);

    int ping = 0;
    for (int l = L - 1; l >= 0; l--) {
        Prec& g_cur = a->grad_buf[ping];
        Prec& g_nxt = a->grad_buf[1 - ping];

        // FFN backward: dW on side stream, dX on main.
        puf_mm_tn_async_after(&g_cur, &a->ffn_act[l], &a->wgrad_down[l], stream);
        puf_mm_nn(&g_cur, &m->w_down[l], &a->d_ffn_act, stream);
        if (m->use_swiglu) {
            swiglu_bwd_kernel<<<grid_size(B_TT * (F >> 1)), BLOCK_SIZE, 0, stream>>>(
                a->d_ffn_pre.data, a->d_ffn_act.data, a->ffn_pre[l].data, B_TT, F);
        } else {
            relu2_bwd_kernel<<<relu2_grid(B_TT * F), BLOCK_SIZE, 0, stream>>>(
                a->d_ffn_pre.data, a->d_ffn_act.data, a->ffn_pre[l].data, B_TT * F);
        }
        puf_mm_tn_async_after(&a->d_ffn_pre, &a->u2[l], &a->wgrad_up[l], stream);
        puf_mm_nn(&a->d_ffn_pre, &m->w_up[l], &a->tmp_proj, stream);
        launch_rmsnorm_bwd_add(a->d_x_mid.data, a->tmp_proj.data, a->x_mid[l].data,
            a->inv_rms_ffn[l].data, g_cur.data, B_TT, H, stream);

        // Attention backward: dW_o on side stream, dO on main.
        puf_mm_tn_async_after(&a->d_x_mid, &a->o_flat[l], &a->wgrad_o[l], stream);
        puf_mm_nn(&a->d_x_mid, &m->w_o[l], &a->tmp_proj, stream);
#if !defined(PRECISION_FLOAT)
        if (d <= 64) {
            launch_flash_attn_bwd(a->dQ.data, a->dK.data, a->dV.data, a->bwd_D.data,
                a->Q[l].data, a->K[l].data, a->V[l].data, a->o_flat[l].data,
                a->tmp_proj.data, a->lse[l].data, a->ep_id.data,
                B, nh, nkv, T, kv_offset, d, scale, stream);
        } else
#endif
        {
            flat_to_heads_kernel<<<grid_size(B_TT * H), BLOCK_SIZE, 0, stream>>>(
                a->tmp_o.data, a->tmp_proj.data, B, nh, T, d);
            // dV_cur = sum_g P_cur^T @ dO; dP_full = dO @ V^T; dS_full = softmax_bwd(P, dP);
            // dQ = dS_full @ K; dK_cur = sum_g dS_cur^T @ Q (prefix is stop-grad).
            for (int g = 0; g < group; g++) {
                float beta = (g == 0) ? 0.0f : 1.0f;
                cublasGemmStridedBatchedExStrided(CUBLAS_OP_T, CUBLAS_OP_N, T, d, T,
                    a->P[l].data + (long)g * s_ttkv + kv_offset, T_kv, (long long)group * s_ttkv,
                    a->tmp_o.data + (long)g * s_td, d, (long long)group * s_td,
                    a->dV.data, d, s_td, BKV, stream, 1.0f, beta);
                cublasGemmStridedBatchedExDense(CUBLAS_OP_N, CUBLAS_OP_T, T, T_kv, d,
                    a->tmp_o.data + (long)g * s_td, (long long)group * s_td,
                    a->V[l].data, s_tkvd,
                    a->dP.data + (long)g * s_ttkv, (long long)group * s_ttkv,
                    BKV, stream, 1.0f, 0.0f);
            }
            attn_softmax_bwd_kernel<<<warp_grid(BH * T), BLOCK_SIZE, 0, stream>>>(
                a->dP.data, a->P[l].data, a->dP.data, a->ep_id.data, B, nh, T, kv_offset, scale);
            for (int g = 0; g < group; g++) {
                float beta = (g == 0) ? 0.0f : 1.0f;
                cublasGemmStridedBatchedExDense(CUBLAS_OP_N, CUBLAS_OP_N, T, d, T_kv,
                    a->dP.data + (long)g * s_ttkv, (long long)group * s_ttkv,
                    a->K[l].data, s_tkvd,
                    a->dQ.data + (long)g * s_td, (long long)group * s_td,
                    BKV, stream, 1.0f, 0.0f);
                cublasGemmStridedBatchedExStrided(CUBLAS_OP_T, CUBLAS_OP_N, T, d, T,
                    a->dP.data + (long)g * s_ttkv + kv_offset, T_kv, (long long)group * s_ttkv,
                    a->Q[l].data + (long)g * s_td, d, (long long)group * s_td,
                    a->dK.data, d, s_td, BKV, stream, 1.0f, beta);
            }
        }

        launch_qkv_prep_bwd(a->d_qkv.data, a->dQ.data, a->dK.data, a->dV.data, a->qkv[l].data,
            a->inv_rms_q[l].data, a->inv_rms_k[l].data, B, T, nh, nkv, d, kv_offset, stream);
        puf_mm_tn_async_after(&a->d_qkv, &a->u1[l], &a->wgrad_qkv[l], stream);
        puf_mm_nn(&a->d_qkv, &m->w_qkv[l], &a->tmp_proj, stream);
        launch_rmsnorm_bwd_add(g_nxt.data, a->tmp_proj.data, a->x_in[l].data,
            a->inv_rms_attn[l].data, a->d_x_mid.data, B_TT, H, stream);

        // Join before next layer reuses d_ffn_pre / d_x_mid / d_qkv / g_cur.
        puf_dw_join(stream);
        ping = 1 - ping;
    }
    return {.data = a->grad_buf[ping].data, .shape = {B, T, H}};
}

struct Arch {
    Encoder encoder;
    Decoder decoder;
    Network network;
};

struct Activations {
    void* encoder;
    void* decoder;
    void* network;
};

struct Weights {
    void* encoder;
    void* decoder;
    void* network;
};

Prec arch_forward(Arch* p, Weights& w, Activations& activations,
        Prec obs, Prec kv_cache, Int ep_start, int t, cudaStream_t stream) {
    Prec enc_out = p->encoder.forward(
        w.encoder, activations.encoder, obs, stream);
    Prec h = p->network.forward(
        w.network, enc_out, kv_cache, ep_start, t, activations.network, stream);
    return p->decoder.forward(w.decoder, activations.decoder, h, stream);
}

void arch_backward(Arch* p, Weights& w,
        Activations& activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    int B = grad_logits.shape[0], TT = grad_logits.shape[1];
    Prec grad_h = p->decoder.backward(w.decoder,
        activations.decoder, *puf_squeeze(&grad_logits, 0),
        grad_logstd, *puf_squeeze(&grad_value, 0), stream);
    grad_h = p->network.backward(w.network,
        *puf_unsqueeze(&grad_h, 0, B, TT), activations.network, stream);
    p->encoder.backward(w.encoder, activations.encoder, grad_h, stream);
    puf_dw_join(stream); // sync dW GEMMs before muon reads weight grads.
}

Activations arch_reg_train(Arch* p, Weights& w,
        Allocator* acts, Allocator* grads, int B_TT) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, p->network.activation_size);
    p->encoder.reg_train(w.encoder, a.encoder, acts, grads, B_TT);
    p->decoder.reg_train(w.decoder, a.decoder, acts, grads, B_TT);
    p->network.reg_train(w.network, a.network, acts, grads, B_TT);
    return a;
}

Activations arch_reg_rollout(Arch* p, Weights& w,
        Allocator* acts, int B_inf) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, p->network.activation_size);
    p->encoder.reg_rollout(w.encoder, a.encoder, acts, B_inf);
    p->decoder.reg_rollout(w.decoder, a.decoder, acts, B_inf);
    p->network.reg_rollout(w.network, a.network, acts, B_inf);
    return a;
}

void weights_init(Arch* p, Weights& w,
        uint64_t* seed, cudaStream_t stream) {
    p->encoder.init_weights(w.encoder, seed, stream);
    p->decoder.init_weights(w.decoder, seed, stream);
    p->network.init_weights(w.network, seed, stream);
}

Weights weights_create(Arch* p, Allocator* params) {
    Weights w;
    w.encoder = p->encoder.create_weights(&p->encoder);
    w.decoder = p->decoder.create_weights(&p->decoder);
    w.network = p->network.create_weights(&p->network);
    p->encoder.reg_params(w.encoder, params);
    p->decoder.reg_params(w.decoder, params);
    p->network.reg_params(w.network, params);
    return w;
}

// Custom architectures for specific envs. Not yet
// happy with the API, but we can't narrow it yet
// because fast, general encoder arch is an
// unsolved research problem.
#include "ocean.cu"

// Build an Arch (ops + dims) for this env. Encoder/decoder algorithms are
// fixed at compile time; hidden_size/num_layers/num_heads/ffn_mult/horizon parameterize shape.
// Arch has no heap state so this returns by value; callers store it wherever.
Arch build_arch(int input_size, int hidden_size, int num_layers,
        int num_heads, int num_kv_heads, int ffn_mult, int decoder_output_size,
        bool is_continuous, int horizon,
        bool use_swiglu = false, bool kv_carry = false) {
    Encoder encoder = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = input_size, .out_dim = hidden_size,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&encoder);
    Decoder decoder = {
        .forward = decoder_forward,
        .backward = decoder_backward,
        .init_weights = decoder_init_weights,
        .reg_params = decoder_reg_params,
        .reg_train = decoder_reg_train,
        .reg_rollout = decoder_reg_rollout,
        .create_weights = decoder_create_weights,
        .hidden_dim = hidden_size,
        .output_dim = decoder_output_size,
        .continuous = is_continuous,
        .activation_size = sizeof(DecoderActivations),
    };
    create_custom_decoder(&decoder);
    Network network = {
        .forward = transformer_forward,
        .forward_train = transformer_forward_train,
        .backward = transformer_backward,
        .init_weights = transformer_init_weights,
        .reg_params = transformer_reg_params,
        .reg_train = transformer_reg_train,
        .reg_rollout = transformer_reg_rollout,
        .create_weights = transformer_create_weights,
        .hidden = hidden_size,
        .num_layers = num_layers,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads > 0 ? num_kv_heads : num_heads,
        .ffn_dim = hidden_size * ffn_mult,
        .horizon = horizon,
        .use_swiglu = use_swiglu,
        .kv_carry = kv_carry,
        .activation_size = sizeof(TransformerActivations),
    };
    return Arch{
        .encoder = encoder, .decoder = decoder, .network = network,
    };
}

__global__ void muon_sum_sq_partials(float* __restrict__ partials,
        const precision_t* __restrict__ src, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        float v = to_float(src[i]);
        sum += v * v;
    }
    sdata[tid] = sum;
    block_reduce_sum(sdata, &partials[blockIdx.x], tid, blockDim.x, 1);
}

__global__ void muon_sum_sq_reduce(float* __restrict__ out,
        const float* __restrict__ partials, int num_blocks) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = (tid < num_blocks) ? partials[tid] : 0.0f;
    block_reduce_sum(sdata, out, tid, blockDim.x, 1);
}

// Global grad clip by L2, then Nesterov into f32 momentum buffer.
__global__ void muon_clip_nesterov(float* __restrict__ mb,
        precision_t* __restrict__ gc, const float* __restrict__ sum_sq_ptr,
        float max_norm, float eps, float mu, int n) {
    float clip_coef = fminf(max_norm / (sqrtf(*sum_sq_ptr) + eps), 1.0f);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = to_float(gc[idx]) * clip_coef;
        float m = mu * mb[idx] + g;
        mb[idx] = m;
        gc[idx] = from_float(g + mu * m);
    }
}

// x *= 1 / max(sqrt(sum_sq), eps)  — NS input normalize
__global__ void muon_l2_normalize(precision_t* __restrict__ dst,
        const float* __restrict__ sum_sq_ptr, float eps, int n) {
    float inv_norm = 1.0f / fmaxf(sqrtf(*sum_sq_ptr), eps);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(to_float(dst[idx]) * inv_norm);
    }
}

// dst = scale * src  (write NS result + aspect scale into flat grad buffer)
__global__ void muon_store_update(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(scale * to_float(src[idx]));
    }
}

// wb = wb * (1 - lr*wd) - lr * update  (update already scaled; one call for all params)
__global__ void muon_weight_update(float* __restrict__ wb,
        const precision_t* __restrict__ update,
        const float* __restrict__ lr_ptr, float wd, int n) {
    float lr = *lr_ptr;
    float wd_scale = 1.0f - lr * wd;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        wb[idx] = wb[idx] * wd_scale - lr * to_float(update[idx]);
    }
}

constexpr double ns_coeffs[5][3] = {
    {4.0848, -6.8946, 2.9270},
    {3.9505, -6.3029, 2.6377},
    {3.7418, -5.5913, 2.3037},
    {2.8769, -3.1427, 1.2046},
    {2.8366, -3.0525, 1.2012},
};

// Muon optimizer. Our benchmarks show this is a major
// upgrade over Adam (weight decay not needed in RL).
struct Muon {
    double momentum;
    // Scalars / scratch: raw device ptrs. Tensors: allocator.
    float* lr;
    float* grad_norm;
    float* ns_norm;
    float* norm_partials;  // 256
    Float mb;              // flat momentum buffer (param-sized)
    Prec gram, gram_buf, x_buf;
    Allocator* param_alloc;
};

void muon_init(Muon* m, Allocator* param_alloc, double momentum, Allocator* alloc) {
    m->momentum = momentum;
    m->param_alloc = param_alloc;
    cudaMalloc((void**)&m->lr, sizeof(float));
    cudaMalloc((void**)&m->grad_norm, sizeof(float));
    cudaMalloc((void**)&m->ns_norm, sizeof(float));
    cudaMalloc((void**)&m->norm_partials, 256 * sizeof(float));
    m->mb = {.shape = {param_alloc->total_elems}};
    alloc_register(alloc, &m->mb);
    long max_M = 0, max_N = 0;
    for (int _i = 0; _i < param_alloc->num_regs; _i++) {
        AllocEntry& e = param_alloc->regs[_i];
        if (ndim(e.shape) >= 2) {
            long R = e.shape[0], C = numel(e.shape) / R;
            max_M = max(max_M, min(R, C));
            max_N = max(max_N, max(R, C));
        }
    }
    m->gram =     {.shape = {max_M, max_M}};
    m->gram_buf = {.shape = {max_M, max_M}};
    m->x_buf =    {.shape = {max_M, max_N}};
    alloc_register(alloc, &m->gram);
    alloc_register(alloc, &m->gram_buf);
    alloc_register(alloc, &m->x_buf);
}

void muon_step(Muon* m, Float weights, Prec grads,
        float max_grad_norm, cudaStream_t stream = 0) {
    int n_grad = (int)numel(grads.shape);
    int sum_blocks = min((int)grid_size(n_grad), 256);
    muon_sum_sq_partials<<<sum_blocks, 256, 0, stream>>>(
        m->norm_partials, grads.data, n_grad);
    muon_sum_sq_reduce<<<1, 256, 0, stream>>>(
        m->grad_norm, m->norm_partials, sum_blocks);
    muon_clip_nesterov<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
        m->mb.data, grads.data, m->grad_norm,
        max_grad_norm, 1e-6f, (float)m->momentum, n_grad);

    // Per-param NS into workspace; write scaled update back into flat grads.
    // 1D params already hold their update in-place (scale 1).
    long offset = 0;
    for (int _i = 0; _i < m->param_alloc->num_regs; _i++) {
        AllocEntry& e = m->param_alloc->regs[_i];
        precision_t* gc_ptr = grads.data + offset;
        long ne = numel(e.shape);
        offset += ne;
        if (ndim(e.shape) < 2) {
            continue;
        }

        long R = e.shape[0], C = ne / R;
        long M = min(R, C);
        bool tall = R > C;
        Prec x = {.data = gc_ptr, .shape = {R, C}};
        Prec x_buf = {.data = m->x_buf.data, .shape = {R, C}};
        Prec gram = {.data = m->gram.data, .shape = {M, M}};
        Prec gram_buf = {.data = m->gram_buf.data, .shape = {M, M}};

        int nblk = min((int)grid_size(ne), 256);
        muon_sum_sq_partials<<<nblk, 256, 0, stream>>>(
            m->norm_partials, x.data, (int)ne);
        muon_sum_sq_reduce<<<1, 256, 0, stream>>>(
            m->ns_norm, m->norm_partials, nblk);
        muon_l2_normalize<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
            x.data, m->ns_norm, 1e-7f, (int)ne);

        // 5 steps land in x_buf. 4 = you break it.
        for (int i = 0; i < 5; ++i) {
            Prec& src = (i % 2 == 0) ? x : x_buf;
            Prec& dst = (i % 2 == 0) ? x_buf : x;
            if (tall) {
                puf_mm_tn(&src, &src, &gram, stream);
            } else {
                puf_mm(&src, &src, &gram, stream);
            }
            puf_copy(&gram_buf, &gram, stream);
            puf_mm_nn(&gram, &gram, &gram_buf, stream,
                (float)ns_coeffs[i][2], (float)ns_coeffs[i][1]);
            puf_copy(&dst, &src, stream);
            if (tall) {
                puf_mm_nn(&src, &gram_buf, &dst,
                    stream, 1.0f, (float)ns_coeffs[i][0]);
            } else {
                puf_mm_nn(&gram_buf, &src, &dst,
                    stream, 1.0f, (float)ns_coeffs[i][0]);
            }
        }
        float scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
        muon_store_update<<<grid_size(ne), BLOCK_SIZE, 0, stream>>>(
            gc_ptr, x_buf.data, scale, (int)ne);
    }
    muon_weight_update<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
        weights.data, grads.data, m->lr, 0.0f, n_grad);
}

// Train layout is (B, T). Views are sliced each mb; scratch is allocated.
struct TrainGraph {
    Prec mb_obs;         // view (B, T, input_size)
    Float mb_actions;    // view (B, T, num_atns)
    Prec mb_logprobs;    // view (B, T)
    Prec mb_terminals;   // view (B, T)
    Prec mb_rewards;     // view (B, T)
    Prec mb_advantages;  // scratch
    Prec mb_values;      // view: frozen rollout V (vf-clip)
    Prec mb_returns;     // view: aliases mb_gae_v after GAE (V+A)
    Prec mb_action_mask; // view (B, T, mask_size)
    Prec mb_imp;         // scratch
    Prec mb_gae_v;       // scratch: live V in, overwritten with returns
};

void register_train_buffers(TrainGraph& bufs, Allocator* alloc, int B, int T) {
    bufs = (TrainGraph){
        .mb_advantages =    {.shape = {B, T}},
        .mb_imp =           {.shape = {B, T}},
        .mb_gae_v =         {.shape = {B, T}},
    };
    alloc_register(alloc, &bufs.mb_advantages);
    alloc_register(alloc, &bufs.mb_imp);
    alloc_register(alloc, &bufs.mb_gae_v);
}

// TODO: test whether these finite/clamp guards improve continuous-control stability
// or just hide bad logits/actions.
__device__ __forceinline__ float finite_or_clamp(float x, float lo, float hi) {
    if (isnan(x)) {
        return 0.0f;
    }
    if (isinf(x)) {
        return x > 0.0f ? hi : lo;
    }
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float safe_continuous_mean(const precision_t* logits, int idx) {
    return finite_or_clamp(to_float(logits[idx]), -1.0e6f, 1.0e6f);
}

__device__ __forceinline__ float safe_continuous_logstd(const precision_t* logstd, int idx) {
    return finite_or_clamp(to_float(logstd[idx]), -20.0f, 2.0f);
}

enum LossIdx {
    LOSS_PG = 0, LOSS_VF = 1, LOSS_ENT = 2, LOSS_TOTAL = 3,
    LOSS_OLD_APPROX_KL = 4, LOSS_APPROX_KL = 5, LOSS_CLIPFRAC = 6,
    LOSS_IMP = 7,
    LOSS_N = 8, NUM_LOSSES = 9,
};

constexpr int PPO_THREADS = 256;

// Per-env from ENV_HEADER (ocean/<env>/<env>.h).
#ifndef NUM_ATNS
#error "ENV_HEADER must #define NUM_ATNS (number of action heads)"
#endif
#ifndef ACT_SIZES
#error "ENV_HEADER must #define ACT_SIZES { ... } (classes per head)"
#endif
// Exact max head width for this env build — discrete logit cache size.
constexpr int ppo_max_head_classes() {
    constexpr int s[] = ACT_SIZES;
    int m = 0;
    for (int i = 0; i < NUM_ATNS; i++) {
        if (s[i] > m) {
            m = s[i];
        }
    }
    return m > 0 ? m : 1;
}
constexpr int PPO_MAX_HEAD_A = ppo_max_head_classes();

// Fused loss function. PPO clipped loss + value + entropy
// buffers + args are quite complex. We do the entire
// forward + backwards pass for the full loss function in one kernel
struct PPOGraphArgs {
    precision_t* imp;
    const float* actions;
    const precision_t* old_logprobs;
    const precision_t* advantages;
    const precision_t* values;
    const precision_t* returns;
};

struct PPOKernelArgs {
    float* grad_logits;
    float* grad_logstd; // For continuous actions
    float* grad_values_pred;
    const precision_t* logits;
    const precision_t* logstd; // Continuous only
    const precision_t* values_pred;
    const int* act_sizes;
    const precision_t* action_mask; // (N, T, A_total); always present
    int num_atns;
    float clip_coef, vf_clip_coef, vf_coef;
    const float* ent_coef;  // device ptr — host by-value bakes into CUDA graphs
    int T_seq, A_total, N;
    bool is_continuous;
};

struct PPOBufs {
    Float grad_logits, grad_values, grad_logstd;
    Float ppo_partials;
    float* ent_coef;     // device scalar (graphs cannot bake host by-value)
};

void register_ppo_buffers(PPOBufs& bufs, Allocator* alloc, int N, int T, int A_total, bool is_continuous) {
    long total = (long)N * T;
    int ppo_grid = ((int)total + PPO_THREADS - 1) / PPO_THREADS;
    bufs = (PPOBufs){
        .grad_logits = {.shape = {N, T, A_total}},
        .grad_values = {.shape = {N, T, 1}},
        .grad_logstd = {.shape = {N, T, A_total}},
        .ppo_partials = {.shape = {ppo_grid * LOSS_N}},
        .ent_coef = NULL,
    };
    alloc_register(alloc, &bufs.grad_logits);
    alloc_register(alloc, &bufs.grad_values);
    if (is_continuous) {
        alloc_register(alloc, &bufs.grad_logstd);
    }
    alloc_register(alloc, &bufs.ppo_partials);
    cudaMalloc((void**)&bufs.ent_coef, sizeof(float));
}

// Discrete only. mask is always present (env mask or synthetic all-ones).
__device__ __forceinline__ float load_logit_masked(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int a,
        const precision_t* __restrict__ mask, int mask_base) {
    float l = to_float(logits[logits_base + logits_offset + a]);
    float m = to_float(mask[mask_base + logits_offset + a]);
    if (m == 0.0f) {
        l = -1e4f;
    }
    return l;
}

// Shared by sample_logits + ppo_loss. Fills cache[0..A) (sized PPO_MAX_HEAD_A).
__device__ __forceinline__ float ppo_discrete_logsumexp(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int A,
        const precision_t* __restrict__ mask, int mask_base,
        float* __restrict__ cache) {
    float max_logit = -INFINITY;
    float sum = 0.0f;
    for (int a = 0; a < A; ++a) {
        float l = load_logit_masked(
            logits, logits_base, logits_offset, a, mask, mask_base);
        cache[a] = l;
        if (l > max_logit) {
            sum *= __expf(max_logit - l);
            max_logit = l;
        }
        sum += __expf(l - max_logit);
    }
    return max_logit + __logf(sum);
}

__device__ __forceinline__ void ppo_continuous_head(
        float mean, float log_std, float action,
        float* out_logp, float* out_entropy) {
    constexpr float HALF_LOG_2PI = 0.9189385332046727f;
    constexpr float HALF_1_PLUS_LOG_2PI = 1.4189385332046727f;
    float std = __expf(log_std);
    float normalized = (action - mean) / std;
    *out_logp = -0.5f * normalized * normalized - HALF_LOG_2PI - log_std;
    *out_entropy = HALF_1_PLUS_LOG_2PI + log_std;
}

// After decoder GEMM, before GAE. One logit walk: live V, ρ, logp=logit-lse.
// logp is written into grad_logits (overwritten with grads after GAE).
__global__ void cache_imp_and_v(
        Prec dec_out,
        const float* __restrict__ actions,
        const precision_t* __restrict__ old_logprobs,
        const precision_t* __restrict__ action_mask,
        Prec logstd,
        const int* __restrict__ act_sizes,
        precision_t* __restrict__ imp_out,
        precision_t* __restrict__ value_out,
        float* __restrict__ logps,
        float* __restrict__ new_lp_out) {
    int NT = (int)dec_out.shape[0] * (int)dec_out.shape[1];
    int fused_cols = (int)dec_out.shape[2];
    int A_total = fused_cols - 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NT) {
        return;
    }
    int logits_base = idx * fused_cols;
    int at_base = idx * A_total;
    precision_t* logits = dec_out.data;
    value_out[idx] = logits[logits_base + A_total];

    float new_lp = 0.0f;
    if (logstd.data) {
        for (int h = 0; h < NUM_ATNS; ++h) {
            float lp, ent;
            ppo_continuous_head(
                safe_continuous_mean(logits, logits_base + h),
                safe_continuous_logstd(logstd.data, h),
                actions[idx * NUM_ATNS + h], &lp, &ent);
            new_lp += lp;
        }
    } else {
#ifdef PUFFER_NETHACK
        int verb = (int)actions[idx * NUM_ATNS];
#endif
        int logits_offset = 0;
        for (int h = 0; h < NUM_ATNS; ++h) {
            int A = act_sizes[h];
            float cache[PPO_MAX_HEAD_A];
            float lse = ppo_discrete_logsumexp(
                logits, logits_base, logits_offset, A,
                action_mask, at_base, cache);
            for (int a = 0; a < A; ++a) {
                logps[at_base + logits_offset + a] = cache[a] - lse;
            }
#ifdef PUFFER_NETHACK
            int used = nethack_head_used(verb, h);
            if (used) {
                int act = (int)actions[idx * NUM_ATNS + h];
                if (h == 0) {
                    float mix = 1.0f;
                    new_lp += nethack_verb_train_logp(
                        action_mask + at_base + logits_offset, A,
                        cache[act] - lse, &mix);
                } else {
                    new_lp += cache[act] - lse;
                }
            }
#else
            new_lp += cache[(int)actions[idx * NUM_ATNS + h]] - lse;
#endif
            logits_offset += A;
        }
    }
    new_lp_out[idx] = new_lp;
    imp_out[idx] = from_float(__expf(new_lp - to_float(old_logprobs[idx])));
}

Prec arch_forward_train(Arch* p, Weights& w,
        Activations& activations, Prec x, Prec terminals,
        Prec init_kv, Int init_ep_start,
        TrainGraph& g, Prec logstd, int* act_sizes,
        float* logps, float* new_lp, cudaStream_t stream) {
    int B = x.shape[0], TT = x.shape[1];
    Prec h = p->encoder.forward(w.encoder,
        activations.encoder, *puf_squeeze(&x, 0), stream);
    h = p->network.forward_train(w.network, *puf_unsqueeze(&h, 0, B, TT),
        terminals, init_kv, init_ep_start, activations.network, stream);
    Prec dec_out = p->decoder.forward(
        w.decoder, activations.decoder, *puf_squeeze(&h, 0), stream);
    Prec dec = *puf_unsqueeze(&dec_out, 0, B, TT);
    cache_imp_and_v<<<grid_size(B * TT), BLOCK_SIZE, 0, stream>>>(
        dec, g.mb_actions.data, g.mb_logprobs.data, g.mb_action_mask.data,
        logstd, act_sizes, g.mb_imp.data, g.mb_gae_v.data, logps, new_lp);
    return dec;
}

__global__ void ppo_loss_compute(
        float* __restrict__ ppo_partials,
        PPOKernelArgs a, PPOGraphArgs g) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    int total_elements = a.N * a.T_seq;
    float inv_NT = 1.0f / float(total_elements);

    __shared__ float block_losses[LOSS_N][PPO_THREADS];
    for (int c = 0; c < LOSS_N; c++) {
        block_losses[c][tid] = 0.0f;
    }

    if (idx < total_elements) {
        int nt = idx;
        int logits_base = nt * (a.A_total + 1);
        int at_base = nt * a.A_total;  // logits-grad + mask base (A_total cols)

        float adv_for_pg = to_float(g.advantages[nt]);
        float val = to_float(g.values[nt]);
        float ret = to_float(g.returns[nt]);
        float val_pred = to_float(a.values_pred[logits_base]);
        float ent_coef = *a.ent_coef;
        float d_entropy_term = inv_NT * (-ent_coef);
        float logratio = a.grad_values_pred[nt] - to_float(g.old_logprobs[nt]);
        float ratio = __expf(logratio);

        // Value loss + gradient: 0.5 * max((v-r)^2, (v_clip-r)^2).
        // When clipped term wins, v_clip is constant in val_pred → grad 0.
        float v_error = val_pred - val;
        float v_clipped = val + fmaxf(-a.vf_clip_coef, fminf(a.vf_clip_coef, v_error));
        float v_loss_unclipped = (val_pred - ret) * (val_pred - ret);
        float v_loss_clipped = (v_clipped - ret) * (v_clipped - ret);
        float v_loss = 0.5f * fmaxf(v_loss_unclipped, v_loss_clipped);
        float d_val_pred = (v_loss_clipped > v_loss_unclipped) ? 0.0f : (val_pred - ret);
        a.grad_values_pred[nt] = inv_NT * a.vf_coef * d_val_pred;
        float clip_lo = 1.0f - a.clip_coef;
        float clip_hi = 1.0f + a.clip_coef;
        float ratio_clipped = fmaxf(clip_lo, fminf(clip_hi, ratio));
        float wa = -adv_for_pg;
        float pg_loss1 = wa * ratio;
        float pg_loss2 = wa * ratio_clipped;
        float pg_loss = fmaxf(pg_loss1, pg_loss2);
        float d_ratio = wa * inv_NT;
        if (pg_loss2 > pg_loss1 && (ratio <= clip_lo || ratio >= clip_hi)) {
            d_ratio = 0.0f;
        }
        float d_new_logp = d_ratio * ratio;
        float total_entropy = 0.0f;

        if (a.is_continuous) {
            for (int h = 0; h < a.num_atns; ++h) {
                float mean = safe_continuous_mean(a.logits, logits_base + h);
                float c_logstd = safe_continuous_logstd(a.logstd, h);
                float c_action = finite_or_clamp(
                    g.actions[nt * a.num_atns + h], -1.0e6f, 1.0e6f);
                float lp, ent;
                ppo_continuous_head(mean, c_logstd, c_action, &lp, &ent);
                total_entropy += ent;
                float std = __expf(c_logstd);
                float var = std * std;
                float diff = c_action - mean;
                a.grad_logits[at_base + h] = d_new_logp * diff / var;
                a.grad_logstd[nt * a.num_atns + h] =
                    d_new_logp * (diff * diff / var - 1.0f) + d_entropy_term;
            }
        } else {
#ifdef PUFFER_NETHACK
            int verb = (int)g.actions[nt * a.num_atns];
            float verb_mix_scale = 1.0f;
#endif
            int logits_offset = 0;
            for (int h = 0; h < a.num_atns; ++h) {
                int A = a.act_sizes[h];
#ifdef PUFFER_NETHACK
                if (!nethack_head_used(verb, h)) {
                    for (int j = 0; j < A; ++j) {
                        a.grad_logits[at_base + logits_offset + j] = 0.0f;
                    }
                    logits_offset += A;
                    continue;
                }
#endif
                int act = (int)g.actions[nt * a.num_atns + h];
                float ent = 0.0f;
                for (int j = 0; j < A; ++j) {
                    float logp = a.grad_logits[at_base + logits_offset + j];
                    ent -= __expf(logp) * logp;
                }
                total_entropy += ent;
#ifdef PUFFER_NETHACK
                float d_logp = d_new_logp;
                if (h == 0) {
                    nethack_verb_train_logp(
                        a.action_mask + at_base + logits_offset, A,
                        a.grad_logits[at_base + act],
                        &verb_mix_scale);
                    d_logp *= verb_mix_scale;
                }
#else
                float d_logp = d_new_logp;
#endif
                for (int j = 0; j < A; ++j) {
                    float logp = a.grad_logits[at_base + logits_offset + j];
                    float p = __expf(logp);
                    a.grad_logits[at_base + logits_offset + j] =
                        ((j == act ? 1.0f : 0.0f) - p) * d_logp
                        + d_entropy_term * p * (-ent - logp);
                }
                logits_offset += A;
            }
        }

        float thread_loss = (pg_loss + a.vf_coef * v_loss
            - ent_coef * total_entropy) * inv_NT;

        block_losses[LOSS_PG][tid] = pg_loss * inv_NT;
        block_losses[LOSS_VF][tid] = v_loss * inv_NT;
        block_losses[LOSS_ENT][tid] = total_entropy * inv_NT;
        block_losses[LOSS_TOTAL][tid] = thread_loss;
        block_losses[LOSS_OLD_APPROX_KL][tid] = (-logratio) * inv_NT;
        block_losses[LOSS_APPROX_KL][tid] = ((ratio - 1.0f) - logratio) * inv_NT;
        block_losses[LOSS_CLIPFRAC][tid] =
            (fabsf(ratio - 1.0f) > a.clip_coef ? 1.0f : 0.0f) * inv_NT;
        block_losses[LOSS_IMP][tid] = ratio * inv_NT;
    }

    block_reduce_sum(&block_losses[0][0], &ppo_partials[blockIdx.x * LOSS_N],
        tid, PPO_THREADS, LOSS_N);
}

// Deterministic reduction of per-block PPO loss partials + count increment
__global__ void ppo_loss_reduce(
        float* __restrict__ losses_acc,
        const float* __restrict__ partials,
        int num_blocks) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int b = 0; b < num_blocks; b++) {
        sum += partials[b * LOSS_N + tid];
    }
    losses_acc[tid] += sum;
    if (tid == 0) {
        losses_acc[LOSS_N] += 1.0f;
    }
}

void ppo_loss_fwd_bwd(
        Prec& dec_out,    // (N, T, fused_cols) - fused logits+value from decoder
        Prec& logstd,     // continuous logstd or empty
        TrainGraph& graph,
        int* act_sizes, float* losses_acc,
        float clip_coef, float vf_clip_coef, float vf_coef, const float* ent_coef,
        PPOBufs& bufs, bool is_continuous,
        cudaStream_t stream) {
    int N = dec_out.shape[0], T = dec_out.shape[1], fused_cols = dec_out.shape[2];
    int A_total = fused_cols - 1;  // last column is value
    int total = N * T;
    int ppo_grid = (total + PPO_THREADS - 1) / PPO_THREADS;

    PPOGraphArgs graph_args = {
        .imp = graph.mb_imp.data,
        .actions = graph.mb_actions.data,
        .old_logprobs = graph.mb_logprobs.data,
        .advantages = graph.mb_advantages.data,
        .values = graph.mb_values.data,
        .returns = graph.mb_returns.data,
    };

    PPOKernelArgs args = {
        .grad_logits = bufs.grad_logits.data,
        .grad_logstd = is_continuous ? bufs.grad_logstd.data : NULL,
        .grad_values_pred = bufs.grad_values.data,
        .logits = dec_out.data,
        .logstd = is_continuous ? logstd.data : NULL,
        .values_pred = dec_out.data + A_total,
        .act_sizes = act_sizes,
        .action_mask = graph.mb_action_mask.data,
        .num_atns = NUM_ATNS,
        .clip_coef = clip_coef, .vf_clip_coef = vf_clip_coef,
        .vf_coef = vf_coef,
        .ent_coef = ent_coef,
        .T_seq = T, .A_total = A_total, .N = N,
        .is_continuous = is_continuous,
    };
    ppo_loss_compute<<<ppo_grid, PPO_THREADS, 0, stream>>>(
            bufs.ppo_partials.data, args, graph_args);
    ppo_loss_reduce<<<1, LOSS_N, 0, stream>>>(
        losses_acc, bufs.ppo_partials.data, ppo_grid);
}

// Puffer advantage (GAE + V-trace ρ/c clips). One thread per row.
// 16B segment I/O (H % ADV_VEC_WIDTH == 0). Bench: tests/bench_puff_advantage.cu
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);

// Wide load/store of one ADV_VEC_WIDTH segment into float regs.
__device__ __forceinline__ void adv_ld(const precision_t* p, float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        float4 v = *(const float4*)p;
        o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
    } else {
        uint4 u = *(const uint4*)p;
        auto* b = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int i = 0; i < 8; i++) o[i] = __bfloat162float(b[i]);
    }
}
__device__ __forceinline__ void adv_st(precision_t* p, const float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        *(float4*)p = make_float4(o[0], o[1], o[2], o[3]);
    } else {
        __nv_bfloat16 b[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) b[i] = __float2bfloat16(o[i]);
        *(uint4*)p = *(const uint4*)b;
    }
}

// GAE / full truncated IS (V-trace ρ/c): ρ̄ on δ, c̄ on λ product.
// Same R_{t+1},D_{t+1} indexing as classic puffer_advantage.
__global__ void puff_advantage(const precision_t* values,
        const precision_t* rewards, const precision_t* dones,
        const precision_t* importance, precision_t* advantages,
        precision_t* returns,
        float gamma, float lambda, float rho_clip, float c_clip,
        int num_steps, int horizon) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_steps) return;
    int off = row * horizon;
    float lastlam = 0.f;
    float next_v = to_float(values[off + horizon - 1]);
    float next_d = to_float(dones[off + horizon - 1]);
    float next_r = to_float(rewards[off + horizon - 1]);

    for (int seg = horizon / ADV_VEC_WIDTH - 1; seg >= 0; seg--) {
        int base = off + seg * ADV_VEC_WIDTH;
        float v[ADV_VEC_WIDTH], r[ADV_VEC_WIDTH], d[ADV_VEC_WIDTH], imp[ADV_VEC_WIDTH];
        float adv[ADV_VEC_WIDTH] = {};
        float ret[ADV_VEC_WIDTH];
        adv_ld(values + base, v);
        adv_ld(rewards + base, r);
        adv_ld(dones + base, d);
        if (importance) {
            adv_ld(importance + base, imp);
        } else {
            #pragma unroll
            for (int i = 0; i < ADV_VEC_WIDTH; i++) {
                imp[i] = 1.f;
            }
        }
        // Last index H-1 left 0. First seg starts at width-2.
        int i0 = (seg + 1 == horizon / ADV_VEC_WIDTH) ? ADV_VEC_WIDTH - 2 : ADV_VEC_WIDTH - 1;
        #pragma unroll
        for (int i = i0; i >= 0; i--) {
            float nnt = 1.f - next_d;
            float rho_t = fminf(imp[i], rho_clip);
            float c_t = fminf(imp[i], c_clip);
            float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
            lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
            adv[i] = lastlam;
            next_v = v[i]; next_d = d[i]; next_r = r[i];
        }
        #pragma unroll
        for (int i = 0; i < ADV_VEC_WIDTH; i++) {
            ret[i] = v[i] + adv[i];
        }
        adv_st(advantages + base, adv);
        adv_st(returns + base, ret);
    }
}
