#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#ifdef LLM_PRECISION_FLOAT
using llm_t = float;
static constexpr bool LLM_USE_BF16 = false;
__host__ __device__ __forceinline__ float llm_to_f32(float x) { return x; }
__host__ __device__ __forceinline__ float llm_from_f32(float x) { return x; }
static constexpr cudaDataType_t LLM_CUDA_DTYPE = CUDA_R_32F;
#else
using llm_t = __nv_bfloat16;
static constexpr bool LLM_USE_BF16 = true;
__host__ __device__ __forceinline__ float llm_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__host__ __device__ __forceinline__ __nv_bfloat16 llm_from_f32(float x) { return __float2bfloat16(x); }
static constexpr cudaDataType_t LLM_CUDA_DTYPE = CUDA_R_16BF;
#endif

#define LLM_CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

#define LLM_CUBLAS_CHECK(call) do { \
    cublasStatus_t _st = (call); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_st); \
        exit(1); \
    } \
} while (0)

#define LLM_CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "LLM check failed %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        exit(1); \
    } \
} while (0)

#define LLM_FREAD(ptr, sz, cnt, fp) do { \
    size_t _got = fread((ptr), (sz), (cnt), (fp)); \
    if (_got != (size_t)(cnt)) { \
        fprintf(stderr, "LLM fread failed %s:%d: expected %zu items, got %zu\n", \
            __FILE__, __LINE__, (size_t)(cnt), _got); \
        exit(1); \
    } \
} while (0)

#define LLM_FWRITE(ptr, sz, cnt, fp) do { \
    size_t _put = fwrite((ptr), (sz), (cnt), (fp)); \
    if (_put != (size_t)(cnt)) { \
        fprintf(stderr, "LLM fwrite failed %s:%d: expected %zu items, got %zu\n", \
            __FILE__, __LINE__, (size_t)(cnt), _put); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t PUFLLM_MAGIC = 0x4D4C4650u; // "PFLM"
static constexpr uint32_t PUFLLM_VERSION_V1 = 1u;
static constexpr uint32_t PUFLLM_VERSION_V2 = 2u;     // v2 stores exact float32 inv_freq[head_dim/2] after header
static constexpr uint32_t PUFLLM_VERSION = 3u;        // v3 adds LLMModelConfigV3Ext (Qwen3.5 hybrid Gated DeltaNet + gated partial-RoPE attn)

// Fixed 64-byte base config (on-disk layout for v1/v2/v3 headers — DO NOT reorder!)
struct LLMModelConfigBase {
    int32_t vocab_size;
    int32_t hidden_size;
    int32_t num_layers;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t head_dim;           // Explicit: Qwen3-0.6B has head_dim=128 with H=1024, nh=16; Qwen3.5-4B has head_dim=256
    int32_t intermediate_size;
    int32_t max_seq_len;
    float   rope_theta;
    float   rms_norm_eps;
    int32_t tie_word_embeddings; // 1 if lm_head shares embed_tokens
    int32_t has_qkv_bias;        // 1 for Qwen2.5, 0 for Llama-3/Qwen3/Qwen3.5/SmolLM2
    int32_t has_qk_norm;         // 1 for Qwen3/Qwen3.5, 0 for Llama-3/Qwen2.5/SmolLM2
    int32_t bos_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;
};

// Fixed 36-byte extension stored immediately after LLMFileHeader in v3 .pufllm files
struct LLMModelConfigV3Ext {
    int32_t norm_add_one;        // 1 for Qwen3.5 zero-centered RMSNorm: x_norm * (1 + w)
    int32_t has_attn_gate;       // 1 for Qwen3.5 full-attn 2x q_proj + sigmoid output gate
    int32_t rotary_dim;          // Partial RoPE dim (64 for Qwen3.5; equals head_dim when 0 or full RoPE)
    int32_t full_attn_interval;  // 4 for Qwen3.5 (3 linear : 1 full); 0 = all full attention
    int32_t lin_num_k_heads;     // Gated DeltaNet num_k_heads (16 for Qwen3.5-4B)
    int32_t lin_num_v_heads;     // Gated DeltaNet num_v_heads (32 for Qwen3.5-4B)
    int32_t lin_head_k_dim;      // Gated DeltaNet head_k_dim (128 for Qwen3.5-4B)
    int32_t lin_head_v_dim;      // Gated DeltaNet head_v_dim (128 for Qwen3.5-4B)
    int32_t lin_conv_k;          // Gated DeltaNet causal depthwise conv1d kernel size (4 for Qwen3.5-4B)
};

struct LLMModelConfig {
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t num_layers = 0;
    int32_t num_heads = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t intermediate_size = 0;
    int32_t max_seq_len = 0;
    float   rope_theta = 10000.0f;
    float   rms_norm_eps = 1e-6f;
    int32_t tie_word_embeddings = 0;
    int32_t has_qkv_bias = 0;
    int32_t has_qk_norm = 0;
    int32_t bos_token_id = 0;
    int32_t eos_token_id = 0;
    int32_t pad_token_id = 0;
    // v3 extension fields (all 0 / default for v1/v2 pure-attention models)
    int32_t norm_add_one = 0;
    int32_t has_attn_gate = 0;
    int32_t rotary_dim = 0;       // 0 means full head_dim (use eff_rotary_dim())
    int32_t full_attn_interval = 0;
    int32_t lin_num_k_heads = 0;
    int32_t lin_num_v_heads = 0;
    int32_t lin_head_k_dim = 0;
    int32_t lin_head_v_dim = 0;
    int32_t lin_conv_k = 0;

    int q_dim() const { return num_heads * head_dim; }
    int q_proj_dim() const { return has_attn_gate ? (2 * q_dim()) : q_dim(); }
    int kv_dim() const { return num_kv_heads * head_dim; }
    int qkv_dim() const { return q_proj_dim() + 2 * kv_dim(); }
    int group_size() const { return num_heads / num_kv_heads; }
    int eff_rotary_dim() const { return (rotary_dim > 0 && rotary_dim <= head_dim) ? rotary_dim : head_dim; }

    bool is_linear_layer(int l) const {
        return full_attn_interval > 0 && ((l + 1) % full_attn_interval != 0);
    }
    bool has_linear_layers() const { return full_attn_interval > 0 && lin_num_v_heads > 0; }
    int num_full_layers() const {
        int c = 0;
        for (int l = 0; l < num_layers; l++) if (!is_linear_layer(l)) c++;
        return c;
    }
    int num_linear_layers() const { return num_layers - num_full_layers(); }
    int lin_key_dim() const { return lin_num_k_heads * lin_head_k_dim; }
    int lin_val_dim() const { return lin_num_v_heads * lin_head_v_dim; }
    int lin_conv_dim() const { return 2 * lin_key_dim() + lin_val_dim(); }
    int lin_in_all_dim() const { return lin_conv_dim() + lin_val_dim() + 2 * lin_num_v_heads; }
    int lin_v_per_k() const { return (lin_num_k_heads > 0) ? (lin_num_v_heads / lin_num_k_heads) : 1; }
    bool needs_v3() const {
        return norm_add_one != 0 || has_attn_gate != 0 || full_attn_interval > 0 ||
               (rotary_dim > 0 && rotary_dim != head_dim);
    }

    void from_base_and_ext(const LLMModelConfigBase& b, const LLMModelConfigV3Ext* ext = nullptr) {
        vocab_size = b.vocab_size; hidden_size = b.hidden_size; num_layers = b.num_layers;
        num_heads = b.num_heads; num_kv_heads = b.num_kv_heads; head_dim = b.head_dim;
        intermediate_size = b.intermediate_size; max_seq_len = b.max_seq_len;
        rope_theta = b.rope_theta; rms_norm_eps = b.rms_norm_eps;
        tie_word_embeddings = b.tie_word_embeddings; has_qkv_bias = b.has_qkv_bias;
        has_qk_norm = b.has_qk_norm; bos_token_id = b.bos_token_id;
        eos_token_id = b.eos_token_id; pad_token_id = b.pad_token_id;
        if (ext) {
            norm_add_one = ext->norm_add_one; has_attn_gate = ext->has_attn_gate;
            rotary_dim = ext->rotary_dim > 0 ? ext->rotary_dim : head_dim;
            full_attn_interval = ext->full_attn_interval;
            lin_num_k_heads = ext->lin_num_k_heads; lin_num_v_heads = ext->lin_num_v_heads;
            lin_head_k_dim = ext->lin_head_k_dim; lin_head_v_dim = ext->lin_head_v_dim;
            lin_conv_k = ext->lin_conv_k;
        } else {
            norm_add_one = 0; has_attn_gate = 0; rotary_dim = head_dim; full_attn_interval = 0;
            lin_num_k_heads = 0; lin_num_v_heads = 0; lin_head_k_dim = 0; lin_head_v_dim = 0; lin_conv_k = 0;
        }
    }

    LLMModelConfigBase to_base() const {
        return {vocab_size, hidden_size, num_layers, num_heads, num_kv_heads, head_dim,
            intermediate_size, max_seq_len, rope_theta, rms_norm_eps, tie_word_embeddings,
            has_qkv_bias, has_qk_norm, bos_token_id, eos_token_id, pad_token_id};
    }

    LLMModelConfigV3Ext to_ext() const {
        return {norm_add_one, has_attn_gate, eff_rotary_dim(), full_attn_interval,
            lin_num_k_heads, lin_num_v_heads, lin_head_k_dim, lin_head_v_dim, lin_conv_k};
    }
};

static constexpr uint32_t PUFLLM_DTYPE_FP32 = 0u;
static constexpr uint32_t PUFLLM_DTYPE_BF16 = 1u;
static constexpr uint32_t PUFLLM_DTYPE_NF4  = 2u;

struct LLMFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t dtype;      // 0 = fp32, 1 = bf16, 2 = nf4 (4-bit linear weights + bf16 norms/embed)
    uint32_t reserved;
    LLMModelConfigBase cfg;
};

static_assert(sizeof(LLMFileHeader) == 80, "LLMFileHeader must remain 80 bytes for v1/v2/v3 compatibility");
static_assert(sizeof(LLMModelConfigV3Ext) == 36, "LLMModelConfigV3Ext must be 36 bytes");

struct LLMLoRAConfig {
    int   rank = 0;          // 0 = full-weight training, >0 = LoRA
    float alpha = 16.0f;
    int   target_q = 1;
    int   target_k = 1;
    int   target_v = 1;
    int   target_o = 1;
    int   target_gate = 1;
    int   target_up = 1;
    int   target_down = 1;

    float scale() const { return rank > 0 ? (alpha / (float)rank) : 0.0f; }
    bool enabled() const { return rank > 0; }
};

struct LLMTrainConfig {
    int   micro_batch_size = 2;
    int   seq_len = 512;
    int   grad_accum_steps = 8;
    int   total_steps = 200;
    int   warmup_steps = 20;
    int   grad_checkpoint = 1;
    int   keep_layers = -2;        // -2 = follow grad_checkpoint, -1 = auto-fit VRAM, 0..L = store first M layers
    int   use_muon = 0;
    int   qlora = 0;
    int   use_fp8 = 0;
    int   ddp_sim = 0;
    int   ce_chunk_tokens = 512;
    int   use_cudagraphs = 1;
    int   gpus = 1;
    int   seed = 73;
    int   shuffle = 1;
    int   log_interval = 10;
    int   save_interval = 0;
    int   eval_interval = 0;
    float lr = 2e-4f;
    float min_lr_ratio = 0.1f;
    float weight_decay = 0.01f;
    float beta1 = 0.9f;
    float beta2 = 0.95f;
    float eps = 1e-8f;
    float max_grad_norm = 1.0f;
    float muon_lr = 1e-3f;
    float muon_momentum = 0.95f;
    char  backend[32] = "auto";
};

// Simple bump allocator matching PufferLib's static-buffer design (zero runtime cudaMalloc).
struct LLMAllocEntry {
    void** ptr_slot;
    size_t bytes;
};

struct LLMAllocator {
    void* base = nullptr;
    size_t total_bytes = 0;
    LLMAllocEntry* entries = nullptr;
    int count = 0;
    int cap = 0;

    static size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

    template <typename T>
    void reg(T** slot, size_t elems) {
        if (count == cap) {
            cap = cap ? cap * 2 : 64;
            entries = (LLMAllocEntry*)realloc(entries, (size_t)cap * sizeof(LLMAllocEntry));
        }
        size_t bytes = align256(elems * sizeof(T));
        entries[count++] = {(void**)slot, bytes};
        total_bytes += bytes;
    }

    void allocate(bool zero = true) {
        if (total_bytes == 0) return;
        LLM_CUDA_CHECK(cudaMalloc(&base, total_bytes));
        if (zero) {
            LLM_CUDA_CHECK(cudaMemset(base, 0, total_bytes));
            LLM_CUDA_CHECK(cudaStreamSynchronize(0)); // prevent races with cudaStreamNonBlocking!
        }
        char* p = (char*)base;
        for (int i = 0; i < count; i++) {
            *entries[i].ptr_slot = (void*)p;
            p += entries[i].bytes;
        }
    }

    void free_all() {
        if (base) cudaFree(base);
        free(entries);
        base = nullptr;
        entries = nullptr;
        total_bytes = 0;
        count = 0;
        cap = 0;
    }
};
