#pragma once
#include "llm_nf4.cu"
#include "llm_fp8.cu"
#include "llm_deltanet.cu"

// Unified Causal Transformer & Hybrid Linear-Attention LLM
// (Llama-3 / Qwen2.5 / Qwen3 / Qwen3.5 Gated DeltaNet + Gated Partial-RoPE Attn / SmolLM2)
// Supports:
//  - Portable Base (cuBLAS SDPA) and Ampere Fast Path (BF16 FlashAttention-2 d=64/128/256)
//  - Exact Chunkwise WY/UT Gated DeltaNet (C=64) with doc_id packing & analytical backward
//  - Explicit head_dim, partial RoPE, zero-centered RMSNorm (1+w), gated attention output
//  - Optional QKV bias (Qwen2.5), optional QK-Norm gamma (Qwen3/3.5), tied/untied LM head
//  - Per-layer activation checkpointing (grad_checkpoint=1 / --keep-layers)
//  - Chunked fused LM-head Cross-Entropy (never materializes full (B*T, V) logits)

struct LLMLayerWeights {
    llm_t* norm1;       // (H,)
    // Full-attention weights (populated when !cfg.is_linear_layer(l))
    llm_t* w_qkv;       // (qkv_dim, H)  stacked [W_q; W_k; W_v] (nullptr in QLoRA NF4 mode)
    llm_t* b_qkv;       // (qkv_dim,)    optional (Qwen2.5)
    llm_t* q_norm;      // (d,)          optional (Qwen3/3.5)
    llm_t* k_norm;      // (d,)          optional (Qwen3/3.5)
    llm_t* w_o;         // (H, q_dim)    (nullptr in QLoRA NF4 mode)
    // Linear-attention Gated DeltaNet weights (populated when cfg.is_linear_layer(l))
    llm_t* w_in_all;    // (in_all_dim, H) contiguous [w_in_qkv; w_in_z; w_in_ba] (nullptr in QLoRA)
    llm_t* w_in_qkv;    // (conv_dim, H) aliases w_in_all+0
    llm_t* w_in_z;      // (val_dim, H)  aliases w_in_all+conv_dim*H
    llm_t* w_in_ba;     // (2*nv, H)     aliases w_in_all+(conv_dim+val_dim)*H (own alloc in QLoRA)
    llm_t* w_conv1d;    // (conv_dim, 4) causal depthwise conv1d
    float* gdn_A_log;   // (nv,)         always FP32
    float* gdn_dt_bias; // (nv,)         always FP32
    llm_t* gdn_norm;    // (dv,)         standard RMSNormGated weight (NOT 1+w!)
    llm_t* w_out_proj;  // (H, val_dim)  (nullptr in QLoRA NF4 mode)
    // Shared FFN weights
    llm_t* norm2;       // (H,)
    llm_t* w_gate_up;   // (2*F, H)      stacked [W_gate; W_up] (nullptr in QLoRA NF4 mode)
    llm_t* w_down;      // (H, F)        (nullptr in QLoRA NF4 mode)
    // 4-bit NF4 base weights (populated when is_qlora == true)
    LLMNF4Weight q_qkv;
    LLMNF4Weight q_o;
    LLMNF4Weight q_in_qkv;
    LLMNF4Weight q_in_z;
    LLMNF4Weight q_out_proj;
    LLMNF4Weight q_gate_up;
    LLMNF4Weight q_down;
    // Pre-quantized FP8 E4M3 base weights & transposed twins (populated when is_fp8_lora == true)
    LLMFP8Weight fp8_qkv, fp8_o, fp8_in_all, fp8_out_proj, fp8_gate_up, fp8_down;
    LLMFP8Weight fp8_qkv_T, fp8_o_T, fp8_gate_up_T, fp8_down_T;
};

struct LLMLayerGrads {
    float* norm1_f32;   // (H,)
    // Full-attention grads
    float* w_qkv;       // (qkv_dim, H)  FP32 grad accumulation!
    float* b_qkv_f32;   // (qkv_dim,)    optional
    float* q_norm_f32;  // (d,)          optional
    float* k_norm_f32;  // (d,)          optional
    float* w_o;         // (H, q_dim)    FP32 grad accumulation!
    // Linear-attention Gated DeltaNet grads
    float* w_in_all;        // (in_all_dim, H) contiguous [w_in_qkv; w_in_z; w_in_ba]
    float* w_in_qkv;        // (conv_dim, H)   aliases w_in_all+0
    float* w_in_z;          // (val_dim, H)    aliases w_in_all+conv_dim*H
    float* w_in_ba;         // (2*nv, H)       aliases w_in_all+(conv_dim+val_dim)*H
    float* w_conv1d_f32;    // (conv_dim, 4)
    float* gdn_A_log_f32;   // (nv,)
    float* gdn_dt_bias_f32; // (nv,)
    float* gdn_norm_f32;    // (dv,)
    float* w_out_proj;      // (H, val_dim)
    // Shared FFN grads
    float* norm2_f32;   // (H,)
    float* w_gate_up;   // (2*F, H)      FP32 grad accumulation!
    float* w_down;      // (H, F)        FP32 grad accumulation!
};

struct LLMLoRALayer {
    // Full-attention LoRA
    llm_t *Aqkv;        // (3*r, H) fused if target_q && target_k && target_v, else nullptr
    llm_t *Aq, *Bq;     // (r, H), (q_proj_dim, r) (Aq aliases Aqkv+0 when fused)
    llm_t *Ak, *Bk;     // (r, H), (kv_dim, r)     (Ak aliases Aqkv+r*H when fused)
    llm_t *Av, *Bv;     // (r, H), (kv_dim, r)     (Av aliases Aqkv+2*r*H when fused)
    llm_t *Ao, *Bo;     // (r, q_dim), (H, r)
    // Linear-attention Gated DeltaNet LoRA (fused A_in_qkvz = [A_in_qkv; A_in_z]!)
    llm_t *A_in_qkvz;           // (2*r, H) fused [A_in_qkv; A_in_z]
    llm_t *A_in_qkv, *B_in_qkv; // (r, H), (conv_dim, r) (A_in_qkv aliases A_in_qkvz+0)
    llm_t *A_in_z,   *B_in_z;   // (r, H), (val_dim, r)  (A_in_z   aliases A_in_qkvz+r*H)
    llm_t *A_out,    *B_out;    // (r, val_dim), (H, r)
    // Shared FFN LoRA
    llm_t *Agu;         // (2*r, H) fused if target_gate && target_up, else nullptr
    llm_t *Ag, *Bg;     // (r, H), (F, r)       (Ag aliases Agu+0 when fused)
    llm_t *Au, *Bu;     // (r, H), (F, r)       (Au aliases Agu+r*H when fused)
    llm_t *Ad, *Bd;     // (r, F), (H, r)
};

struct LLMLoRAGrads {
    float *Aqkv;
    float *Aq, *Bq;
    float *Ak, *Bk;
    float *Av, *Bv;
    float *Ao, *Bo;
    float *A_in_qkvz;
    float *A_in_qkv, *B_in_qkv;
    float *A_in_z,   *B_in_z;
    float *A_out,    *B_out;
    float *Agu;
    float *Ag, *Bg;
    float *Au, *Bu;
    float *Ad, *Bd;
};

struct LLMLayerActs {
    llm_t* u1;          // (N, H)
    float* inv_rms1;    // (N,)
    // Full-attention activations
    llm_t* qkv;         // (N, qkv_dim)
    llm_t* Q;           // (B, nh, T, d)
    llm_t* K;           // (B, nkv, T, d)
    llm_t* V;           // (B, nkv, T, d)
    float* inv_rms_q;   // (B, nh, T)    optional (Qwen3/3.5)
    float* inv_rms_k;   // (B, nkv, T)   optional (Qwen3/3.5)
    float* lse;         // (B, nh, T)    Ampere FA path
    llm_t* P;           // (B, nh, T, T) Base SDPA path
    llm_t* o_flat;      // (N, q_dim)    pre-gate attention output (needed by FA2 bwd)
    llm_t* attn_gate;   // (N, q_dim)    optional (Qwen3.5 gated attention)
    llm_t* o_gated;     // (N, q_dim)    optional (Qwen3.5 o_flat * sigmoid(attn_gate))
    // Linear-attention Gated DeltaNet activations (fused in_all = [qkv_pre | z | ba]!)
    llm_t* gdn_in_all;   // (N, in_all_dim)
    llm_t* gdn_conv_out; // (N, conv_dim)
    llm_t* gdn_o_normed; // (N, val_dim)
    float* gdn_inv_rms;  // (N * nv,)
    // Shared FFN activations
    llm_t* x_mid;       // (N, H)
    llm_t* u2;          // (N, H)
    float* inv_rms2;    // (N,)
    llm_t* ffn_pre;     // (N, 2*F)
    llm_t* ffn_act;     // (N, F)
    // Cached LoRA intermediate activations X @ A^T (eliminates 100% of LoRA backward recompute!)
    llm_t* lora_h_qkv;  // (N, 3*r)  (for DeltaNet: fused [in_qkv | in_z]: 2*r)
    llm_t* lora_h_o;    // (N, r)    (for DeltaNet: out_proj: r)
    llm_t* lora_h_gu;   // (N, 2*r)
    llm_t* lora_h_d;    // (N, r)
};

struct LLMModel {
    LLMModelConfig cfg{};
    LLMBackend* be = nullptr;

    // Parameters
    LLMAllocator param_alloc;
    LLMAllocator fp8_w_alloc;
    bool is_qlora = false;
    bool use_fp8 = false;
    bool is_fp8_lora = false;
    LLMFP8Context fp8_ctx;
    llm_t* q_dequant_buf[2] = {nullptr, nullptr}; // Double-buffered BF16/FP32 dequant scratch in QLoRA mode
    size_t q_dequant_elems = 0;
    cudaStream_t dq_stream = nullptr;
    cudaEvent_t ev_dq_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_dq_free[2] = {nullptr, nullptr};
    llm_t* embed = nullptr;       // (V, H)
    LLMLayerWeights* layers = nullptr;
    llm_t* final_norm = nullptr;  // (H,)
    llm_t* lm_head = nullptr;     // (V, H) — aliases embed if tie_word_embeddings==1
    float* rope_inv_freq = nullptr; // (head_dim/2,) exact RoPE inverse frequencies (supports Llama-3.1/3.2 scaling!)
    float  h_rope_inv_freq[128] = {};

    // Full-weight Gradients (all FP32 for exact accumulation across grad_accum_steps!)
    LLMAllocator grad_alloc;
    float* d_embed_f32 = nullptr; // (V, H) FP32 accum for scatter + tied lm_head
    float* d_lm_head = nullptr;   // (V, H) FP32 — aliases d_embed_f32 when tied!
    LLMLayerGrads* grads = nullptr;
    float* d_final_norm_f32 = nullptr; // (H,)

    // Optional LoRA Parameters & FP32 Gradients (zero base-grad allocation when active!)
    LLMLoRAConfig lora_cfg{};
    bool bypass_lora = false;     // Toggle true to evaluate frozen ref policy at 0 extra VRAM!
    LLMAllocator lora_param_alloc;
    LLMAllocator lora_grad_alloc;
    LLMLoRALayer* lora = nullptr;
    LLMLoRAGrads* lora_grads = nullptr;
    llm_t* lora_tmp = nullptr;    // (N, 3*r)
    llm_t* lora_dtmp = nullptr;   // (N, 7*r): non-overlapping slots [d:r | gu:2r | o:r | qkv:3r] for dw_stream overlap!

    // Training Activations & Scratch
    LLMAllocator act_alloc;
    int max_B = 0, max_T = 0, ce_chunk = 256;
    bool grad_checkpoint = false;
    bool use_flash_path = false;
    int stored_layers = 0;        // Number of layers [0..stored_layers-1] stored without recompute (0..L)
    int num_act_slots = 0;        // (stored_layers < L) ? (stored_layers + 1) : L

    llm_t** x_in = nullptr;       // [L+1] each (N, H); x_in[L] = pre-final-norm
    llm_t*  h_final = nullptr;    // (N, H) post-final-norm
    float*  inv_rms_final = nullptr; // (N,)
    LLMLayerActs* acts = nullptr; // [num_act_slots]

    // Shared scratch buffers
    float* bwd_D = nullptr;       // (B, nh, T)
    llm_t* tmp_o = nullptr;       // (B, nh, T, d) base path
    llm_t* dP = nullptr;          // (B, nh, T, T) base path
    llm_t* tmp_h = nullptr;       // (N, H)
    llm_t* tmp_qdim = nullptr;    // (N, q_dim)
    llm_t* grad_buf[2] = {};      // ping-pong (N, H)
    llm_t* d_x_mid = nullptr;     // (N, H)
    llm_t* d_ffn_act = nullptr;   // (N, F)
    llm_t* d_ffn_pre = nullptr;   // (N, 2*F)
    llm_t* d_qkv = nullptr;       // (N, qkv_dim)
    llm_t* dQ = nullptr;          // (B, nh, T, d)
    llm_t* dK = nullptr;          // (B, nkv, T, d)
    llm_t* dV = nullptr;          // (B, nkv, T, d)
    llm_t* d_attn_gate = nullptr; // (N, q_dim) optional (Qwen3.5 gated attention)
    // Shared Gated DeltaNet scratch (allocated once when cfg.has_linear_layers())
    LLMGDNChunkScratch gdn_sc;
    int last_lin_layer = -1;
    llm_t* d_gdn_in_all = nullptr;   // (N, in_all_dim) [d_qkv_pre | d_z | d_ba]
    llm_t* d_gdn_conv_out = nullptr; // (N, conv_dim)
    llm_t* d_gdn_o_normed = nullptr; // (N, val_dim)
    llm_t* logits_chunk = nullptr;// (ce_chunk, V)
    llm_t* act_h_chunk = nullptr; // (ce_chunk, H) gathered active hidden states for sparse lm_head
    llm_t* act_dh_chunk = nullptr;// (ce_chunk, H) active d_h_final before scatter into tmp_h
    float* loss_accum = nullptr;  // (1,)

    const LLMNF4Weight& layer_first_q(int l) const {
        return cfg.is_linear_layer(l) ? layers[l].q_in_qkv : layers[l].q_qkv;
    }

    void init_params(const LLMModelConfig& c, LLMBackend* backend, bool qlora = false) {
        cfg = c;
        be = backend;
        is_qlora = qlora;
        LLM_CHECK(cfg.head_dim > 0 && cfg.head_dim % 2 == 0 && cfg.head_dim <= 256,
            "head_dim must be even and <= 256");
        LLM_CHECK(cfg.num_kv_heads > 0 && cfg.num_heads % cfg.num_kv_heads == 0,
            "num_heads must be divisible by num_kv_heads");
        int rot_d = cfg.eff_rotary_dim();
        LLM_CHECK(rot_d > 0 && rot_d % 2 == 0 && rot_d <= cfg.head_dim,
            "rotary_dim must be even and <= head_dim");
        if (cfg.has_linear_layers()) {
            LLM_CHECK(cfg.lin_num_k_heads > 0 && cfg.lin_num_v_heads > 0 &&
                cfg.lin_num_v_heads % cfg.lin_num_k_heads == 0 &&
                cfg.lin_head_k_dim > 0 && cfg.lin_head_k_dim <= 128 &&
                cfg.lin_head_v_dim > 0 && cfg.lin_head_v_dim <= 128 &&
                cfg.lin_conv_k == 4,
                "invalid Gated DeltaNet dimensions (require dk,dv <= 128, nv % nk == 0, conv_k == 4)");
        }

        int L = cfg.num_layers, H = cfg.hidden_size, V = cfg.vocab_size;
        int q_dim = cfg.q_dim(), qkv_dim = cfg.qkv_dim(), F = cfg.intermediate_size, d = cfg.head_dim;
        int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
        int nv = cfg.lin_num_v_heads, dv = cfg.lin_head_v_dim;

        if (is_qlora) {
            LLM_CHECK(H % LLM_NF4_BLOCK == 0 && q_dim % LLM_NF4_BLOCK == 0 && F % LLM_NF4_BLOCK == 0,
                "QLoRA NF4 requires H, q_dim, and intermediate_size to be multiples of 64");
            if (cfg.has_linear_layers()) {
                LLM_CHECK(conv_dim % LLM_NF4_BLOCK == 0 && val_dim % LLM_NF4_BLOCK == 0,
                    "QLoRA NF4 requires DeltaNet conv_dim and val_dim to be multiples of 64");
            }
        }

        layers = (LLMLayerWeights*)calloc(L, sizeof(LLMLayerWeights));
        param_alloc.reg(&embed, (size_t)V * H);
        auto reg_nf4 = [&](LLMNF4Weight& qW, int rows, int cols) {
            qW.rows = rows;
            qW.cols = cols;
            param_alloc.reg(&qW.data, qW.num_bytes());
            param_alloc.reg(&qW.scales, qW.num_blocks());
        };
        for (int l = 0; l < L; l++) {
            param_alloc.reg(&layers[l].norm1, H);
            if (cfg.is_linear_layer(l)) {
                last_lin_layer = l;
                int in_all_dim = cfg.lin_in_all_dim();
                if (is_qlora) {
                    reg_nf4(layers[l].q_in_qkv, conv_dim, H);
                    reg_nf4(layers[l].q_in_z, val_dim, H);
                    param_alloc.reg(&layers[l].w_in_ba, (size_t)(2 * nv) * H);
                } else {
                    param_alloc.reg(&layers[l].w_in_all, (size_t)in_all_dim * H);
                }
                param_alloc.reg(&layers[l].w_conv1d, (size_t)conv_dim * 4);
                param_alloc.reg(&layers[l].gdn_A_log, (size_t)nv);
                param_alloc.reg(&layers[l].gdn_dt_bias, (size_t)nv);
                param_alloc.reg(&layers[l].gdn_norm, (size_t)dv);
                if (is_qlora) {
                    reg_nf4(layers[l].q_out_proj, H, val_dim);
                } else {
                    param_alloc.reg(&layers[l].w_out_proj, (size_t)H * val_dim);
                }
            } else {
                if (is_qlora) {
                    reg_nf4(layers[l].q_qkv, qkv_dim, H);
                } else {
                    param_alloc.reg(&layers[l].w_qkv, (size_t)qkv_dim * H);
                }
                if (cfg.has_qkv_bias) param_alloc.reg(&layers[l].b_qkv, qkv_dim);
                if (cfg.has_qk_norm) {
                    param_alloc.reg(&layers[l].q_norm, d);
                    param_alloc.reg(&layers[l].k_norm, d);
                }
                if (is_qlora) {
                    reg_nf4(layers[l].q_o, H, q_dim);
                } else {
                    param_alloc.reg(&layers[l].w_o, (size_t)H * q_dim);
                }
            }
            param_alloc.reg(&layers[l].norm2, H);
            if (is_qlora) {
                reg_nf4(layers[l].q_gate_up, 2 * F, H);
                reg_nf4(layers[l].q_down, H, F);
            } else {
                param_alloc.reg(&layers[l].w_gate_up, (size_t)2 * F * H);
                param_alloc.reg(&layers[l].w_down, (size_t)H * F);
            }
        }
        param_alloc.reg(&final_norm, H);
        if (!cfg.tie_word_embeddings) {
            param_alloc.reg(&lm_head, (size_t)V * H);
        }
        param_alloc.reg(&rope_inv_freq, (size_t)(rot_d / 2));
        if (is_qlora) {
            size_t max_w = (size_t)qkv_dim * H;
            if ((size_t)2 * F * H > max_w) max_w = (size_t)2 * F * H;
            if ((size_t)H * q_dim > max_w) max_w = (size_t)H * q_dim;
            if ((size_t)H * F > max_w) max_w = (size_t)H * F;
            if (cfg.has_linear_layers()) {
                if ((size_t)conv_dim * H > max_w) max_w = (size_t)conv_dim * H;
                if ((size_t)val_dim * H > max_w) max_w = (size_t)val_dim * H;
                if ((size_t)H * val_dim > max_w) max_w = (size_t)H * val_dim;
            }
            q_dequant_elems = max_w;
            param_alloc.reg(&q_dequant_buf[0], q_dequant_elems);
            param_alloc.reg(&q_dequant_buf[1], q_dequant_elems);
            LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&dq_stream, cudaStreamNonBlocking));
            for (int i = 0; i < 2; i++) {
                LLM_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dq_ready[i], cudaEventDisableTiming));
                LLM_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dq_free[i], cudaEventDisableTiming));
            }
        }
        param_alloc.allocate(true);
        if (!is_qlora && cfg.has_linear_layers()) {
            for (int l = 0; l < L; l++) {
                if (cfg.is_linear_layer(l)) {
                    layers[l].w_in_qkv = layers[l].w_in_all;
                    layers[l].w_in_z   = layers[l].w_in_all + (size_t)conv_dim * H;
                    layers[l].w_in_ba  = layers[l].w_in_all + (size_t)(conv_dim + val_dim) * H;
                }
            }
        }
        if (cfg.tie_word_embeddings) {
            lm_head = embed;
        }
        // Default plain RoPE inv_freq (overwritten by v2/v3 table on load_weights)
        for (int p = 0; p < rot_d / 2; p++) {
            h_rope_inv_freq[p] = powf(cfg.rope_theta, -2.0f * (float)p / (float)rot_d);
        }
        LLM_CUDA_CHECK(cudaMemcpy(rope_inv_freq, h_rope_inv_freq, (size_t)(rot_d / 2) * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Async double-buffered NF4 dequant helpers (CUDA-Graph-capture safe: every fork joins via ev_dq_ready)
    void nf4_prefetch(int slot, const LLMNF4Weight& qW, cudaStream_t main_stream) const {
        LLM_CUDA_CHECK(cudaEventRecord(ev_dq_free[slot], main_stream));
        LLM_CUDA_CHECK(cudaStreamWaitEvent(dq_stream, ev_dq_free[slot], 0));
        launch_llm_nf4_dequant(q_dequant_buf[slot], qW, dq_stream);
        LLM_CUDA_CHECK(cudaEventRecord(ev_dq_ready[slot], dq_stream));
    }

    void nf4_wait(int slot, cudaStream_t main_stream) const {
        LLM_CUDA_CHECK(cudaStreamWaitEvent(main_stream, ev_dq_ready[slot], 0));
    }

    // Unified linear forward/backward dispatch: BF16/FP32 cuBLAS, Block-128 W8A16 FP8-LoRA, dynamic FP8, or 4-bit NF4
    void weight_linear_fwd(const llm_t* X, const llm_t* W, const LLMNF4Weight& qW, llm_t* Y,
            int M, int Out, int In, cudaStream_t stream,
            const LLMFP8Weight* fW = nullptr, int y_row_cap = 0) const {
        (void)y_row_cap;
        if (!is_qlora) {
            if (is_fp8_lora && fW && fW->data) {
                fp8_ctx.linear_w8a16(be, X, *fW, W, Y, M, Out, In, stream);
            } else if (use_fp8) {
                fp8_ctx.linear_fwd_fp8(be, X, W, Y, M, Out, In, stream);
            } else {
                be->linear_fwd(X, W, Y, M, Out, In, stream);
            }
            return;
        }
        if (M <= LLM_NF4_FUSED_MAX_B) {
            launch_llm_nf4_gemv_fwd(Y, X, qW, M, stream);
        } else {
            launch_llm_nf4_dequant(q_dequant_buf[0], qW, stream);
            be->linear_fwd(X, q_dequant_buf[0], Y, M, Out, In, stream);
        }
    }

    // Contiguous trainable FP32 gradient buffer accessor (for single-call DDP AllReduce!)
    float* grad_buffer_base() const {
        if (lora_cfg.enabled()) return (float*)lora_grad_alloc.base;
        return (float*)grad_alloc.base;
    }

    size_t grad_buffer_floats() const {
        if (lora_cfg.enabled()) return lora_grad_alloc.total_bytes / sizeof(float);
        return grad_alloc.total_bytes / sizeof(float);
    }

    void weight_linear_bwd_dx(const llm_t* dY, const llm_t* W, const LLMNF4Weight& qW, llm_t* dX,
            int M, int Out, int In, cudaStream_t stream,
            const LLMFP8Weight* fW_T = nullptr) const {
        (void)fW_T;
        if (!is_qlora) {
            be->linear_bwd_dx(dY, W, dX, M, Out, In, stream);
            return;
        }
        launch_llm_nf4_dequant(q_dequant_buf[0], qW, stream);
        be->linear_bwd_dx(dY, q_dequant_buf[0], dX, M, Out, In, stream);
    }

    // Pre-quantize all frozen base linear layers to Block-128 FP8 E4M3 ONCE for W8A16 decode/rollouts!
    // Zero transposed W^T allocation (saves 3.6 GB VRAM on 4B models) and zero activation quantization!
    void init_fp8_weights(bool need_backward_T = false, size_t min_act_elems = 0) {
        (void)need_backward_T;
        (void)min_act_elems;
        if (is_qlora || is_fp8_lora) return;
        int L = cfg.num_layers, H = cfg.hidden_size, F = cfg.intermediate_size;
        int q_dim = cfg.q_dim(), qkv_dim = cfg.qkv_dim();
        int in_all_dim = cfg.lin_in_all_dim(), val_dim = cfg.lin_val_dim();
        fp8_ctx.hw_fp8 = (be->sm >= 89) && LLM_USE_BF16;

        auto reg_blk = [&](LLMFP8Weight& fW, int rows, int cols) {
            fW.rows = rows; fW.cols = cols;
            if (cols % LLM_FP8_BLK_SIZE == 0) {
                fp8_w_alloc.reg(&fW.data, (size_t)rows * cols);
                fp8_w_alloc.reg(&fW.blk_scales, (size_t)rows * (size_t)(cols / LLM_FP8_BLK_SIZE));
            }
        };
        for (int l = 0; l < L; l++) {
            if (cfg.is_linear_layer(l)) {
                reg_blk(layers[l].fp8_in_all,   in_all_dim, H);
                reg_blk(layers[l].fp8_out_proj, H,          val_dim);
            } else {
                reg_blk(layers[l].fp8_qkv, qkv_dim, H);
                reg_blk(layers[l].fp8_o,   H,       q_dim);
            }
            reg_blk(layers[l].fp8_gate_up, 2 * F,   H);
            reg_blk(layers[l].fp8_down,    H,       F);
        }
        if (fp8_w_alloc.count > 0) {
            fp8_w_alloc.allocate(true);
            for (int l = 0; l < L; l++) {
                if (cfg.is_linear_layer(l)) {
                    if (layers[l].fp8_in_all.data)   LLMFP8Context::quantize_weight_blk128(layers[l].fp8_in_all,   layers[l].w_in_all,   in_all_dim, H,       0);
                    if (layers[l].fp8_out_proj.data) LLMFP8Context::quantize_weight_blk128(layers[l].fp8_out_proj, layers[l].w_out_proj, H,          val_dim, 0);
                } else {
                    if (layers[l].fp8_qkv.data)     LLMFP8Context::quantize_weight_blk128(layers[l].fp8_qkv,     layers[l].w_qkv,     qkv_dim, H,     0);
                    if (layers[l].fp8_o.data)       LLMFP8Context::quantize_weight_blk128(layers[l].fp8_o,       layers[l].w_o,       H,       q_dim, 0);
                }
                if (layers[l].fp8_gate_up.data) LLMFP8Context::quantize_weight_blk128(layers[l].fp8_gate_up, layers[l].w_gate_up, 2 * F,   H,     0);
                if (layers[l].fp8_down.data)    LLMFP8Context::quantize_weight_blk128(layers[l].fp8_down,    layers[l].w_down,    H,       F,     0);
            }
            LLM_CUDA_CHECK(cudaDeviceSynchronize());
        }
        is_fp8_lora = true;
    }

    // Rebase all parameter pointers to an alternate contiguous weight buffer (e.g. frozen ref policy in full-weight GRPO!)
    void rebase_params(void* new_base) {
        char* p = (char*)new_base;
        for (int i = 0; i < param_alloc.count; i++) {
            *(param_alloc.entries[i].ptr_slot) = (void*)p;
            p += param_alloc.entries[i].bytes;
        }
        if (!is_qlora && cfg.has_linear_layers()) {
            int H = cfg.hidden_size, conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
            for (int l = 0; l < cfg.num_layers; l++) {
                if (cfg.is_linear_layer(l)) {
                    layers[l].w_in_qkv = layers[l].w_in_all;
                    layers[l].w_in_z   = layers[l].w_in_all + (size_t)conv_dim * H;
                    layers[l].w_in_ba  = layers[l].w_in_all + (size_t)(conv_dim + val_dim) * H;
                }
            }
        }
        if (cfg.tie_word_embeddings) {
            lm_head = embed;
        }
    }

    static void init_lora_A_kaiming(llm_t* d_A, int r, int in_dim, uint64_t& rng_state) {
        float bound = 1.0f / sqrtf((float)in_dim);
        size_t n = (size_t)r * in_dim;
        llm_t* h = (llm_t*)malloc(n * sizeof(llm_t));
        for (size_t i = 0; i < n; i++) {
            // SplitMix64 deterministic uniform [-bound, +bound]
            rng_state += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng_state;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            float u = (float)((z >> 40) & 0xFFFFFFu) / (float)0x1000000u; // [0, 1)
            h[i] = llm_from_f32((2.0f * u - 1.0f) * bound);
        }
        LLM_CUDA_CHECK(cudaMemcpy(d_A, h, n * sizeof(llm_t), cudaMemcpyHostToDevice));
        free(h);
    }

    void init_lora(const LLMLoRAConfig& lc, uint64_t seed = 73ULL) {
        lora_cfg = lc;
        if (!lora_cfg.enabled()) return;
        int L = cfg.num_layers, H = cfg.hidden_size, F = cfg.intermediate_size;
        int q_dim = cfg.q_dim(), q_proj_dim = cfg.q_proj_dim(), kv_dim = cfg.kv_dim(), r = lora_cfg.rank;
        int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
        bool fused_qkv = (lc.target_q && lc.target_k && lc.target_v);
        bool target_lin_in = (lc.target_q || lc.target_k || lc.target_v);
        bool fused_gu = (lc.target_gate && lc.target_up);
        lora = (LLMLoRALayer*)calloc(L, sizeof(LLMLoRALayer));
        lora_grads = (LLMLoRAGrads*)calloc(L, sizeof(LLMLoRAGrads));
        for (int l = 0; l < L; l++) {
            auto reg_pair = [&](int enabled, llm_t** A, llm_t** B, float** dA, float** dB, int Out, int In) {
                if (!enabled) return;
                lora_param_alloc.reg(A, (size_t)r * In);
                lora_param_alloc.reg(B, (size_t)Out * r);
                lora_grad_alloc.reg(dA, (size_t)r * In);
                lora_grad_alloc.reg(dB, (size_t)Out * r);
            };
            if (cfg.is_linear_layer(l)) {
                if (target_lin_in) {
                    lora_param_alloc.reg(&lora[l].A_in_qkvz, (size_t)2 * r * H);
                    lora_grad_alloc.reg(&lora_grads[l].A_in_qkvz, (size_t)2 * r * H);
                    lora_param_alloc.reg(&lora[l].B_in_qkv, (size_t)conv_dim * r);
                    lora_param_alloc.reg(&lora[l].B_in_z,   (size_t)val_dim * r);
                    lora_grad_alloc.reg(&lora_grads[l].B_in_qkv, (size_t)conv_dim * r);
                    lora_grad_alloc.reg(&lora_grads[l].B_in_z,   (size_t)val_dim * r);
                }
                reg_pair(lc.target_o, &lora[l].A_out, &lora[l].B_out, &lora_grads[l].A_out, &lora_grads[l].B_out, H, val_dim);
            } else {
                if (fused_qkv) {
                    lora_param_alloc.reg(&lora[l].Aqkv, (size_t)3 * r * H);
                    lora_grad_alloc.reg(&lora_grads[l].Aqkv, (size_t)3 * r * H);
                    lora_param_alloc.reg(&lora[l].Bq, (size_t)q_proj_dim * r);
                    lora_param_alloc.reg(&lora[l].Bk, (size_t)kv_dim * r);
                    lora_param_alloc.reg(&lora[l].Bv, (size_t)kv_dim * r);
                    lora_grad_alloc.reg(&lora_grads[l].Bq, (size_t)q_proj_dim * r);
                    lora_grad_alloc.reg(&lora_grads[l].Bk, (size_t)kv_dim * r);
                    lora_grad_alloc.reg(&lora_grads[l].Bv, (size_t)kv_dim * r);
                } else {
                    reg_pair(lc.target_q, &lora[l].Aq, &lora[l].Bq, &lora_grads[l].Aq, &lora_grads[l].Bq, q_proj_dim, H);
                    reg_pair(lc.target_k, &lora[l].Ak, &lora[l].Bk, &lora_grads[l].Ak, &lora_grads[l].Bk, kv_dim, H);
                    reg_pair(lc.target_v, &lora[l].Av, &lora[l].Bv, &lora_grads[l].Av, &lora_grads[l].Bv, kv_dim, H);
                }
                reg_pair(lc.target_o, &lora[l].Ao, &lora[l].Bo, &lora_grads[l].Ao, &lora_grads[l].Bo, H, q_dim);
            }
            if (fused_gu) {
                lora_param_alloc.reg(&lora[l].Agu, (size_t)2 * r * H);
                lora_grad_alloc.reg(&lora_grads[l].Agu, (size_t)2 * r * H);
                lora_param_alloc.reg(&lora[l].Bg, (size_t)F * r);
                lora_param_alloc.reg(&lora[l].Bu, (size_t)F * r);
                lora_grad_alloc.reg(&lora_grads[l].Bg, (size_t)F * r);
                lora_grad_alloc.reg(&lora_grads[l].Bu, (size_t)F * r);
            } else {
                reg_pair(lc.target_gate, &lora[l].Ag, &lora[l].Bg, &lora_grads[l].Ag, &lora_grads[l].Bg, F, H);
                reg_pair(lc.target_up, &lora[l].Au, &lora[l].Bu, &lora_grads[l].Au, &lora_grads[l].Bu, F, H);
            }
            reg_pair(lc.target_down, &lora[l].Ad, &lora[l].Bd, &lora_grads[l].Ad, &lora_grads[l].Bd, H, F);
        }
        lora_param_alloc.allocate(true); // B initialized to exact zero!
        lora_grad_alloc.allocate(true);

        for (int l = 0; l < L; l++) {
            if (cfg.is_linear_layer(l) && lora[l].A_in_qkvz) {
                lora[l].A_in_qkv = lora[l].A_in_qkvz;
                lora[l].A_in_z   = lora[l].A_in_qkvz + (size_t)r * H;
                lora_grads[l].A_in_qkv = lora_grads[l].A_in_qkvz;
                lora_grads[l].A_in_z   = lora_grads[l].A_in_qkvz + (size_t)r * H;
            }
            if (!cfg.is_linear_layer(l) && fused_qkv) {
                lora[l].Aq = lora[l].Aqkv;
                lora[l].Ak = lora[l].Aqkv + (size_t)r * H;
                lora[l].Av = lora[l].Aqkv + (size_t)2 * r * H;
                lora_grads[l].Aq = lora_grads[l].Aqkv;
                lora_grads[l].Ak = lora_grads[l].Aqkv + (size_t)r * H;
                lora_grads[l].Av = lora_grads[l].Aqkv + (size_t)2 * r * H;
            }
            if (fused_gu) {
                lora[l].Ag = lora[l].Agu;
                lora[l].Au = lora[l].Agu + (size_t)r * H;
                lora_grads[l].Ag = lora_grads[l].Agu;
                lora_grads[l].Au = lora_grads[l].Agu + (size_t)r * H;
            }
        }

        uint64_t rng = seed ^ 0xA5A5A5A512345678ULL;
        for (int l = 0; l < L; l++) {
            if (lora[l].A_in_qkv) init_lora_A_kaiming(lora[l].A_in_qkv, r, H, rng);
            if (lora[l].A_in_z)   init_lora_A_kaiming(lora[l].A_in_z,   r, H, rng);
            if (lora[l].A_out)    init_lora_A_kaiming(lora[l].A_out,    r, val_dim, rng);
            if (lora[l].Aq) init_lora_A_kaiming(lora[l].Aq, r, H, rng);
            if (lora[l].Ak) init_lora_A_kaiming(lora[l].Ak, r, H, rng);
            if (lora[l].Av) init_lora_A_kaiming(lora[l].Av, r, H, rng);
            if (lora[l].Ao) init_lora_A_kaiming(lora[l].Ao, r, q_dim, rng);
            if (lora[l].Ag) init_lora_A_kaiming(lora[l].Ag, r, H, rng);
            if (lora[l].Au) init_lora_A_kaiming(lora[l].Au, r, H, rng);
            if (lora[l].Ad) init_lora_A_kaiming(lora[l].Ad, r, F, rng);
        }
    }

    void init_train(int B, int T, int ce_chunk_tokens, bool ckpt, bool alloc_full_grads = true,
            bool enable_fp8 = false, int keep_layers_arg = -2, size_t extra_reserve_bytes = 0) {
        max_B = B;
        max_T = T;
        ce_chunk = ce_chunk_tokens > 0 ? ce_chunk_tokens : 256;
        if (ce_chunk > B * T) ce_chunk = B * T;
        use_flash_path = be->use_ampere_fa && LLM_USE_BF16 && (cfg.head_dim == 64 || cfg.head_dim == 128 || cfg.head_dim == 256);

        int L = cfg.num_layers, H = cfg.hidden_size, V = cfg.vocab_size;
        int nh = cfg.num_heads, nkv = cfg.num_kv_heads, d = cfg.head_dim;
        int q_dim = cfg.q_dim(), qkv_dim = cfg.qkv_dim(), F = cfg.intermediate_size;
        int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim(), in_all_dim = cfg.lin_in_all_dim();
        int nv = cfg.lin_num_v_heads, dk = cfg.lin_head_k_dim, dv = cfg.lin_head_v_dim;
        size_t N = (size_t)B * T;
        if (enable_fp8 && !is_qlora) {
            if (lora_cfg.enabled()) {
                // Block-128 W8A16 FP8 for decode/rollouts (M<=128) + exact BF16 for training (M>128)!
                init_fp8_weights(false);
            } else {
                size_t N_pad = ((N + 15) / 16) * 16;
                size_t max_dim = (size_t)(2 * F > qkv_dim ? 2 * F : qkv_dim);
                if (cfg.has_linear_layers()) {
                    if ((size_t)in_all_dim > max_dim) max_dim = (size_t)in_all_dim;
                    if ((size_t)val_dim > max_dim) max_dim = (size_t)val_dim;
                }
                size_t max_act = (N_pad > 4096 ? N_pad : (size_t)4096) * max_dim;
                size_t max_w = (size_t)qkv_dim * H;
                if ((size_t)2 * F * H > max_w) max_w = (size_t)2 * F * H;
                if ((size_t)H * q_dim > max_w) max_w = (size_t)H * q_dim;
                if ((size_t)H * F > max_w) max_w = (size_t)H * F;
                if (cfg.has_linear_layers()) {
                    if ((size_t)in_all_dim * H > max_w) max_w = (size_t)in_all_dim * H;
                    if ((size_t)H * val_dim > max_w) max_w = (size_t)H * val_dim;
                }
                fp8_ctx.init(be, max_act, max_w);
                use_fp8 = true;
            }
        }

        if (alloc_full_grads) {
            grads = (LLMLayerGrads*)calloc(L, sizeof(LLMLayerGrads));
            grad_alloc.reg(&d_embed_f32, (size_t)V * H);
            if (!cfg.tie_word_embeddings) {
                grad_alloc.reg(&d_lm_head, (size_t)V * H);
            }
            for (int l = 0; l < L; l++) {
                grad_alloc.reg(&grads[l].norm1_f32, H);
                if (cfg.is_linear_layer(l)) {
                    grad_alloc.reg(&grads[l].w_in_all, (size_t)in_all_dim * H);
                    grad_alloc.reg(&grads[l].w_conv1d_f32, (size_t)conv_dim * 4);
                    grad_alloc.reg(&grads[l].gdn_A_log_f32, (size_t)nv);
                    grad_alloc.reg(&grads[l].gdn_dt_bias_f32, (size_t)nv);
                    grad_alloc.reg(&grads[l].gdn_norm_f32, (size_t)dv);
                    grad_alloc.reg(&grads[l].w_out_proj, (size_t)H * val_dim);
                } else {
                    grad_alloc.reg(&grads[l].w_qkv, (size_t)qkv_dim * H);
                    if (cfg.has_qkv_bias) grad_alloc.reg(&grads[l].b_qkv_f32, qkv_dim);
                    if (cfg.has_qk_norm) {
                        grad_alloc.reg(&grads[l].q_norm_f32, d);
                        grad_alloc.reg(&grads[l].k_norm_f32, d);
                    }
                    grad_alloc.reg(&grads[l].w_o, (size_t)H * q_dim);
                }
                grad_alloc.reg(&grads[l].norm2_f32, H);
                grad_alloc.reg(&grads[l].w_gate_up, (size_t)2 * F * H);
                grad_alloc.reg(&grads[l].w_down, (size_t)H * F);
            }
            grad_alloc.reg(&d_final_norm_f32, H);
            grad_alloc.allocate(true);
            for (int l = 0; l < L; l++) {
                if (cfg.is_linear_layer(l)) {
                    grads[l].w_in_qkv = grads[l].w_in_all;
                    grads[l].w_in_z   = grads[l].w_in_all + (size_t)conv_dim * H;
                    grads[l].w_in_ba  = grads[l].w_in_all + (size_t)(conv_dim + val_dim) * H;
                }
            }
            if (cfg.tie_word_embeddings) {
                d_lm_head = d_embed_f32;
            }
        }

        // Initialize shared Gated DeltaNet chunk scratch ONCE before measuring free VRAM!
        if (cfg.has_linear_layers()) {
            gdn_sc.init(B, T, nv, dk, dv, true);
        }

        // Compute exact per-layer activation slot size so --keep-layers=-1 (auto) fits VRAM safely!
        auto a256 = [](size_t bytes) { return LLMAllocator::align256(bytes); };
        size_t common_act =
            a256(N * H * sizeof(llm_t)) * 3 + a256(N * sizeof(float)) * 2 +
            a256(N * 2 * F * sizeof(llm_t)) + a256(N * F * sizeof(llm_t));
        if (lora_cfg.enabled()) {
            int r = lora_cfg.rank;
            common_act += a256(N * 3 * r * sizeof(llm_t)) + a256(N * r * sizeof(llm_t)) * 2 + a256(N * 2 * r * sizeof(llm_t));
        }
        size_t full_act = common_act +
            a256(N * qkv_dim * sizeof(llm_t)) +
            a256((size_t)B * nh * T * d * sizeof(llm_t)) +
            a256((size_t)B * nkv * T * d * sizeof(llm_t)) * 2 +
            (cfg.has_qk_norm ? (a256((size_t)B * nh * T * sizeof(float)) + a256((size_t)B * nkv * T * sizeof(float))) : 0) +
            (use_flash_path ? a256((size_t)B * nh * T * sizeof(float)) : a256((size_t)B * nh * T * T * sizeof(llm_t))) +
            a256(N * q_dim * sizeof(llm_t)) +
            (cfg.has_attn_gate ? (a256(N * q_dim * sizeof(llm_t)) * 2) : 0);
        size_t lin_act = common_act + (cfg.has_linear_layers() ? (
            a256(N * in_all_dim * sizeof(llm_t)) +
            a256(N * conv_dim * sizeof(llm_t)) +
            a256(N * val_dim * sizeof(llm_t)) +
            a256(N * (size_t)nv * sizeof(float))) : 0);
        size_t bytes_per_layer_act = cfg.has_linear_layers()
            ? ((size_t)cfg.num_full_layers() * full_act + (size_t)cfg.num_linear_layers() * lin_act) / (size_t)L
            : full_act;

        if (keep_layers_arg == -2) {
            stored_layers = ckpt ? 0 : L;
        } else if (keep_layers_arg == -1) {
            size_t free_vram = 0, total_vram = 0;
            cudaMemGetInfo(&free_vram, &total_vram);
            size_t fixed_act_bytes =
                a256(N * H * sizeof(llm_t)) * (size_t)(L + 6) +
                a256(N * sizeof(float)) +
                (use_flash_path ? a256((size_t)B * nh * T * sizeof(float))
                                : (a256((size_t)B * nh * T * d * sizeof(llm_t)) + a256((size_t)B * nh * T * T * sizeof(llm_t)))) +
                a256(N * q_dim * sizeof(llm_t)) * (cfg.has_attn_gate ? 2 : 1) +
                a256(N * F * sizeof(llm_t)) +
                a256(N * 2 * F * sizeof(llm_t)) + a256(N * qkv_dim * sizeof(llm_t)) +
                a256((size_t)B * nh * T * d * sizeof(llm_t)) + a256((size_t)B * nkv * T * d * sizeof(llm_t)) * 2 +
                (cfg.has_linear_layers() ? (a256(N * in_all_dim * sizeof(llm_t)) + a256(N * conv_dim * sizeof(llm_t)) + a256(N * val_dim * sizeof(llm_t))) : 0) +
                a256((size_t)ce_chunk * V * sizeof(llm_t)) + a256((size_t)ce_chunk * H * sizeof(llm_t)) * 2 +
                (lora_cfg.enabled() ? a256(N * 10 * lora_cfg.rank * sizeof(llm_t)) : 0);
            size_t opt_est_bytes = lora_cfg.enabled()
                ? (lora_param_alloc.total_bytes * (LLM_USE_BF16 ? 6ull : 3ull))
                : (param_alloc.total_bytes * (LLM_USE_BF16 ? 6ull : 3ull));
            size_t safety_bytes = 2200ull * 1024ull * 1024ull; // 2.2 GB headroom (avoids WDDM/WSL2 paging!)
            size_t overhead = fixed_act_bytes + opt_est_bytes + safety_bytes + extra_reserve_bytes;
            size_t avail = (free_vram > overhead) ? (free_vram - overhead) : 0;
            if ((size_t)L * bytes_per_layer_act <= avail) {
                stored_layers = L;
            } else {
                size_t slots = bytes_per_layer_act > 0 ? (avail / bytes_per_layer_act) : 1;
                stored_layers = (slots > 1) ? (int)(slots - 1) : 0;
            }
        } else {
            stored_layers = keep_layers_arg;
        }
        if (stored_layers < 0) stored_layers = 0;
        if (stored_layers >= L - 1) stored_layers = L; // L-1 and L both need L slots, so L-1 gets zero recompute!
        grad_checkpoint = (stored_layers < L);
        num_act_slots = (stored_layers < L) ? (stored_layers + 1) : L;

        x_in = (llm_t**)calloc(L + 1, sizeof(llm_t*));
        for (int l = 0; l <= L; l++) {
            act_alloc.reg(&x_in[l], N * H);
        }
        act_alloc.reg(&h_final, N * H);
        act_alloc.reg(&inv_rms_final, N);

        acts = (LLMLayerActs*)calloc(num_act_slots, sizeof(LLMLayerActs));
        for (int s = 0; s < num_act_slots; s++) {
            bool is_shared_slot = (s == stored_layers && stored_layers < L);
            bool need_full = is_shared_slot || !cfg.is_linear_layer(s);
            bool need_lin  = cfg.has_linear_layers() && (is_shared_slot || cfg.is_linear_layer(s));
            act_alloc.reg(&acts[s].u1, N * H);
            act_alloc.reg(&acts[s].inv_rms1, N);
            if (need_full) {
                act_alloc.reg(&acts[s].qkv, N * qkv_dim);
                act_alloc.reg(&acts[s].Q, (size_t)B * nh * T * d);
                act_alloc.reg(&acts[s].K, (size_t)B * nkv * T * d);
                act_alloc.reg(&acts[s].V, (size_t)B * nkv * T * d);
                if (cfg.has_qk_norm) {
                    act_alloc.reg(&acts[s].inv_rms_q, (size_t)B * nh * T);
                    act_alloc.reg(&acts[s].inv_rms_k, (size_t)B * nkv * T);
                }
                if (use_flash_path) {
                    act_alloc.reg(&acts[s].lse, (size_t)B * nh * T);
                } else {
                    act_alloc.reg(&acts[s].P, (size_t)B * nh * T * T);
                }
                act_alloc.reg(&acts[s].o_flat, N * q_dim);
                if (cfg.has_attn_gate) {
                    act_alloc.reg(&acts[s].attn_gate, N * q_dim);
                    act_alloc.reg(&acts[s].o_gated, N * q_dim);
                }
            }
            if (need_lin) {
                act_alloc.reg(&acts[s].gdn_in_all, N * in_all_dim);
                act_alloc.reg(&acts[s].gdn_conv_out, N * conv_dim);
                act_alloc.reg(&acts[s].gdn_o_normed, N * val_dim);
                act_alloc.reg(&acts[s].gdn_inv_rms, N * (size_t)nv);
            }
            act_alloc.reg(&acts[s].x_mid, N * H);
            act_alloc.reg(&acts[s].u2, N * H);
            act_alloc.reg(&acts[s].inv_rms2, N);
            act_alloc.reg(&acts[s].ffn_pre, N * 2 * F);
            act_alloc.reg(&acts[s].ffn_act, N * F);
            if (lora_cfg.enabled()) {
                int r = lora_cfg.rank;
                act_alloc.reg(&acts[s].lora_h_qkv, N * 3 * r);
                act_alloc.reg(&acts[s].lora_h_o,   N * r);
                act_alloc.reg(&acts[s].lora_h_gu,  N * 2 * r);
                act_alloc.reg(&acts[s].lora_h_d,   N * r);
            }
        }

        if (use_flash_path) {
            act_alloc.reg(&bwd_D, (size_t)B * nh * T);
        } else {
            act_alloc.reg(&tmp_o, (size_t)B * nh * T * d);
            act_alloc.reg(&dP, (size_t)B * nh * T * T);
        }
        act_alloc.reg(&tmp_h, N * H);
        act_alloc.reg(&tmp_qdim, N * q_dim);
        act_alloc.reg(&grad_buf[0], N * H);
        act_alloc.reg(&grad_buf[1], N * H);
        act_alloc.reg(&d_x_mid, N * H);
        act_alloc.reg(&d_ffn_act, N * F);
        act_alloc.reg(&d_ffn_pre, N * 2 * F);
        act_alloc.reg(&d_qkv, N * qkv_dim);
        act_alloc.reg(&dQ, (size_t)B * nh * T * d);
        act_alloc.reg(&dK, (size_t)B * nkv * T * d);
        act_alloc.reg(&dV, (size_t)B * nkv * T * d);
        if (cfg.has_attn_gate) {
            act_alloc.reg(&d_attn_gate, N * q_dim);
        }
        if (cfg.has_linear_layers()) {
            act_alloc.reg(&d_gdn_in_all, N * in_all_dim);
            act_alloc.reg(&d_gdn_conv_out, N * conv_dim);
            act_alloc.reg(&d_gdn_o_normed, N * val_dim);
        }
        act_alloc.reg(&logits_chunk, (size_t)ce_chunk * V);
        act_alloc.reg(&act_h_chunk, (size_t)ce_chunk * H);
        act_alloc.reg(&act_dh_chunk, (size_t)ce_chunk * H);
        act_alloc.reg(&loss_accum, 1);
        if (lora_cfg.enabled()) {
            act_alloc.reg(&lora_tmp, N * 3 * lora_cfg.rank);
            act_alloc.reg(&lora_dtmp, N * 7 * lora_cfg.rank);
        }
        act_alloc.allocate(true);
    }

    void zero_grads(cudaStream_t stream) {
        if (grad_alloc.base && grad_alloc.total_bytes > 0) {
            LLM_CUDA_CHECK(cudaMemsetAsync(grad_alloc.base, 0, grad_alloc.total_bytes, stream));
        }
        if (lora_grad_alloc.base && lora_grad_alloc.total_bytes > 0) {
            LLM_CUDA_CHECK(cudaMemsetAsync(lora_grad_alloc.base, 0, lora_grad_alloc.total_bytes, stream));
        }
    }

    // Write current weights (merging LoRA adapters into base weights on-the-fly if enabled!) to .pufllm v2/v3.
    static void write_gpu_tensor(FILE* fp, const llm_t* d_ptr, size_t elems) {
        llm_t* h = (llm_t*)malloc(elems * sizeof(llm_t));
        LLM_CHECK(h != nullptr, "malloc failed in write_gpu_tensor");
        LLM_CUDA_CHECK(cudaMemcpy(h, d_ptr, elems * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_FWRITE(h, sizeof(llm_t), elems, fp);
        free(h);
    }

    static void write_gpu_f32_tensor(FILE* fp, const float* d_ptr, size_t elems) {
        float* h = (float*)malloc(elems * sizeof(float));
        LLM_CHECK(h != nullptr, "malloc failed in write_gpu_f32_tensor");
        LLM_CUDA_CHECK(cudaMemcpy(h, d_ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_FWRITE(h, sizeof(float), elems, fp);
        free(h);
    }

    void save_weights(const char* path) {
        FILE* fp = fopen(path, "wb");
        LLM_CHECK(fp != nullptr, "failed to open output .pufllm");
        bool is_v3 = cfg.needs_v3();
        LLMFileHeader hdr{};
        hdr.magic = PUFLLM_MAGIC;
        hdr.version = is_v3 ? PUFLLM_VERSION : PUFLLM_VERSION_V2;
        hdr.dtype = LLM_USE_BF16 ? 1u : 0u;
        hdr.cfg = cfg.to_base();
        LLM_FWRITE(&hdr, sizeof(hdr), 1, fp);
        if (is_v3) {
            LLMModelConfigV3Ext ext = cfg.to_ext();
            LLM_FWRITE(&ext, sizeof(ext), 1, fp);
        }
        int rot_d = cfg.eff_rotary_dim();
        LLM_FWRITE(h_rope_inv_freq, sizeof(float), (size_t)(rot_d / 2), fp);

        int L = cfg.num_layers, H = cfg.hidden_size, V = cfg.vocab_size;
        int q_dim = cfg.q_dim(), q_proj_dim = cfg.q_proj_dim(), kv_dim = cfg.kv_dim(), qkv_dim = cfg.qkv_dim();
        int F = cfg.intermediate_size, d = cfg.head_dim;
        int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
        int nv = cfg.lin_num_v_heads, dv = cfg.lin_head_v_dim;

        // Allocate small merge scratch if LoRA or QLoRA is enabled
        llm_t* merge_buf = nullptr;
        size_t max_w = (size_t)qkv_dim * H;
        if ((size_t)2 * F * H > max_w) max_w = (size_t)2 * F * H;
        if ((size_t)H * q_dim > max_w) max_w = (size_t)H * q_dim;
        if ((size_t)H * F > max_w) max_w = (size_t)H * F;
        if (cfg.has_linear_layers()) {
            if ((size_t)conv_dim * H > max_w) max_w = (size_t)conv_dim * H;
            if ((size_t)val_dim * H > max_w) max_w = (size_t)val_dim * H;
            if ((size_t)H * val_dim > max_w) max_w = (size_t)H * val_dim;
        }
        if (lora_cfg.enabled() && !is_qlora) {
            LLM_CUDA_CHECK(cudaMalloc(&merge_buf, max_w * sizeof(llm_t)));
        } else if (is_qlora) {
            merge_buf = q_dequant_buf[0];
        }

        auto write_merged_slice = [&](const llm_t* base_w, const LLMNF4Weight& qW, int total_rows, int cols,
                llm_t* A0, llm_t* B0, int r0, int off0,
                llm_t* A1, llm_t* B1, int r1, int off1,
                llm_t* A2, llm_t* B2, int r2, int off2) {
            size_t elems = (size_t)total_rows * cols;
            if (is_qlora) {
                launch_llm_nf4_dequant(merge_buf, qW, 0);
            } else {
                if (!lora_cfg.enabled() || (!A0 && !A1 && !A2)) {
                    write_gpu_tensor(fp, base_w, elems);
                    return;
                }
                LLM_CUDA_CHECK(cudaMemcpy(merge_buf, base_w, elems * sizeof(llm_t), cudaMemcpyDeviceToDevice));
            }
            if (lora_cfg.enabled()) {
                int r = lora_cfg.rank;
                float sc = lora_cfg.scale();
                if (A0 && B0) be->gemm(false, false, r0, cols, r, B0, A0, merge_buf + (size_t)off0 * cols, 0, sc, 1.0f);
                if (A1 && B1) be->gemm(false, false, r1, cols, r, B1, A1, merge_buf + (size_t)off1 * cols, 0, sc, 1.0f);
                if (A2 && B2) be->gemm(false, false, r2, cols, r, B2, A2, merge_buf + (size_t)off2 * cols, 0, sc, 1.0f);
            }
            LLM_CUDA_CHECK(cudaDeviceSynchronize());
            write_gpu_tensor(fp, merge_buf, elems);
        };

        write_gpu_tensor(fp, embed, (size_t)V * H);
        for (int l = 0; l < L; l++) {
            write_gpu_tensor(fp, layers[l].norm1, H);
            if (cfg.is_linear_layer(l)) {
                write_merged_slice(layers[l].w_in_qkv, layers[l].q_in_qkv, conv_dim, H,
                    lora ? lora[l].A_in_qkv : nullptr, lora ? lora[l].B_in_qkv : nullptr, conv_dim, 0,
                    nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0);
                write_merged_slice(layers[l].w_in_z, layers[l].q_in_z, val_dim, H,
                    lora ? lora[l].A_in_z : nullptr, lora ? lora[l].B_in_z : nullptr, val_dim, 0,
                    nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0);
                write_gpu_tensor(fp, layers[l].w_in_ba, (size_t)(2 * nv) * H);
                write_gpu_tensor(fp, layers[l].w_conv1d, (size_t)conv_dim * 4);
                write_gpu_f32_tensor(fp, layers[l].gdn_A_log, (size_t)nv);
                write_gpu_f32_tensor(fp, layers[l].gdn_dt_bias, (size_t)nv);
                write_gpu_tensor(fp, layers[l].gdn_norm, (size_t)dv);
                write_merged_slice(layers[l].w_out_proj, layers[l].q_out_proj, H, val_dim,
                    lora ? lora[l].A_out : nullptr, lora ? lora[l].B_out : nullptr, H, 0,
                    nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0);
            } else {
                write_merged_slice(layers[l].w_qkv, layers[l].q_qkv, qkv_dim, H,
                    lora ? lora[l].Aq : nullptr, lora ? lora[l].Bq : nullptr, q_proj_dim, 0,
                    lora ? lora[l].Ak : nullptr, lora ? lora[l].Bk : nullptr, kv_dim, q_proj_dim,
                    lora ? lora[l].Av : nullptr, lora ? lora[l].Bv : nullptr, kv_dim, q_proj_dim + kv_dim);
                if (cfg.has_qkv_bias) write_gpu_tensor(fp, layers[l].b_qkv, qkv_dim);
                if (cfg.has_qk_norm) {
                    write_gpu_tensor(fp, layers[l].q_norm, d);
                    write_gpu_tensor(fp, layers[l].k_norm, d);
                }
                write_merged_slice(layers[l].w_o, layers[l].q_o, H, q_dim,
                    lora ? lora[l].Ao : nullptr, lora ? lora[l].Bo : nullptr, H, 0,
                    nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0);
            }
            write_gpu_tensor(fp, layers[l].norm2, H);
            write_merged_slice(layers[l].w_gate_up, layers[l].q_gate_up, 2 * F, H,
                lora ? lora[l].Ag : nullptr, lora ? lora[l].Bg : nullptr, F, 0,
                lora ? lora[l].Au : nullptr, lora ? lora[l].Bu : nullptr, F, F,
                nullptr, nullptr, 0, 0);
            write_merged_slice(layers[l].w_down, layers[l].q_down, H, F,
                lora ? lora[l].Ad : nullptr, lora ? lora[l].Bd : nullptr, H, 0,
                nullptr, nullptr, 0, 0, nullptr, nullptr, 0, 0);
        }
        write_gpu_tensor(fp, final_norm, H);
        if (!cfg.tie_word_embeddings) {
            write_gpu_tensor(fp, lm_head, (size_t)V * H);
        }
        if (merge_buf && !is_qlora) cudaFree(merge_buf);
        fclose(fp);
    }

    // Load weights from .pufllm flat binary file (v1, v2, or v3 written by llm/tools/hf_export.py).
    static LLMModelConfig read_header(const char* path, uint32_t* out_dtype = nullptr) {
        FILE* fp = fopen(path, "rb");
        LLM_CHECK(fp != nullptr, "failed to open .pufllm file");
        LLMFileHeader hdr{};
        LLM_FREAD(&hdr, sizeof(hdr), 1, fp);
        LLM_CHECK(hdr.magic == PUFLLM_MAGIC, "bad PUFLLM magic");
        LLM_CHECK(hdr.version == PUFLLM_VERSION_V1 || hdr.version == PUFLLM_VERSION_V2 || hdr.version == PUFLLM_VERSION,
            "unsupported PUFLLM version");
        LLMModelConfig out{};
        if (hdr.version >= PUFLLM_VERSION) {
            LLMModelConfigV3Ext ext{};
            LLM_FREAD(&ext, sizeof(ext), 1, fp);
            out.from_base_and_ext(hdr.cfg, &ext);
        } else {
            out.from_base_and_ext(hdr.cfg, nullptr);
        }
        fclose(fp);
        if (out_dtype) *out_dtype = hdr.dtype;
        return out;
    }

    static void read_f32_tensor_to_gpu(FILE* fp, float* dst, size_t elems) {
        float* host_f = (float*)malloc(elems * sizeof(float));
        LLM_CHECK(host_f != nullptr, "malloc failed in read_f32_tensor_to_gpu");
        LLM_FREAD(host_f, sizeof(float), elems, fp);
        LLM_CUDA_CHECK(cudaMemcpy(dst, host_f, elems * sizeof(float), cudaMemcpyHostToDevice));
        free(host_f);
    }

    static void read_tensor_to_gpu(FILE* fp, llm_t* dst, size_t elems, uint32_t file_dtype) {
        if (file_dtype == 0) {
            float* host_f = (float*)malloc(elems * sizeof(float));
            LLM_CHECK(host_f != nullptr, "malloc failed in read_tensor_to_gpu");
            LLM_FREAD(host_f, sizeof(float), elems, fp);
            if constexpr (!LLM_USE_BF16) {
                LLM_CUDA_CHECK(cudaMemcpy(dst, host_f, elems * sizeof(llm_t), cudaMemcpyHostToDevice));
            } else {
                llm_t* host_b = (llm_t*)malloc(elems * sizeof(llm_t));
                LLM_CHECK(host_b != nullptr, "malloc failed in read_tensor_to_gpu");
                for (size_t i = 0; i < elems; i++) host_b[i] = llm_from_f32(host_f[i]);
                LLM_CUDA_CHECK(cudaMemcpy(dst, host_b, elems * sizeof(llm_t), cudaMemcpyHostToDevice));
                free(host_b);
            }
            free(host_f);
        } else {
            uint16_t* host_u = (uint16_t*)malloc(elems * sizeof(uint16_t));
            LLM_CHECK(host_u != nullptr, "malloc failed in read_tensor_to_gpu");
            LLM_FREAD(host_u, sizeof(uint16_t), elems, fp);
            if constexpr (LLM_USE_BF16) {
                LLM_CUDA_CHECK(cudaMemcpy(dst, host_u, elems * sizeof(llm_t), cudaMemcpyHostToDevice));
            } else {
                float* host_f = (float*)malloc(elems * sizeof(float));
                LLM_CHECK(host_f != nullptr, "malloc failed in read_tensor_to_gpu");
                for (size_t i = 0; i < elems; i++) {
                    __nv_bfloat16 b;
                    memcpy(&b, &host_u[i], 2);
                    host_f[i] = __bfloat162float(b);
                }
                LLM_CUDA_CHECK(cudaMemcpy(dst, host_f, elems * sizeof(float), cudaMemcpyHostToDevice));
                free(host_f);
            }
            free(host_u);
        }
    }

    void load_weights(const char* path) {
        FILE* fp = fopen(path, "rb");
        LLM_CHECK(fp != nullptr, "failed to open .pufllm file");
        LLMFileHeader hdr{};
        LLM_FREAD(&hdr, sizeof(hdr), 1, fp);
        LLM_CHECK(hdr.magic == PUFLLM_MAGIC, "bad PUFLLM magic");
        LLM_CHECK(hdr.version == PUFLLM_VERSION_V1 || hdr.version == PUFLLM_VERSION_V2 || hdr.version == PUFLLM_VERSION,
            "unsupported PUFLLM version");
        LLMModelConfig fcfg{};
        if (hdr.version >= PUFLLM_VERSION) {
            LLMModelConfigV3Ext ext{};
            LLM_FREAD(&ext, sizeof(ext), 1, fp);
            fcfg.from_base_and_ext(hdr.cfg, &ext);
        } else {
            fcfg.from_base_and_ext(hdr.cfg, nullptr);
        }
        // Verify loaded checkpoint config matches initialized model dimensions
        LLM_CHECK(fcfg.vocab_size == cfg.vocab_size && fcfg.hidden_size == cfg.hidden_size &&
            fcfg.num_layers == cfg.num_layers && fcfg.num_heads == cfg.num_heads &&
            fcfg.num_kv_heads == cfg.num_kv_heads && fcfg.head_dim == cfg.head_dim &&
            fcfg.intermediate_size == cfg.intermediate_size &&
            fcfg.tie_word_embeddings == cfg.tie_word_embeddings &&
            fcfg.has_qkv_bias == cfg.has_qkv_bias && fcfg.has_qk_norm == cfg.has_qk_norm &&
            fcfg.norm_add_one == cfg.norm_add_one && fcfg.has_attn_gate == cfg.has_attn_gate &&
            fcfg.eff_rotary_dim() == cfg.eff_rotary_dim() &&
            fcfg.full_attn_interval == cfg.full_attn_interval &&
            fcfg.lin_num_k_heads == cfg.lin_num_k_heads && fcfg.lin_num_v_heads == cfg.lin_num_v_heads &&
            fcfg.lin_head_k_dim == cfg.lin_head_k_dim && fcfg.lin_head_v_dim == cfg.lin_head_v_dim,
            "loaded .pufllm header config does not match model config");
        uint32_t fd = hdr.dtype;
        LLM_CHECK(fd == PUFLLM_DTYPE_FP32 || fd == PUFLLM_DTYPE_BF16 || fd == PUFLLM_DTYPE_NF4,
            "unsupported .pufllm dtype");
        LLM_CHECK(fd != PUFLLM_DTYPE_NF4 || is_qlora,
            "NF4 .pufllm requires init_params(..., qlora=true) / --qlora=1");
        uint32_t nonlin_fd = (fd == PUFLLM_DTYPE_NF4) ? PUFLLM_DTYPE_BF16 : fd;

        int L = cfg.num_layers, H = cfg.hidden_size, V = cfg.vocab_size;
        int q_dim = cfg.q_dim(), qkv_dim = cfg.qkv_dim(), F = cfg.intermediate_size, d = cfg.head_dim;
        int rot_d = cfg.eff_rotary_dim();
        int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
        int nv = cfg.lin_num_v_heads, dv = cfg.lin_head_v_dim;

        if (hdr.version >= PUFLLM_VERSION_V2) {
            LLM_FREAD(h_rope_inv_freq, sizeof(float), (size_t)(rot_d / 2), fp);
        } else {
            for (int p = 0; p < rot_d / 2; p++) {
                h_rope_inv_freq[p] = powf(cfg.rope_theta, -2.0f * (float)p / (float)rot_d);
            }
        }
        LLM_CUDA_CHECK(cudaMemcpy(rope_inv_freq, h_rope_inv_freq, (size_t)(rot_d / 2) * sizeof(float), cudaMemcpyHostToDevice));

        auto read_linear_weight = [&](llm_t* w_dst, const LLMNF4Weight& q_dst, size_t elems) {
            if (!is_qlora) {
                read_tensor_to_gpu(fp, w_dst, elems, fd);
                return;
            }
            if (fd == PUFLLM_DTYPE_NF4) {
                size_t nb = q_dst.num_bytes(), ns = q_dst.num_blocks();
                uint8_t* hd = (uint8_t*)malloc(nb);
                float* hs = (float*)malloc(ns * sizeof(float));
                LLM_CHECK(hd && hs, "malloc failed reading NF4 weight");
                LLM_FREAD(hd, 1, nb, fp);
                LLM_FREAD(hs, sizeof(float), ns, fp);
                LLM_CUDA_CHECK(cudaMemcpy(q_dst.data, hd, nb, cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(q_dst.scales, hs, ns * sizeof(float), cudaMemcpyHostToDevice));
                free(hd); free(hs);
            } else {
                // Stream 1 matrix into shared q_dequant_buf[0] and quantize directly into 4-bit NF4 on GPU!
                read_tensor_to_gpu(fp, q_dequant_buf[0], elems, fd);
                launch_llm_nf4_quantize(q_dst, q_dequant_buf[0], 0);
                LLM_CUDA_CHECK(cudaStreamSynchronize(0));
            }
        };

        read_tensor_to_gpu(fp, embed, (size_t)V * H, nonlin_fd);
        for (int l = 0; l < L; l++) {
            read_tensor_to_gpu(fp, layers[l].norm1, H, nonlin_fd);
            if (cfg.is_linear_layer(l)) {
                read_linear_weight(layers[l].w_in_qkv, layers[l].q_in_qkv, (size_t)conv_dim * H);
                read_linear_weight(layers[l].w_in_z, layers[l].q_in_z, (size_t)val_dim * H);
                read_tensor_to_gpu(fp, layers[l].w_in_ba, (size_t)(2 * nv) * H, nonlin_fd);
                read_tensor_to_gpu(fp, layers[l].w_conv1d, (size_t)conv_dim * 4, nonlin_fd);
                read_f32_tensor_to_gpu(fp, layers[l].gdn_A_log, (size_t)nv);
                read_f32_tensor_to_gpu(fp, layers[l].gdn_dt_bias, (size_t)nv);
                read_tensor_to_gpu(fp, layers[l].gdn_norm, (size_t)dv, nonlin_fd);
                read_linear_weight(layers[l].w_out_proj, layers[l].q_out_proj, (size_t)H * val_dim);
            } else {
                read_linear_weight(layers[l].w_qkv, layers[l].q_qkv, (size_t)qkv_dim * H);
                if (cfg.has_qkv_bias) read_tensor_to_gpu(fp, layers[l].b_qkv, qkv_dim, nonlin_fd);
                if (cfg.has_qk_norm) {
                    read_tensor_to_gpu(fp, layers[l].q_norm, d, nonlin_fd);
                    read_tensor_to_gpu(fp, layers[l].k_norm, d, nonlin_fd);
                }
                read_linear_weight(layers[l].w_o, layers[l].q_o, (size_t)H * q_dim);
            }
            read_tensor_to_gpu(fp, layers[l].norm2, H, nonlin_fd);
            read_linear_weight(layers[l].w_gate_up, layers[l].q_gate_up, (size_t)2 * F * H);
            read_linear_weight(layers[l].w_down, layers[l].q_down, (size_t)H * F);
        }
        read_tensor_to_gpu(fp, final_norm, H, nonlin_fd);
        if (!cfg.tie_word_embeddings) {
            read_tensor_to_gpu(fp, lm_head, (size_t)V * H, nonlin_fd);
        }
        fclose(fp);
    }

    // Cached-activation LoRA forward & backward (eliminates 100% of LoRA backward recompute,
    // and fuses Q/K/V and Gate/Up A-projections into wider 3r / 2r GEMMs -> 33 vs 49 GEMMs/layer!)
    void lora_single_fwd(const llm_t* X, const llm_t* A, const llm_t* B, llm_t* H_cache, llm_t* Y,
            int M, int Out, int In, int ld_Y, int col_off, cudaStream_t stream) {
        if (!A || !B || bypass_lora) return;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        llm_t* hbuf = H_cache ? H_cache : lora_tmp;
        be->gemm_ex(false, true, M, r, In, X, In, A, In, hbuf, r, stream, 1.0f, 0.0f);
        be->gemm_ex(false, true, M, Out, r, hbuf, r, B, r, Y + col_off, ld_Y, stream, sc, 1.0f);
    }

    void lora_single_bwd(const llm_t* dY, const llm_t* X, const llm_t* H_cache,
            const llm_t* A, const llm_t* B, float* dA, float* dB, llm_t* dX, llm_t* dtmp,
            int M, int Out, int In, int ld_dY, int col_off, bool need_dx, cudaStream_t stream) {
        if (!A || !B || bypass_lora) return;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        const llm_t* hbuf = H_cache;
        if (!hbuf) {
            be->gemm_ex(false, true, M, r, In, X, In, A, In, lora_tmp, r, stream, 1.0f, 0.0f);
            hbuf = lora_tmp;
        }
        // FP32 dB runs concurrently on dw_stream while main stream computes dH & dX!
        be->dw_fork(stream);
        be->gemm_ex_dw_f32out(true, false, Out, r, M, dY + col_off, ld_dY, hbuf, r, dB, r, stream, sc, 1.0f);
        be->gemm_ex(false, false, M, r, Out, dY + col_off, ld_dY, B, r, dtmp, r, stream, sc, 0.0f);
        be->dw_fork(stream);
        be->gemm_ex_dw_f32out(true, false, r, In, M, dtmp, r, X, In, dA, In, stream, 1.0f, 1.0f);
        if (need_dx) {
            be->gemm_ex(false, false, M, In, r, dtmp, r, A, In, dX, In, stream, 1.0f, 1.0f);
        }
    }

    void lora_qkv_fwd(const llm_t* X, const LLMLoRALayer& lo, llm_t* H_qkv, llm_t* Y_qkv,
            int M, int H, int q_dim, int kv_dim, cudaStream_t stream) {
        if (bypass_lora) return;
        int qkv_dim = q_dim + 2 * kv_dim;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        if (lo.Aqkv) {
            llm_t* hbuf = H_qkv ? H_qkv : lora_tmp;
            be->gemm_ex(false, true, M, 3 * r, H, X, H, lo.Aqkv, H, hbuf, 3 * r, stream, 1.0f, 0.0f);
            be->gemm_ex(false, true, M, q_dim,  r, hbuf + 0,     3 * r, lo.Bq, r, Y_qkv + 0,              qkv_dim, stream, sc, 1.0f);
            be->gemm_ex(false, true, M, kv_dim, r, hbuf + r,     3 * r, lo.Bk, r, Y_qkv + q_dim,          qkv_dim, stream, sc, 1.0f);
            be->gemm_ex(false, true, M, kv_dim, r, hbuf + 2 * r, 3 * r, lo.Bv, r, Y_qkv + q_dim + kv_dim, qkv_dim, stream, sc, 1.0f);
        } else {
            lora_single_fwd(X, lo.Aq, lo.Bq, H_qkv ? H_qkv : nullptr, Y_qkv, M, q_dim,  H, qkv_dim, 0,              stream);
            lora_single_fwd(X, lo.Ak, lo.Bk, nullptr,                 Y_qkv, M, kv_dim, H, qkv_dim, q_dim,          stream);
            lora_single_fwd(X, lo.Av, lo.Bv, nullptr,                 Y_qkv, M, kv_dim, H, qkv_dim, q_dim + kv_dim, stream);
        }
    }

    void lora_qkv_bwd(const llm_t* dY_qkv, const llm_t* X, const llm_t* H_qkv,
            const LLMLoRALayer& lo, LLMLoRAGrads& dlo, llm_t* dX, llm_t* dtmp,
            int M, int H, int q_dim, int kv_dim, bool need_dx, cudaStream_t stream) {
        if (bypass_lora) return;
        int qkv_dim = q_dim + 2 * kv_dim;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        if (lo.Aqkv) {
            const llm_t* hbuf = H_qkv;
            if (!hbuf) {
                be->gemm_ex(false, true, M, 3 * r, H, X, H, lo.Aqkv, H, lora_tmp, 3 * r, stream, 1.0f, 0.0f);
                hbuf = lora_tmp;
            }
            // FP32 dBq, dBk, dBv run concurrently on dw_stream!
            be->dw_fork(stream);
            be->gemm_ex_dw_f32out(true, false, q_dim,  r, M, dY_qkv + 0,              qkv_dim, hbuf + 0,     3 * r, dlo.Bq, r, stream, sc, 1.0f);
            be->gemm_ex_dw_f32out(true, false, kv_dim, r, M, dY_qkv + q_dim,          qkv_dim, hbuf + r,     3 * r, dlo.Bk, r, stream, sc, 1.0f);
            be->gemm_ex_dw_f32out(true, false, kv_dim, r, M, dY_qkv + q_dim + kv_dim, qkv_dim, hbuf + 2 * r, 3 * r, dlo.Bv, r, stream, sc, 1.0f);
            // dH_qkv (M, 3*r) packed directly into dedicated dtmp slice
            be->gemm_ex(false, false, M, r, q_dim,  dY_qkv + 0,              qkv_dim, lo.Bq, r, dtmp + 0,     3 * r, stream, sc, 0.0f);
            be->gemm_ex(false, false, M, r, kv_dim, dY_qkv + q_dim,          qkv_dim, lo.Bk, r, dtmp + r,     3 * r, stream, sc, 0.0f);
            be->gemm_ex(false, false, M, r, kv_dim, dY_qkv + q_dim + kv_dim, qkv_dim, lo.Bv, r, dtmp + 2 * r, 3 * r, stream, sc, 0.0f);
            // Fused FP32 dAqkv on dw_stream concurrent with fused dX on main stream!
            be->dw_fork(stream);
            be->gemm_ex_dw_f32out(true, false, 3 * r, H, M, dtmp, 3 * r, X, H, dlo.Aqkv, H, stream, 1.0f, 1.0f);
            if (need_dx) {
                be->gemm_ex(false, false, M, H, 3 * r, dtmp, 3 * r, lo.Aqkv, H, dX, H, stream, 1.0f, 1.0f);
            }
        } else {
            lora_single_bwd(dY_qkv, X, nullptr, lo.Aq, lo.Bq, dlo.Aq, dlo.Bq, dX, dtmp,         M, q_dim,  H, qkv_dim, 0,              need_dx, stream);
            lora_single_bwd(dY_qkv, X, nullptr, lo.Ak, lo.Bk, dlo.Ak, dlo.Bk, dX, dtmp + M * r, M, kv_dim, H, qkv_dim, q_dim,          need_dx, stream);
            lora_single_bwd(dY_qkv, X, nullptr, lo.Av, lo.Bv, dlo.Av, dlo.Bv, dX, dtmp + 2*M*r, M, kv_dim, H, qkv_dim, q_dim + kv_dim, need_dx, stream);
        }
    }

    void lora_gu_fwd(const llm_t* X, const LLMLoRALayer& lo, llm_t* H_gu, llm_t* Y_gu,
            int M, int H, int F, cudaStream_t stream) {
        if (bypass_lora) return;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        if (lo.Agu) {
            llm_t* hbuf = H_gu ? H_gu : lora_tmp;
            be->gemm_ex(false, true, M, 2 * r, H, X, H, lo.Agu, H, hbuf, 2 * r, stream, 1.0f, 0.0f);
            be->gemm_ex(false, true, M, F, r, hbuf + 0, 2 * r, lo.Bg, r, Y_gu + 0, 2 * F, stream, sc, 1.0f);
            be->gemm_ex(false, true, M, F, r, hbuf + r, 2 * r, lo.Bu, r, Y_gu + F, 2 * F, stream, sc, 1.0f);
        } else {
            lora_single_fwd(X, lo.Ag, lo.Bg, nullptr, Y_gu, M, F, H, 2 * F, 0, stream);
            lora_single_fwd(X, lo.Au, lo.Bu, nullptr, Y_gu, M, F, H, 2 * F, F, stream);
        }
    }

    void lora_gu_bwd(const llm_t* dY_gu, const llm_t* X, const llm_t* H_gu,
            const LLMLoRALayer& lo, LLMLoRAGrads& dlo, llm_t* dX, llm_t* dtmp,
            int M, int H, int F, cudaStream_t stream) {
        if (bypass_lora) return;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        if (lo.Agu) {
            const llm_t* hbuf = H_gu;
            if (!hbuf) {
                be->gemm_ex(false, true, M, 2 * r, H, X, H, lo.Agu, H, lora_tmp, 2 * r, stream, 1.0f, 0.0f);
                hbuf = lora_tmp;
            }
            be->dw_fork(stream);
            be->gemm_ex_dw_f32out(true, false, F, r, M, dY_gu + 0, 2 * F, hbuf + 0, 2 * r, dlo.Bg, r, stream, sc, 1.0f);
            be->gemm_ex_dw_f32out(true, false, F, r, M, dY_gu + F, 2 * F, hbuf + r, 2 * r, dlo.Bu, r, stream, sc, 1.0f);
            be->gemm_ex(false, false, M, r, F, dY_gu + 0, 2 * F, lo.Bg, r, dtmp + 0, 2 * r, stream, sc, 0.0f);
            be->gemm_ex(false, false, M, r, F, dY_gu + F, 2 * F, lo.Bu, r, dtmp + r, 2 * r, stream, sc, 0.0f);
            be->dw_fork(stream);
            be->gemm_ex_dw_f32out(true, false, 2 * r, H, M, dtmp, 2 * r, X, H, dlo.Agu, H, stream, 1.0f, 1.0f);
            be->gemm_ex(false, false, M, H, 2 * r, dtmp, 2 * r, lo.Agu, H, dX, H, stream, 1.0f, 1.0f);
        } else {
            lora_single_bwd(dY_gu, X, nullptr, lo.Ag, lo.Bg, dlo.Ag, dlo.Bg, dX, dtmp,         M, F, H, 2 * F, 0, true, stream);
            lora_single_bwd(dY_gu, X, nullptr, lo.Au, lo.Bu, dlo.Au, dlo.Bu, dX, dtmp + M * r, M, F, H, 2 * F, F, true, stream);
        }
    }

    void lora_gdn_in_fwd(const llm_t* X, const LLMLoRALayer& lo, llm_t* H_in, llm_t* Y_all,
            int M, int H, int conv_dim, int val_dim, int in_all_dim, cudaStream_t stream) {
        if (bypass_lora) return;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        if (lo.A_in_qkvz) {
            llm_t* hbuf = H_in ? H_in : lora_tmp;
            be->gemm_ex(false, true, M, 2 * r, H, X, H, lo.A_in_qkvz, H, hbuf, 2 * r, stream, 1.0f, 0.0f);
            be->gemm_ex(false, true, M, conv_dim, r, hbuf + 0, 2 * r, lo.B_in_qkv, r, Y_all + 0,        in_all_dim, stream, sc, 1.0f);
            be->gemm_ex(false, true, M, val_dim,  r, hbuf + r, 2 * r, lo.B_in_z,   r, Y_all + conv_dim, in_all_dim, stream, sc, 1.0f);
        } else {
            lora_single_fwd(X, lo.A_in_qkv, lo.B_in_qkv, nullptr, Y_all, M, conv_dim, H, in_all_dim, 0,        stream);
            lora_single_fwd(X, lo.A_in_z,   lo.B_in_z,   nullptr, Y_all, M, val_dim,  H, in_all_dim, conv_dim, stream);
        }
    }

    void lora_gdn_in_bwd(const llm_t* dY_all, const llm_t* X, const llm_t* H_in,
            const LLMLoRALayer& lo, LLMLoRAGrads& dlo, llm_t* dX, llm_t* dtmp,
            int M, int H, int conv_dim, int val_dim, int in_all_dim, bool need_dx, cudaStream_t stream) {
        if (bypass_lora) return;
        int r = lora_cfg.rank;
        float sc = lora_cfg.scale();
        if (lo.A_in_qkvz) {
            const llm_t* hbuf = H_in;
            if (!hbuf) {
                be->gemm_ex(false, true, M, 2 * r, H, X, H, lo.A_in_qkvz, H, lora_tmp, 2 * r, stream, 1.0f, 0.0f);
                hbuf = lora_tmp;
            }
            be->dw_fork(stream);
            be->gemm_ex_dw_f32out(true, false, conv_dim, r, M, dY_all + 0,        in_all_dim, hbuf + 0, 2 * r, dlo.B_in_qkv, r, stream, sc, 1.0f);
            be->gemm_ex_dw_f32out(true, false, val_dim,  r, M, dY_all + conv_dim, in_all_dim, hbuf + r, 2 * r, dlo.B_in_z,   r, stream, sc, 1.0f);
            be->gemm_ex(false, false, M, r, conv_dim, dY_all + 0,        in_all_dim, lo.B_in_qkv, r, dtmp + 0, 2 * r, stream, sc, 0.0f);
            be->gemm_ex(false, false, M, r, val_dim,  dY_all + conv_dim, in_all_dim, lo.B_in_z,   r, dtmp + r, 2 * r, stream, sc, 0.0f);
            be->dw_fork(stream);
            be->gemm_ex_dw_f32out(true, false, 2 * r, H, M, dtmp, 2 * r, X, H, dlo.A_in_qkvz, H, stream, 1.0f, 1.0f);
            if (need_dx) {
                be->gemm_ex(false, false, M, H, 2 * r, dtmp, 2 * r, lo.A_in_qkvz, H, dX, H, stream, 1.0f, 1.0f);
            }
        } else {
            lora_single_bwd(dY_all, X, nullptr, lo.A_in_qkv, lo.B_in_qkv, dlo.A_in_qkv, dlo.B_in_qkv, dX, dtmp,               M, conv_dim, H, in_all_dim, 0,        need_dx, stream);
            lora_single_bwd(dY_all, X, nullptr, lo.A_in_z,   lo.B_in_z,   dlo.A_in_z,   dlo.B_in_z,   dX, dtmp + (size_t)M*r, M, val_dim,  H, in_all_dim, conv_dim, need_dx, stream);
        }
    }

    // Forward a single Transformer / Gated DeltaNet layer l, populating act slot `a` and writing output to `x_out`.
    // In QLoRA mode with M > LLM_NF4_FUSED_MAX_B, overlaps NF4 dequant on dq_stream with GEMMs & attention!
    void layer_forward(int l, const llm_t* x_cur, llm_t* x_out, LLMLayerActs& a,
            int B, int T, cudaStream_t stream,
            const int* doc_ids_d = nullptr, const int* pos_ids_d = nullptr,
            bool qkv_prefetched = false, const LLMNF4Weight* next_q_first = nullptr,
            bool save_gdn_ckpt = false) {
        int H = cfg.hidden_size, nh = cfg.num_heads, nkv = cfg.num_kv_heads, d = cfg.head_dim;
        int q_dim = cfg.q_dim(), q_proj_dim = cfg.q_proj_dim(), kv_dim = cfg.kv_dim(), qkv_dim = cfg.qkv_dim();
        int F = cfg.intermediate_size, group = cfg.group_size();
        int N = B * T;
        float scale = 1.0f / sqrtf((float)d);
        LLMLayerWeights& w = layers[l];
        bool do_lora = lora_cfg.enabled() && !bypass_lora;
        bool async_nf4 = is_qlora && (N > LLM_NF4_FUSED_MAX_B);

        if (async_nf4 && !qkv_prefetched) {
            nf4_prefetch(0, layer_first_q(l), stream);
        }

        // 1. Pre-Attention RMSNorm (overlaps with first NF4 dequant!)
        launch_llm_rmsnorm_fwd(a.u1, a.inv_rms1, x_cur, w.norm1, N, H, cfg.rms_norm_eps, stream, cfg.norm_add_one);

        if (cfg.is_linear_layer(l)) {
            // 2-4 (Linear Attention): Qwen3.5 Gated DeltaNet with fused w_in_all + BF16-TC chunk scan!
            int nk = cfg.lin_num_k_heads, nv = cfg.lin_num_v_heads;
            int dk = cfg.lin_head_k_dim, dv = cfg.lin_head_v_dim;
            int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim(), in_all_dim = cfg.lin_in_all_dim();
            int T_pad = ((T + LLM_GDN_CHUNK - 1) / LLM_GDN_CHUNK) * LLM_GDN_CHUNK;
            llm_t* gdn_z_ptr  = a.gdn_in_all + conv_dim;
            llm_t* gdn_ba_ptr = a.gdn_in_all + conv_dim + val_dim;

            if (async_nf4) {
                nf4_wait(0, stream);
                nf4_prefetch(1, w.q_in_z, stream);
                be->gemm_ex(false, true, N, conv_dim, H, a.u1, H, q_dequant_buf[0], H, a.gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                nf4_wait(1, stream);
                be->gemm_ex(false, true, N, val_dim, H, a.u1, H, q_dequant_buf[1], H, gdn_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                nf4_prefetch(1, w.q_out_proj, stream);
                be->gemm_ex(false, true, N, 2 * nv, H, a.u1, H, w.w_in_ba, H, gdn_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
            } else if (is_qlora) {
                launch_llm_nf4_dequant(q_dequant_buf[0], w.q_in_qkv, stream);
                be->gemm_ex(false, true, N, conv_dim, H, a.u1, H, q_dequant_buf[0], H, a.gdn_in_all, in_all_dim, stream, 1.0f, 0.0f);
                launch_llm_nf4_dequant(q_dequant_buf[0], w.q_in_z, stream);
                be->gemm_ex(false, true, N, val_dim, H, a.u1, H, q_dequant_buf[0], H, gdn_z_ptr, in_all_dim, stream, 1.0f, 0.0f);
                be->gemm_ex(false, true, N, 2 * nv, H, a.u1, H, w.w_in_ba, H, gdn_ba_ptr, in_all_dim, stream, 1.0f, 0.0f);
            } else {
                weight_linear_fwd(a.u1, w.w_in_all, w.q_in_qkv, a.gdn_in_all, N, in_all_dim, H, stream, &w.fp8_in_all);
            }
            if (do_lora) {
                lora_gdn_in_fwd(a.u1, lora[l], a.lora_h_qkv, a.gdn_in_all, N, H, conv_dim, val_dim, in_all_dim, stream);
            }

            llm_gdn_conv1d_silu_fwd_kernel<<<llm_grid((long)N * conv_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                a.gdn_conv_out, a.gdn_in_all, w.w_conv1d, doc_ids_d, B, T, conv_dim, in_all_dim);

            launch_llm_gdn_chunk_fwd(be, gdn_sc, a.gdn_conv_out, gdn_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                doc_ids_d, B, T, nk, nv, dk, dv, save_gdn_ckpt, nullptr, stream, in_all_dim);

            llm_gdn_rmsnorm_gated_fwd_from_chunk_kernel<<<(N * nv + 7) / 8, 256, 0, stream>>>(
                a.gdn_o_normed, a.gdn_inv_rms, gdn_sc.O, gdn_z_ptr, w.gdn_norm, B, T, T_pad, nv, dv, cfg.rms_norm_eps, in_all_dim);

            if (async_nf4) {
                nf4_wait(1, stream);
                nf4_prefetch(0, w.q_gate_up, stream);
                be->linear_fwd(a.gdn_o_normed, q_dequant_buf[1], tmp_h, N, H, val_dim, stream);
            } else {
                weight_linear_fwd(a.gdn_o_normed, w.w_out_proj, w.q_out_proj, tmp_h, N, H, val_dim, stream, &w.fp8_out_proj);
            }
            if (do_lora) {
                lora_single_fwd(a.gdn_o_normed, lora[l].A_out, lora[l].B_out, a.lora_h_o, tmp_h, N, H, val_dim, H, 0, stream);
            }
            launch_llm_add_rmsnorm_fwd(a.x_mid, a.u2, a.inv_rms2, x_cur, tmp_h, w.norm2, N, H, cfg.rms_norm_eps, stream, cfg.norm_add_one);
        } else {
            // 2. QKV linear (+ optional fused LoRA on q/k/v) + fused bias + optional QK-Norm + partial/full RoPE
            if (async_nf4) {
                nf4_wait(0, stream);
                nf4_prefetch(1, w.q_o, stream); // overlaps q_o dequant with QKV GEMM + LoRA + QKV prep + FA2!
                be->linear_fwd(a.u1, q_dequant_buf[0], a.qkv, N, qkv_dim, H, stream);
            } else {
                weight_linear_fwd(a.u1, w.w_qkv, w.q_qkv, a.qkv, N, qkv_dim, H, stream, &w.fp8_qkv);
            }
            if (do_lora) {
                lora_qkv_fwd(a.u1, lora[l], a.lora_h_qkv, a.qkv, N, H, q_proj_dim, kv_dim, stream);
            }
            int warps_per_blk = 8;
            llm_qkv_prep_fwd_kernel<<<(B * nh * T + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
                a.Q, a.K, a.V,
                cfg.has_qk_norm ? a.inv_rms_q : nullptr,
                cfg.has_qk_norm ? a.inv_rms_k : nullptr,
                a.qkv, w.b_qkv, w.q_norm, w.k_norm, rope_inv_freq, pos_ids_d,
                B, T, nh, nkv, d, cfg.rms_norm_eps, 0,
                cfg.has_attn_gate ? a.attn_gate : nullptr, cfg.eff_rotary_dim(), cfg.norm_add_one);

            // 3. Causal Self-Attention (Ampere FA2 fast path OR Portable Base cuBLAS SDPA)
#if !defined(LLM_PRECISION_FLOAT)
            if (use_flash_path) {
                launch_llm_flash_fwd(a.o_flat, a.lse, a.Q, a.K, a.V, doc_ids_d, B, nh, nkv, T, d, scale, stream);
            } else
#endif
            {
                long long s_td = (long long)T * d;
                long long s_tt = (long long)T * T;
                int BKV = B * nkv;
                for (int g = 0; g < group; g++) {
                    be->gemm_strided_batched(false, true, T, T, d,
                        a.Q + (long)g * s_td, (long long)group * s_td,
                        a.K, s_td,
                        dP + (long)g * s_tt, (long long)group * s_tt,
                        BKV, stream, scale, 0.0f);
                }
                llm_causal_softmax_fwd_kernel<<<(B * nh * T + 7) / 8, 256, 0, stream>>>(
                    a.P, dP, doc_ids_d, B, nh, T);
                for (int g = 0; g < group; g++) {
                    be->gemm_strided_batched(false, false, T, d, T,
                        a.P + (long)g * s_tt, (long long)group * s_tt,
                        a.V, s_td,
                        tmp_o + (long)g * s_td, (long long)group * s_td,
                        BKV, stream, 1.0f, 0.0f);
                }
                llm_heads_to_flat_kernel<<<llm_grid((long)N * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                    a.o_flat, tmp_o, B, nh, T, d);
            }

            const llm_t* o_in = a.o_flat;
            if (cfg.has_attn_gate) {
                llm_attn_gate_fwd_kernel<<<llm_grid((long)N * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                    a.o_gated, a.o_flat, a.attn_gate, (long)N * q_dim);
                o_in = a.o_gated;
            }

            // 4. Output projection (+ optional LoRA o) + fused residual add & Pre-FFN RMSNorm
            if (async_nf4) {
                nf4_wait(1, stream);
                nf4_prefetch(0, w.q_gate_up, stream); // overlaps q_gate_up dequant with O GEMM + LoRA + AddRMSNorm!
                be->linear_fwd(o_in, q_dequant_buf[1], tmp_h, N, H, q_dim, stream);
            } else {
                weight_linear_fwd(o_in, w.w_o, w.q_o, tmp_h, N, H, q_dim, stream, &w.fp8_o);
            }
            if (do_lora) {
                lora_single_fwd(o_in, lora[l].Ao, lora[l].Bo, a.lora_h_o, tmp_h, N, H, q_dim, H, 0, stream);
            }
            launch_llm_add_rmsnorm_fwd(a.x_mid, a.u2, a.inv_rms2, x_cur, tmp_h, w.norm2, N, H, cfg.rms_norm_eps, stream, cfg.norm_add_one);
        }

        // 5. SwiGLU FFN (+ optional fused LoRA gate/up/down) + residual add
        if (async_nf4) {
            nf4_wait(0, stream);
            nf4_prefetch(1, w.q_down, stream); // overlaps q_down dequant with GateUp GEMM + LoRA + SwiGLU!
            be->linear_fwd(a.u2, q_dequant_buf[0], a.ffn_pre, N, 2 * F, H, stream);
        } else {
            weight_linear_fwd(a.u2, w.w_gate_up, w.q_gate_up, a.ffn_pre, N, 2 * F, H, stream, &w.fp8_gate_up);
        }
        if (do_lora) {
            lora_gu_fwd(a.u2, lora[l], a.lora_h_gu, a.ffn_pre, N, H, F, stream);
        }
        llm_swiglu_fwd_kernel<<<llm_swiglu_grid(N, F), LLM_BLOCK_SIZE, 0, stream>>>(
            a.ffn_act, a.ffn_pre, N, F);
        if (async_nf4) {
            nf4_wait(1, stream);
            if (next_q_first) nf4_prefetch(0, *next_q_first, stream); // overlaps next layer first weight with Down GEMM + Add!
            be->linear_fwd(a.ffn_act, q_dequant_buf[1], tmp_h, N, H, F, stream);
        } else {
            weight_linear_fwd(a.ffn_act, w.w_down, w.q_down, tmp_h, N, H, F, stream, &w.fp8_down);
        }
        if (do_lora) {
            lora_single_fwd(a.ffn_act, lora[l].Ad, lora[l].Bd, a.lora_h_d, tmp_h, N, H, F, H, 0, stream);
        }
        llm_add_tensors_kernel<<<llm_vec8_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
            x_out, a.x_mid, tmp_h, (long)N * H);
    }

    // Shared forward pass through Embeddings, L Transformer layers, and Final RMSNorm -> h_final.
    // Static (B, T) tensor shapes -> 100% CUDA-Graph capturable as `fwd_layers_exec`!
    void layers_forward(const int* tokens_d, int B, int T, cudaStream_t stream,
            const int* doc_ids_d = nullptr, const int* pos_ids_d = nullptr) {
        LLM_CHECK(B <= max_B && T <= max_T, "layers_forward batch/seq exceeds initialized max_B/max_T");
        int L = cfg.num_layers, H = cfg.hidden_size, N = B * T;
        bool async_nf4 = is_qlora && (N > LLM_NF4_FUSED_MAX_B);

        if (async_nf4 && L > 0) {
            nf4_prefetch(0, layer_first_q(0), stream);
        }
        llm_embed_fwd_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
            x_in[0], embed, tokens_d, N, H);

        for (int l = 0; l < L; l++) {
            int slot = (l < stored_layers) ? l : stored_layers;
            const LLMNF4Weight* next_q = (async_nf4 && l + 1 < L) ? &layer_first_q(l + 1) : nullptr;
            layer_forward(l, x_in[l], x_in[l + 1], acts[slot], B, T, stream, doc_ids_d, pos_ids_d,
                async_nf4, next_q, l == last_lin_layer);
        }

        launch_llm_rmsnorm_fwd(h_final, inv_rms_final, x_in[L], final_norm, N, H, cfg.rms_norm_eps, stream, cfg.norm_add_one);
    }

    // Sparse active-token LM-Head + Cross-Entropy (+ backward scatter into tmp_h and FP32 d_lm_head).
    // Computes lm_head ONLY on the `n_act` tokens with mask > 0 (100% mathematically equivalent to full lm_head!).
    void lm_head_ce_active(const int* active_idx_d, const int* active_tgt_d, const float* active_msk_d,
            int n_act, int N, float grad_scale_val, const float* grad_scale_d, bool do_bwd, cudaStream_t stream) {
        int H = cfg.hidden_size, V = cfg.vocab_size;
        if (do_bwd) {
            LLM_CUDA_CHECK(cudaMemsetAsync(tmp_h, 0, (size_t)N * H * sizeof(llm_t), stream));
        }
        if (n_act <= 0) return;
        for (int c = 0; c < n_act; c += ce_chunk) {
            int cn = (c + ce_chunk <= n_act) ? ce_chunk : (n_act - c);
            llm_gather_rows_kernel<<<cn, 256, 0, stream>>>(act_h_chunk, h_final, active_idx_d + c, cn, H);
            be->linear_fwd(act_h_chunk, lm_head, logits_chunk, cn, V, H, stream);
            llm_ce_chunk_kernel<<<cn, 512, 0, stream>>>(
                logits_chunk, active_tgt_d + c, active_msk_d ? (active_msk_d + c) : nullptr,
                loss_accum, cn, V, grad_scale_val, grad_scale_d, do_bwd);
            if (do_bwd) {
                be->linear_bwd_dx(logits_chunk, lm_head, act_dh_chunk, cn, V, H, stream);
                llm_scatter_rows_kernel<<<cn, 256, 0, stream>>>(tmp_h, act_dh_chunk, active_idx_d + c, cn, H);
                if (d_lm_head) {
                    be->linear_bwd_dw(logits_chunk, act_h_chunk, d_lm_head, cn, V, H, stream, 1.0f, 1.0f);
                }
            }
        }
    }

    // Shared reverse pass from tmp_h (= d_h_final) through Final RMSNorm, L layers, and Embeddings.
    // Reused identically by SFT (eager & CUDA-Graph-captured) and GRPO!
    void layers_backward(const int* tokens_d, int B, int T, cudaStream_t stream,
            const int* doc_ids_d = nullptr, const int* pos_ids_d = nullptr) {
        int L = cfg.num_layers, H = cfg.hidden_size;
        int nh = cfg.num_heads, nkv = cfg.num_kv_heads, d = cfg.head_dim;
        int q_dim = cfg.q_dim(), q_proj_dim = cfg.q_proj_dim(), kv_dim = cfg.kv_dim(), qkv_dim = cfg.qkv_dim();
        int F = cfg.intermediate_size, group = cfg.group_size();
        int N = B * T;
        float scale = 1.0f / sqrtf((float)d);
        bool async_nf4 = is_qlora && (N > LLM_NF4_FUSED_MAX_B);

        // Final RMSNorm backward: tmp_h -> grad_buf[0]
        // Overlap first layer's q_down dequant with Final RMSNorm backward!
        bool down_prefetched = false;
        if (async_nf4 && L > 0) {
            nf4_prefetch(1, layers[L - 1].q_down, stream);
            down_prefetched = true;
        }
        launch_llm_rmsnorm_bwd(grad_buf[0], d_final_norm_f32, tmp_h, x_in[L], final_norm,
            inv_rms_final, nullptr, N, H, stream, cfg.norm_add_one);

        bool do_full = (grads != nullptr);
        bool do_lora = lora_cfg.enabled() && !bypass_lora;
        int r = lora_cfg.rank;
        llm_t* dtmp_d   = lora_dtmp;
        llm_t* dtmp_gu  = lora_dtmp ? (lora_dtmp + (size_t)N * r) : nullptr;
        llm_t* dtmp_o   = lora_dtmp ? (lora_dtmp + (size_t)N * 3 * r) : nullptr;
        llm_t* dtmp_qkv = lora_dtmp ? (lora_dtmp + (size_t)N * 4 * r) : nullptr;
        int ping = 0;
        for (int l = L - 1; l >= 0; l--) {
            int slot = (l < stored_layers) ? l : stored_layers;
            LLMLayerActs& a = acts[slot];
            LLMLayerWeights& w = layers[l];
            // Layer L-1 already sits in acts[stored_layers] from layers_forward -> skip recompute for l == L-1!
            bool need_recompute = (l >= stored_layers && l < L - 1);
            if (need_recompute) {
                layer_forward(l, x_in[l], tmp_h, a, B, T, stream, doc_ids_d, pos_ids_d, false, nullptr, true);
                // After layer_forward with async_nf4, q_dequant_buf[1] ALREADY holds w.q_down!
            }

            llm_t* g_cur = grad_buf[ping];
            llm_t* g_nxt = grad_buf[1 - ping];

            // FFN backward
            if (do_full) be->linear_bwd_dw_async(g_cur, a.ffn_act, grads[l].w_down, N, H, F, stream, 1.0f, 1.0f);
            if (async_nf4) {
                if (!need_recompute) {
                    if (!down_prefetched) nf4_prefetch(1, w.q_down, stream);
                    nf4_wait(1, stream);
                }
                down_prefetched = false;
                nf4_prefetch(0, w.q_gate_up, stream); // overlaps q_gate_up with Down bwd_dx + LoRA d + SwiGLU bwd!
                be->linear_bwd_dx(g_cur, q_dequant_buf[1], d_ffn_act, N, H, F, stream);
            } else {
                weight_linear_bwd_dx(g_cur, w.w_down, w.q_down, d_ffn_act, N, H, F, stream, &w.fp8_down_T);
            }
            if (do_lora) {
                lora_single_bwd(g_cur, a.ffn_act, a.lora_h_d, lora[l].Ad, lora[l].Bd,
                    lora_grads[l].Ad, lora_grads[l].Bd, d_ffn_act, dtmp_d, N, H, F, H, 0, true, stream);
            }

            llm_swiglu_bwd_kernel<<<llm_swiglu_grid(N, F), LLM_BLOCK_SIZE, 0, stream>>>(
                d_ffn_pre, d_ffn_act, a.ffn_pre, N, F);
            if (do_full) be->linear_bwd_dw_async(d_ffn_pre, a.u2, grads[l].w_gate_up, N, 2 * F, H, stream, 1.0f, 1.0f);
            if (async_nf4) {
                nf4_wait(0, stream);
                nf4_prefetch(1, cfg.is_linear_layer(l) ? w.q_out_proj : w.q_o, stream);
                be->linear_bwd_dx(d_ffn_pre, q_dequant_buf[0], tmp_h, N, 2 * F, H, stream);
            } else {
                weight_linear_bwd_dx(d_ffn_pre, w.w_gate_up, w.q_gate_up, tmp_h, N, 2 * F, H, stream, &w.fp8_gate_up_T);
            }
            if (do_lora) {
                lora_gu_bwd(d_ffn_pre, a.u2, a.lora_h_gu, lora[l], lora_grads[l], tmp_h, dtmp_gu, N, H, F, stream);
            }
            launch_llm_rmsnorm_bwd(d_x_mid, do_full ? grads[l].norm2_f32 : nullptr,
                tmp_h, a.x_mid, w.norm2, a.inv_rms2, g_cur, N, H, stream, cfg.norm_add_one);

            // Attention / Gated DeltaNet backward
            bool need_dx_in = (l > 0 || d_embed_f32 != nullptr);
            if (cfg.is_linear_layer(l)) {
                int nk = cfg.lin_num_k_heads, nv = cfg.lin_num_v_heads;
                int dk = cfg.lin_head_k_dim, dv = cfg.lin_head_v_dim;
                int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim(), in_all_dim = cfg.lin_in_all_dim();
                int T_pad = ((T + LLM_GDN_CHUNK - 1) / LLM_GDN_CHUNK) * LLM_GDN_CHUNK;
                const llm_t* gdn_z_ptr  = a.gdn_in_all + conv_dim;
                const llm_t* gdn_ba_ptr = a.gdn_in_all + conv_dim + val_dim;
                llm_t* dgdn_z_ptr       = d_gdn_in_all + conv_dim;
                llm_t* dgdn_ba_ptr      = d_gdn_in_all + conv_dim + val_dim;

                // 1. out_proj backward -> d_gdn_o_normed
                if (do_full) be->linear_bwd_dw_async(d_x_mid, a.gdn_o_normed, grads[l].w_out_proj, N, H, val_dim, stream, 1.0f, 1.0f);
                if (async_nf4) {
                    nf4_wait(1, stream);
                    if (need_dx_in) nf4_prefetch(0, w.q_in_z, stream);
                    be->linear_bwd_dx(d_x_mid, q_dequant_buf[1], d_gdn_o_normed, N, H, val_dim, stream);
                } else {
                    weight_linear_bwd_dx(d_x_mid, w.w_out_proj, w.q_out_proj, d_gdn_o_normed, N, H, val_dim, stream, nullptr);
                }
                if (do_lora) {
                    lora_single_bwd(d_x_mid, a.gdn_o_normed, a.lora_h_o, lora[l].A_out, lora[l].B_out,
                        lora_grads[l].A_out, lora_grads[l].B_out, d_gdn_o_normed, dtmp_o, N, H, val_dim, H, 0, true, stream);
                }

                // 2. Refresh shared GDN chunk forward intermediates & S_ckpt (SKIP if already live from recompute or last_lin_layer!)
                if (!need_recompute && l != last_lin_layer) {
                    launch_llm_gdn_chunk_fwd(be, gdn_sc, a.gdn_conv_out, gdn_ba_ptr, w.gdn_A_log, w.gdn_dt_bias,
                        doc_ids_d, B, T, nk, nv, dk, dv, true, nullptr, stream, in_all_dim);
                }

                // 3. Qwen3_5RMSNormGated backward -> gdn_sc.dO (zero-padded!), dgdn_z_ptr, grads[l].gdn_norm_f32
                if (T < T_pad) {
                    LLM_CUDA_CHECK(cudaMemsetAsync(gdn_sc.dO, 0, (size_t)B * nv * T_pad * dv * sizeof(llm_t), stream));
                }
                llm_gdn_rmsnorm_gated_bwd_kernel<<<(N * nv + 7) / 8, 256, 0, stream>>>(
                    gdn_sc.dO, dgdn_z_ptr, do_full ? grads[l].gdn_norm_f32 : nullptr,
                    d_gdn_o_normed, gdn_sc.O, gdn_z_ptr, w.gdn_norm, a.gdn_inv_rms, B, T, T_pad, nv, dv, in_all_dim, in_all_dim);

                // 4. Chunkwise DeltaNet backward -> d_gdn_conv_out, dgdn_ba_ptr, d_A_log, d_dt_bias
                launch_llm_gdn_chunk_bwd(be, gdn_sc, d_gdn_conv_out, dgdn_ba_ptr,
                    do_full ? grads[l].gdn_A_log_f32 : nullptr,
                    do_full ? grads[l].gdn_dt_bias_f32 : nullptr,
                    a.gdn_conv_out, gdn_ba_ptr, w.gdn_A_log, w.gdn_dt_bias, doc_ids_d,
                    B, T, nk, nv, dk, dv, stream, in_all_dim, in_all_dim);

                // 5. Causal conv1d + SiLU backward (in-place du into d_gdn_conv_out, then dx -> d_gdn_in_all[0..conv_dim])
                llm_gdn_conv1d_silu_bwd_du_kernel<<<llm_grid((long)N * conv_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                    d_gdn_conv_out, d_gdn_conv_out, a.gdn_in_all, w.w_conv1d, doc_ids_d, B, T, conv_dim, in_all_dim);
                llm_gdn_conv1d_bwd_dx_kernel<<<llm_grid((long)N * conv_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                    d_gdn_in_all, d_gdn_conv_out, w.w_conv1d, doc_ids_d, B, T, conv_dim, in_all_dim);
                if (do_full) {
                    llm_gdn_conv1d_bwd_dw_kernel<<<(conv_dim + 7) / 8, 256, 0, stream>>>(
                        grads[l].w_conv1d_f32, d_gdn_conv_out, a.gdn_in_all, doc_ids_d, B, T, conv_dim, in_all_dim);
                }

                // 6. Fused input projection backward (1 single GEMM for non-QLoRA!)
                if (do_full) {
                    be->linear_bwd_dw_async(d_gdn_in_all, a.u1, grads[l].w_in_all, N, in_all_dim, H, stream, 1.0f, 1.0f);
                }
                if (need_dx_in) {
                    if (async_nf4) {
                        nf4_wait(0, stream);
                        nf4_prefetch(1, w.q_in_qkv, stream);
                        be->gemm_ex(false, false, N, H, val_dim, dgdn_z_ptr, in_all_dim, q_dequant_buf[0], H, tmp_h, H, stream, 1.0f, 0.0f);
                        be->gemm_ex(false, false, N, H, 2 * nv,  dgdn_ba_ptr, in_all_dim, w.w_in_ba, H, tmp_h, H, stream, 1.0f, 1.0f);
                        nf4_wait(1, stream);
                        be->gemm_ex(false, false, N, H, conv_dim, d_gdn_in_all, in_all_dim, q_dequant_buf[1], H, tmp_h, H, stream, 1.0f, 1.0f);
                        if (l > 0 && (l - 1) < stored_layers) {
                            nf4_prefetch(1, layers[l - 1].q_down, stream);
                            down_prefetched = true;
                        }
                    } else if (is_qlora) {
                        launch_llm_nf4_dequant(q_dequant_buf[0], w.q_in_z, stream);
                        be->gemm_ex(false, false, N, H, val_dim, dgdn_z_ptr, in_all_dim, q_dequant_buf[0], H, tmp_h, H, stream, 1.0f, 0.0f);
                        be->gemm_ex(false, false, N, H, 2 * nv,  dgdn_ba_ptr, in_all_dim, w.w_in_ba, H, tmp_h, H, stream, 1.0f, 1.0f);
                        launch_llm_nf4_dequant(q_dequant_buf[0], w.q_in_qkv, stream);
                        be->gemm_ex(false, false, N, H, conv_dim, d_gdn_in_all, in_all_dim, q_dequant_buf[0], H, tmp_h, H, stream, 1.0f, 1.0f);
                    } else {
                        weight_linear_bwd_dx(d_gdn_in_all, w.w_in_all, w.q_in_qkv, tmp_h, N, in_all_dim, H, stream, nullptr);
                    }
                }
                if (do_lora) {
                    lora_gdn_in_bwd(d_gdn_in_all, a.u1, a.lora_h_qkv, lora[l], lora_grads[l], tmp_h, dtmp_qkv,
                        N, H, conv_dim, val_dim, in_all_dim, need_dx_in, stream);
                }
                if (need_dx_in) {
                    launch_llm_rmsnorm_bwd(g_nxt, do_full ? grads[l].norm1_f32 : nullptr,
                        tmp_h, x_in[l], w.norm1, a.inv_rms1, d_x_mid, N, H, stream, cfg.norm_add_one);
                }
            } else {
                const llm_t* o_in = cfg.has_attn_gate ? a.o_gated : a.o_flat;
                if (do_full) be->linear_bwd_dw_async(d_x_mid, o_in, grads[l].w_o, N, H, q_dim, stream, 1.0f, 1.0f);
                if (async_nf4) {
                    nf4_wait(1, stream);
                    if (need_dx_in) nf4_prefetch(0, w.q_qkv, stream); // overlaps q_qkv with O bwd_dx + LoRA o + FA2 bwd + QKV prep bwd!
                    be->linear_bwd_dx(d_x_mid, q_dequant_buf[1], tmp_qdim, N, H, q_dim, stream);
                } else {
                    weight_linear_bwd_dx(d_x_mid, w.w_o, w.q_o, tmp_qdim, N, H, q_dim, stream, &w.fp8_o_T);
                }
                if (do_lora) {
                    lora_single_bwd(d_x_mid, o_in, a.lora_h_o, lora[l].Ao, lora[l].Bo,
                        lora_grads[l].Ao, lora_grads[l].Bo, tmp_qdim, dtmp_o, N, H, q_dim, H, 0, true, stream);
                }
                if (cfg.has_attn_gate) {
                    llm_attn_gate_bwd_kernel<<<llm_grid((long)N * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                        tmp_qdim, d_attn_gate, tmp_qdim, a.o_flat, a.attn_gate, (long)N * q_dim);
                }
#if !defined(LLM_PRECISION_FLOAT)
                if (use_flash_path) {
                    launch_llm_flash_bwd(dQ, dK, dV, bwd_D, a.Q, a.K, a.V, a.o_flat, tmp_qdim, a.lse,
                        doc_ids_d, B, nh, nkv, T, d, scale, stream);
                } else
#endif
                {
                    long long s_td = (long long)T * d;
                    long long s_tt = (long long)T * T;
                    int BKV = B * nkv;
                    llm_flat_to_heads_kernel<<<llm_grid((long)N * q_dim), LLM_BLOCK_SIZE, 0, stream>>>(
                        tmp_o, tmp_qdim, B, nh, T, d);
                    for (int gi = 0; gi < group; gi++) {
                        float beta = (gi == 0) ? 0.0f : 1.0f;
                        be->gemm_strided_batched(true, false, T, d, T,
                            a.P + (long)gi * s_tt, (long long)group * s_tt,
                            tmp_o + (long)gi * s_td, (long long)group * s_td,
                            dV, s_td, BKV, stream, 1.0f, beta);
                        be->gemm_strided_batched(false, true, T, T, d,
                            tmp_o + (long)gi * s_td, (long long)group * s_td,
                            a.V, s_td,
                            dP + (long)gi * s_tt, (long long)group * s_tt,
                            BKV, stream, 1.0f, 0.0f);
                    }
                    llm_causal_softmax_bwd_kernel<<<(B * nh * T + 7) / 8, 256, 0, stream>>>(
                        dP, a.P, dP, doc_ids_d, B, nh, T, scale);
                    for (int gi = 0; gi < group; gi++) {
                        float beta = (gi == 0) ? 0.0f : 1.0f;
                        be->gemm_strided_batched(false, false, T, d, T,
                            dP + (long)gi * s_tt, (long long)group * s_tt,
                            a.K, s_td,
                            dQ + (long)gi * s_td, (long long)group * s_td,
                            BKV, stream, 1.0f, 0.0f);
                        be->gemm_strided_batched(true, false, T, d, T,
                            dP + (long)gi * s_tt, (long long)group * s_tt,
                            a.Q + (long)gi * s_td, (long long)group * s_td,
                            dK, s_td, BKV, stream, 1.0f, beta);
                    }
                }

                int warps_per_blk = 8;
                llm_qkv_prep_bwd_kernel<<<(B * nh * T + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
                    d_qkv,
                    do_full ? grads[l].q_norm_f32 : nullptr,
                    do_full ? grads[l].k_norm_f32 : nullptr,
                    dQ, dK, dV, a.qkv, w.b_qkv, w.q_norm, w.k_norm, a.inv_rms_q, a.inv_rms_k,
                    rope_inv_freq, pos_ids_d, B, T, nh, nkv, d, 0,
                    cfg.has_attn_gate ? d_attn_gate : nullptr, cfg.eff_rotary_dim(), cfg.norm_add_one);
                if (do_full && cfg.has_qkv_bias && grads[l].b_qkv_f32) {
                    llm_bias_bwd_kernel<<<(qkv_dim + 7) / 8, 256, 0, stream>>>(grads[l].b_qkv_f32, d_qkv, N, qkv_dim);
                }
                if (do_full) be->linear_bwd_dw_async(d_qkv, a.u1, grads[l].w_qkv, N, qkv_dim, H, stream, 1.0f, 1.0f);
                if (need_dx_in) {
                    if (async_nf4) {
                        nf4_wait(0, stream);
                        // Overlap next (l-1) layer's q_down dequant if layer (l-1) is stored (no recompute)!
                        if (l > 0 && (l - 1) < stored_layers) {
                            nf4_prefetch(1, layers[l - 1].q_down, stream);
                            down_prefetched = true;
                        }
                        be->linear_bwd_dx(d_qkv, q_dequant_buf[0], tmp_h, N, qkv_dim, H, stream);
                    } else {
                        weight_linear_bwd_dx(d_qkv, w.w_qkv, w.q_qkv, tmp_h, N, qkv_dim, H, stream, &w.fp8_qkv_T);
                    }
                }
                if (do_lora) {
                    lora_qkv_bwd(d_qkv, a.u1, a.lora_h_qkv, lora[l], lora_grads[l], tmp_h, dtmp_qkv, N, H, q_proj_dim, kv_dim, need_dx_in, stream);
                }
                if (need_dx_in) {
                    launch_llm_rmsnorm_bwd(g_nxt, do_full ? grads[l].norm1_f32 : nullptr,
                        tmp_h, x_in[l], w.norm1, a.inv_rms1, d_x_mid, N, H, stream, cfg.norm_add_one);
                }
            }

            if (do_full || do_lora) be->dw_join(stream);
            ping = 1 - ping;
        }

        // Embedding backward directly into FP32 d_embed_f32 (tied d_lm_head already accumulated into d_embed_f32!)
        if (d_embed_f32) {
            llm_embed_bwd_f32_kernel<<<llm_grid((long)N * H), LLM_BLOCK_SIZE, 0, stream>>>(
                d_embed_f32, grad_buf[ping], tokens_d, N, H);
        }
    }

    // 100% CUDA-Graph-capturable async forward + chunked CE (+ optional backward).
    // Caller must zero `loss_accum` before the grad-accum loop; loss is accumulated into `loss_accum`.
    void forward_backward_async(const int* tokens_d, const int* targets_d, const float* loss_mask_d,
            int B, int T, float grad_scale_val, const float* grad_scale_d, bool do_bwd, cudaStream_t stream,
            const int* doc_ids_d = nullptr, const int* pos_ids_d = nullptr) {
        LLM_CHECK(B <= max_B && T <= max_T, "forward_backward batch/seq exceeds initialized max_B/max_T");
        int H = cfg.hidden_size, V = cfg.vocab_size;
        int N = B * T;

        layers_forward(tokens_d, B, T, stream, doc_ids_d, pos_ids_d);

        // Chunked LM-Head + Cross-Entropy (+ backward into tmp_h and FP32 d_lm_head)
        for (int c = 0; c < N; c += ce_chunk) {
            int cn = (c + ce_chunk <= N) ? ce_chunk : (N - c);
            be->linear_fwd(h_final + (long)c * H, lm_head, logits_chunk, cn, V, H, stream);
            llm_ce_chunk_kernel<<<cn, 512, 0, stream>>>(
                logits_chunk, targets_d + c, loss_mask_d ? (loss_mask_d + c) : nullptr,
                loss_accum, cn, V, grad_scale_val, grad_scale_d, do_bwd);
            if (do_bwd) {
                be->linear_bwd_dx(logits_chunk, lm_head, tmp_h + (long)c * H, cn, V, H, stream);
                if (d_lm_head) {
                    // d_lm_head is FP32 (and aliases d_embed_f32 when tied), so always beta=1.0f!
                    be->linear_bwd_dw(logits_chunk, h_final + (long)c * H, d_lm_head, cn, V, H, stream, 1.0f, 1.0f);
                }
            }
        }

        if (do_bwd) {
            layers_backward(tokens_d, B, T, stream, doc_ids_d, pos_ids_d);
        }
    }

    // Synchronous convenience wrapper (used by parity tests & simple callers).
    float forward_backward(const int* tokens_d, const int* targets_d, const float* loss_mask_d,
            int B, int T, float grad_scale, bool do_bwd, cudaStream_t stream,
            const int* doc_ids_d = nullptr, const int* pos_ids_d = nullptr) {
        LLM_CUDA_CHECK(cudaMemsetAsync(loss_accum, 0, sizeof(float), stream));
        forward_backward_async(tokens_d, targets_d, loss_mask_d, B, T, grad_scale, nullptr, do_bwd, stream,
            doc_ids_d, pos_ids_d);
        float loss_sum = 0.0f;
        LLM_CUDA_CHECK(cudaMemcpyAsync(&loss_sum, loss_accum, sizeof(float), cudaMemcpyDeviceToHost, stream));
        LLM_CUDA_CHECK(cudaStreamSynchronize(stream));
        return loss_sum;
    }

    void free_all() {
        for (int i = 0; i < 2; i++) {
            if (ev_dq_ready[i]) { cudaEventDestroy(ev_dq_ready[i]); ev_dq_ready[i] = nullptr; }
            if (ev_dq_free[i])  { cudaEventDestroy(ev_dq_free[i]);  ev_dq_free[i]  = nullptr; }
        }
        if (dq_stream) { cudaStreamDestroy(dq_stream); dq_stream = nullptr; }
        gdn_sc.free_all();
        fp8_ctx.free_all();
        fp8_w_alloc.free_all();
        act_alloc.free_all();
        grad_alloc.free_all();
        lora_grad_alloc.free_all();
        lora_param_alloc.free_all();
        param_alloc.free_all();
        free(layers);
        free(grads);
        free(lora);
        free(lora_grads);
        free(acts);
        free(x_in);
        layers = nullptr;
        grads = nullptr;
        lora = nullptr;
        lora_grads = nullptr;
        acts = nullptr;
        x_in = nullptr;
    }
};
