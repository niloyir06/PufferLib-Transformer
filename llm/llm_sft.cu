#pragma once
#include "llm_optim.cu"
#include "llm_ddp.cu"
#include <time.h>

static constexpr uint32_t PUFDATA_MAGIC = 0x54444650u; // "PFDT"

struct SFTShard {
    int num_seqs = 0;
    int seq_len = 0;
    int* tokens = nullptr;     // (num_seqs, seq_len)
    int* targets = nullptr;    // (num_seqs, seq_len)
    float* mask = nullptr;     // (num_seqs, seq_len)
    int* doc_ids = nullptr;    // (num_seqs, seq_len)  -1 = padding, >=0 = packed doc index
    int* pos_ids = nullptr;    // (num_seqs, seq_len)  per-doc position starting at 0

    void load(const char* path) {
        FILE* fp = fopen(path, "rb");
        LLM_CHECK(fp != nullptr, "failed to open .pufdata shard");
        uint32_t magic = 0, ver = 0;
        LLM_FREAD(&magic, 4, 1, fp);
        LLM_FREAD(&ver, 4, 1, fp);
        LLM_CHECK(magic == PUFDATA_MAGIC && (ver == 1 || ver == 2), "bad .pufdata magic/version");
        LLM_FREAD(&num_seqs, 4, 1, fp);
        LLM_FREAD(&seq_len, 4, 1, fp);
        LLM_CHECK(num_seqs > 0 && seq_len > 0, "empty .pufdata shard");
        size_t total = (size_t)num_seqs * seq_len;
        tokens = (int*)malloc(total * sizeof(int));
        targets = (int*)malloc(total * sizeof(int));
        mask = (float*)malloc(total * sizeof(float));
        doc_ids = (int*)malloc(total * sizeof(int));
        pos_ids = (int*)malloc(total * sizeof(int));
        LLM_CHECK(tokens && targets && mask && doc_ids && pos_ids, "malloc failed loading .pufdata");
        LLM_FREAD(tokens, sizeof(int), total, fp);
        LLM_FREAD(targets, sizeof(int), total, fp);
        LLM_FREAD(mask, sizeof(float), total, fp);
        if (ver >= 2) {
            LLM_FREAD(doc_ids, sizeof(int), total, fp);
            LLM_FREAD(pos_ids, sizeof(int), total, fp);
        } else {
            for (int s = 0; s < num_seqs; s++) {
                for (int t = 0; t < seq_len; t++) {
                    doc_ids[(size_t)s * seq_len + t] = 0;
                    pos_ids[(size_t)s * seq_len + t] = t;
                }
            }
        }
        fclose(fp);
    }

    void free_all() {
        free(tokens); free(targets); free(mask); free(doc_ids); free(pos_ids);
        tokens = nullptr; targets = nullptr; mask = nullptr; doc_ids = nullptr; pos_ids = nullptr;
    }
};

static double llm_wall_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t register_model_with_optimizer(LLMModel& m, LLMOptimizer& opt, bool use_muon) {
    size_t trainable = 0;
    int L = m.cfg.num_layers, H = m.cfg.hidden_size, V = m.cfg.vocab_size;
    int q_dim = m.cfg.q_dim(), q_proj_dim = m.cfg.q_proj_dim(), kv_dim = m.cfg.kv_dim(), qkv_dim = m.cfg.qkv_dim();
    int F = m.cfg.intermediate_size, d = m.cfg.head_dim;
    int conv_dim = m.cfg.lin_conv_dim(), val_dim = m.cfg.lin_val_dim();
    int nv = m.cfg.lin_num_v_heads, dv = m.cfg.lin_head_v_dim;

    if (m.lora_cfg.enabled()) {
        int r = m.lora_cfg.rank;
        for (int l = 0; l < L; l++) {
            auto add_ab = [&](llm_t* A, llm_t* B, float* dA, float* dB, int Out, int In) {
                if (!A || !B) return;
                opt.add_param(A, dA, (size_t)r * In, r, In, true, false);
                opt.add_param(B, dB, (size_t)Out * r, Out, r, true, false);
                trainable += (size_t)r * In + (size_t)Out * r;
            };
            if (m.cfg.is_linear_layer(l)) {
                if (m.lora[l].A_in_qkvz) {
                    opt.add_param(m.lora[l].A_in_qkvz, m.lora_grads[l].A_in_qkvz, (size_t)2 * r * H, 2 * r, H, true, false);
                    opt.add_param(m.lora[l].B_in_qkv, m.lora_grads[l].B_in_qkv, (size_t)conv_dim * r, conv_dim, r, true, false);
                    opt.add_param(m.lora[l].B_in_z,   m.lora_grads[l].B_in_z,   (size_t)val_dim * r,  val_dim,  r, true, false);
                    trainable += (size_t)2 * r * H + (size_t)(conv_dim + val_dim) * r;
                }
                add_ab(m.lora[l].A_out, m.lora[l].B_out, m.lora_grads[l].A_out, m.lora_grads[l].B_out, H, val_dim);
            } else {
                if (m.lora[l].Aqkv) {
                    opt.add_param(m.lora[l].Aqkv, m.lora_grads[l].Aqkv, (size_t)3 * r * H, 3 * r, H, true, false);
                    opt.add_param(m.lora[l].Bq, m.lora_grads[l].Bq, (size_t)q_proj_dim * r, q_proj_dim, r, true, false);
                    opt.add_param(m.lora[l].Bk, m.lora_grads[l].Bk, (size_t)kv_dim * r, kv_dim, r, true, false);
                    opt.add_param(m.lora[l].Bv, m.lora_grads[l].Bv, (size_t)kv_dim * r, kv_dim, r, true, false);
                    trainable += (size_t)3 * r * H + (size_t)(q_proj_dim + 2 * kv_dim) * r;
                } else {
                    add_ab(m.lora[l].Aq, m.lora[l].Bq, m.lora_grads[l].Aq, m.lora_grads[l].Bq, q_proj_dim, H);
                    add_ab(m.lora[l].Ak, m.lora[l].Bk, m.lora_grads[l].Ak, m.lora_grads[l].Bk, kv_dim, H);
                    add_ab(m.lora[l].Av, m.lora[l].Bv, m.lora_grads[l].Av, m.lora_grads[l].Bv, kv_dim, H);
                }
                add_ab(m.lora[l].Ao, m.lora[l].Bo, m.lora_grads[l].Ao, m.lora_grads[l].Bo, H, q_dim);
            }
            if (m.lora[l].Agu) {
                opt.add_param(m.lora[l].Agu, m.lora_grads[l].Agu, (size_t)2 * r * H, 2 * r, H, true, false);
                opt.add_param(m.lora[l].Bg, m.lora_grads[l].Bg, (size_t)F * r, F, r, true, false);
                opt.add_param(m.lora[l].Bu, m.lora_grads[l].Bu, (size_t)F * r, F, r, true, false);
                trainable += (size_t)2 * r * H + (size_t)2 * F * r;
            } else {
                add_ab(m.lora[l].Ag, m.lora[l].Bg, m.lora_grads[l].Ag, m.lora_grads[l].Bg, F, H);
                add_ab(m.lora[l].Au, m.lora[l].Bu, m.lora_grads[l].Au, m.lora_grads[l].Bu, F, H);
            }
            add_ab(m.lora[l].Ad, m.lora[l].Bd, m.lora_grads[l].Ad, m.lora_grads[l].Bd, H, F);
        }
    } else {
        bool has_g = (m.grads != nullptr);
        opt.add_param(m.embed, has_g ? m.d_embed_f32 : nullptr, (size_t)V * H, V, H, true, false);
        trainable += (size_t)V * H;
        for (int l = 0; l < L; l++) {
            opt.add_param(m.layers[l].norm1, has_g ? m.grads[l].norm1_f32 : nullptr, H, 0, 0, false, false);
            trainable += H;
            if (m.cfg.is_linear_layer(l)) {
                opt.add_param(m.layers[l].w_in_qkv, has_g ? m.grads[l].w_in_qkv : nullptr, (size_t)conv_dim * H, conv_dim, H, true, use_muon);
                opt.add_param(m.layers[l].w_in_z, has_g ? m.grads[l].w_in_z : nullptr, (size_t)val_dim * H, val_dim, H, true, use_muon);
                opt.add_param(m.layers[l].w_in_ba, has_g ? m.grads[l].w_in_ba : nullptr, (size_t)(2 * nv) * H, 2 * nv, H, true, false);
                opt.add_param(m.layers[l].w_conv1d, has_g ? m.grads[l].w_conv1d_f32 : nullptr, (size_t)conv_dim * 4, 0, 0, false, false);
                opt.add_param_f32(m.layers[l].gdn_A_log, has_g ? m.grads[l].gdn_A_log_f32 : nullptr, (size_t)nv, false);
                opt.add_param_f32(m.layers[l].gdn_dt_bias, has_g ? m.grads[l].gdn_dt_bias_f32 : nullptr, (size_t)nv, false);
                opt.add_param(m.layers[l].gdn_norm, has_g ? m.grads[l].gdn_norm_f32 : nullptr, (size_t)dv, 0, 0, false, false);
                opt.add_param(m.layers[l].w_out_proj, has_g ? m.grads[l].w_out_proj : nullptr, (size_t)H * val_dim, H, val_dim, true, use_muon);
                trainable += (size_t)conv_dim * H + (size_t)val_dim * H + (size_t)(2 * nv) * H +
                    (size_t)conv_dim * 4 + (size_t)(2 * nv) + (size_t)dv + (size_t)H * val_dim;
            } else {
                opt.add_param(m.layers[l].w_qkv, has_g ? m.grads[l].w_qkv : nullptr, (size_t)qkv_dim * H, qkv_dim, H, true, use_muon);
                trainable += (size_t)qkv_dim * H;
                if (m.cfg.has_qkv_bias) {
                    opt.add_param(m.layers[l].b_qkv, has_g ? m.grads[l].b_qkv_f32 : nullptr, qkv_dim, 0, 0, false, false);
                    trainable += qkv_dim;
                }
                if (m.cfg.has_qk_norm) {
                    opt.add_param(m.layers[l].q_norm, has_g ? m.grads[l].q_norm_f32 : nullptr, d, 0, 0, false, false);
                    opt.add_param(m.layers[l].k_norm, has_g ? m.grads[l].k_norm_f32 : nullptr, d, 0, 0, false, false);
                    trainable += 2 * d;
                }
                opt.add_param(m.layers[l].w_o, has_g ? m.grads[l].w_o : nullptr, (size_t)H * q_dim, H, q_dim, true, use_muon);
                trainable += (size_t)H * q_dim;
            }
            opt.add_param(m.layers[l].norm2, has_g ? m.grads[l].norm2_f32 : nullptr, H, 0, 0, false, false);
            opt.add_param(m.layers[l].w_gate_up, has_g ? m.grads[l].w_gate_up : nullptr, (size_t)2 * F * H, 2 * F, H, true, use_muon);
            opt.add_param(m.layers[l].w_down, has_g ? m.grads[l].w_down : nullptr, (size_t)H * F, H, F, true, use_muon);
            trainable += H + (size_t)2 * F * H + (size_t)H * F;
        }
        opt.add_param(m.final_norm, has_g ? m.d_final_norm_f32 : nullptr, H, 0, 0, false, false);
        trainable += H;
        if (!m.cfg.tie_word_embeddings) {
            opt.add_param(m.lm_head, has_g ? m.d_lm_head : nullptr, (size_t)V * H, V, H, true, false);
            trainable += (size_t)V * H;
        }
    }
    return trainable;
}

static void llm_shuffle_indices(int* perm, int n, uint64_t& rng) {
    for (int i = n - 1; i > 0; i--) {
        rng += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        int j = (int)(z % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
}

static double eval_sft_shard(LLMModel& m, const SFTShard& ev, int B, int T,
        int* d_tok, int* d_tgt, float* d_msk, int* d_doc, int* d_pos,
        int* d_act_idx, int* d_act_tgt, float* d_act_msk, cudaStream_t stream) {
    int N = B * T;
    int* h_tok = (int*)malloc((size_t)N * sizeof(int));
    int* h_tgt = (int*)malloc((size_t)N * sizeof(int));
    float* h_msk = (float*)malloc((size_t)N * sizeof(float));
    int* h_doc = (int*)malloc((size_t)N * sizeof(int));
    int* h_pos = (int*)malloc((size_t)N * sizeof(int));
    int* h_aidx = (int*)malloc((size_t)N * sizeof(int));
    int* h_atgt = (int*)malloc((size_t)N * sizeof(int));
    float* h_amsk = (float*)malloc((size_t)N * sizeof(float));
    double loss_sum = 0.0, valid_sum = 0.0;
    for (int s = 0; s < ev.num_seqs; s += B) {
        int cur_b = (s + B <= ev.num_seqs) ? B : (ev.num_seqs - s);
        int n_act = 0;
        for (int b = 0; b < cur_b; b++) {
            int idx = s + b;
            memcpy(h_tok + (size_t)b * T, ev.tokens + (size_t)idx * ev.seq_len, T * sizeof(int));
            memcpy(h_tgt + (size_t)b * T, ev.targets + (size_t)idx * ev.seq_len, T * sizeof(int));
            memcpy(h_msk + (size_t)b * T, ev.mask + (size_t)idx * ev.seq_len, T * sizeof(float));
            memcpy(h_doc + (size_t)b * T, ev.doc_ids + (size_t)idx * ev.seq_len, T * sizeof(int));
            memcpy(h_pos + (size_t)b * T, ev.pos_ids + (size_t)idx * ev.seq_len, T * sizeof(int));
            for (int t = 0; t < T; t++) {
                int r = b * T + t;
                int tg = h_tgt[r];
                float mk = h_msk[r];
                if (tg >= 0 && mk > 0.0f) {
                    valid_sum += mk;
                    h_aidx[n_act] = r;
                    h_atgt[n_act] = tg;
                    h_amsk[n_act] = mk;
                    n_act++;
                }
            }
        }
        if (n_act == 0) continue;
        int cur_n = cur_b * T;
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok, (size_t)cur_n * sizeof(int), cudaMemcpyHostToDevice, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_doc, (size_t)cur_n * sizeof(int), cudaMemcpyHostToDevice, stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos, (size_t)cur_n * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (n_act < (cur_n * 85) / 100) {
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_aidx, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_atgt, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_amsk, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, stream));
            LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), stream));
            m.layers_forward(d_tok, cur_b, T, stream, d_doc, d_pos);
            m.lm_head_ce_active(d_act_idx, d_act_tgt, d_act_msk, n_act, cur_n, 0.0f, nullptr, false, stream);
            float b_loss = 0.0f;
            LLM_CUDA_CHECK(cudaMemcpyAsync(&b_loss, m.loss_accum, sizeof(float), cudaMemcpyDeviceToHost, stream));
            LLM_CUDA_CHECK(cudaStreamSynchronize(stream));
            loss_sum += (double)b_loss;
        } else {
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_tgt, (size_t)cur_n * sizeof(int), cudaMemcpyHostToDevice, stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_msk, (size_t)cur_n * sizeof(float), cudaMemcpyHostToDevice, stream));
            loss_sum += m.forward_backward(d_tok, d_tgt, d_msk, cur_b, T, 0.0f, false, stream, d_doc, d_pos);
        }
    }
    free(h_tok); free(h_tgt); free(h_msk); free(h_doc); free(h_pos);
    free(h_aidx); free(h_atgt); free(h_amsk);
    return valid_sum > 0.0 ? (loss_sum / valid_sum) : 0.0;
}

static void run_sft_worker(int rank, LLMDDPGroup* ddp, const SFTShard& shard, const SFTShard& eval_shard,
        bool has_eval, const char* model_path, const char* out_path,
        const LLMTrainConfig& tc, const LLMLoRAConfig& lc,
        const char* resume_path, const char* ckpt_out_path) {
    int world_size = ddp ? ddp->world_size : 1;
    int dev_id = ddp ? ddp->dev_ids[rank] : 0;
    LLMBackend be;
    be.init(tc.backend, dev_id, rank == 0);

    int T = (tc.seq_len > 0 && tc.seq_len <= shard.seq_len) ? tc.seq_len : shard.seq_len;
    int B = tc.micro_batch_size;
    int N = B * T;
    LLM_CHECK(tc.grad_accum_steps % world_size == 0,
        "Multi-GPU DDP requires --accum to be divisible by --gpus");
    int local_accum = tc.grad_accum_steps / world_size;

    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(model_path, &file_dtype);
    bool use_qlora = (tc.qlora != 0) || (file_dtype == PUFLLM_DTYPE_NF4);
    LLM_CHECK(!use_qlora || lc.enabled(), "QLoRA (--qlora=1 or NF4 model) requires --lora-rank > 0");
    LLMModel m;
    m.init_params(cfg, &be, use_qlora);
    m.load_weights(model_path);
    if (lc.enabled()) m.init_lora(lc, (uint64_t)tc.seed);
    m.init_train(B, T, tc.ce_chunk_tokens, tc.grad_checkpoint != 0, !lc.enabled(), tc.use_fp8 != 0, tc.keep_layers);

    LLMOptimizer opt;
    size_t trainable = register_model_with_optimizer(m, opt, tc.use_muon != 0);
    opt.init(&be);

    // Quick sample of shard mask sparsity to decide which CUDA graphs to capture
    bool shard_has_sparse = false, shard_has_dense = false;
    int probe_n = shard.num_seqs < 256 ? shard.num_seqs : 256;
    for (int s = 0; s < probe_n; s++) {
        int act = 0;
        const int* st = shard.targets + (size_t)s * shard.seq_len;
        const float* sm = shard.mask + (size_t)s * shard.seq_len;
        for (int t = 0; t < T; t++) if (st[t] >= 0 && sm[t] > 0.0f) act++;
        if (act < (T * 85) / 100) shard_has_sparse = true;
        else shard_has_dense = true;
    }

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    if (rank == 0) {
        const char* mode_str = use_qlora ? "QLoRA-NF4" : (lc.enabled() ? "LoRA" : "Full");
        const char* fp8_str = m.is_fp8_lora ? "fp8_w8a16" : (m.use_fp8 ? (m.fp8_ctx.hw_fp8 ? "fp8_hw" : "fp8_qdq") : "bf16");
        printf("[SFT] model=%s | L=%d H=%d nh=%d nkv=%d d=%d V=%d | mode=%s (r=%d) | prec=%s | gpus=%d | ckpt=%d (keep=%d/%d) | cg=%d | shuf=%d | seed=%d | opt=%s\n",
            model_path, cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads,
            cfg.head_dim, cfg.vocab_size, mode_str, lc.rank, fp8_str, world_size,
            (int)m.grad_checkpoint, m.stored_layers, cfg.num_layers, tc.use_cudagraphs, tc.shuffle, tc.seed,
            tc.use_muon ? "Muon+AdamW" : "AdamW");
        printf("[SFT] trainable=%.2fM | data=%d seqs (T=%d, sparse_lm=%d) | B=%d accum=%d (local=%d, eff_tok=%d) | VRAM=%.2f GB\n",
            (double)trainable / 1e6, shard.num_seqs, T, (int)shard_has_sparse, B, tc.grad_accum_steps, local_accum,
            B * T * tc.grad_accum_steps, used_gb);
    }

    cudaStream_t train_stream = nullptr;
    LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&train_stream, cudaStreamNonBlocking));

    int *d_tok = nullptr, *d_tgt = nullptr, *d_doc = nullptr, *d_pos = nullptr;
    int *d_act_idx = nullptr, *d_act_tgt = nullptr;
    float *d_msk = nullptr, *d_act_msk = nullptr, *d_grad_scale = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, (size_t)N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_doc, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_pos, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_act_idx, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_act_tgt, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_act_msk, (size_t)N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_grad_scale, sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_tok, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_tgt, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_msk, 0, (size_t)N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_doc, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_pos, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_act_idx, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_act_tgt, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_act_msk, 0, (size_t)N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_grad_scale, 0, sizeof(float)));
    LLM_CUDA_CHECK(cudaStreamSynchronize(0));

    size_t step_N = (size_t)local_accum * N;
    int *h_tok = nullptr, *h_tgt = nullptr, *h_doc = nullptr, *h_pos = nullptr;
    int *h_act_idx = nullptr, *h_act_tgt = nullptr;
    float *h_msk = nullptr, *h_act_msk = nullptr, *h_grad_scale = nullptr, *h_loss_sum = nullptr;
    int *h_act_cnt = (int*)calloc((size_t)local_accum, sizeof(int));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_tok, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_tgt, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_msk, step_N * sizeof(float), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_doc, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_pos, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_act_idx, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_act_tgt, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_act_msk, step_N * sizeof(float), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_grad_scale, sizeof(float), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_loss_sum, sizeof(float), cudaHostAllocDefault));

    // Optional CUDA Graph capture:
    //  - Dense batches (>=85% active): single fused fwd_bwd_exec graph
    //  - Sparse batches (<85% active, e.g. GSM8K SFT): split fwd_layers_exec + active lm_head + bwd_layers_exec!
    cudaGraphExec_t fwd_bwd_exec = nullptr;
    cudaGraphExec_t fwd_layers_exec = nullptr;
    cudaGraphExec_t bwd_layers_exec = nullptr;
    if (tc.use_cudagraphs != 0) {
        if (shard_has_dense) {
            m.zero_grads(train_stream);
            LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), train_stream));
            m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, 0.0f, d_grad_scale, true, train_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));

            cudaGraph_t graph = nullptr;
            LLM_CUDA_CHECK(cudaStreamBeginCapture(train_stream, cudaStreamCaptureModeRelaxed));
            m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, 0.0f, d_grad_scale, true, train_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamEndCapture(train_stream, &graph));
            LLM_CUDA_CHECK(cudaGraphInstantiate(&fwd_bwd_exec, graph, nullptr, nullptr, 0));
            LLM_CUDA_CHECK(cudaGraphDestroy(graph));
            m.zero_grads(train_stream);
            LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));
        }
        if (shard_has_sparse) {
            m.zero_grads(train_stream);
            m.layers_forward(d_tok, B, T, train_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaMemsetAsync(m.tmp_h, 0, (size_t)N * cfg.hidden_size * sizeof(llm_t), train_stream));
            m.layers_backward(d_tok, B, T, train_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));

            cudaGraph_t gf = nullptr;
            LLM_CUDA_CHECK(cudaStreamBeginCapture(train_stream, cudaStreamCaptureModeRelaxed));
            m.layers_forward(d_tok, B, T, train_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamEndCapture(train_stream, &gf));
            LLM_CUDA_CHECK(cudaGraphInstantiate(&fwd_layers_exec, gf, nullptr, nullptr, 0));
            LLM_CUDA_CHECK(cudaGraphDestroy(gf));

            cudaGraph_t gb = nullptr;
            LLM_CUDA_CHECK(cudaStreamBeginCapture(train_stream, cudaStreamCaptureModeRelaxed));
            m.layers_backward(d_tok, B, T, train_stream, d_doc, d_pos);
            LLM_CUDA_CHECK(cudaStreamEndCapture(train_stream, &gb));
            LLM_CUDA_CHECK(cudaGraphInstantiate(&bwd_layers_exec, gb, nullptr, nullptr, 0));
            LLM_CUDA_CHECK(cudaGraphDestroy(gb));

            m.zero_grads(train_stream);
            LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));
        }
    }

    int* seq_perm = (int*)malloc((size_t)shard.num_seqs * sizeof(int));
    for (int i = 0; i < shard.num_seqs; i++) seq_perm[i] = i;
    uint64_t shuf_rng = (uint64_t)tc.seed ^ 0x9E3779B97F4A7C15ULL;
    if (tc.shuffle) llm_shuffle_indices(seq_perm, shard.num_seqs, shuf_rng);

    int cursor = 0;
    int start_step = 0;
    uint32_t adapter_mode = use_qlora ? 2u : (lc.enabled() ? 1u : 0u);
    if (resume_path && resume_path[0]) {
        start_step = opt.load_checkpoint(resume_path, 0u, adapter_mode, lc, cfg,
            tc.use_muon != 0, &cursor, seq_perm, shard.num_seqs, &shuf_rng);
        if (rank == 0) {
            printf("[SFT] Resumed from %s at step=%d/%d (opt_step=%d, cursor=%d)\n",
                resume_path, start_step, tc.total_steps, opt.step_count, cursor);
        }
    }

    double t_start = llm_wall_time();
    double t_measured = 0.0;
    long measured_tokens = 0;
    int warmup_bench = (tc.total_steps - start_step >= 5) ? (start_step + 2) : start_step;

    for (int step = start_step; step < tc.total_steps; step++) {
        double ts0 = llm_wall_time();

        double total_valid = 0.0;
        int loc_idx = 0;
        for (int a = 0; a < tc.grad_accum_steps; a++) {
            bool mine = ((a % world_size) == rank);
            size_t a_off = (size_t)loc_idx * N;
            int n_act = 0;
            for (int b = 0; b < B; b++) {
                if (cursor >= shard.num_seqs) {
                    cursor = 0;
                    if (tc.shuffle) llm_shuffle_indices(seq_perm, shard.num_seqs, shuf_rng);
                }
                int sidx = seq_perm[cursor++];
                const int* st = shard.targets + (size_t)sidx * shard.seq_len;
                const float* sm = shard.mask + (size_t)sidx * shard.seq_len;
                if (mine) {
                    memcpy(h_tok + a_off + (size_t)b * T, shard.tokens + (size_t)sidx * shard.seq_len, T * sizeof(int));
                    memcpy(h_tgt + a_off + (size_t)b * T, st, T * sizeof(int));
                    memcpy(h_msk + a_off + (size_t)b * T, sm, T * sizeof(float));
                    memcpy(h_doc + a_off + (size_t)b * T, shard.doc_ids + (size_t)sidx * shard.seq_len, T * sizeof(int));
                    memcpy(h_pos + a_off + (size_t)b * T, shard.pos_ids + (size_t)sidx * shard.seq_len, T * sizeof(int));
                }
                for (int t = 0; t < T; t++) {
                    if (st[t] >= 0 && sm[t] > 0.0f) {
                        total_valid += sm[t];
                        if (mine) {
                            h_act_idx[a_off + n_act] = b * T + t;
                            h_act_tgt[a_off + n_act] = st[t];
                            h_act_msk[a_off + n_act] = sm[t];
                            n_act++;
                        }
                    }
                }
            }
            if (mine) {
                h_act_cnt[loc_idx] = n_act;
                loc_idx++;
            }
        }
        *h_grad_scale = total_valid > 0.0 ? (float)(1.0 / total_valid) : 0.0f;

        m.zero_grads(train_stream);
        LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), train_stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_grad_scale, h_grad_scale, sizeof(float), cudaMemcpyHostToDevice, train_stream));

        for (int a = 0; a < local_accum; a++) {
            size_t a_off = (size_t)a * N;
            int n_act = h_act_cnt[a];
            if (n_act == 0) continue; // zero active tokens -> zero loss & zero gradient!
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok + a_off, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, train_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_doc, h_doc + a_off, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, train_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos + a_off, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, train_stream));

            bool use_sparse = (fwd_layers_exec && !fwd_bwd_exec) ||
                              ((n_act < (N * 85) / 100) && (fwd_layers_exec || !fwd_bwd_exec));
            if (use_sparse) {
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_idx, h_act_idx + a_off, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, train_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_tgt, h_act_tgt + a_off, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, train_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_act_msk, h_act_msk + a_off, (size_t)n_act * sizeof(float), cudaMemcpyHostToDevice, train_stream));
                if (fwd_layers_exec) {
                    LLM_CUDA_CHECK(cudaGraphLaunch(fwd_layers_exec, train_stream));
                } else {
                    m.layers_forward(d_tok, B, T, train_stream, d_doc, d_pos);
                }
                m.lm_head_ce_active(d_act_idx, d_act_tgt, d_act_msk, n_act, N, *h_grad_scale, nullptr, true, train_stream);
                if (bwd_layers_exec) {
                    LLM_CUDA_CHECK(cudaGraphLaunch(bwd_layers_exec, train_stream));
                } else {
                    m.layers_backward(d_tok, B, T, train_stream, d_doc, d_pos);
                }
            } else {
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_tgt + a_off, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, train_stream));
                LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_msk + a_off, (size_t)N * sizeof(float), cudaMemcpyHostToDevice, train_stream));
                if (fwd_bwd_exec) {
                    LLM_CUDA_CHECK(cudaGraphLaunch(fwd_bwd_exec, train_stream));
                } else {
                    m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, *h_grad_scale, nullptr, true, train_stream, d_doc, d_pos);
                }
            }
        }
        LLM_CUDA_CHECK(cudaMemcpyAsync(h_loss_sum, m.loss_accum, sizeof(float), cudaMemcpyDeviceToHost, train_stream));
        if (ddp && world_size > 1) {
            ddp->allreduce_sum_f32(rank, m.grad_buffer_base(), m.grad_buffer_floats(), train_stream);
        }

        float cur_lr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.lr, tc.min_lr_ratio);
        float cur_mlr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.muon_lr, tc.min_lr_ratio);
        float gnorm = opt.step(cur_lr, cur_mlr, tc.beta1, tc.beta2, tc.eps,
            tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, train_stream);
        LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));

        double global_loss_sum = (ddp && world_size > 1)
            ? ddp->allreduce_sum_f64(rank, (double)(*h_loss_sum))
            : (double)(*h_loss_sum);

        double dt = llm_wall_time() - ts0;
        long step_toks = (long)N * tc.grad_accum_steps;
        if (step >= warmup_bench) {
            t_measured += dt;
            measured_tokens += step_toks;
        }
        double mean_loss = total_valid > 0.0 ? (global_loss_sum / total_valid) : 0.0;

        if (rank == 0) {
            if (step == 0 || (step + 1) % tc.log_interval == 0 || step == tc.total_steps - 1) {
                printf("step=%4d/%d | loss=%.4f | gnorm=%.3f | lr=%.2e | dt=%.1fms | tok/s=%.0f\n",
                    step + 1, tc.total_steps, mean_loss, gnorm, cur_lr, dt * 1000.0, (double)step_toks / dt);
                fflush(stdout);
            }
            if (has_eval && tc.eval_interval > 0 && ((step + 1) % tc.eval_interval == 0 || step == tc.total_steps - 1)) {
                double ev_loss = eval_sft_shard(m, eval_shard, B, T, d_tok, d_tgt, d_msk, d_doc, d_pos,
                    d_act_idx, d_act_tgt, d_act_msk, train_stream);
                printf("[EVAL] step=%4d/%d | eval_loss=%.4f\n", step + 1, tc.total_steps, ev_loss);
                fflush(stdout);
            }
            if (tc.save_interval > 0 && (step + 1) % tc.save_interval == 0 && (step + 1) < tc.total_steps) {
                char ckpt_path[512], state_path[528];
                if (out_path && out_path[0]) snprintf(ckpt_path, sizeof(ckpt_path), "%s.step%d", out_path, step + 1);
                else snprintf(ckpt_path, sizeof(ckpt_path), "ckpt_step%d.pufllm", step + 1);
                snprintf(state_path, sizeof(state_path), "%s.pufckpt", ckpt_path);
                printf("[SFT] Saving periodic checkpoint -> %s (+ %s)\n", ckpt_path, state_path);
                m.save_weights(ckpt_path);
                opt.save_checkpoint(state_path, 0u, adapter_mode, lc, cfg, tc.use_muon != 0,
                    step + 1, cursor, seq_perm, shard.num_seqs, shuf_rng);
            }
        }
    }

    if (rank == 0) {
        double total_wall = llm_wall_time() - t_start;
        double steady_tps = t_measured > 0.0 ? ((double)measured_tokens / t_measured) : 0.0;
        printf("[SFT DONE] total_time=%.2fs | steady_tok/s=%.0f | skipped=%d | VRAM=%.2f GB\n",
            total_wall, steady_tps, opt.skipped_steps, used_gb);

        if (out_path && out_path[0]) {
            printf("[SFT] Saving checkpoint (LoRA merged if active) -> %s\n", out_path);
            m.save_weights(out_path);
        }
        if (ckpt_out_path && ckpt_out_path[0]) {
            printf("[SFT] Saving resumable optimizer state -> %s\n", ckpt_out_path);
            opt.save_checkpoint(ckpt_out_path, 0u, adapter_mode, lc, cfg, tc.use_muon != 0,
                tc.total_steps, cursor, seq_perm, shard.num_seqs, shuf_rng);
        }
    }

    free(seq_perm);
    free(h_act_cnt);
    if (fwd_bwd_exec) cudaGraphExecDestroy(fwd_bwd_exec);
    if (fwd_layers_exec) cudaGraphExecDestroy(fwd_layers_exec);
    if (bwd_layers_exec) cudaGraphExecDestroy(bwd_layers_exec);
    cudaStreamDestroy(train_stream);
    cudaFreeHost(h_tok); cudaFreeHost(h_tgt); cudaFreeHost(h_msk);
    cudaFreeHost(h_doc); cudaFreeHost(h_pos);
    cudaFreeHost(h_act_idx); cudaFreeHost(h_act_tgt); cudaFreeHost(h_act_msk);
    cudaFreeHost(h_grad_scale); cudaFreeHost(h_loss_sum);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_msk); cudaFree(d_doc); cudaFree(d_pos);
    cudaFree(d_act_idx); cudaFree(d_act_tgt); cudaFree(d_act_msk); cudaFree(d_grad_scale);
    opt.destroy();
    m.free_all();
    be.destroy();
}

static void run_sft(const char* model_path, const char* data_path, const char* out_path,
        const LLMTrainConfig& tc, const LLMLoRAConfig& lc, const char* eval_data_path = "",
        const char* resume_path = "", const char* ckpt_out_path = "") {
    SFTShard shard;
    shard.load(data_path);
    SFTShard eval_shard;
    bool has_eval = (eval_data_path && eval_data_path[0]);
    if (has_eval) eval_shard.load(eval_data_path);

    if (tc.gpus <= 1) {
        run_sft_worker(0, nullptr, shard, eval_shard, has_eval, model_path, out_path, tc, lc, resume_path, ckpt_out_path);
    } else {
        LLMDDPGroup ddp;
        ddp.init(tc.gpus, tc.ddp_sim != 0);
        std::vector<std::thread> workers;
        workers.reserve(tc.gpus);
        for (int r = 0; r < tc.gpus; r++) {
            workers.emplace_back([&, r]() {
                run_sft_worker(r, &ddp, shard, eval_shard, has_eval, model_path, out_path, tc, lc, resume_path, ckpt_out_path);
            });
        }
        for (auto& th : workers) th.join();
        ddp.destroy();
    }

    shard.free_all();
    if (has_eval) eval_shard.free_all();
}
