#pragma once
#include "llm_optim.cu"
#include <time.h>

static constexpr uint32_t PUFDATA_MAGIC = 0x54444650u; // "PFDT"

struct SFTShard {
    int num_seqs = 0;
    int seq_len = 0;
    int* tokens = nullptr;     // (num_seqs, seq_len)
    int* targets = nullptr;    // (num_seqs, seq_len)
    float* mask = nullptr;     // (num_seqs, seq_len)

    void load(const char* path) {
        FILE* fp = fopen(path, "rb");
        assert(fp && "failed to open .pufdata shard");
        uint32_t magic = 0, ver = 0;
        assert(fread(&magic, 4, 1, fp) == 1 && magic == PUFDATA_MAGIC);
        assert(fread(&ver, 4, 1, fp) == 1 && ver == 1);
        assert(fread(&num_seqs, 4, 1, fp) == 1);
        assert(fread(&seq_len, 4, 1, fp) == 1);
        size_t total = (size_t)num_seqs * seq_len;
        tokens = (int*)malloc(total * sizeof(int));
        targets = (int*)malloc(total * sizeof(int));
        mask = (float*)malloc(total * sizeof(float));
        assert(fread(tokens, sizeof(int), total, fp) == total);
        assert(fread(targets, sizeof(int), total, fp) == total);
        assert(fread(mask, sizeof(float), total, fp) == total);
        fclose(fp);
    }

    void free_all() {
        free(tokens); free(targets); free(mask);
        tokens = nullptr; targets = nullptr; mask = nullptr;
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
    int q_dim = m.cfg.q_dim(), kv_dim = m.cfg.kv_dim(), qkv_dim = m.cfg.qkv_dim();
    int F = m.cfg.intermediate_size, d = m.cfg.head_dim;

    if (m.lora_cfg.enabled()) {
        int r = m.lora_cfg.rank;
        for (int l = 0; l < L; l++) {
            auto add_ab = [&](llm_t* A, llm_t* B, llm_t* dA, llm_t* dB, int Out, int In) {
                if (!A || !B) return;
                opt.add_param(A, dA, nullptr, (size_t)r * In, r, In, true, false);
                opt.add_param(B, dB, nullptr, (size_t)Out * r, Out, r, true, false);
                trainable += (size_t)r * In + (size_t)Out * r;
            };
            add_ab(m.lora[l].Aq, m.lora[l].Bq, m.lora_grads[l].Aq, m.lora_grads[l].Bq, q_dim, H);
            add_ab(m.lora[l].Ak, m.lora[l].Bk, m.lora_grads[l].Ak, m.lora_grads[l].Bk, kv_dim, H);
            add_ab(m.lora[l].Av, m.lora[l].Bv, m.lora_grads[l].Av, m.lora_grads[l].Bv, kv_dim, H);
            add_ab(m.lora[l].Ao, m.lora[l].Bo, m.lora_grads[l].Ao, m.lora_grads[l].Bo, H, q_dim);
            add_ab(m.lora[l].Ag, m.lora[l].Bg, m.lora_grads[l].Ag, m.lora_grads[l].Bg, F, H);
            add_ab(m.lora[l].Au, m.lora[l].Bu, m.lora_grads[l].Au, m.lora_grads[l].Bu, F, H);
            add_ab(m.lora[l].Ad, m.lora[l].Bd, m.lora_grads[l].Ad, m.lora_grads[l].Bd, H, F);
        }
    } else {
        opt.add_param(m.embed, nullptr, m.d_embed_f32, (size_t)V * H, V, H, true, false);
        trainable += (size_t)V * H;
        for (int l = 0; l < L; l++) {
            opt.add_param(m.layers[l].norm1, nullptr, m.grads[l].norm1_f32, H, 0, 0, false, false);
            opt.add_param(m.layers[l].w_qkv, m.grads[l].w_qkv, nullptr, (size_t)qkv_dim * H, qkv_dim, H, true, use_muon);
            trainable += H + (size_t)qkv_dim * H;
            if (m.cfg.has_qkv_bias) {
                opt.add_param(m.layers[l].b_qkv, nullptr, m.grads[l].b_qkv_f32, qkv_dim, 0, 0, false, false);
                trainable += qkv_dim;
            }
            if (m.cfg.has_qk_norm) {
                opt.add_param(m.layers[l].q_norm, nullptr, m.grads[l].q_norm_f32, d, 0, 0, false, false);
                opt.add_param(m.layers[l].k_norm, nullptr, m.grads[l].k_norm_f32, d, 0, 0, false, false);
                trainable += 2 * d;
            }
            opt.add_param(m.layers[l].w_o, m.grads[l].w_o, nullptr, (size_t)H * q_dim, H, q_dim, true, use_muon);
            opt.add_param(m.layers[l].norm2, nullptr, m.grads[l].norm2_f32, H, 0, 0, false, false);
            opt.add_param(m.layers[l].w_gate_up, m.grads[l].w_gate_up, nullptr, (size_t)2 * F * H, 2 * F, H, true, use_muon);
            opt.add_param(m.layers[l].w_down, m.grads[l].w_down, nullptr, (size_t)H * F, H, F, true, use_muon);
            trainable += (size_t)H * q_dim + H + (size_t)2 * F * H + (size_t)H * F;
        }
        opt.add_param(m.final_norm, nullptr, m.d_final_norm_f32, H, 0, 0, false, false);
        trainable += H;
        if (!m.cfg.tie_word_embeddings) {
            opt.add_param(m.lm_head, m.d_lm_head, nullptr, (size_t)V * H, V, H, true, false);
            trainable += (size_t)V * H;
        }
    }
    return trainable;
}

static void run_sft(const char* model_path, const char* data_path, const char* out_path,
        const LLMTrainConfig& tc, const LLMLoRAConfig& lc) {
    LLMBackend be;
    be.init(tc.backend, 0, true);

    SFTShard shard;
    shard.load(data_path);
    int T = (tc.seq_len > 0 && tc.seq_len <= shard.seq_len) ? tc.seq_len : shard.seq_len;
    int B = tc.micro_batch_size;
    int N = B * T;

    LLMModelConfig cfg = LLMModel::read_header(model_path);
    LLMModel m;
    m.init_params(cfg, &be);
    m.load_weights(model_path);
    if (lc.enabled()) m.init_lora(lc, (uint64_t)tc.seed);
    m.init_train(B, T, tc.ce_chunk_tokens, tc.grad_checkpoint != 0, !lc.enabled());

    LLMOptimizer opt;
    size_t trainable = register_model_with_optimizer(m, opt, tc.use_muon != 0);
    opt.init(&be);

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);
    printf("[SFT] model=%s | L=%d H=%d nh=%d nkv=%d d=%d V=%d | mode=%s (r=%d) | ckpt=%d | opt=%s\n",
        model_path, cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads,
        cfg.head_dim, cfg.vocab_size, lc.enabled() ? "LoRA" : "Full", lc.rank,
        tc.grad_checkpoint, tc.use_muon ? "Muon+AdamW" : "AdamW");
    printf("[SFT] trainable=%.2fM | data=%d seqs (T=%d) | B=%d accum=%d (eff_tok=%d) | VRAM=%.2f GB\n",
        (double)trainable / 1e6, shard.num_seqs, T, B, tc.grad_accum_steps,
        B * T * tc.grad_accum_steps, used_gb);

    int *d_tok = nullptr, *d_tgt = nullptr;
    float *d_msk = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, (size_t)N * sizeof(float)));

    int* h_tok = (int*)malloc((size_t)N * sizeof(int));
    int* h_tgt = (int*)malloc((size_t)N * sizeof(int));
    float* h_msk = (float*)malloc((size_t)N * sizeof(float));

    int cursor = 0;
    double t_start = llm_wall_time();
    double t_measured = 0.0;
    long measured_tokens = 0;
    int warmup_bench = (tc.total_steps >= 5) ? 2 : 0;

    for (int step = 0; step < tc.total_steps; step++) {
        double ts0 = llm_wall_time();
        m.zero_grads(0);

        // Pre-count total valid tokens across grad_accum_steps for exact loss scaling
        double total_valid = 0.0;
        int start_cursor = cursor;
        for (int a = 0; a < tc.grad_accum_steps; a++) {
            for (int b = 0; b < B; b++) {
                int sidx = (start_cursor + a * B + b) % shard.num_seqs;
                const int* st = shard.targets + (size_t)sidx * shard.seq_len;
                const float* sm = shard.mask + (size_t)sidx * shard.seq_len;
                for (int t = 0; t < T; t++) {
                    if (st[t] >= 0 && sm[t] > 0.0f) total_valid += sm[t];
                }
            }
        }
        float grad_scale = total_valid > 0.0 ? (float)(1.0 / total_valid) : 0.0f;

        double step_loss_sum = 0.0;
        for (int a = 0; a < tc.grad_accum_steps; a++) {
            for (int b = 0; b < B; b++) {
                int sidx = cursor % shard.num_seqs;
                cursor++;
                memcpy(h_tok + (size_t)b * T, shard.tokens + (size_t)sidx * shard.seq_len, T * sizeof(int));
                memcpy(h_tgt + (size_t)b * T, shard.targets + (size_t)sidx * shard.seq_len, T * sizeof(int));
                memcpy(h_msk + (size_t)b * T, shard.mask + (size_t)sidx * shard.seq_len, T * sizeof(float));
            }
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, 0));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_tgt, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, 0));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_msk, (size_t)N * sizeof(float), cudaMemcpyHostToDevice, 0));
            step_loss_sum += m.forward_backward(d_tok, d_tgt, d_msk, B, T, grad_scale, true, 0);
        }

        float cur_lr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.lr, tc.min_lr_ratio);
        float cur_mlr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.muon_lr, tc.min_lr_ratio);
        float gnorm = opt.step(cur_lr, cur_mlr, tc.beta1, tc.beta2, tc.eps,
            tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());

        double dt = llm_wall_time() - ts0;
        long step_toks = (long)N * tc.grad_accum_steps;
        if (step >= warmup_bench) {
            t_measured += dt;
            measured_tokens += step_toks;
        }
        double mean_loss = total_valid > 0.0 ? (step_loss_sum / total_valid) : 0.0;

        if (step == 0 || (step + 1) % tc.log_interval == 0 || step == tc.total_steps - 1) {
            printf("step=%4d/%d | loss=%.4f | gnorm=%.3f | lr=%.2e | dt=%.1fms | tok/s=%.0f\n",
                step + 1, tc.total_steps, mean_loss, gnorm, cur_lr, dt * 1000.0, (double)step_toks / dt);
            fflush(stdout);
        }
    }

    double total_wall = llm_wall_time() - t_start;
    double steady_tps = t_measured > 0.0 ? ((double)measured_tokens / t_measured) : 0.0;
    printf("[SFT DONE] total_time=%.2fs | steady_tok/s=%.0f | VRAM=%.2f GB\n",
        total_wall, steady_tps, used_gb);

    if (out_path && out_path[0]) {
        printf("[SFT] Saving checkpoint (LoRA merged if active) -> %s\n", out_path);
        m.save_weights(out_path);
    }

    free(h_tok); free(h_tgt); free(h_msk);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_msk);
    opt.destroy();
    m.free_all();
    shard.free_all();
    be.destroy();
}
