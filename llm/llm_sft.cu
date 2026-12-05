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
            if (m.lora[l].Aqkv) {
                opt.add_param(m.lora[l].Aqkv, m.lora_grads[l].Aqkv, nullptr, (size_t)3 * r * H, 3 * r, H, true, false);
                opt.add_param(m.lora[l].Bq, m.lora_grads[l].Bq, nullptr, (size_t)q_dim * r, q_dim, r, true, false);
                opt.add_param(m.lora[l].Bk, m.lora_grads[l].Bk, nullptr, (size_t)kv_dim * r, kv_dim, r, true, false);
                opt.add_param(m.lora[l].Bv, m.lora_grads[l].Bv, nullptr, (size_t)kv_dim * r, kv_dim, r, true, false);
                trainable += (size_t)3 * r * H + (size_t)(q_dim + 2 * kv_dim) * r;
            } else {
                add_ab(m.lora[l].Aq, m.lora[l].Bq, m.lora_grads[l].Aq, m.lora_grads[l].Bq, q_dim, H);
                add_ab(m.lora[l].Ak, m.lora[l].Bk, m.lora_grads[l].Ak, m.lora_grads[l].Bk, kv_dim, H);
                add_ab(m.lora[l].Av, m.lora[l].Bv, m.lora_grads[l].Av, m.lora_grads[l].Bv, kv_dim, H);
            }
            add_ab(m.lora[l].Ao, m.lora[l].Bo, m.lora_grads[l].Ao, m.lora_grads[l].Bo, H, q_dim);
            if (m.lora[l].Agu) {
                opt.add_param(m.lora[l].Agu, m.lora_grads[l].Agu, nullptr, (size_t)2 * r * H, 2 * r, H, true, false);
                opt.add_param(m.lora[l].Bg, m.lora_grads[l].Bg, nullptr, (size_t)F * r, F, r, true, false);
                opt.add_param(m.lora[l].Bu, m.lora_grads[l].Bu, nullptr, (size_t)F * r, F, r, true, false);
                trainable += (size_t)2 * r * H + (size_t)2 * F * r;
            } else {
                add_ab(m.lora[l].Ag, m.lora[l].Bg, m.lora_grads[l].Ag, m.lora_grads[l].Bg, F, H);
                add_ab(m.lora[l].Au, m.lora[l].Bu, m.lora_grads[l].Au, m.lora_grads[l].Bu, F, H);
            }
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
    printf("[SFT] model=%s | L=%d H=%d nh=%d nkv=%d d=%d V=%d | mode=%s (r=%d) | ckpt=%d | cg=%d | opt=%s\n",
        model_path, cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads,
        cfg.head_dim, cfg.vocab_size, lc.enabled() ? "LoRA" : "Full", lc.rank,
        tc.grad_checkpoint, tc.use_cudagraphs, tc.use_muon ? "Muon+AdamW" : "AdamW");
    printf("[SFT] trainable=%.2fM | data=%d seqs (T=%d) | B=%d accum=%d (eff_tok=%d) | VRAM=%.2f GB\n",
        (double)trainable / 1e6, shard.num_seqs, T, B, tc.grad_accum_steps,
        B * T * tc.grad_accum_steps, used_gb);

    cudaStream_t train_stream = nullptr;
    LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&train_stream, cudaStreamNonBlocking));

    int *d_tok = nullptr, *d_tgt = nullptr;
    float *d_msk = nullptr, *d_grad_scale = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, (size_t)N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_grad_scale, sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_tok, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_tgt, 0, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemset(d_msk, 0, (size_t)N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemset(d_grad_scale, 0, sizeof(float)));

    size_t step_N = (size_t)tc.grad_accum_steps * N;
    int *h_tok = nullptr, *h_tgt = nullptr;
    float *h_msk = nullptr, *h_grad_scale = nullptr, *h_loss_sum = nullptr;
    LLM_CUDA_CHECK(cudaHostAlloc(&h_tok, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_tgt, step_N * sizeof(int), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_msk, step_N * sizeof(float), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_grad_scale, sizeof(float), cudaHostAllocDefault));
    LLM_CUDA_CHECK(cudaHostAlloc(&h_loss_sum, sizeof(float), cudaHostAllocDefault));

    // Optional full-microstep CUDA Graph capture (eliminates ~800-1200 CPU kernel launches/micro-step!)
    cudaGraphExec_t fwd_bwd_exec = nullptr;
    if (tc.use_cudagraphs != 0) {
        // 1 eager warmup pass initializes cuBLAS/cuBLASLt workspaces cleanly before capture
        m.zero_grads(train_stream);
        LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), train_stream));
        m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, 0.0f, d_grad_scale, true, train_stream);
        LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));

        cudaGraph_t graph = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(train_stream, cudaStreamCaptureModeRelaxed));
        m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, 0.0f, d_grad_scale, true, train_stream);
        LLM_CUDA_CHECK(cudaStreamEndCapture(train_stream, &graph));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&fwd_bwd_exec, graph, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(graph));
        m.zero_grads(train_stream);
        LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));
    }

    int cursor = 0;
    double t_start = llm_wall_time();
    double t_measured = 0.0;
    long measured_tokens = 0;
    int warmup_bench = (tc.total_steps >= 5) ? 2 : 0;

    for (int step = 0; step < tc.total_steps; step++) {
        double ts0 = llm_wall_time();

        // Stage all grad_accum_steps micro-batches into pinned host memory & count valid tokens in 1 pass
        double total_valid = 0.0;
        for (int a = 0; a < tc.grad_accum_steps; a++) {
            size_t a_off = (size_t)a * N;
            for (int b = 0; b < B; b++) {
                int sidx = cursor % shard.num_seqs;
                cursor++;
                const int* st = shard.targets + (size_t)sidx * shard.seq_len;
                const float* sm = shard.mask + (size_t)sidx * shard.seq_len;
                memcpy(h_tok + a_off + (size_t)b * T, shard.tokens + (size_t)sidx * shard.seq_len, T * sizeof(int));
                memcpy(h_tgt + a_off + (size_t)b * T, st, T * sizeof(int));
                memcpy(h_msk + a_off + (size_t)b * T, sm, T * sizeof(float));
                for (int t = 0; t < T; t++) {
                    if (st[t] >= 0 && sm[t] > 0.0f) total_valid += sm[t];
                }
            }
        }
        *h_grad_scale = total_valid > 0.0 ? (float)(1.0 / total_valid) : 0.0f;

        m.zero_grads(train_stream);
        LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), train_stream));
        LLM_CUDA_CHECK(cudaMemcpyAsync(d_grad_scale, h_grad_scale, sizeof(float), cudaMemcpyHostToDevice, train_stream));

        for (int a = 0; a < tc.grad_accum_steps; a++) {
            size_t a_off = (size_t)a * N;
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok + a_off, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, train_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_tgt + a_off, (size_t)N * sizeof(int), cudaMemcpyHostToDevice, train_stream));
            LLM_CUDA_CHECK(cudaMemcpyAsync(d_msk, h_msk + a_off, (size_t)N * sizeof(float), cudaMemcpyHostToDevice, train_stream));
            if (fwd_bwd_exec) {
                LLM_CUDA_CHECK(cudaGraphLaunch(fwd_bwd_exec, train_stream));
            } else {
                m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, *h_grad_scale, nullptr, true, train_stream);
            }
        }
        LLM_CUDA_CHECK(cudaMemcpyAsync(h_loss_sum, m.loss_accum, sizeof(float), cudaMemcpyDeviceToHost, train_stream));

        float cur_lr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.lr, tc.min_lr_ratio);
        float cur_mlr = LLMOptimizer::cosine_lr(step, tc.warmup_steps, tc.total_steps, tc.muon_lr, tc.min_lr_ratio);
        float gnorm = opt.step(cur_lr, cur_mlr, tc.beta1, tc.beta2, tc.eps,
            tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, train_stream);
        LLM_CUDA_CHECK(cudaStreamSynchronize(train_stream));

        double dt = llm_wall_time() - ts0;
        long step_toks = (long)N * tc.grad_accum_steps;
        if (step >= warmup_bench) {
            t_measured += dt;
            measured_tokens += step_toks;
        }
        double mean_loss = total_valid > 0.0 ? ((double)(*h_loss_sum) / total_valid) : 0.0;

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

    if (fwd_bwd_exec) cudaGraphExecDestroy(fwd_bwd_exec);
    cudaStreamDestroy(train_stream);
    cudaFreeHost(h_tok); cudaFreeHost(h_tgt); cudaFreeHost(h_msk);
    cudaFreeHost(h_grad_scale); cudaFreeHost(h_loss_sum);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_msk); cudaFree(d_grad_scale);
    opt.destroy();
    m.free_all();
    shard.free_all();
    be.destroy();
}
