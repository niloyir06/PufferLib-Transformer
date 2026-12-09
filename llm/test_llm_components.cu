#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llm_sft.cu"
#include "llm_generate.cu"
#include "llm_grpo.cu"
#include "llm_multiturn_grpo.cu"

static void dump_f32_gpu(FILE* fp, const float* d_ptr, size_t elems) {
    float* h = (float*)malloc(elems * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h, d_ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
    LLM_FWRITE(h, sizeof(float), elems, fp);
    free(h);
}

static void load_f32_to_llm(FILE* fp, llm_t* d_ptr, size_t elems) {
    float* f = (float*)malloc(elems * sizeof(float));
    LLM_FREAD(f, sizeof(float), elems, fp);
    llm_t* h = (llm_t*)malloc(elems * sizeof(llm_t));
    for (size_t i = 0; i < elems; i++) h[i] = llm_from_f32(f[i]);
    LLM_CUDA_CHECK(cudaMemcpy(d_ptr, h, elems * sizeof(llm_t), cudaMemcpyHostToDevice));
    free(h);
    free(f);
}

// 1. LoRA Gradient Parity: load exact A & B weights from file, run fwd+bwd, dump loss + all FP32 LoRA grads!
static void cmd_lora_parity(const char* mod_p, const char* bat_p, const char* lora_p,
        const char* out_p, const char* backend_name, int grad_ckpt, int rank, float alpha) {
    FILE* bf = fopen(bat_p, "rb");
    LLM_CHECK(bf != nullptr, "failed to open batch");
    int B, T, ce_chunk;
    LLM_FREAD(&B, 4, 1, bf);
    LLM_FREAD(&T, 4, 1, bf);
    LLM_FREAD(&ce_chunk, 4, 1, bf);
    int N = B * T;
    int* h_tok = (int*)malloc(N * sizeof(int));
    int* h_tgt = (int*)malloc(N * sizeof(int));
    float* h_msk = (float*)malloc(N * sizeof(float));
    LLM_FREAD(h_tok, sizeof(int), N, bf);
    LLM_FREAD(h_tgt, sizeof(int), N, bf);
    LLM_FREAD(h_msk, sizeof(float), N, bf);
    fclose(bf);

    float valid_sum = 0.0f;
    for (int i = 0; i < N; i++) if (h_tgt[i] >= 0 && h_msk[i] > 0.0f) valid_sum += h_msk[i];
    float grad_scale = valid_sum > 0.0f ? (1.0f / valid_sum) : 0.0f;

    LLMBackend be;
    be.init(backend_name, 0, false);
    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(mod_p, &file_dtype);
    LLMModel m;
    m.init_params(cfg, &be, file_dtype == PUFLLM_DTYPE_NF4);
    m.load_weights(mod_p);
    LLMLoRAConfig lc;
    lc.rank = rank;
    lc.alpha = alpha;
    m.init_lora(lc, 73ULL);
    m.init_train(B, T, ce_chunk, grad_ckpt != 0, false);

    // Overwrite LoRA A & B with exact test tensors (non-zero B!) from Python
    FILE* lf = fopen(lora_p, "rb");
    LLM_CHECK(lf != nullptr, "failed to open lora_init");
    int L = cfg.num_layers, H = cfg.hidden_size, F = cfg.intermediate_size;
    int q_dim = cfg.q_dim(), q_proj_dim = cfg.q_proj_dim(), kv_dim = cfg.kv_dim();
    int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
    for (int l = 0; l < L; l++) {
        if (cfg.is_linear_layer(l)) {
            load_f32_to_llm(lf, m.lora[l].A_in_qkv, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].B_in_qkv, (size_t)conv_dim * rank);
            load_f32_to_llm(lf, m.lora[l].A_in_z,   (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].B_in_z,   (size_t)val_dim * rank);
            load_f32_to_llm(lf, m.lora[l].A_out,    (size_t)rank * val_dim);
            load_f32_to_llm(lf, m.lora[l].B_out,    (size_t)H * rank);
        } else {
            load_f32_to_llm(lf, m.lora[l].Aq, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].Bq, (size_t)q_proj_dim * rank);
            load_f32_to_llm(lf, m.lora[l].Ak, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].Bk, (size_t)kv_dim * rank);
            load_f32_to_llm(lf, m.lora[l].Av, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].Bv, (size_t)kv_dim * rank);
            load_f32_to_llm(lf, m.lora[l].Ao, (size_t)rank * q_dim);
            load_f32_to_llm(lf, m.lora[l].Bo, (size_t)H * rank);
        }
        load_f32_to_llm(lf, m.lora[l].Ag, (size_t)rank * H);
        load_f32_to_llm(lf, m.lora[l].Bg, (size_t)F * rank);
        load_f32_to_llm(lf, m.lora[l].Au, (size_t)rank * H);
        load_f32_to_llm(lf, m.lora[l].Bu, (size_t)F * rank);
        load_f32_to_llm(lf, m.lora[l].Ad, (size_t)rank * F);
        load_f32_to_llm(lf, m.lora[l].Bd, (size_t)H * rank);
    }
    fclose(lf);

    int *d_tok, *d_tgt;
    float *d_msk;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, N * sizeof(float), cudaMemcpyHostToDevice));

    m.zero_grads(0);
    float loss_sum = m.forward_backward(d_tok, d_tgt, d_msk, B, T, grad_scale, true, 0);
    float mean_loss = loss_sum / valid_sum;

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open out");
    LLM_FWRITE(&mean_loss, sizeof(float), 1, of);
    for (int l = 0; l < L; l++) {
        if (cfg.is_linear_layer(l)) {
            dump_f32_gpu(of, m.lora_grads[l].A_in_qkv, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].B_in_qkv, (size_t)conv_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].A_in_z,   (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].B_in_z,   (size_t)val_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].A_out,    (size_t)rank * val_dim);
            dump_f32_gpu(of, m.lora_grads[l].B_out,    (size_t)H * rank);
        } else {
            dump_f32_gpu(of, m.lora_grads[l].Aq, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].Bq, (size_t)q_proj_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].Ak, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].Bk, (size_t)kv_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].Av, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].Bv, (size_t)kv_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].Ao, (size_t)rank * q_dim);
            dump_f32_gpu(of, m.lora_grads[l].Bo, (size_t)H * rank);
        }
        dump_f32_gpu(of, m.lora_grads[l].Ag, (size_t)rank * H);
        dump_f32_gpu(of, m.lora_grads[l].Bg, (size_t)F * rank);
        dump_f32_gpu(of, m.lora_grads[l].Au, (size_t)rank * H);
        dump_f32_gpu(of, m.lora_grads[l].Bu, (size_t)F * rank);
        dump_f32_gpu(of, m.lora_grads[l].Ad, (size_t)rank * F);
        dump_f32_gpu(of, m.lora_grads[l].Bd, (size_t)H * rank);
    }
    fclose(of);

    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_msk);
    free(h_tok); free(h_tgt); free(h_msk);
    m.free_all();
    be.destroy();
}

// 2. GRPO Gradient & Full-Weight Ref KL Parity: compares logprobs, metrics, and all grads vs PyTorch!
static void cmd_grpo_parity(const char* mod_p, const char* ref_mod_p, const char* bat_p,
        const char* out_p, const char* backend_name) {
    FILE* bf = fopen(bat_p, "rb");
    LLM_CHECK(bf != nullptr, "failed to open grpo batch");
    int B, T, ce_chunk;
    float inv_T, clip_eps, kl_coef;
    LLM_FREAD(&B, 4, 1, bf);
    LLM_FREAD(&T, 4, 1, bf);
    LLM_FREAD(&ce_chunk, 4, 1, bf);
    LLM_FREAD(&inv_T, 4, 1, bf);
    LLM_FREAD(&clip_eps, 4, 1, bf);
    LLM_FREAD(&kl_coef, 4, 1, bf);
    int N = B * T;
    int* h_tok = (int*)malloc(N * sizeof(int));
    int* h_tgt = (int*)malloc(N * sizeof(int));
    int* h_doc = (int*)malloc(N * sizeof(int));
    int* h_pos = (int*)malloc(N * sizeof(int));
    float* h_msk = (float*)malloc(N * sizeof(float));
    float* h_olp = (float*)malloc(N * sizeof(float));
    float* h_adv = (float*)malloc(N * sizeof(float));
    LLM_FREAD(h_tok, sizeof(int), N, bf);
    LLM_FREAD(h_tgt, sizeof(int), N, bf);
    LLM_FREAD(h_doc, sizeof(int), N, bf);
    LLM_FREAD(h_pos, sizeof(int), N, bf);
    LLM_FREAD(h_msk, sizeof(float), N, bf);
    LLM_FREAD(h_olp, sizeof(float), N, bf);
    LLM_FREAD(h_adv, sizeof(float), N, bf);
    fclose(bf);

    float valid_sum = 0.0f;
    for (int i = 0; i < N; i++) if (h_tgt[i] >= 0 && h_msk[i] > 0.0f) valid_sum += h_msk[i];
    float grad_scale = valid_sum > 0.0f ? (1.0f / valid_sum) : 0.0f;

    LLMBackend be;
    be.init(backend_name, 0, false);
    LLMModelConfig cfg = LLMModel::read_header(mod_p);
    LLMModel m;
    m.init_params(cfg, &be);
    m.load_weights(ref_mod_p);
    void* ref_base = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&ref_base, m.param_alloc.total_bytes));
    LLM_CUDA_CHECK(cudaMemcpy(ref_base, m.param_alloc.base, m.param_alloc.total_bytes, cudaMemcpyDeviceToDevice));
    m.load_weights(mod_p);
    m.init_train(B, T, ce_chunk, false, true);

    int *d_tok, *d_tgt, *d_doc, *d_pos;
    float *d_msk, *d_olp, *d_cur_lp, *d_ref_lp, *d_adv, *d_metrics;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_doc, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_olp, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_cur_lp, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_ref_lp, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_adv, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_metrics, 3 * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_doc, h_doc, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_pos, h_pos, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, N * sizeof(float), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_olp, h_olp, N * sizeof(float), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_adv, h_adv, N * sizeof(float), cudaMemcpyHostToDevice));

    // Compute live policy cur_lp & full-weight rebased ref_lp!
    model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_cur_lp, B, T, inv_T, 0, d_doc, d_pos);
    m.rebase_params(ref_base);
    model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_ref_lp, B, T, inv_T, 0, d_doc, d_pos);
    m.rebase_params(m.param_alloc.base);

    m.zero_grads(0);
    LLM_CUDA_CHECK(cudaMemset(d_metrics, 0, 3 * sizeof(float)));
    model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, d_olp, d_ref_lp, d_adv, d_metrics,
        B, T, inv_T, clip_eps, kl_coef, grad_scale, nullptr, 0, d_doc, d_pos);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open grpo out");
    dump_f32_gpu(of, d_cur_lp, N);
    dump_f32_gpu(of, d_ref_lp, N);
    dump_f32_gpu(of, d_metrics, 3);
    int L = cfg.num_layers, H = cfg.hidden_size, V = cfg.vocab_size;
    int q_dim = cfg.q_dim(), qkv_dim = cfg.qkv_dim(), F = cfg.intermediate_size;
    dump_f32_gpu(of, m.d_embed_f32, (size_t)V * H);
    for (int l = 0; l < L; l++) {
        dump_f32_gpu(of, m.grads[l].w_qkv, (size_t)qkv_dim * H);
        dump_f32_gpu(of, m.grads[l].w_o, (size_t)H * q_dim);
        dump_f32_gpu(of, m.grads[l].w_gate_up, (size_t)2 * F * H);
        dump_f32_gpu(of, m.grads[l].w_down, (size_t)H * F);
    }
    fclose(of);

    cudaFree(ref_base);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_doc); cudaFree(d_pos);
    cudaFree(d_msk); cudaFree(d_olp); cudaFree(d_cur_lp); cudaFree(d_ref_lp);
    cudaFree(d_adv); cudaFree(d_metrics);
    free(h_tok); free(h_tgt); free(h_doc); free(h_pos);
    free(h_msk); free(h_olp); free(h_adv);
    m.free_all();
    be.destroy();
}

// 3. Optimizer Parity + NaN/Inf Skip Guard + Zero-Sync Muon Test!
static void cmd_optim_test(const char* in_p, const char* out_p) {
    FILE* inf = fopen(in_p, "rb");
    LLM_CHECK(inf != nullptr, "failed to open optim input");
    int R, C;
    float lr, wd, max_gnorm;
    LLM_FREAD(&R, 4, 1, inf);
    LLM_FREAD(&C, 4, 1, inf);
    LLM_FREAD(&lr, 4, 1, inf);
    LLM_FREAD(&wd, 4, 1, inf);
    LLM_FREAD(&max_gnorm, 4, 1, inf);
    size_t n = (size_t)R * C;
    float* h_w0 = (float*)malloc(n * sizeof(float));
    float* h_g1 = (float*)malloc(n * sizeof(float));
    float* h_g2 = (float*)malloc(n * sizeof(float));
    LLM_FREAD(h_w0, sizeof(float), n, inf);
    LLM_FREAD(h_g1, sizeof(float), n, inf);
    LLM_FREAD(h_g2, sizeof(float), n, inf);
    fclose(inf);

    LLMBackend be;
    be.init("auto", 0, false);

    llm_t* d_w = nullptr;
    float* d_g = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_w, n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_g, n * sizeof(float)));
    llm_t* h_w_llm = (llm_t*)malloc(n * sizeof(llm_t));
    for (size_t i = 0; i < n; i++) h_w_llm[i] = llm_from_f32(h_w0[i]);
    LLM_CUDA_CHECK(cudaMemcpy(d_w, h_w_llm, n * sizeof(llm_t), cudaMemcpyHostToDevice));

    LLMOptimizer opt;
    opt.add_param(d_w, d_g, n, R, C, true, false);
    opt.init(&be);

    // Step 1 (valid)
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_g1, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn1 = opt.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    // Snapshot master weights before NaN step
    float* h_before_nan = (float*)malloc(n * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h_before_nan, opt.masters[0], n * sizeof(float), cudaMemcpyDeviceToHost));

    // Step 2 (INJECT NaN into gradient -> MUST skip and leave weights BIT-FOR-BIT unchanged!)
    float* h_gnan = (float*)malloc(n * sizeof(float));
    memcpy(h_gnan, h_g2, n * sizeof(float));
    h_gnan[n / 2] = NAN;
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_gnan, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn_nan = opt.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CHECK(isnan(gn_nan) && opt.skipped_steps == 1 && opt.step_count == 1, "NaN step was NOT skipped!");

    float* h_after_nan = (float*)malloc(n * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h_after_nan, opt.masters[0], n * sizeof(float), cudaMemcpyDeviceToHost));
    LLM_CHECK(memcmp(h_before_nan, h_after_nan, n * sizeof(float)) == 0, "NaN step corrupted master weights!");

    // Step 3 (valid g2 -> step_count becomes 2, must match PyTorch 2-step AdamW!)
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_g2, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn2 = opt.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CHECK(isfinite(gn2) && opt.step_count == 2 && opt.skipped_steps == 1, "Valid step after NaN failed!");

    // Also verify zero-sync Muon step produces finite updated weights
    llm_t* d_wm = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_wm, n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMemcpy(d_wm, h_w_llm, n * sizeof(llm_t), cudaMemcpyHostToDevice));
    LLMOptimizer opt_m;
    opt_m.add_param(d_wm, d_g, n, R, C, true, true);
    opt_m.init(&be);
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_g1, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn_m = opt_m.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CHECK(isfinite(gn_m), "Muon step returned non-finite gnorm");
    float* h_muon_out = (float*)malloc(n * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h_muon_out, opt_m.masters[0], n * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++) LLM_CHECK(isfinite(h_muon_out[i]), "Muon produced non-finite weight");

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open optim out");
    LLM_FWRITE(&gn1, sizeof(float), 1, of);
    LLM_FWRITE(&gn2, sizeof(float), 1, of);
    dump_f32_gpu(of, opt.masters[0], n);
    fclose(of);

    free(h_w0); free(h_g1); free(h_g2); free(h_w_llm);
    free(h_before_nan); free(h_after_nan); free(h_gnan); free(h_muon_out);
    cudaFree(d_w); cudaFree(d_g); cudaFree(d_wm);
    opt.destroy(); opt_m.destroy(); be.destroy();
}

// 4. Variable-length left-padded Generation + EOS stop + RNG non-collision test!
static void cmd_gen_leftpad(const char* mod_p, const char* in_p, const char* out_p,
        int max_new, float temp, uint64_t seed, int eos_id, const char* backend_name) {
    FILE* inf = fopen(in_p, "rb");
    LLM_CHECK(inf != nullptr, "failed to open prompts bin");
    int B, P_len;
    LLM_FREAD(&B, 4, 1, inf);
    LLM_FREAD(&P_len, 4, 1, inf);
    int* h_prompts = (int*)malloc((size_t)B * P_len * sizeof(int));
    int* h_pstarts = (int*)malloc((size_t)B * sizeof(int));
    LLM_FREAD(h_prompts, sizeof(int), (size_t)B * P_len, inf);
    LLM_FREAD(h_pstarts, sizeof(int), (size_t)B, inf);
    fclose(inf);

    LLMBackend be;
    be.init(backend_name, 0, false);
    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(mod_p, &file_dtype);
    LLMModel m;
    m.init_params(cfg, &be, file_dtype == PUFLLM_DTYPE_NF4);
    m.load_weights(mod_p);

    LLMGenerator gen;
    gen.init(&m, B, P_len + max_new, P_len);
    int* h_out = (int*)malloc((size_t)B * max_new * sizeof(int));
    gen.generate_batch(h_prompts, B, P_len, max_new, temp, seed, h_out, nullptr, h_pstarts, eos_id);

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open gen out");
    LLM_FWRITE(h_out, sizeof(int), (size_t)B * max_new, of);
    fclose(of);

    free(h_prompts); free(h_pstarts); free(h_out);
    gen.free_all(); m.free_all(); be.destroy();
}

// 5. GSM8K answer extraction verifier test!
static void cmd_gsm8k_verifier_test() {
    struct Case { const char* txt; bool expect_found; long long expect_val; int expect_hash; };
    Case cases[] = {
        {"Step 1: 5 + 7 = 12.\n#### 12", true, 12, 1},
        {"Total cost is $1,250.\n#### $1,250", true, 1250, 1},
        {"Net change: -42.\n#### -42", true, -42, 1},
        {"Exact dollars: #### 350.00", true, 350, 1},
        {"Wait #### 10, actually no, #### 1,024.", true, 1024, 1},
        {"Boxed: #### \\boxed{789}", true, 789, 1},
        {"Non-integer after hash: #### 12.5", false, 0, 1},
        {"No hash fallback: 10 + 20 = 30.", true, 30, 0},
        {"No hash with commas: Total is 12,345 dollars.", true, 12345, 0},
        {"No hash subtraction: 10-3", true, 3, 0},
        {"No hash negative: The delta is -17.", true, -17, 0},
        {"No hash trailing float: 100 / 8 = 12.5", false, 0, 0},
        {"No hash float then int: 12.5 * 2 = 25", true, 25, 0},
        {"No numbers at all here.", false, 0, 0},
    };
    int n = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int i = 0; i < n; i++) {
        long long val = 0;
        int hh = -1;
        bool ok = llm_extract_gsm8k_answer(cases[i].txt, (int)strlen(cases[i].txt), &val, &hh);
        LLM_CHECK(ok == cases[i].expect_found && hh == cases[i].expect_hash
            && (!ok || val == cases[i].expect_val),
            "gsm8k verifier unit test mismatch");
    }
    // Long CoT (> 1500 chars) must NOT truncate before ####!
    char long_buf[2048];
    memset(long_buf, 'a', 1500);
    strcpy(long_buf + 1500, "\nTherefore #### 9,876");
    long long lv = 0; int lhh = 0;
    bool lok = llm_extract_gsm8k_answer(long_buf, (int)strlen(long_buf), &lv, &lhh);
    LLM_CHECK(lok && lhh == 1 && lv == 9876, "gsm8k long CoT verifier test failed");
    printf("[PASS] gsm8k_verifier_test (%d cases + >1500-char CoT)\n", n);
}

// 6. Exact GPU Top-k / Top-p Sampling distribution & support test!
static void cmd_topk_topp_test() {
    const int B = 2048, V = 2048;
    float probs5[5] = {0.35f, 0.25f, 0.15f, 0.10f, 0.05f};
    float tail_p = 0.10f / (float)(V - 5);
    llm_t* h_logits = (llm_t*)malloc((size_t)B * V * sizeof(llm_t));
    for (int b = 0; b < B; b++) {
        for (int v = 0; v < V; v++) {
            float p = (v < 5) ? probs5[v] : tail_p;
            h_logits[(size_t)b * V + v] = llm_from_f32(logf(p));
        }
    }
    llm_t* d_logits = nullptr;
    int* d_tok = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_logits, (size_t)B * V * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, (size_t)B * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemcpy(d_logits, h_logits, (size_t)B * V * sizeof(llm_t), cudaMemcpyHostToDevice));
    int* h_tok = (int*)malloc((size_t)B * sizeof(int));

    auto run_case = [&](int top_k, float top_p, int max_allowed, const float* expect_freq, const char* label) {
        llm_sample_logits_kernel<<<B, 256>>>(d_tok, nullptr, nullptr, nullptr, nullptr,
            d_logits, B, V, 1.0f, top_k, top_p, 777ULL, nullptr, 0, nullptr, 1, -1);
        LLM_CUDA_CHECK(cudaMemcpy(h_tok, d_tok, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
        int cnt[8] = {0};
        for (int b = 0; b < B; b++) {
            LLM_CHECK(h_tok[b] >= 0 && h_tok[b] <= max_allowed, "top-k/top-p sampled out-of-support token!");
            if (h_tok[b] < 8) cnt[h_tok[b]]++;
        }
        if (expect_freq) {
            for (int k = 0; k <= max_allowed; k++) {
                float f = (float)cnt[k] / (float)B;
                LLM_CHECK(fabsf(f - expect_freq[k]) < 0.04f, "top-k/top-p empirical frequency mismatch!");
            }
        }
        printf("  [PASS %s] 100%% in [0..%d], freq=[%.3f, %.3f, %.3f]\n",
            label, max_allowed, (float)cnt[0] / B, (float)cnt[1] / B, (float)cnt[2] / B);
    };

    float exp_k3[3] = {0.35f / 0.75f, 0.25f / 0.75f, 0.15f / 0.75f};
    run_case(3, 1.0f, 2, exp_k3, "top_k=3");
    run_case(0, 0.72f, 2, exp_k3, "top_p=0.72");
    float exp_k1[1] = {1.0f};
    run_case(1, 1.0f, 0, exp_k1, "top_k=1");
    float exp_kp[2] = {0.35f / 0.60f, 0.25f / 0.60f};
    run_case(5, 0.65f, 1, exp_kp, "top_k=5+top_p=0.65");

    free(h_logits); free(h_tok);
    cudaFree(d_logits); cudaFree(d_tok);
    printf("[PASS] topk_topp_test (all 4 support & distribution checks passed!)\n");
}

// 7. 4-bit NF4 Quantize/Dequantize & Fused W4A16 Decode GEMV vs dequant+cuBLAS parity test!
static void cmd_nf4_kernel_test() {
    LLMBackend be;
    be.init("auto", 0, false);
    int shapes[2][2] = {{256, 512}, {384, 896}}; // tests both multiple-of-256 and tail-loop (896 = 3*256+128)!
    int Ms[7] = {1, 2, 4, 7, 8, 13, 16};
    uint64_t rng = 123456789ULL;
    auto next_norm = [&]() -> float {
        auto u = [&]() {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            return ((float)((z >> 40) & 0xFFFFFFu) + 1.0f) / (float)0x1000001u;
        };
        return sqrtf(-2.0f * logf(u())) * cosf(6.2831853f * u()) * 0.05f;
    };

    for (int s = 0; s < 2; s++) {
        int Out = shapes[s][0], In = shapes[s][1];
        size_t w_elems = (size_t)Out * In;
        llm_t* h_w = (llm_t*)malloc(w_elems * sizeof(llm_t));
        for (size_t i = 0; i < w_elems; i++) h_w[i] = llm_from_f32(next_norm());

        llm_t *d_w = nullptr, *d_deq = nullptr;
        LLMNF4Weight qW;
        qW.rows = Out; qW.cols = In;
        LLM_CUDA_CHECK(cudaMalloc(&d_w, w_elems * sizeof(llm_t)));
        LLM_CUDA_CHECK(cudaMalloc(&d_deq, w_elems * sizeof(llm_t)));
        LLM_CUDA_CHECK(cudaMalloc(&qW.data, qW.num_bytes()));
        LLM_CUDA_CHECK(cudaMalloc(&qW.scales, qW.num_blocks() * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemcpy(d_w, h_w, w_elems * sizeof(llm_t), cudaMemcpyHostToDevice));

        launch_llm_nf4_quantize(qW, d_w, 0);
        launch_llm_nf4_dequant(d_deq, qW, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());

        llm_t* h_deq = (llm_t*)malloc(w_elems * sizeof(llm_t));
        LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_elems * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double sig = 0.0, err = 0.0;
        for (size_t i = 0; i < w_elems; i++) {
            double a = llm_to_f32(h_w[i]), b = llm_to_f32(h_deq[i]);
            sig += a * a;
            err += (a - b) * (a - b);
        }
        double sqnr = 10.0 * log10(sig / (err + 1e-18));
        LLM_CHECK(sqnr > 18.0, "NF4 quant->dequant SQNR too low!");

        // Check fused W4A16 GEMV vs dequant + cuBLAS across M = 1..16
        double worst_rel = 0.0, min_cos = 1.0;
        for (int mi = 0; mi < 7; mi++) {
            int M = Ms[mi];
            llm_t* h_x = (llm_t*)malloc((size_t)M * In * sizeof(llm_t));
            for (int i = 0; i < M * In; i++) h_x[i] = llm_from_f32(next_norm() * 10.0f);
            llm_t *d_x = nullptr, *d_y_fused = nullptr, *d_y_ref = nullptr;
            LLM_CUDA_CHECK(cudaMalloc(&d_x, (size_t)M * In * sizeof(llm_t)));
            LLM_CUDA_CHECK(cudaMalloc(&d_y_fused, (size_t)M * Out * sizeof(llm_t)));
            LLM_CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)M * Out * sizeof(llm_t)));
            LLM_CUDA_CHECK(cudaMemcpy(d_x, h_x, (size_t)M * In * sizeof(llm_t), cudaMemcpyHostToDevice));

            launch_llm_nf4_gemv_fwd(d_y_fused, d_x, qW, M, 0);
            be.linear_fwd(d_x, d_deq, d_y_ref, M, Out, In, 0);
            LLM_CUDA_CHECK(cudaDeviceSynchronize());

            llm_t* h_yf = (llm_t*)malloc((size_t)M * Out * sizeof(llm_t));
            llm_t* h_yr = (llm_t*)malloc((size_t)M * Out * sizeof(llm_t));
            LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fused, (size_t)M * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
            LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, (size_t)M * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));

            double dot = 0.0, nf = 0.0, nr = 0.0, diff = 0.0;
            for (int i = 0; i < M * Out; i++) {
                double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
                dot += a * b; nf += a * a; nr += b * b; diff += (a - b) * (a - b);
            }
            double rel = sqrt(diff / (nr + 1e-18));
            double cosv = dot / (sqrt(nf * nr) + 1e-18);
            if (rel > worst_rel) worst_rel = rel;
            if (cosv < min_cos) min_cos = cosv;
            double tol = LLM_USE_BF16 ? 5e-3 : 1e-5;
            LLM_CHECK(rel < tol && cosv > 0.9999, "Fused W4A16 GEMV mismatch vs dequant+cuBLAS!");

            free(h_x); free(h_yf); free(h_yr);
            cudaFree(d_x); cudaFree(d_y_fused); cudaFree(d_y_ref);
        }
        printf("  [PASS NF4 %dx%d] SQNR=%.2f dB | fused W4A16 vs dequant+cuBLAS (M=1..16): worst_rel=%.2e cos=%.6f\n",
            Out, In, sqnr, worst_rel, min_cos);

        free(h_w); free(h_deq);
        cudaFree(d_w); cudaFree(d_deq); cudaFree(qW.data); cudaFree(qW.scales);
    }
    be.destroy();
    printf("[PASS] nf4_kernel_test\n");
}

// 8. Ada/Hopper FP8 (E4M3) dynamic scaling, quant/dequant SQNR, edge cases, and FP8 GEMM parity!
static void cmd_fp8_test() {
    LLMBackend be;
    be.init("auto", 0, false);
    const int M = 64, Out = 256, In = 512;
    size_t x_n = (size_t)M * In, w_n = (size_t)Out * In, y_n = (size_t)M * Out;

    LLMFP8Context ctx;
    ctx.init(&be, x_n, w_n);

    uint64_t rng = 987654321ULL;
    auto next_norm = [&]() -> float {
        auto u = [&]() {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            return ((float)((z >> 40) & 0xFFFFFFu) + 1.0f) / (float)0x1000001u;
        };
        return sqrtf(-2.0f * logf(u())) * cosf(6.2831853f * u());
    };

    llm_t *h_x = (llm_t*)malloc(x_n * sizeof(llm_t));
    llm_t *h_w = (llm_t*)malloc(w_n * sizeof(llm_t));
    for (size_t i = 0; i < x_n; i++) h_x[i] = llm_from_f32(next_norm() * 0.5f);
    for (size_t i = 0; i < w_n; i++) h_w[i] = llm_from_f32(next_norm() * 0.05f);

    llm_t *d_x = nullptr, *d_w = nullptr, *d_y_fp8 = nullptr, *d_y_ref = nullptr, *d_deq = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_x, x_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_w, w_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_y_fp8, y_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_y_ref, y_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_deq, w_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMemcpy(d_x, h_x, x_n * sizeof(llm_t), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_w, h_w, w_n * sizeof(llm_t), cudaMemcpyHostToDevice));

    // 1. E4M3 Quantize -> Dequantize SQNR
    LLMFP8Context::quantize_tensor(ctx.qb, ctx.sc_b, d_w, w_n, 0);
    llm_fp8_dequantize_e4m3_kernel<<<(int)((w_n + 255) / 256), 256>>>(d_deq, ctx.qb, ctx.sc_b, w_n);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    llm_t* h_deq = (llm_t*)malloc(w_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < w_n; i++) {
        double a = llm_to_f32(h_w[i]), b = llm_to_f32(h_deq[i]);
        LLM_CHECK(isfinite(b), "FP8 dequant produced non-finite value!");
        sig += a * a; err += (a - b) * (a - b);
    }
    double sqnr = 10.0 * log10(sig / (err + 1e-18));
    LLM_CHECK(sqnr > 22.0, "FP8 E4M3 SQNR too low!");

    // 2. All-zero edge case (must not divide by zero or produce NaN!)
    LLM_CUDA_CHECK(cudaMemset(d_deq, 0, w_n * sizeof(llm_t)));
    LLMFP8Context::quantize_tensor(ctx.qb, ctx.sc_b, d_deq, w_n, 0);
    llm_fp8_dequantize_e4m3_kernel<<<(int)((w_n + 255) / 256), 256>>>(d_deq, ctx.qb, ctx.sc_b, w_n);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < w_n; i++) {
        float b = llm_to_f32(h_deq[i]);
        LLM_CHECK(b == 0.0f && isfinite(b), "FP8 all-zero edge case failed!");
    }

    // 3. FP8 Linear Forward vs BF16/FP32 cuBLAS reference
    ctx.linear_fwd_fp8(&be, d_x, d_w, d_y_fp8, M, Out, In, 0);
    be.linear_fwd(d_x, d_w, d_y_ref, M, Out, In, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    llm_t* h_yf = (llm_t*)malloc(y_n * sizeof(llm_t));
    llm_t* h_yr = (llm_t*)malloc(y_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, y_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, y_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double dot = 0.0, nf = 0.0, nr = 0.0;
    for (size_t i = 0; i < y_n; i++) {
        double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
        LLM_CHECK(isfinite(a), "FP8 GEMM produced non-finite output!");
        dot += a * b; nf += a * a; nr += b * b;
    }
    double cosv = dot / (sqrt(nf * nr) + 1e-18);
    LLM_CHECK(cosv > 0.996, "FP8 linear forward cosine similarity too low!");
    // 4. Pre-quantized FP8 LoRA weights (W + transposed W^T):
    //    - Fused W8A16 decode GEMV (M = 1, 2, 4, 8)
    //    - Pre-quantized forward (aligned M=64 & ragged M=45 with y_row_cap=64)
    //    - TN backward dX via W^T (M=64)
    //    - CUDA Graph capture + replay of BOTH fused decode and cached FP8 GEMM!
    LLMAllocator fw_alloc;
    LLMFP8Weight fW{}, fW_T{};
    fW.rows = Out; fW.cols = In;
    fW_T.rows = In; fW_T.cols = Out;
    fw_alloc.reg(&fW.data, w_n);
    fw_alloc.reg(&fW.scale, 1);
    fw_alloc.reg(&fW_T.data, w_n);
    fw_alloc.allocate(true);
    fW_T.scale = fW.scale;
    LLMFP8Context::quantize_weight_pair(fW, &fW_T, d_w, Out, In, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    int test_Ms[6] = {1, 2, 4, 8, 45, 64};
    double min_fwd_cos = 1.0;
    for (int mi = 0; mi < 6; mi++) {
        int tm = test_Ms[mi];
        ctx.linear_prequant(&be, d_x, fW, d_y_fp8, tm, Out, In, 0, M);
        be.linear_fwd(d_x, d_w, d_y_ref, tm, Out, In, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double d2 = 0, n1 = 0, n2 = 0;
        for (size_t i = 0; i < (size_t)tm * Out; i++) {
            double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
            LLM_CHECK(isfinite(a), "FP8 prequant fwd produced non-finite output!");
            d2 += a * b; n1 += a * a; n2 += b * b;
        }
        double c = d2 / (sqrt(n1 * n2) + 1e-18);
        if (c < min_fwd_cos) min_fwd_cos = c;
        LLM_CHECK(c > 0.996, "FP8 prequant fwd cosine too low!");
    }

    // Backward dX via transposed W^T (TN layout): dX(M, In) = dY(M, Out) @ W(Out, In)
    llm_t *d_dx_fp8 = nullptr, *d_dx_ref = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_dx_fp8, x_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_dx_ref, x_n * sizeof(llm_t)));
    // Re-use d_y_ref as dY (M, Out)
    ctx.linear_prequant(&be, d_y_ref, fW_T, d_dx_fp8, M, In, Out, 0);
    be.linear_bwd_dx(d_y_ref, d_w, d_dx_ref, M, Out, In, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    llm_t* h_dxf = (llm_t*)malloc(x_n * sizeof(llm_t));
    llm_t* h_dxr = (llm_t*)malloc(x_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_dxf, d_dx_fp8, x_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    LLM_CUDA_CHECK(cudaMemcpy(h_dxr, d_dx_ref, x_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double bdot = 0, bnf = 0, bnr = 0;
    for (size_t i = 0; i < x_n; i++) {
        double a = llm_to_f32(h_dxf[i]), b = llm_to_f32(h_dxr[i]);
        LLM_CHECK(isfinite(a), "FP8 bwd_dx produced non-finite output!");
        bdot += a * b; bnf += a * a; bnr += b * b;
    }
    double bcos = bdot / (sqrt(bnf * bnr) + 1e-18);
    LLM_CHECK(bcos > 0.996, "FP8 TN backward dX cosine too low!");

    // CUDA Graph capture + replay verification on BOTH M=4 (fused W8A16) and M=64 (cached FP8 GEMM + bwd dX)!
    cudaStream_t gstream = nullptr;
    LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
    // Warmup already populated desc_cache & shape_cache above!
    cudaGraph_t g = nullptr;
    cudaGraphExec_t gexec = nullptr;
    LLM_CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeRelaxed));
    ctx.linear_prequant(&be, d_x, fW, d_y_fp8, 4, Out, In, gstream, M);
    ctx.linear_prequant(&be, d_x, fW, d_y_fp8, M, Out, In, gstream, M);
    ctx.linear_prequant(&be, d_y_ref, fW_T, d_dx_fp8, M, In, Out, gstream);
    LLM_CUDA_CHECK(cudaStreamEndCapture(gstream, &g));
    LLM_CUDA_CHECK(cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0));
    LLM_CUDA_CHECK(cudaGraphDestroy(g));
    LLM_CUDA_CHECK(cudaMemsetAsync(d_y_fp8, 0, y_n * sizeof(llm_t), gstream));
    LLM_CUDA_CHECK(cudaMemsetAsync(d_dx_fp8, 0, x_n * sizeof(llm_t), gstream));
    LLM_CUDA_CHECK(cudaGraphLaunch(gexec, gstream));
    LLM_CUDA_CHECK(cudaStreamSynchronize(gstream));
    llm_t* h_dxg = (llm_t*)malloc(x_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_dxg, d_dx_fp8, x_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x_n; i++) {
        LLM_CHECK(fabsf(llm_to_f32(h_dxg[i]) - llm_to_f32(h_dxf[i])) < 1e-5f,
            "FP8 CUDA-Graph replay differed from eager!");
    }
    cudaGraphExecDestroy(gexec);
    cudaStreamDestroy(gstream);
    free(h_dxf); free(h_dxr); free(h_dxg);
    cudaFree(d_dx_fp8); cudaFree(d_dx_ref);
    fw_alloc.free_all();

    // 5. Block-128 W8A16 FP8 weights x BF16 activations (GEMV M=1..4, Tensor-Core M=5..64, outlier immunity & CUDA Graph!)
    LLMAllocator blk_alloc;
    LLMFP8Weight bW{};
    bW.rows = Out; bW.cols = In;
    blk_alloc.reg(&bW.data, w_n);
    blk_alloc.reg(&bW.blk_scales, bW.num_blk_scales());
    blk_alloc.allocate(true);
    LLMFP8Context::quantize_weight_blk128(bW, d_w, Out, In, 0);
    llm_fp8_dequantize_blk128_e4m3_kernel<<<(int)((w_n + 255) / 256), 256>>>(d_deq, bW.data, bW.blk_scales, Out, In);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double bsig = 0.0, berr = 0.0;
    for (size_t i = 0; i < w_n; i++) {
        double a = llm_to_f32(h_w[i]), b = llm_to_f32(h_deq[i]);
        bsig += a * a; berr += (a - b) * (a - b);
    }
    double blk_sqnr = 10.0 * log10(bsig / (berr + 1e-18));
    LLM_CHECK(blk_sqnr > 26.0, "Block-128 FP8 weight SQNR too low!");

    // Inject a Qwen3-style 16,000 attention-sink outlier in row 0 of X and verify normal rows 1..M-1 stay exact!
    h_x[0] = llm_from_f32(16000.0f);
    LLM_CUDA_CHECK(cudaMemcpy(d_x, h_x, x_n * sizeof(llm_t), cudaMemcpyHostToDevice));
    int w8a16_Ms[9] = {1, 2, 4, 8, 16, 23, 32, 45, 64};
    double min_w8a16_cos = 1.0;
    for (int mi = 0; mi < 9; mi++) {
        int tm = w8a16_Ms[mi];
        ctx.linear_w8a16(&be, d_x, bW, nullptr, d_y_fp8, tm, Out, In, 0);
        be.linear_fwd(d_x, d_w, d_y_ref, tm, Out, In, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        // Check BOTH all rows and non-outlier rows (rows 1..tm-1 when tm > 1)!
        int r_start = (tm > 1) ? 1 : 0;
        double d2 = 0, n1 = 0, n2 = 0;
        for (size_t i = (size_t)r_start * Out; i < (size_t)tm * Out; i++) {
            double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
            LLM_CHECK(isfinite(a), "Block-128 W8A16 produced non-finite output!");
            d2 += a * b; n1 += a * a; n2 += b * b;
        }
        double c = d2 / (sqrt(n1 * n2) + 1e-18);
        if (c < min_w8a16_cos) min_w8a16_cos = c;
        LLM_CHECK(c > 0.9985, "Block-128 W8A16 cosine too low under 16k outlier!");
    }
    // CUDA Graph capture + exact replay of Block-128 W8A16 (M=4 GEMV, M=16 indep TC, M=32 coop TC)
    {
        cudaStream_t gs = nullptr;
        LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 32, Out, In, gs);
        LLM_CUDA_CHECK(cudaStreamSynchronize(gs));
        LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_fp8, (size_t)32 * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeRelaxed));
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 4, Out, In, gs);
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 16, Out, In, gs);
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 32, Out, In, gs);
        LLM_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(gr));
        LLM_CUDA_CHECK(cudaMemsetAsync(d_y_fp8, 0, y_n * sizeof(llm_t), gs));
        LLM_CUDA_CHECK(cudaGraphLaunch(ge, gs));
        LLM_CUDA_CHECK(cudaStreamSynchronize(gs));
        LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, (size_t)32 * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < (size_t)32 * Out; i++) {
            LLM_CHECK(fabsf(llm_to_f32(h_yf[i]) - llm_to_f32(h_yr[i])) < 1e-5f,
                "Block-128 W8A16 CUDA-Graph replay differed from eager!");
        }
        cudaGraphExecDestroy(ge);
        cudaStreamDestroy(gs);
    }
    blk_alloc.free_all();

    printf("  [PASS FP8 E4M3 (%s)] SQNR=%.2f dB | blk128_SQNR=%.2f dB | w8a16_outlier16k(M=1..64) min_cos=%.6f | dyn_cos=%.6f | bwd_dx_cos=%.6f | cudagraph=EXACT\n",
        ctx.hw_fp8 ? "hw_sm89" : "sw_qdq", sqnr, blk_sqnr, min_w8a16_cos, cosv, bcos);

    free(h_x); free(h_w); free(h_deq); free(h_yf); free(h_yr);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y_fp8); cudaFree(d_y_ref); cudaFree(d_deq);
    ctx.free_all();
    be.destroy();
    printf("[PASS] fp8_test\n");
}

// Proves exact mathematical equivalence of:
//  1) Active-token lm_head_ce_active vs full forward_backward_async (sparse 40% mask)
//  2) Varlen doc_id-packed + active-token GRPO vs unpacked left-padded GRPO (old_lp + GRPO grads)
//  3) Selective keep_layers=2 vs keep_layers=4 (full) & keep_layers=0 (ckpt) with async double-buffered NF4!
static void cmd_speedup_parity_test() {
    LLMBackend be;
    be.init("auto", 0, false);

    LLMModelConfig cfg{};
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_layers = 4;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.max_seq_len = 128;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.tie_word_embeddings = 1;
    cfg.has_qkv_bias = 1;
    cfg.has_qk_norm = 0;

    LLMLoRAConfig lc;
    lc.rank = 8;
    lc.alpha = 16.0f;

    auto fill_rand_weights = [](LLMModel& m, uint64_t seed) {
        size_t n_elems = m.param_alloc.total_bytes / sizeof(llm_t);
        llm_t* h = (llm_t*)malloc(m.param_alloc.total_bytes);
        uint64_t rng = seed;
        for (size_t i = 0; i < n_elems; i++) {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            float u = (float)((z >> 40) & 0xFFFFFFu) / (float)0x1000000u;
            h[i] = llm_from_f32((u - 0.5f) * 0.08f);
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.param_alloc.base, h, m.param_alloc.total_bytes, cudaMemcpyHostToDevice));
        free(h);
        // Restore valid RoPE inv_freq & unit RMSNorm gammas
        for (int p = 0; p < m.cfg.head_dim / 2; p++)
            m.h_rope_inv_freq[p] = powf(m.cfg.rope_theta, -2.0f * (float)p / (float)m.cfg.head_dim);
        LLM_CUDA_CHECK(cudaMemcpy(m.rope_inv_freq, m.h_rope_inv_freq,
            (size_t)(m.cfg.head_dim / 2) * sizeof(float), cudaMemcpyHostToDevice));
        llm_t* ones = (llm_t*)malloc(m.cfg.hidden_size * sizeof(llm_t));
        for (int i = 0; i < m.cfg.hidden_size; i++) ones[i] = llm_from_f32(1.0f);
        for (int l = 0; l < m.cfg.num_layers; l++) {
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm1, ones, m.cfg.hidden_size * sizeof(llm_t), cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm2, ones, m.cfg.hidden_size * sizeof(llm_t), cudaMemcpyHostToDevice));
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.final_norm, ones, m.cfg.hidden_size * sizeof(llm_t), cudaMemcpyHostToDevice));
        free(ones);
    };

    auto cmp_vecs = [](const float* a, const float* b, size_t n, double* cos_out, double* max_out) {
        double dot = 0, na = 0, nb = 0, md = 0;
        for (size_t i = 0; i < n; i++) {
            double x = a[i], y = b[i];
            LLM_CHECK(isfinite(x) && isfinite(y), "Non-finite gradient in speedup_parity!");
            dot += x * y; na += x * x; nb += y * y;
            double d = fabs(x - y);
            if (d > md) md = d;
        }
        *cos_out = dot / (sqrt(na * nb) + 1e-18);
        *max_out = md;
    };

    // --- Part 1: Active-token SFT lm_head vs Full SFT lm_head (Full-weight & LoRA, 40% sparse mask) ---
    {
        const int B = 2, T = 64, N = B * T;
        int h_tok[N], h_tgt[N], h_doc[N], h_pos[N], h_aidx[N], h_atgt[N];
        float h_msk[N], h_amsk[N];
        int n_act = 0;
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) {
                int r = b * T + t;
                h_tok[r] = (r * 17 + 5) % cfg.vocab_size;
                h_tgt[r] = (t + 1 < T) ? ((r + 1) * 17 + 5) % cfg.vocab_size : -100;
                h_doc[r] = 0;
                h_pos[r] = t;
                h_msk[r] = (t >= 38 && t + 1 < T) ? 1.0f : 0.0f; // ~39% active like GSM8K
                if (h_tgt[r] >= 0 && h_msk[r] > 0.0f) {
                    h_aidx[n_act] = r;
                    h_atgt[n_act] = h_tgt[r];
                    h_amsk[n_act] = h_msk[r];
                    n_act++;
                }
            }
        }
        int *d_tok, *d_tgt, *d_doc, *d_pos, *d_aidx, *d_atgt;
        float *d_msk, *d_amsk;
        LLM_CUDA_CHECK(cudaMalloc(&d_tok, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_doc, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_msk, N * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_aidx, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_atgt, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_amsk, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_doc, h_doc, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_pos, h_pos, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, N * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_aidx, h_aidx, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_atgt, h_atgt, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_amsk, h_amsk, n_act * sizeof(float), cudaMemcpyHostToDevice));

        for (int is_lora = 0; is_lora <= 1; is_lora++) {
            LLMModel m;
            m.init_params(cfg, &be, false);
            fill_rand_weights(m, 1313ULL);
            if (is_lora) m.init_lora(lc, 73ULL);
            m.init_train(B, T, 32, false, !is_lora, false, 2); // also tests selective keep_layers=2/4!

            float gscale = 1.0f / (float)n_act;
            m.zero_grads(0);
            float loss_full = m.forward_backward(d_tok, d_tgt, d_msk, B, T, gscale, true, 0, d_doc, d_pos);
            size_t ng = m.grad_buffer_floats();
            float* g_full = (float*)malloc(ng * sizeof(float));
            LLM_CUDA_CHECK(cudaMemcpy(g_full, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));

            m.zero_grads(0);
            LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), 0));
            m.layers_forward(d_tok, B, T, 0, d_doc, d_pos);
            m.lm_head_ce_active(d_aidx, d_atgt, d_amsk, n_act, N, gscale, nullptr, true, 0);
            m.layers_backward(d_tok, B, T, 0, d_doc, d_pos);
            float loss_act = 0.0f;
            LLM_CUDA_CHECK(cudaMemcpy(&loss_act, m.loss_accum, sizeof(float), cudaMemcpyDeviceToHost));
            float* g_act = (float*)malloc(ng * sizeof(float));
            LLM_CUDA_CHECK(cudaMemcpy(g_act, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));

            double cosv = 0, md = 0;
            cmp_vecs(g_full, g_act, ng, &cosv, &md);
            double ldiff = fabs((double)loss_full - (double)loss_act);
            LLM_CHECK(ldiff < 1e-4, "Active-token SFT loss mismatch vs full lm_head!");
            LLM_CHECK(cosv > 0.99999, "Active-token SFT gradient mismatch vs full lm_head!");
            printf("  [PASS Active-Token SFT (%s, keep=2/4)] loss_diff=%.2e | grad_cos=%.7f max_diff=%.2e\n",
                is_lora ? "LoRA" : "Full", ldiff, cosv, md);
            free(g_full); free(g_act);
            m.free_all();
        }
        cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_doc); cudaFree(d_pos);
        cudaFree(d_msk); cudaFree(d_aidx); cudaFree(d_atgt); cudaFree(d_amsk);
    }

    // --- Part 2: Varlen doc_id-packed + active-token GRPO vs Unpacked left-padded GRPO ---
    {
        // Two rollouts:
        //  r0: prompt len 15 (left-pad 17 in P=32), comp len 12 -> stripped len = 26
        //  r1: prompt len 18 (left-pad 14 in P=32), comp len 10 -> stripped len = 27
        // Unpacked: B=2, T=64 (128 tokens, 75 pad+prompt waste!).
        // Packed:   B=1, T=64 (r0 at [0..25] doc=0, r1 at [26..52] doc=1, pad at [53..63] doc=-1 -> 2x fewer sequences!)
        const int P_len = 32, max_new = 32, T = P_len + max_new;
        int lp[2] = {15, 18}, lc_len[2] = {12, 10};
        float adv_r[2] = {0.85f, -0.85f};
        int r_prompts[2][32], r_comp[2][32];
        for (int b = 0; b < 2; b++) {
            for (int i = 0; i < P_len; i++) r_prompts[b][i] = ((b + 1) * 41 + i * 7 + 3) % cfg.vocab_size;
            for (int i = 0; i < max_new; i++) r_comp[b][i] = ((b + 2) * 53 + i * 11 + 9) % cfg.vocab_size;
        }
        // Build unpacked (B=2, T=64)
        int u_tok[2 * T], u_tgt[2 * T], u_doc[2 * T], u_pos[2 * T];
        float u_msk[2 * T], u_adv[2 * T];
        int total_valid = 0;
        for (int b = 0; b < 2; b++) {
            int ps = P_len - lp[b];
            for (int t = 0; t < T; t++) {
                int r = b * T + t;
                u_tok[r] = (t < P_len) ? r_prompts[b][t] : r_comp[b][t - P_len];
                u_doc[r] = (t < ps) ? -1 : 0;
                u_pos[r] = (t < ps) ? 0 : (t - ps);
                u_msk[r] = 0.0f;
                u_adv[r] = adv_r[b];
            }
            for (int t = 0; t < T; t++) {
                int r = b * T + t;
                u_tgt[r] = (t + 1 < T) ? u_tok[r + 1] : -100;
            }
            for (int k = 0; k < lc_len[b]; k++) {
                u_msk[b * T + P_len - 1 + k] = 1.0f;
                total_valid++;
            }
        }
        // Build packed (B=1, T=64)
        int p_tok[T], p_tgt[T], p_doc[T], p_pos[T], p_aidx[T], p_atgt[T];
        float p_msk[T], p_adv[T], p_amsk[T], p_aadv[T];
        for (int t = 0; t < T; t++) {
            p_tok[t] = 0; p_tgt[t] = -100; p_doc[t] = -1; p_pos[t] = 0; p_msk[t] = 0.0f; p_adv[t] = 0.0f;
        }
        int cur = 0;
        for (int b = 0; b < 2; b++) {
            int ps = P_len - lp[b];
            for (int j = 0; j < lp[b]; j++) {
                p_tok[cur + j] = r_prompts[b][ps + j];
                p_tgt[cur + j] = (j + 1 < lp[b]) ? r_prompts[b][ps + j + 1] : r_comp[b][0];
                p_doc[cur + j] = b;
                p_pos[cur + j] = j;
                p_msk[cur + j] = (j == lp[b] - 1) ? 1.0f : 0.0f;
                p_adv[cur + j] = adv_r[b];
            }
            for (int k = 1; k < lc_len[b]; k++) {
                int j = lp[b] - 1 + k;
                p_tok[cur + j] = r_comp[b][k - 1];
                p_tgt[cur + j] = r_comp[b][k];
                p_doc[cur + j] = b;
                p_pos[cur + j] = j;
                p_msk[cur + j] = 1.0f;
                p_adv[cur + j] = adv_r[b];
            }
            cur += lp[b] + lc_len[b] - 1;
        }
        int n_act = 0;
        for (int t = 0; t < T; t++) {
            if (p_tgt[t] >= 0 && p_msk[t] > 0.0f) {
                p_aidx[n_act] = t;
                p_atgt[n_act] = p_tgt[t];
                p_amsk[n_act] = p_msk[t];
                p_aadv[n_act] = p_adv[t];
                n_act++;
            }
        }
        LLM_CHECK(n_act == total_valid, "Packed valid token count mismatch!");

        LLMModel m;
        m.init_params(cfg, &be, false);
        fill_rand_weights(m, 2424ULL);
        m.init_lora(lc, 99ULL);
        // Make LoRA B non-zero so KL != 0 and gradients are rich!
        {
            size_t ln = m.lora_param_alloc.total_bytes / sizeof(llm_t);
            llm_t* hl = (llm_t*)malloc(m.lora_param_alloc.total_bytes);
            for (size_t i = 0; i < ln; i++) hl[i] = llm_from_f32(((float)((i * 37) % 101) - 50.0f) * 0.002f);
            LLM_CUDA_CHECK(cudaMemcpy(m.lora_param_alloc.base, hl, m.lora_param_alloc.total_bytes, cudaMemcpyHostToDevice));
            free(hl);
        }
        m.init_train(2, T, 32, false, false, false, 2);

        // Allocate device buffers for unpacked (B=2) and packed (B=1)
        int *du_tok, *du_tgt, *du_doc, *du_pos, *dp_tok, *dp_doc, *dp_pos, *dp_aidx, *dp_atgt;
        float *du_msk, *du_adv, *du_olp, *du_rlp, *dp_amsk, *dp_aadv, *dp_olp, *dp_rlp, *d_met;
        LLM_CUDA_CHECK(cudaMalloc(&du_tok, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_tgt, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_doc, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_pos, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_msk, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&du_adv, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&du_olp, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&du_rlp, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_tok, T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_doc, T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_pos, T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_aidx, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_atgt, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_amsk, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_aadv, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_olp, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_rlp, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_met, 3 * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemcpy(du_tok, u_tok, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_tgt, u_tgt, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_doc, u_doc, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_pos, u_pos, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_msk, u_msk, 2 * T * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_adv, u_adv, 2 * T * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_tok, p_tok, T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_doc, p_doc, T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_pos, p_pos, T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_aidx, p_aidx, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_atgt, p_atgt, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_amsk, p_amsk, n_act * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_aadv, p_aadv, n_act * sizeof(float), cudaMemcpyHostToDevice));

        float inv_T = 1.0f / 0.8f;
        float gscale = 1.0f / (float)n_act;

        // Unpacked old_lp, ref_lp, and GRPO backward
        model_compute_logprobs(m, du_tok, du_tgt, du_msk, du_olp, 2, T, inv_T, 0, du_doc, du_pos);
        m.bypass_lora = true;
        model_compute_logprobs(m, du_tok, du_tgt, du_msk, du_rlp, 2, T, inv_T, 0, du_doc, du_pos);
        m.bypass_lora = false;
        m.zero_grads(0);
        LLM_CUDA_CHECK(cudaMemset(d_met, 0, 3 * sizeof(float)));
        model_grpo_forward_backward(m, du_tok, du_tgt, du_msk, du_olp, du_rlp, du_adv, d_met,
            2, T, inv_T, 0.2f, 0.04f, gscale, nullptr, 0, du_doc, du_pos);
        size_t ng = m.grad_buffer_floats();
        float* g_unpacked = (float*)malloc(ng * sizeof(float));
        float hu_olp[2 * T], hu_met[3];
        LLM_CUDA_CHECK(cudaMemcpy(g_unpacked, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hu_olp, du_olp, 2 * T * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hu_met, d_met, 3 * sizeof(float), cudaMemcpyDeviceToHost));

        // Packed + Active-token old_lp, ref_lp, and GRPO backward
        m.layers_forward(dp_tok, 1, T, 0, dp_doc, dp_pos);
        model_lm_head_logprobs_active(m, dp_aidx, dp_atgt, dp_amsk, dp_olp, n_act, inv_T, 0);
        m.bypass_lora = true;
        m.layers_forward(dp_tok, 1, T, 0, dp_doc, dp_pos);
        model_lm_head_logprobs_active(m, dp_aidx, dp_atgt, dp_amsk, dp_rlp, n_act, inv_T, 0);
        m.bypass_lora = false;
        m.zero_grads(0);
        LLM_CUDA_CHECK(cudaMemset(d_met, 0, 3 * sizeof(float)));
        m.layers_forward(dp_tok, 1, T, 0, dp_doc, dp_pos);
        model_lm_head_grpo_bwd_active(m, dp_aidx, dp_atgt, dp_amsk, dp_olp, dp_rlp, dp_aadv, d_met,
            n_act, T, inv_T, 0.2f, 0.04f, gscale, nullptr, 0);
        m.layers_backward(dp_tok, 1, T, 0, dp_doc, dp_pos);
        float* g_packed = (float*)malloc(ng * sizeof(float));
        float hp_olp[T], hp_met[3];
        LLM_CUDA_CHECK(cudaMemcpy(g_packed, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hp_olp, dp_olp, n_act * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hp_met, d_met, 3 * sizeof(float), cudaMemcpyDeviceToHost));

        // Compare every active token's old_lp!
        double lp_max = 0.0;
        int ai = 0;
        for (int b = 0; b < 2; b++) {
            for (int k = 0; k < lc_len[b]; k++) {
                double d = fabs((double)hu_olp[b * T + P_len - 1 + k] - (double)hp_olp[ai++]);
                if (d > lp_max) lp_max = d;
            }
        }
        double gcos = 0, gmax = 0;
        cmp_vecs(g_unpacked, g_packed, ng, &gcos, &gmax);
        double kl_diff = fabs((double)hu_met[1] - (double)hp_met[1]) / (double)n_act;
        LLM_CHECK(lp_max < (LLM_USE_BF16 ? 2e-2 : 1e-4), "Packed GRPO old_lp diverged from unpacked!");
        LLM_CHECK(gcos > (LLM_USE_BF16 ? 0.9995 : 0.999999), "Packed GRPO grads diverged from unpacked!");
        printf("  [PASS Varlen-Packed + Active-LM GRPO] lp_max_diff=%.2e | kl_diff=%.2e | grad_cos=%.7f max_diff=%.2e\n",
            lp_max, kl_diff, gcos, gmax);

        free(g_unpacked); free(g_packed);
        cudaFree(du_tok); cudaFree(du_tgt); cudaFree(du_doc); cudaFree(du_pos);
        cudaFree(du_msk); cudaFree(du_adv); cudaFree(du_olp); cudaFree(du_rlp);
        cudaFree(dp_tok); cudaFree(dp_doc); cudaFree(dp_pos); cudaFree(dp_aidx); cudaFree(dp_atgt);
        cudaFree(dp_amsk); cudaFree(dp_aadv); cudaFree(dp_olp); cudaFree(dp_rlp); cudaFree(d_met);
        m.free_all();
    }

    be.destroy();
    printf("[PASS] speedup_parity\n");
}

// Verify multi-turn variable-length KV-cache continuation (`generate_turn_batch`) against HF full-context greedy!
static void cmd_mt_gen_parity(const char* model_path, const char* in_bin, const char* out_bin,
        int max_T, int pf_max_T, int eos_id) {
    LLMBackend be;
    be.init("auto", 0, false);
    LLMModelConfig cfg = LLMModel::read_header(model_path);
    LLMModel m;
    m.init_params(cfg, &be, false);
    m.load_weights(model_path);

    FILE* fp = fopen(in_bin, "rb");
    LLM_CHECK(fp != nullptr, "failed to open mt_gen in_bin");
    int B = 0, n_turns = 0, gen_per_turn = 0;
    LLM_FREAD(&B, 4, 1, fp);
    LLM_FREAD(&n_turns, 4, 1, fp);
    LLM_FREAD(&gen_per_turn, 4, 1, fp);

    // turn_user[t][b] = user tokens appended before turn t
    std::vector<std::vector<std::vector<int>>> turn_user((size_t)n_turns, std::vector<std::vector<int>>((size_t)B));
    for (int t = 0; t < n_turns; t++) {
        for (int b = 0; b < B; b++) {
            int n = 0;
            LLM_FREAD(&n, 4, 1, fp);
            turn_user[t][b].resize((size_t)n);
            if (n > 0) LLM_FREAD(turn_user[t][b].data(), 4, (size_t)n, fp);
        }
    }
    fclose(fp);

    LLMGenerator gen;
    gen.init(&m, B, max_T, pf_max_T, true);

    std::vector<std::vector<int>> traj((size_t)B);
    std::vector<int> kv_synced((size_t)B, 0);
    std::vector<unsigned char> ep_done((size_t)B, 0);

    FILE* out = fopen(out_bin, "wb");
    LLM_CHECK(out != nullptr, "failed to open mt_gen out_bin");
    for (int t = 0; t < n_turns; t++) {
        for (int b = 0; b < B; b++) {
            traj[b].insert(traj[b].end(), turn_user[t][b].begin(), turn_user[t][b].end());
        }
        std::vector<std::vector<int>> gen_toks;
        gen.generate_turn_batch(traj, kv_synced, ep_done, B, gen_per_turn,
            0.0f, 0ULL, eos_id, 0, 1.0f, gen_toks);
        for (int b = 0; b < B; b++) {
            int n = (int)gen_toks[b].size();
            LLM_FWRITE(&n, 4, 1, out);
            if (n > 0) LLM_FWRITE(gen_toks[b].data(), 4, (size_t)n, out);
        }
    }
    fclose(out);
    gen.free_all();
    m.free_all();
    be.destroy();
}

static void cmd_tok_parity(const char* tok_path, const char* cases_bin) {
    LLMTokenizer tok;
    tok.load(tok_path);
    FILE* fp = fopen(cases_bin, "rb");
    LLM_CHECK(fp != nullptr, "failed to open tok cases_bin");
    int n_cases = 0;
    LLM_FREAD(&n_cases, 4, 1, fp);
    for (int c = 0; c < n_cases; c++) {
        int slen = 0, nref = 0;
        LLM_FREAD(&slen, 4, 1, fp);
        std::string text((size_t)slen, '\0');
        if (slen > 0) LLM_FREAD(&text[0], 1, (size_t)slen, fp);
        LLM_FREAD(&nref, 4, 1, fp);
        std::vector<int> ref((size_t)nref);
        if (nref > 0) LLM_FREAD(ref.data(), 4, (size_t)nref, fp);
        std::vector<int> got;
        tok.encode(text, got, true);
        LLM_CHECK(got == ref, "BPE encode mismatch vs HF AutoTokenizer!");
        std::string dec = tok.decode(got.data(), (int)got.size(), false);
        LLM_CHECK(dec == text, "BPE decode mismatch vs original UTF-8 text!");
    }
    fclose(fp);
    printf("  [PASS C++ BPE Tokenizer Parity] %d/%d exact encode + decode cases vs HF AutoTokenizer!\n", n_cases, n_cases);
}

static void cmd_dungeon_golden(const char* in_bin, const char* out_bin) {
    FILE* in = fopen(in_bin, "rb");
    FILE* out = fopen(out_bin, "wb");
    LLM_CHECK(in != nullptr && out != nullptr, "failed to open dungeon_golden files");
    int32_t n_cases = 0;
    LLM_FREAD(&n_cases, 4, 1, in);
    LLM_FWRITE(&n_cases, 4, 1, out);
    for (int c = 0; c < n_cases; c++) {
        DgLevel lv{};
        LLM_FREAD(&lv, sizeof(DgLevel), 1, in);
        std::vector<std::string> rnames((size_t)lv.n_rooms);
        for (int r = 0; r < lv.n_rooms; r++) {
            int32_t sl = 0; LLM_FREAD(&sl, 4, 1, in);
            rnames[r].resize((size_t)sl);
            if (sl > 0) LLM_FREAD(&rnames[r][0], 1, (size_t)sl, in);
        }
        std::vector<int> ritems[DG_MAX_ROOMS];
        for (int r = 0; r < lv.n_rooms; r++) {
            int32_t cnt = 0; LLM_FREAD(&cnt, 4, 1, in);
            ritems[r].resize((size_t)cnt);
            if (cnt > 0) LLM_FREAD(ritems[r].data(), 4, (size_t)cnt, in);
        }
        int32_t hint_lvl = 1, n_acts = 0;
        LLM_FREAD(&hint_lvl, 4, 1, in);
        LLM_FREAD(&n_acts, 4, 1, in);

        DgTextGame tg;
        tg.reset(&lv, hint_lvl, &rnames, ritems);
        auto ws = [&](const std::string& s) {
            int32_t n = (int32_t)s.size();
            LLM_FWRITE(&n, 4, 1, out);
            if (n > 0) LLM_FWRITE(s.data(), 1, (size_t)n, out);
        };
        ws(tg.opening_text());
        for (int a = 0; a < n_acts; a++) {
            int32_t alen = 0; LLM_FREAD(&alen, 4, 1, in);
            std::string act((size_t)alen, '\0');
            if (alen > 0) LLM_FREAD(&act[0], 1, (size_t)alen, in);
            ws(tg.step_line(act));
        }
        int32_t hpass = tg.hidden_pass() ? 1 : 0;
        int32_t vpass = tg.visible_pass() ? 1 : 0;
        int32_t done = tg.g.done ? 1 : 0;
        LLM_FWRITE(&hpass, 4, 1, out);
        LLM_FWRITE(&vpass, 4, 1, out);
        LLM_FWRITE(&done, 4, 1, out);
    }
    fclose(in);
    fclose(out);
}

int main(int argc, char** argv) {
    LLM_CHECK(argc >= 2, "usage: test_llm_components lora_parity|grpo_parity|optim_test|gen_leftpad|gsm8k_verifier ...");
    if (strcmp(argv[1], "lora_parity") == 0) {
        LLM_CHECK(argc >= 10, "lora_parity args");
        cmd_lora_parity(argv[2], argv[3], argv[4], argv[5], argv[6], atoi(argv[7]), atoi(argv[8]), (float)atof(argv[9]));
    } else if (strcmp(argv[1], "grpo_parity") == 0) {
        LLM_CHECK(argc >= 7, "grpo_parity args");
        cmd_grpo_parity(argv[2], argv[3], argv[4], argv[5], argv[6]);
    } else if (strcmp(argv[1], "optim_test") == 0) {
        LLM_CHECK(argc >= 4, "optim_test args");
        cmd_optim_test(argv[2], argv[3]);
    } else if (strcmp(argv[1], "gen_leftpad") == 0) {
        LLM_CHECK(argc >= 9, "gen_leftpad args");
        cmd_gen_leftpad(argv[2], argv[3], argv[4], atoi(argv[5]), (float)atof(argv[6]),
            (uint64_t)strtoull(argv[7], nullptr, 10), atoi(argv[8]), argc >= 10 ? argv[9] : "auto");
    } else if (strcmp(argv[1], "gsm8k_verifier") == 0) {
        cmd_gsm8k_verifier_test();
    } else if (strcmp(argv[1], "topk_topp") == 0) {
        cmd_topk_topp_test();
    } else if (strcmp(argv[1], "nf4_kernel") == 0) {
        cmd_nf4_kernel_test();
    } else if (strcmp(argv[1], "fp8_test") == 0) {
        cmd_fp8_test();
    } else if (strcmp(argv[1], "speedup_parity") == 0) {
        cmd_speedup_parity_test();
    } else if (strcmp(argv[1], "mt_gen_parity") == 0) {
        LLM_CHECK(argc >= 8, "mt_gen_parity args");
        cmd_mt_gen_parity(argv[2], argv[3], argv[4], atoi(argv[5]), atoi(argv[6]), atoi(argv[7]));
    } else if (strcmp(argv[1], "tok_parity") == 0) {
        LLM_CHECK(argc >= 4, "tok_parity args");
        cmd_tok_parity(argv[2], argv[3]);
    } else if (strcmp(argv[1], "dungeon_golden") == 0) {
        LLM_CHECK(argc >= 4, "dungeon_golden args");
        cmd_dungeon_golden(argv[2], argv[3]);
    } else {
        LLM_CHECK(false, "unknown subcommand");
    }
    return 0;
}
