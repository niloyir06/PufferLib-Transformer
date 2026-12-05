#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llm_sft.cu"
#include "llm_generate.cu"
#include "llm_grpo.cu"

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
    int q_dim = cfg.q_dim(), kv_dim = cfg.kv_dim();
    for (int l = 0; l < L; l++) {
        load_f32_to_llm(lf, m.lora[l].Aq, (size_t)rank * H);
        load_f32_to_llm(lf, m.lora[l].Bq, (size_t)q_dim * rank);
        load_f32_to_llm(lf, m.lora[l].Ak, (size_t)rank * H);
        load_f32_to_llm(lf, m.lora[l].Bk, (size_t)kv_dim * rank);
        load_f32_to_llm(lf, m.lora[l].Av, (size_t)rank * H);
        load_f32_to_llm(lf, m.lora[l].Bv, (size_t)kv_dim * rank);
        load_f32_to_llm(lf, m.lora[l].Ao, (size_t)rank * q_dim);
        load_f32_to_llm(lf, m.lora[l].Bo, (size_t)H * rank);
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
        dump_f32_gpu(of, m.lora_grads[l].Aq, (size_t)rank * H);
        dump_f32_gpu(of, m.lora_grads[l].Bq, (size_t)q_dim * rank);
        dump_f32_gpu(of, m.lora_grads[l].Ak, (size_t)rank * H);
        dump_f32_gpu(of, m.lora_grads[l].Bk, (size_t)kv_dim * rank);
        dump_f32_gpu(of, m.lora_grads[l].Av, (size_t)rank * H);
        dump_f32_gpu(of, m.lora_grads[l].Bv, (size_t)kv_dim * rank);
        dump_f32_gpu(of, m.lora_grads[l].Ao, (size_t)rank * q_dim);
        dump_f32_gpu(of, m.lora_grads[l].Bo, (size_t)H * rank);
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
    printf("  [PASS FP8 E4M3 (%s)] SQNR=%.2f dB | all-zero finite | GEMM cos=%.6f\n",
        ctx.hw_fp8 ? "hw_cublasLt" : "sw_qdq", sqnr, cosv);

    free(h_x); free(h_w); free(h_deq); free(h_yf); free(h_yr);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y_fp8); cudaFree(d_y_ref); cudaFree(d_deq);
    ctx.free_all();
    be.destroy();
    printf("[PASS] fp8_test\n");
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
    } else {
        LLM_CHECK(false, "unknown subcommand");
    }
    return 0;
}
