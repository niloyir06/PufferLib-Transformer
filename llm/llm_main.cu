#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llm_sft.cu"
#include "llm_generate.cu"
#include "llm_grpo.cu"
#include "llm_multiturn_grpo.cu"

static void run_generate_cli(const char* model_path, const char* tokens_csv,
        int B, int max_new, float temp, int top_k, float top_p, uint64_t seed,
        const char* backend_name, bool use_cudagraphs, bool qlora_flag) {
    // Parse comma-separated prompt token IDs
    int prompt_ids[2048];
    int P_len = 0;
    const char* p = tokens_csv;
    while (*p && P_len < 2048) {
        prompt_ids[P_len++] = atoi(p);
        const char* c = strchr(p, ',');
        if (!c) break;
        p = c + 1;
    }
    LLM_CHECK(P_len > 0, "empty --tokens list");

    LLMBackend be;
    be.init(backend_name, 0, true);
    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(model_path, &file_dtype);
    bool use_qlora = qlora_flag || (file_dtype == PUFLLM_DTYPE_NF4);
    LLMModel m;
    m.init_params(cfg, &be, use_qlora);
    m.load_weights(model_path);

    LLMGenerator gen;
    gen.init(&m, B, P_len + max_new, P_len, use_cudagraphs);

    int* h_prompts = (int*)malloc((size_t)B * P_len * sizeof(int));
    for (int b = 0; b < B; b++) memcpy(h_prompts + (size_t)b * P_len, prompt_ids, P_len * sizeof(int));
    int* h_out = (int*)malloc((size_t)B * max_new * sizeof(int));

    // Warmup 1 pass if benchmarking batch > 1
    if (B > 1) gen.generate_batch(h_prompts, B, P_len, max_new, temp, seed, h_out, nullptr, nullptr, -1, top_k, top_p);
    double dt = gen.generate_batch(h_prompts, B, P_len, max_new, temp, seed, h_out, nullptr, nullptr, -1, top_k, top_p);

    printf("GEN_TOKENS:");
    for (int i = 0; i < max_new; i++) printf("%s%d", i ? "," : "", h_out[i]);
    printf("\n");
    double dec_toks = (double)B * (max_new > 1 ? max_new - 1 : 1);
    printf("[GEN] B=%d P=%d new=%d | decode_time=%.1fms | decode_tok/s=%.0f (per_seq=%.1f tok/s)\n",
        B, P_len, max_new, dt * 1000.0, dec_toks / dt, (dec_toks / B) / dt);

    free(h_prompts);
    free(h_out);
    gen.free_all();
    m.free_all();
    be.destroy();
}

static void run_bench(const char* model_path, const LLMTrainConfig& tc, const LLMLoRAConfig& lc) {
    LLMBackend be;
    be.init(tc.backend, 0, true);

    int B = tc.micro_batch_size, T = tc.seq_len, N = B * T;
    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(model_path, &file_dtype);
    bool use_qlora = (tc.qlora != 0) || (file_dtype == PUFLLM_DTYPE_NF4);
    LLM_CHECK(!use_qlora || lc.enabled(), "bench QLoRA requires --lora-rank > 0");
    LLMModel m;
    m.init_params(cfg, &be, use_qlora);
    m.load_weights(model_path);
    if (lc.enabled()) m.init_lora(lc, (uint64_t)tc.seed);
    m.init_train(B, T, tc.ce_chunk_tokens, tc.grad_checkpoint != 0, !lc.enabled(), tc.use_fp8 != 0, tc.keep_layers);

    LLMOptimizer opt;
    size_t trainable = register_model_with_optimizer(m, opt, tc.use_muon != 0);
    opt.init(&be);

    int *d_tok = nullptr, *d_tgt = nullptr;
    float *d_msk = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, (size_t)N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, (size_t)N * sizeof(float)));
    int* h_tok = (int*)malloc((size_t)N * sizeof(int));
    int* h_tgt = (int*)malloc((size_t)N * sizeof(int));
    float* h_msk = (float*)malloc((size_t)N * sizeof(float));
    for (int i = 0; i < N; i++) {
        h_tok[i] = (i * 31 + 7) % cfg.vocab_size;
        h_tgt[i] = ((i + 1) * 31 + 7) % cfg.vocab_size;
        h_msk[i] = 1.0f;
    }
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, (size_t)N * sizeof(float), cudaMemcpyHostToDevice));

    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    double used_gb = (double)(total_vram - free_vram) / (1024.0 * 1024.0 * 1024.0);

    cudaStream_t bench_stream = nullptr;
    LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&bench_stream, cudaStreamNonBlocking));
    float* d_gscale = nullptr;
    float h_gscale = 1.0f / (float)N;
    LLM_CUDA_CHECK(cudaMalloc(&d_gscale, sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(d_gscale, &h_gscale, sizeof(float), cudaMemcpyHostToDevice));

    // Warmup
    for (int w = 0; w < 3; w++) {
        m.zero_grads(bench_stream);
        LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), bench_stream));
        m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, 0.0f, d_gscale, true, bench_stream);
        opt.step(tc.lr, tc.muon_lr, tc.beta1, tc.beta2, tc.eps, tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, bench_stream);
    }
    LLM_CUDA_CHECK(cudaStreamSynchronize(bench_stream));

    cudaGraphExec_t bench_exec = nullptr;
    if (tc.use_cudagraphs != 0) {
        cudaGraph_t g = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(bench_stream, cudaStreamCaptureModeRelaxed));
        m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, 0.0f, d_gscale, true, bench_stream);
        LLM_CUDA_CHECK(cudaStreamEndCapture(bench_stream, &g));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&bench_exec, g, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(g));
    }

    int iters = tc.total_steps > 0 ? tc.total_steps : 10;
    double t0 = llm_wall_time();
    for (int it = 0; it < iters; it++) {
        m.zero_grads(bench_stream);
        LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), bench_stream));
        if (bench_exec) {
            LLM_CUDA_CHECK(cudaGraphLaunch(bench_exec, bench_stream));
        } else {
            m.forward_backward_async(d_tok, d_tgt, d_msk, B, T, 0.0f, d_gscale, true, bench_stream);
        }
        opt.step(tc.lr, tc.muon_lr, tc.beta1, tc.beta2, tc.eps, tc.weight_decay, tc.max_grad_norm, tc.muon_momentum, bench_stream);
    }
    LLM_CUDA_CHECK(cudaStreamSynchronize(bench_stream));
    double dt = (llm_wall_time() - t0) / iters;
    printf("[BENCH] backend=%s | mode=%s(r=%d) | ckpt=%d (keep=%d/%d) | cg=%d | B=%d T=%d | trainable=%.2fM | VRAM=%.2f GB | step=%.1f ms | tok/s=%.0f\n",
        be.name, use_qlora ? "QLoRA-NF4" : (lc.enabled() ? "LoRA" : "Full"), lc.rank, (int)m.grad_checkpoint,
        m.stored_layers, cfg.num_layers, tc.use_cudagraphs,
        B, T, (double)trainable / 1e6, used_gb, dt * 1000.0, (double)N / dt);

    if (bench_exec) cudaGraphExecDestroy(bench_exec);
    cudaStreamDestroy(bench_stream);
    cudaFree(d_gscale);
    free(h_tok); free(h_tgt); free(h_msk);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_msk);
    opt.destroy();
    m.free_all();
    be.destroy();
}

static bool match_arg(const char* arg, const char* prefix, const char** val) {
    size_t len = strlen(prefix);
    if (strncmp(arg, prefix, len) == 0) {
        *val = arg + len;
        return true;
    }
    return false;
}

int main(int argc, char** argv) {
    setbuf(stdout, NULL);
    if (argc < 2) {
        fprintf(stderr,
            "usage: %s sft|bench --model=M.pufllm [--data=D.pufdata] [--out=O.pufllm]\n"
            "  [--batch=2] [--seq=512] [--accum=4] [--steps=50] [--warmup=10]\n"
            "  [--lr=2e-4] [--wd=0.01] [--grad-ckpt=1] [--lora-rank=0] [--lora-alpha=16]\n"
            "  [--muon=0] [--muon-lr=0.02] [--ce-chunk=256] [--backend=auto|base|ampere]\n",
            argv[0]);
        return 1;
    }
    const char* mode = argv[1];
    const char* model_path = "";
    const char* data_path = "";
    const char* eval_data_path = "";
    const char* out_path = "";
    const char* resume_path = "";
    const char* ckpt_out_path = "";
    const char* tokens_csv = "";
    int max_new = 32;
    int eval_limit = 0;
    float temp = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    LLMTrainConfig tc;
    LLMLoRAConfig lc;
    GRPOConfig gc;
    MultiTurnConfig mc;
    bool seq_explicit = false;
    bool batch_explicit = false;

    for (int i = 2; i < argc; i++) {
        const char* v = nullptr;
        if (match_arg(argv[i], "--model=", &v)) model_path = v;
        else if (match_arg(argv[i], "--data=", &v)) data_path = v;
        else if (match_arg(argv[i], "--eval-data=", &v)) eval_data_path = v;
        else if (match_arg(argv[i], "--out=", &v)) out_path = v;
        else if (match_arg(argv[i], "--resume=", &v)) resume_path = v;
        else if (match_arg(argv[i], "--ckpt-out=", &v)) ckpt_out_path = v;
        else if (match_arg(argv[i], "--tokens=", &v)) tokens_csv = v;
        else if (match_arg(argv[i], "--max-new=", &v)) { max_new = atoi(v); gc.max_new = max_new; }
        else if (match_arg(argv[i], "--limit=", &v)) eval_limit = atoi(v);
        else if (match_arg(argv[i], "--temp=", &v)) { temp = (float)atof(v); gc.temperature = temp; }
        else if (match_arg(argv[i], "--top-k=", &v)) { top_k = atoi(v); gc.top_k = top_k; }
        else if (match_arg(argv[i], "--top-p=", &v)) { top_p = (float)atof(v); gc.top_p = top_p; }
        else if (match_arg(argv[i], "--prompts=", &v)) gc.prompts_per_step = atoi(v);
        else if (match_arg(argv[i], "--group=", &v)) gc.group_size = atoi(v);
        else if (match_arg(argv[i], "--grpo-epochs=", &v)) gc.grpo_epochs = atoi(v);
        else if (match_arg(argv[i], "--kl-coef=", &v)) gc.kl_coef = (float)atof(v);
        else if (match_arg(argv[i], "--clip-eps=", &v)) gc.clip_eps = (float)atof(v);
        else if (match_arg(argv[i], "--batch=", &v)) { tc.micro_batch_size = atoi(v); gc.train_micro_batch = atoi(v); batch_explicit = true; }
        else if (match_arg(argv[i], "--seq=", &v)) { tc.seq_len = atoi(v); seq_explicit = true; }
        else if (match_arg(argv[i], "--accum=", &v)) tc.grad_accum_steps = atoi(v);
        else if (match_arg(argv[i], "--steps=", &v)) tc.total_steps = atoi(v);
        else if (match_arg(argv[i], "--warmup=", &v)) tc.warmup_steps = atoi(v);
        else if (match_arg(argv[i], "--seed=", &v)) tc.seed = atoi(v);
        else if (match_arg(argv[i], "--shuffle=", &v)) tc.shuffle = atoi(v);
        else if (match_arg(argv[i], "--save-interval=", &v)) tc.save_interval = atoi(v);
        else if (match_arg(argv[i], "--eval-interval=", &v)) tc.eval_interval = atoi(v);
        else if (match_arg(argv[i], "--log-interval=", &v)) tc.log_interval = atoi(v);
        else if (match_arg(argv[i], "--lr=", &v)) tc.lr = (float)atof(v);
        else if (match_arg(argv[i], "--wd=", &v)) tc.weight_decay = (float)atof(v);
        else if (match_arg(argv[i], "--max-grad-norm=", &v)) tc.max_grad_norm = (float)atof(v);
        else if (match_arg(argv[i], "--grad-ckpt=", &v)) tc.grad_checkpoint = atoi(v);
        else if (match_arg(argv[i], "--keep-layers=", &v)) tc.keep_layers = atoi(v);
        else if (match_arg(argv[i], "--cudagraphs=", &v)) tc.use_cudagraphs = atoi(v);
        else if (match_arg(argv[i], "--lora-rank=", &v)) lc.rank = atoi(v);
        else if (match_arg(argv[i], "--lora-alpha=", &v)) lc.alpha = (float)atof(v);
        else if (match_arg(argv[i], "--qlora=", &v)) tc.qlora = atoi(v);
        else if (match_arg(argv[i], "--fp8=", &v)) tc.use_fp8 = atoi(v);
        else if (match_arg(argv[i], "--gpus=", &v)) tc.gpus = atoi(v);
        else if (match_arg(argv[i], "--ddp-sim=", &v)) tc.ddp_sim = atoi(v);
        else if (match_arg(argv[i], "--muon=", &v)) tc.use_muon = atoi(v);
        else if (match_arg(argv[i], "--muon-lr=", &v)) tc.muon_lr = (float)atof(v);
        else if (match_arg(argv[i], "--ce-chunk=", &v)) tc.ce_chunk_tokens = atoi(v);
        else if (match_arg(argv[i], "--backend=", &v)) snprintf(tc.backend, sizeof(tc.backend), "%s", v);
        else if (match_arg(argv[i], "--env=", &v)) snprintf(mc.env_name, sizeof(mc.env_name), "%s", v);
        else if (match_arg(argv[i], "--tokenizer=", &v)) snprintf(mc.tokenizer_path, sizeof(mc.tokenizer_path), "%s", v);
        else if (match_arg(argv[i], "--dump=", &v)) snprintf(mc.dump_path, sizeof(mc.dump_path), "%s", v);
        else if (match_arg(argv[i], "--curriculum=", &v)) snprintf(mc.curriculum_path, sizeof(mc.curriculum_path), "%s", v);
        else if (match_arg(argv[i], "--rollout-batch=", &v)) mc.rollout_batch = atoi(v);
        else if (match_arg(argv[i], "--max-turn-tokens=", &v)) mc.max_turn_tokens = atoi(v);
        else if (match_arg(argv[i], "--max-turns=", &v)) mc.max_turns = atoi(v);
        else if (match_arg(argv[i], "--reward-mode=", &v)) mc.reward_mode = atoi(v);
        else if (match_arg(argv[i], "--hint-level=", &v)) mc.hint_level = atoi(v);
        else if (match_arg(argv[i], "--thinking=", &v)) mc.thinking = atoi(v);
        else if (match_arg(argv[i], "--death-penalty=", &v)) mc.death_penalty = (float)atof(v);
        else if (match_arg(argv[i], "--step-cost=", &v)) mc.step_cost = (float)atof(v);
        else if (match_arg(argv[i], "--replay=", &v)) mc.replay_prob = (float)atof(v);
        else if (match_arg(argv[i], "--replay-max=", &v)) mc.replay_max = atoi(v);
        else if (match_arg(argv[i], "--dyn-rounds=", &v)) mc.dyn_rounds = atoi(v);
        else if (match_arg(argv[i], "--progress=", &v)) mc.progress = (float)atof(v);
        else if (match_arg(argv[i], "--single-step=", &v)) mc.single_step = atoi(v);
        else if (match_arg(argv[i], "--start-back=", &v)) mc.start_back = atoi(v);
        else if (match_arg(argv[i], "--start-back-prob=", &v)) mc.start_back_prob = (float)atof(v);
        else if (match_arg(argv[i], "--solver-progress=", &v)) mc.solver_progress = (float)atof(v);
        else if (match_arg(argv[i], "--dyn-win=", &v)) mc.dyn_win = atoi(v);
        else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    if (strcmp(mode, "sft") == 0) {
        LLM_CHECK(model_path[0] && data_path[0], "sft requires --model and --data");
        run_sft(model_path, data_path, out_path, tc, lc, eval_data_path, resume_path, ckpt_out_path);
    } else if (strcmp(mode, "bench") == 0) {
        LLM_CHECK(model_path[0], "bench requires --model");
        run_bench(model_path, tc, lc);
    } else if (strcmp(mode, "generate") == 0) {
        LLM_CHECK(model_path[0] && tokens_csv[0], "generate requires --model and --tokens");
        run_generate_cli(model_path, tokens_csv, tc.micro_batch_size, max_new, temp, top_k, top_p,
            (uint64_t)tc.seed, tc.backend, tc.use_cudagraphs != 0, tc.qlora != 0);
    } else if (strcmp(mode, "grpo") == 0) {
        LLM_CHECK(model_path[0] && data_path[0], "grpo requires --model and --data");
        if (strcmp(mc.env_name, "dungeon") == 0) {
            if (!seq_explicit) tc.seq_len = 4096;
            if (!batch_explicit) gc.train_micro_batch = 1;
            run_grpo_multiturn(model_path, data_path, out_path, tc, lc, gc, mc, resume_path, ckpt_out_path);
        } else if (strcmp(mc.env_name, "gsm8k") == 0) {
            run_grpo(model_path, data_path, out_path, tc, lc, gc, resume_path, ckpt_out_path);
        } else {
            fprintf(stderr, "Unknown --env=%s (expected gsm8k|dungeon)\n", mc.env_name);
            return 1;
        }
    } else if (strcmp(mode, "eval_gsm8k") == 0) {
        LLM_CHECK(model_path[0] && data_path[0], "eval_gsm8k requires --model and --data");
        run_eval_gsm8k(model_path, data_path, tc.micro_batch_size, max_new, eval_limit,
            tc.backend, tc.use_cudagraphs != 0, tc.qlora != 0);
    } else if (strcmp(mode, "golden_dungeon") == 0) {
        LLM_CHECK(data_path[0], "golden_dungeon requires --data");
        run_golden_dungeon(data_path, mc, out_path, eval_limit, seq_explicit ? tc.seq_len : 4096);
    } else if (strcmp(mode, "eval_dungeon") == 0) {
        LLM_CHECK(model_path[0] && data_path[0], "eval_dungeon requires --model and --data");
        if (!seq_explicit) tc.seq_len = 4096;
        run_eval_dungeon(model_path, data_path, tc, mc, eval_limit, temp, top_k, top_p, resume_path);
    } else {
        fprintf(stderr, "Unknown mode: %s (expected sft|bench|generate|grpo|eval_gsm8k|eval_dungeon)\n", mode);
        return 1;
    }
    return 0;
}
