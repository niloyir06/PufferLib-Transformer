#include <stdio.h>
#include <stdlib.h>
#include "llm_model.cu"

static void dump_gpu_to_f32_file(FILE* fp, const llm_t* d_ptr, size_t elems) {
    llm_t* h = (llm_t*)malloc(elems * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h, d_ptr, elems * sizeof(llm_t), cudaMemcpyDeviceToHost));
    if constexpr (!LLM_USE_BF16) {
        fwrite(h, sizeof(float), elems, fp);
    } else {
        float* f = (float*)malloc(elems * sizeof(float));
        for (size_t i = 0; i < elems; i++) f[i] = llm_to_f32(h[i]);
        fwrite(f, sizeof(float), elems, fp);
        free(f);
    }
    free(h);
}

static void dump_f32_gpu_to_file(FILE* fp, const float* d_ptr, size_t elems) {
    float* h = (float*)malloc(elems * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h, d_ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
    fwrite(h, sizeof(float), elems, fp);
    free(h);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <model.pufllm> <batch.bin> <out.bin> <backend:auto|base|ampere> <grad_ckpt:0|1>\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* batch_path = argv[2];
    const char* out_path = argv[3];
    const char* backend_name = argv[4];
    int grad_ckpt = atoi(argv[5]);

    FILE* bf = fopen(batch_path, "rb");
    LLM_CHECK(bf != nullptr, "failed to open batch file");
    int B, T, ce_chunk, flags;
    LLM_FREAD(&B, 4, 1, bf);
    LLM_FREAD(&T, 4, 1, bf);
    LLM_FREAD(&ce_chunk, 4, 1, bf);
    LLM_FREAD(&flags, 4, 1, bf);
    int dump_full_grads = flags & 1;
    int has_doc_pos = (flags & 2) != 0;
    int N = B * T;
    int* h_tok = (int*)malloc(N * sizeof(int));
    int* h_tgt = (int*)malloc(N * sizeof(int));
    float* h_msk = (float*)malloc(N * sizeof(float));
    int* h_doc = has_doc_pos ? (int*)malloc(N * sizeof(int)) : nullptr;
    int* h_pos = has_doc_pos ? (int*)malloc(N * sizeof(int)) : nullptr;
    LLM_FREAD(h_tok, sizeof(int), N, bf);
    LLM_FREAD(h_tgt, sizeof(int), N, bf);
    LLM_FREAD(h_msk, sizeof(float), N, bf);
    if (has_doc_pos) {
        LLM_FREAD(h_doc, sizeof(int), N, bf);
        LLM_FREAD(h_pos, sizeof(int), N, bf);
    }
    fclose(bf);

    float valid_sum = 0.0f;
    for (int i = 0; i < N; i++) {
        if (h_tgt[i] >= 0 && h_msk[i] > 0.0f) valid_sum += h_msk[i];
    }
    float grad_scale = valid_sum > 0.0f ? (1.0f / valid_sum) : 0.0f;

    LLMBackend be;
    be.init(backend_name, 0, false);

    LLMModelConfig cfg = LLMModel::read_header(model_path);
    LLMModel m;
    m.init_params(cfg, &be);
    m.load_weights(model_path);
    m.init_train(B, T, ce_chunk, grad_ckpt != 0, true);
    m.zero_grads(0);

    int *d_tok = nullptr, *d_tgt = nullptr, *d_doc = nullptr, *d_pos = nullptr;
    float *d_msk = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, N * sizeof(float), cudaMemcpyHostToDevice));
    if (has_doc_pos) {
        LLM_CUDA_CHECK(cudaMalloc(&d_doc, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMemcpy(d_doc, h_doc, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_pos, h_pos, N * sizeof(int), cudaMemcpyHostToDevice));
    }

    float loss_sum = m.forward_backward(d_tok, d_tgt, d_msk, B, T, grad_scale, true, 0, d_doc, d_pos);
    float mean_loss = valid_sum > 0.0f ? (loss_sum / valid_sum) : 0.0f;

    int logit_rows = (N < 4) ? N : 4;
    llm_t* d_sample_logits = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_sample_logits, (size_t)logit_rows * cfg.vocab_size * sizeof(llm_t)));
    be.linear_fwd(m.h_final, m.lm_head, d_sample_logits, logit_rows, cfg.vocab_size, cfg.hidden_size, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    FILE* of = fopen(out_path, "wb");
    LLM_CHECK(of != nullptr, "failed to open output file");
    LLM_FWRITE(&mean_loss, sizeof(float), 1, of);
    LLM_FWRITE(&logit_rows, sizeof(int), 1, of);
    dump_gpu_to_f32_file(of, d_sample_logits, (size_t)logit_rows * cfg.vocab_size);
    dump_gpu_to_f32_file(of, m.h_final, (size_t)N * cfg.hidden_size);

    if (dump_full_grads) {
        int L = cfg.num_layers, H = cfg.hidden_size, V = cfg.vocab_size;
        int q_dim = cfg.q_dim(), qkv_dim = cfg.qkv_dim(), F = cfg.intermediate_size, d = cfg.head_dim;
        int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
        int nv = cfg.lin_num_v_heads, dv = cfg.lin_head_v_dim;
        dump_f32_gpu_to_file(of, m.d_embed_f32, (size_t)V * H);
        for (int l = 0; l < L; l++) {
            dump_f32_gpu_to_file(of, m.grads[l].norm1_f32, H);
            if (cfg.is_linear_layer(l)) {
                dump_f32_gpu_to_file(of, m.grads[l].w_in_qkv, (size_t)conv_dim * H);
                dump_f32_gpu_to_file(of, m.grads[l].w_in_z, (size_t)val_dim * H);
                dump_f32_gpu_to_file(of, m.grads[l].w_in_ba, (size_t)(2 * nv) * H);
                dump_f32_gpu_to_file(of, m.grads[l].w_conv1d_f32, (size_t)conv_dim * 4);
                dump_f32_gpu_to_file(of, m.grads[l].gdn_A_log_f32, (size_t)nv);
                dump_f32_gpu_to_file(of, m.grads[l].gdn_dt_bias_f32, (size_t)nv);
                dump_f32_gpu_to_file(of, m.grads[l].gdn_norm_f32, (size_t)dv);
                dump_f32_gpu_to_file(of, m.grads[l].w_out_proj, (size_t)H * val_dim);
            } else {
                dump_f32_gpu_to_file(of, m.grads[l].w_qkv, (size_t)qkv_dim * H);
                if (cfg.has_qkv_bias) dump_f32_gpu_to_file(of, m.grads[l].b_qkv_f32, qkv_dim);
                if (cfg.has_qk_norm) {
                    dump_f32_gpu_to_file(of, m.grads[l].q_norm_f32, d);
                    dump_f32_gpu_to_file(of, m.grads[l].k_norm_f32, d);
                }
                dump_f32_gpu_to_file(of, m.grads[l].w_o, (size_t)H * q_dim);
            }
            dump_f32_gpu_to_file(of, m.grads[l].norm2_f32, H);
            dump_f32_gpu_to_file(of, m.grads[l].w_gate_up, (size_t)2 * F * H);
            dump_f32_gpu_to_file(of, m.grads[l].w_down, (size_t)H * F);
        }
        dump_f32_gpu_to_file(of, m.d_final_norm_f32, H);
        if (!cfg.tie_word_embeddings) {
            dump_f32_gpu_to_file(of, m.d_lm_head, (size_t)V * H);
        }
    }
    fclose(of);

    cudaFree(d_sample_logits);
    cudaFree(d_tok);
    cudaFree(d_tgt);
    cudaFree(d_msk);
    if (d_doc) cudaFree(d_doc);
    if (d_pos) cudaFree(d_pos);
    free(h_tok);
    free(h_tgt);
    free(h_msk);
    free(h_doc);
    free(h_pos);
    m.free_all();
    be.destroy();
    return 0;
}
