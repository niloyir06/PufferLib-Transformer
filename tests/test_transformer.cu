#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pufferl.cu"

static void write_f32(FILE* fp, const precision_t* d_ptr, long n) {
    precision_t* h_p = (precision_t*)malloc(n * sizeof(precision_t));
    float* h_f = (float*)malloc(n * sizeof(float));
    assert(cudaMemcpy(h_p, d_ptr, n * sizeof(precision_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (long i = 0; i < n; i++) {
        h_f[i] = to_float(h_p[i]);
    }
    assert(fwrite(h_f, sizeof(float), n, fp) == (size_t)n);
    free(h_p);
    free(h_f);
}

static void read_f32_to_dev(FILE* fp, precision_t* d_ptr, long n) {
    float* h_f = (float*)malloc(n * sizeof(float));
    precision_t* h_p = (precision_t*)malloc(n * sizeof(precision_t));
    assert(fread(h_f, sizeof(float), n, fp) == (size_t)n);
    for (long i = 0; i < n; i++) {
        h_p[i] = from_float(h_f[i]);
    }
    assert(cudaMemcpy(d_ptr, h_p, n * sizeof(precision_t), cudaMemcpyHostToDevice) == cudaSuccess);
    free(h_f);
    free(h_p);
}

static void run_rollout_horizon(Network* net, TransformerWeights* tw,
        TransformerActivations* ra, Prec kv_cache, Int ep_start, Int prev_ep_start,
        Prec x_step, Float term_step,
        const float* h_x, const float* h_terms, float* h_y_out,
        int B, int T, int H, int kv_offset) {
    precision_t* h_step_in = (precision_t*)malloc((long)B * H * sizeof(precision_t));
    precision_t* h_step_out = (precision_t*)malloc((long)B * H * sizeof(precision_t));
    float* h_step_term = (float*)malloc(B * sizeof(float));
    for (int t = 0; t < T; t++) {
        for (int b = 0; b < B; b++) {
            h_step_term[b] = h_terms[b * T + t];
            for (int h = 0; h < H; h++) {
                h_step_in[b * H + h] = from_float(h_x[(b * T + t) * H + h]);
            }
        }
        cudaMemcpy(x_step.data, h_step_in, (long)B * H * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(term_step.data, h_step_term, B * sizeof(float), cudaMemcpyHostToDevice);
        update_ep_start<<<grid_size(B), BLOCK_SIZE, 0, 0>>>(
            ep_start.data, kv_offset ? prev_ep_start.data : NULL,
            term_step.data, 0, B, t, kv_offset);
        Prec y_t = net->forward(tw, x_step, kv_cache, ep_start, t, ra, 0);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        if (h_y_out) {
            cudaMemcpy(h_step_out, y_t.data, (long)B * H * sizeof(precision_t), cudaMemcpyDeviceToHost);
            for (int b = 0; b < B; b++) {
                for (int h = 0; h < H; h++) {
                    h_y_out[(b * T + t) * H + h] = to_float(h_step_out[b * H + h]);
                }
            }
        }
    }
    free(h_step_in);
    free(h_step_out);
    free(h_step_term);
}

int main(int argc, char** argv) {
    assert(argc == 3 && "usage: test_transformer <in.bin> <out.bin>");
    cudaSetDevice(0);
    cublas_init_handle();

    FILE* fin = fopen(argv[1], "rb");
    assert(fin != NULL);
    int hdr[9];
    assert(fread(hdr, sizeof(int), 9, fin) == 9);
    int B = hdr[0], T = hdr[1], H = hdr[2], L = hdr[3];
    int nh = hdr[4], nkv = hdr[5], ffn_mult = hdr[6], use_swiglu = hdr[7], kv_carry = hdr[8];
    int d = H / nh;
    int H_kv = nkv * d;
    int kv_offset = kv_carry ? T : 0;
    int T_cap = T + kv_offset;

    Network net = {
        .forward = transformer_forward,
        .forward_train = transformer_forward_train,
        .backward = transformer_backward,
        .init_weights = transformer_init_weights,
        .reg_params = transformer_reg_params,
        .reg_train = transformer_reg_train,
        .reg_rollout = transformer_reg_rollout,
        .create_weights = transformer_create_weights,
        .hidden = H,
        .num_layers = L,
        .num_heads = nh,
        .num_kv_heads = nkv,
        .ffn_dim = H * ffn_mult,
        .horizon = T,
        .use_swiglu = use_swiglu != 0,
        .kv_carry = kv_carry != 0,
        .activation_size = sizeof(TransformerActivations),
    };

    Allocator params = {}, acts = {}, grads = {}, r_acts = {};
    TransformerWeights* tw = (TransformerWeights*)net.create_weights(&net);
    net.reg_params(tw, &params);

    TransformerActivations* ta = (TransformerActivations*)calloc(1, sizeof(TransformerActivations));
    TransformerActivations* ra = (TransformerActivations*)calloc(1, sizeof(TransformerActivations));
    net.reg_train(tw, ta, &acts, &grads, B * T);
    net.reg_rollout(tw, ra, &r_acts, B);

    Prec kv_cache = {.shape = {L, 2, B, T_cap, H_kv}};
    Int ep_start = {.shape = {B}};
    Int prev_ep_start = {.shape = {B}};
    Prec init_kv = {.shape = {B, (long)L * 2 * T * H_kv}};
    Int init_ep_start = {.shape = {B}};
    Prec x_in = {.shape = {B, T, H}};
    Prec terms = {.shape = {B, T}};
    Prec grad_out = {.shape = {B, T, H}};
    Prec x_step = {.shape = {B, H}};
    Float term_step = {.shape = {B}};
    alloc_register(&r_acts, &kv_cache);
    alloc_register(&r_acts, &ep_start);
    alloc_register(&r_acts, &prev_ep_start);
    alloc_register(&acts, &init_kv);
    alloc_register(&acts, &init_ep_start);
    alloc_register(&acts, &x_in);
    alloc_register(&acts, &terms);
    alloc_register(&acts, &grad_out);
    alloc_register(&r_acts, &x_step);
    alloc_register(&r_acts, &term_step);

    alloc_create(&params);
    alloc_create(&acts);
    alloc_create(&grads);
    alloc_create(&r_acts);

    // Read weights in reg_params order (one layer at a time: qkv, o, up, down)
    for (int l = 0; l < L; l++) {
        read_f32_to_dev(fin, tw->w_qkv[l].data, numel(tw->w_qkv[l].shape));
        read_f32_to_dev(fin, tw->w_o[l].data, numel(tw->w_o[l].shape));
        read_f32_to_dev(fin, tw->w_up[l].data, numel(tw->w_up[l].shape));
        read_f32_to_dev(fin, tw->w_down[l].data, numel(tw->w_down[l].shape));
    }

    float* h_x_prev = NULL;
    float* h_terms_prev = NULL;
    if (kv_carry) {
        h_x_prev = (float*)malloc((long)B * T * H * sizeof(float));
        h_terms_prev = (float*)malloc((long)B * T * sizeof(float));
        assert(fread(h_x_prev, sizeof(float), (long)B * T * H, fin) == (size_t)((long)B * T * H));
        assert(fread(h_terms_prev, sizeof(float), (long)B * T, fin) == (size_t)((long)B * T));
    }
    read_f32_to_dev(fin, x_in.data, (long)B * T * H);
    read_f32_to_dev(fin, terms.data, (long)B * T);
    read_f32_to_dev(fin, grad_out.data, (long)B * T * H);
    fclose(fin);

    // Prepare host copies of quantized x_in / terms for exact rollout input match.
    float* h_x = (float*)malloc((long)B * T * H * sizeof(float));
    float* h_terms = (float*)malloc((long)B * T * sizeof(float));
    precision_t* h_xp = (precision_t*)malloc((long)B * T * H * sizeof(precision_t));
    precision_t* h_tp = (precision_t*)malloc((long)B * T * sizeof(precision_t));
    cudaMemcpy(h_xp, x_in.data, (long)B * T * H * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tp, terms.data, (long)B * T * sizeof(precision_t), cudaMemcpyDeviceToHost);
    for (long i = 0; i < (long)B * T * H; i++) h_x[i] = to_float(h_xp[i]);
    for (long i = 0; i < (long)B * T; i++) h_terms[i] = to_float(h_tp[i]);

    // If kv_carry, run horizon 0 rollout -> rollover -> snapshot into init_kv/init_ep_start.
    if (kv_carry) {
        cudaMemset(kv_cache.data, 0, numel(kv_cache.shape) * sizeof(precision_t));
        fill_int_kernel<<<grid_size(B), BLOCK_SIZE>>>(prev_ep_start.data, T, B);
        run_rollout_horizon(&net, tw, ra, kv_cache, ep_start, prev_ep_start,
            x_step, term_step, h_x_prev, h_terms_prev, NULL, B, T, H, kv_offset);
        long ro_pairs = (long)L * B * nkv * T * (d >> 1);
        kv_rollover_kernel<<<grid_size(ro_pairs), BLOCK_SIZE>>>(
            kv_cache.data, L, B, nkv, T, d);
        update_prev_ep_start<<<grid_size(B), BLOCK_SIZE>>>(
            prev_ep_start.data, ep_start.data, B, T);
        long snap_pairs = (long)B * L * 2 * nkv * T * (d >> 1);
        kv_snapshot_to_rollout_kernel<<<grid_size(snap_pairs), BLOCK_SIZE>>>(
            init_kv.data, kv_cache.data, L, B, nkv, T, d);
        cudaMemcpy(init_ep_start.data, prev_ep_start.data, B * sizeof(int), cudaMemcpyDeviceToDevice);
        assert(cudaDeviceSynchronize() == cudaSuccess);
    }

    // 1. Training forward + backward on current horizon
    Prec y_train = net.forward_train(tw, x_in, terms,
        kv_carry ? init_kv : Prec{}, kv_carry ? init_ep_start : Int{}, ta, 0);
    Prec grad_x = net.backward(tw, grad_out, ta, 0);
    puf_dw_join(0);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    // 2. Step-by-step rollout forward on current horizon
    float* h_y_roll = (float*)malloc((long)B * T * H * sizeof(float));
    run_rollout_horizon(&net, tw, ra, kv_cache, ep_start, prev_ep_start,
        x_step, term_step, h_x, h_terms, h_y_roll, B, T, H, kv_offset);

    FILE* fout = fopen(argv[2], "wb");
    assert(fout != NULL);
    write_f32(fout, y_train.data, (long)B * T * H);
    assert(fwrite(h_y_roll, sizeof(float), (long)B * T * H, fout) == (size_t)((long)B * T * H));
    write_f32(fout, grad_x.data, (long)B * T * H);
    for (int l = 0; l < L; l++) {
        write_f32(fout, ta->wgrad_qkv[l].data, numel(ta->wgrad_qkv[l].shape));
        write_f32(fout, ta->wgrad_o[l].data, numel(ta->wgrad_o[l].shape));
        write_f32(fout, ta->wgrad_up[l].data, numel(ta->wgrad_up[l].shape));
        write_f32(fout, ta->wgrad_down[l].data, numel(ta->wgrad_down[l].shape));
    }
    fclose(fout);
    return 0;
}
