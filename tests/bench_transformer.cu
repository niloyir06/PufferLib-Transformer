#include <stdio.h>
#include <stdlib.h>
#include "pufferl.cu"

static float bench_ms(void (*fn)(void*), void* ctx, int warmup = 50, int iters = 300) {
    for (int i = 0; i < warmup; i++) fn(ctx);
    cudaDeviceSynchronize();
    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; i++) fn(ctx);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0;
    cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return ms / iters;
}

struct BenchCtx {
    Network net;
    TransformerWeights* tw;
    TransformerActivations* ta;
    TransformerActivations* ra;
    Prec x_tr, terms, grad_out, x_ro, kv;
    Int ep;
    int B_tr, B_ro, T, H, nh, nkv, d, L;
};

static void run_rollout_step(void* p) {
    auto* c = (BenchCtx*)p;
    c->net.forward(c->tw, c->x_ro, c->kv, c->ep, c->T - 1, c->ra, 0);
}
static void run_rollout_decode_1l(void* p) {
    auto* c = (BenchCtx*)p;
    int H_kv = c->nkv * c->d;
    launch_attn_rollout_decode(
        c->ra->r_attn_out.data, c->kv.data, c->kv.data + (long)c->B_ro * c->T * H_kv,
        c->ra->r_qkv.data, c->ep.data, c->B_ro, c->nh, c->nkv, c->T, c->d, c->T - 1, 0);
}
static void run_train_fwd(void* p) {
    auto* c = (BenchCtx*)p;
    c->net.forward_train(c->tw, c->x_tr, c->terms, Prec{}, Int{}, c->ta, 0);
}
static void run_train_bwd(void* p) {
    auto* c = (BenchCtx*)p;
    c->net.backward(c->tw, c->grad_out, c->ta, 0);
    puf_dw_join(0);
}
static void run_qkv_prep_1l(void* p) {
    auto* c = (BenchCtx*)p;
    launch_qkv_prep_train(
        c->ta->Q[0].data, c->ta->K[0].data, c->ta->V[0].data,
        c->ta->inv_rms_q[0].data, c->ta->inv_rms_k[0].data, c->ta->qkv[0].data,
        c->B_tr, c->T, c->nh, c->nkv, c->d, 0, 0);
}
static void run_flash_fwd_1l(void* p) {
    auto* c = (BenchCtx*)p;
#if !defined(PRECISION_FLOAT)
    launch_flash_attn_fwd(c->ta->o_flat[0].data, c->ta->lse[0].data,
        c->ta->Q[0].data, c->ta->K[0].data, c->ta->V[0].data, c->ta->ep_id.data,
        c->B_tr, c->nh, c->nkv, c->T, 0, c->d, 1.0f / sqrtf((float)c->d), 0);
#endif
}
static void run_flash_bwd_1l(void* p) {
    auto* c = (BenchCtx*)p;
#if !defined(PRECISION_FLOAT)
    launch_flash_attn_bwd(c->ta->dQ.data, c->ta->dK.data, c->ta->dV.data, c->ta->bwd_D.data,
        c->ta->Q[0].data, c->ta->K[0].data, c->ta->V[0].data, c->ta->o_flat[0].data,
        c->ta->tmp_proj.data, c->ta->lse[0].data, c->ta->ep_id.data,
        c->B_tr, c->nh, c->nkv, c->T, 0, c->d, 1.0f / sqrtf((float)c->d), 0);
#endif
}
static void run_qkv_prep_bwd_1l(void* p) {
    auto* c = (BenchCtx*)p;
    launch_qkv_prep_bwd(c->ta->d_qkv.data, c->ta->dQ.data, c->ta->dK.data, c->ta->dV.data,
        c->ta->qkv[0].data, c->ta->inv_rms_q[0].data, c->ta->inv_rms_k[0].data,
        c->B_tr, c->T, c->nh, c->nkv, c->d, 0, 0);
}
static void run_fwd_gemms_1l(void* p) {
    auto* c = (BenchCtx*)p;
    puf_mm(&c->ta->u1[0], &c->tw->w_qkv[0], &c->ta->qkv[0], 0);
    puf_mm(&c->ta->o_flat[0], &c->tw->w_o[0], &c->ta->tmp_proj, 0);
    puf_mm(&c->ta->u2[0], &c->tw->w_up[0], &c->ta->ffn_pre[0], 0);
    puf_mm(&c->ta->ffn_act[0], &c->tw->w_down[0], &c->ta->tmp_proj, 0);
}
static void run_fwd_norm_act_1l(void* p) {
    auto* c = (BenchCtx*)p;
    int B_TT = c->B_tr * c->T, F = c->tw->ffn_dim;
    launch_add_rmsnorm_fwd(c->ta->x_mid[0].data, c->ta->u2[0].data, c->ta->inv_rms_ffn[0].data,
        c->ta->x_in[0].data, c->ta->tmp_proj.data, B_TT, c->H, 0);
    relu2_fwd_kernel<<<relu2_grid(B_TT * F), BLOCK_SIZE, 0, 0>>>(
        c->ta->ffn_act[0].data, c->ta->ffn_pre[0].data, B_TT * F);
    launch_add_rmsnorm_fwd(c->ta->x_in[1].data, c->ta->u1[1].data, c->ta->inv_rms_attn[1].data,
        c->ta->x_mid[0].data, c->ta->tmp_proj.data, B_TT, c->H, 0);
}
static void run_ro_gemms_1l(void* p) {
    auto* c = (BenchCtx*)p;
    puf_mm(&c->ra->r_norm, &c->tw->w_qkv[0], &c->ra->r_qkv, 0);
    puf_mm(&c->ra->r_attn_out, &c->tw->w_o[0], &c->ra->r_proj, 0);
    puf_mm(&c->ra->r_norm, &c->tw->w_up[0], &c->ra->r_ffn, 0);
    puf_mm(&c->ra->r_ffn, &c->tw->w_down[0], &c->ra->r_proj, 0);
}
static void run_ro_norm_act_1l(void* p) {
    auto* c = (BenchCtx*)p;
    int F = c->tw->ffn_dim;
    launch_add_rmsnorm_fwd(c->ra->r_res.data, c->ra->r_norm.data, NULL,
        c->ra->r_res.data, c->ra->r_proj.data, c->B_ro, c->H, 0);
    relu2_fwd_kernel<<<relu2_grid(c->B_ro * F), BLOCK_SIZE, 0, 0>>>(
        c->ra->r_ffn.data, c->ra->r_ffn.data, c->B_ro * F);
    launch_add_rmsnorm_fwd(c->ra->r_res.data, c->ra->r_norm.data, NULL,
        c->ra->r_res.data, c->ra->r_proj.data, c->B_ro, c->H, 0);
}

static void run_config(const char* name, int B_ro, int mb, int T, int H, int L, int nh, int nkv, int ffn_mult) {
    int B_tr = mb / T;
    int d = H / nh;
    int H_kv = nkv * d;
    BenchCtx c = {};
    c.B_tr = B_tr; c.B_ro = B_ro; c.T = T; c.H = H; c.nh = nh; c.nkv = nkv; c.d = d; c.L = L;
    c.net = {
        .forward = transformer_forward,
        .forward_train = transformer_forward_train,
        .backward = transformer_backward,
        .init_weights = transformer_init_weights,
        .reg_params = transformer_reg_params,
        .reg_train = transformer_reg_train,
        .reg_rollout = transformer_reg_rollout,
        .create_weights = transformer_create_weights,
        .hidden = H, .num_layers = L, .num_heads = nh, .num_kv_heads = nkv,
        .ffn_dim = H * ffn_mult, .horizon = T,
        .activation_size = sizeof(TransformerActivations),
    };
    Allocator params = {}, acts = {}, grads = {}, r_acts = {};
    c.tw = (TransformerWeights*)c.net.create_weights(&c.net);
    c.net.reg_params(c.tw, &params);
    c.ta = (TransformerActivations*)calloc(1, sizeof(TransformerActivations));
    c.ra = (TransformerActivations*)calloc(1, sizeof(TransformerActivations));
    c.net.reg_train(c.tw, c.ta, &acts, &grads, mb);
    c.net.reg_rollout(c.tw, c.ra, &r_acts, B_ro);
    c.x_tr = {.shape = {B_tr, T, H}};
    c.terms = {.shape = {B_tr, T}};
    c.grad_out = {.shape = {B_tr, T, H}};
    c.x_ro = {.shape = {B_ro, H}};
    c.kv = {.shape = {L, 2, B_ro, T, H_kv}};
    c.ep = {.shape = {B_ro}};
    alloc_register(&acts, &c.x_tr);
    alloc_register(&acts, &c.terms);
    alloc_register(&acts, &c.grad_out);
    alloc_register(&r_acts, &c.x_ro);
    alloc_register(&r_acts, &c.kv);
    alloc_register(&r_acts, &c.ep);
    alloc_create(&params);
    alloc_create(&acts);
    alloc_create(&grads);
    alloc_create(&r_acts);
    ulong seed = 73;
    c.net.init_weights(c.tw, &seed, 0);
    cudaDeviceSynchronize();

    run_train_fwd(&c);
    cudaDeviceSynchronize();
    float ms_ro = bench_ms(run_rollout_step, &c);
    float ms_dec1 = bench_ms(run_rollout_decode_1l, &c);
    float ms_rog1 = bench_ms(run_ro_gemms_1l, &c);
    float ms_ron1 = bench_ms(run_ro_norm_act_1l, &c);
    float ms_fwd = bench_ms(run_train_fwd, &c);
    float ms_bwd = bench_ms(run_train_bwd, &c);
    float ms_qkv1 = bench_ms(run_qkv_prep_1l, &c);
    float ms_qkvb1 = bench_ms(run_qkv_prep_bwd_1l, &c);
    float ms_faf1 = bench_ms(run_flash_fwd_1l, &c);
    float ms_fab1 = bench_ms(run_flash_bwd_1l, &c);
    float ms_fg1  = bench_ms(run_fwd_gemms_1l, &c);
    float ms_fn1  = bench_ms(run_fwd_norm_act_1l, &c);

    printf("[%s] B_ro=%d mb=%d T=%d H=%d L=%d nh=%d nkv=%d (d=%d F=%d) params=%ld\n",
        name, B_ro, mb, T, H, L, nh, nkv, d, H * ffn_mult, params.total_elems);
    printf("  rollout_step (worst t=T-1): %7.1f us  (1L: decode=%.1f, 4xGEMM=%.1f, norm+act=%.1f)\n",
        ms_ro * 1000, ms_dec1 * 1000, ms_rog1 * 1000, ms_ron1 * 1000);
    printf("  train_fwd:                  %7.1f us  (1L: 4xGEMM=%.1f, norm+act=%.1f, qkv_prep=%.1f, flash=%.1f)\n",
        ms_fwd * 1000, ms_fg1 * 1000, ms_fn1 * 1000, ms_qkv1 * 1000, ms_faf1 * 1000);
    printf("  train_bwd:                  %7.1f us  (1L: flash_bwd=%.1f, qkv_bwd=%.1f) | fwd+bwd: %7.1f us (%.2f M tok/s)\n\n",
        ms_bwd * 1000, ms_fab1 * 1000, ms_qkvb1 * 1000, (ms_fwd + ms_bwd) * 1000, mb / ((ms_fwd + ms_bwd) * 1000.0));

    cudaFree(params.mem);
    cudaFree(acts.mem);
    cudaFree(grads.mem);
    cudaFree(r_acts.mem);
}

int main() {
    cudaSetDevice(0);
    cublas_init_handle();
    run_config("breakout_H32_T32_MHA", 4096, 65536, 32, 32, 4, 4, 4, 2);
    run_config("breakout_H32_T32_GQA2", 4096, 65536, 32, 32, 4, 4, 2, 2);
    run_config("breakout_H32_T32_MQA1", 4096, 65536, 32, 32, 4, 4, 1, 2);
    run_config("default_H128_T64_MHA", 4096,  8192, 64, 128, 4, 4, 4, 2);
    run_config("default_H128_T64_MQA1", 4096,  8192, 64, 128, 4, 4, 1, 2);
    run_config("med_H128_T64_mb32k_MHA", 4096, 32768, 64, 128, 4, 4, 4, 2);
    run_config("med_H128_T64_mb32k_MQA1", 4096, 32768, 64, 128, 4, 4, 1, 2);
    return 0;
}
