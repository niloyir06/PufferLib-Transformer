#!/usr/bin/env python3
"""
Phase 1 Parity Suite: compares PufferLib-LLM CUDA forward + backward (FP32 and BF16,
both --backend=base and --backend=ampere, with and without activation checkpointing)
directly against HuggingFace Transformers (Llama / Qwen2 / Qwen3 / SmolLM2).
"""
import os
import struct
import subprocess
import tempfile
import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    LlamaConfig, LlamaForCausalLM,
    Qwen2Config, Qwen2ForCausalLM,
    Qwen3Config, Qwen3ForCausalLM,
    AutoModelForCausalLM,
)
from hf_export import export_model_obj, extract_hf_config


def check_tensor(name, got, ref, atol, rtol, errs):
    diff = np.abs(got - ref)
    abs_e = float(np.max(diff))
    denom = float(np.max(np.abs(ref))) + 1e-6
    rel_e = abs_e / denom
    # Also compute cosine similarity for large BF16 tensors
    g_f = got.reshape(-1).astype(np.float64)
    r_f = ref.reshape(-1).astype(np.float64)
    cos = float(np.dot(g_f, r_f) / (np.linalg.norm(g_f) * np.linalg.norm(r_f) + 1e-12))
    errs[name] = (abs_e, rel_e, cos)
    ok = (abs_e <= atol) or (rel_e <= rtol)
    assert ok, (
        f"FAILED {name}: max_abs={abs_e:.3e} rel={rel_e:.3e} cos={cos:.6f} "
        f"(atol={atol}, rtol={rtol})"
    )


def run_parity_case(label, model_fn, bin_path, dtype_str, backend, grad_ckpt,
                    B, T, ce_chunk, seed, atol, rtol, dump_full_grads=True):
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    model = model_fn()
    model.eval()
    # Always compute FP32 reference in PyTorch for crystal-clear accuracy measurement
    model = model.to(torch.float32)

    sd = model.state_dict()
    cfg = extract_hf_config(model.config, sd)
    V, H, L = cfg["vocab_size"], cfg["hidden_size"], cfg["num_layers"]
    q_dim = cfg["num_heads"] * cfg["head_dim"]
    qkv_dim = q_dim + 2 * cfg["num_kv_heads"] * cfg["head_dim"]
    F_dim = cfg["intermediate_size"]
    d = cfg["head_dim"]

    # Build random tokens + shifted targets + SFT response mask (prompt masked out!)
    tokens = np_rng.integers(0, V, size=(B, T), dtype=np.int32)
    targets = np.full((B, T), -100, dtype=np.int32)
    targets[:, :-1] = tokens[:, 1:]
    loss_mask = np.ones((B, T), dtype=np.float32)
    loss_mask[:, -1] = 0.0
    # Mask first quarter of tokens as prompt (tests SFT prompt masking!)
    loss_mask[:, : max(1, T // 4)] = 0.0

    inp_t = torch.tensor(tokens, dtype=torch.long)
    tgt_t = torch.tensor(targets, dtype=torch.long)
    msk_t = torch.tensor(loss_mask, dtype=torch.float32)

    model.zero_grad()
    out = model(input_ids=inp_t, output_hidden_states=True, use_cache=False)
    logits_ref = out.logits  # (B, T, V)
    h_final_ref = out.hidden_states[-1]  # (B, T, H)

    # Exact masked cross-entropy matching llm_ce_chunk_kernel
    ce_per_tok = F.cross_entropy(
        logits_ref.view(-1, V), tgt_t.view(-1), ignore_index=-100, reduction="none"
    ).view(B, T)
    valid = (tgt_t >= 0).float() * msk_t
    loss_ref = (ce_per_tok * valid).sum() / valid.sum()
    loss_ref.backward()

    with tempfile.TemporaryDirectory() as td:
        mod_p = os.path.join(td, "model.pufllm")
        bat_p = os.path.join(td, "batch.bin")
        out_p = os.path.join(td, "out.bin")

        export_model_obj(model, mod_p, dtype=dtype_str)
        with open(bat_p, "wb") as bf:
            bf.write(struct.pack("<4i", B, T, ce_chunk, int(dump_full_grads)))
            bf.write(tokens.tobytes())
            bf.write(targets.tobytes())
            bf.write(loss_mask.tobytes())

        subprocess.run([bin_path, mod_p, bat_p, out_p, backend, str(grad_ckpt)], check=True)

        with open(out_p, "rb") as of:
            mean_loss_got = struct.unpack("<f", of.read(4))[0]
            logit_rows = struct.unpack("<i", of.read(4))[0]
            rest = np.frombuffer(of.read(), dtype=np.float32)

    off = 0
    logits_got = rest[off : off + logit_rows * V].reshape(logit_rows, V); off += logit_rows * V
    h_final_got = rest[off : off + B * T * H].reshape(B, T, H); off += B * T * H

    errs = {}
    loss_err = abs(mean_loss_got - float(loss_ref.item()))
    loss_rel = loss_err / (abs(float(loss_ref.item())) + 1e-6)
    assert loss_err <= atol or loss_rel <= rtol, (
        f"FAILED {label} loss: got={mean_loss_got:.6f} ref={loss_ref.item():.6f} rel={loss_rel:.3e}"
    )
    check_tensor("logits", logits_got, logits_ref.detach().view(-1, V)[:logit_rows].numpy(), atol, rtol, errs)
    check_tensor("h_final", h_final_got, h_final_ref.detach().numpy(), atol, rtol, errs)

    if dump_full_grads:
        params_map = dict(model.named_parameters())

        def pop(shape):
            nonlocal off
            n = int(np.prod(shape))
            arr = rest[off : off + n].reshape(shape)
            off += n
            return arr

        check_tensor("d_embed", pop((V, H)), params_map["model.embed_tokens.weight"].grad.numpy(), atol, rtol, errs)
        for l in range(L):
            p = f"model.layers.{l}"
            check_tensor(f"L{l}.d_norm1", pop((H,)), params_map[f"{p}.input_layernorm.weight"].grad.numpy(), atol, rtol, errs)
            g_qkv_ref = torch.cat([
                params_map[f"{p}.self_attn.q_proj.weight"].grad,
                params_map[f"{p}.self_attn.k_proj.weight"].grad,
                params_map[f"{p}.self_attn.v_proj.weight"].grad,
            ], dim=0).numpy()
            check_tensor(f"L{l}.d_w_qkv", pop((qkv_dim, H)), g_qkv_ref, atol, rtol, errs)
            if cfg["has_qkv_bias"]:
                gb_qkv_ref = torch.cat([
                    params_map[f"{p}.self_attn.q_proj.bias"].grad,
                    params_map[f"{p}.self_attn.k_proj.bias"].grad,
                    params_map[f"{p}.self_attn.v_proj.bias"].grad,
                ], dim=0).numpy()
                check_tensor(f"L{l}.d_b_qkv", pop((qkv_dim,)), gb_qkv_ref, atol, rtol, errs)
            if cfg["has_qk_norm"]:
                check_tensor(f"L{l}.d_q_norm", pop((d,)), params_map[f"{p}.self_attn.q_norm.weight"].grad.numpy(), atol, rtol, errs)
                check_tensor(f"L{l}.d_k_norm", pop((d,)), params_map[f"{p}.self_attn.k_norm.weight"].grad.numpy(), atol, rtol, errs)
            check_tensor(f"L{l}.d_w_o", pop((H, q_dim)), params_map[f"{p}.self_attn.o_proj.weight"].grad.numpy(), atol, rtol, errs)
            check_tensor(f"L{l}.d_norm2", pop((H,)), params_map[f"{p}.post_attention_layernorm.weight"].grad.numpy(), atol, rtol, errs)
            g_gu_ref = torch.cat([
                params_map[f"{p}.mlp.gate_proj.weight"].grad,
                params_map[f"{p}.mlp.up_proj.weight"].grad,
            ], dim=0).numpy()
            check_tensor(f"L{l}.d_w_gate_up", pop((2 * F_dim, H)), g_gu_ref, atol, rtol, errs)
            check_tensor(f"L{l}.d_w_down", pop((H, F_dim)), params_map[f"{p}.mlp.down_proj.weight"].grad.numpy(), atol, rtol, errs)
        check_tensor("d_final_norm", pop((H,)), params_map["model.norm.weight"].grad.numpy(), atol, rtol, errs)
        if not cfg["tie_word_embeddings"]:
            check_tensor("d_lm_head", pop((V, H)), params_map["lm_head.weight"].grad.numpy(), atol, rtol, errs)
        assert off == rest.size, f"offset mismatch {off} vs {rest.size}"

    worst_k = max(errs, key=lambda k: errs[k][1])
    w_abs, w_rel, w_cos = errs[worst_k]
    print(f"[PASS {label}] loss={mean_loss_got:.5f} (err={loss_err:.2e}) | "
          f"logits_rel={errs['logits'][1]:.2e} | worst={worst_k}: rel={w_rel:.2e} cos={w_cos:.5f}")


def main():
    bin_f32 = os.environ.get("TEST_LLM_F32", "./build/test_llm_parity_fp32")
    bin_bf16 = os.environ.get("TEST_LLM_BF16", "./build/test_llm_parity_bf16")

    def make_llama_d64():
        c = LlamaConfig(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=64, max_position_embeddings=256, rms_norm_eps=1e-5,
            rope_theta=10000.0, tie_word_embeddings=True,
        )
        return LlamaForCausalLM(c)

    def make_qwen25_d64():
        c = Qwen2Config(
            vocab_size=640, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256, rms_norm_eps=1e-6,
            rope_theta=1000000.0, tie_word_embeddings=True,
        )
        return Qwen2ForCausalLM(c)

    def make_qwen3_d128():
        # Exact Qwen3-0.6B quirk: hidden_size=256, nh=4, nkv=2, head_dim=128 -> q_dim=512 != H=256!
        c = Qwen3Config(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=128, max_position_embeddings=256, rms_norm_eps=1e-6,
            rope_theta=1000000.0, tie_word_embeddings=False,
        )
        return Qwen3ForCausalLM(c)

    # 1. FP32 exact parity (all 3 HF architectures + grad_checkpoint=0/1 + non-pow2 T + chunked CE)
    fp32_cases = [
        ("FP32/llama_d64_base",       make_llama_d64,  "base", 0, 2, 37, 16, 101),
        ("FP32/llama_d64_ckpt",       make_llama_d64,  "base", 1, 2, 37, 16, 101),
        ("FP32/qwen25_d64_qkvbias",   make_qwen25_d64, "base", 0, 2, 48, 20, 102),
        ("FP32/qwen3_d128_qknorm",    make_qwen3_d128, "base", 0, 2, 35, 16, 103),
        ("FP32/qwen3_d128_ckpt",      make_qwen3_d128, "base", 1, 2, 35, 16, 103),
    ]
    for name, fn, be, ckpt, B, T, chunk, seed in fp32_cases:
        run_parity_case(name, fn, bin_f32, "fp32", be, ckpt, B, T, chunk, seed, atol=2e-4, rtol=5e-4)
    print(f"ALL {len(fp32_cases)} FP32 HF PARITY TESTS PASSED!\n")

    # 2. BF16 parity across BOTH --backend=base AND --backend=ampere (d=64 & d=128 FlashAttention-2!)
    bf16_cases = [
        ("BF16/llama_d64_base",       make_llama_d64,  "base",   0, 2, 64, 32, 201),
        ("BF16/llama_d64_ampere",     make_llama_d64,  "ampere", 0, 2, 64, 32, 201),
        ("BF16/llama_d64_amp_ckpt",   make_llama_d64,  "ampere", 1, 2, 64, 32, 201),
        ("BF16/qwen25_d64_ampere",    make_qwen25_d64, "ampere", 0, 2, 70, 32, 202),
        ("BF16/qwen3_d128_base",      make_qwen3_d128, "base",   0, 2, 50, 24, 203),
        ("BF16/qwen3_d128_ampere",    make_qwen3_d128, "ampere", 0, 2, 50, 24, 203),
        ("BF16/qwen3_d128_amp_ckpt",  make_qwen3_d128, "ampere", 1, 2, 50, 24, 203),
    ]
    for name, fn, be, ckpt, B, T, chunk, seed in bf16_cases:
        run_parity_case(name, fn, bin_bf16, "bf16", be, ckpt, B, T, chunk, seed, atol=3e-2, rtol=4e-2)
    print(f"ALL {len(bf16_cases)} BF16 HF PARITY TESTS PASSED!\n")

    # 3. Optional real pretrained HF checkpoints (when TEST_REAL_HF=1)
    if os.environ.get("TEST_REAL_HF", "0") == "1":
        for hf_id in ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"]:
            print(f"=== REAL PRETRAINED HF PARITY: {hf_id} ===")
            def _load(mid=hf_id):
                return AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32)
            run_parity_case(
                f"REAL_BF16_AMPERE/{hf_id}", _load, bin_bf16, "bf16", "ampere", 1,
                B=1, T=64, ce_chunk=32, seed=301, atol=5e-2, rtol=5e-2, dump_full_grads=True
            )
        print("ALL REAL PRETRAINED HF PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
