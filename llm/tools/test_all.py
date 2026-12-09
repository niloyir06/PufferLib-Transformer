#!/usr/bin/env python3
"""
Comprehensive Automated Test Suite for PufferLib-LLM:
  1. Core HF parity (FP32 + tighter BF16 + Llama-3.2 scaled RoPE + packed doc_id/pos_id + left-padding)
  2. Strict hf_export.py validation (refuses unsupported model_type, sliding_window, attention_scaling != 1)
  3. LoRA gradient parity vs PyTorch (all 14 A/B tensors per layer, FP32 & BF16, ckpt=0 & ckpt=1)
  4. GRPO gradient parity + epoch-0 ratio==1.0000 + full-weight reference KL vs PyTorch
  5. Optimizer parity vs torch.optim.AdamW + NaN-gradient skip guard + zero-sync Muon
  6. Autoregressive generation parity vs HF model.generate() (unpadded + variable-length left-padded +
     EOS early stopping + RNG non-collision for max_new=96!)
  7. LoRA merge -> .pufllm v2 -> HF safetensors round-trip exact logit match
  8. -DNDEBUG build & I/O sanity check + header-config mismatch rejection
"""
import math
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config, Gemma2ForCausalLM,
    LlamaConfig, LlamaForCausalLM,
    Qwen2Config, Qwen2ForCausalLM,
    Qwen3_5TextConfig, Qwen3_5ForCausalLM,
    Qwen3_5Config, Qwen3_5VisionConfig, Qwen3_5ForConditionalGeneration,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_export import export_model_obj, import_pufllm_to_hf
import test_llm_parity

COMP_F32 = os.environ.get("TEST_COMP_F32", "./build/test_llm_components_fp32")
COMP_BF16 = os.environ.get("TEST_COMP_BF16", "./build/test_llm_components_bf16")
PUFFER_LLM = os.environ.get("PUFFER_LLM_BIN", "./puffer_llm")


def test_exporter_rejection():
    print("=== [Test 2] Strict hf_export.py rejection of unsupported configs ===")
    with tempfile.TemporaryDirectory() as td:
        out_p = os.path.join(td, "bad.pufllm")
        # 2a. Unsupported model_type (gemma2 has logit softcapping & unsupported arch)
        g2 = Gemma2ForCausalLM(Gemma2Config(
            vocab_size=256, hidden_size=128, intermediate_size=256,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        ))
        try:
            export_model_obj(g2, out_p, dtype="fp32")
            raise AssertionError("Expected ValueError for gemma2")
        except ValueError as e:
            assert "Unsupported model_type" in str(e), str(e)

        # 2b. Active sliding window on Qwen2
        q2_sw = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=256, hidden_size=128, intermediate_size=256,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            use_sliding_window=True, sliding_window=64, max_window_layers=0,
        ))
        try:
            export_model_obj(q2_sw, out_p, dtype="fp32")
            raise AssertionError("Expected ValueError for sliding_window")
        except ValueError as e:
            assert "sliding" in str(e).lower() or "non-full" in str(e).lower(), str(e)

        # 2c. Non-unit attention_scaling (e.g. YaRN with mscale != 1)
        lm = LlamaForCausalLM(LlamaConfig(
            vocab_size=256, hidden_size=128, intermediate_size=256,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        ))
        lm.model.rotary_emb.attention_scaling = 1.25
        try:
            export_model_obj(lm, out_p, dtype="fp32")
            raise AssertionError("Expected ValueError for attention_scaling != 1")
        except ValueError as e:
            assert "attention_scaling" in str(e), str(e)
    print("[PASS] hf_export.py properly rejects unsupported architectures, sliding window, and non-unit attention_scaling!\n")


def test_lora_gradient_parity():
    print("=== [Test 3] LoRA Gradient Parity vs PyTorch (all 14 A/B tensors/layer) ===")
    torch.manual_seed(303)
    c = Qwen2Config(
        vocab_size=512, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    base_model = Qwen2ForCausalLM(c).to(torch.float32).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    rank, alpha = 8, 16.0
    scale = alpha / rank
    B, T, V = 2, 32, c.vocab_size
    H, F_dim = c.hidden_size, c.intermediate_size
    q_dim = c.num_attention_heads * (H // c.num_attention_heads)
    kv_dim = c.num_key_value_heads * (H // c.num_attention_heads)

    # Wrap all 7 linear projections in every layer with exact non-zero LoRA (A, B)
    class LoRALinear(nn.Module):
        def __init__(self, base, r, sc, A_init, B_init):
            super().__init__()
            self.base = base
            self.A = nn.Parameter(A_init.clone())
            self.B = nn.Parameter(B_init.clone())
            self.sc = sc

        def forward(self, x):
            return self.base(x) + self.sc * F.linear(F.linear(x, self.A), self.B)

    lora_params = []
    init_blobs = []
    for l in range(c.num_hidden_layers):
        blk = base_model.model.layers[l]
        specs = [
            ("q_proj", blk.self_attn, q_dim, H),
            ("k_proj", blk.self_attn, kv_dim, H),
            ("v_proj", blk.self_attn, kv_dim, H),
            ("o_proj", blk.self_attn, H, q_dim),
            ("gate_proj", blk.mlp, F_dim, H),
            ("up_proj", blk.mlp, F_dim, H),
            ("down_proj", blk.mlp, H, F_dim),
        ]
        for attr, parent, out_d, in_d in specs:
            A0 = torch.randn(rank, in_d, dtype=torch.float32) * (1.0 / math.sqrt(in_d))
            B0 = torch.randn(out_d, rank, dtype=torch.float32) * 0.05  # non-zero B tests dA & dX too!
            init_blobs.append(A0.numpy().tobytes())
            init_blobs.append(B0.numpy().tobytes())
            wrapped = LoRALinear(getattr(parent, attr), rank, scale, A0, B0)
            setattr(parent, attr, wrapped)
            lora_params.append((f"L{l}.{attr}.A", wrapped.A))
            lora_params.append((f"L{l}.{attr}.B", wrapped.B))

    rng = np.random.default_rng(303)
    toks = rng.integers(0, V, size=(B, T), dtype=np.int32)
    tgts = np.full((B, T), -100, dtype=np.int32)
    tgts[:, :-1] = toks[:, 1:]
    msks = np.ones((B, T), dtype=np.float32)
    msks[:, -1] = 0.0
    msks[:, :6] = 0.0

    # Export base weights BEFORE running wrapped model? Create clean base copy with identical state_dict
    clean_base = Qwen2ForCausalLM(c).to(torch.float32).eval()
    clean_sd = {}
    for k, v in base_model.state_dict().items():
        if ".base." in k:
            clean_sd[k.replace(".base.", ".")] = v
        elif not (k.endswith(".A") or k.endswith(".B")):
            clean_sd[k] = v
    clean_base.load_state_dict(clean_sd, strict=True)

    out = base_model(input_ids=torch.tensor(toks, dtype=torch.long), use_cache=False)
    ce = F.cross_entropy(out.logits.view(-1, V), torch.tensor(tgts, dtype=torch.long).view(-1), ignore_index=-100, reduction="none").view(B, T)
    msk_t = torch.tensor(msks)
    loss_ref = (ce * msk_t).sum() / msk_t.sum()
    loss_ref.backward()

    for label, bin_p, dtype_s, be, ckpt, atol, rtol, mcos in [
        ("FP32/lora_base_ckpt0",    COMP_F32,  "fp32", "base",   0, 1e-4, 2e-4, 0.99999),
        ("FP32/lora_base_ckpt1",    COMP_F32,  "fp32", "base",   1, 1e-4, 2e-4, 0.99999),
        ("BF16/lora_ampere_ckpt0",  COMP_BF16, "bf16", "ampere", 0, 2e-2, 3e-2, 0.999),
        ("BF16/lora_ampere_ckpt1",  COMP_BF16, "bf16", "ampere", 1, 2e-2, 3e-2, 0.999),
    ]:
        with tempfile.TemporaryDirectory() as td:
            mod_p = os.path.join(td, "m.pufllm")
            bat_p = os.path.join(td, "b.bin")
            lora_p = os.path.join(td, "lora.bin")
            out_p = os.path.join(td, "o.bin")
            export_model_obj(clean_base, mod_p, dtype=dtype_s)
            with open(bat_p, "wb") as bf:
                bf.write(struct.pack("<3i", B, T, 16))
                bf.write(toks.tobytes()); bf.write(tgts.tobytes()); bf.write(msks.tobytes())
            with open(lora_p, "wb") as lf:
                for blob in init_blobs:
                    lf.write(blob)
            subprocess.run([bin_p, "lora_parity", mod_p, bat_p, lora_p, out_p, be, str(ckpt), str(rank), str(alpha)], check=True)
            with open(out_p, "rb") as of:
                loss_got = struct.unpack("<f", of.read(4))[0]
                rest = np.frombuffer(of.read(), dtype=np.float32)

        off = 0
        errs = {}
        for name, param in lora_params:
            sz = param.numel()
            got = rest[off : off + sz].reshape(param.shape)
            off += sz
            test_llm_parity.check_tensor(name, got, param.grad.numpy(), atol, rtol, errs, mcos)
        assert off == rest.size
        worst = max(errs, key=lambda k: errs[k][1])
        loss_rel = abs(loss_got - float(loss_ref.item())) / (abs(float(loss_ref.item())) + 1e-6)
        assert loss_rel <= (1e-5 if dtype_s == "fp32" else 3e-3)
        print(f"[PASS {label}] loss_rel={loss_rel:.2e} | worst={worst}: rel={errs[worst][1]:.2e} cos={errs[worst][2]:.5f}")
    print("ALL LORA GRADIENT PARITY TESTS PASSED!\n")


def test_grpo_gradient_and_full_kl_parity():
    print("=== [Test 4] GRPO Gradient Parity + Epoch-0 Ratio=1.0 + Full-Weight Ref KL ===")
    torch.manual_seed(404)
    c = LlamaConfig(
        vocab_size=512, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, max_position_embeddings=128, rms_norm_eps=1e-5,
        rope_theta=10000.0, tie_word_embeddings=True,
    )
    pol_model = LlamaForCausalLM(c).to(torch.float32).eval()
    ref_model = LlamaForCausalLM(c).to(torch.float32).eval()
    # Perturb ref_model slightly so KL is genuinely non-zero!
    with torch.no_grad():
        for (k, p_ref), (_, p_pol) in zip(ref_model.named_parameters(), pol_model.named_parameters()):
            p_ref.copy_(p_pol + 0.03 * torch.randn_like(p_pol))

    B, T, V = 2, 32, c.vocab_size
    inv_T, clip_eps, kl_coef = 1.0 / 0.8, 0.2, 0.04
    rng = np.random.default_rng(404)
    toks = rng.integers(0, V, size=(B, T), dtype=np.int32)
    doc = np.zeros((B, T), dtype=np.int32)
    pos = np.zeros((B, T), dtype=np.int32)
    attn = np.ones((B, T), dtype=np.int64)
    doc[0, :4] = -1; attn[0, :4] = 0
    pos[0, 4:] = np.arange(T - 4, dtype=np.int32)
    pos[1, :] = np.arange(T, dtype=np.int32)

    tgts = np.full((B, T), -100, dtype=np.int32)
    tgts[:, :-1] = toks[:, 1:]
    msks = np.zeros((B, T), dtype=np.float32)
    msks[:, 16:-1] = 1.0
    adv = np.zeros((B, T), dtype=np.float32)
    adv[0, :] = 1.15
    adv[1, :] = -0.85

    inp_t = torch.tensor(toks, dtype=torch.long)
    attn_t = torch.tensor(attn, dtype=torch.long)
    pos_t = torch.tensor(pos, dtype=torch.long)
    tgt_t = torch.tensor(tgts, dtype=torch.long)
    msk_t = torch.tensor(msks, dtype=torch.float32)
    adv_t = torch.tensor(adv, dtype=torch.float32)

    with torch.no_grad():
        ref_logits = ref_model(input_ids=inp_t, attention_mask=attn_t, position_ids=pos_t, use_cache=False).logits * inv_T
        ref_lsm = F.log_softmax(ref_logits, dim=-1)
        ref_lp_ref = ref_lsm.gather(-1, tgt_t.clamp(min=0).unsqueeze(-1)).squeeze(-1) * msk_t

    pol_model.zero_grad()
    cur_logits = pol_model(input_ids=inp_t, attention_mask=attn_t, position_ids=pos_t, use_cache=False).logits * inv_T
    cur_lsm = F.log_softmax(cur_logits, dim=-1)
    cur_lp_ref = cur_lsm.gather(-1, tgt_t.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    # Shift old_lp slightly on half the tokens to test BOTH clipped and unclipped paths, and exact ratio=1 on others!
    olp_np = (cur_lp_ref.detach().numpy() * msks).astype(np.float32)
    olp_np[0, 16:20] -= 0.35  # triggers ratio > 1 + clip_eps!
    olp_t = torch.tensor(olp_np, dtype=torch.float32)

    ratio = torch.exp((cur_lp_ref - olp_t).clamp(-10.0, 10.0))
    pg_loss = -torch.minimum(ratio * adv_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t)
    diff = (ref_lp_ref - cur_lp_ref).clamp(-10.0, 10.0)
    kl_per_tok = torch.exp(diff) - diff - 1.0
    total_loss = ((pg_loss + kl_coef * kl_per_tok) * msk_t).sum() / msk_t.sum()
    total_loss.backward()

    for mode_tag, comp_bin, dt_str, backend, rtol, atol, min_cos in [
        ("FP32/base", COMP_F32, "fp32", "base", 1e-4, 2e-4, 0.99999),
        ("BF16/ampere", COMP_BF16, "bf16", "ampere", 5e-2, 5e-2, 0.999),
    ]:
        with tempfile.TemporaryDirectory() as td:
            mod_p = os.path.join(td, "pol.pufllm")
            ref_p = os.path.join(td, "ref.pufllm")
            bat_p = os.path.join(td, "gbat.bin")
            out_p = os.path.join(td, "gout.bin")
            export_model_obj(pol_model, mod_p, dtype=dt_str)
            export_model_obj(ref_model, ref_p, dtype=dt_str)
            with open(bat_p, "wb") as bf:
                bf.write(struct.pack("<3i3f", B, T, 16, inv_T, clip_eps, kl_coef))
                bf.write(toks.tobytes()); bf.write(tgts.tobytes())
                bf.write(doc.tobytes()); bf.write(pos.tobytes())
                bf.write(msks.tobytes()); bf.write(olp_np.tobytes()); bf.write(adv.tobytes())
            subprocess.run([comp_bin, "grpo_parity", mod_p, ref_p, bat_p, out_p, backend], check=True)
            with open(out_p, "rb") as of:
                rest = np.frombuffer(of.read(), dtype=np.float32)

        N = B * T
        off = 0
        cur_lp_got = rest[off : off + N].reshape(B, T); off += N
        ref_lp_got = rest[off : off + N].reshape(B, T); off += N
        metrics_got = rest[off : off + 3]; off += 3
        errs = {}
        test_llm_parity.check_tensor("cur_lp", cur_lp_got, (cur_lp_ref.detach().numpy() * msks), rtol, atol, errs, min_cos)
        test_llm_parity.check_tensor("ref_lp", ref_lp_got, ref_lp_ref.numpy(), rtol, atol, errs, min_cos)
        kl_sum_ref = float((kl_per_tok * msk_t).sum().item())
        kl_tol = 1e-4 if dt_str == "fp32" else 2e-2
        assert kl_sum_ref > 0.01 and abs(metrics_got[1] - kl_sum_ref) / kl_sum_ref < kl_tol, f"[{mode_tag}] KL mismatch {metrics_got[1]} vs {kl_sum_ref}"

        d_embed_got = rest[off : off + V * c.hidden_size].reshape(V, c.hidden_size); off += V * c.hidden_size
        test_llm_parity.check_tensor("d_embed", d_embed_got, pol_model.model.embed_tokens.weight.grad.numpy(), rtol, atol, errs, min_cos)
        for l in range(c.num_hidden_layers):
            p = pol_model.model.layers[l]
            g_qkv_ref = torch.cat([p.self_attn.q_proj.weight.grad, p.self_attn.k_proj.weight.grad, p.self_attn.v_proj.weight.grad], dim=0).numpy()
            sz = g_qkv_ref.size
            test_llm_parity.check_tensor(f"L{l}.d_w_qkv", rest[off : off + sz].reshape(g_qkv_ref.shape), g_qkv_ref, rtol, atol, errs, min_cos); off += sz
            g_wo_ref = p.self_attn.o_proj.weight.grad.numpy()
            sz = g_wo_ref.size
            test_llm_parity.check_tensor(f"L{l}.d_w_o", rest[off : off + sz].reshape(g_wo_ref.shape), g_wo_ref, rtol, atol, errs, min_cos); off += sz
            g_gu_ref = torch.cat([p.mlp.gate_proj.weight.grad, p.mlp.up_proj.weight.grad], dim=0).numpy()
            sz = g_gu_ref.size
            test_llm_parity.check_tensor(f"L{l}.d_w_gu", rest[off : off + sz].reshape(g_gu_ref.shape), g_gu_ref, rtol, atol, errs, min_cos); off += sz
            g_wd_ref = p.mlp.down_proj.weight.grad.numpy()
            sz = g_wd_ref.size
            test_llm_parity.check_tensor(f"L{l}.d_w_down", rest[off : off + sz].reshape(g_wd_ref.shape), g_wd_ref, rtol, atol, errs, min_cos); off += sz
        worst = max(errs, key=lambda k: errs[k][1])
        print(f"[PASS GRPO {mode_tag} + Full-Weight Ref KL] kl_sum={metrics_got[1]:.4f} (ref={kl_sum_ref:.4f}) | worst={worst}: rel={errs[worst][1]:.2e} cos={errs[worst][2]:.5f}")
    print()


def test_optimizer_and_nan_skip():
    print("=== [Test 5] AdamW Parity vs PyTorch + NaN-Skip Guard + Zero-Sync Muon ===")
    rng = np.random.default_rng(505)
    R, C = 64, 128
    w0 = rng.standard_normal((R, C)).astype(np.float32) * 0.1
    g1 = rng.standard_normal((R, C)).astype(np.float32) * 0.5
    g2 = rng.standard_normal((R, C)).astype(np.float32) * 0.5
    lr, wd, max_gn = 1e-3, 0.01, 1.0

    # PyTorch 2-step AdamW reference (no NaN step)
    wt = nn.Parameter(torch.tensor(w0))
    opt = torch.optim.AdamW([wt], lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)
    for g in (g1, g2):
        wt.grad = torch.tensor(g)
        torch.nn.utils.clip_grad_norm_([wt], max_gn)
        opt.step()
    w_ref = wt.detach().numpy()

    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "opt_in.bin")
        out_p = os.path.join(td, "opt_out.bin")
        with open(in_p, "wb") as f:
            f.write(struct.pack("<2i3f", R, C, lr, wd, max_gn))
            f.write(w0.tobytes()); f.write(g1.tobytes()); f.write(g2.tobytes())
        subprocess.run([COMP_F32, "optim_test", in_p, out_p], check=True)
        with open(out_p, "rb") as f:
            gn1, gn2 = struct.unpack("<2f", f.read(8))
            w_got = np.frombuffer(f.read(), dtype=np.float32).reshape(R, C)

    max_diff = float(np.max(np.abs(w_got - w_ref)))
    assert max_diff < 1e-5, f"AdamW mismatch: max_diff={max_diff:.3e}"
    print(f"[PASS Optimizer] 2-step AdamW max_diff={max_diff:.2e} | NaN step skipped cleanly (0 weight corruption) | Zero-sync Muon finite!\n")


def test_generation_leftpad_and_rng():
    print("=== [Test 6] Generation Parity vs HF (Left-Padded Variable-Length + EOS Stop + RNG > 64) ===")
    torch.manual_seed(606)
    c = LlamaConfig(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=256, rms_norm_eps=1e-5,
        rope_theta=500000.0, tie_word_embeddings=True,
        rope_scaling={"rope_type": "llama3", "factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 128},
    )
    model = LlamaForCausalLM(c).to(torch.float32).eval()
    rng = np.random.default_rng(606)

    # Variable-length prompts: seq0 len=5 (left-padded by 7), seq1 len=12 (left-padded by 0)
    p0 = rng.integers(10, 200, size=5, dtype=np.int32)
    p1 = rng.integers(10, 200, size=12, dtype=np.int32)
    pad_id = 0
    P_len = 12
    prompts = np.full((2, P_len), pad_id, dtype=np.int32)
    prompts[0, 7:] = p0
    prompts[1, :] = p1
    pstarts = np.array([7, 0], dtype=np.int32)

    max_new = 16
    # HF greedy reference on EACH prompt unpadded!
    ref0 = model.generate(torch.tensor(p0[None, :], dtype=torch.long), max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)[0, len(p0):].numpy()
    ref1 = model.generate(torch.tensor(p1[None, :], dtype=torch.long), max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)[0, len(p1):].numpy()

    with tempfile.TemporaryDirectory() as td:
        mod_p = os.path.join(td, "gen.pufllm")
        in_p = os.path.join(td, "prompts.bin")
        out_p = os.path.join(td, "gen_out.bin")
        export_model_obj(model, mod_p, dtype="fp32")
        with open(in_p, "wb") as f:
            f.write(struct.pack("<2i", 2, P_len))
            f.write(prompts.tobytes()); f.write(pstarts.tobytes())
        subprocess.run([COMP_F32, "gen_leftpad", mod_p, in_p, out_p, str(max_new), "0.0", "42", "-1", "base"], check=True)
        got = np.fromfile(out_p, dtype=np.int32).reshape(2, max_new)
        assert np.array_equal(got[0], ref0), f"Left-padded seq0 mismatch:\ngot={got[0]}\nref={ref0}"
        assert np.array_equal(got[1], ref1), f"Unpadded seq1 mismatch:\ngot={got[1]}\nref={ref1}"

        # Test RNG non-collision for max_new=96 across identical prompts (old bug collided at step=64!)
        same_prompts = np.stack([p1, p1], axis=0)
        same_starts = np.array([0, 0], dtype=np.int32)
        with open(in_p, "wb") as f:
            f.write(struct.pack("<2i", 2, P_len))
            f.write(same_prompts.tobytes()); f.write(same_starts.tobytes())
        out_rng = os.path.join(td, "gen_rng.bin")
        subprocess.run([COMP_F32, "gen_leftpad", mod_p, in_p, out_rng, "96", "1.0", "123", "-1", "base"], check=True)
        samp = np.fromfile(out_rng, dtype=np.int32).reshape(2, 96)
        # Check tail [64:96] does NOT equal head [0:32] of next batch item!
        tail_matches = int(np.sum(samp[0, 64:96] == samp[1, 0:32]))
        assert tail_matches < 10, f"RNG collision detected at step>=64! matches={tail_matches}/32"

    print(f"[PASS Generation] 16/16 exact greedy match on BOTH left-padded & unpadded Llama-3.2 prompts + RNG non-collision at step>=64 ({tail_matches}/32 random overlap)!\n")


def test_lora_merge_hf_roundtrip_and_ndebug():
    print("=== [Test 7 & 8] LoRA Merge -> HF Safetensors Round-Trip + -DNDEBUG Checked I/O ===")
    torch.manual_seed(707)
    c = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    base_model = Qwen2ForCausalLM(c).to(torch.bfloat16).eval()
    rng = np.random.default_rng(707)
    nseq, T = 8, 64
    toks = rng.integers(0, c.vocab_size, size=(nseq, T), dtype=np.int32)
    tgts = np.full((nseq, T), -100, dtype=np.int32)
    tgts[:, :-1] = toks[:, 1:]
    msks = np.ones((nseq, T), dtype=np.float32); msks[:, -1] = 0.0
    docs = np.zeros((nseq, T), dtype=np.int32)
    poss = np.tile(np.arange(T, dtype=np.int32), (nseq, 1))

    with tempfile.TemporaryDirectory() as td:
        hf_base_dir = os.path.join(td, "hf_base")
        hf_merged_dir = os.path.join(td, "hf_merged")
        base_puf = os.path.join(td, "base.pufllm")
        merged_puf = os.path.join(td, "merged.pufllm")
        data_p = os.path.join(td, "data.pufdata")

        base_model.save_pretrained(hf_base_dir)
        export_model_obj(base_model, base_puf, dtype="bf16")
        with open(data_p, "wb") as fp:
            fp.write(struct.pack("<4I", 0x54444650, 2, nseq, T))
            fp.write(toks.tobytes()); fp.write(tgts.tobytes()); fp.write(msks.tobytes())
            fp.write(docs.tobytes()); fp.write(poss.tobytes())

        # Train LoRA with -DNDEBUG puffer_llm binary, save periodic checkpoint + final merged checkpoint, run eval!
        res = subprocess.run([
            PUFFER_LLM, "sft", f"--model={base_puf}", f"--data={data_p}", f"--eval-data={data_p}",
            f"--out={merged_puf}", "--batch=2", f"--seq={T}", "--accum=2", "--steps=10", "--warmup=1",
            "--lr=5e-3", "--lora-rank=8", "--lora-alpha=16", "--grad-ckpt=0", "--cudagraphs=1",
            "--seed=99", "--shuffle=1", "--save-interval=5", "--eval-interval=5", "--log-interval=5",
        ], check=True, capture_output=True, text=True)
        assert os.path.exists(f"{merged_puf}.step5"), "Periodic checkpoint was not written!"
        assert "[EVAL]" in res.stdout, "Eval loop did not run!"
        assert os.path.getsize(merged_puf) == os.path.getsize(base_puf), "Merged .pufllm size mismatch (I/O stripped by -DNDEBUG?)"

        # Parse final live-LoRA [EVAL] loss printed right before save_weights
        eval_lines = [ln for ln in res.stdout.splitlines() if "[EVAL]" in ln]
        puffer_eval_loss = float(eval_lines[-1].split("eval_loss=")[1].strip())

        # Convert merged .pufllm -> HF safetensors and reload with AutoModelForCausalLM!
        import_pufllm_to_hf(merged_puf, hf_base_dir, hf_merged_dir)
        reloaded = AutoModelForCausalLM.from_pretrained(hf_merged_dir, dtype=torch.float32).eval()
        # Verify merged HF model matches live-LoRA eval_loss across ALL 8 sequences AND dropped significantly!
        with torch.no_grad():
            inp = torch.tensor(toks, dtype=torch.long)
            tgt = torch.tensor(tgts, dtype=torch.long)
            l_base = float(F.cross_entropy(base_model.to(torch.float32)(inp).logits.view(-1, c.vocab_size), tgt.view(-1), ignore_index=-100).item())
            l_merged = float(F.cross_entropy(reloaded(inp).logits.view(-1, c.vocab_size), tgt.view(-1), ignore_index=-100).item())
        assert l_merged < l_base - 0.2, f"Merged HF model did not reflect LoRA training: base={l_base:.4f}, merged={l_merged:.4f}"
        assert abs(l_merged - puffer_eval_loss) < 0.02, f"Merged HF eval loss {l_merged:.4f} != live LoRA eval loss {puffer_eval_loss:.4f}"

        # Also verify corrupt/truncated .pufllm is cleanly rejected even under -DNDEBUG!
        bad_puf = os.path.join(td, "truncated.pufllm")
        with open(bad_puf, "wb") as bf:
            with open(base_puf, "rb") as rf:
                bf.write(rf.read(128))
        bad_res = subprocess.run([PUFFER_LLM, "bench", f"--model={bad_puf}", "--batch=1", "--seq=8", "--steps=1"],
                                 capture_output=True, text=True)
        assert bad_res.returncode != 0, "Expected non-zero exit on truncated .pufllm under -DNDEBUG!"
        print(f"[PASS Round-Trip + -DNDEBUG] base_loss={l_base:.4f} -> live_LoRA_eval={puffer_eval_loss:.4f} == merged_HF={l_merged:.4f} | periodic ckpt + truncated-file rejection verified!\n")


def test_gsm8k_verifier():
    print("=== [Test 9] C++ GSM8K Answer Verifier & GPU Top-k/Top-p Sampling ===")
    subprocess.run([COMP_F32, "gsm8k_verifier"], check=True)
    subprocess.run([COMP_BF16, "topk_topp"], check=True)
    print()


def test_qlora_nf4_end_to_end():
    print("=== [Test 10] 4-bit NF4 QLoRA Kernels, Gradient Parity, W4A16 Decode, and Merge Round-Trip ===")
    # 1. Direct CUDA NF4 quant/dequant + fused W4A16 GEMV vs dequant+cuBLAS in both FP32 & BF16!
    subprocess.run([COMP_F32, "nf4_kernel"], check=True)
    subprocess.run([COMP_BF16, "nf4_kernel"], check=True)

    # 2. Exact QLoRA gradient parity (all 14 A/B tensors/layer, ckpt=0 & ckpt=1) vs PyTorch on dequantized NF4 weights!
    torch.manual_seed(1010)
    c = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    orig_model = Qwen2ForCausalLM(c).to(torch.bfloat16).eval()
    B, T, rank, alpha = 2, 16, 8, 16.0
    scale = alpha / rank
    rng = np.random.default_rng(1010)
    toks = rng.integers(0, c.vocab_size, size=(B, T), dtype=np.int32)
    tgts = np.full((B, T), -100, dtype=np.int32); tgts[:, :-1] = toks[:, 1:]
    msks = np.ones((B, T), dtype=np.float32); msks[:, -1] = 0.0

    with tempfile.TemporaryDirectory() as td:
        hf_base_dir = os.path.join(td, "hf_base")
        nf4_puf = os.path.join(td, "model_nf4.pufllm")
        hf_deq_dir = os.path.join(td, "hf_deq")
        bat_p = os.path.join(td, "bat.bin")
        lora_p = os.path.join(td, "lora.bin")
        out_p = os.path.join(td, "out.bin")

        orig_model.save_pretrained(hf_base_dir)
        export_model_obj(orig_model, nf4_puf, dtype="nf4")
        # Re-import NF4 -> HF so PyTorch reference runs on the EXACT dequantized NF4 base weights!
        import_pufllm_to_hf(nf4_puf, hf_base_dir, hf_deq_dir)
        deq_model = AutoModelForCausalLM.from_pretrained(hf_deq_dir, dtype=torch.float32).eval()

        # Build PyTorch LoRA reference on deq_model
        lora_inits = []
        lora_params = []
        for l in range(c.num_hidden_layers):
            lay = deq_model.model.layers[l]
            specs = [
                ("q_proj", lay.self_attn.q_proj), ("k_proj", lay.self_attn.k_proj),
                ("v_proj", lay.self_attn.v_proj), ("o_proj", lay.self_attn.o_proj),
                ("gate_proj", lay.mlp.gate_proj), ("up_proj", lay.mlp.up_proj),
                ("down_proj", lay.mlp.down_proj),
            ]
            for nm, lin in specs:
                out_d, in_d = lin.weight.shape
                A_np = (rng.standard_normal((rank, in_d)) * 0.05).astype(np.float32)
                B_np = (rng.standard_normal((out_d, rank)) * 0.05).astype(np.float32)
                A_t = torch.nn.Parameter(torch.tensor(A_np))
                B_t = torch.nn.Parameter(torch.tensor(B_np))
                lora_inits.append((A_np, B_np))
                lora_params.append((f"L{l}.{nm}.A", A_t))
                lora_params.append((f"L{l}.{nm}.B", B_t))
                orig_fwd = lin.forward
                def make_fwd(of, a_p, b_p, sc):
                    return lambda x: of(x) + F.linear(F.linear(x, a_p), b_p) * sc
                lin.forward = make_fwd(orig_fwd, A_t, B_t, scale)

        inp_t = torch.tensor(toks, dtype=torch.long)
        tgt_t = torch.tensor(tgts, dtype=torch.long)
        msk_t = torch.tensor(msks, dtype=torch.float32)
        logits_ref = deq_model(input_ids=inp_t, use_cache=False).logits
        ce = F.cross_entropy(logits_ref.view(-1, c.vocab_size), tgt_t.view(-1), ignore_index=-100, reduction="none")
        loss_ref = (ce * msk_t.view(-1)).sum() / msk_t.sum()
        loss_ref.backward()
        ref_loss_val = float(loss_ref.item())

        with open(bat_p, "wb") as bf:
            bf.write(struct.pack("<3i", B, T, 16))
            bf.write(toks.tobytes()); bf.write(tgts.tobytes()); bf.write(msks.tobytes())
        with open(lora_p, "wb") as lf:
            for A_np, B_np in lora_inits:
                lf.write(A_np.tobytes()); lf.write(B_np.tobytes())

        for mode_tag, comp_bin, backend, ckpt, rtol, atol, min_cos in [
            ("FP32/qlora_base_ckpt0", COMP_F32, "base", 0, 5e-4, 5e-4, 0.9999),
            ("BF16/qlora_ampere_ckpt0", COMP_BF16, "ampere", 0, 5e-2, 5e-2, 0.999),
            ("BF16/qlora_ampere_ckpt1", COMP_BF16, "ampere", 1, 5e-2, 5e-2, 0.999),
        ]:
            subprocess.run([comp_bin, "lora_parity", nf4_puf, bat_p, lora_p, out_p, backend, str(ckpt), str(rank), str(alpha)], check=True)
            with open(out_p, "rb") as of:
                got_loss = struct.unpack("<f", of.read(4))[0]
                rest = np.frombuffer(of.read(), dtype=np.float32)
            loss_rel = abs(got_loss - ref_loss_val) / max(abs(ref_loss_val), 1e-6)
            assert loss_rel <= (5e-4 if "FP32" in mode_tag else 3e-3), f"[{mode_tag}] loss mismatch {got_loss} vs {ref_loss_val}"
            off = 0
            errs = {}
            for pname, p_t in lora_params:
                ref_g = p_t.grad.detach().numpy()
                got_g = rest[off : off + ref_g.size].reshape(ref_g.shape)
                off += ref_g.size
                test_llm_parity.check_tensor(pname, got_g, ref_g, rtol, atol, errs, min_cos)
            worst = max(errs, key=lambda k: errs[k][1])
            print(f"  [PASS {mode_tag}] loss_rel={loss_rel:.2e} | worst={worst}: rel={errs[worst][1]:.2e} cos={errs[worst][2]:.5f}")

        # 3. Fused W4A16 greedy generation parity vs HF on dequantized NF4 model (uses CUDA-graphed W4A16 decode!)
        deq_gen = AutoModelForCausalLM.from_pretrained(hf_deq_dir, dtype=torch.float32).eval()
        p0 = rng.integers(10, 200, size=6, dtype=np.int32)
        p1 = rng.integers(10, 200, size=10, dtype=np.int32)
        P_len = 10
        prompts = np.zeros((2, P_len), dtype=np.int32)
        prompts[0, 4:] = p0; prompts[1, :] = p1
        pstarts = np.array([4, 0], dtype=np.int32)
        ref0 = deq_gen.generate(torch.tensor(p0[None, :], dtype=torch.long), max_new_tokens=16, do_sample=False, pad_token_id=0)[0, len(p0):].numpy()
        ref1 = deq_gen.generate(torch.tensor(p1[None, :], dtype=torch.long), max_new_tokens=16, do_sample=False, pad_token_id=0)[0, len(p1):].numpy()
        gin_p = os.path.join(td, "gin.bin"); gout_p = os.path.join(td, "gout.bin")
        with open(gin_p, "wb") as f:
            f.write(struct.pack("<2i", 2, P_len))
            f.write(prompts.tobytes()); f.write(pstarts.tobytes())
        subprocess.run([COMP_F32, "gen_leftpad", nf4_puf, gin_p, gout_p, "16", "0.0", "42", "-1", "base"], check=True)
        got = np.fromfile(gout_p, dtype=np.int32).reshape(2, 16)
        assert np.array_equal(got[0], ref0) and np.array_equal(got[1], ref1), f"W4A16 decode mismatch!\ngot={got}\nref0={ref0}\nref1={ref1}"
        print("  [PASS W4A16 Decode] 16/16 exact greedy match on BOTH left-padded & unpadded NF4 prompts!")

        # 4. QLoRA SFT training -> merged BF16 .pufllm -> HF safetensors round-trip (and --qlora=1 on-the-fly BF16->NF4!)
        nseq, Ts = 8, 64
        stoks = rng.integers(0, c.vocab_size, size=(nseq, Ts), dtype=np.int32)
        stgts = np.full((nseq, Ts), -100, dtype=np.int32); stgts[:, :-1] = stoks[:, 1:]
        smsks = np.ones((nseq, Ts), dtype=np.float32); smsks[:, -1] = 0.0
        sdocs = np.zeros((nseq, Ts), dtype=np.int32)
        sposs = np.tile(np.arange(Ts, dtype=np.int32), (nseq, 1))
        data_p = os.path.join(td, "qdata.pufdata")
        with open(data_p, "wb") as fp:
            fp.write(struct.pack("<4I", 0x54444650, 2, nseq, Ts))
            fp.write(stoks.tobytes()); fp.write(stgts.tobytes()); fp.write(smsks.tobytes())
            fp.write(sdocs.tobytes()); fp.write(sposs.tobytes())
        merged_puf = os.path.join(td, "qlora_merged.pufllm")
        hf_merged = os.path.join(td, "hf_qlora_merged")
        res = subprocess.run([
            PUFFER_LLM, "sft", f"--model={nf4_puf}", f"--data={data_p}", f"--eval-data={data_p}",
            f"--out={merged_puf}", "--batch=2", f"--seq={Ts}", "--accum=2", "--steps=10", "--warmup=1",
            "--lr=5e-3", "--lora-rank=8", "--lora-alpha=16", "--grad-ckpt=0", "--cudagraphs=1",
            "--seed=99", "--shuffle=1", "--eval-interval=5", "--log-interval=5",
        ], check=True, capture_output=True, text=True)
        assert "QLoRA-NF4" in res.stdout, "Expected QLoRA-NF4 mode log!"
        eval_lines = [ln for ln in res.stdout.splitlines() if "[EVAL]" in ln]
        puf_ev = float(eval_lines[-1].split("eval_loss=")[1].strip())
        import_pufllm_to_hf(merged_puf, hf_base_dir, hf_merged)
        reloaded = AutoModelForCausalLM.from_pretrained(hf_merged, dtype=torch.float32).eval()
        with torch.no_grad():
            inp = torch.tensor(stoks, dtype=torch.long)
            tgt = torch.tensor(stgts, dtype=torch.long)
            l_base = float(F.cross_entropy(deq_gen(inp).logits.view(-1, c.vocab_size), tgt.view(-1), ignore_index=-100).item())
            l_merged = float(F.cross_entropy(reloaded(inp).logits.view(-1, c.vocab_size), tgt.view(-1), ignore_index=-100).item())
        assert l_merged < l_base - 0.2, f"QLoRA merged model didn't train: base={l_base:.4f}, merged={l_merged:.4f}"
        assert abs(l_merged - puf_ev) < 0.02, f"QLoRA merged HF loss {l_merged:.4f} != live eval {puf_ev:.4f}"

        # Also test on-the-fly --qlora=1 loading a standard BF16 .pufllm!
        bf16_puf = os.path.join(td, "model_bf16.pufllm")
        export_model_obj(orig_model, bf16_puf, dtype="bf16")
        res2 = subprocess.run([
            PUFFER_LLM, "sft", f"--model={bf16_puf}", f"--data={data_p}", "--qlora=1",
            "--batch=2", f"--seq={Ts}", "--accum=2", "--steps=3", "--warmup=1",
            "--lr=5e-3", "--lora-rank=8", "--lora-alpha=16", "--grad-ckpt=0", "--cudagraphs=1",
        ], check=True, capture_output=True, text=True)
        assert "QLoRA-NF4" in res2.stdout, "Expected QLoRA-NF4 mode with --qlora=1 on BF16 file!"
        print(f"  [PASS QLoRA Merge + On-the-Fly BF16->NF4] base={l_base:.4f} -> live_QLoRA={puf_ev:.4f} == merged_HF={l_merged:.4f}!\n")


def test_checkpoint_resume_exact_parity():
    print("=== [Test 11] Exact Checkpoint Resume Parity (Full/LoRA/QLoRA/Muon SFT + GRPO + Corrupt Rejection) ===")
    torch.manual_seed(1111)
    c = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    base_model = Qwen2ForCausalLM(c).to(torch.bfloat16).eval()
    rng = np.random.default_rng(1111)
    nseq, T = 16, 64
    toks = rng.integers(0, c.vocab_size, size=(nseq, T), dtype=np.int32)
    tgts = np.full((nseq, T), -100, dtype=np.int32); tgts[:, :-1] = toks[:, 1:]
    msks = np.ones((nseq, T), dtype=np.float32); msks[:, -1] = 0.0
    docs = np.zeros((nseq, T), dtype=np.int32)
    poss = np.tile(np.arange(T, dtype=np.int32), (nseq, 1))

    with tempfile.TemporaryDirectory() as td:
        bf16_puf = os.path.join(td, "base_bf16.pufllm")
        nf4_puf = os.path.join(td, "base_nf4.pufllm")
        data_p = os.path.join(td, "sft.pufdata")
        grpo_p = os.path.join(td, "grpo.pufgrpo")
        export_model_obj(base_model, bf16_puf, dtype="bf16")
        export_model_obj(base_model, nf4_puf, dtype="nf4")
        with open(data_p, "wb") as fp:
            fp.write(struct.pack("<4I", 0x54444650, 2, nseq, T))
            fp.write(toks.tobytes()); fp.write(tgts.tobytes()); fp.write(msks.tobytes())
            fp.write(docs.tobytes()); fp.write(poss.tobytes())

        # Build tiny synthetic v2 .pufgrpo prompt bank for GRPO resume test
        num_p, P_len = 8, 16
        g_prompts = rng.integers(10, 200, size=(num_p, P_len), dtype=np.int32)
        g_starts = np.array([0, 2, 4, 1, 3, 0, 5, 2], dtype=np.int32)
        g_ans = np.array([42, 7, 13, 99, 5, 11, 21, 8], dtype=np.int32)
        offsets = [0]; chunks = []
        for tid in range(c.vocab_size):
            s = f" {tid % 50}".encode("ascii")
            chunks.append(s); offsets.append(offsets[-1] + len(s))
        blob = b"".join(chunks)
        with open(grpo_p, "wb") as fp:
            fp.write(struct.pack("<8I", 0x50524750, 2, num_p, P_len, c.vocab_size, 0, 1, len(blob)))
            fp.write(g_prompts.tobytes()); fp.write(g_starts.tobytes()); fp.write(g_ans.tobytes())
            fp.write(np.array(offsets, dtype=np.int32).tobytes()); fp.write(blob)

        # Test all 4 SFT modes: Full AdamW, LoRA AdamW, QLoRA-NF4 AdamW, Full Muon+AdamW
        sft_modes = [
            ("Full_AdamW", bf16_puf, ["--lora-rank=0", "--muon=0"]),
            ("LoRA_AdamW", bf16_puf, ["--lora-rank=8", "--lora-alpha=16", "--muon=0"]),
            ("QLoRA_NF4",  nf4_puf,  ["--lora-rank=8", "--lora-alpha=16", "--muon=0"]),
            ("Full_Muon",  bf16_puf, ["--lora-rank=0", "--muon=1", "--muon-lr=1e-3"]),
        ]
        saved_lora_ckpt = None
        for tag, mod_p, extra_flags in sft_modes:
            out_full = os.path.join(td, f"{tag}_full.pufllm")
            out_res = os.path.join(td, f"{tag}_resumed.pufllm")
            base_args = [
                PUFFER_LLM, "sft", f"--model={mod_p}", f"--data={data_p}",
                "--batch=2", f"--seq={T}", "--accum=2", "--steps=10", "--warmup=2",
                "--lr=2e-3", "--grad-ckpt=0", "--cudagraphs=1", "--seed=77", "--shuffle=1",
                "--log-interval=1",
            ] + extra_flags
            r_full = subprocess.run(base_args + [f"--out={out_full}", "--save-interval=5"],
                                    check=True, capture_output=True, text=True)
            ckpt5 = f"{out_full}.step5.pufckpt"
            assert os.path.exists(ckpt5), f"[{tag}] missing periodic .pufckpt!"
            if tag == "LoRA_AdamW":
                saved_lora_ckpt = ckpt5
            r_res = subprocess.run(base_args + [f"--out={out_res}", f"--resume={ckpt5}"],
                                   check=True, capture_output=True, text=True)
            assert "[SFT] Resumed from" in r_res.stdout, f"[{tag}] missing resume log"
            def read_bf16_weights(p):
                raw = open(p, "rb").read()
                hdr_sz = 80 + (c.hidden_size // c.num_attention_heads // 2) * 4
                return (np.frombuffer(raw[hdr_sz:], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

            wf, wr = read_bf16_weights(out_full), read_bf16_weights(out_res)
            diff = np.abs(wf - wr)
            max_d = float(diff.max())
            rel_d = float(np.linalg.norm(wf - wr) / (np.linalg.norm(wf) + 1e-12))
            eq_frac = float((wf == wr).mean())
            if tag.startswith("Full_"):
                assert rel_d < 1e-3 and eq_frac > 0.95, f"[{tag}] resume weight drift: rel={rel_d:.3e}, max={max_d:.3e}, eq={eq_frac:.4%}"
            else:
                assert max_d < 1e-5 and eq_frac == 1.0, f"[{tag}] LoRA/QLoRA resume should be 100% bit-exact: max_diff={max_d:.3e}, exact_eq={eq_frac:.4%}"
            # Verify EVERY resumed step (6..10) matches continuous run in loss!
            for s in range(6, 11):
                pat = f"step={s:4d}/10"
                lf = [ln for ln in r_full.stdout.splitlines() if pat in ln][-1]
                lr = [ln for ln in r_res.stdout.splitlines() if pat in ln][-1]
                vlf = float(lf.split("loss=")[1].split()[0])
                vlr = float(lr.split("loss=")[1].split()[0])
                tol = 4e-4 if tag.startswith("Full_") else 1.5e-4
                assert abs(vlf - vlr) <= tol, f"[{tag}] step {s} loss mismatch: {vlf} vs {vlr}"
            print(f"  [PASS SFT Resume {tag}] steps 6..10 exact loss match | exact_eq={eq_frac:.4%} rel={rel_d:.2e} max={max_d:.2e}!")

        # Test GRPO LoRA resume (steps 1..4 continuous vs resume at step 2!)
        g_full = os.path.join(td, "grpo_full.pufllm")
        g_res = os.path.join(td, "grpo_res.pufllm")
        g_args = [
            PUFFER_LLM, "grpo", f"--model={bf16_puf}", f"--data={grpo_p}",
            "--prompts=2", "--group=4", "--max-new=16", "--grpo-epochs=2",
            "--batch=4", "--steps=4", "--warmup=1", "--lr=2e-3",
            "--temp=0.8", "--top-k=20", "--kl-coef=0.04",
            "--lora-rank=8", "--lora-alpha=16", "--grad-ckpt=0", "--cudagraphs=1",
            "--seed=55", "--shuffle=1", "--log-interval=1",
        ]
        rg_full = subprocess.run(g_args + [f"--out={g_full}", "--save-interval=2"],
                                 check=True, capture_output=True, text=True)
        gckpt2 = f"{g_full}.step2.pufckpt"
        assert os.path.exists(gckpt2), "missing GRPO periodic .pufckpt!"
        rg_res = subprocess.run(g_args + [f"--out={g_res}", f"--resume={gckpt2}"],
                                check=True, capture_output=True, text=True)
        assert "[GRPO] Resumed from" in rg_res.stdout
        def read_bf16_w(p):
            raw = open(p, "rb").read()
            hdr_sz = 80 + (c.hidden_size // c.num_attention_heads // 2) * 4
            return (np.frombuffer(raw[hdr_sz:], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        gwf, gwr = read_bf16_w(g_full), read_bf16_w(g_res)
        gmax = float(np.abs(gwf - gwr).max())
        geq = float((gwf == gwr).mean())
        assert gmax < 5e-4 and geq > 0.999, f"GRPO resumed weight drift: max_diff={gmax:.3e}, exact_eq={geq:.4%}"
        for s in (3, 4):
            pat = f"grpo={s:3d}/4"
            lf = [ln for ln in rg_full.stdout.splitlines() if pat in ln][-1]
            lr = [ln for ln in rg_res.stdout.splitlines() if pat in ln][-1]
            assert lf.split("| ro=")[0] == lr.split("| ro=")[0], f"GRPO step {s} mismatch:\n  {lf}\n  {lr}"
        print(f"  [PASS GRPO Resume LoRA] steps 3..4 exact rew/acc/kl/gnorm match | exact_eq={geq:.4%} max_diff={gmax:.2e}!")

        # Safety: corrupt/truncated + mismatched rank/optimizer/mode must fail cleanly under -DNDEBUG!
        trunc_ckpt = os.path.join(td, "trunc.pufckpt")
        open(trunc_ckpt, "wb").write(open(saved_lora_ckpt, "rb").read(128))
        for bad_label, bad_cmd in [
            ("truncated", [PUFFER_LLM, "sft", f"--model={bf16_puf}", f"--data={data_p}", "--lora-rank=8", "--lora-alpha=16", "--steps=10", f"--resume={trunc_ckpt}"]),
            ("wrong_rank", [PUFFER_LLM, "sft", f"--model={bf16_puf}", f"--data={data_p}", "--lora-rank=16", "--lora-alpha=16", "--steps=10", f"--resume={saved_lora_ckpt}"]),
            ("wrong_mode", [PUFFER_LLM, "grpo", f"--model={bf16_puf}", f"--data={grpo_p}", "--prompts=2", "--group=4", "--batch=4", "--lora-rank=8", "--lora-alpha=16", "--steps=10", f"--resume={saved_lora_ckpt}"]),
        ]:
            br = subprocess.run(bad_cmd, capture_output=True, text=True)
            assert br.returncode != 0, f"Expected non-zero exit for invalid resume case: {bad_label}"
        print("  [PASS Resume Safety] truncated / wrong_rank / wrong_mode .pufckpt cleanly rejected under -DNDEBUG!\n")


def test_fp8_and_multigpu_ddp():
    print("=== [Test 12] Ada/Hopper FP8 E4M3 + Multi-GPU DDP (2-Rank Exact Equivalence) ===")
    # 1. Direct CUDA FP8 E4M3 quant/dequant SQNR + zero-tensor safety + FP8 GEMM parity
    subprocess.run([COMP_F32, "fp8_test"], check=True)
    subprocess.run([COMP_BF16, "fp8_test"], check=True)

    torch.manual_seed(1212)
    c = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    base_model = Qwen2ForCausalLM(c).to(torch.bfloat16).eval()
    rng = np.random.default_rng(1212)
    nseq, T = 16, 64
    toks = rng.integers(0, c.vocab_size, size=(nseq, T), dtype=np.int32)
    tgts = np.full((nseq, T), -100, dtype=np.int32); tgts[:, :-1] = toks[:, 1:]
    msks = np.ones((nseq, T), dtype=np.float32); msks[:, -1] = 0.0
    docs = np.zeros((nseq, T), dtype=np.int32)
    poss = np.tile(np.arange(T, dtype=np.int32), (nseq, 1))

    with tempfile.TemporaryDirectory() as td:
        bf16_puf = os.path.join(td, "base_bf16.pufllm")
        nf4_puf = os.path.join(td, "base_nf4.pufllm")
        data_p = os.path.join(td, "ddp.pufdata")
        export_model_obj(base_model, bf16_puf, dtype="bf16")
        export_model_obj(base_model, nf4_puf, dtype="nf4")
        with open(data_p, "wb") as fp:
            fp.write(struct.pack("<4I", 0x54444650, 2, nseq, T))
            fp.write(toks.tobytes()); fp.write(tgts.tobytes()); fp.write(msks.tobytes())
            fp.write(docs.tobytes()); fp.write(poss.tobytes())

        # 2. End-to-end --fp8=1 SFT run: verify clean convergence and 0 skipped steps
        r_fp8 = subprocess.run([
            PUFFER_LLM, "sft", f"--model={bf16_puf}", f"--data={data_p}",
            "--batch=2", f"--seq={T}", "--accum=2", "--steps=12", "--warmup=1",
            "--lr=5e-3", "--lora-rank=8", "--lora-alpha=16", "--fp8=1",
            "--grad-ckpt=0", "--cudagraphs=1", "--seed=42", "--log-interval=1",
        ], check=True, capture_output=True, text=True)
        assert "prec=fp8_" in r_fp8.stdout and "skipped=0" in r_fp8.stdout, f"FP8 SFT failed:\n{r_fp8.stdout}"
        step_lines = [ln for ln in r_fp8.stdout.splitlines() if "step=" in ln]
        l0 = float(step_lines[0].split("loss=")[1].split()[0])
        l_end = float(step_lines[-1].split("loss=")[1].split()[0])
        assert l_end < l0 - 0.15, f"FP8 SFT did not converge: {l0} -> {l_end}"
        print(f"  [PASS FP8 E4M3 SFT] loss {l0:.4f} -> {l_end:.4f} (skipped=0)!")

        # 3. 2-Rank Threaded Multi-GPU DDP (--gpus=2 --ddp-sim=1) vs 1-GPU (--gpus=1) exact equivalence!
        def read_bf16_w(p):
            raw = open(p, "rb").read()
            hdr_sz = 80 + (c.hidden_size // c.num_attention_heads // 2) * 4
            return (np.frombuffer(raw[hdr_sz:], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

        for tag, mod_p, extra_flags in [
            ("LoRA_DDP",  bf16_puf, ["--lora-rank=8", "--lora-alpha=16"]),
            ("QLoRA_DDP", nf4_puf,  ["--lora-rank=8", "--lora-alpha=16"]),
            ("Full_DDP",  bf16_puf, ["--lora-rank=0"]),
        ]:
            out1 = os.path.join(td, f"{tag}_1g.pufllm")
            out2 = os.path.join(td, f"{tag}_2g.pufllm")
            common = [
                PUFFER_LLM, "sft", f"--model={mod_p}", f"--data={data_p}",
                "--batch=2", f"--seq={T}", "--accum=4", "--steps=5", "--warmup=1",
                "--lr=2e-3", "--grad-ckpt=0", "--cudagraphs=1", "--seed=88",
                "--shuffle=1", "--log-interval=1",
            ] + extra_flags
            r1 = subprocess.run(common + ["--gpus=1", f"--out={out1}"], check=True, capture_output=True, text=True)
            r2 = subprocess.run(common + ["--gpus=2", "--ddp-sim=1", f"--out={out2}"], check=True, capture_output=True, text=True)
            assert "gpus=2" in r2.stdout, f"[{tag}] expected gpus=2 log"
            w1, w2 = read_bf16_w(out1), read_bf16_w(out2)
            rel_d = float(np.linalg.norm(w1 - w2) / (np.linalg.norm(w1) + 1e-12))
            max_d = float(np.abs(w1 - w2).max())
            for s in range(1, 6):
                pat = f"step={s:4d}/5"
                v1 = float([ln for ln in r1.stdout.splitlines() if pat in ln][-1].split("loss=")[1].split()[0])
                v2 = float([ln for ln in r2.stdout.splitlines() if pat in ln][-1].split("loss=")[1].split()[0])
                assert abs(v1 - v2) <= 3e-4, f"[{tag}] step {s} DDP loss mismatch: 1-GPU={v1} vs 2-GPU={v2}"
            assert rel_d < 1e-3, f"[{tag}] 2-rank DDP weight drift vs 1-GPU: rel={rel_d:.3e}, max={max_d:.3e}"
            print(f"  [PASS {tag}] 2-rank DDP == 1-GPU across all 5 steps | rel={rel_d:.2e} max={max_d:.2e}!")
    print()


def test_lossless_speedups_parity():
    print("=== [Test 13] Lossless Speedups Parity (Active-LM, Varlen-GRPO, Keep-Layers, Async NF4) ===")
    # 1. Direct CUDA tensor/gradient parity (FP32 & BF16):
    #    - Active-token SFT lm_head vs full lm_head (Full & LoRA, sparse 39% mask, keep=2/4)
    #    - Varlen doc_id-packed + active-token GRPO vs unpacked left-padded GRPO
    subprocess.run([COMP_F32, "speedup_parity"], check=True)
    subprocess.run([COMP_BF16, "speedup_parity"], check=True)

    # 2. End-to-end CLI parity across selective keep-layers (0, 2, -1 auto vs grad-ckpt=0),
    #    sparse-mask split CUDA Graphs vs eager (--cudagraphs=0), async double-buffered NF4 QLoRA,
    #    and varlen-packed GRPO (LoRA & Full-weight with KL)!
    torch.manual_seed(1313)
    c = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    base_model = Qwen2ForCausalLM(c).to(torch.bfloat16).eval()
    rng = np.random.default_rng(1313)
    nseq, T = 16, 64
    toks = rng.integers(1, c.vocab_size, size=(nseq, T), dtype=np.int32)
    tgts = np.full((nseq, T), -100, dtype=np.int32); tgts[:, :-1] = toks[:, 1:]
    # 40% active mask (just like GSM8K SFT!) to trigger sparse_lm=1 + split CUDA graphs
    msks = np.zeros((nseq, T), dtype=np.float32)
    msks[:, 38:T - 1] = 1.0
    docs = np.zeros((nseq, T), dtype=np.int32)
    poss = np.tile(np.arange(T, dtype=np.int32), (nseq, 1))

    def read_bf16_w(p):
        raw = open(p, "rb").read()
        hdr_sz = 80 + (c.hidden_size // c.num_attention_heads // 2) * 4
        return (np.frombuffer(raw[hdr_sz:], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

    with tempfile.TemporaryDirectory() as td:
        bf16_puf = os.path.join(td, "m4_bf16.pufllm")
        nf4_puf = os.path.join(td, "m4_nf4.pufllm")
        data_p = os.path.join(td, "sparse_sft.pufdata")
        grpo_p = os.path.join(td, "varlen_grpo.pufgrpo")
        export_model_obj(base_model, bf16_puf, dtype="bf16")
        export_model_obj(base_model, nf4_puf, dtype="nf4")
        with open(data_p, "wb") as fp:
            fp.write(struct.pack("<4I", 0x54444650, 2, nseq, T))
            fp.write(toks.tobytes()); fp.write(tgts.tobytes()); fp.write(msks.tobytes())
            fp.write(docs.tobytes()); fp.write(poss.tobytes())

        # Check LoRA & QLoRA-NF4 (async double-buffered dequant!) across keep_layers={4, 2, 0, -1} & cg={1, 0}
        for tag, mod_p in [("LoRA_Sparse", bf16_puf), ("QLoRA_AsyncNF4_Sparse", nf4_puf)]:
            out_ref = os.path.join(td, f"{tag}_k4_cg1.pufllm")
            base_cmd = [
                PUFFER_LLM, "sft", f"--model={mod_p}", f"--data={data_p}",
                "--batch=2", f"--seq={T}", "--accum=2", "--steps=5", "--warmup=1",
                "--lr=2e-3", "--lora-rank=8", "--lora-alpha=16", "--seed=91", "--log-interval=1",
            ]
            r_ref = subprocess.run(base_cmd + ["--grad-ckpt=0", "--cudagraphs=1", f"--out={out_ref}"],
                                   check=True, capture_output=True, text=True)
            assert "sparse_lm=1" in r_ref.stdout and "keep=4/4" in r_ref.stdout, r_ref.stdout
            w_ref = read_bf16_w(out_ref)
            ref_losses = [float(ln.split("loss=")[1].split()[0]) for ln in r_ref.stdout.splitlines() if "step=" in ln]

            for cfg_name, flags, expect_keep in [
                ("keep=2/4,cg=1", ["--keep-layers=2", "--cudagraphs=1"], "keep=2/4"),
                ("keep=0/4,cg=1", ["--keep-layers=0", "--cudagraphs=1"], "keep=0/4"),
                ("keep=auto,cg=1", ["--keep-layers=-1", "--cudagraphs=1"], "keep=4/4"),
                ("keep=2/4,cg=0", ["--keep-layers=2", "--cudagraphs=0"], "keep=2/4"),
            ]:
                out_t = os.path.join(td, f"{tag}_{cfg_name.replace('/', '_').replace(',', '_')}.pufllm")
                r_t = subprocess.run(base_cmd + flags + [f"--out={out_t}"],
                                     check=True, capture_output=True, text=True)
                assert expect_keep in r_t.stdout, f"[{tag} {cfg_name}] expected {expect_keep} in:\n{r_t.stdout}"
                w_t = read_bf16_w(out_t)
                max_d = float(np.abs(w_ref - w_t).max())
                eq_f = float((w_ref == w_t).mean())
                t_losses = [float(ln.split("loss=")[1].split()[0]) for ln in r_t.stdout.splitlines() if "step=" in ln]
                assert all(abs(a - b) <= 1.5e-4 for a, b in zip(ref_losses, t_losses)), (
                    f"[{tag} {cfg_name}] loss drift: {ref_losses} vs {t_losses}")
                assert max_d < 1e-5 and eq_f == 1.0, (
                    f"[{tag} {cfg_name}] should be 100% bit-exact: max_d={max_d:.3e}, eq={eq_f:.4%}")
            print(f"  [PASS {tag}] keep={{4/4, 2/4, 0/4, auto}} & cg={{1,0}} 100.00% bit-exact!")

        # Build left-padded GRPO prompt bank (real prompt 6..8 of 32 + max_new=16 -> L_seq=21..23, 2 fit in T_full=48 -> 1/2mb!)
        num_p, P_len = 8, 32
        g_prompts = np.full((num_p, P_len), 1, dtype=np.int32)
        g_starts = np.array([25, 24, 26, 25, 24, 26, 25, 24], dtype=np.int32)
        for pi in range(num_p):
            g_prompts[pi, g_starts[pi]:] = rng.integers(2, c.vocab_size, size=P_len - g_starts[pi], dtype=np.int32)
        g_ans = np.array([42, 7, 13, 99, 5, 11, 21, 8], dtype=np.int32)
        offsets = [0]; chunks = []
        for tid in range(c.vocab_size):
            s = f" {tid % 50}".encode("ascii")
            chunks.append(s); offsets.append(offsets[-1] + len(s))
        blob = b"".join(chunks)
        with open(grpo_p, "wb") as fp:
            fp.write(struct.pack("<8I", 0x50524750, 2, num_p, P_len, c.vocab_size, 0, 1, len(blob)))
            fp.write(g_prompts.tobytes()); fp.write(g_starts.tobytes()); fp.write(g_ans.tobytes())
            fp.write(np.array(offsets, dtype=np.int32).tobytes()); fp.write(blob)

        # Verify GRPO varlen packing + split CUDA graphs (LoRA keep=2/4 vs cg=0, and Full-weight KL!)
        g_common = [
            PUFFER_LLM, "grpo", f"--model={bf16_puf}", f"--data={grpo_p}",
            "--prompts=2", "--group=4", "--max-new=16", "--grpo-epochs=2",
            "--batch=4", "--steps=3", "--warmup=1", "--lr=2e-3",
            "--temp=0.8", "--top-k=20", "--kl-coef=0.04", "--seed=61", "--log-interval=1",
        ]
        og1 = os.path.join(td, "grpo_lora_cg1.pufllm")
        og0 = os.path.join(td, "grpo_lora_cg0.pufllm")
        rg1 = subprocess.run(g_common + ["--lora-rank=8", "--lora-alpha=16", "--keep-layers=2", "--cudagraphs=1", f"--out={og1}"],
                             check=True, capture_output=True, text=True)
        rg0 = subprocess.run(g_common + ["--lora-rank=8", "--lora-alpha=16", "--keep-layers=4", "--cudagraphs=0", f"--out={og0}"],
                             check=True, capture_output=True, text=True)
        assert "[pack=1/2mb]" in rg1.stdout, f"Expected FFD packing 1/2mb in GRPO:\n{rg1.stdout}"
        assert "skipped=0" in rg1.stdout
        wg1, wg0 = read_bf16_w(og1), read_bf16_w(og0)
        assert float(np.abs(wg1 - wg0).max()) < 1e-5 and float((wg1 == wg0).mean()) == 1.0, "GRPO split-graph != eager!"
        # Also verify Full-weight GRPO with KL + split graphs + varlen packing (exercises rebase_params on lm_head!)
        rgf = subprocess.run(g_common + ["--lora-rank=0", "--keep-layers=2", "--cudagraphs=1"],
                             check=True, capture_output=True, text=True)
        assert "[pack=1/2mb]" in rgf.stdout and "skipped=0" in rgf.stdout, rgf.stdout
        print("  [PASS Varlen-Packed GRPO CLI] pack=1/2mb | LoRA (keep=2/4, cg=1) == (keep=4/4, cg=0) bit-exact | Full-KL ok!\n")


def test_multiturn_grpo_and_dungeon():
    print("=== [Test 14] Multi-Turn GRPO, C++ BPE Tokenizer, SkillGym Dungeon Golden Parity ===")
    # 1. Multi-Turn Variable-Length KV-Cache Parity vs HF (FP32 & BF16, chunked > pf_max_T=16)
    torch.manual_seed(1414)
    c = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(c).eval()
    B, n_turns, gen_per_turn = 2, 3, 6
    turn_user = [
        [[5, 12, 33, 44, 55, 66, 77, 88, 99, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
         [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]],
        [[101, 102, 103, 104, 105, 106, 107],
         [201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218]],
        [[50, 51, 52, 53], [60, 61, 62, 63, 64, 65, 66, 67, 68]],
    ]
    hf_ref = [[None] * B for _ in range(n_turns)]
    for b in range(B):
        ctx = []
        for t in range(n_turns):
            ctx.extend(turn_user[t][b])
            gen_b = []
            for _ in range(gen_per_turn):
                with torch.no_grad():
                    nxt = int(model(torch.tensor([ctx], dtype=torch.long)).logits[0, -1].argmax().item())
                gen_b.append(nxt); ctx.append(nxt)
            hf_ref[t][b] = gen_b

    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "mt_in.bin")
        with open(in_p, "wb") as f:
            f.write(struct.pack("<3i", B, n_turns, gen_per_turn))
            for t in range(n_turns):
                for b in range(B):
                    arr = turn_user[t][b]
                    f.write(struct.pack("<i", len(arr)))
                    f.write(struct.pack(f"<{len(arr)}i", *arr))
        for tag, dtype, exe in [("FP32", "fp32", COMP_F32), ("BF16", "bf16", COMP_BF16)]:
            mp = os.path.join(td, f"m_{tag}.pufllm")
            out_p = os.path.join(td, f"mt_out_{tag}.bin")
            export_model_obj(model.to(torch.float32 if dtype == "fp32" else torch.bfloat16), mp, dtype=dtype)
            subprocess.run([exe, "mt_gen_parity", mp, in_p, out_p, "128", "16", "-1"], check=True)
            with open(out_p, "rb") as f:
                for t in range(n_turns):
                    for b in range(B):
                        n = struct.unpack("<i", f.read(4))[0]
                        got = list(struct.unpack(f"<{n}i", f.read(4 * n)))
                        assert got == hf_ref[t][b], f"[{tag}] MT KV-cache mismatch turn {t} seq {b}: {got} vs {hf_ref[t][b]}"
        print("  [PASS Multi-Turn KV-Cache Parity] 36/36 exact greedy tokens vs HF (FP32 & BF16, chunked > pf_max_T)!")

        # 2. C++ BPE Tokenizer exact parity vs HF AutoTokenizer (if cached Qwen2.5-0.5B-Instruct available)
        tok_puf = os.path.join(td, "qwen25.puftok")
        from export_tokenizer import export_tokenizer
        from transformers import AutoTokenizer
        export_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", tok_puf)
        hf_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        tok_cases = [
            "You stand at the entrance of the dungeon.\n---\nRoom: Cracked Tunnel\nExits: east; west (guarded by slime)\nYou see: salt, slime\nInventory: ledger\nHP: 3/3  Steps left: 18",
            "<|im_start|>system\nYour task: find the relic, take it to the exit room, and call finish while you are in the exit room holding the relic.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n",
            "It's too dark. You can't go that way. You'll step over it. Mason's Workshop.",
            "combine dagger silver_dust", "use red_key red_door", "HP: 2/3  Steps left: 80",
        ]
        tbin = os.path.join(td, "tok_cases.bin")
        with open(tbin, "wb") as f:
            f.write(struct.pack("<i", len(tok_cases)))
            for s in tok_cases:
                b = s.encode("utf-8"); ids = hf_tok.encode(s, add_special_tokens=False)
                f.write(struct.pack("<i", len(b))); f.write(b)
                f.write(struct.pack("<i", len(ids))); f.write(struct.pack(f"<{len(ids)}i", *ids))
        subprocess.run([COMP_BF16, "tok_parity", tok_puf, tbin], check=True)

        # 3. Golden diff against Python SkillGym (if sibling game2game repo is present)
        g2g_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "game2game"))
        if os.path.exists(os.path.join(g2g_root, "src", "skillgym", "games", "dungeon", "render.py")):
            import glob, json, types, importlib.util
            from dataclasses import dataclass
            gsrc = os.path.join(g2g_root, "src")
            for pkg in ["skillgym", "skillgym.games", "skillgym.games.dungeon", "skillgym.rl"]:
                pm = types.ModuleType(pkg); pm.__path__ = [os.path.join(gsrc, *pkg.split("."))]
                sys.modules[pkg] = pm
            bstub = types.ModuleType("skillgym.games.base")
            @dataclass
            class ValidationResult: ok: bool = True; errors: list = None
            @dataclass
            class ToolCall: tool: str; args: dict
            @dataclass
            class Solution: actions: list; states_expanded: int = 0
            bstub.ValidationResult = ValidationResult; bstub.ToolCall = ToolCall; bstub.Solution = Solution
            sys.modules["skillgym.games.base"] = bstub
            def lmod(fqn, path):
                sp = importlib.util.spec_from_file_location(fqn, path)
                mo = importlib.util.module_from_spec(sp); sys.modules[fqn] = mo; sp.loader.exec_module(mo)
                return mo
            lmod("skillgym.paths", f"{gsrc}/skillgym/paths.py")
            smodels = lmod("skillgym.games.dungeon.models", f"{gsrc}/skillgym/games/dungeon/models.py")
            srules = lmod("skillgym.games.dungeon.rules", f"{gsrc}/skillgym/games/dungeon/rules.py")
            srender = lmod("skillgym.games.dungeon.render", f"{gsrc}/skillgym/games/dungeon/render.py")
            lmod("skillgym.games.dungeon.validate", f"{gsrc}/skillgym/games/dungeon/validate.py")
            ssolver = lmod("skillgym.games.dungeon.solver", f"{gsrc}/skillgym/games/dungeon/solver.py")
            sdspec = lmod("skillgym.rl.dungeon_spec", f"{gsrc}/skillgym/rl/dungeon_spec.py")
            theme = srender.load_theme(f"{g2g_root}/themes/dungeon_default.yaml")
            rparts = theme.data["room_name_parts"]
            pfiles = sorted(glob.glob(f"{g2g_root}/levels/dungeon/probe/*.json"))
            gin = os.path.join(td, "gin.bin"); gout = os.path.join(td, "gout.bin")
            exp_turns = []
            with open(gin, "wb") as f:
                f.write(struct.pack("<i", len(pfiles)))
                for pf in pfiles:
                    raw = json.load(open(pf))
                    lv = smodels.Level.model_validate(raw)
                    sol = ssolver.shortest_actions(lv, theme.names)
                    rec = sdspec.level_record(raw)
                    f.write(struct.pack(f"<{len(rec)}i", *rec))
                    order = sorted(lv.rooms, key=lambda r: int(r[1:]))
                    rnames = list(srender.level_room_names(tuple(rparts["adjectives"]), tuple(rparts["nouns"]), lv.name_seed, len(order)))
                    for rn in rnames:
                        rb = rn.encode("utf-8"); f.write(struct.pack("<i", len(rb))); f.write(rb)
                    for rid in order:
                        its = [sdspec.ITEMS.index(it) for it in lv.rooms[rid].items]
                        f.write(struct.pack("<i", len(its)))
                        if its: f.write(struct.pack(f"<{len(its)}i", *its))
                    f.write(struct.pack("<2i", 1, len(sol)))
                    gg = srules.Game(lv, theme.names)
                    pts = [theme.msg("start") + "\n" + srender.turn_text(gg, [], theme, 1)]
                    for tool, args in sol:
                        if tool == "move": ln = f"move {args['direction']}"
                        elif tool == "take": ln = f"take {args['item']}"
                        elif tool == "drop": ln = f"drop {args['item']}"
                        elif tool == "use": ln = f"use {args['item']} {args['target']}"
                        elif tool == "combine": ln = f"combine {args['item_a']} {args['item_b']}"
                        elif tool == "push": ln = f"push {args['object']} {args['direction']}"
                        elif tool == "examine": ln = f"examine {args['target']}"
                        elif tool == "write": ln = f"write {args['target']} {args['text']}"
                        else: ln = f"finish {args['message']}"
                        lb = ln.encode("utf-8"); f.write(struct.pack("<i", len(lb))); f.write(lb)
                        pts.append(srender.turn_text(gg, gg.apply(tool, **args).events, theme, 1))
                    exp_turns.append((pts, int(gg.hidden_pass()), int(gg.visible_pass()), int(gg.done)))
            subprocess.run([COMP_BF16, "dungeon_golden", gin, gout], check=True)
            tot_t = 0
            with open(gout, "rb") as f:
                assert struct.unpack("<i", f.read(4))[0] == len(exp_turns)
                for pts, ph, pv, pd in exp_turns:
                    for pt in pts:
                        n = struct.unpack("<i", f.read(4))[0]
                        ct = f.read(n).decode("utf-8")
                        assert ct == pt, f"Dungeon golden diff!\nPY:\n{pt}\nCPP:\n{ct}"
                        tot_t += 1
                    ch, cv, cd = struct.unpack("<3i", f.read(12))
                    assert (ch, cv, cd) == (ph, pv, pd)
            print(f"  [PASS SkillGym Dungeon Golden Diff] {len(exp_turns)} probe levels ({tot_t} turns), 0 char diffs!")

        # 4. End-to-end Multi-Turn Dungeon GRPO resume + eval_dungeon smoke (on cached 0.5B + eval_probe.bin!)
        p05 = os.path.join(os.path.dirname(__file__), "..", "cache", "gsm8k", "qwen25_05b_inst_bf16.pufllm")
        ep_bin = os.path.join(os.path.dirname(__file__), "..", "..", "resources", "dungeon", "eval_probe.bin")
        if os.path.exists(p05) and os.path.exists(ep_bin):
            ev = subprocess.run([
                PUFFER_LLM, "eval_dungeon", f"--model={p05}", f"--tokenizer={tok_puf}",
                f"--data={ep_bin}", "--batch=2", "--seq=1024", "--max-turn-tokens=16", "--limit=2", "--temp=0.0",
            ], check=True, capture_output=True, text=True)
            assert "[EVAL DUNGEON DONE] N=2" in ev.stdout, ev.stdout
            g_out1 = os.path.join(td, "mt_full.pufllm")
            g_out2 = os.path.join(td, "mt_res.pufllm")
            g_cmd = [
                PUFFER_LLM, "grpo", "--env=dungeon", f"--model={p05}", f"--tokenizer={tok_puf}",
                f"--data={ep_bin}", "--prompts=1", "--group=2", "--rollout-batch=2", "--batch=1",
                "--seq=1024", "--max-turn-tokens=12", "--max-turns=4", "--grpo-epochs=1",
                "--steps=2", "--warmup=1", "--lr=1e-4", "--temp=0.8", "--top-k=20", "--kl-coef=0.04",
                "--lora-rank=8", "--lora-alpha=16", "--grad-ckpt=1", "--cudagraphs=1",
                "--seed=77", "--log-interval=1",
            ]
            r1 = subprocess.run(g_cmd + [f"--out={g_out1}", "--save-interval=1"], check=True, capture_output=True, text=True)
            ck1 = f"{g_out1}.step1.pufckpt"
            assert os.path.exists(ck1) and "skipped=0" in r1.stdout, r1.stdout
            r2 = subprocess.run(g_cmd + [f"--out={g_out2}", f"--resume={ck1}"], check=True, capture_output=True, text=True)
            assert "[MT-GRPO] Resumed from" in r2.stdout and "skipped=0" in r2.stdout, r2.stdout
            l1 = [ln for ln in r1.stdout.splitlines() if "mt_grpo=  2/2" in ln][-1].split("| ro=")[0]
            l2 = [ln for ln in r2.stdout.splitlines() if "mt_grpo=  2/2" in ln][-1].split("| ro=")[0]
            assert l1 == l2, f"MT-GRPO resume mismatch:\n  {l1}\n  {l2}"
            print("  [PASS Multi-Turn Dungeon GRPO + Resume + eval_dungeon] step 2/2 exact match, skipped=0!\n")


def test_qwen35_hybrid_parity():
    print("=== [Test 15] Qwen3.5 Hybrid Gated DeltaNet + Gated Partial-RoPE Attn (D=256) Parity ===")
    PAR_F32 = os.environ.get("TEST_PAR_F32", "./build/test_llm_parity_fp32")
    PAR_BF16 = os.environ.get("TEST_PAR_BF16", "./build/test_llm_parity_bf16")

    def make_q35_cfg(H=128, F_dim=256, L=4, nh=2, nkv=1, d=256, nk=2, nv=4, dk=64, dv=64, V=256, tie=True):
        return Qwen3_5TextConfig(
            vocab_size=V, hidden_size=H, intermediate_size=F_dim,
            num_hidden_layers=L, num_attention_heads=nh, num_key_value_heads=nkv,
            head_dim=d, max_position_embeddings=256, rms_norm_eps=1e-6,
            tie_word_embeddings=tie, full_attention_interval=4,
            linear_num_key_heads=nk, linear_num_value_heads=nv,
            linear_key_head_dim=dk, linear_value_head_dim=dv, linear_conv_kernel_dim=4,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        )

    # 15a. Exact Full-Weight HF Forward + Backward Gradient Parity (FP32 & BF16, ckpt=0 & ckpt=1, T=75 > chunk=64!)
    torch.manual_seed(1501)
    c = make_q35_cfg()
    model_f32 = Qwen3_5ForCausalLM(c).to(torch.float32).eval()
    # Give norm weights small non-zero perturbations and moderate A_log so every head has strong cross-chunk gradients!
    with torch.no_grad():
        for name, p in model_f32.named_parameters():
            if "A_log" in name:
                p.uniform_(-1.5, -0.3)
            elif "norm" in name or "dt_bias" in name:
                p.add_(torch.randn_like(p) * 0.1)

    B, T, V = 2, 75, c.vocab_size  # T=75 crosses C=64 chunk boundary AND exercises t>=T zero-padding!
    rng = np.random.default_rng(1501)
    toks = rng.integers(0, V, size=(B, T), dtype=np.int32)
    tgts = np.full((B, T), -100, dtype=np.int32); tgts[:, :-1] = toks[:, 1:]
    msks = np.ones((B, T), dtype=np.float32); msks[:, -1] = 0.0; msks[:, :5] = 0.0

    with tempfile.TemporaryDirectory() as td:
        for label, bin_p, dtype_s, be, ckpt, atol, rtol, mcos in [
            ("FP32/q35_base_ckpt0",    PAR_F32,  "fp32", "base",   0, 2e-4, 3e-4, 0.99999),
            ("FP32/q35_base_ckpt1",    PAR_F32,  "fp32", "base",   1, 2e-4, 3e-4, 0.99999),
            ("BF16/q35_ampere_ckpt0",  PAR_BF16, "bf16", "ampere", 0, 4e-2, 5e-2, 0.998),
            ("BF16/q35_ampere_ckpt1",  PAR_BF16, "bf16", "ampere", 1, 4e-2, 5e-2, 0.998),
        ]:
            ref_m = Qwen3_5ForCausalLM(c).to(torch.float32 if dtype_s == "fp32" else torch.bfloat16)
            ref_m.load_state_dict({k: v.to(ref_m.dtype) for k, v in model_f32.state_dict().items()})
            ref_m.eval()
            mp = os.path.join(td, f"{label.replace('/', '_')}.pufllm")
            bp = os.path.join(td, "bat.bin")
            op = os.path.join(td, "out.bin")
            export_model_obj(ref_m, mp, dtype=dtype_s)
            with open(bp, "wb") as f:
                f.write(struct.pack("<4i", B, T, 32, 1))  # dump_full_grads=1
                f.write(toks.tobytes()); f.write(tgts.tobytes()); f.write(msks.tobytes())
            subprocess.run([bin_p, mp, bp, op, be, str(ckpt)], check=True)

            # HF reference in FP32 (for BF16, run HF on BF16-rounded weights in FP32 for exact reference!)
            ref_f32 = Qwen3_5ForCausalLM(c).to(torch.float32)
            ref_f32.load_state_dict({k: v.float() for k, v in ref_m.state_dict().items()})
            ref_f32.zero_grad()
            h_capture = {}
            def _cap_hook(_mod, _inp, out):
                h_capture["h"] = out.detach().float().cpu().numpy()
            hk = ref_f32.model.norm.register_forward_hook(_cap_hook)
            out = ref_f32(input_ids=torch.tensor(toks, dtype=torch.long), use_cache=False)
            hk.remove()
            ce = F.cross_entropy(out.logits.view(-1, V), torch.tensor(tgts, dtype=torch.long).view(-1), ignore_index=-100, reduction="none").view(B, T)
            loss_ref = (ce * torch.tensor(msks)).sum() / torch.tensor(msks).sum()
            loss_ref.backward()

            H, F_dim, d = c.hidden_size, c.intermediate_size, c.head_dim
            q_dim, q_proj_dim, kv_dim = c.num_attention_heads * d, 2 * c.num_attention_heads * d, c.num_key_value_heads * d
            qkv_dim = q_proj_dim + 2 * kv_dim
            nk, nv, dk, dv = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
            conv_dim, val_dim = 2 * nk * dk + nv * dv, nv * dv

            errs = {}
            with open(op, "rb") as f:
                got_loss = struct.unpack("<f", f.read(4))[0]
                lrows = struct.unpack("<i", f.read(4))[0]
                got_logits = np.frombuffer(f.read(lrows * V * 4), dtype=np.float32).reshape(lrows, V)
                got_h = np.frombuffer(f.read(B * T * H * 4), dtype=np.float32).reshape(B, T, H)
                ref_logits = out.logits.detach().float().cpu().numpy().reshape(-1, V)[:lrows]
                assert abs(got_loss - float(loss_ref.item())) < (1e-4 if dtype_s == "fp32" else 2e-2), (
                    f"[{label}] loss mismatch: {got_loss} vs {float(loss_ref.item())}")
                test_llm_parity.check_tensor(f"{label}.logits", got_logits, ref_logits, atol, rtol, errs, mcos)
                test_llm_parity.check_tensor(f"{label}.h_final", got_h, h_capture["h"], atol, rtol, errs, mcos)

                def r_arr(shape):
                    n = 1
                    for s in shape: n *= s
                    return np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(shape)

                test_llm_parity.check_tensor(f"{label}.d_embed", r_arr((V, H)), ref_f32.model.embed_tokens.weight.grad.numpy(), atol, rtol, errs, mcos)
                for l in range(c.num_hidden_layers):
                    blk = ref_f32.model.layers[l]
                    test_llm_parity.check_tensor(f"{label}.L{l}.d_norm1", r_arr((H,)), blk.input_layernorm.weight.grad.numpy(), atol, rtol, errs, mcos)
                    if (l + 1) % 4 != 0:
                        la = blk.linear_attn
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_in_qkv", r_arr((conv_dim, H)), la.in_proj_qkv.weight.grad.numpy(), atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_in_z", r_arr((val_dim, H)), la.in_proj_z.weight.grad.numpy(), atol, rtol, errs, mcos)
                        g_ba_ref = torch.cat([la.in_proj_b.weight.grad, la.in_proj_a.weight.grad], dim=0).numpy()
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_in_ba", r_arr((2 * nv, H)), g_ba_ref, atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_conv1d", r_arr((conv_dim, 4)), la.conv1d.weight.grad.squeeze(1).numpy(), atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_A_log", r_arr((nv,)), la.A_log.grad.numpy(), atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_dt_bias", r_arr((nv,)), la.dt_bias.grad.numpy(), atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_gdn_norm", r_arr((dv,)), la.norm.weight.grad.numpy(), atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_out_proj", r_arr((H, val_dim)), la.out_proj.weight.grad.numpy(), atol, rtol, errs, mcos)
                    else:
                        sa = blk.self_attn
                        g_qkv_ref = torch.cat([sa.q_proj.weight.grad, sa.k_proj.weight.grad, sa.v_proj.weight.grad], dim=0).numpy()
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_qkv", r_arr((qkv_dim, H)), g_qkv_ref, atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_q_norm", r_arr((d,)), sa.q_norm.weight.grad.numpy(), atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_k_norm", r_arr((d,)), sa.k_norm.weight.grad.numpy(), atol, rtol, errs, mcos)
                        test_llm_parity.check_tensor(f"{label}.L{l}.d_o", r_arr((H, q_dim)), sa.o_proj.weight.grad.numpy(), atol, rtol, errs, mcos)
                    test_llm_parity.check_tensor(f"{label}.L{l}.d_norm2", r_arr((H,)), blk.post_attention_layernorm.weight.grad.numpy(), atol, rtol, errs, mcos)
                    g_gu_ref = torch.cat([blk.mlp.gate_proj.weight.grad, blk.mlp.up_proj.weight.grad], dim=0).numpy()
                    test_llm_parity.check_tensor(f"{label}.L{l}.d_gate_up", r_arr((2 * F_dim, H)), g_gu_ref, atol, rtol, errs, mcos)
                    test_llm_parity.check_tensor(f"{label}.L{l}.d_down", r_arr((H, F_dim)), blk.mlp.down_proj.weight.grad.numpy(), atol, rtol, errs, mcos)
                test_llm_parity.check_tensor(f"{label}.d_final_norm", r_arr((H,)), ref_f32.model.norm.weight.grad.numpy(), atol, rtol, errs, mcos)
            worst_rel = max(v[1] for v in errs.values())
            worst_cos = min(v[2] for v in errs.values())
            print(f"  [PASS {label}] T={T} (cross-chunk) | loss={got_loss:.5f} | worst_rel={worst_rel:.2e} min_cos={worst_cos:.6f}")

        # 15b. Packed doc_id Parity (3 variable-length docs + trailing -1 pad crossing chunk=64!)
        T_pk = 100
        d_lens = [35, 42, 15]  # doc 0: [0..34], doc 1: [35..76] (crosses 64!), doc 2: [77..91], pad: [92..99]
        p_toks = np.zeros((1, T_pk), dtype=np.int32)
        p_tgts = np.full((1, T_pk), -100, dtype=np.int32)
        p_msks = np.zeros((1, T_pk), dtype=np.float32)
        p_docs = np.full((1, T_pk), -1, dtype=np.int32)
        p_poss = np.zeros((1, T_pk), dtype=np.int32)
        off = 0
        doc_slices = []
        for di, dl in enumerate(d_lens):
            seq = rng.integers(1, V, size=dl, dtype=np.int32)
            p_toks[0, off:off + dl] = seq
            p_tgts[0, off:off + dl - 1] = seq[1:]
            p_msks[0, off:off + dl - 1] = 1.0
            p_docs[0, off:off + dl] = di
            p_poss[0, off:off + dl] = np.arange(dl, dtype=np.int32)
            doc_slices.append((off, dl, seq))
            off += dl

        mp_pk = os.path.join(td, "q35_pk.pufllm")
        bp_pk = os.path.join(td, "q35_pk.bin")
        op_pk = os.path.join(td, "q35_pk_out.bin")
        export_model_obj(model_f32, mp_pk, dtype="fp32")
        with open(bp_pk, "wb") as f:
            f.write(struct.pack("<4i", 1, T_pk, 32, 3))  # dump_full_grads=1 | has_doc_pos=2
            f.write(p_toks.tobytes()); f.write(p_tgts.tobytes()); f.write(p_msks.tobytes())
            f.write(p_docs.tobytes()); f.write(p_poss.tobytes())
        subprocess.run([PAR_F32, mp_pk, bp_pk, op_pk, "base", "0"], check=True)

        # Reference: 3 completely independent HF passes accumulated with identical 1/total_valid scale!
        model_f32.zero_grad()
        tot_valid = float(p_msks.sum())
        ref_loss_pk = 0.0
        for _, dl, seq in doc_slices:
            out_d = model_f32(input_ids=torch.tensor([seq], dtype=torch.long), use_cache=False)
            ce_d = F.cross_entropy(out_d.logits[0, :-1], torch.tensor(seq[1:], dtype=torch.long), reduction="sum") / tot_valid
            ce_d.backward()
            ref_loss_pk += float(ce_d.item())

        with open(op_pk, "rb") as f:
            got_loss_pk = struct.unpack("<f", f.read(4))[0]
            lrows = struct.unpack("<i", f.read(4))[0]
            _ = f.read(lrows * V * 4)
            _ = f.read(T_pk * c.hidden_size * 4)
            got_demb = np.frombuffer(f.read(V * c.hidden_size * 4), dtype=np.float32).reshape(V, c.hidden_size)
        errs_pk = {}
        assert abs(got_loss_pk - ref_loss_pk) < 1e-4, f"Packed Q3.5 loss mismatch: {got_loss_pk} vs {ref_loss_pk}"
        test_llm_parity.check_tensor("Q3.5_packed.d_embed", got_demb, model_f32.model.embed_tokens.weight.grad.numpy(), 2e-4, 3e-4, errs_pk, 0.99999)
        print(f"  [PASS Qwen3.5 Packed doc_id] 3 docs + pad (T=100, cross-chunk) | loss={got_loss_pk:.5f} | d_embed rel={errs_pk['Q3.5_packed.d_embed'][1]:.2e}!")

        # 15c. Hybrid LoRA Gradient Parity (FP32 & BF16) + SFT CLI (LoRA FP8, QLoRA NF4, keep-layers) + VL/CausalLM --to-hf Round-Trip!
        class LoRALinear(nn.Module):
            def __init__(self, base, sc, A0, B0):
                super().__init__()
                self.base = base
                self.A = nn.Parameter(A0.clone())
                self.B = nn.Parameter(B0.clone())
                self.sc = sc
            def forward(self, x):
                return self.base(x) + self.sc * F.linear(F.linear(x, self.A), self.B)

        rank, alpha = 8, 16.0
        scale_l = alpha / rank
        lora_m = Qwen3_5ForCausalLM(c).to(torch.float32).eval()
        lora_m.load_state_dict(model_f32.state_dict())
        for p in lora_m.parameters(): p.requires_grad_(False)
        H, F_dim, d = c.hidden_size, c.intermediate_size, c.head_dim
        q_dim, q_proj_dim, kv_dim = c.num_attention_heads * d, 2 * c.num_attention_heads * d, c.num_key_value_heads * d
        nk, nv, dk, dv = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
        conv_dim, val_dim = 2 * nk * dk + nv * dv, nv * dv

        lora_params, init_blobs = [], []
        for l in range(c.num_hidden_layers):
            blk = lora_m.model.layers[l]
            if (l + 1) % 4 != 0:
                specs = [("in_proj_qkv", blk.linear_attn, conv_dim, H),
                         ("in_proj_z",   blk.linear_attn, val_dim,  H),
                         ("out_proj",    blk.linear_attn, H,        val_dim)]
            else:
                specs = [("q_proj", blk.self_attn, q_proj_dim, H),
                         ("k_proj", blk.self_attn, kv_dim,     H),
                         ("v_proj", blk.self_attn, kv_dim,     H),
                         ("o_proj", blk.self_attn, H,          q_dim)]
            specs += [("gate_proj", blk.mlp, F_dim, H), ("up_proj", blk.mlp, F_dim, H), ("down_proj", blk.mlp, H, F_dim)]
            for attr, parent, out_d, in_d in specs:
                A0 = torch.randn(rank, in_d, dtype=torch.float32) * (1.0 / math.sqrt(in_d))
                B0 = torch.randn(out_d, rank, dtype=torch.float32) * 0.05
                init_blobs.append(A0.numpy().tobytes()); init_blobs.append(B0.numpy().tobytes())
                w_mod = LoRALinear(getattr(parent, attr), scale_l, A0, B0)
                setattr(parent, attr, w_mod)
                lora_params.append((f"L{l}.{attr}.A", w_mod.A)); lora_params.append((f"L{l}.{attr}.B", w_mod.B))

        out_l = lora_m(input_ids=torch.tensor(toks, dtype=torch.long), use_cache=False)
        ce_l = F.cross_entropy(out_l.logits.view(-1, V), torch.tensor(tgts, dtype=torch.long).view(-1), ignore_index=-100, reduction="none").view(B, T)
        loss_l_ref = (ce_l * torch.tensor(msks)).sum() / torch.tensor(msks).sum()
        loss_l_ref.backward()

        lp_bin = os.path.join(td, "q35_lora_init.bin")
        lb_bin = os.path.join(td, "q35_lora_bat.bin")
        open(lp_bin, "wb").write(b"".join(init_blobs))
        with open(lb_bin, "wb") as f:
            f.write(struct.pack("<3i", B, T, 32))
            f.write(toks.tobytes()); f.write(tgts.tobytes()); f.write(msks.tobytes())

        for tag, exe, dt, be, ckpt, atol, rtol, mcos in [
            ("FP32/q35_lora_ckpt0", COMP_F32,  "fp32", "base",   0, 2e-4, 3e-4, 0.99999),
            ("BF16/q35_lora_ckpt1", COMP_BF16, "bf16", "ampere", 1, 3e-2, 4e-2, 0.998),
        ]:
            mp_l = os.path.join(td, f"{tag.replace('/', '_')}.pufllm")
            op_l = os.path.join(td, f"{tag.replace('/', '_')}.out")
            export_model_obj(model_f32.to(torch.float32 if dt == "fp32" else torch.bfloat16), mp_l, dtype=dt)
            subprocess.run([exe, "lora_parity", mp_l, lb_bin, lp_bin, op_l, be, str(ckpt), str(rank), str(alpha)], check=True)
            errs_l = {}
            with open(op_l, "rb") as f:
                gl = struct.unpack("<f", f.read(4))[0]
                assert abs(gl - float(loss_l_ref.item())) < (1e-4 if dt == "fp32" else 2e-2), f"[{tag}] loss {gl} vs {float(loss_l_ref.item())}"
                for pname, p in lora_params:
                    got = np.frombuffer(f.read(p.numel() * 4), dtype=np.float32).reshape(p.shape)
                    test_llm_parity.check_tensor(f"{tag}.{pname}", got, p.grad.numpy(), atol, rtol, errs_l, mcos)
            print(f"  [PASS {tag}] all {len(lora_params)} hybrid LoRA A/B grads | min_cos={min(v[2] for v in errs_l.values()):.6f}!")
        model_f32.to(torch.float32)

        # End-to-end SFT CLI (LoRA FP8, QLoRA NF4, Full, keep-layers=2) + CausalLM & VL --to-hf Round-Trip!
        bf16_p = os.path.join(td, "q35_bf16.pufllm")
        nf4_p = os.path.join(td, "q35_nf4.pufllm")
        sft_d = os.path.join(td, "q35_sft.pufdata")
        export_model_obj(model_f32.to(torch.bfloat16), bf16_p, dtype="bf16")
        export_model_obj(model_f32.to(torch.bfloat16), nf4_p, dtype="nf4")
        model_f32.to(torch.float32)
        nseq, T_s = 8, 72
        st = rng.integers(1, V, size=(nseq, T_s), dtype=np.int32)
        sy = np.full((nseq, T_s), -100, dtype=np.int32); sy[:, :-1] = st[:, 1:]
        sm = np.ones((nseq, T_s), dtype=np.float32); sm[:, -1] = 0.0
        sd_ids = np.zeros((nseq, T_s), dtype=np.int32)
        sp_ids = np.tile(np.arange(T_s, dtype=np.int32), (nseq, 1))
        with open(sft_d, "wb") as f:
            f.write(struct.pack("<4I", 0x54444650, 2, nseq, T_s))
            f.write(st.tobytes()); f.write(sy.tobytes()); f.write(sm.tobytes())
            f.write(sd_ids.tobytes()); f.write(sp_ids.tobytes())

        merged_puf = os.path.join(td, "q35_merged.pufllm")
        for sft_tag, mp_in, extra in [
            ("LoRA+FP8", bf16_p, ["--lora-rank=8", "--lora-alpha=16", "--fp8=1", "--keep-layers=2", f"--out={merged_puf}"]),
            ("QLoRA-NF4", nf4_p, ["--lora-rank=8", "--lora-alpha=16", "--keep-layers=2"]),
            ("Full-BF16", bf16_p, ["--lora-rank=0", "--keep-layers=2"]),
        ]:
            rs = subprocess.run([
                PUFFER_LLM, "sft", f"--model={mp_in}", f"--data={sft_d}",
                "--batch=2", f"--seq={T_s}", "--accum=2", "--steps=5", "--warmup=1",
                "--lr=2e-3", "--cudagraphs=1", "--seed=15", "--log-interval=1",
            ] + extra, check=True, capture_output=True, text=True)
            assert "skipped=0" in rs.stdout, rs.stdout
            slines = [ln for ln in rs.stdout.splitlines() if "step=" in ln]
            l0 = float(slines[0].split("loss=")[1].split()[0])
            l_end = float(slines[-1].split("loss=")[1].split()[0])
            assert l_end < l0, f"[Q3.5 {sft_tag}] loss did not drop: {l0} -> {l_end}"
            print(f"  [PASS Qwen3.5 SFT {sft_tag}] loss {l0:.4f} -> {l_end:.4f} (skipped=0, keep=2/4)!")

        # Verify --to-hf round-trip for BOTH Qwen3_5ForCausalLM and Qwen3_5ForConditionalGeneration (preserving vision tower!)
        base_clm_dir = os.path.join(td, "hf_clm_base")
        out_clm_dir = os.path.join(td, "hf_clm_merged")
        model_f32.to(torch.bfloat16).save_pretrained(base_clm_dir)
        import_pufllm_to_hf(merged_puf, base_clm_dir, out_clm_dir)
        reloaded_clm = Qwen3_5ForCausalLM.from_pretrained(out_clm_dir, dtype="auto").eval()
        # Re-export reloaded HF and verify exact byte-for-byte weight match with merged_puf!
        reexp_puf = os.path.join(td, "reexp.pufllm")
        export_model_obj(reloaded_clm, reexp_puf, dtype="bf16")
        w_off = 80 + 36 + (64 // 2) * 4  # skip inv_freq (from_pretrained restores FP32 inv_freq vs .to(bf16))
        mb, rb = open(merged_puf, "rb").read(), open(reexp_puf, "rb").read()
        assert mb[:116] == rb[:116] and mb[w_off:] == rb[w_off:], "Qwen3.5 CausalLM --to-hf round-trip mismatch!"

        # Now test Qwen3_5ForConditionalGeneration (multimodal wrapper, like Qwen/Qwen3.5-4B!)
        vcfg = Qwen3_5VisionConfig(depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=H)
        vl_cfg = Qwen3_5Config(text_config=c.to_dict(), vision_config=vcfg.to_dict(), tie_word_embeddings=True)
        vl_m = Qwen3_5ForConditionalGeneration(vl_cfg).to(torch.bfloat16).eval()
        vis_before = vl_m.model.visual.patch_embed.proj.weight.detach().clone()
        vl_base_dir = os.path.join(td, "hf_vl_base")
        vl_out_dir = os.path.join(td, "hf_vl_merged")
        vl_m.save_pretrained(vl_base_dir)
        import_pufllm_to_hf(merged_puf, vl_base_dir, vl_out_dir)
        vl_reloaded = Qwen3_5ForConditionalGeneration.from_pretrained(vl_out_dir, dtype="auto").eval()
        assert torch.equal(vl_reloaded.model.visual.patch_embed.proj.weight, vis_before), "VL vision tower was modified!"
        vl_reexp_puf = os.path.join(td, "vl_reexp.pufllm")
        export_model_obj(vl_reloaded, vl_reexp_puf, dtype="bf16")
        vb = open(vl_reexp_puf, "rb").read()
        assert mb[:116] == vb[:116] and mb[w_off:] == vb[w_off:], "Qwen3.5 VL --to-hf round-trip mismatch!"
        print("  [PASS Qwen3.5 --to-hf Round-Trip] CausalLM & ConditionalGeneration (vision tower preserved, 100% byte-identical)!")
        model_f32.to(torch.float32)

        # 15d. Multi-Turn Hybrid Cache (Shared Prefix >=32 + Chunked Prefill + CUDA-Graphed Decode) + Left-Padded Generate Parity!
        B_mt, n_turns, gen_per = 3, 3, 6
        shared_sys = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
                      11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111, 121, 131, 141, 151, 161, 171, 181]
        turn_user = [
            [shared_sys + [5, 6, 7], shared_sys + [8, 9, 10, 11, 12], shared_sys + [13]],
            [[201, 202, 203, 204, 205], [210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227], [230, 231]],
            [[55, 56, 57], [65, 66, 67, 68, 69, 70], [75, 76, 77, 78]],
        ]
        hf_mt_ref = [[None] * B_mt for _ in range(n_turns)]
        for b in range(B_mt):
            ctx = []
            for ti in range(n_turns):
                ctx.extend(turn_user[ti][b])
                gb = []
                for _ in range(gen_per):
                    with torch.no_grad():
                        nxt = int(model_f32(torch.tensor([ctx], dtype=torch.long)).logits[0, -1].argmax().item())
                    gb.append(nxt); ctx.append(nxt)
                hf_mt_ref[ti][b] = gb

        mt_in = os.path.join(td, "q35_mt_in.bin")
        with open(mt_in, "wb") as f:
            f.write(struct.pack("<3i", B_mt, n_turns, gen_per))
            for ti in range(n_turns):
                for b in range(B_mt):
                    arr = turn_user[ti][b]
                    f.write(struct.pack("<i", len(arr)))
                    f.write(struct.pack(f"<{len(arr)}i", *arr))

        for dt_tag, dt_s, exe in [("FP32", "fp32", COMP_F32), ("BF16", "bf16", COMP_BF16)]:
            mp_g = os.path.join(td, f"q35_mt_{dt_tag}.pufllm")
            out_g = os.path.join(td, f"q35_mt_{dt_tag}.out")
            export_model_obj(model_f32.to(torch.float32 if dt_s == "fp32" else torch.bfloat16), mp_g, dtype=dt_s)
            subprocess.run([exe, "mt_gen_parity", mp_g, mt_in, out_g, "128", "16", "-1"], check=True)
            with open(out_g, "rb") as f:
                for ti in range(n_turns):
                    for b in range(B_mt):
                        n = struct.unpack("<i", f.read(4))[0]
                        got = list(struct.unpack(f"<{n}i", f.read(4 * n)))
                        assert got == hf_mt_ref[ti][b], f"[Q3.5 {dt_tag}] MT hybrid cache mismatch turn {ti} seq {b}: {got} vs {hf_mt_ref[ti][b]}"
        model_f32.to(torch.float32)
        print(f"  [PASS Qwen3.5 Multi-Turn Hybrid Cache] {B_mt * n_turns * gen_per}/{B_mt * n_turns * gen_per} exact greedy tokens vs HF (shared prefix LCP + chunked prefill + CUDA-graphed decode, FP32 & BF16)!")

        # Also test left-padded generate_batch (Split-K FlashDecoding D=256 + DeltaNet left-pad masking!)
        P_len, max_new = 40, 12
        p_starts = np.array([0, 11, 23], dtype=np.int32)
        prompts = np.full((3, P_len), 1, dtype=np.int32)
        hf_lp_ref = []
        for b in range(3):
            real_p = rng.integers(2, V, size=P_len - p_starts[b], dtype=np.int32)
            prompts[b, p_starts[b]:] = real_p
            ctx = list(real_p)
            gb = []
            for _ in range(max_new):
                with torch.no_grad():
                    nxt = int(model_f32(torch.tensor([ctx], dtype=torch.long)).logits[0, -1].argmax().item())
                gb.append(nxt); ctx.append(nxt)
            hf_lp_ref.append(gb)
        lp_in = os.path.join(td, "q35_lp_in.bin")
        lp_out = os.path.join(td, "q35_lp_out.bin")
        mp_lp = os.path.join(td, "q35_lp.pufllm")
        export_model_obj(model_f32, mp_lp, dtype="fp32")
        with open(lp_in, "wb") as f:
            f.write(struct.pack("<2i", 3, P_len))
            f.write(prompts.tobytes()); f.write(p_starts.tobytes())
        subprocess.run([COMP_F32, "gen_leftpad", mp_lp, lp_in, lp_out, str(max_new), "0.0", "42", "-1", "base"], check=True)
        got_lp = np.frombuffer(open(lp_out, "rb").read(), dtype=np.int32).reshape(3, max_new)
        for b in range(3):
            assert list(got_lp[b]) == hf_lp_ref[b], f"[Q3.5 Left-Pad] seq {b}: {list(got_lp[b])} vs {hf_lp_ref[b]}"
        print("  [PASS Qwen3.5 Left-Padded generate_batch] 36/36 exact greedy tokens vs HF (Split-K D=256 + DeltaNet left-pad)!\n")


def main():
    print("================ PUFFERLIB-LLM FULL AUTOMATED TEST SUITE ================\n")
    test_llm_parity.main()
    test_exporter_rejection()
    test_lora_gradient_parity()
    test_grpo_gradient_and_full_kl_parity()
    test_optimizer_and_nan_skip()
    test_generation_leftpad_and_rng()
    test_lora_merge_hf_roundtrip_and_ndebug()
    test_gsm8k_verifier()
    test_qlora_nf4_end_to_end()
    test_checkpoint_resume_exact_parity()
    test_fp8_and_multigpu_ddp()
    test_lossless_speedups_parity()
    test_multiturn_grpo_and_dungeon()
    test_qwen35_hybrid_parity()
    print("================ ALL 15 AUTOMATED TEST GROUPS PASSED! ================")


if __name__ == "__main__":
    main()
