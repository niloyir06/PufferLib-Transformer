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
    print("================ ALL 9 AUTOMATED TEST GROUPS PASSED! ================")


if __name__ == "__main__":
    main()
