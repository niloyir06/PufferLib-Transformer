#!/usr/bin/env python3
"""
Apples-to-apples benchmarks of the fastest Python LLM libraries:
  - Unsloth (FastLanguageModel BF16 + Unsloth Triton LoRA + Unsloth for_inference)
  - Liger-Kernel (fused Triton RMSNorm + RoPE + SwiGLU + FusedLinearCrossEntropy) + optional torch.compile
on identical shards, batch sizes, seq lens, LoRA rank, and GRPO setups as PufferLib-LLM.
"""
import argparse
import re
import struct
import time
import numpy as np

# Must import unsloth BEFORE torch/transformers when mode uses unsloth!
import sys
if any("unsloth" in a for a in sys.argv):
    import unsloth
    from unsloth import FastLanguageModel

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PUFDATA_MAGIC = 0x54444650
PUFGRPO_MAGIC = 0x50524750


def load_shard(path):
    with open(path, "rb") as fp:
        magic, ver, nseq, slen = struct.unpack("<4I", fp.read(16))
        assert magic == PUFDATA_MAGIC and ver in (1, 2)
        total = nseq * slen
        toks = np.frombuffer(fp.read(total * 4), dtype=np.int32).reshape(nseq, slen).copy()
        tgts = np.frombuffer(fp.read(total * 4), dtype=np.int32).reshape(nseq, slen).copy()
        msks = np.frombuffer(fp.read(total * 4), dtype=np.float32).reshape(nseq, slen).copy()
    return toks, tgts, msks


def load_grpo_bank(path):
    with open(path, "rb") as fp:
        magic, ver = struct.unpack("<2I", fp.read(8))
        assert magic == PUFGRPO_MAGIC and ver in (1, 2)
        if ver == 1:
            nprompts, plen, V, eos, str_bytes = struct.unpack("<5I", fp.read(20))
            prompts = np.frombuffer(fp.read(nprompts * plen * 4), dtype=np.int32).reshape(nprompts, plen).copy()
            starts = np.zeros(nprompts, dtype=np.int32)
            answers = np.frombuffer(fp.read(nprompts * 4), dtype=np.int32).copy()
        else:
            nprompts, plen, V, eos, pad, str_bytes = struct.unpack("<6I", fp.read(24))
            prompts = np.frombuffer(fp.read(nprompts * plen * 4), dtype=np.int32).reshape(nprompts, plen).copy()
            starts = np.frombuffer(fp.read(nprompts * 4), dtype=np.int32).copy()
            answers = np.frombuffer(fp.read(nprompts * 4), dtype=np.int32).copy()
    return prompts, starts, answers, eos


def cosine_lr(step, warmup, total, base_lr, min_ratio=0.1):
    if warmup > 0 and step < warmup:
        return base_lr * ((step + 1) / float(warmup))
    if total <= warmup:
        return base_lr
    prog = min(1.0, (step - warmup) / float(total - warmup))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + np.cos(np.pi * prog)))


def apply_liger(hf_id):
    from liger_kernel.transformers import apply_liger_kernel_to_llama, apply_liger_kernel_to_qwen2
    if "qwen" in hf_id.lower():
        apply_liger_kernel_to_qwen2(rope=True, rms_norm=True, swiglu=True, fused_linear_cross_entropy=True)
    else:
        apply_liger_kernel_to_llama(rope=True, rms_norm=True, swiglu=True, fused_linear_cross_entropy=True)


def run_sft_liger(hf_id, data_path, B, T, accum, steps, lr, lora_rank, lora_alpha, grad_ckpt, do_compile):
    apply_liger(hf_id)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    toks, tgts, msks = load_shard(data_path)
    T = min(T, toks.shape[1])

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if lora_rank > 0:
        from peft import LoraConfig, get_peft_model
        pcfg = LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, pcfg)
        if grad_ckpt:
            model.enable_input_require_grads()
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if do_compile:
        model = torch.compile(model)

    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    # Note: Liger FusedLinearCrossEntropy triggers when `labels` is passed directly to model()!
    cursor = 0
    warmup = 4 if do_compile else 2
    t_meas, tok_meas = 0.0, 0
    first_loss, last_loss = 0.0, 0.0

    for step in range(steps):
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for a in range(accum):
            idxs = [(cursor + b) % toks.shape[0] for b in range(B)]
            cursor += B
            inp = torch.tensor(toks[idxs, :T], dtype=torch.long, device="cuda")
            # Build labels shifted right by 1? Note: HF shifts labels internally: labels[t] aligns with logits[t-1]!
            # Our shard has targets[t] = tokens[t+1], mask[t] for logits[t].
            # So for HF internal shift, labels[:, 1:] = where(mask[:, :-1]>0, targets[:, :-1], -100), labels[:, 0] = -100.
            lbl = np.full((B, T), -100, dtype=np.int64)
            t_slice = tgts[idxs, : T - 1]
            m_slice = msks[idxs, : T - 1]
            lbl[:, 1:] = np.where((t_slice >= 0) & (m_slice > 0), t_slice, -100)
            lbl_t = torch.tensor(lbl, dtype=torch.long, device="cuda")

            out = model(input_ids=inp, labels=lbl_t, use_cache=False)
            (out.loss / accum).backward()
            step_loss += float(out.loss.item()) / accum

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step == 0:
            first_loss = step_loss
        last_loss = step_loss
        if step >= warmup:
            t_meas += dt
            tok_meas += B * T * accum

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tps = tok_meas / max(t_meas, 1e-9)
    tag = "Liger+compile" if do_compile else "Liger"
    print(f"[{tag}] {hf_id} | mode={'LoRA(r='+str(lora_rank)+')' if lora_rank>0 else 'Full'} | ckpt={grad_ckpt} "
          f"| B={B} T={T} accum={accum} | trainable={n_train/1e6:.2f}M | loss: {first_loss:.4f}->{last_loss:.4f} "
          f"| steady_tok/s={tps:.0f} | peak_VRAM={peak_gb:.2f} GB")


def run_sft_unsloth(hf_id, data_path, B, T, accum, steps, lr, lora_rank, lora_alpha, grad_ckpt, warmup_lr=3):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    toks, tgts, msks = load_shard(data_path)
    T = min(T, toks.shape[1])

    model, _ = FastLanguageModel.from_pretrained(
        model_name=hf_id, max_seq_length=max(512, T), dtype=torch.bfloat16, load_in_4bit=False,
    )
    if lora_rank > 0:
        model = FastLanguageModel.get_peft_model(
            model, r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth" if grad_ckpt else False,
            random_state=73,
        )
    else:
        if grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    cursor = 0
    warmup_bench = 3
    t_meas, tok_meas = 0.0, 0
    first_loss, last_loss = 0.0, 0.0

    for step in range(steps):
        cur_lr = cosine_lr(step, warmup_lr, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Pre-stage all micro-batches & compute exact global valid-token denominator (like-for-like with PufferLib-LLM!)
        mb_inps, mb_lbls, mb_valids = [], [], []
        total_valid = 0
        for a in range(accum):
            idxs = [(cursor + b) % toks.shape[0] for b in range(B)]
            cursor += B
            lbl = np.full((B, T), -100, dtype=np.int64)
            t_slice = tgts[idxs, : T - 1]
            m_slice = msks[idxs, : T - 1]
            lbl[:, 1:] = np.where((t_slice >= 0) & (m_slice > 0), t_slice, -100)
            v_mb = int((lbl != -100).sum())
            total_valid += v_mb
            mb_inps.append(toks[idxs, :T])
            mb_lbls.append(lbl)
            mb_valids.append(v_mb)

        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for a in range(accum):
            inp = torch.tensor(mb_inps[a], dtype=torch.long, device="cuda")
            lbl_t = torch.tensor(mb_lbls[a], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, labels=lbl_t, use_cache=False)
            w = mb_valids[a] / max(total_valid, 1)
            (out.loss * w).backward()
            step_loss += float(out.loss.item()) * w

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step == 0:
            first_loss = step_loss
        last_loss = step_loss
        if step >= warmup_bench:
            t_meas += dt
            tok_meas += B * T * accum

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tps = tok_meas / max(t_meas, 1e-9)
    print(f"[Unsloth] {hf_id} | mode={'LoRA(r='+str(lora_rank)+')' if lora_rank>0 else 'Full'} | ckpt={grad_ckpt} "
          f"| B={B} T={T} accum={accum} | trainable={n_train/1e6:.2f}M | loss: {first_loss:.4f}->{last_loss:.4f} "
          f"| steady_tok/s={tps:.0f} | peak_VRAM={peak_gb:.2f} GB")


def run_gen_unsloth(hf_id):
    prompt = "The three most important principles of fast GPU programming are:"
    model, tok = FastLanguageModel.from_pretrained(
        model_name=hf_id, max_seq_length=512, dtype=torch.bfloat16, load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    ids = tok.encode(prompt, add_special_tokens=False)
    for B in [1, 8, 32]:
        inp = torch.tensor([ids] * B, dtype=torch.long, device="cuda")
        with torch.no_grad():
            model.generate(inp, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.generate(inp, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        print(f"[Unsloth Gen] {hf_id} | B={B:2d} | decode_tok/s={(B*64)/dt:6.0f}")


def run_grpo_unsloth(hf_id, data_path, n_prompts, G, max_new, grpo_epochs, B_tr, steps, lr, lora_rank, lora_alpha, temp, kl_coef):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    prompts, starts, answers, eos = load_grpo_bank(data_path)
    P_len = prompts.shape[1]
    B_ro = n_prompts * G
    inv_T = 1.0 / temp

    model, tok = FastLanguageModel.from_pretrained(
        model_name=hf_id, max_seq_length=512, dtype=torch.bfloat16, load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=73,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    p_cur = 0
    tot_ro, tot_tr = 0.0, 0.0
    t_start = time.perf_counter()
    first_rew, last_rew = 0.0, 0.0

    for step in range(steps):
        ts0 = time.perf_counter()
        batch_p, batch_ans = [], []
        for _ in range(n_prompts):
            pidx = p_cur % len(prompts)
            p_cur += 1
            for _ in range(G):
                batch_p.append(prompts[pidx])
                batch_ans.append(int(answers[pidx]))
        inp = torch.tensor(np.array(batch_p), dtype=torch.long, device="cuda")

        FastLanguageModel.for_inference(model)
        with torch.no_grad():
            seq = model.generate(
                inp, max_new_tokens=max_new, min_new_tokens=max_new,
                do_sample=True, temperature=temp, use_cache=True, pad_token_id=eos,
            ).clone()
            comp = seq[:, P_len:].clone()
            out_old = model(input_ids=seq, use_cache=False)
            lp_old_all = F.log_softmax(out_old.logits[:, P_len - 1 : -1, :].float() * inv_T, dim=-1)
            old_lp = lp_old_all.gather(-1, comp.unsqueeze(-1)).squeeze(-1).clone()
        torch.cuda.synchronize()
        tot_ro += time.perf_counter() - ts0

        comp_cpu = comp.cpu().tolist()
        rews = []
        for b in range(B_ro):
            txt = tok.decode(comp_cpu[b], skip_special_tokens=True)
            nums = re.findall(r"-?\d+", txt)
            rews.append(1.0 if (nums and int(nums[-1]) == batch_ans[b]) else (0.1 if nums else 0.0))
        rews_t = torch.tensor(rews, dtype=torch.float32, device="cuda").view(n_prompts, G)
        r_mean = rews_t.mean(dim=1, keepdim=True)
        r_std = rews_t.std(dim=1, unbiased=False, keepdim=True) + 1e-4
        adv = torch.where(r_std > 2e-4, (rews_t - r_mean) / r_std, torch.zeros_like(rews_t)).view(B_ro, 1)
        mean_rew = float(rews_t.mean().item())
        if step == 0:
            first_rew = mean_rew
        last_rew = mean_rew

        t_tr0 = time.perf_counter()
        with torch.no_grad(), model.disable_adapter():
            out_ref = model(input_ids=seq, use_cache=False)
            lp_ref_all = F.log_softmax(out_ref.logits[:, P_len - 1 : -1, :].float() * inv_T, dim=-1)
            ref_lp = lp_ref_all.gather(-1, comp.unsqueeze(-1)).squeeze(-1).clone()

        FastLanguageModel.for_training(model)
        for _ in range(grpo_epochs):
            opt.zero_grad(set_to_none=True)
            for mb_s in range(0, B_ro, B_tr):
                mb_e = mb_s + B_tr
                out_c = model(input_ids=seq[mb_s:mb_e], use_cache=False)
                lp_c_all = F.log_softmax(out_c.logits[:, P_len - 1 : -1, :].float() * inv_T, dim=-1)
                cur_lp = lp_c_all.gather(-1, comp[mb_s:mb_e].unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((cur_lp - old_lp[mb_s:mb_e]).clamp(-10, 10))
                a_mb = adv[mb_s:mb_e]
                pg = -torch.minimum(ratio * a_mb, ratio.clamp(0.8, 1.2) * a_mb)
                diff = (ref_lp[mb_s:mb_e] - cur_lp).clamp(-10, 10)
                kl = torch.exp(diff) - diff - 1.0
                loss = (pg + kl_coef * kl).sum() / (B_ro * max_new)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        torch.cuda.synchronize()
        tot_tr += time.perf_counter() - t_tr0

    total_wall = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    comp_tps = (steps * B_ro * max_new) / total_wall
    print(f"[Unsloth GRPO] {hf_id} | steps={steps} | rew: {first_rew:.3f}->{last_rew:.3f} "
          f"| total={total_wall:.2f}s (ro={tot_ro:.2f}s, tr={tot_tr:.2f}s) | overall={comp_tps:.0f} comp_tok/s | peak_VRAM={peak_gb:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["sft_liger", "sft_liger_compile", "sft_unsloth", "gen_unsloth", "grpo_unsloth"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--grpo-epochs", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    args = ap.parse_args()

    if args.mode == "sft_liger":
        run_sft_liger(args.model, args.data, args.batch, args.seq, args.accum, args.steps, args.lr, args.lora_rank, args.lora_alpha, args.grad_ckpt, False)
    elif args.mode == "sft_liger_compile":
        run_sft_liger(args.model, args.data, args.batch, args.seq, args.accum, args.steps, args.lr, args.lora_rank, args.lora_alpha, args.grad_ckpt, True)
    elif args.mode == "sft_unsloth":
        run_sft_unsloth(args.model, args.data, args.batch, args.seq, args.accum, args.steps, args.lr, args.lora_rank, args.lora_alpha, args.grad_ckpt)
    elif args.mode == "gen_unsloth":
        run_gen_unsloth(args.model)
    elif args.mode == "grpo_unsloth":
        run_grpo_unsloth(args.model, args.data, args.prompts, args.group, args.max_new, args.grpo_epochs, args.batch, args.steps, args.lr, args.lora_rank, args.lora_alpha, args.temp, args.kl_coef)


if __name__ == "__main__":
    main()
