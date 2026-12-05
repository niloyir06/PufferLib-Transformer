#!/usr/bin/env python3
"""
Like-for-like GSM8K SFT & GRPO benchmark + accuracy training for Unsloth vs PufferLib-LLM.
Reads the EXACT same .pufdata v2 and .pufgrpo v2 shards used by ./puffer_llm,
trains with identical hyperparameters, and exports the merged model to .pufllm
so both engines are evaluated with the exact same held-out GSM8K harness.
"""
import argparse
import math
import os
import re
import struct
import sys
import time
import numpy as np

# Ensure unsloth is imported BEFORE torch/transformers
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_export import export_model_obj


def load_pufdata_v2(path):
    with open(path, "rb") as fp:
        magic, ver, n_seq, seq_len = struct.unpack("<4I", fp.read(16))
        assert magic == 0x54444650 and ver == 2, f"Bad .pufdata v2 header: {magic:#x} v{ver}"
        n = n_seq * seq_len
        toks = np.frombuffer(fp.read(n * 4), dtype=np.int32).reshape(n_seq, seq_len).copy()
        tgts = np.frombuffer(fp.read(n * 4), dtype=np.int32).reshape(n_seq, seq_len).copy()
        msks = np.frombuffer(fp.read(n * 4), dtype=np.float32).reshape(n_seq, seq_len).copy()
        docs = np.frombuffer(fp.read(n * 4), dtype=np.int32).reshape(n_seq, seq_len).copy()
        poss = np.frombuffer(fp.read(n * 4), dtype=np.int32).reshape(n_seq, seq_len).copy()
    return toks, tgts, msks, docs, poss


def load_pufgrpo_v2(path):
    with open(path, "rb") as fp:
        magic, ver, num_p, P_len, V, eos_id, pad_id, str_bytes = struct.unpack("<8I", fp.read(32))
        assert magic == 0x50524750 and ver == 2, f"Bad .pufgrpo v2 header: {magic:#x} v{ver}"
        prompts = np.frombuffer(fp.read(num_p * P_len * 4), dtype=np.int32).reshape(num_p, P_len).copy()
        starts = np.frombuffer(fp.read(num_p * 4), dtype=np.int32).copy()
        answers = np.frombuffer(fp.read(num_p * 4), dtype=np.int32).copy()
        # skip string table (we use HF tokenizer directly)
    return prompts, starts, answers, P_len, eos_id, pad_id


def extract_gsm8k_answer(text):
    """Exact Python equivalent of C++ llm_extract_gsm8k_answer."""
    idx = text.rfind("####")
    if idx >= 0:
        sub = text[idx + 4 : idx + 68]
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", sub)
        if not m:
            return None, True
        s = m.group(0).replace(",", "")
        if "." in s:
            whole, frac = s.split(".", 1)
            if any(ch != "0" for ch in frac):
                return None, True
            s = whole
        try:
            return int(s), True
        except ValueError:
            return None, True

    # Fallback: last number in text (skip non-integer decimal at tail)
    matches = list(re.finditer(r"(?<![0-9)])-?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?", text))
    if not matches:
        return None, False
    s = matches[-1].group(0).replace(",", "")
    if "." in s:
        whole, frac = s.split(".", 1)
        if any(ch != "0" for ch in frac):
            return None, False
        s = whole
    try:
        return int(s), False
    except ValueError:
        return None, False


def verify_gsm8k_reward(text, gold):
    val, has_hash = extract_gsm8k_answer(text)
    exact = (val is not None and val == gold)
    if exact and has_hash:
        return 1.0, True, True
    if exact:
        return 0.85, True, False
    if has_hash:
        return 0.15, False, True
    if val is not None:
        return 0.05, False, False
    return 0.0, False, False


def cosine_lr(step, warmup, total, base_lr, min_ratio=0.1):
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total <= warmup:
        return base_lr
    prog = min(1.0, max(0.0, float(step - warmup) / float(total - warmup)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def make_doc_causal_mask_4d(docs_t, dtype):
    # docs_t: (B, T) int64; pad tokens have doc == -1
    B, T = docs_t.shape
    device = docs_t.device
    q_idx = torch.arange(T, device=device).view(1, 1, T, 1)
    k_idx = torch.arange(T, device=device).view(1, 1, 1, T)
    same_doc = (docs_t.view(B, 1, T, 1) == docs_t.view(B, 1, 1, T)) & (docs_t.view(B, 1, T, 1) >= 0)
    allow = same_doc & (k_idx <= q_idx)
    # Prevent NaN softmax on all-masked pad rows by allowing self-attention on pad rows (loss mask=0 anyway)
    eye = (q_idx == k_idx)
    allow = allow | (docs_t.view(B, 1, T, 1) < 0) & eye
    mask = torch.zeros((B, 1, T, T), device=device, dtype=dtype)
    mask.masked_fill_(~allow, torch.finfo(dtype).min)
    return mask


def eval_sft_loss(model, toks, tgts, msks, docs, poss, B, max_seqs=0):
    model.eval()
    n_seq = len(toks) if max_seqs <= 0 else min(len(toks), max_seqs)
    loss_sum = 0.0
    tok_sum = 0.0
    with torch.no_grad():
        for i in range(0, n_seq - B + 1, B):
            bt = torch.tensor(toks[i : i + B], dtype=torch.long, device="cuda")
            bg = torch.tensor(tgts[i : i + B], dtype=torch.long, device="cuda")
            bm = torch.tensor(msks[i : i + B], dtype=torch.float32, device="cuda")
            bp = torch.tensor(poss[i : i + B], dtype=torch.long, device="cuda")
            # Note: Unsloth fast forward uses 2D attention_mask (1 for non-pad); pass position_ids for per-doc RoPE
            ba = (torch.tensor(docs[i : i + B], device="cuda") >= 0).long()
            logits = model(input_ids=bt, attention_mask=ba, position_ids=bp).logits
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), bg.view(-1), ignore_index=-100, reduction="none")
            m = bm.view(-1)
            loss_sum += float((ce * m).sum().item())
            tok_sum += float(m.sum().item())
    model.train()
    return loss_sum / max(tok_sum, 1.0)


def run_sft_unsloth(args):
    toks, tgts, msks, docs, poss = load_pufdata_v2(args.data)
    ev_data = load_pufdata_v2(args.eval_data) if args.eval_data else None
    n_seq, T = toks.shape

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=T,
        dtype=torch.bfloat16,
        load_in_4bit=bool(args.load_in_4bit),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth" if args.grad_ckpt else False,
        random_state=args.seed,
    )
    model.train()

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.wd,
        fused=True,
    )

    rng = np.random.default_rng(args.seed)
    perm = np.arange(n_seq)
    if args.shuffle:
        rng.shuffle(perm)
    cursor = 0

    B = args.batch
    accum = args.accum
    step_toks = B * T * accum

    if ev_data is not None:
        el0 = eval_sft_loss(model, *ev_data, B=B, max_seqs=0)
        print(f"[UNSLOTH SFT] init eval_loss={el0:.4f}", flush=True)

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    t_measured = 0.0
    measured_tokens = 0
    warmup_bench = 2 if args.steps >= 5 else 0

    for step in range(args.steps):
        ts0 = time.perf_counter()
        cur_lr = cosine_lr(step, args.warmup, args.steps, args.lr, 0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Fetch accum micro-batches first to compute global valid token count (matches PufferLib-LLM!)
        mbs = []
        total_valid = 0.0
        for _ in range(accum):
            idxs = []
            for _b in range(B):
                if cursor >= n_seq:
                    cursor = 0
                    if args.shuffle:
                        rng.shuffle(perm)
                idxs.append(int(perm[cursor]))
                cursor += 1
            mbs.append(idxs)
            total_valid += float(msks[idxs].sum())

        inv_valid = 1.0 / max(total_valid, 1.0)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for idxs in mbs:
            bt = torch.tensor(toks[idxs], dtype=torch.long, device="cuda")
            bg = torch.tensor(tgts[idxs], dtype=torch.long, device="cuda")
            bm = torch.tensor(msks[idxs], dtype=torch.float32, device="cuda")
            bp = torch.tensor(poss[idxs], dtype=torch.long, device="cuda")
            ba = (torch.tensor(docs[idxs], device="cuda") >= 0).long()
            logits = model(input_ids=bt, attention_mask=ba, position_ids=bp).logits
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), bg.view(-1), ignore_index=-100, reduction="none")
            loss = (ce * bm.view(-1)).sum() * inv_valid
            loss.backward()
            loss_val += float(loss.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step >= warmup_bench:
            t_measured += dt
            measured_tokens += step_toks

        if step == 0 or (step + 1) % args.log_interval == 0 or step == args.steps - 1:
            print(f"unsloth_sft={step+1:4d}/{args.steps} | loss={loss_val:.4f} | gnorm={gnorm:.2f} | lr={cur_lr:.2e} | dt={dt*1000:.1f}ms | tok/s={step_toks/dt:.0f}", flush=True)

        if ev_data is not None and args.eval_interval > 0 and ((step + 1) % args.eval_interval == 0 or step == args.steps - 1):
            evl = eval_sft_loss(model, *ev_data, B=B, max_seqs=0)
            print(f"  [UNSLOTH EVAL] step={step+1} | eval_loss={evl:.4f}", flush=True)

    torch.cuda.synchronize()
    total_wall = time.perf_counter() - t_start
    steady_tps = measured_tokens / max(t_measured, 1e-6) if measured_tokens > 0 else (args.steps * step_toks) / total_wall
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[UNSLOTH SFT DONE] total={total_wall:.2f}s | train_wall={t_measured:.2f}s | steady={steady_tps:.0f} tok/s | peak_VRAM={peak_gb:.2f} GB", flush=True)

    if args.out_pufllm:
        print(f"[UNSLOTH SFT] Merging LoRA and exporting -> {args.out_pufllm} ...", flush=True)
        merged = model.merge_and_unload()
        merged.eval()
        export_model_obj(merged, args.out_pufllm, dtype="bf16")


def run_grpo_unsloth(args):
    prompts_np, starts_np, answers_np, P_len, eos_id, pad_id = load_pufgrpo_v2(args.data)
    num_p = len(prompts_np)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=P_len + args.max_new,
        dtype=torch.bfloat16,
        load_in_4bit=bool(args.load_in_4bit),
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = pad_id

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth" if args.grad_ckpt else False,
        random_state=args.seed,
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.wd,
        fused=True,
    )

    rng = np.random.default_rng(args.seed)
    perm = np.arange(num_p)
    if args.shuffle:
        rng.shuffle(perm)
    cursor = 0

    B_ro = args.prompts * args.group
    B_tr = args.batch
    assert B_ro % B_tr == 0
    num_mb = B_ro // B_tr
    inv_T = 1.0 / args.temp if args.temp > 0 else 1.0

    def compute_seq_logprobs(seq_ids, attn_mask, pos_ids, comp_mask):
        # seq_ids: (B_tr, T_full)
        logits = model(input_ids=seq_ids, attention_mask=attn_mask, position_ids=pos_ids).logits
        # shift: position t predicts t+1
        shift_logits = logits[:, :-1, :].float() * inv_T
        shift_tgts = seq_ids[:, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_lp = log_probs.gather(-1, shift_tgts.unsqueeze(-1)).squeeze(-1)
        return tok_lp * comp_mask[:, :-1]

    t_start = time.perf_counter()
    total_ro_s = 0.0
    total_tr_s = 0.0

    for step in range(args.steps):
        ts0 = time.perf_counter()
        step_prompts = []
        step_starts = []
        step_ans = []
        for _ in range(args.prompts):
            if cursor >= num_p:
                cursor = 0
                if args.shuffle:
                    rng.shuffle(perm)
            pidx = int(perm[cursor])
            cursor += 1
            step_ans.append(int(answers_np[pidx]))
            for _g in range(args.group):
                step_prompts.append(prompts_np[pidx])
                step_starts.append(int(starts_np[pidx]))

        p_ids_t = torch.tensor(np.stack(step_prompts, axis=0), dtype=torch.long, device="cuda")
        p_attn_t = torch.zeros_like(p_ids_t)
        for b, st in enumerate(step_starts):
            p_attn_t[b, st:] = 1

        # 1. Rollout generation using Unsloth FastLanguageModel.for_inference
        FastLanguageModel.for_inference(model)
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=p_ids_t,
                attention_mask=p_attn_t,
                max_new_tokens=args.max_new,
                do_sample=(args.temp > 0),
                temperature=args.temp if args.temp > 0 else 1.0,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            ).clone()
        FastLanguageModel.for_training(model)
        torch.cuda.synchronize()
        t_ro = time.perf_counter() - ts0
        total_ro_s += t_ro

        # Pad gen_ids right to P_len + max_new if early-stopped
        T_full = P_len + args.max_new
        if gen_ids.size(1) < T_full:
            pad_cols = torch.full((B_ro, T_full - gen_ids.size(1)), eos_id, dtype=torch.long, device="cuda")
            gen_ids = torch.cat([gen_ids, pad_cols], dim=1)
        else:
            gen_ids = gen_ids[:, :T_full]

        comp_ids = gen_ids[:, P_len:].cpu().numpy()

        # 2. Verify rewards & group-normalize advantages
        rewards = np.zeros(B_ro, dtype=np.float32)
        n_exact = 0
        n_strict = 0
        for pi in range(args.prompts):
            for g in range(args.group):
                b = pi * args.group + g
                toks_b = comp_ids[b].tolist()
                if eos_id in toks_b:
                    toks_b = toks_b[: toks_b.index(eos_id)]
                txt = tokenizer.decode(toks_b, skip_special_tokens=False)
                r, ex, hh = verify_gsm8k_reward(txt, step_ans[pi])
                rewards[b] = r
                if ex:
                    n_exact += 1
                if ex and hh:
                    n_strict += 1

        advs = np.zeros(B_ro, dtype=np.float32)
        for pi in range(args.prompts):
            sl = rewards[pi * args.group : (pi + 1) * args.group]
            rm = float(sl.mean())
            rv = float(((sl - rm) ** 2).mean())
            if rv >= 1e-8:
                advs[pi * args.group : (pi + 1) * args.group] = (sl - rm) / (math.sqrt(rv) + 1e-4)

        # Build masks & position_ids (matches PufferLib-LLM!)
        full_attn = torch.zeros((B_ro, T_full), dtype=torch.long, device="cuda")
        full_pos = torch.zeros((B_ro, T_full), dtype=torch.long, device="cuda")
        comp_mask = torch.zeros((B_ro, T_full), dtype=torch.float32, device="cuda")
        for b in range(B_ro):
            st = step_starts[b]
            full_attn[b, st:] = 1
            full_pos[b, st:] = torch.arange(T_full - st, device="cuda")
            for k in range(args.max_new):
                comp_mask[b, P_len - 1 + k] = 1.0
                if comp_ids[b, k] == eos_id:
                    break
        total_valid = float(comp_mask[:, :-1].sum().item())
        adv_t = torch.tensor(advs, dtype=torch.float32, device="cuda").unsqueeze(1)

        t_tr0 = time.perf_counter()
        # 3a. old_lp (training forward pass) + ref_lp (adapter disabled)
        old_lp_chunks, ref_lp_chunks = [], []
        with torch.no_grad():
            for mb in range(num_mb):
                s0, s1 = mb * B_tr, (mb + 1) * B_tr
                old_lp_chunks.append(compute_seq_logprobs(gen_ids[s0:s1], full_attn[s0:s1], full_pos[s0:s1], comp_mask[s0:s1]).clone())
            if args.kl_coef > 0.0:
                with model.disable_adapter():
                    for mb in range(num_mb):
                        s0, s1 = mb * B_tr, (mb + 1) * B_tr
                        ref_lp_chunks.append(compute_seq_logprobs(gen_ids[s0:s1], full_attn[s0:s1], full_pos[s0:s1], comp_mask[s0:s1]).clone())

        # 3b. GRPO epochs
        cur_lr = cosine_lr(step, args.warmup, args.steps, args.lr, 0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        inv_valid = 1.0 / max(total_valid, 1.0)
        mean_kl = 0.0
        clip_frac = 0.0
        gnorm = 0.0

        for ep in range(args.grpo_epochs):
            opt.zero_grad(set_to_none=True)
            kl_acc = 0.0
            clip_acc = 0.0
            for mb in range(num_mb):
                s0, s1 = mb * B_tr, (mb + 1) * B_tr
                m_mb = comp_mask[s0:s1, :-1]
                cur_lp = compute_seq_logprobs(gen_ids[s0:s1], full_attn[s0:s1], full_pos[s0:s1], comp_mask[s0:s1])
                old_lp = old_lp_chunks[mb]
                ratio = torch.exp((cur_lp - old_lp).clamp(-20.0, 20.0))
                a_mb = adv_t[s0:s1]
                surr1 = ratio * a_mb
                surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * a_mb
                pg_loss = -torch.minimum(surr1, surr2)
                if args.kl_coef > 0.0:
                    diff = (ref_lp_chunks[mb] - cur_lp).clamp(-20.0, 20.0)
                    kl = torch.exp(diff) - diff - 1.0
                else:
                    kl = torch.zeros_like(cur_lp)
                loss = ((pg_loss + args.kl_coef * kl) * m_mb).sum() * inv_valid
                loss.backward()
                with torch.no_grad():
                    kl_acc += float((kl * m_mb).sum().item())
                    clipped = ((ratio < 1.0 - args.clip_eps) & (a_mb < 0)) | ((ratio > 1.0 + args.clip_eps) & (a_mb > 0))
                    clip_acc += float((clipped.float() * m_mb).sum().item())
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            mean_kl = kl_acc * inv_valid
            clip_frac = clip_acc * inv_valid

        torch.cuda.synchronize()
        t_tr = time.perf_counter() - t_tr0
        total_tr_s += t_tr
        dt = t_ro + t_tr

        if step == 0 or (step + 1) % args.log_interval == 0 or step == args.steps - 1:
            print(
                f"unsloth_grpo={step+1:3d}/{args.steps} | rew={rewards.mean():.3f} acc={100*n_exact/B_ro:.1f}% (####={100*n_strict/B_ro:.1f}%) "
                f"| kl={mean_kl:.4f} clip={clip_frac:.3f} gnorm={gnorm:.2f} | ro={t_ro*1000:.0f}ms tr={t_tr*1000:.0f}ms ({B_ro*args.max_new/dt:.0f} comp_tok/s)",
                flush=True,
            )

    torch.cuda.synchronize()
    total_wall = time.perf_counter() - t_start
    total_comp_toks = args.steps * B_ro * args.max_new
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(
        f"[UNSLOTH GRPO DONE] total={total_wall:.2f}s (rollout={total_ro_s:.2f}s, train={total_tr_s:.2f}s) "
        f"| overall={total_comp_toks/total_wall:.0f} comp_tok/s | peak_VRAM={peak_gb:.2f} GB",
        flush=True,
    )

    if args.out_pufllm:
        print(f"[UNSLOTH GRPO] Merging LoRA and exporting -> {args.out_pufllm} ...", flush=True)
        merged = model.merge_and_unload()
        merged.eval()
        export_model_obj(merged, args.out_pufllm, dtype="bf16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sft", "grpo"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", default="")
    ap.add_argument("--out-pufllm", default="")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--grad-ckpt", type=int, default=0)
    ap.add_argument("--load-in-4bit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--eval-interval", type=int, default=50)
    # GRPO args
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--grpo-epochs", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    args = ap.parse_args()
    if args.mode == "sft":
        run_sft_unsloth(args)
    else:
        run_grpo_unsloth(args)


if __name__ == "__main__":
    main()
