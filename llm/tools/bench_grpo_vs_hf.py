#!/usr/bin/env python3
"""
Head-to-head GRPO RLVR benchmark: HuggingFace PyTorch (BF16 + SDPA + model.generate() + LoRA + AdamW)
vs PufferLib-LLM pure CUDA GRPO on identical prompts, group size, completion length, and verifier!
"""
import argparse
import re
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PUFGRPO_MAGIC = 0x50524750


def load_grpo_bank(path):
    with open(path, "rb") as fp:
        magic, ver, nprompts, plen, V, eos, str_bytes = struct.unpack("<7I", fp.read(28))
        assert magic == PUFGRPO_MAGIC and ver == 1
        prompts = np.frombuffer(fp.read(nprompts * plen * 4), dtype=np.int32).reshape(nprompts, plen).copy()
        answers = np.frombuffer(fp.read(nprompts * 4), dtype=np.int32).copy()
    return prompts, answers, eos


class SimpleLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / r
        self.bypass = False
        self.A = nn.Parameter(torch.empty((r, base.in_features), dtype=base.weight.dtype, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros((base.out_features, r), dtype=base.weight.dtype, device=base.weight.device))
        nn.init.uniform_(self.A, -1.0 / (base.in_features ** 0.5), 1.0 / (base.in_features ** 0.5))

    def forward(self, x):
        out = self.base(x)
        if self.bypass:
            return out
        return out + (F.linear(F.linear(x, self.A), self.B) * self.scale)


def apply_lora(model, r, alpha):
    mods = []
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            m = SimpleLoRALinear(getattr(layer.self_attn, attr), r, alpha)
            setattr(layer.self_attn, attr, m)
            mods.append(m)
        for attr in ["gate_proj", "up_proj", "down_proj"]:
            m = SimpleLoRALinear(getattr(layer.mlp, attr), r, alpha)
            setattr(layer.mlp, attr, m)
            mods.append(m)
    return mods


def verify_math_py(text, expected):
    nums = re.findall(r"-?\d+", text)
    if not nums:
        return 0.0
    return 1.0 if int(nums[-1]) == expected else 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--grpo-epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    args = ap.parse_args()

    torch.cuda.reset_peak_memory_stats()
    prompts, answers, eos = load_grpo_bank(args.data)
    P_len = prompts.shape[1]
    B_ro = args.prompts * args.group
    inv_T = 1.0 / args.temp

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    lora_mods = apply_lora(model, args.lora_rank, args.lora_alpha)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    p_cur = 0
    tot_ro, tot_tr = 0.0, 0.0
    t_start = time.perf_counter()
    first_rew, last_rew = 0.0, 0.0

    for step in range(args.steps):
        ts0 = time.perf_counter()
        batch_p = []
        batch_ans = []
        for _ in range(args.prompts):
            pidx = p_cur % len(prompts)
            p_cur += 1
            for _ in range(args.group):
                batch_p.append(prompts[pidx])
                batch_ans.append(int(answers[pidx]))
        inp = torch.tensor(np.array(batch_p), dtype=torch.long, device="cuda")

        # 1. Rollout via HF model.generate()
        model.eval()
        with torch.no_grad():
            seq = model.generate(
                inp, max_new_tokens=args.max_new, min_new_tokens=args.max_new,
                do_sample=True, temperature=args.temp, use_cache=True, pad_token_id=eos,
            )
            # Compute old logprobs
            out_old = model(input_ids=seq, use_cache=False)
            lp_old_all = F.log_softmax(out_old.logits[:, P_len - 1 : -1, :].float() * inv_T, dim=-1)
            comp = seq[:, P_len:]
            old_lp = lp_old_all.gather(-1, comp.unsqueeze(-1)).squeeze(-1)  # (B_ro, max_new)
        torch.cuda.synchronize()
        t_ro = time.perf_counter() - ts0
        tot_ro += t_ro

        # 2. Verify & advantages
        comp_cpu = comp.cpu().tolist()
        rews = []
        for b in range(B_ro):
            txt = tok.decode(comp_cpu[b], skip_special_tokens=True)
            rews.append(verify_math_py(txt, batch_ans[b]))
        rews_t = torch.tensor(rews, dtype=torch.float32, device="cuda").view(args.prompts, args.group)
        r_mean = rews_t.mean(dim=1, keepdim=True)
        r_std = rews_t.std(dim=1, unbiased=False, keepdim=True) + 1e-4
        adv = torch.where(r_std > 2e-4, (rews_t - r_mean) / r_std, torch.zeros_like(rews_t)).view(B_ro, 1)
        mean_rew = float(rews_t.mean().item())
        if step == 0:
            first_rew = mean_rew
        last_rew = mean_rew

        # 3. Zero-VRAM ref logprobs via LoRA bypass
        t_tr0 = time.perf_counter()
        with torch.no_grad():
            for m_l in lora_mods:
                m_l.bypass = True
            out_ref = model(input_ids=seq, use_cache=False)
            lp_ref_all = F.log_softmax(out_ref.logits[:, P_len - 1 : -1, :].float() * inv_T, dim=-1)
            ref_lp = lp_ref_all.gather(-1, comp.unsqueeze(-1)).squeeze(-1)
            for m_l in lora_mods:
                m_l.bypass = False

        # 4. GRPO update epochs
        model.train()
        for _ in range(args.grpo_epochs):
            opt.zero_grad(set_to_none=True)
            for mb_s in range(0, B_ro, args.batch):
                mb_e = mb_s + args.batch
                out_c = model(input_ids=seq[mb_s:mb_e], use_cache=False)
                lp_c_all = F.log_softmax(out_c.logits[:, P_len - 1 : -1, :].float() * inv_T, dim=-1)
                cur_lp = lp_c_all.gather(-1, comp[mb_s:mb_e].unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((cur_lp - old_lp[mb_s:mb_e]).clamp(-10, 10))
                a_mb = adv[mb_s:mb_e]
                pg = -torch.minimum(ratio * a_mb, ratio.clamp(0.8, 1.2) * a_mb)
                diff = (ref_lp[mb_s:mb_e] - cur_lp).clamp(-10, 10)
                kl = torch.exp(diff) - diff - 1.0
                loss = (pg + args.kl_coef * kl).sum() / (B_ro * args.max_new)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        torch.cuda.synchronize()
        t_tr = time.perf_counter() - t_tr0
        tot_tr += t_tr

    total_wall = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    comp_tps = (args.steps * B_ro * args.max_new) / total_wall
    print(f"[HF PyTorch GRPO] {args.model} | steps={args.steps} | rew: {first_rew:.3f}->{last_rew:.3f} "
          f"| total={total_wall:.2f}s (ro={tot_ro:.2f}s, tr={tot_tr:.2f}s) | overall={comp_tps:.0f} comp_tok/s | peak_VRAM={peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
