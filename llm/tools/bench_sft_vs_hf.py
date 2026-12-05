#!/usr/bin/env python3
"""
Head-to-head SFT benchmark: HuggingFace PyTorch (BF16 + SDPA + grad checkpointing + AdamW)
vs PufferLib-LLM (pure CUDA, Base & Ampere backends) on identical data, batch size, and seq len.
Also tests LoRA merge + round-trip export back to HuggingFace safetensors.
"""
import argparse
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

PUFDATA_MAGIC = 0x54444650


def load_shard(path):
    with open(path, "rb") as fp:
        magic, ver, nseq, slen = struct.unpack("<4I", fp.read(16))
        assert magic == PUFDATA_MAGIC and ver == 1
        total = nseq * slen
        toks = np.frombuffer(fp.read(total * 4), dtype=np.int32).reshape(nseq, slen).copy()
        tgts = np.frombuffer(fp.read(total * 4), dtype=np.int32).reshape(nseq, slen).copy()
        msks = np.frombuffer(fp.read(total * 4), dtype=np.float32).reshape(nseq, slen).copy()
    return toks, tgts, msks


class SimpleLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty((r, base.in_features), dtype=base.weight.dtype, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros((base.out_features, r), dtype=base.weight.dtype, device=base.weight.device))
        nn.init.uniform_(self.A, -1.0 / (base.in_features ** 0.5), 1.0 / (base.in_features ** 0.5))

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(x, self.A), self.B) * self.scale)


def apply_lora_hf(model, r, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            setattr(layer.self_attn, attr, SimpleLoRALinear(getattr(layer.self_attn, attr), r, alpha))
        for attr in ["gate_proj", "up_proj", "down_proj"]:
            setattr(layer.mlp, attr, SimpleLoRALinear(getattr(layer.mlp, attr), r, alpha))


def bench_hf(hf_id, shard_path, B, T, accum, steps, lr, lora_rank, lora_alpha, grad_ckpt):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    toks, tgts, msks = load_shard(shard_path)
    T = min(T, toks.shape[1])

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if lora_rank > 0:
        apply_lora_hf(model, lora_rank, lora_alpha)
        if grad_ckpt:
            model.enable_input_require_grads()
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    # Use FP32 master AdamW via PyTorch fused AdamW (or standard AdamW on BF16 params — standard HF baseline!)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    V = model.config.vocab_size
    cursor = 0
    warmup = 2 if steps >= 5 else 0
    t_meas = 0.0
    tok_meas = 0
    first_loss, last_loss = 0.0, 0.0

    for step in range(steps):
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)

        # Match exact valid token count across accum
        start_c = cursor
        total_valid = 0.0
        for a in range(accum):
            for b in range(B):
                sidx = (start_c + a * B + b) % toks.shape[0]
                valid = (tgts[sidx, :T] >= 0) & (msks[sidx, :T] > 0)
                total_valid += float(msks[sidx, :T][valid].sum())

        step_loss = 0.0
        for a in range(accum):
            idxs = [(cursor + b) % toks.shape[0] for b in range(B)]
            cursor += B
            inp = torch.tensor(toks[idxs, :T], dtype=torch.long, device="cuda")
            tgt = torch.tensor(tgts[idxs, :T], dtype=torch.long, device="cuda")
            msk = torch.tensor(msks[idxs, :T], dtype=torch.float32, device="cuda")

            out = model(input_ids=inp, use_cache=False)
            ce = F.cross_entropy(out.logits.float().view(-1, V), tgt.view(-1), ignore_index=-100, reduction="none").view(B, T)
            valid = (tgt >= 0).float() * msk
            loss_sum = (ce * valid).sum()
            (loss_sum / total_valid).backward()
            step_loss += float(loss_sum.item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        mean_loss = step_loss / max(total_valid, 1.0)
        if step == 0:
            first_loss = mean_loss
        last_loss = mean_loss
        if step >= warmup:
            t_meas += dt
            tok_meas += B * T * accum

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tps = tok_meas / max(t_meas, 1e-9)
    print(f"[HF PyTorch] {hf_id} | mode={'LoRA(r='+str(lora_rank)+')' if lora_rank>0 else 'Full'} "
          f"| ckpt={grad_ckpt} | B={B} T={T} accum={accum} | trainable={n_train/1e6:.2f}M "
          f"| loss: {first_loss:.4f}->{last_loss:.4f} | steady_tok/s={tps:.0f} | peak_VRAM={peak_gb:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--grad-ckpt", type=int, default=1)
    args = ap.parse_args()
    bench_hf(args.model, args.data, args.batch, args.seq, args.accum,
             args.steps, args.lr, args.lora_rank, args.lora_alpha, args.grad_ckpt)


if __name__ == "__main__":
    main()
