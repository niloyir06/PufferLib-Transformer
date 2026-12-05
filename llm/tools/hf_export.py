#!/usr/bin/env python3
"""
Export HuggingFace CausalLM models (Llama-3 / Qwen2.5 / Qwen3 / SmolLM2)
to flat .pufllm binary format, and import .pufllm back to HuggingFace safetensors.
"""
import argparse
import os
import struct
import torch
from transformers import AutoModelForCausalLM, AutoConfig

PUFLLM_MAGIC = 0x4D4C4650  # "PFLM"
PUFLLM_VERSION = 2
SUPPORTED_MODEL_TYPES = {"llama", "qwen2", "qwen3"}

NF4_BLOCK = 64
NF4_LUT = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)
NF4_MID = 0.5 * (NF4_LUT[:-1] + NF4_LUT[1:])


def quantize_nf4_tensor(t):
    """Exact PyTorch equivalent of llm_nf4_quantize_kernel (blocksize=64, FP32 absmax scale)."""
    x = t.detach().to(torch.float32).contiguous()
    assert x.numel() % NF4_BLOCK == 0, f"NF4 tensor numel {x.numel()} not divisible by {NF4_BLOCK}"
    dev = x.device
    blks = x.view(-1, NF4_BLOCK)
    scales = blks.abs().amax(dim=-1)  # (num_blocks,)
    inv = torch.where(scales > 0, 1.0 / scales, torch.zeros_like(scales))
    norm = blks * inv.unsqueeze(-1)
    # Match C++ `x >= c_nf4_mid[i]` -> bucketize with right=True
    codes = torch.bucketize(norm, NF4_MID.to(dev), right=True).to(torch.uint8)
    codes = codes.view(-1, 2)
    packed = (codes[:, 0] | (codes[:, 1] << 4)).cpu().contiguous()
    return packed, scales.cpu().contiguous()


def dequantize_nf4_tensor(packed_u8, scales_f32, shape):
    packed = packed_u8.to(torch.int64)
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF
    codes = torch.stack([lo, hi], dim=-1).view(-1, NF4_BLOCK)
    vals = NF4_LUT[codes] * scales_f32.view(-1, 1)
    return vals.view(*shape).to(torch.bfloat16).contiguous()


def write_nf4_tensor(fp, t):
    packed, scales = quantize_nf4_tensor(t)
    fp.write(packed.numpy().tobytes())
    fp.write(scales.numpy().tobytes())


def read_nf4_tensor(fp, shape):
    n = 1
    for s in shape:
        n *= s
    packed = torch.frombuffer(bytearray(fp.read(n // 2)), dtype=torch.uint8).clone()
    scales = torch.frombuffer(bytearray(fp.read((n // NF4_BLOCK) * 4)), dtype=torch.float32).clone()
    return dequantize_nf4_tensor(packed, scales, shape)


def pack_header(cfg_dict, dtype_code):
    # Matches LLMFileHeader + LLMModelConfig in llm/llm_config.h
    return struct.pack(
        "<4I8i2f6i",
        PUFLLM_MAGIC,
        PUFLLM_VERSION,
        dtype_code,
        0,
        cfg_dict["vocab_size"],
        cfg_dict["hidden_size"],
        cfg_dict["num_layers"],
        cfg_dict["num_heads"],
        cfg_dict["num_kv_heads"],
        cfg_dict["head_dim"],
        cfg_dict["intermediate_size"],
        cfg_dict["max_seq_len"],
        float(cfg_dict["rope_theta"]),
        float(cfg_dict["rms_norm_eps"]),
        int(cfg_dict["tie_word_embeddings"]),
        int(cfg_dict["has_qkv_bias"]),
        int(cfg_dict["has_qk_norm"]),
        int(cfg_dict["bos_token_id"]),
        int(cfg_dict["eos_token_id"]),
        int(cfg_dict["pad_token_id"]),
    )


def extract_hf_config(hf_cfg, sd):
    L = hf_cfg.num_hidden_layers
    H = hf_cfg.hidden_size
    nh = hf_cfg.num_attention_heads
    nkv = getattr(hf_cfg, "num_key_value_heads", nh) or nh
    d = getattr(hf_cfg, "head_dim", None) or (H // nh)
    F = hf_cfg.intermediate_size
    V = hf_cfg.vocab_size
    max_seq = getattr(hf_cfg, "max_position_embeddings", 2048) or 2048
    rope_theta = getattr(hf_cfg, "rope_theta", None)
    if rope_theta is None:
        rp = getattr(hf_cfg, "rope_parameters", None) or {}
        rope_theta = rp.get("rope_theta", 10000.0) if isinstance(rp, dict) else 10000.0
    rms_eps = getattr(hf_cfg, "rms_norm_eps", 1e-6)
    has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in sd
    has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in sd
    tie = bool(getattr(hf_cfg, "tie_word_embeddings", False))
    if "lm_head.weight" not in sd:
        tie = True
    bos = getattr(hf_cfg, "bos_token_id", 0)
    eos = getattr(hf_cfg, "eos_token_id", 0)
    if isinstance(eos, list):
        eos = eos[0]
    pad = getattr(hf_cfg, "pad_token_id", None)
    if pad is None:
        pad = eos
    return {
        "vocab_size": int(V),
        "hidden_size": int(H),
        "num_layers": int(L),
        "num_heads": int(nh),
        "num_kv_heads": int(nkv),
        "head_dim": int(d),
        "intermediate_size": int(F),
        "max_seq_len": int(max_seq),
        "rope_theta": float(rope_theta),
        "rms_norm_eps": float(rms_eps),
        "tie_word_embeddings": int(tie),
        "has_qkv_bias": int(has_qkv_bias),
        "has_qk_norm": int(has_qk_norm),
        "bos_token_id": int(bos if bos is not None else 0),
        "eos_token_id": int(eos if eos is not None else 0),
        "pad_token_id": int(pad if pad is not None else 0),
    }


def write_tensor(fp, t, dtype_code):
    t = t.detach().cpu().contiguous()
    if dtype_code == 0:
        fp.write(t.to(torch.float32).numpy().tobytes())
    else:
        fp.write(t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes())


def validate_supported_model(model, hf_cfg, sd):
    mtype = getattr(hf_cfg, "model_type", None)
    if mtype not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type={mtype!r}; PufferLib-LLM supports {sorted(SUPPORTED_MODEL_TYPES)}"
        )
    act = getattr(hf_cfg, "hidden_act", "silu")
    if act != "silu":
        raise ValueError(f"Unsupported hidden_act={act!r}; only 'silu' (SwiGLU) is supported")
    if bool(getattr(hf_cfg, "use_sliding_window", False)):
        raise ValueError("Sliding-window attention is not supported")
    layer_types = getattr(hf_cfg, "layer_types", None)
    if layer_types and any(lt != "full_attention" for lt in layer_types):
        raise ValueError(f"Non-full attention layer_types not supported: {set(layer_types)}")
    if getattr(hf_cfg, "attn_logit_softcapping", None) is not None:
        raise ValueError("Attention logit softcapping is not supported")
    if getattr(hf_cfg, "final_logit_softcapping", None) is not None:
        raise ValueError("Final logit softcapping is not supported")
    if "model.layers.0.self_attn.o_proj.bias" in sd:
        raise ValueError("o_proj bias is not supported")
    if "model.layers.0.mlp.gate_proj.bias" in sd or "model.layers.0.mlp.down_proj.bias" in sd:
        raise ValueError("MLP bias is not supported")

    rotary = getattr(getattr(model, "model", None), "rotary_emb", None)
    if rotary is None or not hasattr(rotary, "inv_freq"):
        raise ValueError("Model does not expose model.model.rotary_emb.inv_freq")
    attn_scale = float(getattr(rotary, "attention_scaling", 1.0))
    if abs(attn_scale - 1.0) > 1e-6:
        raise ValueError(
            f"Unsupported RoPE attention_scaling={attn_scale} (only 1.0 is supported)"
        )
    inv_freq = rotary.inv_freq.detach().to(torch.float32).cpu().contiguous()
    return inv_freq


def export_model_obj(model, out_path, dtype="bf16"):
    dtype_code = {"fp32": 0, "bf16": 1, "nf4": 2}[dtype]
    nonlin_code = 1 if dtype_code == 2 else dtype_code
    sd = model.state_dict()
    inv_freq = validate_supported_model(model, model.config, sd)
    cfg = extract_hf_config(model.config, sd)
    if inv_freq.numel() != cfg["head_dim"] // 2:
        raise ValueError(
            f"RoPE inv_freq length {inv_freq.numel()} != head_dim//2 ({cfg['head_dim'] // 2})"
        )
    def write_lin(fp, t):
        if dtype_code == 2:
            write_nf4_tensor(fp, t)
        else:
            write_tensor(fp, t, dtype_code)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fp:
        fp.write(pack_header(cfg, dtype_code))
        fp.write(inv_freq.numpy().tobytes())
        write_tensor(fp, sd["model.embed_tokens.weight"], nonlin_code)
        for l in range(cfg["num_layers"]):
            p = f"model.layers.{l}"
            write_tensor(fp, sd[f"{p}.input_layernorm.weight"], nonlin_code)
            wq = sd[f"{p}.self_attn.q_proj.weight"]
            wk = sd[f"{p}.self_attn.k_proj.weight"]
            wv = sd[f"{p}.self_attn.v_proj.weight"]
            write_lin(fp, torch.cat([wq, wk, wv], dim=0))
            if cfg["has_qkv_bias"]:
                bq = sd[f"{p}.self_attn.q_proj.bias"]
                bk = sd[f"{p}.self_attn.k_proj.bias"]
                bv = sd[f"{p}.self_attn.v_proj.bias"]
                write_tensor(fp, torch.cat([bq, bk, bv], dim=0), nonlin_code)
            if cfg["has_qk_norm"]:
                write_tensor(fp, sd[f"{p}.self_attn.q_norm.weight"], nonlin_code)
                write_tensor(fp, sd[f"{p}.self_attn.k_norm.weight"], nonlin_code)
            write_lin(fp, sd[f"{p}.self_attn.o_proj.weight"])
            write_tensor(fp, sd[f"{p}.post_attention_layernorm.weight"], nonlin_code)
            wg = sd[f"{p}.mlp.gate_proj.weight"]
            wu = sd[f"{p}.mlp.up_proj.weight"]
            write_lin(fp, torch.cat([wg, wu], dim=0))
            write_lin(fp, sd[f"{p}.mlp.down_proj.weight"])
        write_tensor(fp, sd["model.norm.weight"], nonlin_code)
        if not cfg["tie_word_embeddings"]:
            write_tensor(fp, sd["lm_head.weight"], nonlin_code)
    return cfg


def read_tensor(fp, shape, dtype_code):
    n = 1
    for s in shape:
        n *= s
    if dtype_code == 0:
        arr = torch.frombuffer(bytearray(fp.read(n * 4)), dtype=torch.float32).clone().view(*shape)
        return arr
    arr = torch.frombuffer(bytearray(fp.read(n * 2)), dtype=torch.uint16).clone().view(torch.bfloat16).view(*shape)
    return arr


def import_pufllm_to_hf(puf_path, base_hf_id, out_dir):
    with open(puf_path, "rb") as fp:
        hdr = struct.unpack("<4I8i2f6i", fp.read(80))
        magic, ver, dtype_code, _ = hdr[:4]
        if magic != PUFLLM_MAGIC or ver not in (1, PUFLLM_VERSION):
            raise ValueError(f"Unsupported .pufllm magic={hex(magic)} version={ver}")
        V, H, L, nh, nkv, d, F, max_seq = hdr[4:12]
        rope_theta, rms_eps = hdr[12:14]
        tie, has_qkv_bias, has_qk_norm = hdr[14:17]
        if ver >= 2:
            inv_freq_bytes = fp.read((d // 2) * 4)
            if len(inv_freq_bytes) != (d // 2) * 4:
                raise ValueError("Truncated .pufllm v2 inv_freq table")
        q_dim, kv_dim = nh * d, nkv * d
        qkv_dim = q_dim + 2 * kv_dim

        nonlin_code = 1 if dtype_code == 2 else dtype_code
        def read_lin(shape):
            return read_nf4_tensor(fp, shape) if dtype_code == 2 else read_tensor(fp, shape, dtype_code)

        sd = {}
        sd["model.embed_tokens.weight"] = read_tensor(fp, (V, H), nonlin_code)
        for l in range(L):
            p = f"model.layers.{l}"
            sd[f"{p}.input_layernorm.weight"] = read_tensor(fp, (H,), nonlin_code)
            wqkv = read_lin((qkv_dim, H))
            sd[f"{p}.self_attn.q_proj.weight"] = wqkv[:q_dim].contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = wqkv[q_dim : q_dim + kv_dim].contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = wqkv[q_dim + kv_dim :].contiguous()
            if has_qkv_bias:
                bqkv = read_tensor(fp, (qkv_dim,), nonlin_code)
                sd[f"{p}.self_attn.q_proj.bias"] = bqkv[:q_dim].contiguous()
                sd[f"{p}.self_attn.k_proj.bias"] = bqkv[q_dim : q_dim + kv_dim].contiguous()
                sd[f"{p}.self_attn.v_proj.bias"] = bqkv[q_dim + kv_dim :].contiguous()
            if has_qk_norm:
                sd[f"{p}.self_attn.q_norm.weight"] = read_tensor(fp, (d,), nonlin_code)
                sd[f"{p}.self_attn.k_norm.weight"] = read_tensor(fp, (d,), nonlin_code)
            sd[f"{p}.self_attn.o_proj.weight"] = read_lin((H, q_dim))
            sd[f"{p}.post_attention_layernorm.weight"] = read_tensor(fp, (H,), nonlin_code)
            wgu = read_lin((2 * F, H))
            sd[f"{p}.mlp.gate_proj.weight"] = wgu[:F].contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = wgu[F:].contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = read_lin((H, F))
        sd["model.norm.weight"] = read_tensor(fp, (H,), nonlin_code)
        if not tie:
            sd["lm_head.weight"] = read_tensor(fp, (V, H), nonlin_code)
        else:
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"]

    cfg = AutoConfig.from_pretrained(base_hf_id)
    model = AutoModelForCausalLM.from_config(cfg)
    model.load_state_dict(sd, strict=True)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--out", required=True, help="Output .pufllm file (or HF dir when --to-hf)")
    ap.add_argument("--pufllm", default="", help="Input .pufllm when --to-hf is set")
    ap.add_argument("--to-hf", action="store_true", help="Convert .pufllm back to HF safetensors dir")
    ap.add_argument("--dtype", choices=["fp32", "bf16", "nf4"], default="bf16")
    args = ap.parse_args()

    if args.to_hf:
        assert args.pufllm, "--pufllm required with --to-hf"
        out_dir = import_pufllm_to_hf(args.pufllm, args.model, args.out)
        print(f"Imported {args.pufllm} -> HuggingFace dir {out_dir}")
        return

    tdtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    print(f"Loading {args.model} ({args.dtype})...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=tdtype)
    cfg = export_model_obj(model, args.out, dtype=args.dtype)
    sz = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Exported {args.out} ({sz:.1f} MB): {cfg}")


if __name__ == "__main__":
    main()
