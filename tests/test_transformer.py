import os
import struct
import subprocess
import tempfile
import numpy as np
import torch
import torch.nn.functional as F


RMS_EPS = 1e-6
ROPE_BASE = 10000.0


def rmsnorm(x):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)


def apply_rope_adjacent(x, pos_offset=0):
    # x: (B, nh, T, d)
    B, nh, T, d = x.shape
    t = torch.arange(T, dtype=x.dtype, device=x.device) + pos_offset
    pair = torch.arange(d // 2, dtype=x.dtype, device=x.device)
    freqs = ROPE_BASE ** (-2.0 * pair / d)
    ang = t[:, None] * freqs[None, :]  # (T, d/2)
    cs = torch.cos(ang)[None, None, :, :]
    sn = torch.sin(ang)[None, None, :, :]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = x0 * cs - x1 * sn
    y1 = x0 * sn + x1 * cs
    return torch.stack((y0, y1), dim=-1).flatten(-2)


def torch_transformer(x, terms, weights, nh, nkv=None, use_swiglu=False,
                      prev_kv=None, prev_ep_start=None, return_kv=False):
    # x: (B, T, H), terms: (B, T)
    B, T, H = x.shape
    if nkv is None:
        nkv = nh
    d = H // nh
    H_kv = nkv * d
    group = nh // nkv
    L = len(weights)
    kv_offset = T if prev_kv is not None else 0
    T_kv = T + kv_offset

    ep_id = torch.zeros((B, T_kv), dtype=torch.long)
    for b in range(B):
        if kv_offset > 0:
            pstart = int(prev_ep_start[b])
            for k in range(T):
                ep_id[b, k] = 0 if k >= pstart else -1
            ep = 1 if (pstart >= T or terms[b, 0].item() != 0.0) else 0
            ep_id[b, T] = ep
            for t in range(1, T):
                if terms[b, t].item() != 0.0:
                    ep += 1
                ep_id[b, T + t] = ep
        else:
            ep = 0
            for t in range(T):
                if t > 0 and terms[b, t].item() != 0.0:
                    ep += 1
                ep_id[b, t] = ep

    q_idx = torch.arange(T)[:, None] + kv_offset
    k_idx = torch.arange(T_kv)[None, :]
    causal = k_idx <= q_idx  # (T, T_kv)
    ep_q = ep_id[:, kv_offset:]  # (B, T)
    same_ep = ep_q[:, :, None] == ep_id[:, None, :]  # (B, T, T_kv)
    mask = (causal[None, :, :] & same_ep)[:, None, :, :]  # (B, 1, T, T_kv)

    out_kv = []
    h = x
    for l in range(L):
        w_qkv, w_o, w_up, w_down = weights[l]
        u1 = rmsnorm(h)
        qkv = F.linear(u1, w_qkv)  # (B, T, H + 2*H_kv)
        q = qkv[..., :H].view(B, T, nh, d).transpose(1, 2)  # (B, nh, T, d)
        k = qkv[..., H:H + H_kv].view(B, T, nkv, d).transpose(1, 2)
        v = qkv[..., H + H_kv:].view(B, T, nkv, d).transpose(1, 2)
        q_r = apply_rope_adjacent(rmsnorm(q), pos_offset=kv_offset)
        k_r = apply_rope_adjacent(rmsnorm(k), pos_offset=kv_offset)

        if return_kv:
            k_zero = apply_rope_adjacent(rmsnorm(k), pos_offset=0)
            out_kv.append((k_zero.detach(), v.detach()))

        if prev_kv is not None:
            kp, vp = prev_kv[l]
            k_full = torch.cat([kp.detach(), k_r], dim=2)
            v_full = torch.cat([vp.detach(), v], dim=2)
        else:
            k_full, v_full = k_r, v

        if group > 1:
            k_exp = k_full.repeat_interleave(group, dim=1)
            v_exp = v_full.repeat_interleave(group, dim=1)
        else:
            k_exp, v_exp = k_full, v_full

        scores = torch.matmul(q_r, k_exp.transpose(-2, -1)) / (d ** 0.5)
        scores = scores.masked_fill(~mask, -1e30)
        probs = torch.softmax(scores, dim=-1)
        probs = probs.masked_fill(~mask, 0.0)
        o = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(B, T, H)
        h = h + F.linear(o, w_o)

        u2 = rmsnorm(h)
        pre = F.linear(u2, w_up)
        if use_swiglu:
            g, u = pre.chunk(2, dim=-1)
            ffn = F.silu(g) * u
        else:
            ffn = F.relu(pre).pow(2)
        h = h + F.linear(ffn, w_down)

    y = rmsnorm(h)
    if return_kv:
        next_start = []
        for b in range(B):
            s = 0
            for t in range(1, T):
                if terms[b, t].item() != 0.0:
                    s = t
            next_start.append(s)
        return y, out_kv, next_start
    return y


def run_case(bin_path, B, T, H, L, nh, nkv, ffn_mult, seed,
             use_swiglu=False, kv_carry=False, atol=1e-4, rtol=1e-3, label=""):
    rng = np.random.default_rng(seed)
    d = H // nh
    H_kv = nkv * d
    qkv_dim = H + 2 * H_kv
    F_dim = H * ffn_mult
    F_up = 2 * F_dim if use_swiglu else F_dim

    torch.manual_seed(seed)
    weights = []
    for _ in range(L):
        w_qkv = torch.tensor((rng.standard_normal((qkv_dim, H)) * (1.0 / np.sqrt(H))).astype(np.float32), requires_grad=True)
        w_o = torch.tensor((rng.standard_normal((H, H)) * (1.0 / np.sqrt(2 * L * H))).astype(np.float32), requires_grad=True)
        w_up = torch.tensor((rng.standard_normal((F_up, H)) * (1.0 / np.sqrt(H))).astype(np.float32), requires_grad=True)
        w_down = torch.tensor((rng.standard_normal((H, F_dim)) * (1.0 / np.sqrt(2 * L * F_dim))).astype(np.float32), requires_grad=True)
        weights.append((w_qkv, w_o, w_up, w_down))

    x_prev_np = None
    terms_prev_np = None
    prev_kv = None
    prev_ep_start = None
    if kv_carry:
        x_prev_np = rng.standard_normal((B, T, H)).astype(np.float32)
        terms_prev_np = (rng.random((B, T)) < 0.15).astype(np.float32)
        if B >= 2:
            terms_prev_np[1, :] = 0.0
        with torch.no_grad():
            _, prev_kv, prev_ep_start = torch_transformer(
                torch.tensor(x_prev_np), torch.tensor(terms_prev_np),
                weights, nh, nkv=nkv, use_swiglu=use_swiglu, return_kv=True)

    x_np = rng.standard_normal((B, T, H)).astype(np.float32)
    terms_np = (rng.random((B, T)) < 0.15).astype(np.float32)
    terms_np[0, 0] = 1.0
    if T >= 5:
        terms_np[0, 3] = 1.0
        terms_np[0, 4] = 1.0
    if B >= 2:
        terms_np[1, :] = 0.0
    grad_out_np = (rng.standard_normal((B, T, H)) * 0.1).astype(np.float32)

    x_t = torch.tensor(x_np, requires_grad=True)
    terms_t = torch.tensor(terms_np)
    grad_out_t = torch.tensor(grad_out_np)

    y_ref = torch_transformer(
        x_t, terms_t, weights, nh, nkv=nkv, use_swiglu=use_swiglu,
        prev_kv=prev_kv, prev_ep_start=prev_ep_start)
    y_ref.backward(grad_out_t)

    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        out_p = os.path.join(td, "out.bin")
        with open(in_p, "wb") as f:
            f.write(struct.pack("9i", B, T, H, L, nh, nkv, ffn_mult, int(use_swiglu), int(kv_carry)))
            for w_qkv, w_o, w_up, w_down in weights:
                for w in (w_qkv, w_o, w_up, w_down):
                    f.write(w.detach().numpy().astype(np.float32).tobytes())
            if kv_carry:
                f.write(x_prev_np.tobytes())
                f.write(terms_prev_np.tobytes())
            f.write(x_np.tobytes())
            f.write(terms_np.tobytes())
            f.write(grad_out_np.tobytes())

        subprocess.run([bin_path, in_p, out_p], check=True)

        raw = np.fromfile(out_p, dtype=np.float32)
        off = 0
        n_bth = B * T * H
        y_train = raw[off:off + n_bth].reshape(B, T, H); off += n_bth
        y_roll = raw[off:off + n_bth].reshape(B, T, H); off += n_bth
        grad_x = raw[off:off + n_bth].reshape(B, T, H); off += n_bth

        def check(name, got, ref):
            abs_e = float(np.max(np.abs(got - ref)))
            rel_e = float(abs_e / (np.max(np.abs(ref)) + 1e-6))
            errs[name] = (abs_e, rel_e)
            assert abs_e <= atol or rel_e <= rtol, (
                f"FAILED {label} {name}: max_abs={abs_e:.3e} rel={rel_e:.3e} "
                f"(atol={atol}, rtol={rtol})"
            )

        errs = {}
        check("y_train", y_train, y_ref.detach().numpy())
        check("y_roll_vs_train", y_roll, y_train)
        check("y_roll_vs_ref", y_roll, y_ref.detach().numpy())
        check("grad_x", grad_x, x_t.grad.numpy())

        max_wg = 0.0
        for l in range(L):
            for name, w in zip(("qkv", "o", "up", "down"), weights[l]):
                n = w.numel()
                wg = raw[off:off + n].reshape(w.shape); off += n
                check(f"L{l}.dW_{name}", wg, w.grad.numpy())
                max_wg = max(max_wg, errs[f"L{l}.dW_{name}"][0])
        assert off == raw.size, f"offset mismatch {off} vs {raw.size}"

    worst_k = max(errs, key=lambda k: errs[k][1])
    worst_abs, worst_rel = errs[worst_k]
    print(f"[{label}] B={B} T={T} H={H} L={L} nh={nh} nkv={nkv} d={H//nh} sw={int(use_swiglu)} kc={int(kv_carry)} | "
          f"y_tr={errs['y_train'][0]:.2e} roll_tr={errs['y_roll_vs_train'][0]:.2e} "
          f"dx={errs['grad_x'][0]:.2e} max_dW={max_wg:.2e} "
          f"(worst_rel={worst_k}:{worst_rel:.2e})")


def main():
    bin_f32 = os.environ.get("TEST_TRANSFORMER_F32", "./build/test_transformer_f32")
    # (name, B, T, H, L, nh, nkv, fm, seed, swiglu, kv_carry)
    cases = [
        ("breakout_d8",        4,  16,  32, 2, 4, 4, 2, 101, False, False),
        ("small_d16",          3,  64,  64, 2, 4, 4, 2, 106, False, False),
        ("default_d32",        3,  64, 128, 4, 4, 4, 2, 102, False, False),
        ("nonpow2_d64",        2,  33, 256, 2, 4, 4, 4, 103, False, False),
        ("long_T130_d32",      2, 130, 128, 2, 4, 4, 2, 107, False, False),
        ("wide_d128",          2,  16, 128, 2, 1, 1, 2, 104, False, False),
        ("single_step",        4,   1,  32, 2, 4, 4, 2, 105, False, False),
        # Cross-horizon KV carry
        ("carry_d8_T16",       4,  16,  32, 2, 4, 4, 2, 201, False, True),
        ("carry_d32_T33",      3,  33, 128, 3, 4, 4, 2, 202, False, True),
        ("carry_d64_T32",      2,  32, 256, 2, 4, 4, 2, 203, False, True),
        ("carry_wide_d128",    2,  16, 128, 2, 1, 1, 2, 204, False, True),
        ("carry_T1_render",    4,   1,  32, 2, 4, 4, 2, 205, False, True),
        # SwiGLU
        ("swiglu_d32",         3,  32, 128, 3, 4, 4, 2, 301, True,  False),
        ("swiglu_carry_d32",   3,  33, 128, 2, 4, 4, 2, 302, True,  True),
        # GQA & MQA (nh > nkv, with and without KV carry, SwiGLU, d=8/32/64/128)
        ("mqa_d8_T32",         4,  32,  32, 2, 4, 1, 2, 401, False, False),
        ("gqa_d32_T64",        3,  64, 128, 3, 4, 2, 2, 402, False, False),
        ("mqa_carry_d32_T33",  3,  33, 128, 2, 4, 1, 2, 403, True,  True),
        ("gqa_d64_T32",        2,  32, 256, 2, 4, 2, 2, 404, False, True),
        ("mqa_8h_d16",         3,  32, 128, 2, 8, 1, 2, 405, False, False),
        ("gqa_wide_d128",      2,  16, 256, 2, 2, 1, 2, 406, False, True),
    ]
    for name, B, T, H, L, nh, nkv, fm, seed, sw, kc in cases:
        run_case(bin_f32, B, T, H, L, nh, nkv, fm, seed, use_swiglu=sw, kv_carry=kc,
                 atol=1e-5, rtol=1e-4, label=f"FP32/{name}")
    print(f"ALL {len(cases)} FP32 PARITY TESTS PASSED!")

    bin_bf16 = os.environ.get("TEST_TRANSFORMER_BF16", "")
    if bin_bf16 and os.path.exists(bin_bf16):
        for name, B, T, H, L, nh, nkv, fm, seed, sw, kc in cases:
            run_case(bin_bf16, B, T, H, L, nh, nkv, fm, seed, use_swiglu=sw, kv_carry=kc,
                     atol=2e-2, rtol=3e-2, label=f"BF16/{name}")
        print(f"ALL {len(cases)} BF16 SANITY TESTS PASSED!")


if __name__ == "__main__":
    main()
