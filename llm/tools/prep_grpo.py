#!/usr/bin/env python3
"""
Generate a .pufgrpo verifiable math RLVR prompt bank (equal-length tokenized prompts +
exact integer answers + token-ID-to-UTF8 lookup table for zero-Python C++ verification).
"""
import argparse
import os
import random
import struct
import numpy as np
from transformers import AutoConfig, AutoTokenizer

PUFGRPO_MAGIC = 0x50524750  # "PGRP"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-prompts", type=int, default=256)
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    V = cfg.vocab_size
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    if isinstance(eos, list):
        eos = eos[0]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    rng = random.Random(args.seed)
    raw_prompts = []
    answers = []
    for _ in range(args.num_prompts):
        op = rng.choice(["+", "-"])
        if op == "+":
            a = rng.randint(10, 99)
            b = rng.randint(10, 99)
            ans = a + b
        else:
            a = rng.randint(20, 99)
            b = rng.randint(10, a)
            ans = a - b
        text = f"Compute the exact answer.\nQuestion: What is {a} {op} {b}?\nAnswer:"
        ids = tok.encode(text, add_special_tokens=False)
        raw_prompts.append(ids)
        answers.append(ans)

    # Pad prompts on the right/left to uniform prompt_len (use uniform len = max len; most are already identical!)
    max_len = max(len(x) for x in raw_prompts)
    # Keep only prompts with identical length or pad with space before "Question" — simpler: left-pad? Wait:
    # For fixed-digit 2-digit numbers in Qwen2.5/SmolLM2, EVERY prompt has identical token length!
    # If any differs by 1 token, filter/regenerate so prompt_len is 100% uniform with zero padding tokens!
    target_len = max(set(len(x) for x in raw_prompts), key=lambda l: sum(len(x) == l for x in raw_prompts))
    prompts_arr = []
    ans_arr = []
    while len(prompts_arr) < args.num_prompts:
        op = rng.choice(["+", "-"])
        if op == "+":
            a = rng.randint(10, 99)
            b = rng.randint(10, 99)
            ans = a + b
        else:
            a = rng.randint(20, 99)
            b = rng.randint(10, a)
            ans = a - b
        text = f"Compute the exact answer.\nQuestion: What is {a} {op} {b}?\nAnswer:"
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) == target_len:
            prompts_arr.append(ids)
            ans_arr.append(ans)

    prompts_np = np.array(prompts_arr, dtype=np.int32)
    answers_np = np.array(ans_arr, dtype=np.int32)

    # Build token -> utf8 string table for pure-C++ verifier
    offsets = [0]
    chunks = []
    for tid in range(V):
        try:
            s = tok.decode([tid], skip_special_tokens=False).encode("utf-8", errors="ignore")
        except Exception:
            s = b""
        chunks.append(s)
        offsets.append(offsets[-1] + len(s))
    str_blob = b"".join(chunks)
    offsets_np = np.array(offsets, dtype=np.int32)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fp:
        fp.write(struct.pack("<7I", PUFGRPO_MAGIC, 1, args.num_prompts, target_len, V, eos, len(str_blob)))
        fp.write(prompts_np.tobytes())
        fp.write(answers_np.tobytes())
        fp.write(offsets_np.tobytes())
        fp.write(str_blob)
    print(f"Wrote {args.out}: {args.num_prompts} prompts (P_len={target_len}, V={V}, str_table={len(str_blob)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
