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
    ap.add_argument("--jsonl", default="", help="Optional JSONL with prompt and integer answer keys (e.g. GSM8K)")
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

    raw_prompts = []
    answers = []
    if args.jsonl:
        import json
        with open(args.jsonl, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                ids = tok.encode(obj["prompt"], add_special_tokens=False)
                raw_prompts.append(ids)
                answers.append(int(obj["answer"]))
    else:
        rng = random.Random(args.seed)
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

    # Left-pad all variable-length prompts to max_len — ZERO prompts dropped (works on GSM8K etc.!)
    max_len = max(len(x) for x in raw_prompts)
    num_prompts = len(raw_prompts)
    prompts_np = np.full((num_prompts, max_len), pad, dtype=np.int32)
    starts_np = np.zeros(num_prompts, dtype=np.int32)
    for i, ids in enumerate(raw_prompts):
        start = max_len - len(ids)
        prompts_np[i, start:] = ids
        starts_np[i] = start
    answers_np = np.array(answers, dtype=np.int32)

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
        # v2 stores pad_token_id + per-prompt prompt_starts[num_prompts] for left-padded variable-length prompts!
        fp.write(struct.pack("<8I", PUFGRPO_MAGIC, 2, num_prompts, max_len, V, eos, pad, len(str_blob)))
        fp.write(prompts_np.tobytes())
        fp.write(starts_np.tobytes())
        fp.write(answers_np.tobytes())
        fp.write(offsets_np.tobytes())
        fp.write(str_blob)
    min_len = min(len(x) for x in raw_prompts)
    print(f"Wrote {args.out} (v2 left-padded): {num_prompts} prompts (len={min_len}..{max_len}, V={V}, str_table={len(str_blob)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
