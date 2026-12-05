#!/usr/bin/env python3
"""
Tokenize JSONL instruction pairs ({"prompt": ..., "response": ...}) or built-in
synthetic math/QA SFT dataset into packed .pufdata binary shard format.
"""
import argparse
import json
import os
import random
import struct
import numpy as np
from transformers import AutoTokenizer

PUFDATA_MAGIC = 0x54444650  # "PFDT"


def make_synthetic_math_examples(n=512, seed=73):
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        a = rng.randint(10, 999)
        b = rng.randint(10, 999)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            ans = a + b
            steps = f"Add {a} and {b}: {a} + {b} = {ans}."
        elif op == "-":
            if a < b:
                a, b = b, a
            ans = a - b
            steps = f"Subtract {b} from {a}: {a} - {b} = {ans}."
        else:
            a = rng.randint(2, 49)
            b = rng.randint(2, 49)
            ans = a * b
            steps = f"Multiply {a} by {b}: {a} * {b} = {ans}."
        prompt = f"Question: What is {a} {op} {b}?\nAnswer:"
        response = f" {steps} Final Answer: {ans}"
        examples.append((prompt, response))
    return examples


def pack_examples(tok, examples, seq_len):
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    # Pack multiple examples per sequence (causal shift + response-only mask!)
    all_toks, all_tgts, all_msks = [], [], []
    cur_ids, cur_msk = [], []

    def flush():
        nonlocal cur_ids, cur_msk
        if len(cur_ids) < 2:
            cur_ids, cur_msk = [], []
            return
        ids = cur_ids[:seq_len]
        msk = cur_msk[:seq_len]
        L = len(ids)
        toks = np.full(seq_len, pad, dtype=np.int32)
        tgts = np.full(seq_len, -100, dtype=np.int32)
        mask = np.zeros(seq_len, dtype=np.float32)
        toks[:L] = ids
        tgts[: L - 1] = ids[1:]
        # Loss applies at position t if target token ids[t+1] is a response token!
        mask[: L - 1] = msk[1:]
        all_toks.append(toks)
        all_tgts.append(tgts)
        all_msks.append(mask)
        cur_ids, cur_msk = [], []

    for prompt, response in examples:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        r_ids = tok.encode(response, add_special_tokens=False) + [eos]
        ex_ids = p_ids + r_ids
        ex_msk = [0.0] * len(p_ids) + [1.0] * len(r_ids)
        if len(ex_ids) > seq_len:
            ex_ids = ex_ids[:seq_len]
            ex_msk = ex_msk[:seq_len]
        if len(cur_ids) + len(ex_ids) > seq_len:
            flush()
        cur_ids.extend(ex_ids)
        cur_msk.extend(ex_msk)
    flush()

    return (
        np.stack(all_toks, axis=0),
        np.stack(all_tgts, axis=0),
        np.stack(all_msks, axis=0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF tokenizer id")
    ap.add_argument("--jsonl", default="", help="Optional JSONL with prompt/response keys")
    ap.add_argument("--num-synthetic", type=int, default=1024)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.jsonl:
        examples = []
        with open(args.jsonl, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                examples.append((obj["prompt"], obj["response"]))
    else:
        examples = make_synthetic_math_examples(args.num_synthetic)

    toks, tgts, msks = pack_examples(tok, examples, args.seq_len)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fp:
        fp.write(struct.pack("<4I", PUFDATA_MAGIC, 1, toks.shape[0], toks.shape[1]))
        fp.write(toks.tobytes())
        fp.write(tgts.tobytes())
        fp.write(msks.tobytes())
    valid_ratio = float(msks.mean())
    print(f"Wrote {args.out}: {toks.shape[0]} packed seqs x {toks.shape[1]} tokens (response_mask={valid_ratio:.1%})")


if __name__ == "__main__":
    main()
