#!/usr/bin/env python3
"""
Download real openai/gsm8k (main) and build:
  - Packed v2 .pufdata SFT train & validation shards (doc_id + pos_id, response-only mask)
  - Variable-length left-padded v2 .pufgrpo train & held-out test prompt banks
"""
import argparse
import os
import re
import struct
import numpy as np
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer

PUFDATA_MAGIC = 0x54444650  # "PFDT"
PUFGRPO_MAGIC = 0x50524750  # "PGRP"

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step, "
    "and put the final integer answer after ####."
)


def parse_gsm8k_gold(answer_str):
    m = re.search(r"####\s*(-?[\d,]+)", answer_str)
    if not m:
        return None
    return int(m.group(1).replace(",", ""))


def format_prompt_response(tok, question, answer=None):
    user_msg = f"Question: {question.strip()}\nSolve step by step and end with #### <answer>."
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt_str = f"{SYSTEM_PROMPT}\n\n{user_msg}\nSolution:\n"
    if answer is None:
        return prompt_str
    return prompt_str, answer.strip()


def write_pufdata_v2(tok, pairs, seq_len, out_path):
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    if isinstance(eos, list):
        eos = eos[0]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    all_toks, all_tgts, all_msks, all_docs, all_poss = [], [], [], [], []
    cur_ids, cur_msk, cur_doc, cur_pos = [], [], [], []
    cur_doc_idx = 0

    def flush():
        nonlocal cur_ids, cur_msk, cur_doc, cur_pos, cur_doc_idx
        if len(cur_ids) < 2:
            cur_ids, cur_msk, cur_doc, cur_pos = [], [], [], []
            cur_doc_idx = 0
            return
        ids = cur_ids[:seq_len]
        msk = cur_msk[:seq_len]
        doc = cur_doc[:seq_len]
        pos = cur_pos[:seq_len]
        L = len(ids)
        toks = np.full(seq_len, pad, dtype=np.int32)
        tgts = np.full(seq_len, -100, dtype=np.int32)
        mask = np.zeros(seq_len, dtype=np.float32)
        docs = np.full(seq_len, -1, dtype=np.int32)
        poss = np.zeros(seq_len, dtype=np.int32)
        toks[:L] = ids
        docs[:L] = doc
        poss[:L] = pos
        for t in range(L - 1):
            if doc[t] == doc[t + 1]:
                tgts[t] = ids[t + 1]
                mask[t] = msk[t + 1]
        all_toks.append(toks)
        all_tgts.append(tgts)
        all_msks.append(mask)
        all_docs.append(docs)
        all_poss.append(poss)
        cur_ids, cur_msk, cur_doc, cur_pos = [], [], [], []
        cur_doc_idx = 0

    kept = 0
    for prompt_str, resp_str in pairs:
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        r_ids = tok.encode(resp_str, add_special_tokens=False) + [eos]
        ex_ids = p_ids + r_ids
        ex_msk = [0.0] * len(p_ids) + [1.0] * len(r_ids)
        if len(ex_ids) > seq_len:
            continue  # Don't truncate mid-solution (keeps #### answer intact!)
        kept += 1
        if len(cur_ids) + len(ex_ids) > seq_len:
            flush()
        d_id = cur_doc_idx
        cur_doc_idx += 1
        cur_ids.extend(ex_ids)
        cur_msk.extend(ex_msk)
        cur_doc.extend([d_id] * len(ex_ids))
        cur_pos.extend(range(len(ex_ids)))
    flush()

    toks_np = np.stack(all_toks, axis=0)
    tgts_np = np.stack(all_tgts, axis=0)
    msks_np = np.stack(all_msks, axis=0)
    docs_np = np.stack(all_docs, axis=0)
    poss_np = np.stack(all_poss, axis=0)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fp:
        fp.write(struct.pack("<4I", PUFDATA_MAGIC, 2, toks_np.shape[0], toks_np.shape[1]))
        fp.write(toks_np.tobytes())
        fp.write(tgts_np.tobytes())
        fp.write(msks_np.tobytes())
        fp.write(docs_np.tobytes())
        fp.write(poss_np.tobytes())
    print(f"Wrote {out_path}: {toks_np.shape[0]} packed seqs x {seq_len} (kept {kept}/{len(pairs)} examples, mask={msks_np.mean():.1%})")


def write_pufgrpo_v2(cfg, tok, items, max_prompt_len, out_path):
    V = cfg.vocab_size
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    if isinstance(eos, list):
        eos = eos[0]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    raw_prompts, answers = [], []
    for prompt_str, gold_int in items:
        ids = tok.encode(prompt_str, add_special_tokens=False)
        if len(ids) <= max_prompt_len:
            raw_prompts.append(ids)
            answers.append(gold_int)

    P_len = max(len(x) for x in raw_prompts)
    num_p = len(raw_prompts)
    prompts_np = np.full((num_p, P_len), pad, dtype=np.int32)
    starts_np = np.zeros(num_p, dtype=np.int32)
    for i, ids in enumerate(raw_prompts):
        st = P_len - len(ids)
        prompts_np[i, st:] = ids
        starts_np[i] = st
    answers_np = np.array(answers, dtype=np.int32)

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

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fp:
        fp.write(struct.pack("<8I", PUFGRPO_MAGIC, 2, num_p, P_len, V, eos, pad, len(str_blob)))
        fp.write(prompts_np.tobytes())
        fp.write(starts_np.tobytes())
        fp.write(answers_np.tobytes())
        fp.write(offsets_np.tobytes())
        fp.write(str_blob)
    min_l = min(len(x) for x in raw_prompts)
    print(f"Wrote {out_path}: {num_p}/{len(items)} prompts (len={min_l}..{P_len}, eos={eos}, pad={pad})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out-dir", default="llm/cache/gsm8k")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-prompt-len", type=int, default=192)
    args = ap.parse_args()

    print(f"Loading openai/gsm8k and tokenizer {args.model}...")
    ds = load_dataset("openai/gsm8k", "main")
    cfg = AutoConfig.from_pretrained(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)

    train_sft, train_grpo = [], []
    for row in ds["train"]:
        gold = parse_gsm8k_gold(row["answer"])
        if gold is None:
            continue
        p_str, r_str = format_prompt_response(tok, row["question"], row["answer"])
        train_sft.append((p_str, r_str))
        train_grpo.append((p_str, gold))

    test_sft, test_grpo = [], []
    for row in ds["test"]:
        gold = parse_gsm8k_gold(row["answer"])
        if gold is None:
            continue
        p_str, r_str = format_prompt_response(tok, row["question"], row["answer"])
        test_sft.append((p_str, r_str))
        test_grpo.append((p_str, gold))

    os.makedirs(args.out_dir, exist_ok=True)
    write_pufdata_v2(tok, train_sft, args.seq_len, os.path.join(args.out_dir, "gsm8k_train_sft.pufdata"))
    write_pufdata_v2(tok, test_sft, args.seq_len, os.path.join(args.out_dir, "gsm8k_test_sft.pufdata"))
    write_pufgrpo_v2(cfg, tok, train_grpo, args.max_prompt_len, os.path.join(args.out_dir, "gsm8k_train.pufgrpo"))
    write_pufgrpo_v2(cfg, tok, test_grpo, args.max_prompt_len, os.path.join(args.out_dir, "gsm8k_test.pufgrpo"))


if __name__ == "__main__":
    main()
