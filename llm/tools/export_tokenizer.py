#!/usr/bin/env python3
"""
Export HuggingFace Byte-Level BPE tokenizers (Qwen2.5 / Qwen3 / Llama-3 / SmolLM2)
to flat binary .puftok format for zero-overhead, bit-exact pure-C++ encode & decode.
"""
import argparse
import json
import struct
from transformers import AutoTokenizer

PUFTOK_MAGIC = 0x4B544650  # "PFTK"
PUFTOK_VERSION = 1


def gpt2_bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def export_tokenizer(model_id_or_path, out_path):
    tok = AutoTokenizer.from_pretrained(model_id_or_path)
    tj = json.loads(tok.backend_tokenizer.to_str())
    model = tj["model"]
    assert model["type"] == "BPE", f"Unsupported tokenizer model type: {model['type']}"

    b2u = gpt2_bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}

    vocab = model["vocab"]  # token_str -> id
    added = tj.get("added_tokens", [])

    # Determine full vocab size covering both base vocab and added tokens
    max_id = max(vocab.values())
    for a in added:
        if a["id"] > max_id:
            max_id = a["id"]
    vocab_size = max_id + 1

    # Map every token ID -> raw bytes (for O(1) C++ decode)
    id_to_bytes = [b""] * vocab_size
    for t_str, tid in vocab.items():
        if all(ch in u2b for ch in t_str):
            id_to_bytes[tid] = bytes(u2b[ch] for ch in t_str)
        else:
            id_to_bytes[tid] = t_str.encode("utf-8")

    # Added/special tokens store their exact UTF-8 literal content
    special_entries = []
    special_lookup = {}
    for a in added:
        tid = int(a["id"])
        content = a["content"]
        raw = content.encode("utf-8")
        id_to_bytes[tid] = raw
        special_entries.append((tid, raw))
        special_lookup[content] = tid

    # Sort special tokens longest-first so greedy prefix match is exact
    special_entries.sort(key=lambda x: (-len(x[1]), x[0]))

    # Exact single-byte -> token_id table
    byte_to_id = []
    for b in range(256):
        u = b2u[b]
        assert u in vocab, f"Single byte {b} ({u!r}) missing from BPE vocab!"
        byte_to_id.append(int(vocab[u]))

    # Convert BPE merges (left_str, right_str) -> (left_id, right_id, merged_id)
    merges_out = []
    for m in model["merges"]:
        if isinstance(m, str):
            left_s, right_s = m.split(" ", 1)
        else:
            left_s, right_s = m[0], m[1]
        merged_s = left_s + right_s
        if left_s in vocab and right_s in vocab and merged_s in vocab:
            merges_out.append((int(vocab[left_s]), int(vocab[right_s]), int(vocab[merged_s])))

    # Detect pre-tokenizer digit-splitting mode from regex
    pt_str = json.dumps(tj.get("pre_tokenizer", {}))
    # Qwen2.5/Qwen3 split each digit individually (`\p{N}`); Llama-3/SmolLM2 group 1..3 digits (`\p{N}{1,3}`)
    split_single_digits = 0 if "p{N}{1,3}" in pt_str else 1
    flags = 1 if split_single_digits else 0

    def find_id(*names):
        for nm in names:
            if nm in special_lookup:
                return int(special_lookup[nm])
            if nm in vocab:
                return int(vocab[nm])
        return -1

    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else find_id("<|im_end|>", "<|eot_id|>", "<|endoftext|>")
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else eos_id
    im_start_id = find_id("<|im_start|>")
    im_end_id = find_id("<|im_end|>")
    think_start_id = find_id("<think>")
    think_end_id = find_id("</think>")

    # Pack token bytes table
    tok_off = [0]
    tok_blob_parts = []
    for raw in id_to_bytes:
        tok_blob_parts.append(raw)
        tok_off.append(tok_off[-1] + len(raw))
    tok_blob = b"".join(tok_blob_parts)

    # Pack special strings table
    sp_meta = []
    sp_blob_parts = []
    sp_cur = 0
    for tid, raw in special_entries:
        sp_meta.append((tid, sp_cur, len(raw)))
        sp_blob_parts.append(raw)
        sp_cur += len(raw)
    sp_blob = b"".join(sp_blob_parts)

    os_dir = os.path.dirname(os.path.abspath(out_path))
    if os_dir:
        os.makedirs(os_dir, exist_ok=True)

    with open(out_path, "wb") as fp:
        # Header: 14 int32/uint32 fields (56 bytes)
        fp.write(
            struct.pack(
                "<2I12i",
                PUFTOK_MAGIC,
                PUFTOK_VERSION,
                vocab_size,
                len(merges_out),
                len(sp_meta),
                len(tok_blob),
                len(sp_blob),
                flags,
                eos_id,
                pad_id,
                im_start_id,
                im_end_id,
                think_start_id,
                think_end_id,
            )
        )
        fp.write(struct.pack("<256i", *byte_to_id))
        fp.write(struct.pack(f"<{vocab_size + 1}i", *tok_off))
        fp.write(tok_blob)
        for tid, off, slen in sp_meta:
            fp.write(struct.pack("<3i", tid, off, slen))
        fp.write(sp_blob)
        for lid, rid, mid in merges_out:
            fp.write(struct.pack("<3i", lid, rid, mid))

    print(
        f"[export_tokenizer] {model_id_or_path} -> {out_path} "
        f"(vocab={vocab_size}, merges={len(merges_out)}, special={len(sp_meta)}, "
        f"single_digit={split_single_digits}, eos={eos_id}, im_start={im_start_id}, "
        f"im_end={im_end_id}, think={think_start_id}/{think_end_id})"
    )


import os

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_tokenizer(args.model, args.out)
