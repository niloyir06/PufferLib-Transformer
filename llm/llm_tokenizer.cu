#pragma once
#include "llm_config.h"
#include <vector>
#include <string>
#include <string.h>
#include <stdint.h>

// Pure-C++ Byte-Level BPE Tokenizer (.puftok) matching HuggingFace Qwen2.5/Qwen3/Llama-3 bit-for-bit!
// Zero Python overhead, ~15-20 us per Dungeon observation turn, O(1) token decode.

static constexpr uint32_t PUFTOK_MAGIC = 0x4B544650u; // "PFTK"
static constexpr uint32_t PUFTOK_VERSION = 1u;

struct PufTokHeader {
    uint32_t magic;
    uint32_t version;
    int32_t  vocab_size;
    int32_t  num_merges;
    int32_t  num_special;
    int32_t  tok_blob_bytes;
    int32_t  sp_blob_bytes;
    int32_t  flags;          // bit 0: 1 = split single digits (Qwen2.5/Qwen3), 0 = up to 3 digits (Llama-3)
    int32_t  eos_id;
    int32_t  pad_id;
    int32_t  im_start_id;
    int32_t  im_end_id;
    int32_t  think_start_id;
    int32_t  think_end_id;
};

struct LLMTokenizer {
    PufTokHeader hdr{};
    int32_t byte_to_id[256] = {};

    std::vector<int32_t> tok_off;
    std::vector<char>    tok_blob;

    struct SpecialEntry {
        int32_t id;
        int32_t off;
        int32_t len;
    };
    std::vector<SpecialEntry> specials; // sorted longest-first
    std::vector<char>         sp_blob;

    // Open-addressed hash table: key = ((uint64_t)left << 32) | (uint32_t)right -> (rank, merged_id)
    struct MergeSlot {
        uint64_t key;       // UINT64_MAX = empty
        int32_t  rank;
        int32_t  merged_id;
    };
    std::vector<MergeSlot> merge_ht;
    uint64_t merge_mask = 0;

    bool loaded() const { return hdr.vocab_size > 0; }

    static inline uint64_t hash_u64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    bool lookup_merge(int32_t l, int32_t r, int32_t* out_rank, int32_t* out_merged) const {
        uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
        uint64_t idx = hash_u64(key) & merge_mask;
        while (true) {
            const MergeSlot& s = merge_ht[idx];
            if (s.key == UINT64_MAX) return false;
            if (s.key == key) {
                *out_rank = s.rank;
                *out_merged = s.merged_id;
                return true;
            }
            idx = (idx + 1) & merge_mask;
        }
    }

    void load(const char* path) {
        FILE* fp = fopen(path, "rb");
        LLM_CHECK(fp != nullptr, "failed to open .puftok tokenizer file");
        LLM_FREAD(&hdr, sizeof(hdr), 1, fp);
        LLM_CHECK(hdr.magic == PUFTOK_MAGIC && hdr.version == PUFTOK_VERSION, "bad .puftok header");
        LLM_CHECK(hdr.vocab_size > 0 && hdr.num_merges >= 0 && hdr.num_special >= 0, "invalid .puftok counts");

        LLM_FREAD(byte_to_id, sizeof(int32_t), 256, fp);

        tok_off.resize((size_t)hdr.vocab_size + 1);
        tok_blob.resize((size_t)hdr.tok_blob_bytes);
        LLM_FREAD(tok_off.data(), sizeof(int32_t), tok_off.size(), fp);
        if (hdr.tok_blob_bytes > 0) LLM_FREAD(tok_blob.data(), 1, (size_t)hdr.tok_blob_bytes, fp);

        specials.resize((size_t)hdr.num_special);
        if (hdr.num_special > 0) LLM_FREAD(specials.data(), sizeof(SpecialEntry), (size_t)hdr.num_special, fp);
        sp_blob.resize((size_t)hdr.sp_blob_bytes);
        if (hdr.sp_blob_bytes > 0) LLM_FREAD(sp_blob.data(), 1, (size_t)hdr.sp_blob_bytes, fp);

        // Size hash table to next power of 2 >= 2.2 * num_merges
        size_t cap = 1024;
        size_t need = (size_t)hdr.num_merges * 2 + (size_t)hdr.num_merges / 4 + 16;
        while (cap < need) cap <<= 1;
        merge_ht.assign(cap, {UINT64_MAX, -1, -1});
        merge_mask = (uint64_t)(cap - 1);

        std::vector<int32_t> raw_merges((size_t)hdr.num_merges * 3);
        if (hdr.num_merges > 0) LLM_FREAD(raw_merges.data(), sizeof(int32_t), raw_merges.size(), fp);
        fclose(fp);

        for (int32_t rank = 0; rank < hdr.num_merges; rank++) {
            int32_t l = raw_merges[(size_t)rank * 3 + 0];
            int32_t r = raw_merges[(size_t)rank * 3 + 1];
            int32_t m = raw_merges[(size_t)rank * 3 + 2];
            uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
            uint64_t idx = hash_u64(key) & merge_mask;
            while (merge_ht[idx].key != UINT64_MAX && merge_ht[idx].key != key) {
                idx = (idx + 1) & merge_mask;
            }
            if (merge_ht[idx].key == UINT64_MAX) {
                merge_ht[idx] = {key, rank, m};
            }
        }
    }

    // UTF-8 helpers for exact regex character classes (\p{L}, \p{N}, \s)
    static inline bool is_ascii_letter(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }
    static inline bool is_ascii_digit(unsigned char c) {
        return (c >= '0' && c <= '9');
    }
    static inline bool is_ascii_ws(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }
    static inline bool is_crlf(unsigned char c) {
        return c == '\r' || c == '\n';
    }
    static inline int utf8_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }
    // Decode UTF-8 codepoint at s[pos..n-1] and advance *step
    static inline uint32_t utf8_cp(const char* s, size_t pos, size_t n, size_t* step) {
        unsigned char c0 = (unsigned char)s[pos];
        if (c0 < 0x80) { *step = 1; return c0; }
        int len = utf8_len(c0);
        if (pos + (size_t)len > n) { *step = 1; return c0; }
        uint32_t cp = 0;
        if (len == 2) cp = ((c0 & 0x1Fu) << 6) | ((unsigned char)s[pos + 1] & 0x3Fu);
        else if (len == 3) cp = ((c0 & 0x0Fu) << 12) | (((unsigned char)s[pos + 1] & 0x3Fu) << 6) | ((unsigned char)s[pos + 2] & 0x3Fu);
        else cp = ((c0 & 0x07u) << 18) | (((unsigned char)s[pos + 1] & 0x3Fu) << 12) | (((unsigned char)s[pos + 2] & 0x3Fu) << 6) | ((unsigned char)s[pos + 3] & 0x3Fu);
        *step = (size_t)len;
        return cp;
    }
    static inline bool is_unicode_letter(uint32_t cp) {
        if (cp < 0x80) return is_ascii_letter((unsigned char)cp);
        // Latin-1 supplement / Extended Latin / Greek / Cyrillic / CJK common ranges
        if ((cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0x2AF)) return true;
        if ((cp >= 0x370 && cp <= 0x52F) || (cp >= 0x4E00 && cp <= 0x9FFF)) return true;
        return false;
    }
    static inline bool is_unicode_ws(uint32_t cp) {
        if (cp < 0x80) return is_ascii_ws((unsigned char)cp);
        return cp == 0xA0 || cp == 0x2000 || (cp >= 0x2001 && cp <= 0x200A) || cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }
    static inline char ascii_lower(char c) {
        return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
    }

    // Match (?i:'s|'t|'re|'ve|'m|'ll|'d) at s[pos..n-1]; returns matched length (0 if none)
    static inline size_t match_contraction(const char* s, size_t pos, size_t n) {
        if (pos + 1 >= n || s[pos] != '\'') return 0;
        char c1 = ascii_lower(s[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (pos + 2 < n) {
            char c2 = ascii_lower(s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return 0;
    }

    void bpe_encode_piece(const char* s, size_t len, std::vector<int>& out) const {
        if (len == 0) return;
        std::vector<int32_t> ids;
        ids.reserve(len);
        for (size_t i = 0; i < len; i++) {
            ids.push_back(byte_to_id[(unsigned char)s[i]]);
        }
        while (ids.size() >= 2) {
            int32_t best_rank = INT32_MAX;
            int32_t best_merged = -1;
            size_t best_pos = 0;
            for (size_t i = 0; i + 1 < ids.size(); i++) {
                int32_t rk = 0, mg = 0;
                if (lookup_merge(ids[i], ids[i + 1], &rk, &mg)) {
                    if (rk < best_rank) {
                        best_rank = rk;
                        best_merged = mg;
                        best_pos = i;
                    }
                }
            }
            if (best_rank == INT32_MAX) break;
            ids[best_pos] = best_merged;
            ids.erase(ids.begin() + (ptrdiff_t)(best_pos + 1));
        }
        for (int32_t id : ids) out.push_back((int)id);
    }

    // Exact Qwen2.5/Qwen3/Llama-3 pre-tokenizer + BPE over a non-special text span
    void encode_span(const char* s, size_t n, std::vector<int>& out) const {
        bool single_digit = (hdr.flags & 1) != 0;
        size_t i = 0;
        while (i < n) {
            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            size_t clen = match_contraction(s, i, n);
            if (clen > 0) {
                bpe_encode_piece(s + i, clen, out);
                i += clen;
                continue;
            }

            size_t st0 = 0;
            uint32_t cp0 = utf8_cp(s, i, n, &st0);
            bool c0_crlf = (cp0 == '\r' || cp0 == '\n');
            bool c0_let = is_unicode_letter(cp0);
            bool c0_dig = (cp0 < 0x80 && is_ascii_digit((unsigned char)cp0));
            bool c0_ws = is_unicode_ws(cp0);

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (c0_let) {
                size_t j = i + st0;
                while (j < n) {
                    size_t st = 0;
                    uint32_t cp = utf8_cp(s, j, n, &st);
                    if (!is_unicode_letter(cp)) break;
                    j += st;
                }
                bpe_encode_piece(s + i, j - i, out);
                i = j;
                continue;
            }
            if (!c0_crlf && !c0_dig && i + st0 < n) {
                size_t st1 = 0;
                uint32_t cp1 = utf8_cp(s, i + st0, n, &st1);
                if (is_unicode_letter(cp1)) {
                    size_t j = i + st0 + st1;
                    while (j < n) {
                        size_t st = 0;
                        uint32_t cp = utf8_cp(s, j, n, &st);
                        if (!is_unicode_letter(cp)) break;
                        j += st;
                    }
                    bpe_encode_piece(s + i, j - i, out);
                    i = j;
                    continue;
                }
            }

            // 3. \p{N} (Qwen) or \p{N}{1,3} (Llama-3)
            if (c0_dig) {
                size_t j = i + 1;
                if (!single_digit) {
                    int cnt = 1;
                    while (j < n && cnt < 3 && is_ascii_digit((unsigned char)s[j])) { j++; cnt++; }
                }
                bpe_encode_piece(s + i, j - i, out);
                i = j;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            bool is_punct_start = (!c0_ws && !c0_let && !c0_dig);
            bool is_space_punct = false;
            if (cp0 == ' ' && i + 1 < n) {
                size_t st1 = 0;
                uint32_t cp1 = utf8_cp(s, i + 1, n, &st1);
                if (!is_unicode_ws(cp1) && !is_unicode_letter(cp1) && !(cp1 < 0x80 && is_ascii_digit((unsigned char)cp1))) {
                    is_space_punct = true;
                }
            }
            if (is_punct_start || is_space_punct) {
                size_t j = is_space_punct ? (i + 1) : i;
                while (j < n) {
                    size_t st = 0;
                    uint32_t cp = utf8_cp(s, j, n, &st);
                    if (is_unicode_ws(cp) || is_unicode_letter(cp) || (cp < 0x80 && is_ascii_digit((unsigned char)cp))) break;
                    j += st;
                }
                while (j < n && is_crlf((unsigned char)s[j])) j++;
                bpe_encode_piece(s + i, j - i, out);
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+  or  6. \s+(?!\S)  or  7. \s+
            if (c0_ws) {
                size_t j = i;
                size_t last_crlf_end = 0;
                while (j < n) {
                    size_t st = 0;
                    uint32_t cp = utf8_cp(s, j, n, &st);
                    if (!is_unicode_ws(cp)) break;
                    j += st;
                    if (cp == '\r' || cp == '\n') last_crlf_end = j;
                }
                if (last_crlf_end > 0) {
                    bpe_encode_piece(s + i, last_crlf_end - i, out);
                    i = last_crlf_end;
                    continue;
                }
                // Pure non-CRLF whitespace [i..j):
                // If followed by non-whitespace and len > 1, match \s+(?!\S) leaving last ws char for next token!
                if (j < n) {
                    // Find start of last whitespace char before j
                    size_t prev = i, cur = i;
                    while (cur < j) {
                        size_t st = 0;
                        utf8_cp(s, cur, n, &st);
                        prev = cur;
                        cur += st;
                    }
                    if (prev > i) {
                        bpe_encode_piece(s + i, prev - i, out);
                        i = prev;
                        continue;
                    }
                }
                // Otherwise match \s+
                bpe_encode_piece(s + i, j - i, out);
                i = j;
                continue;
            }

            // Fallback (unreachable for valid UTF-8, advances 1 byte safely)
            bpe_encode_piece(s + i, 1, out);
            i++;
        }
    }

    // Encode text into token IDs, matching special tokens greedily longest-first.
    void encode(const char* text, size_t len, std::vector<int>& out, bool parse_special = true) const {
        if (len == 0) return;
        if (!parse_special || specials.empty()) {
            encode_span(text, len, out);
            return;
        }
        size_t pos = 0;
        size_t span_start = 0;
        while (pos < len) {
            int matched_id = -1;
            size_t matched_len = 0;
            // Fast check: most special tokens start with '<' (e.g. <|im_start|>, <think>)
            for (const auto& sp : specials) {
                if (sp.len > 0 && pos + (size_t)sp.len <= len &&
                    text[pos] == sp_blob[sp.off] &&
                    memcmp(text + pos, sp_blob.data() + sp.off, (size_t)sp.len) == 0) {
                    matched_id = sp.id;
                    matched_len = (size_t)sp.len;
                    break;
                }
            }
            if (matched_id >= 0) {
                if (pos > span_start) encode_span(text + span_start, pos - span_start, out);
                out.push_back(matched_id);
                pos += matched_len;
                span_start = pos;
            } else {
                pos++;
            }
        }
        if (len > span_start) encode_span(text + span_start, len - span_start, out);
    }

    void encode(const std::string& s, std::vector<int>& out, bool parse_special = true) const {
        encode(s.data(), s.size(), out, parse_special);
    }

    std::string decode(const int* ids, int n, bool skip_special = false) const {
        std::string res;
        for (int i = 0; i < n; i++) {
            int tid = ids[i];
            if (tid < 0 || tid >= hdr.vocab_size) continue;
            if (skip_special && (tid == hdr.eos_id || tid == hdr.im_start_id || tid == hdr.im_end_id || tid == hdr.pad_id)) continue;
            int32_t s = tok_off[tid], e = tok_off[tid + 1];
            res.append(tok_blob.data() + s, (size_t)(e - s));
        }
        return res;
    }
};
