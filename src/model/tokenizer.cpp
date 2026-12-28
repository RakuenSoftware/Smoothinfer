#include "model/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <queue>

namespace si {

namespace {

// SentencePiece space prefix U+2581 ("▁") in UTF-8
constexpr std::string_view kSpmSpace = "\xE2\x96\x81";
// GPT-2 byte-level space U+0120 ("Ġ") in UTF-8
constexpr std::string_view kGpt2Space = "\xC4\xA0";
// GPT-2 byte-level newline U+010A ("Ċ") in UTF-8
constexpr std::string_view kGpt2Newline = "\xC4\x8A";

std::size_t utf8_char_len(unsigned char c) noexcept {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

// Complete standard 256-entry GPT-2 / HuggingFace ByteLevel bijection.
struct Gpt2ByteCodec {
    std::array<std::string, 256> b2u;
    std::array<int16_t, 0x144> u2b;

    Gpt2ByteCodec() {
        u2b.fill(-1);
        auto is_direct = [](uint32_t b) noexcept {
            return (b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) || (b >= 0xAEu && b <= 0xFFu);
        };
        uint32_t extra = 0x100u;
        for (uint32_t b = 0; b < 256u; ++b) {
            const uint32_t cp = is_direct(b) ? b : extra++;
            u2b[cp] = static_cast<int16_t>(b);
            if (cp < 0x80u) {
                b2u[b].assign(1, static_cast<char>(cp));
            } else {
                char buf[2] = {
                    static_cast<char>(0xC0u | (cp >> 6)),
                    static_cast<char>(0x80u | (cp & 0x3Fu)),
                };
                b2u[b].assign(buf, 2);
            }
        }
    }
};

const Gpt2ByteCodec& gpt2_codec() {
    static const Gpt2ByteCodec codec;
    return codec;
}

std::string gpt2_bytes_to_unicode(std::string_view in) {
    const auto& c = gpt2_codec();
    std::string out;
    out.reserve(in.size() + in.size() / 4);
    for (unsigned char b : in) out.append(c.b2u[b]);
    return out;
}

std::string gpt2_unicode_to_bytes(std::string_view in) {
    const auto& c = gpt2_codec();
    std::string out;
    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size();) {
        const unsigned char b0 = static_cast<unsigned char>(in[i]);
        uint32_t cp = 0;
        std::size_t len = 1;
        if ((b0 & 0x80u) == 0u) {
            cp = b0;
            len = 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < in.size()) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(in[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < in.size()) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(in[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(in[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < in.size()) {
            cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<unsigned char>(in[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(in[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(in[i + 3]) & 0x3Fu);
            len = 4;
        } else {
            out.push_back(in[i]);
            ++i;
            continue;
        }
        if (cp < c.u2b.size() && c.u2b[cp] >= 0) {
            out.push_back(static_cast<char>(c.u2b[cp]));
        } else {
            out.append(in.substr(i, len));
        }
        i += len;
    }
    return out;
}

std::string replace_all(std::string_view in, std::string_view from, std::string_view to) {
    std::string out;
    out.reserve(in.size());
    std::size_t pos = 0;
    while (pos < in.size()) {
        const std::size_t found = in.find(from, pos);
        if (found == std::string_view::npos) {
            out.append(in.substr(pos));
            break;
        }
        out.append(in.substr(pos, found - pos));
        out.append(to);
        pos = found + from.size();
    }
    return out;
}

} // namespace

Tokenizer::Tokenizer(const TokenizerSpec& spec)
    : model_type_(spec.model_type),
      vocab_(spec.vocab),
      scores_(spec.scores),
      bos_id_(spec.bos_id),
      eos_id_(spec.eos_id),
      byte_level_bpe_(spec.byte_level_bpe),
      spm_space_bpe_(spec.spm_space_bpe),
      add_space_prefix_(spec.add_space_prefix >= 0 ? (spec.add_space_prefix != 0) : (spec.model_type == "unigram")) {
    piece_to_id_.reserve(vocab_.size());
    for (std::size_t i = 0; i < vocab_.size(); ++i) {
        if (!vocab_[i].empty()) {
            piece_to_id_.emplace(vocab_[i], static_cast<int32_t>(i));
        }
    }
    merge_rank_.reserve(spec.merges.size());
    for (std::size_t i = 0; i < spec.merges.size(); ++i) {
        merge_rank_.emplace(spec.merges[i], static_cast<uint32_t>(i));
    }
    // Auto-detect GPT-2 byte-level BPE ("Ġ") or SentencePiece-space BPE ("▁", e.g. Gemma 4).
    // Never override an explicit spm_space_bpe_ (multilingual SPM vocabs like Gemma 4 include 'Ġ' as a Latin letter!).
    if (!byte_level_bpe_ && !spm_space_bpe_ && model_type_ == "bpe") {
        if (piece_to_id_.count(std::string(kGpt2Space) + "the") > 0) {
            byte_level_bpe_ = true;
        } else if (piece_to_id_.count(std::string(kSpmSpace) + "the") > 0 ||
                   piece_to_id_.count(std::string(kSpmSpace)) > 0) {
            spm_space_bpe_ = true;
        } else if (piece_to_id_.count(std::string(kGpt2Space)) > 0) {
            byte_level_bpe_ = true;
        }
    }
    // Collect control/chat special tokens (longest first) so chat templates split cleanly before BPE.
    auto is_special_piece = [](const std::string& p) -> bool {
        if (p.size() < 3) return false;
        if (p.front() == '<' && p.back() == '>') {
            if (p.size() >= 4 && p[1] == '|' && p[p.size() - 2] == '|') return true;
            return p == "<s>" || p == "</s>" || p == "<bos>" || p == "<eos>" ||
                   p == "<think>" || p == "</think>" || p == "<start_of_turn>" || p == "<end_of_turn>" ||
                   p == "<|turn>" || p == "<turn|>" || p == "<|thought>" || p == "<thought|>" ||
                   p == "<|channel>" || p == "<channel|>" ||
                   p == "<|tool_call>" || p == "<tool_call|>" || p == "<|tool_response>" || p == "<tool_response|>";
        }
        if (p.front() == '[' && p.back() == ']') {
            return p == "[INST]" || p == "[/INST]" ||
                   p == "[SYSTEM_PROMPT]" || p == "[/SYSTEM_PROMPT]" ||
                   p == "[THINK]" || p == "[/THINK]" ||
                   p == "[AVAILABLE_TOOLS]" || p == "[/AVAILABLE_TOOLS]" ||
                   p == "[TOOL_CALLS]" || p == "[TOOL_RESULTS]" || p == "[/TOOL_RESULTS]" ||
                   p == "[CLS]" || p == "[SEP]" || p == "[PAD]" || p == "[UNK]" || p == "[MASK]";
        }
        return false;
    };
    auto register_special = [&](int32_t id) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab_.size()) return;
        const std::string& p = vocab_[static_cast<std::size_t>(id)];
        if (p.empty()) return;
        if (special_id_set_.insert(id).second) {
            special_tokens_.emplace_back(p, id);
            if (special_first_chars_.find(p.front()) == std::string::npos) {
                special_first_chars_.push_back(p.front());
            }
        }
    };
    for (int32_t sid : spec.special_token_ids) {
        register_special(sid);
    }
    for (std::size_t i = 0; i < vocab_.size(); ++i) {
        if (is_special_piece(vocab_[i])) {
            register_special(static_cast<int32_t>(i));
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

std::vector<int32_t> Tokenizer::encode_bpe(std::string_view text) const {
    std::string norm;
    if (byte_level_bpe_) {
        norm = gpt2_bytes_to_unicode(text);
    } else if (spm_space_bpe_) {
        if (add_space_prefix_ && !text.empty() && text.front() != ' ') {
            norm.append(kSpmSpace);
        }
        norm.append(replace_all(text, " ", kSpmSpace));
    } else {
        norm = std::string(text);
    }

    // Split into initial symbols: single bytes for rank-only byte BPE (Tiktoken/Tekken),
    // or UTF-8 codepoints for explicit-merges / GPT-2 byte-level BPE.
    const bool use_rank_bpe = merge_rank_.empty();
    std::vector<std::string> symbols;
    if (use_rank_bpe && !byte_level_bpe_ && !spm_space_bpe_) {
        symbols.reserve(norm.size());
        for (char c : norm) symbols.emplace_back(1, c);
    } else {
        for (std::size_t i = 0; i < norm.size();) {
            const std::size_t len = std::min(utf8_char_len(static_cast<unsigned char>(norm[i])),
                                             norm.size() - i);
            symbols.emplace_back(norm.substr(i, len));
            i += len;
        }
    }

    // Iteratively apply highest-priority (lowest-rank, leftmost on tie) BPE merge
    // in O(N log N) via doubly-linked symbol list + lazy min-heap (bit-identical to O(N^2) scan).
    const std::size_t n = symbols.size();
    if (n >= 2) {
        std::vector<int32_t> prev(n), next(n);
        std::vector<uint32_t> ver(n, 0);
        std::vector<uint8_t> alive(n, 1);
        for (std::size_t i = 0; i < n; ++i) {
            prev[i] = static_cast<int32_t>(i) - 1;
            next[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
        }

        struct MergeCand {
            uint32_t rank;
            uint32_t left;
            uint32_t right;
            uint32_t lver;
            uint32_t rver;
            bool operator>(const MergeCand& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> heap;
        std::string key;
        key.reserve(64);

        auto push_pair = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            if (!use_rank_bpe) {
                key.assign(symbols[static_cast<std::size_t>(l)]);
                key.push_back(' ');
                key.append(symbols[static_cast<std::size_t>(r)]);
                auto it = merge_rank_.find(key);
                if (it != merge_rank_.end()) {
                    heap.push(MergeCand{it->second, static_cast<uint32_t>(l), static_cast<uint32_t>(r),
                                        ver[static_cast<std::size_t>(l)], ver[static_cast<std::size_t>(r)]});
                }
            } else {
                key.assign(symbols[static_cast<std::size_t>(l)]);
                key.append(symbols[static_cast<std::size_t>(r)]);
                auto it = piece_to_id_.find(key);
                if (it != piece_to_id_.end() && it->second >= 0 && special_id_set_.count(it->second) == 0) {
                    heap.push(MergeCand{static_cast<uint32_t>(it->second), static_cast<uint32_t>(l),
                                        static_cast<uint32_t>(r),
                                        ver[static_cast<std::size_t>(l)], ver[static_cast<std::size_t>(r)]});
                }
            }
        };

        for (std::size_t i = 0; i + 1 < n; ++i) {
            push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
        }

        while (!heap.empty()) {
            const MergeCand c = heap.top();
            heap.pop();
            if (!alive[c.left] || !alive[c.right] ||
                next[c.left] != static_cast<int32_t>(c.right) ||
                ver[c.left] != c.lver || ver[c.right] != c.rver) {
                continue;
            }
            symbols[c.left].append(symbols[c.right]);
            alive[c.right] = 0;
            ++ver[c.left];
            const int32_t rr = next[c.right];
            next[c.left] = rr;
            if (rr >= 0) prev[static_cast<std::size_t>(rr)] = static_cast<int32_t>(c.left);
            push_pair(prev[c.left], static_cast<int32_t>(c.left));
            push_pair(static_cast<int32_t>(c.left), rr);
        }

        std::vector<std::string> merged;
        merged.reserve(n);
        for (int32_t i = 0; i >= 0; i = next[static_cast<std::size_t>(i)]) {
            merged.push_back(std::move(symbols[static_cast<std::size_t>(i)]));
        }
        symbols = std::move(merged);
    }

    std::vector<int32_t> ids;
    ids.reserve(symbols.size());
    for (const auto& sym : symbols) {
        auto it = piece_to_id_.find(sym);
        if (it != piece_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte-level fallback (<0xXX> or raw byte token)
            for (unsigned char b : sym) {
                char hex_tok[8];
                std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", b);
                auto bt = piece_to_id_.find(hex_tok);
                if (bt != piece_to_id_.end()) {
                    ids.push_back(bt->second);
                } else {
                    std::string single(1, static_cast<char>(b));
                    auto st = piece_to_id_.find(single);
                    if (st != piece_to_id_.end()) ids.push_back(st->second);
                }
            }
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode_unigram(std::string_view text) const {
    // SentencePiece-style: prepend "▁" and replace spaces with "▁".
    std::string norm;
    if (add_space_prefix_ && !text.empty() && text.front() != ' ') {
        norm.append(kSpmSpace);
    }
    norm.append(replace_all(text, " ", kSpmSpace));

    // Greedy/DP highest-score segmentation over vocabulary.
    const std::size_t n = norm.size();
    std::vector<float> best_score(n + 1, -std::numeric_limits<float>::infinity());
    std::vector<int32_t> best_tok(n + 1, -1);
    std::vector<std::size_t> best_prev(n + 1, 0);
    best_score[0] = 0.0f;

    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(best_score[i])) continue;
        const std::size_t max_len = std::min<std::size_t>(32, n - i);
        bool matched_any = false;
        for (std::size_t len = 1; len <= max_len; ++len) {
            const std::string sub = norm.substr(i, len);
            auto it = piece_to_id_.find(sub);
            if (it != piece_to_id_.end()) {
                matched_any = true;
                const int32_t id = it->second;
                const float sc = (static_cast<std::size_t>(id) < scores_.size()) ? scores_[id] : -1.0f;
                const float cand = best_score[i] + sc;
                if (cand > best_score[i + len]) {
                    best_score[i + len] = cand;
                    best_tok[i + len] = id;
                    best_prev[i + len] = i;
                }
            }
        }
        if (!matched_any) {
            // Byte fallback
            const unsigned char b = static_cast<unsigned char>(norm[i]);
            char hex_tok[8];
            std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", b);
            auto bt = piece_to_id_.find(hex_tok);
            const int32_t id = (bt != piece_to_id_.end()) ? bt->second : 0;
            const float cand = best_score[i] - 20.0f;
            if (cand > best_score[i + 1]) {
                best_score[i + 1] = cand;
                best_tok[i + 1] = id;
                best_prev[i + 1] = i;
            }
        }
    }

    std::vector<int32_t> ids;
    for (std::size_t cur = n; cur > 0;) {
        if (best_tok[cur] >= 0) ids.push_back(best_tok[cur]);
        if (best_prev[cur] >= cur) break;
        cur = best_prev[cur];
    }
    std::reverse(ids.begin(), ids.end());
    return ids;
}

int32_t Tokenizer::token_to_id(std::string_view piece) const noexcept {
    if (piece.empty()) return -1;
    auto it = piece_to_id_.find(std::string(piece));
    if (it != piece_to_id_.end()) return it->second;
    for (const auto& [tok, id] : special_tokens_) {
        if (tok == piece) return id;
    }
    return -1;
}

std::vector<int32_t> Tokenizer::encode_wordpiece(std::string_view text) const {
    std::vector<int32_t> ids;
    const int32_t unk_id = [&]() -> int32_t {
        if (auto it = piece_to_id_.find("[UNK]"); it != piece_to_id_.end()) return it->second;
        if (auto it = piece_to_id_.find("<unk>"); it != piece_to_id_.end()) return it->second;
        return 0;
    }();
    auto is_punct = [](unsigned char c) noexcept {
        return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
    };
    const bool do_lower = (piece_to_id_.find("The") == piece_to_id_.end() && piece_to_id_.find("the") != piece_to_id_.end());
    std::vector<std::string> words;
    std::string cur;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c <= 32) {
            if (!cur.empty()) { words.push_back(std::move(cur)); cur.clear(); }
        } else if (is_punct(c)) {
            if (!cur.empty()) { words.push_back(std::move(cur)); cur.clear(); }
            words.emplace_back(1, static_cast<char>(c));
        } else {
            const char ch = (do_lower && c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
            cur.push_back(ch);
        }
    }
    if (!cur.empty()) words.push_back(std::move(cur));

    for (const std::string& w : words) {
        if (auto exact = piece_to_id_.find(w); exact != piece_to_id_.end()) {
            ids.push_back(exact->second);
            continue;
        }
        std::size_t start = 0;
        std::vector<int32_t> sub_ids;
        bool bad = false;
        while (start < w.size()) {
            std::size_t end = w.size();
            int32_t found_id = -1;
            while (end > start) {
                std::string cand = (start > 0 ? "##" : "") + w.substr(start, end - start);
                auto it = piece_to_id_.find(cand);
                if (it != piece_to_id_.end()) {
                    found_id = it->second;
                    break;
                }
                --end;
            }
            if (found_id < 0) { bad = true; break; }
            sub_ids.push_back(found_id);
            start = end;
        }
        if (bad) ids.push_back(unk_id);
        else ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> out;
    bool text_starts_with_bos = false;
    if (add_bos && bos_id_ >= 0 && static_cast<std::size_t>(bos_id_) < vocab_.size()) {
        const std::string& bos_str = vocab_[static_cast<std::size_t>(bos_id_)];
        if (!bos_str.empty() && text.starts_with(bos_str)) {
            for (const auto& [tok, id] : special_tokens_) {
                if (id == bos_id_ && tok == bos_str) {
                    text_starts_with_bos = true;
                    break;
                }
            }
        }
    }
    if (add_bos && bos_id_ >= 0 && !text_starts_with_bos) {
        out.push_back(bos_id_);
    }
    if (text.empty()) return out;

    auto encode_chunk = [&](std::string_view chunk) {
        if (chunk.empty()) return;
        auto body = (model_type_ == "wordpiece") ? encode_wordpiece(chunk)
                  : (model_type_ == "unigram")   ? encode_unigram(chunk)
                                                 : encode_bpe(chunk);
        out.insert(out.end(), body.begin(), body.end());
    };

    if (special_tokens_.empty() || special_first_chars_.empty() ||
        text.find_first_of(special_first_chars_) == std::string_view::npos) {
        encode_chunk(text);
        return out;
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t best_pos = std::string_view::npos;
        std::size_t best_len = 0;
        int32_t best_id = -1;
        const std::size_t delim = text.find_first_of(special_first_chars_, pos);
        if (delim != std::string_view::npos) {
            // Find earliest special token occurrence starting at or after delim (supports both <...> and [...]).
            for (const auto& [tok, id] : special_tokens_) {
                const std::size_t f = text.find(tok, delim);
                if (f != std::string_view::npos &&
                    (f < best_pos || (f == best_pos && tok.size() > best_len))) {
                    best_pos = f;
                    best_len = tok.size();
                    best_id = id;
                }
            }
        }
        if (best_pos == std::string_view::npos) {
            encode_chunk(text.substr(pos));
            break;
        }
        encode_chunk(text.substr(pos, best_pos - pos));
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= vocab_.size()) return "";
    const std::string& p = vocab_[static_cast<std::size_t>(id)];
    if (p.size() == 6 && p.starts_with("<0x") && p.back() == '>') {
        unsigned int byte_val = 0;
        if (std::sscanf(p.c_str(), "<0x%02X>", &byte_val) == 1) {
            return std::string(1, static_cast<char>(byte_val));
        }
    }
    if (special_id_set_.count(id) > 0) {
        return p;
    }
    if (byte_level_bpe_) {
        return gpt2_unicode_to_bytes(p);
    }
    std::string s = replace_all(p, kSpmSpace, " ");
    if (!spm_space_bpe_) {
        s = replace_all(s, kGpt2Space, " ");
        s = replace_all(s, kGpt2Newline, "\n");
    }
    return s;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id == bos_id_ || id == eos_id_) continue;
        out += decode_token(id);
    }
    if (add_space_prefix_ && !out.empty() && out.front() == ' ') {
        out.erase(out.begin());
    }
    return out;
}

} // namespace si
