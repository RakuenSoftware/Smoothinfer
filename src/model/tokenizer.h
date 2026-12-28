#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "model/model_config.h"

namespace si {

class Tokenizer {
public:
    Tokenizer() = default;
    explicit Tokenizer(const TokenizerSpec& spec);

    bool valid() const noexcept { return !vocab_.empty(); }
    std::size_t vocab_size() const noexcept { return vocab_.size(); }
    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }

    std::vector<int32_t> encode(std::string_view text, bool add_bos = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;
    int32_t token_to_id(std::string_view piece) const noexcept;

private:
    std::vector<int32_t> encode_bpe(std::string_view text) const;
    std::vector<int32_t> encode_unigram(std::string_view text) const;
    std::vector<int32_t> encode_wordpiece(std::string_view text) const;

    std::string model_type_ = "bpe";
    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, uint32_t> merge_rank_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::unordered_set<int32_t> special_id_set_;
    std::string special_first_chars_;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    bool byte_level_bpe_ = false;
    bool spm_space_bpe_ = false;
    bool add_space_prefix_ = false;
};

} // namespace si
