#include "model/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "core/json.h"
#include "core/log.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" little-endian

enum class GgufValType : uint32_t {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
};

struct MetaVal {
    std::variant<std::monostate, uint64_t, int64_t, double, bool, std::string,
                 std::vector<std::string>, std::vector<float>, std::vector<int64_t>>
        v;

    uint64_t as_u64(uint64_t def = 0) const noexcept {
        if (auto* p = std::get_if<uint64_t>(&v)) return *p;
        if (auto* p = std::get_if<int64_t>(&v)) return static_cast<uint64_t>(*p);
        if (auto* p = std::get_if<double>(&v)) return static_cast<uint64_t>(*p);
        return def;
    }
    int64_t as_i64(int64_t def = 0) const noexcept {
        if (auto* p = std::get_if<int64_t>(&v)) return *p;
        if (auto* p = std::get_if<uint64_t>(&v)) return static_cast<int64_t>(*p);
        if (auto* p = std::get_if<double>(&v)) return static_cast<int64_t>(*p);
        return def;
    }
    double as_f64(double def = 0.0) const noexcept {
        if (auto* p = std::get_if<double>(&v)) return *p;
        if (auto* p = std::get_if<uint64_t>(&v)) return static_cast<double>(*p);
        if (auto* p = std::get_if<int64_t>(&v)) return static_cast<double>(*p);
        return def;
    }
    bool as_bool(bool def = false) const noexcept {
        if (auto* p = std::get_if<bool>(&v)) return *p;
        if (auto* p = std::get_if<uint64_t>(&v)) return *p != 0;
        if (auto* p = std::get_if<int64_t>(&v)) return *p != 0;
        return def;
    }
    std::string as_str(const std::string& def = "") const {
        if (auto* p = std::get_if<std::string>(&v)) return *p;
        return def;
    }
};

class Cursor {
public:
    Cursor(const uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    std::size_t pos() const noexcept { return pos_; }
    std::size_t bytes_left() const noexcept { return size_ - pos_; }
    bool remaining(std::size_t n) const noexcept { return n <= size_ - pos_; }
    void set_v1(bool v1) noexcept { v1_ = v1; }
    bool is_v1() const noexcept { return v1_; }

    template <typename T>
    bool read(T& out) noexcept {
        if (!remaining(sizeof(T))) return false;
        std::memcpy(&out, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    bool read_count(uint64_t& out) noexcept {
        if (v1_) {
            uint32_t v32 = 0;
            if (!read(v32)) return false;
            out = v32;
            return true;
        }
        return read(out);
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read_count(len) || !remaining(static_cast<std::size_t>(len))) return false;
        out.assign(reinterpret_cast<const char*>(data_ + pos_), static_cast<std::size_t>(len));
        pos_ += static_cast<std::size_t>(len);
        return true;
    }

    bool skip(std::size_t n) noexcept {
        if (!remaining(n)) return false;
        pos_ += n;
        return true;
    }

private:
    const uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t pos_ = 0;
    bool v1_ = false;
};

bool skip_scalar(Cursor& cur, GgufValType t) {
    switch (t) {
        case GgufValType::Uint8:
        case GgufValType::Int8:
        case GgufValType::Bool:    return cur.skip(1);
        case GgufValType::Uint16:
        case GgufValType::Int16:   return cur.skip(2);
        case GgufValType::Uint32:
        case GgufValType::Int32:
        case GgufValType::Float32: return cur.skip(4);
        case GgufValType::Uint64:
        case GgufValType::Int64:
        case GgufValType::Float64: return cur.skip(8);
        case GgufValType::String: {
            uint64_t len = 0;
            return cur.read_count(len) && cur.skip(static_cast<std::size_t>(len));
        }
        default: return false;
    }
}

bool read_meta_value(Cursor& cur, GgufValType t, const std::string& key, MetaVal& out, int depth = 0) {
    if (depth > 8) return false;
    switch (t) {
        case GgufValType::Uint8:   { uint8_t x;  if (!cur.read(x)) return false; out.v = uint64_t{x}; return true; }
        case GgufValType::Int8:    { int8_t x;   if (!cur.read(x)) return false; out.v = int64_t{x}; return true; }
        case GgufValType::Uint16:  { uint16_t x; if (!cur.read(x)) return false; out.v = uint64_t{x}; return true; }
        case GgufValType::Int16:   { int16_t x;  if (!cur.read(x)) return false; out.v = int64_t{x}; return true; }
        case GgufValType::Uint32:  { uint32_t x; if (!cur.read(x)) return false; out.v = uint64_t{x}; return true; }
        case GgufValType::Int32:   { int32_t x;  if (!cur.read(x)) return false; out.v = int64_t{x}; return true; }
        case GgufValType::Uint64:  { uint64_t x; if (!cur.read(x)) return false; out.v = x; return true; }
        case GgufValType::Int64:   { int64_t x;  if (!cur.read(x)) return false; out.v = x; return true; }
        case GgufValType::Float32: { float x;    if (!cur.read(x)) return false; out.v = double{x}; return true; }
        case GgufValType::Float64: { double x;   if (!cur.read(x)) return false; out.v = x; return true; }
        case GgufValType::Bool:    { uint8_t x;  if (!cur.read(x)) return false; out.v = (x != 0); return true; }
        case GgufValType::String:  { std::string s; if (!cur.read_string(s)) return false; out.v = std::move(s); return true; }
        case GgufValType::Array: {
            uint32_t elem_type_raw = 0;
            uint64_t count = 0;
            if (!cur.read(elem_type_raw) || !cur.read_count(count)) return false;
            const auto elem_type = static_cast<GgufValType>(elem_type_raw);

            // Capture tokenizer arrays and small architecture schedule/PLE metadata arrays; skip unrelated large arrays.
            const bool keep_strings = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
            const bool keep_floats = (key == "tokenizer.ggml.scores" ||
                                      (count <= 4096 && key.find(".swiglu_clamp_exp") != std::string::npos));
            if (key == "tokenizer.ggml.token_type" &&
                (elem_type == GgufValType::Int32 || elem_type == GgufValType::Uint32)) {
                // Collect only CONTROL token IDs (LLAMA_TOKEN_TYPE_CONTROL == 3) to avoid retaining 256K ints.
                std::vector<int64_t> ctrl_ids;
                for (uint64_t i = 0; i < count; ++i) {
                    int32_t tt = 0;
                    if (!cur.read(tt)) return false;
                    if (tt == 3) ctrl_ids.push_back(static_cast<int64_t>(i));
                }
                out.v = std::move(ctrl_ids);
                return true;
            }
            const bool keep_ints =
                ((count <= 2000000) && key.find(".engram.token_map") != std::string::npos) ||
                ((count <= 4096) &&
                 (key == "tokenizer.ggml.eos_token_id" ||
                  key == "tokenizer.ggml.eog_token_id" ||
                  key == "tokenizer.ggml.eog_token_ids" ||
                  key.find(".ple.") != std::string::npos ||
                  key.find(".recurrent_layers") != std::string::npos ||
                  key.find(".compress_ratios") != std::string::npos ||
                  key.find(".attention.head_count") != std::string::npos ||
                  key.find(".indexer.types") != std::string::npos ||
                  key.find(".sliding_window_pattern") != std::string::npos ||
                  key.find(".feed_forward_length") != std::string::npos ||
                  key.find(".expert_feed_forward_length") != std::string::npos));

            if (keep_strings && elem_type == GgufValType::String) {
                if (count > cur.bytes_left() / 8u) return false;
                std::vector<std::string> arr;
                arr.reserve(static_cast<std::size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    std::string s;
                    if (!cur.read_string(s)) return false;
                    arr.push_back(std::move(s));
                }
                out.v = std::move(arr);
                return true;
            }
            if (keep_floats && elem_type == GgufValType::Float32) {
                if (count > cur.bytes_left() / 4u) return false;
                std::vector<float> arr;
                arr.reserve(static_cast<std::size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    float f = 0.0f;
                    if (!cur.read(f)) return false;
                    arr.push_back(f);
                }
                out.v = std::move(arr);
                return true;
            }
            if (keep_ints &&
                (elem_type == GgufValType::Bool || elem_type == GgufValType::Uint8 ||
                 elem_type == GgufValType::Int8 || elem_type == GgufValType::Uint16 ||
                 elem_type == GgufValType::Int16 || elem_type == GgufValType::Uint32 ||
                 elem_type == GgufValType::Int32 || elem_type == GgufValType::Uint64 ||
                 elem_type == GgufValType::Int64)) {
                if (count > cur.bytes_left()) return false;
                std::vector<int64_t> arr;
                arr.reserve(static_cast<std::size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    MetaVal elem;
                    if (!read_meta_value(cur, elem_type, "", elem, depth + 1)) return false;
                    if (elem_type == GgufValType::Bool) {
                        arr.push_back(elem.as_bool(false) ? 1 : 0);
                    } else {
                        arr.push_back(elem.as_i64(0));
                    }
                }
                out.v = std::move(arr);
                return true;
            }
            if (count > cur.bytes_left()) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (elem_type == GgufValType::Array) {
                    MetaVal dummy;
                    if (!read_meta_value(cur, elem_type, "", dummy, depth + 1)) return false;
                } else {
                    if (!skip_scalar(cur, elem_type)) return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

std::vector<std::string> discover_gguf_shards(const std::string& path) {
    // Pattern: <prefix>-00001-of-0000N.gguf
    const std::string marker = "-of-";
    const auto pos = path.rfind(marker);
    if (pos == std::string::npos || pos < 6 || !path.ends_with(".gguf")) {
        return {path};
    }
    const std::string count_str = path.substr(pos + marker.size(), path.size() - pos - marker.size() - 5);
    int total = 0;
    try {
        total = std::stoi(count_str);
    } catch (...) {
        return {path};
    }
    if (total <= 1 || total > 128) return {path};
    const std::string prefix = path.substr(0, pos - 5);
    std::vector<std::string> shards;
    for (int i = 1; i <= total; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%05d-of-%05d.gguf", i, total);
        std::string cand = prefix + buf;
        if (fs::exists(cand)) shards.push_back(std::move(cand));
    }
    return shards.empty() ? std::vector<std::string>{path} : shards;
}

void populate_config_from_meta_map(const std::unordered_map<std::string, MetaVal>& meta,
                                   const ModelArchive* archive,
                                   ModelConfig& cfg,
                                   TokenizerSpec& tok) {
    auto get_u32 = [&](const std::string& k, uint32_t def) -> uint32_t {
        auto it = meta.find(k);
        return it == meta.end() ? def : static_cast<uint32_t>(it->second.as_u64(def));
    };
    auto get_f32 = [&](const std::string& k, float def) -> float {
        auto it = meta.find(k);
        return it == meta.end() ? def : static_cast<float>(it->second.as_f64(def));
    };

    if (auto it = meta.find("general.architecture"); it != meta.end()) {
        cfg.arch = it->second.as_str("llama");
    }
    if (auto it = meta.find("general.name"); it != meta.end()) {
        cfg.name = it->second.as_str();
    }

    const std::string& p = cfg.arch;
    const uint32_t raw_blocks = get_u32(p + ".block_count", 0);
    cfg.nextn_predict_layers = get_u32(p + ".nextn_predict_layers", 0);
    cfg.num_layers = (cfg.nextn_predict_layers > 0 && raw_blocks > cfg.nextn_predict_layers)
                         ? (raw_blocks - cfg.nextn_predict_layers)
                         : raw_blocks;
    cfg.hidden_size = get_u32(p + ".embedding_length", 0);
    cfg.intermediate_size = get_u32(p + ".feed_forward_length", 0);
    if (auto it = meta.find(p + ".feed_forward_length"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            cfg.layer_ffn_len.resize(cfg.num_layers, 0);
            uint32_t mx = 0;
            for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                cfg.layer_ffn_len[l] = static_cast<uint32_t>(std::max<int64_t>(0, (*arr)[l]));
                mx = std::max(mx, cfg.layer_ffn_len[l]);
            }
            if (cfg.intermediate_size == 0) cfg.intermediate_size = mx;
        }
    }
    cfg.num_heads = get_u32(p + ".attention.head_count", 0);
    if (auto it = meta.find(p + ".attention.head_count"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            cfg.layer_num_heads.resize(cfg.num_layers, 0);
            uint32_t mx = 0;
            for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                cfg.layer_num_heads[l] = static_cast<uint32_t>(std::max<int64_t>(0, (*arr)[l]));
                mx = std::max(mx, cfg.layer_num_heads[l]);
            }
            if (mx > 0) cfg.num_heads = mx;
        }
    }
    cfg.num_kv_heads = get_u32(p + ".attention.head_count_kv", cfg.num_heads);
    if (auto it = meta.find(p + ".attention.head_count_kv"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            cfg.layer_kv_heads.resize(cfg.num_layers, 0);
            uint32_t mx = 0;
            for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                cfg.layer_kv_heads[l] = static_cast<uint32_t>(std::max<int64_t>(0, (*arr)[l]));
                mx = std::max(mx, cfg.layer_kv_heads[l]);
            }
            if (mx > 0) cfg.num_kv_heads = mx;
        }
    }
    cfg.max_seq_len = get_u32(p + ".context_length", 4096);
    cfg.rms_norm_eps = get_f32(p + ".attention.layer_norm_rms_epsilon", 1e-5f);
    cfg.layer_norm_eps = get_f32(p + ".attention.layer_norm_epsilon", 1e-6f);
    cfg.rope_theta = get_f32(p + ".rope.freq_base", 10000.0f);
    cfg.num_experts = get_u32(p + ".expert_count", 0);
    cfg.num_experts_per_tok = get_u32(p + ".expert_used_count", 0);
    cfg.moe_n_group = get_u32(p + ".expert_group_count", 0);
    cfg.moe_topk_group = get_u32(p + ".expert_group_used_count", 0);
    cfg.moe_intermediate_size = get_u32(p + ".expert_feed_forward_length", cfg.intermediate_size);
    if (auto it = meta.find(p + ".expert_feed_forward_length"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            cfg.layer_moe_ffn_len.resize(cfg.num_layers, 0);
            uint32_t mx = 0;
            for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                cfg.layer_moe_ffn_len[l] = static_cast<uint32_t>(std::max<int64_t>(0, (*arr)[l]));
                mx = std::max(mx, cfg.layer_moe_ffn_len[l]);
            }
            if (mx > 0) cfg.moe_intermediate_size = mx;
        }
    }
    cfg.shared_expert_intermediate_size = get_u32(p + ".expert_shared_feed_forward_length", 0);
    if (cfg.shared_expert_intermediate_size == 0u) {
        const uint32_t sh_cnt = get_u32(p + ".expert_shared_count", 0);
        if (sh_cnt > 0u && cfg.moe_intermediate_size > 0u) {
            cfg.shared_expert_intermediate_size = sh_cnt * cfg.moe_intermediate_size;
        }
    }
    const uint32_t lead_dense = get_u32(p + ".leading_dense_block_count", 0);
    if (lead_dense > 0u && cfg.is_moe() && cfg.num_layers > 0u) {
        if (cfg.layer_moe_ffn_len.empty()) {
            cfg.layer_moe_ffn_len.assign(cfg.num_layers, cfg.moe_intermediate_size);
        }
        for (uint32_t l = 0; l < std::min(lead_dense, cfg.num_layers); ++l) {
            cfg.layer_moe_ffn_len[l] = 0u;
        }
    }
    cfg.moe_latent_size = get_u32(p + ".moe_latent_size", 0);
    if (cfg.moe_latent_size == 0u) {
        cfg.moe_latent_size = get_u32(p + ".expert_latent_length", 0);
    }
    cfg.expert_weights_scale = get_f32(p + ".expert_weights_scale", 1.0f);
    if (auto it = meta.find(p + ".swiglu_clamp_exp"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<float>>(&it->second.v)) {
            for (float v : *arr) {
                if (v > 0.0f) { cfg.swiglu_limit = v; break; }
            }
        } else {
            const float v = static_cast<float>(it->second.as_f64(0.0));
            if (v > 0.0f) cfg.swiglu_limit = v;
        }
    }
    if (auto it = meta.find(p + ".expert_weights_norm"); it != meta.end()) {
        cfg.norm_topk_prob = it->second.as_bool(true);
    }
    if (get_u32(p + ".expert_gating_func", 0) == 2u) {
        cfg.expert_gating_sigmoid = true;
    }
    if (auto it = meta.find(p + ".router_bias_space"); it != meta.end()) {
        cfg.router_bias_on_logits = (it->second.as_str() == "logit");
    }

    // Encoder / Embedder / Reranker GGUF metadata (llama.cpp pooling_type + BERT/RoBERTa/XLM-R/Jina/Nomic/ModernBERT/Qwen3)
    const uint32_t gguf_pool = get_u32(p + ".pooling_type", 0);
    switch (gguf_pool) {
        case 1u: cfg.pooling_type = ModelConfig::PoolingType::Mean; break;
        case 2u: cfg.pooling_type = ModelConfig::PoolingType::Cls;  break;
        case 3u: cfg.pooling_type = ModelConfig::PoolingType::Last; break;
        case 4u: cfg.pooling_type = ModelConfig::PoolingType::Rank; break;
        default: break;
    }
    if (auto it = meta.find(p + ".attention.causal"); it != meta.end() && !it->second.as_bool(true)) {
        cfg.use_bidirectional_attn = true;
    }
    const bool is_gguf_bert_like =
        (p == "bert" || p == "bge" || p == "roberta" || p == "xlm-roberta" || p == "xlm_roberta" ||
         p == "nomic-bert" || p == "nomic-bert-moe" || p == "jina-bert-v2" || p == "jina-bert-v3" ||
         p == "modern-bert" || p == "modernbert" || p == "gte");
    if (is_gguf_bert_like) {
        cfg.is_encoder_only = true;
        cfg.use_bidirectional_attn = true;
        cfg.use_layernorm = true;
        cfg.has_embed_layernorm = true;
        if (p == "bert" || p == "bge" || p == "roberta" || p == "xlm-roberta" || p == "xlm_roberta") {
            cfg.post_layernorm = true;
            cfg.has_abs_pos_emb = true;
            cfg.non_gated_gelu_ffn = true;
            cfg.ffn_gelu_exact = true;
            cfg.no_rope = true;
            if (p == "roberta" || p == "xlm-roberta" || p == "xlm_roberta") {
                cfg.pos_emb_offset = get_u32("tokenizer.ggml.padding_token_id", 1) + 1u;
            }
        } else if (p == "modern-bert" || p == "modernbert") {
            cfg.post_layernorm = false;
            cfg.no_rope = false;
            cfg.use_gelu = true;
            cfg.ffn_gelu_exact = true;
        } else {
            // nomic-bert, jina-bert-v2, jina-bert-v3, gte
            cfg.post_layernorm = true;
            cfg.no_rope = false;
            cfg.use_gelu = true;
            cfg.ffn_gelu_exact = true;
        }
    }
    if (cfg.pooling_type == ModelConfig::PoolingType::Rank ||
        (archive && (archive->find_tensor("cls.output.weight") != nullptr ||
                     archive->find_tensor("cls.weight") != nullptr))) {
        cfg.is_encoder_only = true;
        cfg.has_classifier_head = true;
        cfg.rerank_mode = ModelConfig::RerankMode::CrossEncoder;
    } else if (p == "qwen3" && cfg.pooling_type == ModelConfig::PoolingType::Last) {
        cfg.is_encoder_only = true;
        cfg.append_eos_for_embed = true;
    }

    // Gemma / Mistral / DeepSeek MLA / Qwen4-Exp metadata
    cfg.sliding_window = get_u32(p + ".attention.sliding_window", 0);
    cfg.attn_logit_softcapping = get_f32(p + ".attn_logit_softcapping", 0.0f);
    cfg.final_logit_softcapping = get_f32(p + ".final_logit_softcapping", 0.0f);
    if (const float es = get_f32(p + ".embedding_scale", 0.0f); es > 0.0f) cfg.embedding_scale = es;
    if (const float ls = get_f32(p + ".logit_scale", 0.0f); ls > 0.0f) cfg.output_multiplier = ls;
    if (const float rs = get_f32(p + ".residual_scale", 0.0f); rs > 0.0f) cfg.residual_multiplier = rs;
    if (const float as = get_f32(p + ".attention.scale", 0.0f); as > 0.0f) cfg.attn_scale = as;
    cfg.kv_lora_rank = get_u32(p + ".attention.kv_lora_rank", 0);
    cfg.q_lora_rank = get_u32(p + ".attention.q_lora_rank", 0);
    if (auto it = meta.find(p + ".rope.scaling.type"); it != meta.end() && it->second.as_str() == "yarn") {
        cfg.rope_yarn_factor = get_f32(p + ".rope.scaling.factor", 1.0f);
        cfg.rope_orig_max_seq_len = get_u32(p + ".rope.scaling.original_context_length", 0);
        const float ylm = get_f32(p + ".rope.scaling.yarn_log_multiplier", 0.0f);
        if (ylm > 0.0f) cfg.rope_yarn_mscale_all_dim = ylm * 10.0f;
        else if (cfg.rope_yarn_factor > 1.0f && p == "deepseek2") cfg.rope_yarn_mscale_all_dim = 1.0f;
    }
    cfg.qk_rope_head_dim = get_u32(p + ".rope.dimension_count", 0);
    uint32_t val_len = get_u32(p + ".attention.value_length", 0);
    if (val_len == 0u) val_len = get_u32(p + ".attention.value_length_mla", 0);
    if (p.rfind("gemma", 0) == 0) {
        cfg.use_gelu = true;
        if (cfg.hidden_size > 0) cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        if (p == "gemma2" && cfg.sliding_window > 0) cfg.sliding_window_pattern = 2;
        else if ((p == "gemma3" || p == "gemma4") && cfg.sliding_window > 0) cfg.sliding_window_pattern = 6;
        if (p == "gemma4") {
            cfg.rms_norm_add_one = false;
            cfg.final_norm_add_one = false;
            cfg.qk_norm_add_one = false;
            cfg.has_v_norm = true;
            cfg.attn_scale = 1.0f;
            if (cfg.is_moe()) {
                cfg.parallel_dense_and_moe = true;
                cfg.gemma4_router = true;
            }
        }
    }

    uint32_t key_len = get_u32(p + ".attention.key_length", 0);
    if (key_len == 0u) key_len = get_u32(p + ".attention.key_length_mla", 0);
    if (key_len > 0) {
        cfg.head_dim = key_len;
    } else if (cfg.num_heads > 0) {
        cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    }
    if (cfg.qk_rope_head_dim > 0 && cfg.qk_rope_head_dim < cfg.head_dim && !cfg.is_mla()) {
        cfg.rope_dim = cfg.qk_rope_head_dim;
    }
    if (p == "gemma4" && cfg.num_layers > 0) {
        if (auto it = meta.find(p + ".attention.sliding_window_pattern"); it != meta.end()) {
            if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
                cfg.layer_is_full_attn.resize(cfg.num_layers, 0u);
                for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                    // GGUF gemma4 sliding_window_pattern stores is_swa (1=SWA, 0=full)
                    cfg.layer_is_full_attn[l] = ((*arr)[l] == 0) ? 1u : 0u;
                }
            }
        }
        const uint32_t n_kv_shared = get_u32(p + ".attention.shared_kv_layers", 0);
        if (n_kv_shared > 0u && n_kv_shared < cfg.num_layers) {
            cfg.num_kv_shared_layers = n_kv_shared;
            const uint32_t n_own = cfg.num_layers - n_kv_shared;
            cfg.layer_kv_source.resize(cfg.num_layers);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                if (l < n_own) {
                    cfg.layer_kv_source[l] = l;
                } else {
                    const bool want_full = cfg.is_full_attn_layer(l);
                    uint32_t src = n_own - 1u;
                    for (int k = static_cast<int>(n_own) - 1; k >= 0; --k) {
                        if (cfg.is_full_attn_layer(static_cast<uint32_t>(k)) == want_full) {
                            src = static_cast<uint32_t>(k);
                            break;
                        }
                    }
                    cfg.layer_kv_source[l] = src;
                }
            }
        }
        cfg.gemma4_ple_dim = get_u32(p + ".embedding_length_per_layer_input", 0);
        const uint32_t hd_swa = get_u32(p + ".attention.key_length_swa", 0);
        const uint32_t hd_full = (key_len > 0) ? key_len : cfg.head_dim;
        const bool had_kv_arr = !cfg.layer_kv_heads.empty();
        const uint32_t kv_swa = get_u32(p + ".attention.head_count_kv_swa", cfg.num_kv_heads);
        const uint32_t kv_full = get_u32(p + ".attention.head_count_kv", cfg.num_kv_heads);
        const float theta_swa = get_f32(p + ".rope.freq_base_swa", 10000.0f);
        const float theta_full = cfg.rope_theta;
        const uint32_t rdim_swa = get_u32(p + ".rope.dimension_count_swa", hd_swa > 0 ? hd_swa : cfg.head_dim);
        uint32_t rdim_full = cfg.qk_rope_head_dim > 0 ? cfg.qk_rope_head_dim : hd_full;
        // Check rope_freqs.weight (llama.cpp encodes Gemma 4 proportional RoPE with active 1.0f entries then huge nope sentinels!)
        for (uint32_t l = 0; archive && l < cfg.num_layers; ++l) {
            if (!cfg.is_full_attn_layer(l)) continue;
            const WeightTensor* rf = archive->find_tensor("blk." + std::to_string(l) + ".rope_freqs.weight");
            if (!rf) rf = archive->find_tensor("rope_freqs.weight");
            if (rf && rf->dtype == DType::F32 && rf->data && rf->nbytes >= (hd_full / 2u) * sizeof(float)) {
                const auto* fp = static_cast<const float*>(rf->data);
                const uint32_t half_f = hd_full >> 1u;
                uint32_t active = 0u;
                while (active < half_f && std::isfinite(fp[active]) && fp[active] > 0.0f && fp[active] < 1e4f) {
                    ++active;
                }
                if (active > 0u && active < half_f) {
                    rdim_full = active * 2u;
                }
            }
            break;
        }
        if (auto it = meta.find(p + ".attention.k_eq_v"); it != meta.end()) {
            cfg.attn_k_eq_v = it->second.as_bool(true);
        } else if (hd_swa > 0 && hd_full > hd_swa) {
            bool any_full_missing_v = false;
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                if (cfg.is_full_attn_layer(l) && cfg.kv_source_layer(l) < 0) {
                    if (!archive->find_tensor("blk." + std::to_string(l) + ".attn_v.weight")) {
                        any_full_missing_v = true;
                    }
                    break;
                }
            }
            cfg.attn_k_eq_v = any_full_missing_v;
        }
        const uint32_t eff_hd_swa = (hd_swa > 0) ? hd_swa : hd_full;
        cfg.head_dim = eff_hd_swa;
        cfg.layer_head_dim.resize(cfg.num_layers);
        if (!had_kv_arr) cfg.layer_kv_heads.resize(cfg.num_layers);
        cfg.layer_rope_theta.resize(cfg.num_layers);
        cfg.layer_rope_dim.resize(cfg.num_layers);
        cfg.layer_rope_proportional.resize(cfg.num_layers, 0u);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const bool full = cfg.is_full_attn_layer(l);
            const uint32_t lhd = full ? hd_full : eff_hd_swa;
            const uint32_t lrd = full ? rdim_full : rdim_swa;
            cfg.layer_head_dim[l] = lhd;
            if (!had_kv_arr) cfg.layer_kv_heads[l] = full ? kv_full : kv_swa;
            cfg.layer_rope_theta[l] = full ? theta_full : theta_swa;
            cfg.layer_rope_dim[l] = lrd;
            cfg.layer_rope_proportional[l] = (full && lrd < lhd) ? 1u : 0u;
        }
        if (!had_kv_arr) cfg.num_kv_heads = std::max(kv_swa, kv_full);
    } else if (p == "gemma3" && cfg.num_layers > 0 && cfg.sliding_window > 0) {
        const float theta_swa = get_f32(p + ".rope.freq_base_swa", 10000.0f);
        if (theta_swa > 0.0f && theta_swa != cfg.rope_theta) {
            cfg.layer_rope_theta.resize(cfg.num_layers);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                cfg.layer_rope_theta[l] = cfg.is_full_attn_layer(l) ? cfg.rope_theta : theta_swa;
            }
        }
    }
    if (cfg.is_mla()) {
        if (cfg.qk_rope_head_dim == 0) cfg.qk_rope_head_dim = cfg.head_dim / 2;
        cfg.qk_nope_head_dim = (cfg.head_dim > cfg.qk_rope_head_dim)
                                   ? (cfg.head_dim - cfg.qk_rope_head_dim)
                                   : cfg.head_dim;
        cfg.v_head_dim = val_len > 0 ? val_len : cfg.head_dim;
        cfg.num_kv_heads = cfg.num_heads;
    }

    // Hybrid GDN / SSM parameters (Qwen3.5 / Qwen3-Next / Qwen4-Exp)
    const uint32_t ssm_conv = get_u32(p + ".ssm.conv_kernel", 0);
    const uint32_t ssm_state = get_u32(p + ".ssm.state_size", 0);
    const uint32_t ssm_groups = get_u32(p + ".ssm.group_count", 0);
    const uint32_t ssm_rank = get_u32(p + ".ssm.time_step_rank", 0);
    const uint32_t ssm_inner = get_u32(p + ".ssm.inner_size", 0);
    if (ssm_state > 0 || ssm_groups > 0 || ssm_rank > 0) {
        cfg.gdn_conv_kernel = ssm_conv > 0 ? ssm_conv : 4u;
        cfg.gdn_num_k_heads = ssm_groups;
        cfg.gdn_num_v_heads = ssm_rank;
        cfg.gdn_head_k_dim  = ssm_state;
        cfg.gdn_head_v_dim  = (ssm_rank > 0 && ssm_inner > 0) ? (ssm_inner / ssm_rank) : ssm_state;
    }
    if (auto it = meta.find(p + ".attention.recurrent_layers"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            cfg.layer_is_gdn.resize(cfg.num_layers, 0);
            for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                cfg.layer_is_gdn[l] = ((*arr)[l] != 0) ? 1u : 0u;
            }
        }
    } else if (const uint32_t full_int = get_u32(p + ".full_attention_interval", 0); full_int > 1) {
        cfg.layer_is_gdn.resize(cfg.num_layers, 0);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            cfg.layer_is_gdn[l] = (((l + 1u) % full_int) != 0u) ? 1u : 0u;
        }
    }

    // Qwen4-Exp / Hy4.1-flash Hyper-Connections, Indexer & PLE/Engram n-gram metadata
    cfg.hc_count = get_u32(p + ".hyper_connection.count", 0);
    cfg.hc_low_rank = get_u32(p + ".hyper_connection.low_rank", 0);
    cfg.hc_eps = get_f32(p + ".hyper_connection.epsilon", 1e-6f);
    cfg.hc_magnitude = get_f32(p + ".hyper_connection.magnitude", 2.0f);
    cfg.indexer_head_count = get_u32(p + ".attention.indexer.head_count", 0);
    cfg.indexer_head_dim = get_u32(p + ".attention.indexer.key_length", 0);
    cfg.indexer_top_k = get_u32(p + ".attention.indexer.top_k", 0);
    if (const uint32_t kpool = get_u32(p + ".attention.indexer.kpool", 0); kpool > 0u) {
        cfg.indexer_compress_ratio = kpool;
    }
    if (auto it = meta.find(p + ".attention.indexer.kpool_select_tail"); it != meta.end()) {
        cfg.indexer_kpool_select_tail = it->second.as_bool(true);
    }
    if (auto it = meta.find(p + ".attention.indexer.types"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            cfg.layer_is_indexer_full.resize(cfg.num_layers, 0u);
            for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                cfg.layer_is_indexer_full[l] = ((*arr)[l] != 0) ? 1u : 0u;
            }
        }
    }
    if (auto it = meta.find(p + ".attention.compress_ratios"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            for (int64_t v : *arr) {
                if (v > 0) { cfg.indexer_compress_ratio = static_cast<uint32_t>(v); break; }
            }
        }
    }
    cfg.ple_ngram_size = get_u32(p + ".ple.ngram_size", 0);
    cfg.ple_heads_per_ngram = get_u32(p + ".ple.heads_per_ngram", 0);
    cfg.ple_conv_kernel = get_u32(p + ".ple.conv_kernel", 0);
    if (p == "gemma4") {
        cfg.gemma4_ple_dim = get_u32(p + ".embedding_length_per_layer_input", 0);
    } else {
        cfg.ple_embed_dim = get_u32(p + ".embedding_length_per_layer_input", 0);
    }
    if (auto it = meta.find(p + ".ple.eos_token_id"); it != meta.end()) {
        cfg.ple_eos_token_id = static_cast<int32_t>(it->second.as_i64(-1));
    }
    if (auto it = meta.find(p + ".ple.layers"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            for (int64_t v : *arr) {
                if (v >= 0) cfg.ple_layers.push_back(static_cast<uint32_t>(v));
            }
        }
    }
    if (auto it = meta.find(p + ".ple.layer_multipliers"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) cfg.ple_layer_multipliers = *arr;
    }
    if (auto it = meta.find(p + ".ple.head_offsets"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) cfg.ple_head_offsets = *arr;
    }
    if (auto it = meta.find(p + ".ple.head_vocab_sizes"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) cfg.ple_head_vocab_sizes = *arr;
    }
    if (auto it = meta.find(p + ".engram.pad_token_id"); it != meta.end()) {
        cfg.engram_pad_id = static_cast<int32_t>(it->second.as_i64(-1));
    }
    if (auto it = meta.find(p + ".engram.token_map"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            cfg.engram_token_map.resize(arr->size());
            for (std::size_t i = 0; i < arr->size(); ++i) {
                cfg.engram_token_map[i] = static_cast<int32_t>((*arr)[i]);
            }
        }
    }
    if (p == "qwen4exp" || p == "qwen4moe" || p == "qwen4") {
        cfg.gdn_sigmoid_gate = true;
        cfg.gdn_tiled_v_heads = true;
    } else if (p == "qwen35" || p == "qwen35moe" || p == "qwen3next") {
        cfg.gdn_tiled_v_heads = true;
    } else if (p == "nemochonk") {
        cfg.hc_static = true;
        cfg.gdn_householder_count = 3u;
        cfg.gdn_decay_min = get_f32(p + ".ssm.decay_min", 0.0f);
        cfg.gdn_gate_before_norm = true;
        cfg.gdn_sigmoid_gate = false;
        cfg.gdn_tiled_v_heads = false;
        cfg.no_rope = true;
        cfg.relu_clamp = 16.0f;
        if (!cfg.layer_kv_heads.empty()) {
            cfg.layer_is_gdn.resize(cfg.num_layers, 0);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                cfg.layer_is_gdn[l] = (cfg.layer_kv_heads[l] == 0u) ? 1u : 0u;
            }
        }
    } else if (p == "hy_v4_flash") {
        cfg.engram_fp8_round_trip = false;
        if (meta.find(p + ".expert_gating_func") == meta.end()) {
            cfg.expert_gating_sigmoid = true;
        }
        if (auto it = meta.find(p + ".attention.sliding_window_pattern"); it != meta.end()) {
            if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
                cfg.layer_is_full_attn.resize(cfg.num_layers, 0u);
                for (uint32_t l = 0; l < cfg.num_layers && l < arr->size(); ++l) {
                    // GGUF sliding_window_pattern stores is_swa (1=SWA, 0=sparse/full)
                    cfg.layer_is_full_attn[l] = ((*arr)[l] == 0) ? 1u : 0u;
                }
            }
        }
        const float theta_swa = get_f32(p + ".rope.freq_base_swa", 10000.0f);
        if (cfg.num_layers > 0u) {
            cfg.layer_rope_theta.resize(cfg.num_layers);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                cfg.layer_rope_theta[l] = cfg.is_full_attn_layer(l) ? cfg.rope_theta : theta_swa;
            }
        }
        if (cfg.is_mla() && cfg.qk_rope_head_dim > 0u && cfg.head_dim > cfg.qk_rope_head_dim) {
            cfg.qk_nope_head_dim = cfg.head_dim - cfg.qk_rope_head_dim;
        }
    } else if (p == "llama4") {
        cfg.expert_gating_sigmoid = true;
        if (meta.find(p + ".expert_weights_norm") == meta.end()) cfg.norm_topk_prob = false;
        cfg.use_qk_norm_rope_only = true;
        cfg.attention_chunk_size = get_u32(p + ".attention.chunk_size", 8192);
        const float tlen = get_f32(p + ".attention.temperature_length", 8192.0f);
        const float tsc  = get_f32(p + ".attention.temperature_scale", 0.1f);
        if (tlen > 0.0f && tsc > 0.0f) {
            cfg.attn_temperature_tuning = true;
            cfg.attn_temp_floor_scale = tlen;
            cfg.attn_temp_scale = tsc;
        }
        const uint32_t nope_int = get_u32(p + ".attention.no_rope_layer_interval", 4);
        if (cfg.num_layers > 0u && nope_int > 0u) {
            cfg.layer_rope_theta.resize(cfg.num_layers, cfg.rope_theta);
            cfg.layer_is_full_attn.resize(cfg.num_layers, 0u);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                const bool is_nope = (((l + 1u) % nope_int) == 0u);
                if (is_nope) {
                    cfg.layer_rope_theta[l] = 0.0f;
                    cfg.layer_is_full_attn[l] = 1u;
                }
            }
        }
    } else if (p == "olmo2" || p == "olmo3") {
        cfg.post_norm_only = true;
    } else if (p == "glm4moe" || p == "glm4_moe" || p == "glm4_moe_lite" || p == "glm_moe_dsa" || p == "glm5") {
        cfg.arch = "glm4moe";
        if (meta.find(p + ".expert_gating_func") == meta.end()) cfg.expert_gating_sigmoid = true;
    } else if (p == "glm5_next" || p == "glm_loop") {
        cfg.arch = p;
        if (p == "glm5_next") cfg.gdn_channel_wise_decay = true;
        if (meta.find(p + ".expert_gating_func") == meta.end()) cfg.expert_gating_sigmoid = true;
        cfg.loop_core_start = get_u32(p + ".loop_core_start", cfg.loop_core_start);
        cfg.loop_core_end   = get_u32(p + ".loop_core_end",   cfg.loop_core_end);
        cfg.loop_num_passes = get_u32(p + ".loop_num_passes", cfg.loop_num_passes);
    } else if (p == "deepseek_v41" || p == "deepseek_v4") {
        cfg.arch = "deepseek_v41";
        cfg.rope_neox = false;
        if (meta.find(p + ".expert_gating_func") == meta.end()) {
            cfg.expert_gating_func = ModelConfig::MoEGatingFunc::SqrtSoftplus;
        }
        cfg.indexer_local_window = get_u32(p + ".attention.window_size", 0);
    } else if (p == "kimi_k3" || p == "kimi-k3" || p == "kimi_linear") {
        cfg.arch = "kimi_k3";
        cfg.gdn_channel_wise_decay = true;
        cfg.mla_use_output_gate = true;
        cfg.ffn_act = ModelConfig::FfnActKind::SiTU;
        cfg.situ_beta1 = get_f32(p + ".activation_situ_beta", 4.0f);
        cfg.situ_beta2 = get_f32(p + ".activation_situ_linear_beta", 25.0f);
        cfg.attn_res_block_size = get_u32(p + ".attn_res_block_size", 0);
        if (meta.find(p + ".expert_gating_func") == meta.end()) cfg.expert_gating_sigmoid = true;
    } else if (p == "minimax_m2" || p == "minimax-m2") {
        cfg.arch = "minimax_m2";
        if (meta.find(p + ".expert_gating_func") == meta.end()) cfg.expert_gating_sigmoid = true;
    } else if (p == "minimax_m3" || p == "minimax-m3" || p == "minimax_m3_1" || p == "minimax-m3.1" ||
               p == "minimax_m3_flash" || p == "minimax_m4" || p == "minimax-m4") {
        cfg.arch = (p.find("m4") != std::string::npos) ? "minimax_m4" : "minimax_m3";
        cfg.ffn_act = ModelConfig::FfnActKind::SwiGLUOAI;
        cfg.rms_norm_add_one = true;
        cfg.final_norm_add_one = true;
        cfg.msa_block_size = get_u32(p + ".attention.index_block_size", cfg.arch == "minimax_m4" ? 16u : 128u);
        cfg.msa_topk_blocks = get_u32(p + ".attention.index_topk_blocks", cfg.arch == "minimax_m4" ? 128u : 16u);
        if (meta.find(p + ".expert_gating_func") == meta.end()) cfg.expert_gating_sigmoid = true;
    }

    // Standard llama.cpp GGUF multimodal mmproj metadata (clip.vision.* / clip.projector_type)
    if (get_u32("clip.vision.block_count", 0) > 0 || get_u32("clip.vision.embedding_length", 0) > 0) {
        auto& vc = cfg.vision;
        vc.depth = get_u32("clip.vision.block_count", 0);
        vc.hidden_size = get_u32("clip.vision.embedding_length", 0);
        vc.intermediate_size = get_u32("clip.vision.feed_forward_length", 0);
        vc.num_heads = get_u32("clip.vision.attention.head_count", 0);
        vc.patch_size = get_u32("clip.vision.patch_size", 14);
        vc.image_size = get_u32("clip.vision.image_size", 224);
        vc.out_hidden_size = get_u32("clip.vision.projection_dim", 0);
        vc.spatial_merge_size = get_u32("clip.vision.spatial_merge_size", 1);
        vc.eps = get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        if (auto it = meta.find("clip.vision.image_mean"); it != meta.end()) {
            if (auto* arr = std::get_if<std::vector<float>>(&it->second.v); arr && arr->size() >= 3) {
                for (int i = 0; i < 3; ++i) vc.image_mean[i] = (*arr)[i];
            }
        }
        if (auto it = meta.find("clip.vision.image_std"); it != meta.end()) {
            if (auto* arr = std::get_if<std::vector<float>>(&it->second.v); arr && arr->size() >= 3) {
                for (int i = 0; i < 3; ++i) vc.image_std[i] = (*arr)[i];
            }
        }
        std::string pt;
        if (auto it = meta.find("clip.projector_type"); it != meta.end()) pt = it->second.as_str();
        if (pt.find("qwen") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::QwenVL;
            vc.use_rmsnorm = false;
            vc.gelu_tanh = true;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
        } else if (pt.find("pixtral") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::Pixtral;
            vc.use_rmsnorm = true;
            vc.pixtral_rope_neox = false;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
        } else if (pt.find("gemma4uv") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::Gemma4Unified;
        } else if (pt.find("muse_glimmer") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::MuseGlimmer;
            vc.gelu_tanh = false;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
        } else if (pt.find("llama4") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::Llama4;
            vc.has_class_embedding = true;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
        } else if (pt.find("glm4v") != std::string::npos || pt.find("glm5v") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::Glm4V;
            vc.use_rmsnorm = true;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
        } else if (pt.find("deepseek") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::DeepSeek4V;
            vc.use_rmsnorm = true;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 3u;
        } else if (pt.find("minimax") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::MiniMaxM3V;
            vc.gelu_tanh = false;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
        } else if (pt.find("internvl") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::InternVL;
            vc.has_class_embedding = true;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
        } else if (pt.find("siglip") != std::string::npos || pt.find("gemma") != std::string::npos) {
            vc.family = ModelConfig::VisionFamily::Siglip;
        } else {
            vc.family = ModelConfig::VisionFamily::Clip;
        }
    }

    if (archive) {
        cfg.has_qk_norm = false;
        cfg.has_qkv_bias = false;
        cfg.has_attn_output_gate = false;
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const std::string bp = "blk." + std::to_string(l) + ".";
            if (archive->find_tensor(bp + "attn_q_norm.weight") != nullptr) cfg.has_qk_norm = true;
            if (archive->find_tensor(bp + "attn_q.bias") != nullptr) cfg.has_qkv_bias = true;
            if (const auto* wq = archive->find_tensor(bp + "attn_q.weight"); wq && !wq->shape.empty()) {
                const uint64_t q_dim = static_cast<uint64_t>(cfg.num_heads) * cfg.layer_hd(l);
                if (q_dim > 0 && static_cast<uint64_t>(wq->shape[0]) == 2u * q_dim) {
                    cfg.has_attn_output_gate = true;
                }
            }
            if (cfg.has_qk_norm || cfg.has_attn_output_gate) break;
        }
        cfg.tie_word_embeddings = (archive->find_tensor("output.weight") == nullptr);
    }
    if (archive) {
        uint64_t total_b = 0, total_el = 0, layer_b = 0;
        for (const auto& [tn, wt] : archive->tensors) {
            if (tn == "per_layer_token_embd.weight") continue;
            uint64_t el = 1;
            for (int64_t d : wt.shape) el *= static_cast<uint64_t>(std::max<int64_t>(1, d));
            total_b += wt.nbytes;
            total_el += el;
            if (tn.rfind("blk.", 0) == 0) layer_b += wt.nbytes;
        }
        if (total_el > 0 && total_b > 0) {
            cfg.weight_bytes_per_param = static_cast<float>(static_cast<double>(total_b) / static_cast<double>(total_el));
        }
        cfg.total_layer_bytes = layer_b;
        if (const auto* lm = archive->find_tensor("output.weight")) cfg.lm_head_bytes = lm->nbytes;
        else if (const auto* em = archive->find_tensor("token_embd.weight")) cfg.lm_head_bytes = em->nbytes;
    }

    // GGUF RoPE pairing convention: Llama/Mistral/DeepSeek use interleaved pairs (neox=false);
    // Qwen2/Qwen3/Gemma/Phi3/GPT-NeoX/StableLM/StarCoder2 use split-half pairs (neox=true).
    if (p == "llama" || p == "llama4" || p == "mistral" || p == "deepseek2" || p == "baichuan" || p == "internlm2" ||
        p == "hy_v4_flash" || p == "hy_v4" || ((cfg.arch == "glm4moe") && cfg.is_mla())) {
        cfg.rope_neox = false;
    } else {
        cfg.rope_neox = true;
    }

    // Tokenizer metadata
    if (auto it = meta.find("tokenizer.ggml.model"); it != meta.end()) {
        const std::string m = it->second.as_str("gpt2");
        tok.model_type = (m == "llama" || m == "spm" || m == "unigram") ? "unigram" : "bpe";
        tok.byte_level_bpe = (m == "gpt2");
        if (m == "gemma4") tok.spm_space_bpe = true;
    }
    if (auto it = meta.find("tokenizer.ggml.tokens"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<std::string>>(&it->second.v)) {
            tok.vocab = *arr;
        }
    }
    if (auto it = meta.find("tokenizer.ggml.scores"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<float>>(&it->second.v)) {
            tok.scores = *arr;
        }
    }
    if (auto it = meta.find("tokenizer.ggml.merges"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<std::string>>(&it->second.v)) {
            tok.merges = *arr;
        }
    }
    if (auto it = meta.find("tokenizer.chat_template"); it != meta.end()) {
        tok.chat_template = it->second.as_str();
    }
    if (auto it = meta.find("tokenizer.ggml.token_type"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
            tok.special_token_ids.reserve(arr->size());
            for (int64_t cid : *arr) {
                if (cid >= 0) tok.special_token_ids.push_back(static_cast<int32_t>(cid));
            }
        }
    }
    tok.bos_id = static_cast<int32_t>(get_u32("tokenizer.ggml.bos_token_id", 1));
    tok.eos_id = static_cast<int32_t>(get_u32("tokenizer.ggml.eos_token_id", 2));
    if (auto it = meta.find("tokenizer.ggml.add_bos_token"); it != meta.end()) {
        tok.add_bos = it->second.as_bool(true);
    }
    if (auto it = meta.find("tokenizer.ggml.add_space_prefix"); it != meta.end()) {
        tok.add_space_prefix = it->second.as_bool(false) ? 1 : 0;
    }
    cfg.bos_token_id = tok.bos_id;
    cfg.eos_token_id = tok.eos_id;
    if (auto it = meta.find("tokenizer.ggml.eos_token_id"); it != meta.end()) {
        if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v); arr && !arr->empty()) {
            cfg.eos_token_id = static_cast<int32_t>((*arr)[0]);
            tok.eos_id = cfg.eos_token_id;
            for (std::size_t i = 1; i < arr->size(); ++i) {
                const int32_t id = static_cast<int32_t>((*arr)[i]);
                if (id >= 0 && !cfg.is_eos_token(id)) cfg.eos_token_ids.push_back(id);
            }
        }
    }
    for (const char* ek : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eog_token_id", "tokenizer.ggml.eog_token_ids"}) {
        if (auto it = meta.find(ek); it != meta.end()) {
            if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v)) {
                for (int64_t v : *arr) {
                    const int32_t id = static_cast<int32_t>(v);
                    if (id >= 0 && !cfg.is_eos_token(id)) cfg.eos_token_ids.push_back(id);
                }
            } else {
                const int32_t eot = static_cast<int32_t>(it->second.as_i64(-1));
                if (eot >= 0 && !cfg.is_eos_token(eot)) cfg.eos_token_ids.push_back(eot);
            }
        }
    }

    if (archive) {
        if (const auto* emb = archive->find_tensor("token_embd.weight"); emb && !emb->shape.empty()) {
            cfg.vocab_size = static_cast<uint32_t>(emb->shape[0]);
        }
    }
    if (cfg.vocab_size == 0 && !tok.vocab.empty()) {
        cfg.vocab_size = static_cast<uint32_t>(tok.vocab.size());
    }
}

Status parse_gguf_buffer(const uint8_t* data, std::size_t size, const std::string& label,
                         ModelArchive& archive,
                         std::unordered_map<std::string, MetaVal>& meta) {
    Cursor cur(data, size);

    uint32_t magic = 0;
    uint32_t version = 0;
    if (!cur.read(magic) || !cur.read(version)) {
        return Status::invalid_argument("Truncated GGUF header in " + label);
    }
    if (magic != kGgufMagic) {
        return Status::invalid_argument("Invalid GGUF magic in " + label);
    }
    if (version < 1 || version > 3) {
        return Status::unimplemented("Unsupported GGUF version " + std::to_string(version));
    }
    cur.set_v1(version == 1);
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read_count(n_tensors) || !cur.read_count(n_kv)) {
        return Status::invalid_argument("Truncated GGUF header counts in " + label);
    }

    const uint64_t min_kv_bytes = cur.is_v1() ? 8u : 12u;
    if (n_kv > cur.bytes_left() / min_kv_bytes) {
        return Status::invalid_argument("GGUF n_kv exceeds file size in " + label);
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!cur.read_string(key) || !cur.read(vtype)) {
            return Status::invalid_argument("Corrupt GGUF KV entry at index " + std::to_string(i));
        }
        MetaVal val;
        if (!read_meta_value(cur, static_cast<GgufValType>(vtype), key, val)) {
            return Status::invalid_argument("Failed parsing GGUF KV value for key: " + key);
        }
        meta.emplace(std::move(key), std::move(val));
    }

    const uint64_t min_t_bytes = cur.is_v1() ? 20u : 24u;
    if (n_tensors > cur.bytes_left() / min_t_bytes) {
        return Status::invalid_argument("GGUF n_tensors exceeds file size in " + label);
    }
    struct RawTensorInfo {
        std::string name;
        std::vector<int64_t> shape;
        uint32_t ggml_type = 0;
        bool extended = false;
        DType dtype = DType::F32;
        uint64_t offset = 0;
        std::size_t nbytes = 0;
    };
    std::vector<RawTensorInfo> raw_tensors;
    raw_tensors.reserve(static_cast<std::size_t>(n_tensors));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensorInfo ti;
        uint32_t n_dims = 0;
        if (!cur.read_string(ti.name) || !cur.read(n_dims) || n_dims > 8) {
            return Status::invalid_argument("Corrupt GGUF tensor header");
        }
        std::vector<int64_t> ggml_dims(n_dims);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!cur.read_count(dim) || dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return Status::invalid_argument("Invalid GGUF tensor dimension");
            }
            if (dim > 0 && numel > std::numeric_limits<uint64_t>::max() / dim) {
                return Status::invalid_argument("GGUF tensor element count overflow");
            }
            ggml_dims[d] = static_cast<int64_t>(dim);
            numel *= dim;
        }
        // Strip GGUF 4D trailing singleton dims (e.g. (3072, 262144, 1, 1) -> (3072, 262144))
        while (ggml_dims.size() > 1 && ggml_dims.back() == 1) {
            ggml_dims.pop_back();
        }
        // Reverse GGML innermost-first dims -> standard row-major [out_dim, in_dim]
        ti.shape.assign(ggml_dims.rbegin(), ggml_dims.rend());

        uint32_t ggml_type = 0;
        if (!cur.read(ggml_type) || !cur.read(ti.offset)) {
            return Status::invalid_argument("Truncated GGUF tensor type/offset");
        }
        ti.ggml_type = ggml_type;
        if (ggml_type_is_extended(ggml_type)) {
            ti.extended = true;
            ti.nbytes = ggml_type_nbytes(ggml_type, numel);
        } else {
            auto dt_or = ggml_type_to_dtype(ggml_type);
            if (!dt_or) return dt_or.status();
            ti.dtype = *dt_or;
            ti.nbytes = dtype_nbytes(ti.dtype, numel);
        }
        raw_tensors.push_back(std::move(ti));
    }

    uint64_t alignment = 32;
    if (auto it = meta.find("general.alignment"); it != meta.end()) {
        const uint64_t a = it->second.as_u64(32);
        if (a > 0 && a <= (1ULL << 20) && (a & (a - 1)) == 0) alignment = a;
    }

    const uint64_t data_base_u64 = ((static_cast<uint64_t>(cur.pos()) + alignment - 1u) / alignment) * alignment;
    if (data_base_u64 > size) {
        return Status::invalid_argument("GGUF tensor data section exceeds file size");
    }
    const std::size_t data_base = static_cast<std::size_t>(data_base_u64);

    for (auto& ti : raw_tensors) {
        if (ti.offset > size - data_base || ti.nbytes > size - data_base - ti.offset) {
            return Status::invalid_argument("GGUF tensor '" + ti.name + "' extends past EOF");
        }
        const std::size_t abs_off = data_base + static_cast<std::size_t>(ti.offset);
        WeightTensor wt;
        wt.name = ti.name;
        wt.shape = std::move(ti.shape);
        if (ti.extended) {
            std::vector<uint8_t> decoded;
            DType out_dt = DType::F16;
            Status st = decode_ggml_extended_tensor(ti.ggml_type, data + abs_off,
                                                    wt.shape, decoded, out_dt);
            if (!st) return st;
            archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(decoded)));
            wt.dtype = out_dt;
            wt.data = archive.owned_buffers.back()->data();
            wt.nbytes = archive.owned_buffers.back()->size();
        } else {
            wt.dtype = ti.dtype;
            wt.data = data + abs_off;
            wt.nbytes = ti.nbytes;
        }
        archive.tensors.emplace(wt.name, std::move(wt));
    }

    return Status::ok();
}

Status parse_single_gguf(const MmapFile& mm, ModelArchive& archive,
                         std::unordered_map<std::string, MetaVal>& meta) {
    return parse_gguf_buffer(mm.data(), mm.size(), mm.path(), archive, meta);
}

} // namespace

StatusOr<DType> ggml_type_to_dtype(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0:  return DType::F32;
        case 1:  return DType::F16;
        case 2:  return DType::Q4_0;
        case 3:  return DType::Q4_1;
        case 6:  return DType::Q5_0;
        case 7:  return DType::Q5_1;
        case 8:  return DType::Q8_0;
        case 10: return DType::Q2_K;
        case 11: return DType::Q3_K;
        case 12: return DType::Q4_K;
        case 13: return DType::Q5_K;
        case 14: return DType::Q6_K;
        case 16: return DType::IQ2_XXS;
        case 17: return DType::IQ2_XS;
        case 18: return DType::IQ3_XXS;
        case 19: return DType::IQ1_S;
        case 20: return DType::IQ4_NL;
        case 21: return DType::IQ3_S;
        case 22: return DType::IQ2_S;
        case 23: return DType::IQ4_XS;
        case 24: return DType::I8;
        case 26: return DType::I32;
        case 29: return DType::IQ1_M;
        case 30: return DType::BF16;
        case 39: return DType::MXFP4;
        default:
            return Status::unimplemented("Unsupported GGML tensor type id: " + std::to_string(ggml_type));
    }
}

bool ggml_type_is_extended(uint32_t ggml_type) noexcept {
    switch (ggml_type) {
        case 9:   // Q8_1 (32 elems in 36B)
        case 15:  // Q8_K (256 elems in 292B)
        case 25:  // I16
        case 27:  // I64
        case 28:  // F64
        case 34:  // TQ1_0
        case 35:  // TQ2_0
        case 40:  // NVFP4 (64 elems in 36B)
        case 41:  // Q1_0  (128 elems in 18B)
        case 42:  // Q2_0  (64 elems in 18B)
        case 46:  // MXFP8 (128 elems in 132B)
            return true;
        default:
            return false;
    }
}

std::size_t ggml_type_nbytes(uint32_t ggml_type, std::size_t numel) noexcept {
    switch (ggml_type) {
        case 9:  return ((numel + 31u) / 32u) * 36u;
        case 15: return ((numel + 255u) / 256u) * 292u;
        case 25: return numel * 2u;
        case 27: return numel * 8u;
        case 28: return numel * 8u;
        case 34: return ((numel + 255u) / 256u) * 54u;
        case 35: return ((numel + 255u) / 256u) * 66u;
        case 40: return ((numel + 63u) / 64u) * 36u;
        case 41: return ((numel + 127u) / 128u) * 18u;
        case 42: return ((numel + 63u) / 64u) * 18u;
        case 46: return ((numel + 127u) / 128u) * 132u;
        default: {
            auto dt = ggml_type_to_dtype(ggml_type);
            return dt ? dtype_nbytes(*dt, numel) : 0u;
        }
    }
}

Status decode_ggml_extended_tensor(uint32_t ggml_type, const void* src,
                                   const std::vector<int64_t>& shape,
                                   std::vector<uint8_t>& out_buf,
                                   DType& out_dtype,
                                   float tensor_scale) {
    if (shape.empty()) return Status::invalid_argument("Empty shape for extended GGML tensor");
    std::size_t cols = static_cast<std::size_t>(shape.back());
    std::size_t rows = 1;
    for (std::size_t i = 0; i + 1 < shape.size(); ++i) {
        rows *= static_cast<std::size_t>(shape[i]);
    }
    const std::size_t numel = rows * cols;
    if (ggml_type == 25) {
        // I16 -> F32
        out_dtype = DType::F32;
        out_buf.resize(numel * sizeof(float));
        const auto* s8 = static_cast<const uint8_t*>(src);
        auto* dst = reinterpret_cast<float*>(out_buf.data());
        for (std::size_t i = 0; i < numel; ++i) {
            int16_t v = 0;
            std::memcpy(&v, s8 + i * sizeof(int16_t), sizeof(int16_t));
            dst[i] = static_cast<float>(v);
        }
        return Status::ok();
    }
    if (ggml_type == 27 || ggml_type == 28) {
        // I64 / F64 -> F32
        out_dtype = DType::F32;
        out_buf.resize(numel * sizeof(float));
        const auto* s8 = static_cast<const uint8_t*>(src);
        auto* dst = reinterpret_cast<float*>(out_buf.data());
        for (std::size_t i = 0; i < numel; ++i) {
            if (ggml_type == 27) {
                int64_t v = 0;
                std::memcpy(&v, s8 + i * 8u, 8u);
                dst[i] = static_cast<float>(v);
            } else {
                double v = 0.0;
                std::memcpy(&v, s8 + i * 8u, 8u);
                dst[i] = static_cast<float>(v);
            }
        }
        return Status::ok();
    }

    std::size_t blk_el = 0;
    std::size_t blk_sz = 0;
    switch (ggml_type) {
        case 9:  blk_el = 32;  blk_sz = 36;  break;
        case 15: blk_el = 256; blk_sz = 292; break;
        case 34: blk_el = 256; blk_sz = 54;  break;
        case 35: blk_el = 256; blk_sz = 66;  break;
        case 40: blk_el = 64;  blk_sz = 36;  break;
        case 41: blk_el = 128; blk_sz = 18;  break;
        case 42: blk_el = 64;  blk_sz = 18;  break;
        case 46: blk_el = 128; blk_sz = 132; break;
        default:
            return Status::unimplemented("Unsupported extended GGML type: " + std::to_string(ggml_type));
    }
    if (cols == 0 || (cols % blk_el) != 0) {
        return Status::invalid_argument("Extended GGML type " + std::to_string(ggml_type) +
                                        " requires cols divisible by " + std::to_string(blk_el));
    }

    // Lossless native repacking for NVFP4 (type 40 -> BlockNVFP4, 3.2x smaller than F16)
    // and MXFP8 (type 46 -> split DType::MXFP8, ~2x smaller than F16).
    if (ggml_type == 40) {
        const std::size_t nb = cols / 64u;
        const std::size_t src_row_bytes = nb * 36u;
        const std::size_t dst_row_bytes = nb * sizeof(BlockNVFP4);
        out_dtype = DType::NVFP4;
        out_buf.resize(rows * dst_row_bytes);
        const auto* s8 = static_cast<const uint8_t*>(src);
        auto* dst_blks = reinterpret_cast<BlockNVFP4*>(out_buf.data());
        for (std::size_t r = 0; r < rows; ++r) {
            const uint8_t* srow = s8 + r * src_row_bytes;
            BlockNVFP4* drow = dst_blks + r * nb;
            for (std::size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = srow + b * 36u;
                drow[b].d = tensor_scale;
                for (int sb = 0; sb < 4; ++sb) {
                    const uint8_t sraw = blk[sb] & 0x7Fu;
                    drow[b].sc[sb] = (sraw == 0x7Fu) ? 0u : sraw;
                    const uint8_t* sq = blk + 4u + sb * 8u;
                    uint8_t* dq = drow[b].qs + sb * 8u;
                    for (int j = 0; j < 4; ++j) {
                        dq[j]     = static_cast<uint8_t>((sq[2 * j] & 0x0Fu) | ((sq[2 * j + 1] & 0x0Fu) << 4));
                        dq[j + 4] = static_cast<uint8_t>((sq[2 * j] >> 4)    | ((sq[2 * j + 1] >> 4)    << 4));
                    }
                }
            }
        }
        return Status::ok();
    }
    if (ggml_type == 46) {
        const std::size_t nb128 = cols / 128u;
        const std::size_t src_row_bytes = nb128 * 132u;
        const std::size_t sc_cols = cols / 32u;
        const std::size_t dst_row_bytes = cols + sc_cols;
        out_dtype = DType::MXFP8;
        out_buf.resize(rows * dst_row_bytes);
        const auto* s8 = static_cast<const uint8_t*>(src);
        for (std::size_t r = 0; r < rows; ++r) {
            const uint8_t* srow = s8 + r * src_row_bytes;
            uint8_t* drow = out_buf.data() + r * dst_row_bytes;
            for (std::size_t b = 0; b < nb128; ++b) {
                const uint8_t* blk = srow + b * 132u;
                std::memcpy(drow + b * 128u, blk + 4u, 128u);
                std::memcpy(drow + cols + b * 4u, blk, 4u);
            }
        }
        return Status::ok();
    }

    const std::size_t row_bytes = (cols / blk_el) * blk_sz;
    out_dtype = DType::F16;
    out_buf.resize(numel * sizeof(uint16_t));
    auto* dst16 = reinterpret_cast<uint16_t*>(out_buf.data());
    const auto* sb = static_cast<const uint8_t*>(src);
    std::vector<float> tmp(cols);

    for (std::size_t r = 0; r < rows; ++r) {
        const uint8_t* row_ptr = sb + r * row_bytes;
        switch (ggml_type) {
            case 9: {
                const std::size_t nb = cols / 32u;
                for (std::size_t b = 0; b < nb; ++b) {
                    uint16_t dh = 0;
                    std::memcpy(&dh, row_ptr + b * 36u, 2u);
                    const float d = f16_to_f32(dh);
                    const auto* qs = reinterpret_cast<const int8_t*>(row_ptr + b * 36u + 4u);
                    for (int j = 0; j < 32; ++j) tmp[b * 32u + j] = d * static_cast<float>(qs[j]);
                }
                break;
            }
            case 15: {
                const std::size_t nb = cols / 256u;
                for (std::size_t b = 0; b < nb; ++b) {
                    float d = 0.0f;
                    std::memcpy(&d, row_ptr + b * 292u, 4u);
                    const auto* qs = reinterpret_cast<const int8_t*>(row_ptr + b * 292u + 4u);
                    for (int j = 0; j < 256; ++j) tmp[b * 256u + j] = d * static_cast<float>(qs[j]);
                }
                break;
            }
            case 34: dequantize_tq1_0_row(row_ptr, tmp.data(), static_cast<uint32_t>(cols)); break;
            case 35: dequantize_tq2_0_row(row_ptr, tmp.data(), static_cast<uint32_t>(cols)); break;
            case 40: dequantize_nvfp4_block_row(row_ptr, tmp.data(), static_cast<uint32_t>(cols), tensor_scale); break;
            case 41: {
                const std::size_t nb = cols / 128u;
                for (std::size_t b = 0; b < nb; ++b) {
                    uint16_t dh = 0;
                    std::memcpy(&dh, row_ptr + b * 18u, 2u);
                    const float d = f16_to_f32(dh);
                    const uint8_t* qs = row_ptr + b * 18u + 2u;
                    for (int j = 0; j < 128; ++j) {
                        const bool bit = ((qs[j >> 3] >> (j & 7)) & 1u) != 0;
                        tmp[b * 128u + j] = bit ? d : -d;
                    }
                }
                break;
            }
            case 42: dequantize_q2_0_row(row_ptr, tmp.data(), static_cast<uint32_t>(cols)); break;
            case 46: dequantize_mxfp8_block_row(row_ptr, tmp.data(), static_cast<uint32_t>(cols)); break;
            default: break;
        }
        for (std::size_t c = 0; c < cols; ++c) {
            dst16[r * cols + c] = f32_to_f16(tmp[c]);
        }
    }
    return Status::ok();
}

Status load_gguf_section_into_archive(const uint8_t* data, std::size_t size,
                                      const std::string& label, ModelArchive& archive) {
    if (!data || size < 24u) {
        return Status::invalid_argument("Embedded GGUF section truncated: " + label);
    }
    std::unordered_map<std::string, MetaVal> meta;
    return parse_gguf_buffer(data, size, label, archive, meta);
}

void populate_config_from_gguf_json(const JsonValue& kv_obj,
                                    ModelConfig& cfg,
                                    TokenizerSpec& tok) {
    if (!kv_obj.is_object()) return;
    std::unordered_map<std::string, MetaVal> meta;
    for (const auto& [k, v] : kv_obj.as_object()) {
        MetaVal mv;
        if (v.is_string()) {
            mv.v = v.as_string();
        } else if (v.is_bool()) {
            mv.v = v.as_bool();
        } else if (v.is_number()) {
            const double d = v.as_double();
            const int64_t iv = v.as_int();
            if (static_cast<double>(iv) == d) {
                mv.v = iv;
            } else {
                mv.v = d;
            }
        } else if (v.is_array()) {
            const auto& arr = v.as_array();
            if (!arr.empty()) {
                if (arr[0].is_string()) {
                    std::vector<std::string> sv;
                    sv.reserve(arr.size());
                    for (const auto& it : arr) sv.push_back(it.as_string());
                    mv.v = std::move(sv);
                } else if (k == "tokenizer.ggml.scores") {
                    std::vector<float> fv;
                    fv.reserve(arr.size());
                    for (const auto& it : arr) fv.push_back(static_cast<float>(it.as_double()));
                    mv.v = std::move(fv);
                } else if (k == "tokenizer.ggml.token_type" && arr[0].is_number()) {
                    std::vector<int64_t> ctrl_ids;
                    for (std::size_t idx = 0; idx < arr.size(); ++idx) {
                        if (arr[idx].as_int() == 3) ctrl_ids.push_back(static_cast<int64_t>(idx));
                    }
                    mv.v = std::move(ctrl_ids);
                } else if (arr[0].is_number() || arr[0].is_bool()) {
                    std::vector<int64_t> iv;
                    iv.reserve(arr.size());
                    for (const auto& it : arr) {
                        iv.push_back(it.is_bool() ? (it.as_bool() ? 1 : 0) : it.as_int());
                    }
                    mv.v = std::move(iv);
                }
            }
        }
        meta.emplace(k, std::move(mv));
    }
    populate_config_from_meta_map(meta, nullptr, cfg, tok);
}

StatusOr<std::unique_ptr<ModelArchive>> load_gguf(const std::string& path) {
    const auto shards = discover_gguf_shards(path);
    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Gguf;
    archive->source_path = path;

    std::unordered_map<std::string, MetaVal> meta;
    for (const auto& shard : shards) {
        auto mm_or = MmapFile::open(shard);
        if (!mm_or) return mm_or.status();
        archive->mapped_files.push_back(std::move(*mm_or));
        Status st = parse_single_gguf(archive->mapped_files.back(), *archive, meta);
        if (!st) return st;
    }

    populate_config_from_meta_map(meta, archive.get(), archive->config, archive->tokenizer);
    // Split fused GGUF blk.{l}.ffn_gate_up_exps.weight [E, 2*FF, H] into separate gate/up views
    for (uint32_t l = 0; l < archive->config.num_layers; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        const WeightTensor* gu = archive->find_tensor(bp + "ffn_gate_up_exps.weight");
        if (gu && gu->data && gu->shape.size() == 3 && (gu->shape[1] % 2) == 0 &&
            !archive->find_tensor(bp + "ffn_gate_exps.weight") && !archive->find_tensor(bp + "ffn_up_exps.weight")) {
            const uint32_t E = static_cast<uint32_t>(gu->shape[0]);
            const uint32_t ff = static_cast<uint32_t>(gu->shape[1] / 2);
            const uint32_t H = static_cast<uint32_t>(gu->shape[2]);
            const std::size_t half_eb = static_cast<std::size_t>(ff) * dtype_nbytes(gu->dtype, H);
            if (static_cast<std::size_t>(E) * 2u * half_eb <= gu->nbytes) {
                auto g_sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * half_eb);
                auto u_sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * half_eb);
                const auto* src_p = static_cast<const uint8_t*>(gu->data);
                for (uint32_t e = 0; e < E; ++e) {
                    std::memcpy(g_sp->data() + static_cast<std::size_t>(e) * half_eb,
                                src_p + static_cast<std::size_t>(e) * 2u * half_eb, half_eb);
                    std::memcpy(u_sp->data() + static_cast<std::size_t>(e) * half_eb,
                                src_p + (static_cast<std::size_t>(e) * 2u + 1u) * half_eb, half_eb);
                }
                archive->owned_buffers.push_back(g_sp);
                archive->owned_buffers.push_back(u_sp);
                WeightTensor gw{bp + "ffn_gate_exps.weight", gu->dtype, {static_cast<int64_t>(E), static_cast<int64_t>(ff), static_cast<int64_t>(H)}, g_sp->data(), g_sp->size(), gu->tensor_scale};
                WeightTensor uw{bp + "ffn_up_exps.weight",   gu->dtype, {static_cast<int64_t>(E), static_cast<int64_t>(ff), static_cast<int64_t>(H)}, u_sp->data(), u_sp->size(), gu->tensor_scale};
                archive->tensors[gw.name] = std::move(gw);
                archive->tensors[uw.name] = std::move(uw);
                archive->tensors.erase(bp + "ffn_gate_up_exps.weight");
            }
        }
    }

    SI_LOG_INFO("Loaded GGUF '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (%.1f MiB)",
                path.c_str(), archive->config.arch.c_str(), archive->config.num_layers,
                archive->config.hidden_size, archive->config.vocab_size, archive->tensors.size(),
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

} // namespace si
