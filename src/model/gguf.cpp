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

#include "core/log.h"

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
        return def;
    }
    int64_t as_i64(int64_t def = 0) const noexcept {
        if (auto* p = std::get_if<int64_t>(&v)) return *p;
        if (auto* p = std::get_if<uint64_t>(&v)) return static_cast<int64_t>(*p);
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
    bool remaining(std::size_t n) const noexcept { return pos_ + n <= size_; }

    template <typename T>
    bool read(T& out) noexcept {
        if (!remaining(sizeof(T))) return false;
        std::memcpy(&out, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || !remaining(static_cast<std::size_t>(len))) return false;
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
            return cur.read(len) && cur.skip(static_cast<std::size_t>(len));
        }
        default: return false;
    }
}

bool read_meta_value(Cursor& cur, GgufValType t, const std::string& key, MetaVal& out) {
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
            if (!cur.read(elem_type_raw) || !cur.read(count)) return false;
            const auto elem_type = static_cast<GgufValType>(elem_type_raw);

            // Capture tokenizer arrays and small architecture schedule/PLE metadata arrays; skip unrelated large arrays.
            const bool keep_strings = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
            const bool keep_floats = (key == "tokenizer.ggml.scores");
            const bool keep_ints =
                (count <= 4096) &&
                (key.find(".ple.") != std::string::npos ||
                 key.find(".recurrent_layers") != std::string::npos ||
                 key.find(".compress_ratios") != std::string::npos ||
                 key.find(".head_count_kv") != std::string::npos ||
                 key.find(".sliding_window_pattern") != std::string::npos ||
                 key.find(".feed_forward_length") != std::string::npos ||
                 key.find(".expert_feed_forward_length") != std::string::npos);

            if (keep_strings && elem_type == GgufValType::String) {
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
                std::vector<int64_t> arr;
                arr.reserve(static_cast<std::size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    MetaVal elem;
                    if (!read_meta_value(cur, elem_type, "", elem)) return false;
                    if (elem_type == GgufValType::Bool) {
                        arr.push_back(elem.as_bool(false) ? 1 : 0);
                    } else {
                        arr.push_back(elem.as_i64(0));
                    }
                }
                out.v = std::move(arr);
                return true;
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (elem_type == GgufValType::Array) {
                    MetaVal dummy;
                    if (!read_meta_value(cur, elem_type, "", dummy)) return false;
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
        case 29: return DType::IQ1_M;
        case 30: return DType::BF16;
        case 39: return DType::MXFP4;
        default:
            return Status::unimplemented("Unsupported GGML tensor type id: " + std::to_string(ggml_type));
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

Status parse_single_gguf(const MmapFile& mm, ModelArchive& archive,
                         std::unordered_map<std::string, MetaVal>& meta) {
    Cursor cur(mm.data(), mm.size());

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read(magic) || !cur.read(version) || !cur.read(n_tensors) || !cur.read(n_kv)) {
        return Status::invalid_argument("Truncated GGUF header in " + mm.path());
    }
    if (magic != kGgufMagic) {
        return Status::invalid_argument("Invalid GGUF magic in " + mm.path());
    }
    if (version < 2 || version > 3) {
        return Status::unimplemented("Unsupported GGUF version " + std::to_string(version));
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

    struct RawTensorInfo {
        std::string name;
        std::vector<int64_t> shape;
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
        std::size_t numel = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!cur.read(dim)) return Status::invalid_argument("Truncated GGUF tensor dims");
            ggml_dims[d] = static_cast<int64_t>(dim);
            numel *= static_cast<std::size_t>(dim);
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
        auto dt_or = ggml_type_to_dtype(ggml_type);
        if (!dt_or) return dt_or.status();
        ti.dtype = *dt_or;
        ti.nbytes = dtype_nbytes(ti.dtype, numel);
        raw_tensors.push_back(std::move(ti));
    }

    uint64_t alignment = 32;
    if (auto it = meta.find("general.alignment"); it != meta.end()) {
        const uint64_t a = it->second.as_u64(32);
        if (a > 0 && (a & (a - 1)) == 0) alignment = a;
    }

    const std::size_t data_base = ((cur.pos() + alignment - 1) / alignment) * alignment;
    if (data_base > mm.size()) {
        return Status::invalid_argument("GGUF tensor data section exceeds file size");
    }

    for (auto& ti : raw_tensors) {
        const std::size_t abs_off = data_base + static_cast<std::size_t>(ti.offset);
        if (abs_off + ti.nbytes > mm.size()) {
            return Status::invalid_argument("GGUF tensor '" + ti.name + "' extends past EOF");
        }
        WeightTensor wt;
        wt.name = ti.name;
        wt.dtype = ti.dtype;
        wt.shape = std::move(ti.shape);
        wt.data = mm.data() + abs_off;
        wt.nbytes = ti.nbytes;
        archive.tensors.emplace(wt.name, std::move(wt));
    }

    return Status::ok();
}

} // namespace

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

    auto get_u32 = [&](const std::string& k, uint32_t def) -> uint32_t {
        auto it = meta.find(k);
        return it == meta.end() ? def : static_cast<uint32_t>(it->second.as_u64(def));
    };
    auto get_f32 = [&](const std::string& k, float def) -> float {
        auto it = meta.find(k);
        return it == meta.end() ? def : static_cast<float>(it->second.as_f64(def));
    };

    ModelConfig& cfg = archive->config;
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
    cfg.moe_latent_size = get_u32(p + ".moe_latent_size", 0);
    cfg.expert_weights_scale = get_f32(p + ".expert_weights_scale", 1.0f);
    if (auto it = meta.find(p + ".expert_weights_norm"); it != meta.end()) {
        cfg.norm_topk_prob = it->second.as_bool(true);
    }
    if (get_u32(p + ".expert_gating_func", 0) == 2u) {
        cfg.expert_gating_sigmoid = true;
    }
    if (auto it = meta.find(p + ".router_bias_space"); it != meta.end()) {
        cfg.router_bias_on_logits = (it->second.as_str() == "logit");
    }

    // Gemma / Mistral / DeepSeek MLA / Qwen4-Exp metadata
    cfg.sliding_window = get_u32(p + ".attention.sliding_window", 0);
    cfg.attn_logit_softcapping = get_f32(p + ".attn_logit_softcapping", 0.0f);
    cfg.final_logit_softcapping = get_f32(p + ".final_logit_softcapping", 0.0f);
    cfg.kv_lora_rank = get_u32(p + ".attention.kv_lora_rank", 0);
    cfg.q_lora_rank = get_u32(p + ".attention.q_lora_rank", 0);
    cfg.qk_rope_head_dim = get_u32(p + ".rope.dimension_count", 0);
    const uint32_t val_len = get_u32(p + ".attention.value_length", 0);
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

    const uint32_t key_len = get_u32(p + ".attention.key_length", 0);
    if (key_len > 0) {
        cfg.head_dim = key_len;
    } else if (cfg.num_heads > 0) {
        cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    }
    if (cfg.qk_rope_head_dim > 0 && cfg.qk_rope_head_dim < cfg.head_dim && !cfg.is_mla()) {
        cfg.rope_dim = cfg.qk_rope_head_dim;
    }
    if (p == "gemma4" && cfg.num_layers > 0) {
        // Parse per-layer sliding_window_pattern array (1=SWA, 0=full attention)
        if (auto it = meta.find(p + ".attention.sliding_window_pattern"); it != meta.end()) {
            if (auto* arr = std::get_if<std::vector<int64_t>>(&it->second.v); arr && arr->size() >= cfg.num_layers) {
                cfg.layer_is_full_attn.resize(cfg.num_layers);
                for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                    cfg.layer_is_full_attn[l] = ((*arr)[l] == 0) ? 1u : 0u;
                }
            }
        }
        cfg.num_kv_shared_layers = get_u32(p + ".attention.shared_kv_layers", 0);
        if (cfg.num_kv_shared_layers > 0 && cfg.num_kv_shared_layers < cfg.num_layers) {
            const uint32_t n_own = cfg.num_layers - cfg.num_kv_shared_layers;
            cfg.layer_kv_source.assign(cfg.num_layers, -1);
            for (uint32_t l = n_own; l < cfg.num_layers; ++l) {
                const bool full = cfg.is_full_attn_layer(l);
                int32_t src = -1;
                for (int32_t j = static_cast<int32_t>(n_own) - 1; j >= 0; --j) {
                    if (cfg.is_full_attn_layer(static_cast<uint32_t>(j)) == full) { src = j; break; }
                }
                cfg.layer_kv_source[l] = src;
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
        // Detect proportional RoPE rotary dimension from rope_freqs.weight (entries < 1e10 are rotated)
        if (const auto* rf = archive->find_tensor("rope_freqs.weight"); rf && rf->data && rf->dtype == DType::F32 && !rf->shape.empty()) {
            const uint32_t nf = static_cast<uint32_t>(rf->shape[0]);
            const auto* fp = static_cast<const float*>(rf->data);
            uint32_t n_rot = 0;
            for (uint32_t i = 0; i < nf; ++i) {
                if (fp[i] < 1e10f) ++n_rot;
            }
            if (n_rot > 0 && n_rot < nf) {
                rdim_full = n_rot * 2u;
                cfg.proportional_rope = true;
            }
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
        if (hd_swa > 0 && hd_full != hd_swa) {
            cfg.head_dim = hd_swa;
            cfg.layer_head_dim.resize(cfg.num_layers);
            if (!had_kv_arr) cfg.layer_kv_heads.resize(cfg.num_layers);
            cfg.layer_rope_theta.resize(cfg.num_layers);
            cfg.layer_rope_dim.resize(cfg.num_layers);
            uint32_t max_kv = 0;
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const bool full = cfg.is_full_attn_layer(l);
                cfg.layer_head_dim[l] = full ? hd_full : hd_swa;
                if (!had_kv_arr) cfg.layer_kv_heads[l] = full ? kv_full : kv_swa;
                max_kv = std::max(max_kv, cfg.layer_kv_heads[l]);
                cfg.layer_rope_theta[l] = full ? theta_full : theta_swa;
                cfg.layer_rope_dim[l] = full ? rdim_full : rdim_swa;
            }
            if (max_kv > 0) cfg.num_kv_heads = max_kv;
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

    // Qwen4-Exp Hyper-Connections, QSA Indexer & PLE n-gram metadata
    cfg.hc_count = get_u32(p + ".hyper_connection.count", 0);
    cfg.hc_low_rank = get_u32(p + ".hyper_connection.low_rank", 0);
    cfg.indexer_head_count = get_u32(p + ".attention.indexer.head_count", 0);
    cfg.indexer_head_dim = get_u32(p + ".attention.indexer.key_length", 0);
    cfg.indexer_top_k = get_u32(p + ".attention.indexer.top_k", 0);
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
    cfg.ple_embed_dim = get_u32(p + ".embedding_length_per_layer_input", 0);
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
    }

    // Check QK-norm, QKV-bias, and gated-Q across trunk layers (layer 0 may be GDN in hybrid models).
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
    {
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
    if (p == "llama" || p == "mistral" || p == "deepseek2" || p == "baichuan" || p == "internlm2") {
        cfg.rope_neox = false;
    } else {
        cfg.rope_neox = true;
    }

    // Tokenizer metadata
    TokenizerSpec& tok = archive->tokenizer;
    if (auto it = meta.find("tokenizer.ggml.model"); it != meta.end()) {
        const std::string m = it->second.as_str("gpt2");
        tok.model_type = (m == "llama" || m == "spm" || m == "unigram") ? "unigram" : "bpe";
        tok.byte_level_bpe = (m == "gpt2");
        if (m == "gemma4") tok.spm_space_bpe = true;
    }
    // Split fused GGUF blk.{l}.ffn_gate_up_exps.weight [E, 2*FF, H] into separate gate/up views
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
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
    tok.bos_id = static_cast<int32_t>(get_u32("tokenizer.ggml.bos_token_id", 1));
    tok.eos_id = static_cast<int32_t>(get_u32("tokenizer.ggml.eos_token_id", 2));
    if (auto it = meta.find("tokenizer.ggml.add_bos_token"); it != meta.end()) {
        tok.add_bos = it->second.as_bool(true);
    }
    cfg.bos_token_id = tok.bos_id;
    cfg.eos_token_id = tok.eos_id;

    if (const auto* emb = archive->find_tensor("token_embd.weight"); emb && !emb->shape.empty()) {
        cfg.vocab_size = static_cast<uint32_t>(emb->shape[0]);
    } else if (!tok.vocab.empty()) {
        cfg.vocab_size = static_cast<uint32_t>(tok.vocab.size());
    }

    SI_LOG_INFO("Loaded GGUF '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (%.1f MiB)",
                path.c_str(), cfg.arch.c_str(), cfg.num_layers, cfg.hidden_size, cfg.vocab_size,
                archive->tensors.size(),
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

} // namespace si
