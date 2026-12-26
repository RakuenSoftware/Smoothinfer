#include "runtime/lora.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "core/json.h"
#include "core/log.h"
#include "model/model_config.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

namespace fs = std::filesystem;

std::string strip_prefix(std::string s, const std::string& pref) {
    if (s.rfind(pref, 0) == 0) s.erase(0, pref.size());
    return s;
}

std::string strip_suffix(std::string s, const std::string& suf) {
    if (s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
        s.resize(s.size() - suf.size());
    }
    return s;
}

} // namespace

std::string LoraAdapter::canonical_target_name(const std::string& raw) {
    std::string s = raw;
    s = strip_prefix(s, "base_model.model.");
    s = strip_prefix(s, "model.");
    s = strip_suffix(s, ".lora_A.weight");
    s = strip_suffix(s, ".lora_B.weight");
    s = strip_suffix(s, ".lora_A.default.weight");
    s = strip_suffix(s, ".lora_B.default.weight");
    s = strip_suffix(s, ".weight");

    // Map GGUF names ("blk.N.attn_q", "blk.N.ffn_gate", ...) to canonical "layers.N.<proj>".
    if (s.rfind("blk.", 0) == 0) {
        auto dot = s.find('.', 4);
        if (dot != std::string::npos) {
            const std::string layer = s.substr(4, dot - 4);
            const std::string tail = s.substr(dot + 1);
            if (tail == "attn_q")      return "layers." + layer + ".q_proj";
            if (tail == "attn_k")      return "layers." + layer + ".k_proj";
            if (tail == "attn_v")      return "layers." + layer + ".v_proj";
            if (tail == "attn_output") return "layers." + layer + ".o_proj";
            if (tail == "ffn_gate")    return "layers." + layer + ".gate_proj";
            if (tail == "ffn_up")      return "layers." + layer + ".up_proj";
            if (tail == "ffn_down")    return "layers." + layer + ".down_proj";
        }
    }
    // Map HF names ("layers.N.self_attn.q_proj" / "layers.N.mlp.gate_proj") -> "layers.N.<proj>"
    if (auto pos = s.find(".self_attn."); pos != std::string::npos) {
        s.erase(pos, std::strlen(".self_attn"));
    } else if (auto pos2 = s.find(".mlp."); pos2 != std::string::npos) {
        s.erase(pos2, std::strlen(".mlp"));
    }
    return s;
}

std::shared_ptr<LoraAdapter> LoraAdapter::create_empty(const std::string& name, float default_scale) {
    auto a = std::make_shared<LoraAdapter>();
    a->name_ = name;
    a->default_scale_ = default_scale;
    return a;
}

void LoraAdapter::add_host_pair(const std::string& canonical_target, HostPair pair) {
    host_pairs_[canonical_target_name(canonical_target)] = std::move(pair);
}

StatusOr<std::shared_ptr<LoraAdapter>> LoraAdapter::load(const std::string& path) {
    fs::path p(path);
    fs::path st_path = p;
    fs::path cfg_path;
    if (fs::is_directory(p)) {
        cfg_path = p / "adapter_config.json";
        if (fs::exists(p / "adapter_model.safetensors")) {
            st_path = p / "adapter_model.safetensors";
        } else if (fs::exists(p / "adapter_model.bin")) {
            st_path = p / "adapter_model.bin";
        } else {
            fs::path found;
            for (const auto& entry : fs::directory_iterator(p)) {
                if (!entry.is_regular_file()) continue;
                const auto ext = entry.path().extension().string();
                if (ext == ".safetensors" || ext == ".gguf" || ext == ".rad" ||
                    ext == ".basalt" || ext == ".strata" || ext == ".onnx" ||
                    ext == ".pt" || ext == ".pth" || ext == ".bin") {
                    if (found.empty() || entry.path() < found) found = entry.path();
                }
            }
            if (found.empty()) {
                return Status::not_found("No supported LoRA adapter weights found in directory: " + path);
            }
            st_path = std::move(found);
        }
    } else {
        cfg_path = p.parent_path() / "adapter_config.json";
    }

    float lora_alpha = 16.0f;
    uint32_t cfg_r = 0;
    if (!cfg_path.empty() && fs::exists(cfg_path)) {
        std::ifstream f(cfg_path);
        std::ostringstream ss;
        ss << f.rdbuf();
        if (auto j = parse_json(ss.str()); j && j->is_object()) {
            if (const auto* av = j->find("lora_alpha"); av && av->is_number()) {
                lora_alpha = static_cast<float>(av->as_double());
            }
            if (const auto* rv = j->find("r"); rv && rv->is_number()) {
                cfg_r = static_cast<uint32_t>(rv->as_int());
            }
        }
    }

    auto ar_or = load_model_archive(st_path.string());
    if (!ar_or) return ar_or.status();
    const auto& ar = **ar_or;

    auto adapter = std::make_shared<LoraAdapter>();
    adapter->name_ = p.filename().string();
    adapter->default_scale_ = (cfg_r > 0) ? (lora_alpha / static_cast<float>(cfg_r)) : 1.0f;

    std::unordered_map<std::string, const WeightTensor*> a_map, b_map;
    for (const auto& [tname, wt] : ar.tensors) {
        if (tname.find("lora_A") != std::string::npos) {
            a_map[canonical_target_name(tname)] = &wt;
        } else if (tname.find("lora_B") != std::string::npos) {
            b_map[canonical_target_name(tname)] = &wt;
        }
    }

    for (const auto& [target, ta] : a_map) {
        auto bit = b_map.find(target);
        if (bit == b_map.end()) continue;
        const WeightTensor* tb = bit->second;
        if (ta->shape.size() != 2 || tb->shape.size() != 2) continue;
        const uint32_t rank = static_cast<uint32_t>(ta->shape[0]);
        const uint32_t in_dim = static_cast<uint32_t>(ta->shape[1]);
        const uint32_t out_dim = static_cast<uint32_t>(tb->shape[0]);
        if (rank == 0 || static_cast<uint32_t>(tb->shape[1]) != rank) continue;

        HostPair hp{};
        hp.rank = rank;
        hp.in_dim = in_dim;
        hp.out_dim = out_dim;
        hp.scale = (cfg_r > 0) ? (lora_alpha / static_cast<float>(cfg_r))
                               : (lora_alpha / static_cast<float>(rank));
        hp.a_f32.resize(static_cast<std::size_t>(rank) * in_dim);
        hp.b_f32.resize(static_cast<std::size_t>(out_dim) * rank);
        const std::size_t a_rb = dtype_nbytes(ta->dtype, in_dim);
        const auto* a_src = static_cast<const uint8_t*>(ta->data);
        for (uint32_t r = 0; r < rank; ++r) {
            dequantize_row(ta->dtype, a_src + static_cast<std::size_t>(r) * a_rb,
                           hp.a_f32.data() + static_cast<std::size_t>(r) * in_dim, in_dim);
        }
        if (ta->tensor_scale != 1.0f) {
            for (float& v : hp.a_f32) v *= ta->tensor_scale;
        }
        const std::size_t b_rb = dtype_nbytes(tb->dtype, rank);
        const auto* b_src = static_cast<const uint8_t*>(tb->data);
        for (uint32_t r = 0; r < out_dim; ++r) {
            dequantize_row(tb->dtype, b_src + static_cast<std::size_t>(r) * b_rb,
                           hp.b_f32.data() + static_cast<std::size_t>(r) * rank, rank);
        }
        if (tb->tensor_scale != 1.0f) {
            for (float& v : hp.b_f32) v *= tb->tensor_scale;
        }
        adapter->host_pairs_.emplace(target, std::move(hp));
    }

    SI_LOG_INFO("Loaded LoRA adapter '%s': %zu target matrices (scale=%.3f)",
                adapter->name_.c_str(), adapter->host_pairs_.size(), adapter->default_scale_);
    return adapter;
}

StatusOr<const LoraAdapter::DevicePair*> LoraAdapter::get_for_device(
    Device& dev, const std::string& canonical_target) {
    auto hit = host_pairs_.find(canonical_target);
    if (hit == host_pairs_.end()) return static_cast<const DevicePair*>(nullptr);

    const std::string key = dev.info().id + "|" + canonical_target;
    std::lock_guard<std::mutex> lock(cache_mu_);
    if (auto cit = dev_cache_.find(key); cit != dev_cache_.end()) {
        return &cit->second;
    }

    const HostPair& hp = hit->second;
    auto a_or = dev.allocate(hp.a_f32.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!a_or) return a_or.status();
    auto b_or = dev.allocate(hp.b_f32.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**a_or, 0, hp.a_f32.data(), (*a_or)->size_bytes());
    if (!st) return st;
    st = dev.copy_to_device(**b_or, 0, hp.b_f32.data(), (*b_or)->size_bytes());
    if (!st) return st;

    DevicePair dp{};
    dp.rank = hp.rank;
    dp.scale = hp.scale;
    dp.a_buf = std::move(*a_or);
    dp.b_buf = std::move(*b_or);
    auto [it, _] = dev_cache_.emplace(key, std::move(dp));
    return &it->second;
}

} // namespace si
