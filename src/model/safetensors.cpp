#include "model/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#include "core/json.h"
#include "core/log.h"
#include "model/gguf.h"

namespace si {

namespace {

namespace fs = std::filesystem;

StatusOr<std::string> read_text_file(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return Status::io_error("Cannot read file: " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

StatusOr<DType> safetensors_dtype(const std::string& s) {
    if (s == "F32")   return DType::F32;
    if (s == "F16")   return DType::F16;
    if (s == "BF16")  return DType::BF16;
    if (s == "I8")    return DType::I8;
    if (s == "I32")   return DType::I32;
    if (s == "F8_E4M3" || s == "FP8_E4M3") return DType::FP8_E4M3;
    return Status::unimplemented("Unsupported safetensors dtype: " + s);
}

Status parse_safetensors_file(const MmapFile& mm, ModelArchive& archive) {
    if (mm.size() < 8) {
        return Status::invalid_argument("Truncated safetensors file: " + mm.path());
    }
    uint64_t header_len = 0;
    std::memcpy(&header_len, mm.data(), sizeof(uint64_t));
    if (8 + header_len > mm.size()) {
        return Status::invalid_argument("Safetensors header_len exceeds file size: " + mm.path());
    }

    const std::string_view header_sv(reinterpret_cast<const char*>(mm.data() + 8),
                                     static_cast<std::size_t>(header_len));
    auto json_or = parse_json(header_sv);
    if (!json_or) return json_or.status();
    if (!json_or->is_object()) {
        return Status::invalid_argument("Safetensors header is not a JSON object");
    }

    const std::size_t data_base = 8 + static_cast<std::size_t>(header_len);

    for (const auto& [name, val] : json_or->as_object()) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) continue;

        const auto* dt_v = val.find("dtype");
        const auto* shape_v = val.find("shape");
        const auto* offsets_v = val.find("data_offsets");
        if (!dt_v || !shape_v || !offsets_v || !offsets_v->is_array() ||
            offsets_v->as_array().size() != 2) {
            return Status::invalid_argument("Malformed safetensors entry: " + name);
        }

        auto dt_or = safetensors_dtype(dt_v->as_string());
        if (!dt_or) return dt_or.status();

        const uint64_t begin = static_cast<uint64_t>(offsets_v->as_array()[0].as_int());
        const uint64_t end = static_cast<uint64_t>(offsets_v->as_array()[1].as_int());
        if (end < begin || data_base + end > mm.size()) {
            return Status::invalid_argument("Safetensors data_offsets out of bounds for " + name);
        }

        WeightTensor wt;
        wt.name = name;
        wt.dtype = *dt_or;
        for (const auto& dv : shape_v->as_array()) {
            wt.shape.push_back(dv.as_int());
        }
        wt.data = mm.data() + data_base + begin;
        wt.nbytes = static_cast<std::size_t>(end - begin);
        archive.tensors.emplace(wt.name, std::move(wt));
    }
    return Status::ok();
}

void parse_hf_config_json(const JsonValue& root, ModelConfig& cfg) {
    if (!root.is_object()) return;

    if (const auto* mt = root.find("model_type"); mt && mt->is_string()) {
        const std::string& m = mt->as_string();
        if (m == "qwen3_moe") cfg.arch = "qwen3moe";
        else if (m == "qwen3") cfg.arch = "qwen3";
        else if (m == "qwen2") cfg.arch = "qwen2";
        else if (m == "gemma3_text" || m == "gemma3") cfg.arch = "gemma3";
        else if (m == "gemma2") cfg.arch = "gemma2";
        else if (m == "gemma") cfg.arch = "gemma";
        else if (m == "mistral") cfg.arch = "mistral";
        else if (m == "deepseek_v2" || m == "deepseek_v3") cfg.arch = "deepseek2";
        else cfg.arch = m;
    }

    auto read_u32 = [&](const char* k, uint32_t& dst) {
        if (const auto* v = root.find(k); v && v->is_number()) {
            dst = static_cast<uint32_t>(v->as_int());
        }
    };
    auto read_f32 = [&](const char* k, float& dst) {
        if (const auto* v = root.find(k); v && v->is_number()) {
            dst = static_cast<float>(v->as_double());
        }
    };

    read_u32("vocab_size", cfg.vocab_size);
    read_u32("hidden_size", cfg.hidden_size);
    read_u32("intermediate_size", cfg.intermediate_size);
    read_u32("num_hidden_layers", cfg.num_layers);
    read_u32("num_attention_heads", cfg.num_heads);
    read_u32("num_key_value_heads", cfg.num_kv_heads);
    read_u32("head_dim", cfg.head_dim);
    read_u32("max_position_embeddings", cfg.max_seq_len);
    read_f32("rms_norm_eps", cfg.rms_norm_eps);
    read_f32("rope_theta", cfg.rope_theta);

    read_u32("num_experts", cfg.num_experts);
    read_u32("num_local_experts", cfg.num_experts);
    read_u32("n_routed_experts", cfg.num_experts);
    read_u32("num_experts_per_tok", cfg.num_experts_per_tok);
    read_u32("moe_intermediate_size", cfg.moe_intermediate_size);

    read_u32("sliding_window", cfg.sliding_window);
    read_u32("sliding_window_pattern", cfg.sliding_window_pattern);
    read_f32("attn_logit_softcapping", cfg.attn_logit_softcapping);
    read_f32("final_logit_softcapping", cfg.final_logit_softcapping);

    // DeepSeek MLA fields
    read_u32("kv_lora_rank", cfg.kv_lora_rank);
    read_u32("q_lora_rank", cfg.q_lora_rank);
    read_u32("qk_nope_head_dim", cfg.qk_nope_head_dim);
    read_u32("qk_rope_head_dim", cfg.qk_rope_head_dim);
    read_u32("v_head_dim", cfg.v_head_dim);

    if (const auto* act = root.find("hidden_act"); act && act->is_string()) {
        const auto& a = act->as_string();
        if (a.find("gelu") != std::string::npos) cfg.use_gelu = true;
    }
    if (const auto* act = root.find("hidden_activation"); act && act->is_string()) {
        const auto& a = act->as_string();
        if (a.find("gelu") != std::string::npos) cfg.use_gelu = true;
    }

    if (cfg.arch.rfind("gemma", 0) == 0) {
        cfg.use_gelu = true;
        cfg.rms_norm_add_one = true;
        if (cfg.hidden_size > 0) cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        if (cfg.arch == "gemma2" && cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 2;
        } else if ((cfg.arch == "gemma3" || cfg.arch == "gemma4") && cfg.sliding_window > 0 &&
                   cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 6;
        }
    }

    if (cfg.is_mla()) {
        if (cfg.qk_nope_head_dim > 0 && cfg.qk_rope_head_dim > 0) {
            cfg.head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        }
        if (cfg.v_head_dim == 0) cfg.v_head_dim = cfg.head_dim;
        cfg.num_kv_heads = cfg.num_heads;
    }

    if (const auto* v = root.find("tie_word_embeddings"); v && v->is_bool()) {
        cfg.tie_word_embeddings = v->as_bool();
    }
    if (const auto* v = root.find("norm_topk_prob"); v && v->is_bool()) {
        cfg.norm_topk_prob = v->as_bool();
    }
    if (const auto* v = root.find("bos_token_id"); v && v->is_number()) {
        cfg.bos_token_id = static_cast<int32_t>(v->as_int());
    }
    if (const auto* v = root.find("eos_token_id")) {
        if (v->is_number()) {
            cfg.eos_token_id = static_cast<int32_t>(v->as_int());
        } else if (v->is_array() && !v->as_array().empty()) {
            cfg.eos_token_id = static_cast<int32_t>(v->as_array()[0].as_int());
        }
    }

    if (cfg.num_kv_heads == 0) cfg.num_kv_heads = cfg.num_heads;
    if (cfg.head_dim == 0 && cfg.num_heads > 0) cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    if (cfg.moe_intermediate_size == 0) cfg.moe_intermediate_size = cfg.intermediate_size;
}

void parse_hf_tokenizer_json(const JsonValue& root, TokenizerSpec& tok) {
    if (!root.is_object()) return;
    const auto* model = root.find("model");
    if (!model || !model->is_object()) return;

    if (const auto* t = model->find("type"); t && t->is_string()) {
        tok.model_type = (t->as_string() == "Unigram") ? "unigram" : "bpe";
    }

    if (const auto* vocab = model->find("vocab")) {
        if (vocab->is_object()) {
            // BPE: {"token": id, ...}
            int64_t max_id = -1;
            for (const auto& [_, idv] : vocab->as_object()) {
                max_id = std::max(max_id, idv.as_int());
            }
            if (max_id >= 0) {
                tok.vocab.assign(static_cast<std::size_t>(max_id + 1), "");
                for (const auto& [piece, idv] : vocab->as_object()) {
                    const int64_t id = idv.as_int();
                    if (id >= 0) tok.vocab[static_cast<std::size_t>(id)] = piece;
                }
            }
        } else if (vocab->is_array()) {
            // Unigram: [["piece", score], ...]
            tok.vocab.reserve(vocab->as_array().size());
            tok.scores.reserve(vocab->as_array().size());
            for (const auto& item : vocab->as_array()) {
                if (item.is_array() && item.as_array().size() >= 2) {
                    tok.vocab.push_back(item.as_array()[0].as_string());
                    tok.scores.push_back(static_cast<float>(item.as_array()[1].as_double()));
                }
            }
        }
    }

    if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
        for (const auto& item : added->as_array()) {
            const auto* idv = item.find("id");
            const auto* content = item.find("content");
            if (idv && content && idv->is_number() && content->is_string()) {
                const std::size_t id = static_cast<std::size_t>(idv->as_int());
                if (id >= tok.vocab.size()) tok.vocab.resize(id + 1);
                tok.vocab[id] = content->as_string();
            }
        }
    }

    if (const auto* merges = model->find("merges"); merges && merges->is_array()) {
        tok.merges.reserve(merges->as_array().size());
        for (const auto& m : merges->as_array()) {
            if (m.is_string()) {
                tok.merges.push_back(m.as_string());
            } else if (m.is_array() && m.as_array().size() == 2) {
                tok.merges.push_back(m.as_array()[0].as_string() + " " + m.as_array()[1].as_string());
            }
        }
    }
}

} // namespace

StatusOr<std::unique_ptr<ModelArchive>> load_safetensors(const std::string& path) {
    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Safetensors;
    archive->source_path = path;

    fs::path p(path);
    std::vector<fs::path> shard_paths;
    fs::path dir;

    if (fs::is_directory(p)) {
        dir = p;
        fs::path index_path = dir / "model.safetensors.index.json";
        if (fs::exists(index_path)) {
            auto txt = read_text_file(index_path);
            if (!txt) return txt.status();
            auto j = parse_json(*txt);
            if (!j) return j.status();
            std::set<std::string> unique_files;
            if (const auto* wm = j->find("weight_map"); wm && wm->is_object()) {
                for (const auto& [_, fname] : wm->as_object()) {
                    unique_files.insert(fname.as_string());
                }
            }
            for (const auto& fn : unique_files) shard_paths.push_back(dir / fn);
        } else if (fs::exists(dir / "model.safetensors")) {
            shard_paths.push_back(dir / "model.safetensors");
        } else {
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                    shard_paths.push_back(entry.path());
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
    } else {
        dir = p.parent_path();
        shard_paths.push_back(p);
    }

    if (shard_paths.empty()) {
        return Status::not_found("No .safetensors files found at: " + path);
    }

    for (const auto& sp : shard_paths) {
        auto mm_or = MmapFile::open(sp.string());
        if (!mm_or) return mm_or.status();
        archive->mapped_files.push_back(std::move(*mm_or));
        Status st = parse_safetensors_file(archive->mapped_files.back(), *archive);
        if (!st) return st;
    }

    // Load config.json if present.
    if (fs::exists(dir / "config.json")) {
        auto txt = read_text_file(dir / "config.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_hf_config_json(*j, archive->config);
        }
    }

    // Load tokenizer.json if present.
    if (fs::exists(dir / "tokenizer.json")) {
        auto txt = read_text_file(dir / "tokenizer.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_hf_tokenizer_json(*j, archive->tokenizer);
        }
    }
    // Load chat_template from tokenizer_config.json if present.
    if (fs::exists(dir / "tokenizer_config.json")) {
        auto txt = read_text_file(dir / "tokenizer_config.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j && j->is_object()) {
                if (const auto* ct = j->find("chat_template"); ct && ct->is_string()) {
                    archive->tokenizer.chat_template = ct->as_string();
                }
            }
        }
    }
    archive->tokenizer.bos_id = archive->config.bos_token_id;
    archive->tokenizer.eos_id = archive->config.eos_token_id;

    archive->config.has_qk_norm =
        (archive->find_tensor("model.layers.0.self_attn.q_norm.weight") != nullptr);
    archive->config.has_qkv_bias =
        (archive->find_tensor("model.layers.0.self_attn.q_proj.bias") != nullptr);
    if (archive->find_tensor("lm_head.weight") == nullptr) {
        archive->config.tie_word_embeddings = true;
    }
    if (archive->config.name.empty()) {
        archive->config.name = dir.filename().string();
    }

    SI_LOG_INFO("Loaded Safetensors '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (%.1f MiB)",
                path.c_str(), archive->config.arch.c_str(), archive->config.num_layers,
                archive->config.hidden_size, archive->config.vocab_size, archive->tensors.size(),
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

StatusOr<std::unique_ptr<ModelArchive>> load_model_archive(const std::string& path) {
    if (path.ends_with(".gguf")) {
        return load_gguf(path);
    }
    return load_safetensors(path);
}

} // namespace si
