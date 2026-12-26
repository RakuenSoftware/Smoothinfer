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
#include "core/thread_pool.h"
#include "model/gguf.h"
#include "smoothinfer/quant.h"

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
    if (s == "I8" || s == "U8") return DType::I8;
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

    // Unwrap multimodal text_config (e.g. MuseGlimmerForConditionalGeneration, Gemma3ForConditionalGeneration)
    const JsonValue& text_root = (root.find("text_config") && root.find("text_config")->is_object())
                                     ? *root.find("text_config")
                                     : root;

    auto map_arch = [&](const std::string& m) {
        if (m == "qwen3_moe") cfg.arch = "qwen3moe";
        else if (m == "qwen3") cfg.arch = "qwen3";
        else if (m == "qwen2") cfg.arch = "qwen2";
        else if (m == "gemma4_text" || m == "gemma4") cfg.arch = "gemma4";
        else if (m == "gemma3_text" || m == "gemma3") cfg.arch = "gemma3";
        else if (m == "gemma2") cfg.arch = "gemma2";
        else if (m == "gemma") cfg.arch = "gemma";
        else if (m == "mistral") cfg.arch = "mistral";
        else if (m == "deepseek_v2" || m == "deepseek_v3") cfg.arch = "deepseek2";
        else if (m == "muse_glimmer" || m == "muse_glimmer_text" || m == "museglimmer") cfg.arch = "museglimmer";
        else cfg.arch = m;
    };
    if (const auto* mt = root.find("model_type"); mt && mt->is_string()) {
        map_arch(mt->as_string());
    } else if (const auto* mt2 = text_root.find("model_type"); mt2 && mt2->is_string()) {
        map_arch(mt2->as_string());
    }

    auto find_cfg = [&](const char* k) -> const JsonValue* {
        if (const auto* v = text_root.find(k)) return v;
        if (&text_root != &root) return root.find(k);
        return nullptr;
    };
    auto read_u32 = [&](const char* k, uint32_t& dst) {
        if (const auto* v = find_cfg(k); v && v->is_number()) {
            dst = static_cast<uint32_t>(v->as_int());
        }
    };
    auto read_f32 = [&](const char* k, float& dst) {
        if (const auto* v = find_cfg(k); v && v->is_number()) {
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
    read_f32("post_norm_eps", cfg.post_norm_eps);
    read_f32("qk_scale_factor", cfg.qk_scale_factor);
    read_f32("output_multiplier", cfg.output_multiplier);
    read_f32("rope_theta", cfg.rope_theta);
    if (const auto* rp = find_cfg("rope_parameters"); rp && rp->is_object()) {
        if (const auto* rt = rp->find("rope_theta"); rt && rt->is_number()) {
            cfg.rope_theta = static_cast<float>(rt->as_double());
        }
    }
    if (const auto* lrt = find_cfg("layer_rope_theta"); lrt && lrt->is_array()) {
        cfg.layer_rope_theta.clear();
        cfg.layer_rope_theta.reserve(lrt->as_array().size());
        for (const auto& item : lrt->as_array()) {
            cfg.layer_rope_theta.push_back(item.is_number() ? static_cast<float>(item.as_double()) : 0.0f);
        }
    }

    read_u32("num_experts", cfg.num_experts);
    read_u32("num_local_experts", cfg.num_experts);
    read_u32("n_routed_experts", cfg.num_experts);
    read_u32("num_experts_per_tok", cfg.num_experts_per_tok);
    read_u32("top_k_experts", cfg.num_experts_per_tok);
    read_u32("moe_intermediate_size", cfg.moe_intermediate_size);
    uint32_t global_head_dim = 0;
    uint32_t num_global_kv_heads = 0;
    read_u32("global_head_dim", global_head_dim);
    read_u32("num_global_key_value_heads", num_global_kv_heads);
    if (const auto* v = find_cfg("attention_k_eq_v"); v && v->is_bool()) {
        cfg.attn_k_eq_v = v->as_bool();
    }
    bool enable_moe_block = false;
    if (const auto* v = find_cfg("enable_moe_block"); v && v->is_bool()) {
        enable_moe_block = v->as_bool();
    }
    float slide_rope_theta = 0.0f;
    float full_rope_theta = 0.0f;
    float slide_rot_frac = 1.0f;
    float full_rot_frac = 1.0f;
    if (const auto* rp = find_cfg("rope_parameters"); rp && rp->is_object()) {
        if (const auto* sl = rp->find("sliding_attention"); sl && sl->is_object()) {
            if (const auto* rt = sl->find("rope_theta"); rt && rt->is_number())
                slide_rope_theta = static_cast<float>(rt->as_double());
            if (const auto* pf = sl->find("partial_rotary_factor"); pf && pf->is_number())
                slide_rot_frac = static_cast<float>(pf->as_double());
        }
        if (const auto* fl = rp->find("full_attention"); fl && fl->is_object()) {
            if (const auto* rt = fl->find("rope_theta"); rt && rt->is_number())
                full_rope_theta = static_cast<float>(rt->as_double());
            if (const auto* pf = fl->find("partial_rotary_factor"); pf && pf->is_number())
                full_rot_frac = static_cast<float>(pf->as_double());
            if (const auto* rty = fl->find("rope_type"); rty && rty->is_string() && rty->as_string() == "proportional")
                cfg.proportional_rope = true;
        }
    }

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

    // Hybrid Gated DeltaNet (GDN / Qwen3.5 / Qwen3-Next) fields
    read_u32("linear_conv_kernel_dim", cfg.gdn_conv_kernel);
    read_u32("linear_num_key_heads", cfg.gdn_num_k_heads);
    read_u32("linear_num_value_heads", cfg.gdn_num_v_heads);
    read_u32("linear_key_head_dim", cfg.gdn_head_k_dim);
    read_u32("linear_value_head_dim", cfg.gdn_head_v_dim);
    if (const auto* lt = find_cfg("layer_types"); lt && lt->is_array()) {
        bool any_lin = false;
        bool any_win = false;
        std::vector<uint8_t> lin_vec;
        std::vector<uint8_t> full_vec;
        lin_vec.reserve(lt->as_array().size());
        full_vec.reserve(lt->as_array().size());
        for (const auto& item : lt->as_array()) {
            const std::string s = item.is_string() ? item.as_string() : "";
            const bool is_lin = (s.find("linear") != std::string::npos ||
                                 s.find("gdn") != std::string::npos ||
                                 s.find("deltanet") != std::string::npos ||
                                 s.find("ssm") != std::string::npos);
            const bool is_full = (s == "full_attention");
            if (is_lin) any_lin = true;
            if (s == "sliding_attention") any_win = true;
            lin_vec.push_back(is_lin ? 1u : 0u);
            full_vec.push_back(is_full ? 1u : 0u);
        }
        if (any_lin) cfg.layer_is_gdn = std::move(lin_vec);
        if (any_win) cfg.layer_is_full_attn = std::move(full_vec);
    }

    // HuggingFace quantization_config (AWQ / GPTQ / blockwise FP8 / ModelOpt MXFP8 & NVFP4)
    if (const auto* qc = find_cfg("quantization_config"); qc && qc->is_object()) {
        if (const auto* qm = qc->find("quant_method"); qm && qm->is_string()) {
            cfg.quant_method = qm->as_string();
        }
        if (const auto* b = qc->find("bits"); b && b->is_number()) {
            cfg.quant_bits = static_cast<uint32_t>(b->as_int());
        }
        if (const auto* g = qc->find("group_size"); g && g->is_number()) {
            cfg.quant_group_size = static_cast<uint32_t>(g->as_int());
        }
        if (const auto* sy = qc->find("sym"); sy && sy->is_bool()) {
            cfg.quant_sym = sy->as_bool();
        }
        if (const auto* wbs = qc->find("weight_block_size"); wbs && wbs->is_array() && wbs->as_array().size() == 2) {
            cfg.fp8_block_r = static_cast<uint32_t>(wbs->as_array()[0].as_int());
            cfg.fp8_block_c = static_cast<uint32_t>(wbs->as_array()[1].as_int());
        }
        if (cfg.quant_method == "modelopt") {
            const auto* qa = qc->find("quant_algo");
            if (qa && qa->is_string() && qa->as_string().find("FP8") != std::string::npos) {
                cfg.weight_bytes_per_param = 1.03125f;
            } else {
                cfg.weight_bytes_per_param = 0.625f;
            }
        } else if (cfg.quant_method == "compressed-tensors") {
            const auto* fmt = qc->find("format");
            if (fmt && fmt->is_string() && fmt->as_string().find("nvfp4") != std::string::npos) {
                cfg.weight_bytes_per_param = 0.625f;
            }
        }
    }

    if (const auto* act = find_cfg("hidden_act"); act && act->is_string()) {
        const auto& a = act->as_string();
        if (a.find("gelu") != std::string::npos) cfg.use_gelu = true;
    }
    if (const auto* act = find_cfg("hidden_activation"); act && act->is_string()) {
        const auto& a = act->as_string();
        if (a.find("gelu") != std::string::npos) cfg.use_gelu = true;
    }

    if (cfg.arch == "gemma4") {
        cfg.use_gelu = true;
        cfg.rms_norm_add_one = false;
        cfg.final_norm_add_one = false;
        cfg.qk_norm_add_one = false;
        cfg.has_v_norm = true;
        cfg.attn_scale = 1.0f;
        read_u32("hidden_size_per_layer_input", cfg.gemma4_ple_dim);
        read_u32("num_kv_shared_layers", cfg.num_kv_shared_layers);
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
            if (const auto* dw = find_cfg("use_double_wide_mlp"); dw && dw->is_bool() && dw->as_bool() && cfg.intermediate_size > 0) {
                cfg.layer_ffn_len.assign(cfg.num_layers, cfg.intermediate_size);
                for (uint32_t l = n_own; l < cfg.num_layers; ++l) cfg.layer_ffn_len[l] = cfg.intermediate_size * 2u;
            }
        }
        if (cfg.hidden_size > 0) cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        if (cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0 && cfg.layer_is_full_attn.empty()) {
            cfg.sliding_window_pattern = 6;
        }
        if (enable_moe_block || cfg.is_moe()) {
            cfg.parallel_dense_and_moe = true;
            cfg.gemma4_router = true;
            cfg.norm_topk_prob = true;
        }
        if (cfg.num_layers > 0) {
            const uint32_t sl_hd = (cfg.head_dim > 0) ? cfg.head_dim : 256u;
            const uint32_t gl_hd = (global_head_dim > 0) ? global_head_dim : sl_hd;
            const uint32_t sl_kv = (cfg.num_kv_heads > 0) ? cfg.num_kv_heads : cfg.num_heads;
            const uint32_t gl_kv = (num_global_kv_heads > 0) ? num_global_kv_heads : sl_kv;
            const float sl_th = (slide_rope_theta > 0.0f) ? slide_rope_theta : 10000.0f;
            const float gl_th = (full_rope_theta > 0.0f) ? full_rope_theta : ((cfg.rope_theta > 0.0f) ? cfg.rope_theta : 1000000.0f);
            const uint32_t sl_rdim = static_cast<uint32_t>(std::lround(sl_hd * slide_rot_frac)) & ~1u;
            const uint32_t gl_rdim = static_cast<uint32_t>(std::lround(gl_hd * full_rot_frac)) & ~1u;
            cfg.layer_head_dim.resize(cfg.num_layers);
            cfg.layer_kv_heads.resize(cfg.num_layers);
            cfg.layer_rope_theta.resize(cfg.num_layers);
            cfg.layer_rope_dim.resize(cfg.num_layers);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const bool full = cfg.is_full_attn_layer(l);
                cfg.layer_head_dim[l] = full ? gl_hd : sl_hd;
                cfg.layer_kv_heads[l] = full ? gl_kv : sl_kv;
                cfg.layer_rope_theta[l] = full ? gl_th : sl_th;
                cfg.layer_rope_dim[l] = full ? gl_rdim : sl_rdim;
            }
            if (cfg.rope_theta <= 0.0f) cfg.rope_theta = gl_th;
        }
    } else if (cfg.arch.rfind("gemma", 0) == 0) {
        cfg.use_gelu = true;
        cfg.rms_norm_add_one = true;
        cfg.final_norm_add_one = true;
        cfg.qk_norm_add_one = true;
        if (cfg.hidden_size > 0) cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        if (cfg.arch == "gemma2" && cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 2;
        } else if (cfg.arch == "gemma3" && cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 6;
        }
    } else if (cfg.arch == "museglimmer") {
        cfg.use_gelu = false;
        cfg.rms_norm_add_one = true;
        cfg.final_norm_add_one = false;
        cfg.qk_norm_add_one = false;
        cfg.embed_norm = true;
        cfg.weightless_qk_norm = true;
        cfg.separate_attn_gate = true;
        if (cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 4;
        }
        if (cfg.post_norm_eps <= 0.0f) cfg.post_norm_eps = 1e-8f;
    }

    if (cfg.is_mla()) {
        if (cfg.qk_nope_head_dim > 0 && cfg.qk_rope_head_dim > 0) {
            cfg.head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        }
        if (cfg.v_head_dim == 0) cfg.v_head_dim = cfg.head_dim;
        cfg.num_kv_heads = cfg.num_heads;
    }

    if (const auto* v = find_cfg("tie_word_embeddings"); v && v->is_bool()) {
        cfg.tie_word_embeddings = v->as_bool();
    }
    if (const auto* v = find_cfg("norm_topk_prob"); v && v->is_bool()) {
        cfg.norm_topk_prob = v->as_bool();
    }
    if (const auto* v = find_cfg("bos_token_id"); v && v->is_number()) {
        cfg.bos_token_id = static_cast<int32_t>(v->as_int());
    }
    if (const auto* v = find_cfg("eos_token_id")) {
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

    if (const auto* dec = root.find("decoder"); dec && dec->is_object()) {
        if (const auto* dt = dec->find("type"); dt && dt->is_string() && dt->as_string() == "ByteLevel") {
            tok.byte_level_bpe = true;
        }
    }
    if (const auto* nrm = root.find("normalizer"); nrm && nrm->is_object()) {
        if (const auto* nt = nrm->find("type"); nt && nt->is_string() && nt->as_string() == "Replace") {
            if (const auto* ct = nrm->find("content"); ct && ct->is_string() && ct->as_string() == "\xE2\x96\x81") {
                tok.spm_space_bpe = true;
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

float read_scalar_f32(const WeightTensor& wt, std::size_t idx) noexcept {
    if (wt.dtype == DType::F32) return static_cast<const float*>(wt.data)[idx];
    if (wt.dtype == DType::F16) return f16_to_f32(static_cast<const uint16_t*>(wt.data)[idx]);
    if (wt.dtype == DType::BF16) return bf16_to_f32(static_cast<const uint16_t*>(wt.data)[idx]);
    return 0.0f;
}

// Unpacks HuggingFace AWQ, GPTQ, and Blockwise FP8 (weight_scale_inv) tensors in-place
// into native Smoothinfer weights (Q4_K when K%256==0 for 4-bit AWQ/GPTQ, else F16).
void unpack_quantized_safetensors(ModelArchive& archive) {
    const auto& cfg = archive.config;
    std::vector<std::string> fp8_targets;
    std::vector<std::string> mxfp8_targets;
    struct Nvfp4Target {
        std::string src_name;     // ".weight" (ModelOpt) or ".weight_packed" (compressed-tensors)
        std::string out_name;     // canonical ".weight"
        std::string scale_name;   // ".weight_scale"
        std::string scale2_name;  // ".weight_scale_2" or ".weight_global_scale"
        bool invert_scale2 = false; // true for compressed-tensors weight_global_scale (1 / gs)
        bool is_3d = false;       // true for stacked MoE experts [E, N, K/2]
    };
    std::vector<Nvfp4Target> nvfp4_split_targets;
    std::vector<Nvfp4Target> nvfp4_targets;
    std::vector<std::string> qweight_targets;

    if (cfg.arch == "museglimmer" || cfg.arch == "gemma4" || cfg.arch == "gemma3") {
        for (auto it = archive.tensors.begin(); it != archive.tensors.end(); ) {
            if (it->first.rfind("model.vision_", 0) == 0 ||
                it->first.rfind("model.audio_", 0) == 0 ||
                it->first.rfind("model.embed_vision.", 0) == 0 ||
                it->first.rfind("model.embed_audio.", 0) == 0 ||
                it->first.rfind("vision_tower.", 0) == 0 ||
                it->first.rfind("audio_tower.", 0) == 0) {
                it = archive.tensors.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto maybe_queue_nvfp4 = [&](const std::string& name, const WeightTensor& wt,
                                 const std::string& out_name, const std::string& sc_name,
                                 const std::string& s2_name, bool inv_s2) {
        const auto* sc = archive.find_tensor(sc_name);
        if (!sc || sc->dtype != DType::FP8_E4M3 || sc->shape.size() != wt.shape.size()) return;
        const bool is_2d = (wt.shape.size() == 2 && sc->shape[0] == wt.shape[0] && sc->shape[1] * 8 == wt.shape[1]);
        const bool is_3d = (wt.shape.size() == 3 && sc->shape[0] == wt.shape[0] &&
                            sc->shape[1] == wt.shape[1] && sc->shape[2] * 8 == wt.shape[2]);
        if (!is_2d && !is_3d) return;
        const int64_t K = (is_3d ? wt.shape[2] : wt.shape[1]) * 2;
        Nvfp4Target tgt{name, out_name, sc_name, s2_name, inv_s2, is_3d};
        if ((K % 64) == 0) {
            nvfp4_targets.push_back(std::move(tgt));
        } else if ((K % 32) == 0 && !is_3d && archive.find_tensor(s2_name) != nullptr) {
            nvfp4_split_targets.push_back(std::move(tgt));
        }
    };

    for (const auto& [name, wt] : archive.tensors) {
        if (wt.dtype == DType::FP8_E4M3 && name.ends_with(".weight")) {
            if (archive.find_tensor(name + "_scale_inv") != nullptr) {
                fp8_targets.push_back(name);
            } else if (const auto* sc = archive.find_tensor(name + "_scale");
                       sc && sc->dtype == DType::I8 && wt.shape.size() == 2 && sc->shape.size() == 2 &&
                       wt.shape[0] == sc->shape[0] && sc->shape[1] * 32 == wt.shape[1]) {
                mxfp8_targets.push_back(name);
            }
        } else if (wt.dtype == DType::I8 && name.ends_with(".weight") &&
                   (wt.shape.size() == 2 || wt.shape.size() == 3)) {
            maybe_queue_nvfp4(name, wt, name, name + "_scale", name + "_scale_2", false);
        } else if (wt.dtype == DType::I8 && name.ends_with(".weight_packed") &&
                   (wt.shape.size() == 2 || wt.shape.size() == 3)) {
            const std::string base = name.substr(0, name.size() - std::strlen(".weight_packed"));
            const bool has_gs = (archive.find_tensor(base + ".weight_global_scale") != nullptr);
            maybe_queue_nvfp4(name, wt, base + ".weight", base + ".weight_scale",
                              has_gs ? (base + ".weight_global_scale") : (base + ".weight_scale_2"),
                              has_gs);
        } else if (wt.dtype == DType::I32 && name.ends_with(".qweight")) {
            qweight_targets.push_back(name);
        }
    }

    // 0a. ModelOpt MXFP8 (group=32): pack [N, K] FP8_E4M3 + [N, K/32] U8 E8M0 -> per-row split DType::MXFP8
    if (!mxfp8_targets.empty()) {
        std::sort(mxfp8_targets.begin(), mxfp8_targets.end());
        ThreadPool pool;
        for (const std::string& wname : mxfp8_targets) {
            const WeightTensor* w_t = archive.find_tensor(wname);
            const WeightTensor* s_t = archive.find_tensor(wname + "_scale");
            if (!w_t || !s_t) continue;
            const uint32_t N = static_cast<uint32_t>(w_t->shape[0]);
            const uint32_t K = static_cast<uint32_t>(w_t->shape[1]);
            const uint32_t sc_cols = K >> 5u;
            const std::size_t rb = static_cast<std::size_t>(K) + sc_cols;
            auto sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(N) * rb);
            const auto* w_src = static_cast<const uint8_t*>(w_t->data);
            const auto* s_src = static_cast<const uint8_t*>(s_t->data);
            uint8_t* dst = sp->data();
            pool.parallel_for(N, [&](std::size_t b, std::size_t e) {
                for (std::size_t r = b; r < e; ++r) {
                    uint8_t* drow = dst + r * rb;
                    std::memcpy(drow, w_src + r * K, K);
                    std::memcpy(drow + K, s_src + r * sc_cols, sc_cols);
                }
            });
            archive.owned_buffers.push_back(sp);
            WeightTensor packed;
            packed.name = wname;
            packed.dtype = DType::MXFP8;
            packed.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
            packed.data = sp->data();
            packed.nbytes = sp->size();
            packed.tensor_scale = 1.0f;
            archive.tensors[wname] = std::move(packed);
            archive.tensors.erase(wname + "_scale");
        }
        SI_LOG_INFO("Packed %zu ModelOpt MXFP8 tensors into native per-row split DType::MXFP8", mxfp8_targets.size());
    }

    // 0b. ModelOpt / compressed-tensors NVFP4 (group=16, K%64!=0): pack into per-row split DType::NVFP4_SPLIT
    if (!nvfp4_split_targets.empty()) {
        std::sort(nvfp4_split_targets.begin(), nvfp4_split_targets.end(),
                  [](const Nvfp4Target& a, const Nvfp4Target& b) { return a.out_name < b.out_name; });
        ThreadPool pool;
        for (const auto& tgt : nvfp4_split_targets) {
            const WeightTensor* w_t = archive.find_tensor(tgt.src_name);
            const WeightTensor* s_t = archive.find_tensor(tgt.scale_name);
            const WeightTensor* s2_t = archive.find_tensor(tgt.scale2_name);
            if (!w_t || !s_t || !s2_t) continue;
            const uint32_t N = static_cast<uint32_t>(w_t->shape[0]);
            const uint32_t nib_cols = static_cast<uint32_t>(w_t->shape[1]);
            const uint32_t K = nib_cols * 2u;
            const uint32_t sc_cols = K >> 4u;
            const float raw_s2 = read_scalar_f32(*s2_t, 0);
            const float s2 = tgt.invert_scale2 ? ((raw_s2 != 0.0f) ? (1.0f / raw_s2) : 1.0f) : raw_s2;
            const std::size_t rb = static_cast<std::size_t>(nib_cols) + sc_cols;
            auto sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(N) * rb);
            const auto* w_src = static_cast<const uint8_t*>(w_t->data);
            const auto* s_src = static_cast<const uint8_t*>(s_t->data);
            uint8_t* dst = sp->data();
            pool.parallel_for(N, [&](std::size_t b, std::size_t e) {
                for (std::size_t r = b; r < e; ++r) {
                    uint8_t* drow = dst + r * rb;
                    std::memcpy(drow, w_src + r * nib_cols, nib_cols);
                    std::memcpy(drow + nib_cols, s_src + r * sc_cols, sc_cols);
                }
            });
            archive.owned_buffers.push_back(sp);
            WeightTensor packed;
            packed.name = tgt.out_name;
            packed.dtype = DType::NVFP4_SPLIT;
            packed.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
            packed.data = sp->data();
            packed.nbytes = sp->size();
            packed.tensor_scale = s2;
            if (tgt.src_name != tgt.out_name) archive.tensors.erase(tgt.src_name);
            archive.tensors[tgt.out_name] = std::move(packed);
            archive.tensors.erase(tgt.scale_name);
            archive.tensors.erase(tgt.scale2_name);
            const std::string pfx = tgt.out_name.substr(0, tgt.out_name.size() - std::strlen(".weight"));
            archive.tensors.erase(pfx + ".input_scale");
            archive.tensors.erase(pfx + ".input_global_scale");
        }
        SI_LOG_INFO("Packed %zu NVFP4 tensors into native per-row split DType::NVFP4_SPLIT", nvfp4_split_targets.size());
    }

    // 0c. HuggingFace ModelOpt & compressed-tensors NVFP4 (2D & 3D stacked MoE experts):
    //     Packed directly in parallel into contiguous DType::NVFP4 (BlockNVFP4, 40B/64 elems, zero F32 blowup!).
    for (const auto& tgt : nvfp4_targets) {
        const WeightTensor* w_t = archive.find_tensor(tgt.src_name);
        const WeightTensor* s_t = archive.find_tensor(tgt.scale_name);
        const WeightTensor* s2_t = archive.find_tensor(tgt.scale2_name);
        if (!w_t || !s_t) continue;
        auto read_s2 = [&](uint32_t idx) -> float {
            if (!s2_t || !s2_t->data) return 1.0f;
            std::size_t n_s2 = 1u;
            for (int64_t d : s2_t->shape) n_s2 *= static_cast<std::size_t>(std::max<int64_t>(1, d));
            const std::size_t si = (idx < n_s2) ? idx : 0u;
            const float v = read_scalar_f32(*s2_t, si);
            return tgt.invert_scale2 ? ((v != 0.0f) ? (1.0f / v) : 1.0f) : v;
        };
        if (tgt.is_3d) {
            const uint32_t E = static_cast<uint32_t>(w_t->shape[0]);
            const uint32_t N = static_cast<uint32_t>(w_t->shape[1]);
            const uint32_t K = static_cast<uint32_t>(w_t->shape[2] * 2);
            const std::size_t exp_q_bytes = static_cast<std::size_t>(N) * (K / 2u);
            const std::size_t exp_s_bytes = static_cast<std::size_t>(N) * (K / 16u);
            const std::size_t exp_out_bytes = static_cast<std::size_t>(N) * dtype_nbytes(DType::NVFP4, K);
            auto sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * exp_out_bytes);
            const auto* w_src = static_cast<const uint8_t*>(w_t->data);
            const auto* s_src = static_cast<const uint8_t*>(s_t->data);
            uint8_t* dst = sp->data();
            ThreadPool pool;
            pool.parallel_for(E, [&](std::size_t b, std::size_t e_end) {
                for (std::size_t e = b; e < e_end; ++e) {
                    pack_modelopt_nvfp4(w_src + e * exp_q_bytes,
                                        s_src + e * exp_s_bytes,
                                        read_s2(static_cast<uint32_t>(e)),
                                        dst + e * exp_out_bytes, N, K);
                }
            });
            archive.owned_buffers.push_back(sp);
            WeightTensor packed;
            packed.name = tgt.out_name;
            packed.dtype = DType::NVFP4;
            packed.shape = {static_cast<int64_t>(E), static_cast<int64_t>(N), static_cast<int64_t>(K)};
            packed.data = sp->data();
            packed.nbytes = sp->size();
            if (tgt.src_name != tgt.out_name) archive.tensors.erase(tgt.src_name);
            archive.tensors[tgt.out_name] = std::move(packed);
        } else {
            const uint32_t N = static_cast<uint32_t>(w_t->shape[0]);
            const uint32_t K = static_cast<uint32_t>(w_t->shape[1] * 2);
            const std::size_t out_bytes = static_cast<std::size_t>(N) * dtype_nbytes(DType::NVFP4, K);
            auto sp = std::make_shared<std::vector<uint8_t>>(out_bytes);
            pack_modelopt_nvfp4(static_cast<const uint8_t*>(w_t->data),
                                static_cast<const uint8_t*>(s_t->data),
                                read_s2(0u), sp->data(), N, K);
            archive.owned_buffers.push_back(sp);
            WeightTensor packed;
            packed.name = tgt.out_name;
            packed.dtype = DType::NVFP4;
            packed.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
            packed.data = sp->data();
            packed.nbytes = sp->size();
            if (tgt.src_name != tgt.out_name) archive.tensors.erase(tgt.src_name);
            archive.tensors[tgt.out_name] = std::move(packed);
        }
        archive.tensors.erase(tgt.scale_name);
        archive.tensors.erase(tgt.scale2_name);
        const std::string prefix = tgt.out_name.substr(0, tgt.out_name.size() - std::strlen(".weight"));
        archive.tensors.erase(prefix + ".input_scale");
        archive.tensors.erase(prefix + ".input_global_scale");
    }
    if (!nvfp4_targets.empty()) {
        SI_LOG_INFO("Packed %zu NVFP4 Safetensors tensors directly into native DType::NVFP4",
                    nvfp4_targets.size());
    }

    // 0d. Normalize stacked 3D MoE expert tensors (e.g. Gemma 4 / HF v5 experts.gate_up_proj [E, 2*FF, H] & down_proj [E, H, FF])
    //     and stack uniform per-expert NVFP4/NVFP4_SPLIT tensors into contiguous blk.{l}.ffn_{gate,up,down}_exps.weight
    //     so Smoothinfer's 3-regime MoE placement & op_moe_fused_ffn engage with zero F32 expansion!
    if (cfg.is_moe() && cfg.num_layers > 0 && cfg.num_experts > 0) {
        const uint32_t E = cfg.num_experts;
        uint32_t normalized_3d_layers = 0u;
        uint32_t stacked_2d_layers = 0u;
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const std::string g_pre = "blk." + std::to_string(l) + ".";
            if (archive.find_tensor(g_pre + "ffn_gate_exps.weight") &&
                archive.find_tensor(g_pre + "ffn_up_exps.weight") &&
                archive.find_tensor(g_pre + "ffn_down_exps.weight")) {
                continue;
            }
            const std::string p0 = "model.layers." + std::to_string(l) + ".experts.";
            const std::string p1 = "model.layers." + std::to_string(l) + ".mlp.experts.";
            const WeightTensor* gu3 = archive.find_tensor(p0 + "gate_up_proj");
            if (!gu3) gu3 = archive.find_tensor(p0 + "gate_up_proj.weight");
            if (!gu3) gu3 = archive.find_tensor(p1 + "gate_up_proj");
            if (!gu3) gu3 = archive.find_tensor(p1 + "gate_up_proj.weight");
            const WeightTensor* dn3 = archive.find_tensor(p0 + "down_proj");
            if (!dn3) dn3 = archive.find_tensor(p0 + "down_proj.weight");
            if (!dn3) dn3 = archive.find_tensor(p1 + "down_proj");
            if (!dn3) dn3 = archive.find_tensor(p1 + "down_proj.weight");
            if (gu3 && dn3 && gu3->shape.size() == 3 && dn3->shape.size() == 3 &&
                static_cast<uint32_t>(gu3->shape[0]) == E && static_cast<uint32_t>(dn3->shape[0]) == E &&
                (gu3->shape[1] % 2) == 0) {
                const uint32_t ff = static_cast<uint32_t>(gu3->shape[1] / 2);
                const uint32_t H = static_cast<uint32_t>(gu3->shape[2]);
                const std::size_t rb = dtype_nbytes(gu3->dtype, H);
                const std::size_t half_eb = static_cast<std::size_t>(ff) * rb;
                if (static_cast<std::size_t>(E) * 2u * half_eb <= gu3->nbytes) {
                    auto g_sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * half_eb);
                    auto u_sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * half_eb);
                    const auto* src_p = static_cast<const uint8_t*>(gu3->data);
                    for (uint32_t e = 0; e < E; ++e) {
                        std::memcpy(g_sp->data() + static_cast<std::size_t>(e) * half_eb,
                                    src_p + static_cast<std::size_t>(e) * 2u * half_eb, half_eb);
                        std::memcpy(u_sp->data() + static_cast<std::size_t>(e) * half_eb,
                                    src_p + (static_cast<std::size_t>(e) * 2u + 1u) * half_eb, half_eb);
                    }
                    archive.owned_buffers.push_back(g_sp);
                    archive.owned_buffers.push_back(u_sp);
                    WeightTensor gw;
                    gw.name = g_pre + "ffn_gate_exps.weight";
                    gw.dtype = gu3->dtype;
                    gw.shape = {static_cast<int64_t>(E), static_cast<int64_t>(ff), static_cast<int64_t>(H)};
                    gw.data = g_sp->data();
                    gw.nbytes = g_sp->size();
                    gw.tensor_scale = gu3->tensor_scale;
                    WeightTensor uw;
                    uw.name = g_pre + "ffn_up_exps.weight";
                    uw.dtype = gu3->dtype;
                    uw.shape = {static_cast<int64_t>(E), static_cast<int64_t>(ff), static_cast<int64_t>(H)};
                    uw.data = u_sp->data();
                    uw.nbytes = u_sp->size();
                    uw.tensor_scale = gu3->tensor_scale;
                    WeightTensor dw = *dn3;
                    dw.name = g_pre + "ffn_down_exps.weight";
                    const std::string gu_old = gu3->name;
                    const std::string dn_old = dn3->name;
                    archive.tensors[gw.name] = std::move(gw);
                    archive.tensors[uw.name] = std::move(uw);
                    archive.tensors[dw.name] = std::move(dw);
                    archive.tensors.erase(gu_old);
                    archive.tensors.erase(dn_old);
                    ++normalized_3d_layers;
                    continue;
                }
            }
            // Stack uniform 2D per-expert NVFP4 tensors into contiguous stacked MoE tensors
            auto stack_2d_role = [&](const char* role_hf, const char* role_gguf) -> bool {
                std::vector<const WeightTensor*> exps;
                exps.reserve(E);
                DType dt = DType::NVFP4;
                int64_t r0 = 0, c0 = 0;
                std::size_t eb = 0;
                for (uint32_t e = 0; e < E; ++e) {
                    const std::string n1 = p1 + std::to_string(e) + "." + role_hf + ".weight";
                    const std::string n0 = p0 + std::to_string(e) + "." + role_hf + ".weight";
                    const WeightTensor* wt = archive.find_tensor(n1);
                    if (!wt) wt = archive.find_tensor(n0);
                    if (!wt || wt->shape.size() != 2 || wt->dtype != DType::NVFP4) return false;
                    if (e == 0) {
                        dt = wt->dtype; r0 = wt->shape[0]; c0 = wt->shape[1]; eb = wt->nbytes;
                    } else if (wt->dtype != dt || wt->shape[0] != r0 || wt->shape[1] != c0 || wt->nbytes != eb) {
                        return false;
                    }
                    exps.push_back(wt);
                }
                auto sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * eb);
                std::vector<std::string> erase_names;
                erase_names.reserve(E);
                for (uint32_t e = 0; e < E; ++e) {
                    std::memcpy(sp->data() + static_cast<std::size_t>(e) * eb, exps[e]->data, eb);
                    erase_names.push_back(exps[e]->name);
                }
                archive.owned_buffers.push_back(sp);
                WeightTensor st_w;
                st_w.name = g_pre + role_gguf;
                st_w.dtype = dt;
                st_w.shape = {static_cast<int64_t>(E), r0, c0};
                st_w.data = sp->data();
                st_w.nbytes = sp->size();
                archive.tensors[st_w.name] = std::move(st_w);
                for (const auto& en : erase_names) archive.tensors.erase(en);
                return true;
            };
            if (stack_2d_role("gate_proj", "ffn_gate_exps.weight") &&
                stack_2d_role("up_proj", "ffn_up_exps.weight") &&
                stack_2d_role("down_proj", "ffn_down_exps.weight")) {
                ++stacked_2d_layers;
            }
        }
        if (normalized_3d_layers > 0 || stacked_2d_layers > 0) {
            SI_LOG_INFO("Normalized MoE Safetensors experts: %u 3D fused layers, %u 2D NVFP4 stacked layers",
                        normalized_3d_layers, stacked_2d_layers);
        }
    }

    // 1. Blockwise FP8 (DeepSeek-V3 / Qwen3-FP8): W[r, c] = fp8(q[r,c]) * scale_inv[r/br, c/bc]
    for (const std::string& wname : fp8_targets) {
        const WeightTensor* w_t = archive.find_tensor(wname);
        const WeightTensor* s_t = archive.find_tensor(wname + "_scale_inv");
        if (!w_t || !s_t || w_t->shape.size() != 2) continue;
        const uint32_t N = static_cast<uint32_t>(w_t->shape[0]);
        const uint32_t K = static_cast<uint32_t>(w_t->shape[1]);
        const uint32_t br = std::max<uint32_t>(1u, cfg.fp8_block_r);
        const uint32_t bc = std::max<uint32_t>(1u, cfg.fp8_block_c);
        const uint32_t sb_c = (s_t->shape.size() >= 2)
                                  ? static_cast<uint32_t>(s_t->shape[1])
                                  : ((K + bc - 1u) / bc);

        std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(f16_buf.data());
        const auto* src = static_cast<const uint8_t*>(w_t->data);
        for (uint32_t r = 0; r < N; ++r) {
            const uint32_t sr = r / br;
            for (uint32_t c = 0; c < K; ++c) {
                const uint32_t sc = c / bc;
                const float scale = read_scalar_f32(*s_t, static_cast<std::size_t>(sr) * sb_c + sc);
                const float val = fp8_e4m3_to_f32(src[static_cast<std::size_t>(r) * K + c]) * scale;
                dst[static_cast<std::size_t>(r) * K + c] = f32_to_f16(val);
            }
        }
        auto sp = std::make_shared<std::vector<uint8_t>>(std::move(f16_buf));
        archive.owned_buffers.push_back(sp);
        WeightTensor unpacked;
        unpacked.name = wname;
        unpacked.dtype = DType::F16;
        unpacked.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
        unpacked.data = sp->data();
        unpacked.nbytes = sp->size();
        archive.tensors[wname] = std::move(unpacked);
        archive.tensors.erase(wname + "_scale_inv");
    }

    // 2. AWQ & GPTQ INT4: unpack [K, N] packed I32 -> native [N, K] (Q4_K if K%256==0, else F16).
    // Standard AWQ nibble order within a 32-bit word: [0, 2, 4, 6, 1, 3, 5, 7].
    static constexpr uint32_t kAwqOrder[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    const bool is_awq = (cfg.quant_method == "awq" || cfg.quant_method == "AWQ");

    for (const std::string& qw_name : qweight_targets) {
        const std::string prefix = qw_name.substr(0, qw_name.size() - std::strlen(".qweight"));
        const WeightTensor* qw = archive.find_tensor(qw_name);
        const WeightTensor* sc = archive.find_tensor(prefix + ".scales");
        const WeightTensor* qz = archive.find_tensor(prefix + ".qzeros");
        const WeightTensor* gidx = archive.find_tensor(prefix + ".g_idx");
        if (!qw || !sc || qw->shape.size() != 2 || sc->shape.size() != 2) continue;

        const uint32_t n_groups = static_cast<uint32_t>(sc->shape[0]);
        const uint32_t N = static_cast<uint32_t>(sc->shape[1]);
        const bool awq_layout = is_awq || (static_cast<uint32_t>(qw->shape[1]) * 8u == N &&
                                           static_cast<uint32_t>(qw->shape[0]) >= n_groups);
        const uint32_t K = awq_layout
            ? static_cast<uint32_t>(qw->shape[0])
            : (static_cast<uint32_t>(qw->shape[0]) * 8u);
        const uint32_t group_size = (n_groups > 0 && K >= n_groups) ? (K / n_groups) : cfg.quant_group_size;
        if (N == 0 || K == 0 || group_size == 0) continue;

        const auto* qw_i32 = static_cast<const uint32_t*>(qw->data);
        const auto* qz_i32 = qz ? static_cast<const uint32_t*>(qz->data) : nullptr;
        const auto* gidx_i32 = gidx ? static_cast<const int32_t*>(gidx->data) : nullptr;
        const uint32_t pack_cols = (N + 7u) / 8u;

        std::vector<float> row_f32(K);
        const bool pack_q4k = (K % 256u == 0u);
        const DType out_dt = pack_q4k ? DType::Q4_K : DType::F16;
        const std::size_t row_bytes = dtype_nbytes(out_dt, K);
        std::vector<uint8_t> out_buf(static_cast<std::size_t>(N) * row_bytes);

        for (uint32_t n = 0; n < N; ++n) {
            const uint32_t word_col = n >> 3;
            const uint32_t sub = n & 7u;
            const uint32_t awq_shift = kAwqOrder[sub] * 4u;

            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t g = gidx_i32 ? static_cast<uint32_t>(gidx_i32[k]) : (k / group_size);
                const float scale = read_scalar_f32(*sc, static_cast<std::size_t>(g) * N + n);
                uint32_t q_u4 = 0;
                uint32_t z_u4 = 8;
                if (awq_layout) {
                    const uint32_t w = qw_i32[static_cast<std::size_t>(k) * pack_cols + word_col];
                    q_u4 = (w >> awq_shift) & 0x0Fu;
                    if (qz_i32) {
                        const uint32_t zw = qz_i32[static_cast<std::size_t>(g) * pack_cols + word_col];
                        z_u4 = (zw >> awq_shift) & 0x0Fu;
                    }
                } else {
                    const uint32_t w = qw_i32[static_cast<std::size_t>(k >> 3) * N + n];
                    q_u4 = (w >> ((k & 7u) * 4u)) & 0x0Fu;
                    if (qz_i32 && !cfg.quant_sym) {
                        const uint32_t zw = qz_i32[static_cast<std::size_t>(g) * pack_cols + word_col];
                        // Standard AutoGPTQ stores qzeros biased by -1.
                        z_u4 = ((zw >> (sub * 4u)) & 0x0Fu) + 1u;
                    }
                }
                row_f32[k] = (static_cast<float>(static_cast<int>(q_u4) - static_cast<int>(z_u4))) * scale;
            }

            if (pack_q4k) {
                quantize_row_q4_k(row_f32.data(), out_buf.data() + static_cast<std::size_t>(n) * row_bytes, K);
            } else {
                auto* dst16 = reinterpret_cast<uint16_t*>(out_buf.data() + static_cast<std::size_t>(n) * row_bytes);
                for (uint32_t k = 0; k < K; ++k) dst16[k] = f32_to_f16(row_f32[k]);
            }
        }

        auto sp = std::make_shared<std::vector<uint8_t>>(std::move(out_buf));
        archive.owned_buffers.push_back(sp);
        WeightTensor unpacked;
        unpacked.name = prefix + ".weight";
        unpacked.dtype = out_dt;
        unpacked.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
        unpacked.data = sp->data();
        unpacked.nbytes = sp->size();
        archive.tensors[unpacked.name] = std::move(unpacked);
        archive.tensors.erase(qw_name);
        archive.tensors.erase(prefix + ".scales");
        archive.tensors.erase(prefix + ".qzeros");
        archive.tensors.erase(prefix + ".g_idx");
    }

    if (!fp8_targets.empty() || !qweight_targets.empty()) {
        SI_LOG_INFO("Unpacked Safetensors quantized weights: %zu blockwise-FP8, %zu %s INT4 tensors",
                    fp8_targets.size(), qweight_targets.size(), is_awq ? "AWQ" : "GPTQ");
    }
}


// Native Mistral Large 5 / NemoChonk-Nano-95B Safetensors loader (params.json + consolidated-*.safetensors).
// Maps Mistral sublayer schedule (`hybrid_layer_pattern`) directly into Smoothinfer's `blk.B.*` graph:
//   - Wide-residual logits -> sigmoid/retention static HC weights
//   - GDP head-major [H, R, D] -> Householder-major [R, H, D] + concatenated [q;k;v]_conv1d + -exp(A_log)
//   - Parallel OCP-MXFP4 (2j, 2j+1 nibbles + UE8M0) -> GGML BlockMXFP4 (j, j+16 nibbles + UE8M0)
bool load_nemochonk_params_and_map(const JsonValue& root, ModelArchive& archive) {
    if (!root.is_object()) return false;
    const auto* pat_v = root.find("hybrid_layer_pattern");
    const auto* gdp_v = root.find("gdp");
    const auto* moe_v = root.find("moe");
    if (!pat_v || !pat_v->is_string() || !gdp_v || !gdp_v->is_object() || !moe_v || !moe_v->is_object()) {
        return false;
    }

    struct NcBlock {
        char mixer = 'M';
        char ffn = 0;
        int mix = 0;
        int ffn_at = -1;
    };
    const std::string pattern = pat_v->as_string();
    std::vector<NcBlock> blocks;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == 'M' || c == '*') {
            blocks.push_back(NcBlock{c, 0, static_cast<int>(i), -1});
        } else if (c == '-' || c == 'E') {
            if (blocks.empty() || blocks.back().ffn != 0) return false;
            blocks.back().ffn = c;
            blocks.back().ffn_at = (c == 'E') ? blocks.back().mix : static_cast<int>(i);
        } else {
            return false;
        }
    }
    if (blocks.empty()) return false;

    auto read_u32 = [](const JsonValue& obj, const char* k, uint32_t& dst) {
        if (const auto* v = obj.find(k); v && v->is_number()) dst = static_cast<uint32_t>(v->as_int());
    };
    auto read_f32 = [](const JsonValue& obj, const char* k, float& dst) {
        if (const auto* v = obj.find(k); v && v->is_number()) dst = static_cast<float>(v->as_double());
    };

    auto& cfg = archive.config;
    cfg.arch = "nemochonk";
    cfg.num_layers = static_cast<uint32_t>(blocks.size());
    read_u32(root, "dim", cfg.hidden_size);
    read_u32(root, "hidden_dim", cfg.intermediate_size);
    read_u32(root, "n_heads", cfg.num_heads);
    read_u32(root, "n_kv_heads", cfg.num_kv_heads);
    read_u32(root, "head_dim", cfg.head_dim);
    read_u32(root, "vocab_size", cfg.vocab_size);
    read_u32(root, "max_position_embeddings", cfg.max_seq_len);
    read_f32(root, "norm_eps", cfg.rms_norm_eps);
    read_f32(root, "rope_theta", cfg.rope_theta);
    read_f32(root, "squared_relu_tanh_clamp_scale", cfg.relu_clamp);
    if (cfg.relu_clamp <= 0.0f) cfg.relu_clamp = 16.0f;

    cfg.no_rope = true;
    cfg.tie_word_embeddings = false;
    cfg.hc_static = true;
    cfg.hc_count = 3u;
    float max_forget = 0.1f;
    if (const auto* res = root.find("residual"); res && res->is_object()) {
        if (const auto* wr = res->find("wide_residual"); wr && wr->is_object()) {
            read_u32(*wr, "num_residuals", cfg.hc_count);
            if (const auto* ret = wr->find("retention"); ret && ret->is_object()) {
                read_f32(*ret, "max_forget", max_forget);
            }
        }
    }

    read_u32(*gdp_v, "n_qk_heads", cfg.gdn_num_k_heads);
    read_u32(*gdp_v, "n_v_heads", cfg.gdn_num_v_heads);
    read_u32(*gdp_v, "qk_head_dim", cfg.gdn_head_k_dim);
    read_u32(*gdp_v, "v_head_dim", cfg.gdn_head_v_dim);
    read_u32(*gdp_v, "conv_kernel_size", cfg.gdn_conv_kernel);
    read_u32(*gdp_v, "num_householder", cfg.gdn_householder_count);
    if (cfg.gdn_householder_count == 0u) cfg.gdn_householder_count = 3u;
    cfg.gdn_gate_before_norm = true;
    cfg.gdn_sigmoid_gate = false;
    cfg.gdn_tiled_v_heads = false;

    read_u32(*moe_v, "num_experts", cfg.num_experts);
    read_u32(*moe_v, "num_experts_per_tok", cfg.num_experts_per_tok);
    read_u32(*moe_v, "expert_hidden_dim", cfg.moe_intermediate_size);
    read_u32(*moe_v, "expert_latent_dim", cfg.moe_latent_size);
    read_f32(*moe_v, "routed_scale", cfg.expert_weights_scale);
    cfg.expert_gating_sigmoid = true;
    cfg.norm_topk_prob = true;
    cfg.router_bias_on_logits = false;
    if (const auto* rbs = moe_v->find("router_bias_space"); rbs && rbs->is_string()) {
        cfg.router_bias_on_logits = (rbs->as_string() == "logit" || rbs->as_string() == "logits");
    }
    if (const auto* nse = moe_v->find("num_shared_experts"); nse && nse->is_number() && nse->as_int() > 0) {
        cfg.shared_expert_intermediate_size = cfg.moe_intermediate_size;
    }

    cfg.layer_kv_heads.assign(cfg.num_layers, 0u);
    cfg.layer_is_gdn.assign(cfg.num_layers, 0u);
    cfg.layer_ffn_len.assign(cfg.num_layers, 0u);
    cfg.layer_moe_ffn_len.assign(cfg.num_layers, 0u);
    for (uint32_t b = 0; b < cfg.num_layers; ++b) {
        const bool is_gdp = (blocks[b].mixer == 'M');
        cfg.layer_is_gdn[b] = is_gdp ? 1u : 0u;
        cfg.layer_kv_heads[b] = is_gdp ? 0u : cfg.num_kv_heads;
        cfg.layer_ffn_len[b] = (blocks[b].ffn == '-') ? cfg.intermediate_size : 0u;
        cfg.layer_moe_ffn_len[b] = (blocks[b].ffn == 'E') ? cfg.moe_intermediate_size : 0u;
    }

    auto make_owned = [&](const std::string& name, DType dt, std::vector<int64_t> shape,
                          std::vector<uint8_t>&& bytes) {
        auto sp = std::make_shared<std::vector<uint8_t>>(std::move(bytes));
        archive.owned_buffers.push_back(sp);
        WeightTensor wt;
        wt.name = name;
        wt.dtype = dt;
        wt.shape = std::move(shape);
        wt.data = sp->data();
        wt.nbytes = sp->size();
        archive.tensors[name] = std::move(wt);
    };

    auto make_owned_f32 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint8_t> bytes(vals.size() * sizeof(float));
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        make_owned(name, DType::F32, std::move(shape), std::move(bytes));
    };

    auto alias_tensor = [&](const std::string& dst, const std::string& src) -> bool {
        const WeightTensor* wt = archive.find_tensor(src);
        if (!wt) return false;
        WeightTensor copy = *wt;
        copy.name = dst;
        archive.tensors[dst] = std::move(copy);
        return true;
    };

    auto read_vec_f32 = [&](const std::string& name) -> std::vector<float> {
        const WeightTensor* wt = archive.find_tensor(name);
        if (!wt) return {};
        std::size_t n = 1;
        for (int64_t d : wt->shape) n *= static_cast<std::size_t>(d);
        std::vector<float> out(n, 0.0f);
        for (std::size_t i = 0; i < n; ++i) out[i] = read_scalar_f32(*wt, i);
        return out;
    };

    auto sigmoid_f32 = [](float x) noexcept -> float {
        return 1.0f / (1.0f + std::exp(-x));
    };

    auto add_read_weights = [&](const std::string& dst, const std::string& src_logit) {
        auto logits = read_vec_f32(src_logit);
        if (logits.size() != cfg.hc_count) return;
        for (float& v : logits) v = sigmoid_f32(v);
        make_owned_f32(dst, {static_cast<int64_t>(cfg.hc_count)}, logits);
    };

    auto add_conn_weights = [&](const std::string& dst_prefix, const std::string& src_prefix) {
        add_read_weights(dst_prefix + "_read.weight", src_prefix + ".reader.read_logit");
        auto w_logits = read_vec_f32(src_prefix + ".writer.write_logit");
        if (w_logits.size() == cfg.hc_count) {
            for (float& v : w_logits) v = 2.0f * sigmoid_f32(v);
            make_owned_f32(dst_prefix + "_write.weight", {static_cast<int64_t>(cfg.hc_count)}, w_logits);
        }
        auto r_logits = read_vec_f32(src_prefix + ".writer.discount.retention_logit");
        if (r_logits.size() == cfg.hc_count) {
            std::vector<float> mix(static_cast<std::size_t>(cfg.hc_count) * cfg.hc_count, 0.0f);
            for (uint32_t c = 0; c < cfg.hc_count; ++c) {
                mix[static_cast<std::size_t>(c) * cfg.hc_count + c] = 1.0f - max_forget * sigmoid_f32(-r_logits[c]);
            }
            make_owned_f32(dst_prefix + "_mix.weight",
                           {static_cast<int64_t>(cfg.hc_count), static_cast<int64_t>(cfg.hc_count)}, mix);
        }
    };

    // Permute rows of a 2D tensor from head-major [H, R, D, cols] -> Householder-major [R, H, D, cols]
    auto permute_hr_to_rh = [&](const std::string& dst, const std::string& src,
                                uint32_t H_cnt, uint32_t R_cnt, uint32_t D_blk) {
        const WeightTensor* wt = archive.find_tensor(src);
        if (!wt || wt->shape.size() != 2) return;
        const std::size_t total_rows = static_cast<std::size_t>(wt->shape[0]);
        if (total_rows != static_cast<std::size_t>(H_cnt) * R_cnt * D_blk) return;
        const std::size_t row_bytes = wt->nbytes / total_rows;
        const std::size_t blk_bytes = static_cast<std::size_t>(D_blk) * row_bytes;
        std::vector<uint8_t> out(wt->nbytes);
        const auto* src_p = static_cast<const uint8_t*>(wt->data);
        for (uint32_t h = 0; h < H_cnt; ++h) {
            for (uint32_t r = 0; r < R_cnt; ++r) {
                const std::size_t src_off = (static_cast<std::size_t>(h) * R_cnt + r) * blk_bytes;
                const std::size_t dst_off = (static_cast<std::size_t>(r) * H_cnt + h) * blk_bytes;
                std::memcpy(out.data() + dst_off, src_p + src_off, blk_bytes);
            }
        }
        make_owned(dst, wt->dtype, wt->shape, std::move(out));
    };

    // Global tensors
    alias_tensor("token_embd.weight", "tok_embeddings.weight");
    alias_tensor("output_norm.weight", "norm.weight");
    alias_tensor("output.weight", "output.weight");
    add_read_weights("hc_head_read.weight", "wide_residual_readout.read_logit");

    struct MoePackJob {
        uint32_t blk_idx;
        int sub_idx;
        uint32_t rows_up;
        uint32_t cols_up;
        uint32_t rows_dn;
        uint32_t cols_dn;
        std::shared_ptr<std::vector<uint8_t>> up_buf;
        std::shared_ptr<std::vector<uint8_t>> dn_buf;
    };
    std::vector<MoePackJob> moe_jobs;

    const uint32_t R = cfg.gdn_householder_count;
    const uint32_t nk = cfg.gdn_num_k_heads;
    const uint32_t nv = cfg.gdn_num_v_heads;
    const uint32_t hk = cfg.gdn_head_k_dim;
    const uint32_t hv = cfg.gdn_head_v_dim;

    for (uint32_t b = 0; b < cfg.num_layers; ++b) {
        const auto& bl = blocks[b];
        const std::string gp = "blk." + std::to_string(b) + ".";
        const std::string mp = "layers." + std::to_string(bl.mix) + ".";

        alias_tensor(gp + "attn_norm.weight", mp + "attention_norm.weight");
        add_conn_weights(gp + "hc_attn", mp + "attention_connection");

        if (bl.mixer == 'M') {
            const WeightTensor* t_wq = archive.find_tensor(mp + "attention.wq.weight");
            const WeightTensor* t_wk = archive.find_tensor(mp + "attention.wk.weight");
            const WeightTensor* t_wv = archive.find_tensor(mp + "attention.wv.weight");
            if (t_wq && t_wk && t_wv && t_wq->dtype == t_wk->dtype && t_wq->dtype == t_wv->dtype &&
                t_wq->shape.size() == 2 && t_wk->shape.size() == 2 && t_wv->shape.size() == 2 &&
                t_wq->shape[1] == t_wk->shape[1] && t_wq->shape[1] == t_wv->shape[1]) {
                const uint64_t cols = static_cast<uint64_t>(t_wq->shape[1]);
                const std::size_t rb = dtype_nbytes(t_wq->dtype, static_cast<std::size_t>(cols));
                const uint64_t rq = static_cast<uint64_t>(t_wq->shape[0]);
                const uint64_t rk = static_cast<uint64_t>(t_wk->shape[0]);
                const uint64_t rv = static_cast<uint64_t>(t_wv->shape[0]);
                std::vector<uint8_t> qkv_buf(static_cast<std::size_t>(rq + rk + rv) * rb);
                // Q rows (already [nk*hk, H])
                std::memcpy(qkv_buf.data(), t_wq->data, static_cast<std::size_t>(rq) * rb);
                // K rows permuted [nk, R, hk] -> [R, nk, hk]
                const auto* sk = static_cast<const uint8_t*>(t_wk->data);
                uint8_t* dk = qkv_buf.data() + static_cast<std::size_t>(rq) * rb;
                for (uint32_t r = 0; r < R; ++r) {
                    for (uint32_t h = 0; h < nk; ++h) {
                        const uint64_t src_row = (static_cast<uint64_t>(h) * R + r) * hk;
                        const uint64_t dst_row = (static_cast<uint64_t>(r) * nk + h) * hk;
                        std::memcpy(dk + dst_row * rb, sk + src_row * rb, static_cast<std::size_t>(hk) * rb);
                    }
                }
                // V rows permuted [nv, R, hv] -> [R, nv, hv]
                const auto* sv = static_cast<const uint8_t*>(t_wv->data);
                uint8_t* dv = dk + static_cast<std::size_t>(rk) * rb;
                for (uint32_t r = 0; r < R; ++r) {
                    for (uint32_t h = 0; h < nv; ++h) {
                        const uint64_t src_row = (static_cast<uint64_t>(h) * R + r) * hv;
                        const uint64_t dst_row = (static_cast<uint64_t>(r) * nv + h) * hv;
                        std::memcpy(dv + dst_row * rb, sv + src_row * rb, static_cast<std::size_t>(hv) * rb);
                    }
                }
                make_owned(gp + "attn_qkv.weight", t_wq->dtype,
                           {static_cast<int64_t>(rq + rk + rv), static_cast<int64_t>(cols)}, std::move(qkv_buf));
            } else {
                alias_tensor(gp + "attn_q.weight", mp + "attention.wq.weight");
                permute_hr_to_rh(gp + "attn_k.weight", mp + "attention.wk.weight", nk, R, hk);
                permute_hr_to_rh(gp + "attn_v.weight", mp + "attention.wv.weight", nv, R, hv);
            }
            alias_tensor(gp + "attn_gate.weight", mp + "attention.wo_gate.weight");
            alias_tensor(gp + "attn_output.weight", mp + "attention.wo.weight");
            alias_tensor(gp + "ssm_alpha.weight", mp + "attention.w_decay.weight");
            permute_hr_to_rh(gp + "ssm_beta.weight", mp + "attention.w_beta.weight", nv, R, 1u);
            alias_tensor(gp + "ssm_dt.bias", mp + "attention.decay.dt_bias");
            alias_tensor(gp + "ssm_norm.weight", mp + "attention.o_norm.weight");

            // Convert A_log -> ssm_a = -exp(A_log)
            auto a_log = read_vec_f32(mp + "attention.decay.A_log");
            for (float& v : a_log) v = -std::exp(v);
            make_owned_f32(gp + "ssm_a.weight", {static_cast<int64_t>(a_log.size())}, a_log);

            // Concatenate [q_conv1d; perm(k_conv1d); perm(v_conv1d)] -> ssm_conv1d.weight [conv_dim, W]
            auto qc = read_vec_f32(mp + "attention.q_conv1d.weight");
            auto kc_raw = read_vec_f32(mp + "attention.k_conv1d.weight");
            auto vc_raw = read_vec_f32(mp + "attention.v_conv1d.weight");
            const uint32_t W = cfg.gdn_conv_kernel;
            std::vector<float> conv_all;
            conv_all.reserve(qc.size() + kc_raw.size() + vc_raw.size());
            conv_all.insert(conv_all.end(), qc.begin(), qc.end());
            const std::size_t k_blk = static_cast<std::size_t>(hk) * W;
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t h = 0; h < nk; ++h) {
                    const std::size_t off = (static_cast<std::size_t>(h) * R + r) * k_blk;
                    if (off + k_blk <= kc_raw.size()) {
                        conv_all.insert(conv_all.end(), kc_raw.begin() + static_cast<std::ptrdiff_t>(off),
                                        kc_raw.begin() + static_cast<std::ptrdiff_t>(off + k_blk));
                    }
                }
            }
            const std::size_t v_blk = static_cast<std::size_t>(hv) * W;
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t h = 0; h < nv; ++h) {
                    const std::size_t off = (static_cast<std::size_t>(h) * R + r) * v_blk;
                    if (off + v_blk <= vc_raw.size()) {
                        conv_all.insert(conv_all.end(), vc_raw.begin() + static_cast<std::ptrdiff_t>(off),
                                        vc_raw.begin() + static_cast<std::ptrdiff_t>(off + v_blk));
                    }
                }
            }
            const int64_t conv_ch = static_cast<int64_t>(conv_all.size() / std::max<uint32_t>(1u, W));
            make_owned_f32(gp + "ssm_conv1d.weight", {conv_ch, static_cast<int64_t>(W)}, conv_all);
        } else {
            alias_tensor(gp + "attn_q.weight", mp + "attention.wq.weight");
            alias_tensor(gp + "attn_k.weight", mp + "attention.wk.weight");
            alias_tensor(gp + "attn_v.weight", mp + "attention.wv.weight");
            alias_tensor(gp + "attn_output.weight", mp + "attention.wo.weight");
        }

        if (bl.ffn == '-') {
            const std::string fp = "layers." + std::to_string(bl.ffn_at) + ".";
            alias_tensor(gp + "ffn_norm.weight", fp + "ffn_norm.weight");
            add_conn_weights(gp + "hc_ffn", fp + "ffn_connection");
            alias_tensor(gp + "ffn_up.weight", fp + "ffn.ffn.w1.weight");
            alias_tensor(gp + "ffn_down.weight", fp + "ffn.ffn.w2.weight");
        } else if (bl.ffn == 'E') {
            add_read_weights(gp + "hc_moe_read.weight", mp + "shortcut_moe_reader.read_logit");
            alias_tensor(gp + "ffn_pre_exp_norm.weight", mp + "shortcut_moe_pre_norm.weight");
            alias_tensor(gp + "ffn_norm.weight", mp + "ffn_norm.weight");
            add_conn_weights(gp + "hc_ffn", mp + "ffn_connection");
            alias_tensor(gp + "ffn_gate_inp.weight", mp + "gate.weight");
            alias_tensor(gp + "exp_probs_b.bias", mp + "router_biases");
            alias_tensor(gp + "ffn_latent_down.weight", mp + "routed_expert_down_proj.weight");
            alias_tensor(gp + "ffn_latent_up.weight", mp + "routed_expert_up_proj.weight");
            alias_tensor(gp + "ffn_routed_norm.weight", mp + "routed_expert_norm.weight");
            alias_tensor(gp + "ffn_up_shexp.weight", mp + "shared_experts.w1.weight");
            alias_tensor(gp + "ffn_down_shexp.weight", mp + "shared_experts.w2.weight");

            const uint32_t ff = cfg.moe_intermediate_size;
            const uint32_t lat = cfg.moe_latent_size > 0 ? cfg.moe_latent_size : cfg.hidden_size;
            const std::size_t up_bytes = static_cast<std::size_t>(cfg.num_experts) * ff * dtype_nbytes(DType::MXFP4, lat);
            const std::size_t dn_bytes = static_cast<std::size_t>(cfg.num_experts) * lat * dtype_nbytes(DType::MXFP4, ff);
            auto up_buf = std::make_shared<std::vector<uint8_t>>(up_bytes);
            auto dn_buf = std::make_shared<std::vector<uint8_t>>(dn_bytes);
            archive.owned_buffers.push_back(up_buf);
            archive.owned_buffers.push_back(dn_buf);
            moe_jobs.push_back(MoePackJob{b, bl.mix, ff, lat, lat, ff, up_buf, dn_buf});
        }
    }

    // Parallel repack of all routed OCP-MXFP4 experts -> contiguous GGML BlockMXFP4 stacked tensors!
    if (!moe_jobs.empty()) {
        const uint32_t E = cfg.num_experts;
        const std::size_t total_tasks = moe_jobs.size() * E;
        auto pack_ocp_to_ggml_mxfp4 = [](const uint8_t* src_q, const uint8_t* src_s,
                                         uint8_t* dst, uint32_t rows, uint32_t cols) {
            const uint32_t nb = cols >> 5u;
            const std::size_t src_q_stride = cols >> 1u;
            const std::size_t dst_stride = static_cast<std::size_t>(nb) * 17u;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t* rq = src_q + static_cast<std::size_t>(r) * src_q_stride;
                const uint8_t* rs = src_s + static_cast<std::size_t>(r) * nb;
                uint8_t* rd = dst + static_cast<std::size_t>(r) * dst_stride;
                for (uint32_t blk = 0; blk < nb; ++blk) {
                    uint8_t* db = rd + static_cast<std::size_t>(blk) * 17u;
                    db[0] = rs[blk];
                    const uint8_t* sq = rq + static_cast<std::size_t>(blk) * 16u;
                    // OCP-MXFP4 byte j holds (2j in lo, 2j+1 in hi); GGML MXFP4 byte k holds (k in lo, k+16 in hi).
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const uint8_t a = sq[j];
                        const uint8_t b = sq[8u + j];
                        db[1u + 2u * j + 0u] = static_cast<uint8_t>((a & 0x0Fu) | ((b & 0x0Fu) << 4u));
                        db[1u + 2u * j + 1u] = static_cast<uint8_t>((a >> 4u) | (b & 0xF0u));
                    }
                }
            }
        };

        // Pre-resolve pointers on main thread so worker threads touch zero unordered_maps!
        struct ExpTask {
            uint32_t job_idx;
            uint32_t eid;
            const uint8_t* w1_q;
            const uint8_t* w1_s;
            const uint8_t* w2_q;
            const uint8_t* w2_s;
        };
        std::vector<ExpTask> tasks;
        tasks.reserve(total_tasks);
        for (uint32_t ji = 0; ji < moe_jobs.size(); ++ji) {
            const std::string mp = "layers." + std::to_string(moe_jobs[ji].sub_idx) + ".experts.";
            for (uint32_t e = 0; e < E; ++e) {
                const std::string ep = mp + std::to_string(e) + ".";
                const auto* w1q = archive.find_tensor(ep + "w1.weight");
                const auto* w1s = archive.find_tensor(ep + "w1.weight_scale");
                const auto* w2q = archive.find_tensor(ep + "w2.weight");
                const auto* w2s = archive.find_tensor(ep + "w2.weight_scale");
                if (w1q && w1s && w2q && w2s) {
                    tasks.push_back(ExpTask{
                        ji, e,
                        static_cast<const uint8_t*>(w1q->data), static_cast<const uint8_t*>(w1s->data),
                        static_cast<const uint8_t*>(w2q->data), static_cast<const uint8_t*>(w2s->data),
                    });
                }
            }
        }
        static ThreadPool pack_pool;
        pack_pool.parallel_for(tasks.size(), [&](std::size_t b_idx, std::size_t e_idx) {
            for (std::size_t ti = b_idx; ti < e_idx; ++ti) {
                const auto& t = tasks[ti];
                const auto& job = moe_jobs[t.job_idx];
                const std::size_t up_eb = static_cast<std::size_t>(job.rows_up) * dtype_nbytes(DType::MXFP4, job.cols_up);
                const std::size_t dn_eb = static_cast<std::size_t>(job.rows_dn) * dtype_nbytes(DType::MXFP4, job.cols_dn);
                pack_ocp_to_ggml_mxfp4(t.w1_q, t.w1_s, job.up_buf->data() + t.eid * up_eb, job.rows_up, job.cols_up);
                pack_ocp_to_ggml_mxfp4(t.w2_q, t.w2_s, job.dn_buf->data() + t.eid * dn_eb, job.rows_dn, job.cols_dn);
            }
        });

        for (const auto& job : moe_jobs) {
            const std::string gp = "blk." + std::to_string(job.blk_idx) + ".";
            WeightTensor wt_up;
            wt_up.name = gp + "ffn_up_exps.weight";
            wt_up.dtype = DType::MXFP4;
            wt_up.shape = {static_cast<int64_t>(E), static_cast<int64_t>(job.rows_up), static_cast<int64_t>(job.cols_up)};
            wt_up.data = job.up_buf->data();
            wt_up.nbytes = job.up_buf->size();
            archive.tensors[wt_up.name] = std::move(wt_up);

            WeightTensor wt_dn;
            wt_dn.name = gp + "ffn_down_exps.weight";
            wt_dn.dtype = DType::MXFP4;
            wt_dn.shape = {static_cast<int64_t>(E), static_cast<int64_t>(job.rows_dn), static_cast<int64_t>(job.cols_dn)};
            wt_dn.data = job.dn_buf->data();
            wt_dn.nbytes = job.dn_buf->size();
            archive.tensors[wt_dn.name] = std::move(wt_dn);
        }
        SI_LOG_INFO("Mapped NemoChonk Safetensors: %u blocks (%zu MoE layers x %u MXFP4 experts packed in parallel)",
                    cfg.num_layers, moe_jobs.size(), E);

        // Also preserve & parallel-pack built-in NemoChonk MTP block (mtp_* / mtp_layers.0.*) when present!
        if (archive.find_tensor("mtp_linear.weight") && archive.find_tensor("mtp_layers.0.attention.wq.weight")) {
            alias_tensor("mtp.enorm.weight", "mtp_norm_e.weight");
            alias_tensor("mtp.hnorm.weight", "mtp_norm_h.weight");
            alias_tensor("mtp.eh_proj.weight", "mtp_linear.weight");
            alias_tensor("mtp.out_norm.weight", "mtp_norm.weight");
            alias_tensor("mtp.attn_norm.weight", "mtp_layers.0.attention_norm.weight");
            alias_tensor("mtp.attn_q.weight", "mtp_layers.0.attention.wq.weight");
            alias_tensor("mtp.attn_k.weight", "mtp_layers.0.attention.wk.weight");
            alias_tensor("mtp.attn_v.weight", "mtp_layers.0.attention.wv.weight");
            alias_tensor("mtp.attn_output.weight", "mtp_layers.0.attention.wo.weight");
            alias_tensor("mtp.ffn_norm.weight", "mtp_layers.0.ffn_norm.weight");
            alias_tensor("mtp.ffn_pre_exp_norm.weight", "mtp_layers.0.shortcut_moe_pre_norm.weight");
            alias_tensor("mtp.ffn_gate_inp.weight", "mtp_layers.0.gate.weight");
            alias_tensor("mtp.exp_probs_b.bias", "mtp_layers.0.router_biases");
            alias_tensor("mtp.ffn_latent_down.weight", "mtp_layers.0.routed_expert_down_proj.weight");
            alias_tensor("mtp.ffn_latent_up.weight", "mtp_layers.0.routed_expert_up_proj.weight");
            alias_tensor("mtp.ffn_routed_norm.weight", "mtp_layers.0.routed_expert_norm.weight");
            alias_tensor("mtp.ffn_up_shexp.weight", "mtp_layers.0.shared_experts.w1.weight");
            alias_tensor("mtp.ffn_down_shexp.weight", "mtp_layers.0.shared_experts.w2.weight");

            const uint32_t ff = cfg.moe_intermediate_size;
            const uint32_t lat = cfg.moe_latent_size > 0 ? cfg.moe_latent_size : cfg.hidden_size;
            const std::size_t up_eb = static_cast<std::size_t>(ff) * dtype_nbytes(DType::MXFP4, lat);
            const std::size_t dn_eb = static_cast<std::size_t>(lat) * dtype_nbytes(DType::MXFP4, ff);
            auto mtp_up_buf = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * up_eb);
            auto mtp_dn_buf = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * dn_eb);
            std::vector<ExpTask> mtp_tasks;
            mtp_tasks.reserve(E);
            for (uint32_t e = 0; e < E; ++e) {
                const std::string ep = "mtp_layers.0.experts." + std::to_string(e) + ".";
                const auto* w1q = archive.find_tensor(ep + "w1.weight");
                const auto* w1s = archive.find_tensor(ep + "w1.weight_scale");
                const auto* w2q = archive.find_tensor(ep + "w2.weight");
                const auto* w2s = archive.find_tensor(ep + "w2.weight_scale");
                if (w1q && w1s && w2q && w2s) {
                    mtp_tasks.push_back(ExpTask{
                        0u, e,
                        static_cast<const uint8_t*>(w1q->data), static_cast<const uint8_t*>(w1s->data),
                        static_cast<const uint8_t*>(w2q->data), static_cast<const uint8_t*>(w2s->data),
                    });
                }
            }
            if (mtp_tasks.size() == E) {
                archive.owned_buffers.push_back(mtp_up_buf);
                archive.owned_buffers.push_back(mtp_dn_buf);
                pack_pool.parallel_for(mtp_tasks.size(), [&](std::size_t b_idx, std::size_t e_idx) {
                    for (std::size_t ti = b_idx; ti < e_idx; ++ti) {
                        const auto& t = mtp_tasks[ti];
                        pack_ocp_to_ggml_mxfp4(t.w1_q, t.w1_s, mtp_up_buf->data() + t.eid * up_eb, ff, lat);
                        pack_ocp_to_ggml_mxfp4(t.w2_q, t.w2_s, mtp_dn_buf->data() + t.eid * dn_eb, lat, ff);
                    }
                });
                WeightTensor wt_up;
                wt_up.name = "mtp.ffn_up_exps.weight";
                wt_up.dtype = DType::MXFP4;
                wt_up.shape = {static_cast<int64_t>(E), static_cast<int64_t>(ff), static_cast<int64_t>(lat)};
                wt_up.data = mtp_up_buf->data();
                wt_up.nbytes = mtp_up_buf->size();
                archive.tensors[wt_up.name] = std::move(wt_up);

                WeightTensor wt_dn;
                wt_dn.name = "mtp.ffn_down_exps.weight";
                wt_dn.dtype = DType::MXFP4;
                wt_dn.shape = {static_cast<int64_t>(E), static_cast<int64_t>(lat), static_cast<int64_t>(ff)};
                wt_dn.data = mtp_dn_buf->data();
                wt_dn.nbytes = mtp_dn_buf->size();
                archive.tensors[wt_dn.name] = std::move(wt_dn);
                SI_LOG_INFO("Mapped NemoChonk built-in MTP head (mtp_layers.0: %u MXFP4 experts packed)", E);
            }
        }
    }

    // Remove raw source/vision/qscale entries so archive.tensors holds only canonical Smoothinfer + mtp.* tensors
    for (auto it = archive.tensors.begin(); it != archive.tensors.end(); ) {
        const std::string& k = it->first;
        const bool keep = (k.rfind("blk.", 0) == 0 || k.rfind("mtp.", 0) == 0 ||
                           k == "token_embd.weight" || k == "output_norm.weight" ||
                           k == "output.weight" || k == "hc_head_read.weight");
        if (!keep) it = archive.tensors.erase(it);
        else ++it;
    }

    return true;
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
        if (!fs::exists(index_path) && fs::exists(dir / "consolidated.safetensors.index.json")) {
            index_path = dir / "consolidated.safetensors.index.json";
        }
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

    // Load config.json or Mistral params.json if present.
    bool mapped_nemochonk = false;
    if (fs::exists(dir / "config.json")) {
        auto txt = read_text_file(dir / "config.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_hf_config_json(*j, archive->config);
        }
    } else if (fs::exists(dir / "params.json")) {
        auto txt = read_text_file(dir / "params.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) mapped_nemochonk = load_nemochonk_params_and_map(*j, *archive);
        }
    }

    // Normalize multimodal wrapper prefix model.language_model.* -> model.* (e.g. Muse-Glimmer / Gemma3 VLM)
    if (archive->find_tensor("model.layers.0.input_layernorm.weight") == nullptr &&
        archive->find_tensor("model.language_model.layers.0.input_layernorm.weight") != nullptr) {
        std::vector<std::string> to_rename;
        for (const auto& [k, _] : archive->tensors) {
            if (k.rfind("model.language_model.", 0) == 0) to_rename.push_back(k);
        }
        for (const std::string& old_k : to_rename) {
            std::string new_k = "model." + old_k.substr(std::strlen("model.language_model."));
            auto node = archive->tensors.extract(old_k);
            node.key() = new_k;
            node.mapped().name = new_k;
            archive->tensors.insert(std::move(node));
        }
    }

    // Unpack AWQ / GPTQ / Blockwise FP8 / ModelOpt MXFP8 & NVFP4 tensors if present.
    unpack_quantized_safetensors(*archive);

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
                auto resolve_tok_id = [&](const char* key, int32_t& dst) {
                    if (const auto* tv = j->find(key)) {
                        std::string tok_s;
                        if (tv->is_string()) tok_s = tv->as_string();
                        else if (tv->is_object()) {
                            if (const auto* c = tv->find("content"); c && c->is_string()) tok_s = c->as_string();
                        }
                        if (!tok_s.empty()) {
                            for (std::size_t idx = 0; idx < archive->tokenizer.vocab.size(); ++idx) {
                                if (archive->tokenizer.vocab[idx] == tok_s) {
                                    dst = static_cast<int32_t>(idx);
                                    break;
                                }
                            }
                        }
                    }
                };
                resolve_tok_id("bos_token", archive->config.bos_token_id);
                resolve_tok_id("eos_token", archive->config.eos_token_id);
            }
        }
    }
    if (archive->tokenizer.chat_template.empty() && fs::exists(dir / "chat_template.jinja")) {
        auto txt = read_text_file(dir / "chat_template.jinja");
        if (txt) archive->tokenizer.chat_template = std::move(*txt);
    }
    archive->tokenizer.bos_id = archive->config.bos_token_id;
    archive->tokenizer.eos_id = archive->config.eos_token_id;

    archive->config.has_qk_norm =
        (archive->find_tensor("model.layers.0.self_attn.q_norm.weight") != nullptr) ||
        (archive->find_tensor("model.language_model.layers.0.self_attn.q_norm.weight") != nullptr) ||
        archive->config.weightless_qk_norm;
    archive->config.has_qkv_bias =
        (archive->find_tensor("model.layers.0.self_attn.q_proj.bias") != nullptr) ||
        (archive->find_tensor("model.language_model.layers.0.self_attn.q_proj.bias") != nullptr);
    if (archive->find_tensor("model.language_model.layers.0.self_attn.gate_proj.weight") != nullptr ||
        archive->find_tensor("model.layers.0.self_attn.gate_proj.weight") != nullptr) {
        archive->config.separate_attn_gate = true;
    }
    if (!mapped_nemochonk && archive->find_tensor("lm_head.weight") == nullptr &&
        archive->find_tensor("output.weight") == nullptr) {
        archive->config.tie_word_embeddings = true;
    }
    {
        uint64_t layer_b = 0;
        for (const auto& [tn, wt] : archive->tensors) {
            if (tn.rfind("blk.", 0) == 0 || tn.find(".layers.") != std::string::npos) {
                if (tn.find("vision_tower") == std::string::npos && tn.find("embed_vision") == std::string::npos) {
                    layer_b += wt.nbytes;
                }
            }
        }
        archive->config.total_layer_bytes = layer_b;
        const WeightTensor* lm = archive->find_tensor("lm_head.weight");
        if (!lm) lm = archive->find_tensor("output.weight");
        if (!lm) lm = archive->find_tensor("model.embed_tokens.weight");
        if (!lm) lm = archive->find_tensor("model.language_model.embed_tokens.weight");
        if (!lm) lm = archive->find_tensor("token_embd.weight");
        if (lm) archive->config.lm_head_bytes = lm->nbytes;
    }
    if (mapped_nemochonk) {
        archive->tokenizer.byte_level_bpe = true;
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
