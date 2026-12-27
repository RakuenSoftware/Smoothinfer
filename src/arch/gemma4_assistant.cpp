#include "arch/gemma4_assistant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

#include "core/json.h"
#include "core/log.h"
#include "model/model_config.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::filesystem::path resolve_config_path(const std::string& path) {
    namespace fs = std::filesystem;
    fs::path p(path);
    return fs::is_directory(p) ? (p / "config.json") : (p.parent_path() / "config.json");
}

const WeightTensor* find_tensor_any(const ModelArchive& ar, std::initializer_list<std::string> names) {
    for (const auto& name : names) {
        if (const WeightTensor* wt = ar.find_tensor(name)) return wt;
    }
    return nullptr;
}

std::size_t wt_numel(const WeightTensor& wt) noexcept {
    if (wt.shape.empty()) return 0;
    std::size_t n = 1;
    for (int64_t d : wt.shape) n *= static_cast<std::size_t>(std::max<int64_t>(0, d));
    return n;
}

Status upload_f32_tensor(Device& dev, const WeightTensor& wt, BufferPtr& out_buf) {
    const std::size_t n = wt_numel(wt);
    std::vector<float> f32(n);
    if (wt.dtype == DType::F32) {
        std::memcpy(f32.data(), wt.data, n * sizeof(float));
    } else if (wt.dtype == DType::BF16) {
        const auto* src = static_cast<const uint16_t*>(wt.data);
        for (std::size_t i = 0; i < n; ++i) f32[i] = bf16_to_f32(src[i]);
    } else if (wt.dtype == DType::F16) {
        const auto* src = static_cast<const uint16_t*>(wt.data);
        for (std::size_t i = 0; i < n; ++i) f32[i] = f16_to_f32(src[i]);
    } else {
        dequantize_row(wt.dtype, wt.data, f32.data(), static_cast<uint32_t>(n));
    }
    auto b_or = dev.allocate(n * sizeof(float), MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**b_or, 0, f32.data(), n * sizeof(float));
    if (!st) return st;
    out_buf = std::move(*b_or);
    return Status::ok();
}

Status upload_linear_tensor(Device& dev, const WeightTensor& wt, BufferPtr& out_buf,
                            DType& out_dt, float& out_scale) {
    out_dt = wt.dtype;
    out_scale = (wt.tensor_scale != 0.0f) ? wt.tensor_scale : 1.0f;
    const uint32_t rows = wt.shape.size() >= 2 ? static_cast<uint32_t>(wt.shape[0]) : 1u;
    const uint32_t cols = wt.shape.size() >= 2 ? static_cast<uint32_t>(wt.shape[1]) : static_cast<uint32_t>(wt_numel(wt));
    auto up_or = dev.upload_quantized_weight(wt.dtype, wt.data, rows, cols, MemDomain::DeviceLocal);
    if (up_or) {
        out_buf = std::move(*up_or);
        return Status::ok();
    }
    auto b_or = dev.allocate(wt.nbytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**b_or, 0, wt.data, wt.nbytes);
    if (!st) return st;
    out_buf = std::move(*b_or);
    return Status::ok();
}

float read_scalar_f32(const WeightTensor& wt) {
    if (wt.nbytes == 0 || !wt.data) return 1.0f;
    if (wt.dtype == DType::F32) {
        float v = 1.0f;
        std::memcpy(&v, wt.data, sizeof(float));
        return v;
    }
    if (wt.dtype == DType::BF16) {
        uint16_t u = 0;
        std::memcpy(&u, wt.data, sizeof(uint16_t));
        return bf16_to_f32(u);
    }
    if (wt.dtype == DType::F16) {
        uint16_t u = 0;
        std::memcpy(&u, wt.data, sizeof(uint16_t));
        return f16_to_f32(u);
    }
    return 1.0f;
}

} // namespace

bool Gemma4AssistantDrafter::is_gemma4_assistant_checkpoint(const std::string& path) {
    const std::string txt = read_text_file(resolve_config_path(path));
    if (txt.empty()) return false;
    return txt.find("\"gemma4_unified_assistant\"") != std::string::npos ||
           txt.find("Gemma4UnifiedAssistantForCausalLM") != std::string::npos;
}

StatusOr<Gemma4AssistantConfig> Gemma4AssistantDrafter::parse_config(const std::string& path) {
    const auto cfg_path = resolve_config_path(path);
    const std::string txt = read_text_file(cfg_path);
    if (txt.empty()) {
        return Status::not_found("Gemma4 assistant config.json not found at " + cfg_path.string());
    }
    auto root_or = parse_json(txt);
    if (!root_or) {
        return Status::invalid_argument("Invalid JSON in Gemma4 assistant config.json: " + root_or.status().message());
    }
    const JsonValue& root = *root_or;
    const JsonValue* tc = root.find("text_config");
    if (!tc || !tc->is_object()) tc = &root;

    auto get_u32 = [&](const JsonValue& obj, const char* key, uint32_t def) -> uint32_t {
        if (const auto* v = obj.find(key); v && v->is_number()) return static_cast<uint32_t>(v->as_int());
        return def;
    };
    auto get_f32 = [&](const JsonValue& obj, const char* key, float def) -> float {
        if (const auto* v = obj.find(key); v && v->is_number()) return static_cast<float>(v->as_double());
        return def;
    };

    Gemma4AssistantConfig cfg{};
    cfg.backbone_hidden_size = get_u32(root, "backbone_hidden_size", 0u);
    cfg.hidden_size = get_u32(*tc, "hidden_size", 0u);
    cfg.intermediate_size = get_u32(*tc, "intermediate_size", 0u);
    cfg.num_layers = get_u32(*tc, "num_hidden_layers", 0u);
    cfg.num_heads = get_u32(*tc, "num_attention_heads", 0u);
    cfg.num_kv_heads = get_u32(*tc, "num_key_value_heads", 0u);
    cfg.num_global_kv_heads = get_u32(*tc, "num_global_key_value_heads", cfg.num_kv_heads);
    cfg.head_dim = get_u32(*tc, "head_dim", 0u);
    cfg.global_head_dim = get_u32(*tc, "global_head_dim", cfg.head_dim);
    cfg.sliding_window = get_u32(*tc, "sliding_window", 1024u);
    cfg.vocab_size = get_u32(*tc, "vocab_size", 0u);
    cfg.rms_norm_eps = get_f32(*tc, "rms_norm_eps", 1e-6f);
    cfg.final_logit_softcapping = get_f32(*tc, "final_logit_softcapping", 0.0f);

    if (const auto* rp = tc->find("rope_parameters"); rp && rp->is_object()) {
        if (const auto* sl = rp->find("sliding_attention"); sl && sl->is_object()) {
            cfg.sliding_rope_theta = get_f32(*sl, "rope_theta", cfg.sliding_rope_theta);
        }
        if (const auto* fl = rp->find("full_attention"); fl && fl->is_object()) {
            cfg.full_rope_theta = get_f32(*fl, "rope_theta", cfg.full_rope_theta);
            cfg.full_partial_rotary_factor = get_f32(*fl, "partial_rotary_factor", cfg.full_partial_rotary_factor);
            if (const auto* rt = fl->find("rope_type"); rt && rt->is_string()) {
                cfg.full_rope_proportional = (rt->as_string() == "proportional");
            }
        }
    }

    cfg.layer_is_full.assign(cfg.num_layers, false);
    if (const auto* lt = tc->find("layer_types"); lt && lt->is_array()) {
        const auto& arr = lt->as_array();
        for (uint32_t l = 0; l < cfg.num_layers && l < arr.size(); ++l) {
            if (arr[l].is_string() && arr[l].as_string() == "full_attention") {
                cfg.layer_is_full[l] = true;
            }
        }
    }

    if (cfg.backbone_hidden_size == 0u || cfg.hidden_size == 0u || cfg.intermediate_size == 0u ||
        cfg.num_layers == 0u || cfg.num_heads == 0u || cfg.num_kv_heads == 0u ||
        cfg.head_dim == 0u || cfg.vocab_size == 0u) {
        return Status::invalid_argument("Incomplete Gemma4 assistant config at " + cfg_path.string());
    }
    return cfg;
}

StatusOr<std::unique_ptr<Gemma4AssistantDrafter>> Gemma4AssistantDrafter::load(
    const std::string& path,
    const ModelConfig& trunk_cfg,
    Device& prefer_dev,
    Device& cpu_dev) {
    auto cfg_or = parse_config(path);
    if (!cfg_or) return cfg_or.status();
    const Gemma4AssistantConfig cfg = *cfg_or;

    if (cfg.backbone_hidden_size != trunk_cfg.hidden_size || cfg.vocab_size != trunk_cfg.vocab_size) {
        return Status::invalid_argument(
            "Gemma4 assistant dimensions (H_trunk=" + std::to_string(cfg.backbone_hidden_size) +
            ", vocab=" + std::to_string(cfg.vocab_size) + ") do not match trunk (H=" +
            std::to_string(trunk_cfg.hidden_size) + ", vocab=" + std::to_string(trunk_cfg.vocab_size) + ")");
    }

    int last_s = -1, last_f = -1;
    for (uint32_t l = 0; l < trunk_cfg.num_layers; ++l) {
        if (trunk_cfg.is_full_attn_layer(l)) last_f = static_cast<int>(l);
        else last_s = static_cast<int>(l);
    }
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        if (cfg.layer_is_full[l] && last_f < 0) {
            return Status::invalid_argument("Gemma4 assistant requires a full-attention trunk layer");
        }
        if (!cfg.layer_is_full[l] && last_s < 0) {
            return Status::invalid_argument("Gemma4 assistant requires a sliding-attention trunk layer");
        }
    }

    auto ar_or = load_model_archive(path);
    if (!ar_or) return ar_or.status();
    const ModelArchive& ar = **ar_or;

    // Measure body vs lm_head bytes to pick optimal GPU+CPU placement within free VRAM.
    const WeightTensor* lm_wt = find_tensor_any(ar, {"model.embed_tokens.weight", "lm_head.weight"});
    if (!lm_wt) return Status::not_found("Gemma4 assistant missing model.embed_tokens.weight");
    const std::size_t lm_bytes = lm_wt->nbytes;
    std::size_t body_bytes = 0;
    for (const auto& kv : ar.tensors) {
        if (kv.first != lm_wt->name) body_bytes += kv.second.nbytes;
    }

    Device* body_dev = &cpu_dev;
    Device* lm_dev = &cpu_dev;
    if (prefer_dev.info().kind != DeviceKind::Cpu) {
        const uint64_t fv = prefer_dev.query_free_mem_bytes();
        const uint64_t margin = 192ull * 1024ull * 1024ull;
        if (fv >= body_bytes + lm_bytes + margin) {
            body_dev = &prefer_dev;
            lm_dev = &prefer_dev;
        } else if (fv >= body_bytes + 128ull * 1024ull * 1024ull) {
            body_dev = &prefer_dev;
            lm_dev = &cpu_dev;
        }
    }

    auto dr = std::unique_ptr<Gemma4AssistantDrafter>(
        new Gemma4AssistantDrafter(cfg, *body_dev, *lm_dev, cpu_dev));
    dr->last_sliding_layer_ = (last_s >= 0) ? static_cast<uint32_t>(last_s) : 0u;
    dr->last_full_layer_ = (last_f >= 0) ? static_cast<uint32_t>(last_f) : 0u;

    auto req_linear = [&](Device& d, std::initializer_list<std::string> names, Weight& dst) -> Status {
        const WeightTensor* wt = find_tensor_any(ar, names);
        if (!wt) return Status::not_found("Gemma4 assistant missing tensor: " + *names.begin());
        return upload_linear_tensor(d, *wt, dst.buf, dst.dtype, dst.tensor_scale);
    };
    auto req_norm = [&](Device& d, std::initializer_list<std::string> names, Weight& dst) -> Status {
        const WeightTensor* wt = find_tensor_any(ar, names);
        if (!wt) return Status::not_found("Gemma4 assistant missing norm tensor: " + *names.begin());
        dst.dtype = DType::F32;
        dst.tensor_scale = 1.0f;
        return upload_f32_tensor(d, *wt, dst.buf);
    };

    Status st = Status::ok();
    if (!(st = req_linear(*body_dev, {"pre_projection.weight"}, dr->pre_proj_))) return st;
    if (!(st = req_linear(*body_dev, {"post_projection.weight"}, dr->post_proj_))) return st;
    if (!(st = req_norm(*body_dev, {"model.norm.weight", "output_norm.weight"}, dr->final_norm_))) return st;
    if (!(st = upload_linear_tensor(*lm_dev, *lm_wt, dr->lm_head_.buf, dr->lm_head_.dtype, dr->lm_head_.tensor_scale))) {
        return st;
    }

    dr->layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        Layer& L = dr->layers_[l];
        L.is_full = cfg.layer_is_full[l];
        L.trunk_layer = L.is_full ? dr->last_full_layer_ : dr->last_sliding_layer_;
        L.head_dim = L.is_full ? cfg.global_head_dim : cfg.head_dim;
        L.num_kv_heads = L.is_full ? cfg.num_global_kv_heads : cfg.num_kv_heads;
        L.sliding_window = L.is_full ? 0u : cfg.sliding_window;
        L.rope_theta = L.is_full ? cfg.full_rope_theta : cfg.sliding_rope_theta;
        L.rope_proportional = L.is_full ? cfg.full_rope_proportional : false;
        L.rope_dim = L.is_full
            ? static_cast<uint32_t>(std::lround(static_cast<double>(L.head_dim) * cfg.full_partial_rotary_factor))
            : L.head_dim;

        const std::string pre = "model.layers." + std::to_string(l) + ".";
        if (!(st = req_norm(*body_dev, {pre + "input_layernorm.weight"}, L.input_norm))) return st;
        if (!(st = req_linear(*body_dev, {pre + "self_attn.q_proj.weight"}, L.q_proj))) return st;
        if (!(st = req_norm(*body_dev, {pre + "self_attn.q_norm.weight"}, L.q_norm))) return st;
        if (!(st = req_linear(*body_dev, {pre + "self_attn.o_proj.weight"}, L.o_proj))) return st;
        if (!(st = req_norm(*body_dev, {pre + "post_attention_layernorm.weight"}, L.post_attn_norm))) return st;
        if (!(st = req_norm(*body_dev, {pre + "pre_feedforward_layernorm.weight"}, L.pre_ffn_norm))) return st;
        if (!(st = req_linear(*body_dev, {pre + "mlp.gate_proj.weight"}, L.gate_proj))) return st;
        if (!(st = req_linear(*body_dev, {pre + "mlp.up_proj.weight"}, L.up_proj))) return st;
        if (!(st = req_linear(*body_dev, {pre + "mlp.down_proj.weight"}, L.down_proj))) return st;
        if (!(st = req_norm(*body_dev, {pre + "post_feedforward_layernorm.weight"}, L.post_ffn_norm))) return st;
        if (const WeightTensor* ls = find_tensor_any(ar, {pre + "layer_scalar", pre + "layer_scalar.weight"})) {
            L.layer_scalar = read_scalar_f32(*ls);
        }
    }

    // Allocate persistent M=1 scratch buffers.
    auto alloc_dev = [](Device& d, std::size_t elems, BufferPtr& out) -> Status {
        auto b = d.allocate(elems * sizeof(float), MemDomain::DeviceLocal);
        if (!b) return b.status();
        out = std::move(*b);
        return Status::ok();
    };
    const uint32_t H = cfg.hidden_size;
    const uint32_t Ht = cfg.backbone_hidden_size;
    const uint32_t FF = cfg.intermediate_size;
    const uint32_t q_s = cfg.num_heads * cfg.head_dim;
    const uint32_t q_f = cfg.num_heads * cfg.global_head_dim;

    if (!(st = alloc_dev(*body_dev, 2u * Ht, dr->b_c_))) return st;
    if (!(st = alloc_dev(*body_dev, H, dr->b_x_))) return st;
    if (!(st = alloc_dev(*body_dev, H, dr->b_h_))) return st;
    if (!(st = alloc_dev(*body_dev, q_s, dr->b_q_s_))) return st;
    if (!(st = alloc_dev(*body_dev, q_s, dr->b_a_s_))) return st;
    if (!(st = alloc_dev(*body_dev, q_f, dr->b_q_f_))) return st;
    if (!(st = alloc_dev(*body_dev, q_f, dr->b_a_f_))) return st;
    if (!(st = alloc_dev(*body_dev, FF, dr->b_gate_))) return st;
    if (!(st = alloc_dev(*body_dev, FF, dr->b_up_))) return st;
    if (!(st = alloc_dev(*body_dev, FF, dr->b_act_))) return st;
    if (!(st = alloc_dev(*body_dev, H, dr->b_hd_))) return st;
    if (!(st = alloc_dev(*body_dev, Ht, dr->b_hn_))) return st;
    if (lm_dev != body_dev) {
        if (!(st = alloc_dev(*lm_dev, H, dr->lm_in_))) return st;
    }
    if (!(st = alloc_dev(*lm_dev, cfg.vocab_size, dr->lm_logits_))) return st;

    dr->h_concat_.resize(2u * Ht, 0.0f);
    dr->h_q_tmp_.resize(std::max(q_s, q_f), 0.0f);
    dr->h_a_tmp_.resize(std::max(q_s, q_f), 0.0f);
    dr->h_lm_tmp_.resize(H, 0.0f);

    SI_LOG_INFO("Loaded Gemma4 assistant '%s': layers=%u H=%u FF=%u H_trunk=%u body=%s(%.1f MiB) lm_head=%s(%.1f MiB) shared_kv=(s:%u, f:%u)",
                path.c_str(), cfg.num_layers, H, FF, Ht,
                body_dev->info().id.c_str(), static_cast<double>(body_bytes) / (1024.0 * 1024.0),
                lm_dev->info().id.c_str(), static_cast<double>(lm_bytes) / (1024.0 * 1024.0),
                dr->last_sliding_layer_, dr->last_full_layer_);
    return dr;
}

StatusOr<std::vector<int32_t>> Gemma4AssistantDrafter::draft_tokens(
    int32_t anchor_token,
    const float* trunk_post_norm_h,
    uint32_t committed_pos,
    uint32_t seq_kv,
    uint32_t draft_k,
    const std::function<Status(int32_t, float*)>& lookup_scaled_trunk_emb,
    const PagedKVCache& trunk_kv,
    Device* sliding_kv_dev,
    Device* full_kv_dev,
    std::vector<std::vector<float>>* out_draft_logits,
    const std::function<int32_t(const std::vector<float>&)>& sample_fn) {
    if (draft_k == 0u) return std::vector<int32_t>{};

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t Ht = cfg_.backbone_hidden_size;
    const uint32_t FF = cfg_.intermediate_size;
    const uint32_t nh = cfg_.num_heads;
    const uint32_t V = cfg_.vocab_size;
    const KVDType kv_dt = trunk_kv.kv_dtype();
    Stream& bs = body_dev_.default_stream();
    Stream& ls = lm_dev_.default_stream();

    std::vector<int32_t> proposed;
    proposed.reserve(draft_k);
    if (out_draft_logits) {
        out_draft_logits->clear();
        out_draft_logits->reserve(draft_k);
    }

    auto ensure_kv_scratch = [&](bool is_full, Device& kdev, uint32_t q_dim) -> Status {
        BufferPtr& qb = is_full ? kv_q_f_ : kv_q_s_;
        BufferPtr& ab = is_full ? kv_a_f_ : kv_a_s_;
        Device*& bdev = is_full ? kv_f_buf_dev_ : kv_s_buf_dev_;
        if (bdev != &kdev || !qb || !ab) {
            auto q_or = kdev.allocate(static_cast<std::size_t>(q_dim) * sizeof(float), MemDomain::DeviceLocal);
            if (!q_or) return q_or.status();
            auto a_or = kdev.allocate(static_cast<std::size_t>(q_dim) * sizeof(float), MemDomain::DeviceLocal);
            if (!a_or) return a_or.status();
            qb = std::move(*q_or);
            ab = std::move(*a_or);
            bdev = &kdev;
        }
        return Status::ok();
    };

    int32_t cur_tok = anchor_token;
    Status st = Status::ok();
    for (uint32_t d = 0u; d < draft_k; ++d) {
        if (!(st = lookup_scaled_trunk_emb(cur_tok, h_concat_.data()))) return st;
        if (d == 0u) {
            std::memcpy(h_concat_.data() + Ht, trunk_post_norm_h, static_cast<std::size_t>(Ht) * sizeof(float));
            if (!(st = body_dev_.copy_to_device(*b_c_, 0, h_concat_.data(), static_cast<std::size_t>(2u * Ht) * sizeof(float)))) {
                return st;
            }
        } else {
            // Embed goes into [0..Ht); b_hn_ from previous round goes directly into [Ht..2*Ht) on body_dev_.
            if (!(st = body_dev_.copy_to_device(*b_c_, 0, h_concat_.data(), static_cast<std::size_t>(Ht) * sizeof(float)))) {
                return st;
            }
            if (!(st = body_dev_.copy_buffer(bs, *b_hn_, 0, *b_c_, static_cast<std::size_t>(Ht) * sizeof(float),
                                             static_cast<std::size_t>(Ht) * sizeof(float)))) {
                return st;
            }
        }

        if (!(st = body_dev_.op_gemm(bs, *b_c_, *pre_proj_.buf, *b_x_,
                                     {.M = 1u, .N = H, .K = 2u * Ht, .trans_b = true,
                                      .alpha = pre_proj_.tensor_scale, .b_dtype = pre_proj_.dtype}))) return st;

        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const Layer& L = layers_[l];
            const uint32_t q_dim = nh * L.head_dim;
            Buffer& q_buf = L.is_full ? *b_q_f_ : *b_q_s_;
            Buffer& a_buf = L.is_full ? *b_a_f_ : *b_a_s_;

            if (!(st = body_dev_.op_rmsnorm(bs, *b_x_, *L.input_norm.buf, *b_h_,
                                            {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = body_dev_.op_gemm(bs, *b_h_, *L.q_proj.buf, q_buf,
                                         {.M = 1u, .N = q_dim, .K = H, .trans_b = true,
                                          .alpha = L.q_proj.tensor_scale, .b_dtype = L.q_proj.dtype}))) return st;
            if (!(st = body_dev_.op_rmsnorm(bs, q_buf, *L.q_norm.buf, q_buf,
                                            {.rows = nh, .cols = L.head_dim, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = body_dev_.op_rope(bs, q_buf, q_buf,
                                         {.tokens = 1u, .n_heads = nh, .head_dim = L.head_dim,
                                          .pos_offset = committed_pos, .theta = L.rope_theta,
                                          .neox_style = true, .rope_dim = L.rope_dim,
                                          .rope_proportional = L.rope_proportional}))) return st;

            Device* kv_dev = L.is_full ? full_kv_dev : sliding_kv_dev;
            if (!kv_dev) kv_dev = &body_dev_;
            const AttentionParams ap{
                .seq_q = 1u,
                .seq_kv = seq_kv,
                .n_heads = nh,
                .n_kv_heads = L.num_kv_heads,
                .head_dim = L.head_dim,
                .pos_offset = committed_pos,
                .scale = 1.0f,
                .causal = true,
                .sliding_window = L.sliding_window,
                .logit_softcap = 0.0f,
                .kv_dtype = kv_dt,
            };
            const Buffer& kc = trunk_kv.k_buffer(L.trunk_layer);
            const Buffer& vc = trunk_kv.v_buffer(L.trunk_layer);
            if (kv_dev == &body_dev_) {
                if (!(st = body_dev_.op_attention(bs, q_buf, kc, vc, a_buf, ap))) return st;
            } else {
                if (!(st = ensure_kv_scratch(L.is_full, *kv_dev, q_dim))) return st;
                Buffer& kqb = L.is_full ? *kv_q_f_ : *kv_q_s_;
                Buffer& kab = L.is_full ? *kv_a_f_ : *kv_a_s_;
                const std::size_t q_bytes = static_cast<std::size_t>(q_dim) * sizeof(float);
                if (!(st = body_dev_.copy_from_device(h_q_tmp_.data(), q_buf, 0, q_bytes))) return st;
                if (!(st = kv_dev->copy_to_device(kqb, 0, h_q_tmp_.data(), q_bytes))) return st;
                if (!(st = kv_dev->op_attention(kv_dev->default_stream(), kqb, kc, vc, kab, ap))) return st;
                if (!(st = kv_dev->copy_from_device(h_a_tmp_.data(), kab, 0, q_bytes))) return st;
                if (!(st = body_dev_.copy_to_device(a_buf, 0, h_a_tmp_.data(), q_bytes))) return st;
            }

            if (!(st = body_dev_.op_gemm(bs, a_buf, *L.o_proj.buf, *b_h_,
                                         {.M = 1u, .N = H, .K = q_dim, .trans_b = true,
                                          .alpha = L.o_proj.tensor_scale, .b_dtype = L.o_proj.dtype}))) return st;
            if (!(st = body_dev_.op_rmsnorm(bs, *b_h_, *L.post_attn_norm.buf, *b_h_,
                                            {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = body_dev_.op_add(bs, *b_x_, *b_h_, *b_x_, {.count = H}))) return st;

            if (!(st = body_dev_.op_rmsnorm(bs, *b_x_, *L.pre_ffn_norm.buf, *b_h_,
                                            {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = body_dev_.op_gemm(bs, *b_h_, *L.gate_proj.buf, *b_gate_,
                                         {.M = 1u, .N = FF, .K = H, .trans_b = true,
                                          .alpha = L.gate_proj.tensor_scale, .b_dtype = L.gate_proj.dtype}))) return st;
            if (!(st = body_dev_.op_gemm(bs, *b_h_, *L.up_proj.buf, *b_up_,
                                         {.M = 1u, .N = FF, .K = H, .trans_b = true,
                                          .alpha = L.up_proj.tensor_scale, .b_dtype = L.up_proj.dtype}))) return st;
            if (!(st = body_dev_.op_silu_mul(bs, *b_gate_, *b_up_, *b_act_, {.count = FF, .gelu = true}))) return st;
            if (!(st = body_dev_.op_gemm(bs, *b_act_, *L.down_proj.buf, *b_h_,
                                         {.M = 1u, .N = H, .K = FF, .trans_b = true,
                                          .alpha = L.down_proj.tensor_scale, .b_dtype = L.down_proj.dtype}))) return st;
            if (!(st = body_dev_.op_rmsnorm(bs, *b_h_, *L.post_ffn_norm.buf, *b_h_,
                                            {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = body_dev_.op_add(bs, *b_x_, *b_h_, *b_x_, {.count = H}))) return st;
            if (L.layer_scalar != 1.0f) {
                if (!(st = body_dev_.op_scale_add(bs, *b_x_, *b_x_, {.count = H, .scale = L.layer_scalar - 1.0f}))) return st;
            }
        }

        if (!(st = body_dev_.op_rmsnorm(bs, *b_x_, *final_norm_.buf, *b_hd_,
                                        {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;

        // Compute post_projection(b_hd) for next round on body_dev_ before lm_head sync (overlaps when lm_dev == cpu).
        if (d + 1u < draft_k) {
            if (!(st = body_dev_.op_gemm(bs, *b_hd_, *post_proj_.buf, *b_hn_,
                                         {.M = 1u, .N = Ht, .K = H, .trans_b = true,
                                          .alpha = post_proj_.tensor_scale, .b_dtype = post_proj_.dtype}))) return st;
        }

        const Buffer* lm_src = b_hd_.get();
        if (&lm_dev_ != &body_dev_) {
            if (!(st = body_dev_.copy_from_device(h_lm_tmp_.data(), *b_hd_, 0, static_cast<std::size_t>(H) * sizeof(float)))) {
                return st;
            }
            if (!(st = lm_dev_.copy_to_device(*lm_in_, 0, h_lm_tmp_.data(), static_cast<std::size_t>(H) * sizeof(float)))) {
                return st;
            }
            lm_src = lm_in_.get();
        }

        if (!(st = lm_dev_.op_gemm(ls, *lm_src, *lm_head_.buf, *lm_logits_,
                                   {.M = 1u, .N = V, .K = H, .trans_b = true,
                                    .alpha = lm_head_.tensor_scale, .b_dtype = lm_head_.dtype}))) return st;

        int32_t next_tok = 0;
        if (!out_draft_logits && !sample_fn) {
            auto arg_or = lm_dev_.op_argmax_rows(ls, *lm_logits_, 1u, V);
            if (arg_or && !arg_or->empty()) {
                next_tok = (*arg_or)[0];
            } else {
                std::vector<float> logits(V);
                if (!(st = lm_dev_.copy_from_device(logits.data(), *lm_logits_, 0, static_cast<std::size_t>(V) * sizeof(float)))) {
                    return st;
                }
                int32_t bi = 0;
                float bv = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0u; v < V; ++v) {
                    if (logits[v] > bv) { bv = logits[v]; bi = static_cast<int32_t>(v); }
                }
                next_tok = bi;
            }
        } else {
            std::vector<float> logits(V);
            if (!(st = lm_dev_.copy_from_device(logits.data(), *lm_logits_, 0, static_cast<std::size_t>(V) * sizeof(float)))) {
                return st;
            }
            if (cfg_.final_logit_softcapping > 0.0f) {
                const float cap = cfg_.final_logit_softcapping;
                const float inv_cap = 1.0f / cap;
                for (float& x : logits) x = cap * std::tanh(x * inv_cap);
            }
            if (sample_fn) {
                next_tok = sample_fn(logits);
            } else {
                int32_t bi = 0;
                float bv = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0u; v < V; ++v) {
                    if (logits[v] > bv) { bv = logits[v]; bi = static_cast<int32_t>(v); }
                }
                next_tok = bi;
            }
            if (out_draft_logits) out_draft_logits->push_back(std::move(logits));
        }

        proposed.push_back(next_tok);
        cur_tok = next_tok;
    }

    stats_.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return proposed;
}

} // namespace si
