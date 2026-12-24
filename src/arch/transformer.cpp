#include "arch/transformer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "comm/transfer.h"
#include "core/log.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

uint64_t dtype_to_quant_bit(DType dt) noexcept {
    switch (dt) {
        case DType::F32:      return QuantBit::F32;
        case DType::F16:      return QuantBit::F16;
        case DType::BF16:     return QuantBit::BF16;
        case DType::FP8_E4M3: return QuantBit::FP8_E4M3;
        case DType::I8:       return QuantBit::I8;
        case DType::Q4_0:     return QuantBit::Q4_0;
        case DType::Q4_K:     return QuantBit::Q4_K;
        case DType::Q5_K:     return QuantBit::Q5_K;
        case DType::Q6_K:     return QuantBit::Q6_K;
        case DType::Q8_0:     return QuantBit::Q8_0;
        case DType::MXFP4:    return QuantBit::MXFP4;
        default:              return QuantBit::None;
    }
}

const WeightTensor* find_any(const ModelArchive& ar, std::initializer_list<std::string> names) {
    for (const auto& n : names) {
        if (const auto* t = ar.find_tensor(n)) return t;
    }
    return nullptr;
}

StatusOr<WeightBuf> upload_raw_slice(Device& dev, DType src_dt, const void* src_data,
                                     uint64_t rows, uint64_t cols, bool force_f32) {
    const uint64_t numel = rows * cols;
    if (force_f32) {
        std::vector<float> tmp(static_cast<std::size_t>(numel));
        if (src_dt == DType::F32) {
            std::memcpy(tmp.data(), src_data, tmp.size() * sizeof(float));
        } else {
            const std::size_t row_bytes = dtype_nbytes(src_dt, static_cast<std::size_t>(cols));
            const auto* sb = static_cast<const uint8_t*>(src_data);
            for (uint64_t r = 0; r < rows; ++r) {
                if (!dequantize_row(src_dt, sb + r * row_bytes,
                                    tmp.data() + r * cols, static_cast<uint32_t>(cols))) {
                    return Status::unimplemented(std::string("Cannot dequantize dtype ") + dtype_name(src_dt));
                }
            }
        }
        auto buf_or = dev.allocate(tmp.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, tmp.data(), tmp.size() * sizeof(float));
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::F32};
    }

    // Keep native compressed/quantized format if target device supports it natively!
    if ((dev.info().supported_quants & dtype_to_quant_bit(src_dt)) != 0) {
        const std::size_t nbytes = static_cast<std::size_t>(rows) *
                                   dtype_nbytes(src_dt, static_cast<std::size_t>(cols));
        auto buf_or = dev.allocate(nbytes, MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, src_data, nbytes);
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = src_dt};
    }

    // Fallback: dequantize row-by-row into F16 (if supported) or F32 for devices without native K-quant shaders.
    const bool use_f16 = (dev.info().supported_quants & QuantBit::F16) != 0;
    const std::size_t row_bytes = dtype_nbytes(src_dt, static_cast<std::size_t>(cols));
    const auto* sb = static_cast<const uint8_t*>(src_data);
    std::vector<float> row_f32(static_cast<std::size_t>(cols));

    if (use_f16) {
        std::vector<uint16_t> out_f16(static_cast<std::size_t>(numel));
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(src_dt, sb + r * row_bytes, row_f32.data(), static_cast<uint32_t>(cols))) {
                return Status::unimplemented(std::string("Cannot dequantize dtype ") + dtype_name(src_dt));
            }
            for (uint64_t c = 0; c < cols; ++c) {
                out_f16[r * cols + c] = f32_to_f16(row_f32[c]);
            }
        }
        auto buf_or = dev.allocate(out_f16.size() * sizeof(uint16_t), MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, out_f16.data(), out_f16.size() * sizeof(uint16_t));
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::F16};
    } else {
        std::vector<float> out_f32(static_cast<std::size_t>(numel));
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(src_dt, sb + r * row_bytes,
                                out_f32.data() + r * cols, static_cast<uint32_t>(cols))) {
                return Status::unimplemented(std::string("Cannot dequantize dtype ") + dtype_name(src_dt));
            }
        }
        auto buf_or = dev.allocate(out_f32.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, out_f32.data(), out_f32.size() * sizeof(float));
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::F32};
    }
}

StatusOr<WeightBuf> upload_tensor(Device& dev, const WeightTensor& wt, bool force_f32) {
    uint64_t rows = 1;
    uint64_t cols = 1;
    if (wt.shape.size() == 1) {
        rows = 1;
        cols = static_cast<uint64_t>(wt.shape[0]);
    } else if (wt.shape.size() >= 2) {
        cols = static_cast<uint64_t>(wt.shape.back());
        rows = 1;
        for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
            rows *= static_cast<uint64_t>(wt.shape[i]);
        }
    }
    return upload_raw_slice(dev, wt.dtype, wt.data, rows, cols, force_f32);
}

} // namespace

Status TransformerModel::transfer_buffer(Device& src_dev, const Buffer& src, std::size_t src_off,
                                         Device& dst_dev, Buffer& dst, std::size_t dst_off,
                                         std::size_t bytes) {
    if (&src_dev != &dst_dev) {
        ++stats_.cross_device_transfers;
        stats_.cross_device_bytes += bytes;
    }
    return TransferEngine::copy(src_dev, src, src_off, dst_dev, dst, dst_off, bytes);
}

StatusOr<std::unique_ptr<TransformerModel>> TransformerModel::load(
    const ModelArchive& archive,
    const PlacementPlan& plan,
    uint32_t max_seq_len) {
    const ModelConfig& cfg = archive.config;
    if (cfg.num_layers == 0 || cfg.hidden_size == 0 || cfg.num_heads == 0 || cfg.vocab_size == 0) {
        return Status::invalid_argument("Incomplete ModelConfig in ModelArchive");
    }
    if (plan.layers.size() != cfg.num_layers || !plan.embed_device || !plan.lm_head_device) {
        return Status::invalid_argument("PlacementPlan does not match ModelConfig");
    }

    auto model = std::make_unique<TransformerModel>();
    model->cfg_ = cfg;
    model->plan_ = plan;
    model->tokenizer_ = Tokenizer(archive.tokenizer);

    const uint32_t kv_max = (max_seq_len > 0) ? max_seq_len : std::min<uint32_t>(cfg.max_seq_len, 4096);
    Status st = model->kv_cache_.init(cfg, plan, kv_max);
    if (!st) return st;

    // 1. Token embeddings
    const WeightTensor* emb_wt = find_any(archive, {"token_embd.weight", "model.embed_tokens.weight"});
    if (!emb_wt) return Status::not_found("Missing token embedding weight tensor");
    auto emb_or = upload_tensor(*plan.embed_device, *emb_wt, false);
    if (!emb_or) return emb_or.status();
    model->token_embd_ = std::move(*emb_or);

    // 2. Final RMSNorm & LM head
    const WeightTensor* norm_wt = find_any(archive, {"output_norm.weight", "model.norm.weight"});
    if (!norm_wt) return Status::not_found("Missing final output norm weight");
    auto onorm_or = upload_tensor(*plan.lm_head_device, *norm_wt, true);
    if (!onorm_or) return onorm_or.status();
    model->output_norm_ = std::move(*onorm_or);

    const WeightTensor* head_wt = find_any(archive, {"output.weight", "lm_head.weight"});
    if (head_wt) {
        auto h_or = upload_tensor(*plan.lm_head_device, *head_wt, false);
        if (!h_or) return h_or.status();
        model->lm_head_ = std::move(*h_or);
    } else if (cfg.tie_word_embeddings) {
        if (plan.lm_head_device == plan.embed_device) {
            model->lm_head_ = model->token_embd_;
        } else {
            auto h_or = upload_tensor(*plan.lm_head_device, *emb_wt, false);
            if (!h_or) return h_or.status();
            model->lm_head_ = std::move(*h_or);
        }
    } else {
        return Status::not_found("Missing lm_head/output weight and tie_word_embeddings=false");
    }

    // 3. Per-layer weights uploaded directly onto each layer's (and each MoE expert's!) assigned Device.
    model->layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lp = plan.layers[l];
        auto& lw = model->layers_[l];
        lw.attn_dev = lp.attn_device;
        lw.ffn_dev = lp.ffn_device;

        const std::string g_pre = "blk." + std::to_string(l) + ".";
        const std::string h_pre = "model.layers." + std::to_string(l) + ".";

        auto load_req = [&](Device& dev, std::initializer_list<std::string> names,
                            bool force_f32, WeightBuf& dst) -> Status {
            const WeightTensor* wt = find_any(archive, names);
            if (!wt) {
                return Status::not_found("Missing tensor for layer " + std::to_string(l) +
                                         " (e.g. " + *names.begin() + ")");
            }
            auto up = upload_tensor(dev, *wt, force_f32);
            if (!up) return up.status();
            dst = std::move(*up);
            return Status::ok();
        };

        auto load_opt = [&](Device& dev, std::initializer_list<std::string> names,
                            bool force_f32, WeightBuf& dst) -> Status {
            const WeightTensor* wt = find_any(archive, names);
            if (!wt) return Status::ok();
            auto up = upload_tensor(dev, *wt, force_f32);
            if (!up) return up.status();
            dst = std::move(*up);
            return Status::ok();
        };

        if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, true, lw.attn_norm))) return st;
        if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"}, false, lw.wq))) return st;
        if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_k.weight", h_pre + "self_attn.k_proj.weight"}, false, lw.wk))) return st;
        if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"}, false, lw.wv))) return st;
        if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"}, false, lw.wo))) return st;

        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q.bias", h_pre + "self_attn.q_proj.bias"}, true, lw.bq))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_k.bias", h_pre + "self_attn.k_proj.bias"}, true, lw.bk))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_v.bias", h_pre + "self_attn.v_proj.bias"}, true, lw.bv))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q_norm.weight", h_pre + "self_attn.q_norm.weight"}, true, lw.q_norm))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_k_norm.weight", h_pre + "self_attn.k_norm.weight"}, true, lw.k_norm))) return st;

        if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"}, true, lw.ffn_norm))) return st;

        if (!cfg.is_moe()) {
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"}, false, lw.ffn_gate))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_up.weight", h_pre + "mlp.up_proj.weight"}, false, lw.ffn_up))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_down.weight", h_pre + "mlp.down_proj.weight"}, false, lw.ffn_down))) return st;
        } else {
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_gate_inp.weight", h_pre + "mlp.gate.weight"}, false, lw.moe_router))) return st;

            const WeightTensor* stacked_gate = archive.find_tensor(g_pre + "ffn_gate_exps.weight");
            const WeightTensor* stacked_up   = archive.find_tensor(g_pre + "ffn_up_exps.weight");
            const WeightTensor* stacked_down = archive.find_tensor(g_pre + "ffn_down_exps.weight");

            lw.experts.resize(cfg.num_experts);
            const uint32_t ff = cfg.moe_intermediate_size > 0 ? cfg.moe_intermediate_size : cfg.intermediate_size;
            for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                Device* edev = (e < lp.expert_devices.size() && lp.expert_devices[e])
                                   ? lp.expert_devices[e]
                                   : lw.ffn_dev;
                auto& ew = lw.experts[e];
                ew.device = edev;

                if (stacked_gate && stacked_up && stacked_down) {
                    const std::size_t gate_exp_bytes = static_cast<std::size_t>(ff) * dtype_nbytes(stacked_gate->dtype, cfg.hidden_size);
                    const std::size_t up_exp_bytes   = static_cast<std::size_t>(ff) * dtype_nbytes(stacked_up->dtype, cfg.hidden_size);
                    const std::size_t down_exp_bytes = static_cast<std::size_t>(cfg.hidden_size) * dtype_nbytes(stacked_down->dtype, ff);

                    auto g_or = upload_raw_slice(*edev, stacked_gate->dtype,
                        static_cast<const uint8_t*>(stacked_gate->data) + e * gate_exp_bytes, ff, cfg.hidden_size, false);
                    if (!g_or) return g_or.status();
                    auto u_or = upload_raw_slice(*edev, stacked_up->dtype,
                        static_cast<const uint8_t*>(stacked_up->data) + e * up_exp_bytes, ff, cfg.hidden_size, false);
                    if (!u_or) return u_or.status();
                    auto d_or = upload_raw_slice(*edev, stacked_down->dtype,
                        static_cast<const uint8_t*>(stacked_down->data) + e * down_exp_bytes, cfg.hidden_size, ff, false);
                    if (!d_or) return d_or.status();
                    ew.gate = std::move(*g_or);
                    ew.up   = std::move(*u_or);
                    ew.down = std::move(*d_or);
                } else {
                    const std::string es = std::to_string(e);
                    if (!(st = load_req(*edev, {g_pre + "ffn_gate." + es + ".weight",
                                                h_pre + "mlp.experts." + es + ".gate_proj.weight"}, false, ew.gate))) return st;
                    if (!(st = load_req(*edev, {g_pre + "ffn_up." + es + ".weight",
                                                h_pre + "mlp.experts." + es + ".up_proj.weight"}, false, ew.up))) return st;
                    if (!(st = load_req(*edev, {g_pre + "ffn_down." + es + ".weight",
                                                h_pre + "mlp.experts." + es + ".down_proj.weight"}, false, ew.down))) return st;
                }
            }
        }
    }

    return model;
}

void TransformerModel::reset_kv() noexcept {
    kv_cache_.reset();
    cached_prefix_tokens_.clear();
    stats_ = {};
}

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    if (tokens.empty()) {
        return Status::invalid_argument("forward() called with empty token span");
    }
    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const uint32_t Q_dim = cfg_.num_heads * cfg_.head_dim;
    const uint32_t KV_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const std::size_t h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    // 1. Token embedding on embed_device.
    Device* cur_dev = plan_.embed_device;
    auto ids_or = cur_dev->allocate(tokens.size() * sizeof(int32_t), MemDomain::DeviceLocal);
    if (!ids_or) return ids_or.status();
    Status st = cur_dev->copy_to_device(**ids_or, 0, tokens.data(), tokens.size() * sizeof(int32_t));
    if (!st) return st;

    auto h_or = cur_dev->allocate(h_bytes, MemDomain::DeviceLocal);
    if (!h_or) return h_or.status();
    BufferPtr h_buf = std::move(*h_or);

    st = cur_dev->op_embedding(cur_dev->default_stream(), *token_embd_.buf, **ids_or, *h_buf,
                               EmbeddingParams{
                                   .tokens = seq_q,
                                   .hidden_dim = H,
                                   .vocab_size = cfg_.vocab_size,
                                   .weight_dtype = token_embd_.dtype,
                               });
    if (!st) return st;

    // 2. Transformer layers across heterogeneous pipeline stages & MoE expert pools.
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];

        // Cross-device pipeline handoff if layer's attention device differs from current resident device.
        if (cur_dev != lw.attn_dev) {
            auto next_h = lw.attn_dev->allocate(h_bytes, MemDomain::DeviceLocal);
            if (!next_h) return next_h.status();
            st = transfer_buffer(*cur_dev, *h_buf, 0, *lw.attn_dev, **next_h, 0, h_bytes);
            if (!st) return st;
            h_buf = std::move(*next_h);
            cur_dev = lw.attn_dev;
        }

        Device& adev = *lw.attn_dev;
        Stream& as = adev.default_stream();

        auto norm_buf = *adev.allocate(h_bytes);
        auto q_buf = *adev.allocate(static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
        auto k_buf = *adev.allocate(static_cast<std::size_t>(seq_q) * KV_dim * sizeof(float));
        auto v_buf = *adev.allocate(static_cast<std::size_t>(seq_q) * KV_dim * sizeof(float));
        auto q_rope = *adev.allocate(static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
        auto k_rope = *adev.allocate(static_cast<std::size_t>(seq_q) * KV_dim * sizeof(float));
        auto attn_out = *adev.allocate(static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
        auto proj_out = *adev.allocate(h_bytes);

        if (!(st = adev.op_rmsnorm(as, *h_buf, *lw.attn_norm.buf, *norm_buf,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps}))) return st;

        if (!(st = adev.op_gemm(as, *norm_buf, *lw.wq.buf, *q_buf,
                                {.M = seq_q, .N = Q_dim, .K = H, .trans_b = true, .b_dtype = lw.wq.dtype}))) return st;
        if (!(st = adev.op_gemm(as, *norm_buf, *lw.wk.buf, *k_buf,
                                {.M = seq_q, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = lw.wk.dtype}))) return st;
        if (!(st = adev.op_gemm(as, *norm_buf, *lw.wv.buf, *v_buf,
                                {.M = seq_q, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = lw.wv.dtype}))) return st;

        if (lw.bq.buf) {
            if (!(st = adev.op_bias_add(as, *lw.bq.buf, *q_buf, {.rows = seq_q, .cols = Q_dim}))) return st;
        }
        if (lw.bk.buf) {
            if (!(st = adev.op_bias_add(as, *lw.bk.buf, *k_buf, {.rows = seq_q, .cols = KV_dim}))) return st;
        }
        if (lw.bv.buf) {
            if (!(st = adev.op_bias_add(as, *lw.bv.buf, *v_buf, {.rows = seq_q, .cols = KV_dim}))) return st;
        }

        // Optional Qwen3 per-head Q/K RMSNorm
        if (lw.q_norm.buf) {
            auto q_normed = *adev.allocate(q_buf->size_bytes());
            if (!(st = adev.op_rmsnorm(as, *q_buf, *lw.q_norm.buf, *q_normed,
                                       {.rows = seq_q * cfg_.num_heads, .cols = cfg_.head_dim, .eps = cfg_.rms_norm_eps}))) return st;
            q_buf = std::move(q_normed);
        }
        if (lw.k_norm.buf) {
            auto k_normed = *adev.allocate(k_buf->size_bytes());
            if (!(st = adev.op_rmsnorm(as, *k_buf, *lw.k_norm.buf, *k_normed,
                                       {.rows = seq_q * cfg_.num_kv_heads, .cols = cfg_.head_dim, .eps = cfg_.rms_norm_eps}))) return st;
            k_buf = std::move(k_normed);
        }

        if (!(st = adev.op_rope(as, *q_buf, *q_rope,
                                {.tokens = seq_q, .n_heads = cfg_.num_heads, .head_dim = cfg_.head_dim,
                                 .pos_offset = pos_offset, .theta = cfg_.rope_theta, .neox_style = cfg_.rope_neox}))) return st;
        if (!(st = adev.op_rope(as, *k_buf, *k_rope,
                                {.tokens = seq_q, .n_heads = cfg_.num_kv_heads, .head_dim = cfg_.head_dim,
                                 .pos_offset = pos_offset, .theta = cfg_.rope_theta, .neox_style = cfg_.rope_neox}))) return st;

        if (!(st = kv_cache_.append(l, pos_offset, seq_q, *k_rope, *v_buf))) return st;

        const uint32_t seq_kv = pos_offset + seq_q;
        if (!(st = adev.op_attention(as, *q_rope, kv_cache_.k_buffer(l), kv_cache_.v_buffer(l), *attn_out,
                                     {.seq_q = seq_q, .seq_kv = seq_kv,
                                      .n_heads = cfg_.num_heads, .n_kv_heads = cfg_.num_kv_heads,
                                      .head_dim = cfg_.head_dim, .pos_offset = pos_offset,
                                      .scale = 0.0f, .causal = true}))) return st;

        if (!(st = adev.op_gemm(as, *attn_out, *lw.wo.buf, *proj_out,
                                {.M = seq_q, .N = H, .K = Q_dim, .trans_b = true, .b_dtype = lw.wo.dtype}))) return st;

        // Residual add: h = h + proj_out
        auto h_after_attn = *adev.allocate(h_bytes);
        if (!(st = adev.op_add(as, *h_buf, *proj_out, *h_after_attn, {.count = seq_q * H}))) return st;
        h_buf = std::move(h_after_attn);

        // Move to ffn_dev if attention and FFN are split across devices.
        if (cur_dev != lw.ffn_dev) {
            auto next_h = lw.ffn_dev->allocate(h_bytes, MemDomain::DeviceLocal);
            if (!next_h) return next_h.status();
            st = transfer_buffer(*cur_dev, *h_buf, 0, *lw.ffn_dev, **next_h, 0, h_bytes);
            if (!st) return st;
            h_buf = std::move(*next_h);
            cur_dev = lw.ffn_dev;
        }

        Device& fdev = *lw.ffn_dev;
        Stream& fs = fdev.default_stream();
        auto ffn_norm_out = *fdev.allocate(h_bytes);
        if (!(st = fdev.op_rmsnorm(fs, *h_buf, *lw.ffn_norm.buf, *ffn_norm_out,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps}))) return st;

        if (!cfg_.is_moe()) {
            const uint32_t FF = cfg_.intermediate_size;
            const std::size_t ff_bytes = static_cast<std::size_t>(seq_q) * FF * sizeof(float);
            auto gate_buf = *fdev.allocate(ff_bytes);
            auto up_buf = *fdev.allocate(ff_bytes);
            auto act_buf = *fdev.allocate(ff_bytes);
            auto down_buf = *fdev.allocate(h_bytes);

            if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_gate.buf, *gate_buf,
                                    {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.ffn_gate.dtype}))) return st;
            if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_up.buf, *up_buf,
                                    {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.ffn_up.dtype}))) return st;
            if (!(st = fdev.op_silu_mul(fs, *gate_buf, *up_buf, *act_buf, {.count = seq_q * FF}))) return st;
            if (!(st = fdev.op_gemm(fs, *act_buf, *lw.ffn_down.buf, *down_buf,
                                    {.M = seq_q, .N = H, .K = FF, .trans_b = true, .b_dtype = lw.ffn_down.dtype}))) return st;

            auto h_next = *fdev.allocate(h_bytes);
            if (!(st = fdev.op_add(fs, *h_buf, *down_buf, *h_next, {.count = seq_q * H}))) return st;
            h_buf = std::move(h_next);
        } else {
            // Heterogeneous Per-Expert MoE Execution: each expert runs natively on its assigned device!
            const uint32_t E = cfg_.num_experts;
            const uint32_t K_top = cfg_.num_experts_per_tok;
            const uint32_t FF = cfg_.moe_intermediate_size > 0 ? cfg_.moe_intermediate_size : cfg_.intermediate_size;

            auto r_logits_buf = *fdev.allocate(static_cast<std::size_t>(seq_q) * E * sizeof(float));
            auto r_probs_buf  = *fdev.allocate(static_cast<std::size_t>(seq_q) * E * sizeof(float));
            if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.moe_router.buf, *r_logits_buf,
                                    {.M = seq_q, .N = E, .K = H, .trans_b = true, .b_dtype = lw.moe_router.dtype}))) return st;
            if (!(st = fdev.op_softmax(fs, *r_logits_buf, *r_probs_buf, {.rows = seq_q, .cols = E}))) return st;

            std::vector<float> router_probs(static_cast<std::size_t>(seq_q) * E);
            if (!(st = fdev.copy_from_device(router_probs.data(), *r_probs_buf, 0,
                                             router_probs.size() * sizeof(float)))) return st;

            std::vector<float> moe_accum_host(static_cast<std::size_t>(seq_q) * H, 0.0f);
            const std::size_t tok_h_bytes = static_cast<std::size_t>(H) * sizeof(float);
            const std::size_t tok_ff_bytes = static_cast<std::size_t>(FF) * sizeof(float);
            std::vector<float> exp_out_host(H);

            for (uint32_t t = 0; t < seq_q; ++t) {
                // Select top-K experts for token t.
                std::vector<std::pair<float, uint32_t>> scored;
                scored.reserve(E);
                for (uint32_t e = 0; e < E; ++e) {
                    scored.emplace_back(router_probs[t * E + e], e);
                }
                std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                                  [](const auto& a, const auto& b) {
                                      if (a.first != b.first) return a.first > b.first;
                                      return a.second < b.second;
                                  });

                float w_sum = 0.0f;
                for (uint32_t k = 0; k < K_top; ++k) w_sum += scored[k].first;
                const float w_norm = (cfg_.norm_topk_prob && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;

                for (uint32_t k = 0; k < K_top; ++k) {
                    const uint32_t eid = scored[k].second;
                    const float eweight = scored[k].first * w_norm;
                    const auto& ew = lw.experts[eid];
                    Device& edev = *ew.device;
                    Stream& es = edev.default_stream();
                    ++stats_.moe_expert_dispatches;

                    // Stage token activation onto the expert's resident device.
                    auto e_in = *edev.allocate(tok_h_bytes);
                    if (!(st = transfer_buffer(fdev, *ffn_norm_out, t * tok_h_bytes,
                                               edev, *e_in, 0, tok_h_bytes))) return st;

                    auto e_gate = *edev.allocate(tok_ff_bytes);
                    auto e_up   = *edev.allocate(tok_ff_bytes);
                    auto e_act  = *edev.allocate(tok_ff_bytes);
                    auto e_out  = *edev.allocate(tok_h_bytes);

                    if (!(st = edev.op_gemm(es, *e_in, *ew.gate.buf, *e_gate,
                                            {.M = 1, .N = FF, .K = H, .trans_b = true, .b_dtype = ew.gate.dtype}))) return st;
                    if (!(st = edev.op_gemm(es, *e_in, *ew.up.buf, *e_up,
                                            {.M = 1, .N = FF, .K = H, .trans_b = true, .b_dtype = ew.up.dtype}))) return st;
                    if (!(st = edev.op_silu_mul(es, *e_gate, *e_up, *e_act, {.count = FF}))) return st;
                    if (!(st = edev.op_gemm(es, *e_act, *ew.down.buf, *e_out,
                                            {.M = 1, .N = H, .K = FF, .trans_b = true, .b_dtype = ew.down.dtype}))) return st;

                    if (!(st = edev.copy_from_device(exp_out_host.data(), *e_out, 0, tok_h_bytes))) return st;
                    float* dst_tok = moe_accum_host.data() + static_cast<std::size_t>(t) * H;
                    for (uint32_t d = 0; d < H; ++d) {
                        dst_tok[d] += eweight * exp_out_host[d];
                    }
                }
            }

            auto moe_accum_dev = *fdev.allocate(h_bytes);
            if (!(st = fdev.copy_to_device(*moe_accum_dev, 0, moe_accum_host.data(), h_bytes))) return st;
            auto h_next = *fdev.allocate(h_bytes);
            if (!(st = fdev.op_add(fs, *h_buf, *moe_accum_dev, *h_next, {.count = seq_q * H}))) return st;
            h_buf = std::move(h_next);
        }
    }

    kv_cache_.advance(seq_q);
    return std::make_pair(cur_dev, std::move(h_buf));
}

StatusOr<std::vector<float>> TransformerModel::forward(std::span<const int32_t> tokens,
                                                       uint32_t pos_offset) {
    auto trunk_or = forward_trunk(tokens, pos_offset);
    if (!trunk_or) return trunk_or.status();
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;

    // 3. Final RMSNorm + LM Head on lm_head_device (only for the last token in the batch).
    Device& ldev = *plan_.lm_head_device;
    Stream& ls = ldev.default_stream();
    const std::size_t last_tok_bytes = static_cast<std::size_t>(H) * sizeof(float);
    const std::size_t last_tok_off = static_cast<std::size_t>(seq_q - 1) * last_tok_bytes;

    auto last_h = *ldev.allocate(last_tok_bytes);
    Status st = transfer_buffer(*cur_dev, *h_buf, last_tok_off, ldev, *last_h, 0, last_tok_bytes);
    if (!st) return st;

    auto final_norm = *ldev.allocate(last_tok_bytes);
    if (!(st = ldev.op_rmsnorm(ls, *last_h, *output_norm_.buf, *final_norm,
                               {.rows = 1, .cols = H, .eps = cfg_.rms_norm_eps}))) return st;

    auto logits_buf = *ldev.allocate(static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
    if (!(st = ldev.op_gemm(ls, *final_norm, *lm_head_.buf, *logits_buf,
                            {.M = 1, .N = cfg_.vocab_size, .K = H, .trans_b = true, .b_dtype = lm_head_.dtype}))) return st;

    std::vector<float> logits(cfg_.vocab_size);
    if (!(st = ldev.copy_from_device(logits.data(), *logits_buf, 0, logits.size() * sizeof(float)))) {
        return st;
    }
    return logits;
}

StatusOr<std::vector<float>> TransformerModel::forward_prefill_cached(
    std::span<const int32_t> prompt_tokens, uint32_t* out_reused_tokens) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("forward_prefill_cached() requires >= 1 token");
    }

    // Compute longest common prefix with resident KV cache (leave >= 1 token to emit logits).
    uint32_t lcp = 0;
    const std::size_t max_lcp = std::min(cached_prefix_tokens_.size(), prompt_tokens.size() - 1);
    while (lcp < max_lcp && cached_prefix_tokens_[lcp] == prompt_tokens[lcp]) {
        ++lcp;
    }

    kv_cache_.truncate(lcp);
    cached_prefix_tokens_.resize(lcp);

    if (lcp > 0) {
        ++stats_.prefix_cache_hits;
        stats_.prefix_cache_tokens_saved += lcp;
    }
    if (out_reused_tokens) *out_reused_tokens = lcp;

    auto suffix = prompt_tokens.subspan(lcp);
    auto logits_or = forward(suffix, lcp);
    if (!logits_or) return logits_or;

    cached_prefix_tokens_.insert(cached_prefix_tokens_.end(), suffix.begin(), suffix.end());
    return logits_or;
}

StatusOr<std::vector<float>> TransformerModel::forward_decode_step(int32_t token, uint32_t pos) {
    int32_t one[1] = {token};
    auto logits_or = forward(one, pos);
    if (!logits_or) return logits_or;
    if (cached_prefix_tokens_.size() == pos) {
        cached_prefix_tokens_.push_back(token);
    }
    return logits_or;
}

StatusOr<std::vector<float>> TransformerModel::embed(std::span<const int32_t> tokens) {
    if (tokens.empty()) {
        return Status::invalid_argument("embed() called with empty token span");
    }
    // Embeddings run an independent full-sequence pass without mutating conversation prefix state.
    kv_cache_.reset();
    cached_prefix_tokens_.clear();

    auto trunk_or = forward_trunk(tokens, 0);
    if (!trunk_or) return trunk_or.status();
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const std::size_t all_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Device& ldev = *plan_.lm_head_device;
    auto all_h = *ldev.allocate(all_bytes);
    Status st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, *all_h, 0, all_bytes);
    if (!st) return st;

    auto normed = *ldev.allocate(all_bytes);
    if (!(st = ldev.op_rmsnorm(ldev.default_stream(), *all_h, *output_norm_.buf, *normed,
                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps}))) return st;

    std::vector<float> host_h(static_cast<std::size_t>(seq_q) * H);
    if (!(st = ldev.copy_from_device(host_h.data(), *normed, 0, all_bytes))) return st;

    // Mean-pool across sequence length + L2-normalize.
    std::vector<float> emb(H, 0.0f);
    const float inv_seq = 1.0f / static_cast<float>(seq_q);
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* row = host_h.data() + static_cast<std::size_t>(t) * H;
        for (uint32_t d = 0; d < H; ++d) emb[d] += row[d] * inv_seq;
    }
    double norm_sq = 0.0;
    for (float v : emb) norm_sq += static_cast<double>(v) * v;
    const float inv_norm = norm_sq > 1e-12 ? static_cast<float>(1.0 / std::sqrt(norm_sq)) : 1.0f;
    for (float& v : emb) v *= inv_norm;

    kv_cache_.reset();
    return emb;
}

StatusOr<std::vector<int32_t>> TransformerModel::generate(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("generate() requires at least 1 prompt token");
    }

    reset_kv();
    Sampler sampler(sampler_cfg);
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_prefill;
    auto logits_or = forward(prompt_tokens, 0);
    if (!logits_or) return logits_or.status();
    stats_.prefill_ms = t_prefill.elapsed_ms();

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_decode;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        const int32_t next_tok = sampler.sample(*logits_or);
        generated.push_back(next_tok);
        ++stats_.generated_tokens;
        if (on_token) on_token(next_tok);
        if (next_tok == cfg_.eos_token_id || step + 1 == max_new_tokens) {
            break;
        }
        int32_t one[1] = {next_tok};
        logits_or = forward(one, pos);
        if (!logits_or) return logits_or.status();
        ++pos;
    }
    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}

} // namespace si
