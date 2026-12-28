#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "model/model_config.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"

namespace si {

inline const WeightTensor* arch_find_tensor(const ModelArchive& archive,
                                            std::initializer_list<std::string> names) noexcept {
    for (const auto& n : names) {
        if (const WeightTensor* w = archive.find_tensor(n)) return w;
    }
    return nullptr;
}

inline std::size_t arch_tensor_numel(const WeightTensor& wt) noexcept {
    if (wt.shape.empty()) return 0u;
    std::size_t n = 1u;
    for (int64_t d : wt.shape) n *= static_cast<std::size_t>(std::max<int64_t>(0, d));
    return n;
}

inline Status arch_decode_tensor_f32(const WeightTensor& wt, std::vector<float>& out) {
    if (!wt.data) return Status::invalid_argument("Null weight tensor data: " + wt.name);
    const std::size_t total = arch_tensor_numel(wt);
    out.resize(total);
    if (total == 0u) return Status::ok();
    if (wt.dtype == DType::F32) {
        std::memcpy(out.data(), wt.data, total * sizeof(float));
    } else if (wt.shape.size() >= 2u) {
        const uint64_t cols = static_cast<uint64_t>(wt.shape.back());
        const uint64_t rows = (cols > 0u) ? (total / cols) : 0u;
        const std::size_t rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(cols));
        const auto* base = static_cast<const uint8_t*>(wt.data);
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(wt.dtype, base + r * rb, out.data() + r * cols, static_cast<uint32_t>(cols))) {
                return Status::invalid_argument("Unsupported F32 decode dtype for " + wt.name);
            }
        }
    } else if (!dequantize_row(wt.dtype, wt.data, out.data(), static_cast<uint32_t>(total))) {
        return Status::invalid_argument("Unsupported F32 decode dtype for " + wt.name);
    }
    if (wt.tensor_scale != 1.0f && wt.tensor_scale != 0.0f) {
        for (float& v : out) v *= wt.tensor_scale;
    }
    return Status::ok();
}

inline Status arch_upload_f32_vec(Device& dev, const std::vector<float>& vec, BufferPtr& out_buf) {
    const std::size_t bytes = vec.size() * sizeof(float);
    auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    if (bytes > 0u) {
        Status st = dev.copy_to_device(**b_or, 0, vec.data(), bytes);
        if (!st) return st;
    }
    out_buf = std::move(*b_or);
    return Status::ok();
}

inline StatusOr<WeightBuf> arch_upload_f32_vec_wb(Device& dev, const std::vector<float>& vec) {
    BufferPtr buf;
    if (Status st = arch_upload_f32_vec(dev, vec, buf); !st) return st;
    WeightBuf wb;
    wb.device = &dev;
    wb.buf = std::move(buf);
    wb.dtype = DType::F32;
    wb.tensor_scale = 1.0f;
    return wb;
}

inline Status arch_upload_matrix(Device& dev, const WeightTensor& wt,
                                 BufferPtr& out_buf, DType& out_dt, float& out_scale) {
    if (!wt.data) return Status::invalid_argument("Null matrix weight: " + wt.name);
    out_dt = wt.dtype;
    out_scale = (wt.tensor_scale != 0.0f) ? wt.tensor_scale : 1.0f;
    if (wt.shape.size() >= 2u) {
        const uint32_t rows = static_cast<uint32_t>(wt.shape[0]);
        const uint32_t cols = static_cast<uint32_t>(wt.shape[1]);
        auto opt = dev.upload_quantized_weight(wt.dtype, wt.data, rows, cols, MemDomain::DeviceLocal);
        if (opt.is_ok()) {
            out_buf = std::move(*opt);
            return Status::ok();
        }
    }
    auto b_or = dev.allocate(wt.nbytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    if (wt.nbytes > 0u) {
        Status st = dev.copy_to_device(**b_or, 0, wt.data, wt.nbytes);
        if (!st) return st;
    }
    out_buf = std::move(*b_or);
    return Status::ok();
}

inline StatusOr<WeightBuf> arch_upload_matrix_wb(Device& dev, const WeightTensor& wt) {
    WeightBuf wb;
    wb.device = &dev;
    if (Status st = arch_upload_matrix(dev, wt, wb.buf, wb.dtype, wb.tensor_scale); !st) return st;
    return wb;
}

inline float arch_sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float arch_silu_f32(float x) noexcept {
    return x * arch_sigmoid_f32(x);
}

inline void arch_rmsnorm_f32_rows(const float* in, const float* w, float* out,
                                  uint32_t rows, uint32_t cols, float eps) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = in + static_cast<std::size_t>(r) * cols;
        float* y = out + static_cast<std::size_t>(r) * cols;
        double sum_sq = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            const double v = static_cast<double>(x[c]);
            sum_sq += v * v;
        }
        const float inv = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(cols) + static_cast<double>(eps)));
        if (w) {
            for (uint32_t c = 0; c < cols; ++c) y[c] = x[c] * inv * w[c];
        } else {
            for (uint32_t c = 0; c < cols; ++c) y[c] = x[c] * inv;
        }
    }
}


inline bool arch_load_host_f32(const ModelArchive& archive,
                               std::initializer_list<std::string> names,
                               std::vector<float>& dst) {
    const WeightTensor* wt = arch_find_tensor(archive, names);
    if (!wt) return false;
    return arch_decode_tensor_f32(*wt, dst).is_ok();
}

inline void arch_layernorm_f32_rows(const float* in, const float* w, const float* b, float* out,
                                    uint32_t rows, uint32_t cols, float eps) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = in + static_cast<std::size_t>(r) * cols;
        float* y = out + static_cast<std::size_t>(r) * cols;
        double mean = 0.0;
        for (uint32_t c = 0; c < cols; ++c) mean += static_cast<double>(x[c]);
        mean /= static_cast<double>(cols);
        double var = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            const double d = static_cast<double>(x[c]) - mean;
            var += d * d;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(cols) + static_cast<double>(eps)));
        const float mf = static_cast<float>(mean);
        for (uint32_t c = 0; c < cols; ++c) {
            float v = (x[c] - mf) * inv;
            if (w) v *= w[c];
            if (b) v += b[c];
            y[c] = v;
        }
    }
}

// Exact DeepSeek-V2/V3/R1/V3.1/V3.2 YaRN rotary position embedding (supports NeoX & interleaved layouts).
inline void arch_apply_rope_yarn_f32(float* x, uint32_t tokens, uint32_t n_heads,
                                     uint32_t head_dim, uint32_t rope_dim, uint32_t pos_offset,
                                     float theta, bool neox_style, float factor,
                                     uint32_t orig_max_pos, float beta_fast, float beta_slow,
                                     float mscale = 1.0f, float mscale_all_dim = 0.0f) {
    const uint32_t rdim = (rope_dim > 0u && rope_dim <= head_dim) ? (rope_dim & ~1u) : (head_dim & ~1u);
    const uint32_t half = rdim >> 1u;
    if (half == 0u || tokens == 0u || n_heads == 0u || theta <= 0.0f) return;

    const bool use_yarn = (factor > 1.0f && orig_max_pos > 0u);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    double low = 0.0, high = static_cast<double>(half - 1u);
    float mscale_eff = 1.0f;
    if (use_yarn) {
        auto find_corr = [&](double num_rot) -> double {
            return (static_cast<double>(rdim) * std::log(static_cast<double>(orig_max_pos) / (num_rot * kTwoPi))) /
                   (2.0 * std::log(static_cast<double>(theta)));
        };
        low = std::max(0.0, std::floor(find_corr(static_cast<double>(beta_fast))));
        high = std::min(static_cast<double>(half - 1u), std::ceil(find_corr(static_cast<double>(beta_slow))));
        if (low == high) high += 0.001;
        auto ym = [&](float ms) -> float {
            return (factor <= 1.0f || ms <= 0.0f) ? 1.0f : (0.1f * ms * std::log(factor) + 1.0f);
        };
        if (mscale_all_dim > 0.0f) {
            mscale_eff = ym(mscale) / ym(mscale_all_dim);
        } else if (mscale > 0.0f) {
            mscale_eff = ym(mscale);
        }
    }

    std::vector<double> inv_freq(half);
    for (uint32_t i = 0; i < half; ++i) {
        const double f_extrap = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2u * i) / static_cast<double>(rdim));
        if (!use_yarn) {
            inv_freq[i] = f_extrap;
        } else {
            const double f_interp = f_extrap / static_cast<double>(factor);
            const double ramp = std::clamp((static_cast<double>(i) - low) / (high - low), 0.0, 1.0);
            const double mask = 1.0 - ramp;  // 1 => extrapolate (high freq), 0 => interpolate (low freq)
            inv_freq[i] = f_interp * (1.0 - mask) + f_extrap * mask;
        }
    }

    for (uint32_t t = 0; t < tokens; ++t) {
        const double pos = static_cast<double>(pos_offset + t);
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* v = x + (static_cast<std::size_t>(t) * n_heads + h) * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const double ang = pos * inv_freq[i];
                const float cs = static_cast<float>(std::cos(ang)) * mscale_eff;
                const float sn = static_cast<float>(std::sin(ang)) * mscale_eff;
                const uint32_t i0 = neox_style ? i : (2u * i);
                const uint32_t i1 = neox_style ? (i + half) : (2u * i + 1u);
                const float x0 = v[i0], x1 = v[i1];
                v[i0] = x0 * cs - x1 * sn;
                v[i1] = x0 * sn + x1 * cs;
            }
        }
    }
}

// Unified exact MoE top-K router shared across TransformerModel & TP=2:
// Supports softmax/sigmoid gating, e_score_correction_bias (score or logit space),
// DeepSeek-V2/V3/R1/V3.1/V3.2/GLM-4.5/5 Noaux-TC grouped top-K (moe_n_group / moe_topk_group),
// optional renorm, expert_weights_scale (routed_scaling_factor), and optional per_expert_scale.
inline void arch_select_moe_topk(const float* router_logits, uint32_t seq_q, uint32_t E, uint32_t K_top,
                                 const ModelConfig& cfg, const float* bias_p,
                                 const float* per_expert_scale, uint32_t per_expert_scale_len,
                                 uint32_t* out_ids, float* out_w) {
    if (seq_q == 0u || E == 0u || K_top == 0u) return;
    const uint32_t k_eff = std::min(K_top, E);
    const bool use_groups = (cfg.moe_n_group > 1u && cfg.moe_topk_group > 0u &&
                             cfg.moe_topk_group < cfg.moe_n_group && (E % cfg.moe_n_group) == 0u);
    const uint32_t n_grp = use_groups ? cfg.moe_n_group : 1u;
    const uint32_t topk_grp = use_groups ? cfg.moe_topk_group : 1u;
    const uint32_t grp_sz = E / n_grp;

    std::vector<float> probs(E);
    std::vector<float> choice(E);
    std::vector<std::pair<float, uint32_t>> scored;
    scored.reserve(E);
    std::vector<std::pair<float, uint32_t>> gscores;
    std::vector<uint8_t> grp_ok;
    if (use_groups) {
        gscores.resize(n_grp);
        grp_ok.resize(n_grp);
    }

    auto cmp_desc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) noexcept {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* rl = router_logits + static_cast<std::size_t>(t) * E;
        if (cfg.expert_gating_sigmoid) {
            for (uint32_t e = 0; e < E; ++e) {
                const float pr = arch_sigmoid_f32(rl[e]);
                probs[e] = pr;
                choice[e] = (cfg.router_bias_on_logits ? rl[e] : pr) + (bias_p ? bias_p[e] : 0.0f);
            }
        } else {
            float max_l = rl[0];
            for (uint32_t e = 1; e < E; ++e) max_l = std::max(max_l, rl[e]);
            double esum = 0.0;
            for (uint32_t e = 0; e < E; ++e) {
                const float ex = std::exp(rl[e] - max_l);
                probs[e] = ex;
                esum += static_cast<double>(ex);
            }
            const float inv = 1.0f / static_cast<float>(std::max(esum, 1e-12));
            for (uint32_t e = 0; e < E; ++e) {
                probs[e] *= inv;
                choice[e] = probs[e] + (bias_p ? bias_p[e] : 0.0f);
            }
        }

        scored.clear();
        if (use_groups) {
            // DeepSeek-V3/R1/V3.1/V3.2 Noaux-TC (with bias): top-2 sum per group;
            // DeepSeek-V2 group_limited_greedy (no bias): max per group.
            const bool top2_sum = (bias_p != nullptr && grp_sz >= 2u);
            for (uint32_t g = 0; g < n_grp; ++g) {
                const uint32_t eb = g * grp_sz;
                float m1 = -3.402823466e+38f;
                float m2 = -3.402823466e+38f;
                for (uint32_t j = 0; j < grp_sz; ++j) {
                    const float c = choice[eb + j];
                    if (c > m1) { m2 = m1; m1 = c; }
                    else if (c > m2) { m2 = c; }
                }
                gscores[g] = {top2_sum ? (m1 + m2) : m1, g};
            }
            std::partial_sort(gscores.begin(), gscores.begin() + topk_grp, gscores.end(), cmp_desc);
            std::fill(grp_ok.begin(), grp_ok.end(), 0u);
            for (uint32_t gi = 0; gi < topk_grp; ++gi) grp_ok[gscores[gi].second] = 1u;
            for (uint32_t g = 0; g < n_grp; ++g) {
                if (!grp_ok[g]) continue;
                const uint32_t eb = g * grp_sz;
                for (uint32_t j = 0; j < grp_sz; ++j) {
                    scored.emplace_back(choice[eb + j], eb + j);
                }
            }
        } else {
            for (uint32_t e = 0; e < E; ++e) scored.emplace_back(choice[e], e);
        }

        const uint32_t cand = static_cast<uint32_t>(scored.size());
        const uint32_t take = std::min(k_eff, cand);
        std::partial_sort(scored.begin(), scored.begin() + take, scored.end(), cmp_desc);

        float w_sum = 0.0f;
        for (uint32_t k = 0; k < take; ++k) {
            const uint32_t eid = scored[k].second;
            out_ids[static_cast<std::size_t>(t) * K_top + k] = eid;
            const float pr = probs[eid];
            out_w[static_cast<std::size_t>(t) * K_top + k] = pr;
            w_sum += pr;
        }
        const float denom = cfg.norm_topk_prob
            ? (cfg.expert_gating_sigmoid ? (w_sum + 1e-20f) : (w_sum > 0.0f ? w_sum : 1.0f))
            : 1.0f;
        const float mult = cfg.expert_weights_scale / denom;
        for (uint32_t k = 0; k < take; ++k) {
            const uint32_t eid = out_ids[static_cast<std::size_t>(t) * K_top + k];
            const float pes = (per_expert_scale && eid < per_expert_scale_len) ? per_expert_scale[eid] : 1.0f;
            out_w[static_cast<std::size_t>(t) * K_top + k] *= mult * pes;
        }
    }
}

} // namespace si
