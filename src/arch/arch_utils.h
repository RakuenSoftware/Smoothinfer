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

inline float arch_gelu_f32(float x, bool exact_erf) noexcept {
    if (exact_erf) {
        return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
    }
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline void arch_gelu_f32_inplace(float* x, std::size_t n, bool exact_erf) noexcept {
    for (std::size_t i = 0; i < n; ++i) x[i] = arch_gelu_f32(x[i], exact_erf);
}

inline void arch_l2_normalize(std::vector<float>& v) noexcept {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * x;
    if (sq > 1e-24) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (float& x : v) x *= inv;
    }
}

inline float arch_cosine_similarity(const float* a, const float* b, std::size_t n) noexcept {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    const double denom = std::sqrt(na * nb);
    return (denom > 1e-24) ? static_cast<float>(dot / denom) : 0.0f;
}

inline void arch_linear_vec_f32(const float* x, const float* w, const float* b,
                                float* out, uint32_t out_dim, uint32_t in_dim) noexcept {
    for (uint32_t r = 0u; r < out_dim; ++r) {
        const float* wr = w + static_cast<std::size_t>(r) * in_dim;
        double acc = b ? static_cast<double>(b[r]) : 0.0;
        for (uint32_t c = 0u; c < in_dim; ++c) {
            acc += static_cast<double>(wr[c]) * x[c];
        }
        out[r] = static_cast<float>(acc);
    }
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

    const auto gfunc = cfg.effective_moe_gating();
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* rl = router_logits + static_cast<std::size_t>(t) * E;
        if (gfunc == ModelConfig::MoEGatingFunc::SqrtSoftplus) {
            // DeepSeek-V4.1 sqrt(softplus(x)) gating + optional e_score_correction_bias
            for (uint32_t e = 0; e < E; ++e) {
                const float x = rl[e];
                const float sp = (x > 20.0f) ? x : (x > 0.0f ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x)));
                const float pr = std::sqrt(std::max(sp, 0.0f));
                probs[e] = pr;
                choice[e] = (cfg.router_bias_on_logits ? rl[e] : pr) + (bias_p ? bias_p[e] : 0.0f);
            }
        } else if (gfunc == ModelConfig::MoEGatingFunc::Sigmoid) {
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


// MiniMax-M3 / MiniMax-M4 SwiGLU-OAI activation:
//   g = min(gate, limit), u = clamp(up, -limit, limit)
//   out = (u + 1) * g * sigmoid(alpha * g)
inline void arch_swigluoai_mul_f32(const float* gate, const float* up, float* out,
                                   std::size_t n, float alpha = 1.702f, float limit = 7.0f) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        const float g = (limit > 0.0f) ? std::min(gate[i], limit) : gate[i];
        const float u = (limit > 0.0f) ? std::clamp(up[i], -limit, limit) : up[i];
        out[i] = (u + 1.0f) * g * arch_sigmoid_f32(alpha * g);
    }
}

// Sinkhorn-Knopp projection of a positive n x n matrix onto the Birkhoff polytope (doubly stochastic).
inline void arch_sinkhorn_knopp_inplace(float* mat, uint32_t n, uint32_t iters = 20u) noexcept {
    if (n == 0u) return;
    double max_v = static_cast<double>(mat[0]);
    for (uint32_t i = 1; i < n * n; ++i) max_v = std::max(max_v, static_cast<double>(mat[i]));
    for (uint32_t i = 0; i < n * n; ++i) {
        mat[i] = static_cast<float>(std::exp(static_cast<double>(mat[i]) - max_v));
    }
    for (uint32_t it = 0; it < iters; ++it) {
        for (uint32_t r = 0; r < n; ++r) {
            float rs = 0.0f;
            for (uint32_t c = 0; c < n; ++c) rs += mat[r * n + c];
            const float inv = (rs > 1e-12f) ? (1.0f / rs) : 0.0f;
            for (uint32_t c = 0; c < n; ++c) mat[r * n + c] *= inv;
        }
        for (uint32_t c = 0; c < n; ++c) {
            float cs = 0.0f;
            for (uint32_t r = 0; r < n; ++r) cs += mat[r * n + c];
            const float inv = (cs > 1e-12f) ? (1.0f / cs) : 0.0f;
            for (uint32_t r = 0; r < n; ++r) mat[r * n + c] *= inv;
        }
    }
}

// DeepSeek-V4.1 / GLM-5.3 Single-Pass mHC (Manifold-Constrained Hyper-Connections):
// Computes per-token dynamic gates H_pre[M, n], H_post[M, n], H_res[M, n, n] from RMSNorm(X_flat[M, n*H]),
// and produces collapsed pre-branch input x_in[M, H] = sum_i H_pre[t, i] * X[t, i, :].
inline void arch_mhc_pre_f32(const float* x_streams, uint32_t seq_q, uint32_t n_streams, uint32_t H,
                             const float* rms_w, float eps,
                             const float* phi_pre, const float* phi_post, const float* phi_res,
                             float alpha_pre, float alpha_post, float alpha_res,
                             const float* b_pre, const float* b_post, const float* b_res,
                             float* out_x_in, float* out_h_post, float* out_h_res,
                             uint32_t sinkhorn_iters = 20u) {
    const uint32_t S = n_streams * H;
    std::vector<float> x_norm(S);
    std::vector<float> h_pre(n_streams);
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* xt = x_streams + static_cast<std::size_t>(t) * S;
        // RMSNorm over flattened n*H vector
        float ss = 0.0f;
        for (uint32_t i = 0; i < S; ++i) ss += xt[i] * xt[i];
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(S) + eps);
        for (uint32_t i = 0; i < S; ++i) {
            x_norm[i] = xt[i] * inv_rms * (rms_w ? rms_w[i] : 1.0f);
        }
        // H_pre = sigmoid(alpha_pre * (x_norm @ phi_pre^T) + b_pre)
        for (uint32_t i = 0; i < n_streams; ++i) {
            float dot = 0.0f;
            if (phi_pre) {
                const float* row = phi_pre + static_cast<std::size_t>(i) * S;
                for (uint32_t j = 0; j < S; ++j) dot += x_norm[j] * row[j];
            }
            const float raw = alpha_pre * dot + (b_pre ? b_pre[i] : 0.0f);
            h_pre[i] = arch_sigmoid_f32(raw);
        }
        // H_post = 2 * sigmoid(alpha_post * (x_norm @ phi_post^T) + b_post)
        float* hp_t = out_h_post + static_cast<std::size_t>(t) * n_streams;
        for (uint32_t i = 0; i < n_streams; ++i) {
            float dot = 0.0f;
            if (phi_post) {
                const float* row = phi_post + static_cast<std::size_t>(i) * S;
                for (uint32_t j = 0; j < S; ++j) dot += x_norm[j] * row[j];
            }
            const float raw = alpha_post * dot + (b_post ? b_post[i] : 0.0f);
            hp_t[i] = 2.0f * arch_sigmoid_f32(raw);
        }
        // H_res = SinkhornKnopp(exp(alpha_res * (x_norm @ phi_res^T) + b_res))
        float* hr_t = out_h_res + static_cast<std::size_t>(t) * n_streams * n_streams;
        for (uint32_t i = 0; i < n_streams * n_streams; ++i) {
            float dot = 0.0f;
            if (phi_res) {
                const float* row = phi_res + static_cast<std::size_t>(i) * S;
                for (uint32_t j = 0; j < S; ++j) dot += x_norm[j] * row[j];
            }
            hr_t[i] = alpha_res * dot + (b_res ? b_res[i] : 0.0f);
        }
        arch_sinkhorn_knopp_inplace(hr_t, n_streams, sinkhorn_iters);

        // Collapse streams into single H-dim sublayer input: x_in = sum_i H_pre[i] * X[i]
        float* dst = out_x_in + static_cast<std::size_t>(t) * H;
        std::memset(dst, 0, static_cast<std::size_t>(H) * sizeof(float));
        for (uint32_t i = 0; i < n_streams; ++i) {
            const float w = h_pre[i];
            const float* si = xt + static_cast<std::size_t>(i) * H;
            for (uint32_t d = 0; d < H; ++d) dst[d] += w * si[d];
        }
    }
}

// Single-Pass mHC post-branch update: X'[t, i, d] = sum_j H_res[t, i, j] * X[t, j, d] + H_post[t, i] * y[t, d]
inline void arch_mhc_post_res_f32(float* x_streams, const float* branch_y,
                                  const float* h_post, const float* h_res,
                                  uint32_t seq_q, uint32_t n_streams, uint32_t H) {
    const uint32_t S = n_streams * H;
    std::vector<float> tmp(S);
    for (uint32_t t = 0; t < seq_q; ++t) {
        float* xt = x_streams + static_cast<std::size_t>(t) * S;
        const float* yt = branch_y + static_cast<std::size_t>(t) * H;
        const float* hp = h_post + static_cast<std::size_t>(t) * n_streams;
        const float* hr = h_res + static_cast<std::size_t>(t) * n_streams * n_streams;
        for (uint32_t i = 0; i < n_streams; ++i) {
            float* dst = tmp.data() + static_cast<std::size_t>(i) * H;
            const float wp = hp[i];
            for (uint32_t d = 0; d < H; ++d) dst[d] = wp * yt[d];
            for (uint32_t j = 0; j < n_streams; ++j) {
                const float wr = hr[i * n_streams + j];
                const float* sj = xt + static_cast<std::size_t>(j) * H;
                for (uint32_t d = 0; d < H; ++d) dst[d] += wr * sj[d];
            }
        }
        std::memcpy(xt, tmp.data(), static_cast<std::size_t>(S) * sizeof(float));
    }
}

// Kimi-K3 Block Attention Residuals (AttnRes):
// Aggregates historical block summaries V = [v_0, ..., v_{n-1}] via depth softmax over RMSNorm(v_i):
//   k_i = RMSNorm(v_i, norm_w, eps), score_i = dot(query, k_i) / sqrt(H)
//   alpha = softmax(score), out = sum_i alpha_i * v_i
inline void arch_block_attn_res_mix_f32(const float* const* states, uint32_t n_states,
                                        const float* query, const float* norm_w,
                                        float* out, uint32_t seq_q, uint32_t H, float eps) {
    if (n_states == 0u || seq_q == 0u || H == 0u) return;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    std::vector<float> scores(n_states);
    for (uint32_t t = 0; t < seq_q; ++t) {
        float mx = -3.402823466e+38f;
        for (uint32_t i = 0; i < n_states; ++i) {
            const float* srow = states[i] + static_cast<std::size_t>(t) * H;
            float ss = 0.0f;
            for (uint32_t d = 0; d < H; ++d) ss += srow[d] * srow[d];
            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
            float dot = 0.0f;
            for (uint32_t d = 0; d < H; ++d) {
                const float kn = srow[d] * inv_rms * (norm_w ? norm_w[d] : 1.0f);
                dot += query[d] * kn;
            }
            const float sc = dot * inv_sqrt_h;
            scores[i] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (uint32_t i = 0; i < n_states; ++i) {
            scores[i] = std::exp(scores[i] - mx);
            sum += scores[i];
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        float* dst = out + static_cast<std::size_t>(t) * H;
        std::memset(dst, 0, static_cast<std::size_t>(H) * sizeof(float));
        for (uint32_t i = 0; i < n_states; ++i) {
            const float w = scores[i] * inv_sum;
            const float* srow = states[i] + static_cast<std::size_t>(t) * H;
            for (uint32_t d = 0; d < H; ++d) dst[d] += w * srow[d];
        }
    }
}

// DeepSeek-V3.2 / DeepSeek-V4.1 CSA2 / GLM-5.3 / GLM-5.4 Lightning Indexer token selection:
// Scores causal positions [0, q_pos] via sum_ih w[ih] * ReLU(q_idx[ih] . k_idx[p]),
// with optional hierarchical block pre-filter (candidate_block_size / candidate_topk_blocks)
// and optional mandatory local sliding window union (local_window, e.g. DeepSeek-V4.1 window_size=128).
inline void arch_dsa_select_tokens_f32(const float* q_t, const float* w_t, const float* k_cache,
                                       uint32_t q_pos, uint32_t inh, uint32_t ihd, uint32_t top_k,
                                       uint32_t local_window, uint32_t cand_blk_sz, uint32_t cand_topk_blks,
                                       std::vector<uint32_t>& out_sel) {
    out_sel.clear();
    const uint32_t n_cand = q_pos + 1u;
    if (n_cand == 0u) return;
    const uint32_t win_start = (local_window > 0u && n_cand > local_window) ? (n_cand - local_window) : n_cand;
    const uint32_t sparse_end = (local_window > 0u) ? win_start : n_cand;

    if (sparse_end <= top_k) {
        out_sel.resize(n_cand);
        for (uint32_t p = 0; p < n_cand; ++p) out_sel[p] = p;
        return;
    }

    auto score_pos = [&](uint32_t p) -> float {
        const float* k_p = k_cache + static_cast<std::size_t>(p) * ihd;
        float sc_sum = 0.0f;
        for (uint32_t ih = 0; ih < inh; ++ih) {
            const float* qh = q_t + static_cast<std::size_t>(ih) * ihd;
            float dp = 0.0f;
            for (uint32_t d = 0; d < ihd; ++d) dp += qh[d] * k_p[d];
            if (dp > 0.0f) sc_sum += w_t[ih] * dp;
        }
        return sc_sum;
    };

    auto cmp_desc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) noexcept {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    std::vector<std::pair<float, uint32_t>> iscores;
    if (cand_blk_sz > 1u && cand_topk_blks > 0u && sparse_end > cand_blk_sz * cand_topk_blks) {
        // Two-stage hierarchical block pre-filter (DeepSeek-V4.1 CSA2): max score per block -> top blocks -> token top-K
        const uint32_t n_blks = (sparse_end + cand_blk_sz - 1u) / cand_blk_sz;
        std::vector<std::pair<float, uint32_t>> bscores(n_blks);
        for (uint32_t b = 0; b < n_blks; ++b) {
            const uint32_t p0 = b * cand_blk_sz;
            const uint32_t p1 = std::min(sparse_end, p0 + cand_blk_sz);
            float bmax = -3.402823466e+38f;
            for (uint32_t p = p0; p < p1; ++p) bmax = std::max(bmax, score_pos(p));
            bscores[b] = {bmax, b};
        }
        const uint32_t take_b = std::min(cand_topk_blks, n_blks);
        std::partial_sort(bscores.begin(), bscores.begin() + take_b, bscores.end(), cmp_desc);
        iscores.reserve(static_cast<std::size_t>(take_b) * cand_blk_sz);
        for (uint32_t bi = 0; bi < take_b; ++bi) {
            const uint32_t p0 = bscores[bi].second * cand_blk_sz;
            const uint32_t p1 = std::min(sparse_end, p0 + cand_blk_sz);
            for (uint32_t p = p0; p < p1; ++p) iscores.emplace_back(score_pos(p), p);
        }
    } else {
        iscores.resize(sparse_end);
        for (uint32_t p = 0; p < sparse_end; ++p) iscores[p] = {score_pos(p), p};
    }

    const uint32_t take = std::min<uint32_t>(top_k, static_cast<uint32_t>(iscores.size()));
    std::partial_sort(iscores.begin(), iscores.begin() + take, iscores.end(), cmp_desc);
    out_sel.reserve(take + (n_cand - sparse_end));
    for (uint32_t i = 0; i < take; ++i) out_sel.push_back(iscores[i].second);
    // Union mandatory local sliding window [sparse_end, n_cand)
    for (uint32_t p = sparse_end; p < n_cand; ++p) out_sel.push_back(p);
    std::sort(out_sel.begin(), out_sel.end());
}

// MiniMax-M3 / MiniMax-M4 (MSA / MSA2) block-sparse indexer:
// Max-pools scaled dot-products over blocks of size block_size across index heads,
// selects topk_blocks union init_blocks union local_blocks, returning sorted unique token indices.
inline void arch_msa_select_blocks_f32(const float* q_t, const float* k_cache,
                                       uint32_t q_pos, uint32_t inh, uint32_t ihd,
                                       uint32_t block_size, uint32_t topk_blocks,
                                       uint32_t init_blocks, uint32_t local_blocks,
                                       std::vector<uint32_t>& out_sel) {
    out_sel.clear();
    const uint32_t n_cand = q_pos + 1u;
    if (n_cand == 0u || block_size == 0u) return;
    const uint32_t n_blks = (n_cand + block_size - 1u) / block_size;
    if (n_blks <= topk_blocks + init_blocks + local_blocks) {
        out_sel.resize(n_cand);
        for (uint32_t p = 0; p < n_cand; ++p) out_sel[p] = p;
        return;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(ihd));
    const uint32_t first_loc = (n_blks > local_blocks) ? (n_blks - local_blocks) : 0u;
    std::vector<uint8_t> keep(n_blks, 0u);
    for (uint32_t b = 0; b < std::min(init_blocks, n_blks); ++b) keep[b] = 1u;
    for (uint32_t b = first_loc; b < n_blks; ++b) keep[b] = 1u;

    std::vector<std::pair<float, uint32_t>> bscores;
    bscores.reserve(n_blks);
    for (uint32_t b = 0; b < n_blks; ++b) {
        if (keep[b]) continue;
        const uint32_t p0 = b * block_size;
        const uint32_t p1 = std::min(n_cand, p0 + block_size);
        float bmax = -3.402823466e+38f;
        for (uint32_t p = p0; p < p1; ++p) {
            const float* kp_base = k_cache + static_cast<std::size_t>(p) * inh * ihd;
            float head_sum = 0.0f;
            for (uint32_t ih = 0; ih < inh; ++ih) {
                const float* qh = q_t + static_cast<std::size_t>(ih) * ihd;
                const float* kh = kp_base + static_cast<std::size_t>(ih) * ihd;
                float dp = 0.0f;
                for (uint32_t d = 0; d < ihd; ++d) dp += qh[d] * kh[d];
                head_sum += dp * scale;
            }
            if (head_sum > bmax) bmax = head_sum;
        }
        bscores.emplace_back(bmax, b);
    }
    const uint32_t take = std::min<uint32_t>(topk_blocks, static_cast<uint32_t>(bscores.size()));
    std::partial_sort(bscores.begin(), bscores.begin() + take, bscores.end(),
                      [](const auto& a, const auto& b) noexcept {
                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });
    for (uint32_t i = 0; i < take; ++i) keep[bscores[i].second] = 1u;
    for (uint32_t b = 0; b < n_blks; ++b) {
        if (!keep[b]) continue;
        const uint32_t p0 = b * block_size;
        const uint32_t p1 = std::min(n_cand, p0 + block_size);
        for (uint32_t p = p0; p < p1; ++p) out_sel.push_back(p);
    }
}

// Zero-copy host-pointer view over a slice of a Unified-G1 mapped GPU buffer so a coherent CPU
// device can execute concurrently on the exact same DDR5 pages with zero extra RAM or memcpy.
class HostViewBuffer final : public Buffer {
public:
    HostViewBuffer(Device& dev, void* ptr, std::size_t bytes)
        : dev_(dev), ptr_(ptr), bytes_(bytes) {}
    Device& device() const noexcept override { return dev_; }
    std::size_t size_bytes() const noexcept override { return bytes_; }
    MemDomain domain() const noexcept override { return MemDomain::UnifiedShared; }
    void* host_ptr() const noexcept override { return ptr_; }
    void* native_handle() const noexcept override { return ptr_; }

private:
    Device& dev_;
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

inline bool dtype_supports_dense_gpu_stream(DType dt) noexcept {
    switch (dt) {
        case DType::NVFP4:
        case DType::NVFP4_SPLIT:
        case DType::MXFP4:
        case DType::Q8_0:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::F16:
        case DType::BF16:
            return true;
        default:
            return false;
    }
}

inline float* ensure_pinned_f32(Device& dev, BufferPtr& slot, std::size_t bytes) {
    if (!slot || slot->size_bytes() < bytes) {
        auto p_or = dev.allocate(bytes, MemDomain::HostPinned);
        if (p_or && (*p_or)->host_ptr()) slot = std::move(*p_or);
    }
    return (slot && slot->host_ptr()) ? static_cast<float*>(slot->host_ptr()) : nullptr;
}

inline uint32_t dense_gpu_stream_min_m() noexcept {
    static const uint32_t val = []() -> uint32_t {
        if (const char* dis = std::getenv("SI_DISABLE_DENSE_GPU_STREAM"); dis && dis[0] == '1') {
            return 0xFFFFFFFFu;
        }
        if (const char* v = std::getenv("SI_DENSE_GPU_STREAM_MIN_M")) {
            const int n = std::atoi(v);
            if (n >= 1) return static_cast<uint32_t>(n);
        }
        return 32u;
    }();
    return val;
}

} // namespace si
