#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "runtime/kld.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/tensor.h"

namespace {

static constexpr float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};
static constexpr int16_t kE2m1Int[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0,-1,-2,-3,-4,-6,-8,-12
};

inline uint8_t f32_to_e4m3_pos(float v) noexcept {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    // Exact nearest legal positive E4M3FN byte (0..0x7E)
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const int exp = static_cast<int>((u >> 23u) & 0xFFu) - 127;
    const uint32_t man = u & 0x7FFFFFu;
    if (exp < -9) return (v >= 0.5f / 512.0f) ? 1u : 0u;
    if (exp < -6) {
        const int q = static_cast<int>(std::lrintf(v * 512.0f));
        return static_cast<uint8_t>(std::clamp(q, 0, 7));
    }
    const int e_bias = exp + 7;
    const uint32_t m_round = (man + (1u << 19u)) >> 20u;
    uint32_t code = (static_cast<uint32_t>(e_bias) << 3u) + m_round;
    if (code >= 0x7Fu) code = 0x7Eu;
    return static_cast<uint8_t>(code);
}

inline float e4m3_pos_to_f32(uint8_t c) noexcept {
    const uint32_t u = c & 0x7Fu;
    const uint32_t e = (u >> 3u) & 0xFu;
    const uint32_t m = u & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}

inline uint8_t f32_to_e2m1(float x) noexcept {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = std::fabs(x);
    uint8_t mag = 0u;
    if      (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

struct EncoderOpts {
    const char* name = "";
    // K options (fixed 132 B @ d=128: FP32 scale + 128 x INT8)
    bool k_soar_scale = false;      // SOAR decoupled LS stored scale + clipping search for K
    bool k_static_eq  = false;      // T03/X03 static per-channel Q8 scaling (absorbed in Q)
    bool k_center     = false;      // X04 calibrated K centering (cancels in ordinary softmax)
    float k_headroom  = 1.0f;       // X17 scale headroom multiplier on K amax

    // V options (fixed 76 B @ d=128: FP32 outer + 8 x E4M3 + 64 B FP4)
    bool v_x05_4over6   = false;    // X05 Four-Over-Six
    bool v_sens_weight  = false;    // X07 sensitivity-weighted Four-Over-Six / scale scoring
    bool v_soar_joint   = false;    // X02 SOAR joint outer+micro scale + decoupled LS stored scale
    bool v_center       = false;    // X04 calibrated V centering (added once after norm)
    float v_headroom    = 1.0f;     // X17 scale headroom multiplier on V outer scale
};

void encode_k_custom(const float* src, uint8_t* dst, uint32_t n_heads, uint32_t hd,
                     const EncoderOpts& opt, const float* k_mean, const float* tk) {
    const std::size_t stride = 4u + hd;
    std::vector<float> tmp(hd);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            float x = sp[d];
            if (opt.k_center && k_mean) x -= k_mean[d];
            if (opt.k_static_eq && tk)  x *= tk[d];
            tmp[d] = x;
        }
        float amax = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) amax = std::max(amax, std::fabs(tmp[d]));
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        auto* qp = reinterpret_cast<int8_t*>(dp + 4u);
        if (!(amax > 0.0f)) {
            float z = 0.0f;
            std::memcpy(dp, &z, 4);
            std::memset(qp, 0, hd);
            continue;
        }

        float best_store_s = (amax * opt.k_headroom) / 127.0f;
        float best_enc_s = best_store_s;
        if (opt.k_soar_scale) {
            // SOAR-inspired decoupled encode vs stored scale search for Q8 keys:
            // Try clipping ratios gamma in {1.00, 0.96, 0.92, 0.88, 0.84, 1.04} and compute exact
            // least-squares optimal stored scale s* = sum(x*q) / sum(q^2).
            static constexpr float kGammas[] = {1.00f, 0.98f, 0.95f, 1.02f};
            double best_err = 1e300;
            for (float g : kGammas) {
                const float enc_s = (amax * opt.k_headroom * g) / 127.0f;
                const float inv = 1.0f / enc_s;
                double num = 0.0, den = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    const int q = std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127);
                    num += static_cast<double>(tmp[d]) * static_cast<double>(q);
                    den += static_cast<double>(q) * static_cast<double>(q);
                }
                const float st_s = (den > 0.0) ? static_cast<float>(num / den) : enc_s;
                double err = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    const int q = std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127);
                    const double diff = static_cast<double>(q) * st_s - tmp[d];
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_enc_s = enc_s;
                    best_store_s = st_s;
                }
            }
        }
        std::memcpy(dp, &best_store_s, 4);
        const float inv = (best_enc_s > 0.0f) ? (1.0f / best_enc_s) : 0.0f;
        for (uint32_t d = 0; d < hd; ++d) {
            qp[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127));
        }
    }
}

void encode_v_custom(const float* src, uint8_t* dst, uint32_t n_heads, uint32_t hd,
                     const EncoderOpts& opt, const float* v_mean, const float* v_sens) {
    const uint32_t nb = (hd + 15u) >> 4u;
    const std::size_t sc_b = (static_cast<std::size_t>(nb) + 3u) & ~std::size_t(3u);
    const std::size_t stride = 4u + sc_b + ((hd + 1u) >> 1u);
    std::vector<float> tmp(hd);

    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            tmp[d] = (opt.v_center && v_mean) ? (sp[d] - v_mean[d]) : sp[d];
        }
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);

        float head_amax = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) head_amax = std::max(head_amax, std::fabs(tmp[d]));
        if (!(head_amax > 0.0f)) continue;

        const float base_hs = (head_amax * opt.v_headroom) / (6.0f * 448.0f);

        // Candidate outer scales for SOAR joint outer+micro scale optimization:
        // Shifting continuous FP32 head_scale across one E4M3 mantissa step [0.94..1.09]
        // aligns ALL 8 per-16 E4M3 micro-scales simultaneously!
        float outer_cands[6];
        int n_outer = 1;
        outer_cands[0] = base_hs;
        if (opt.v_soar_joint) {
            n_outer = 6;
            static constexpr float kOuterMult[6] = {1.000f, 1.030f, 1.062f, 1.095f, 0.968f, 0.938f};
            for (int i = 0; i < 6; ++i) outer_cands[i] = base_hs * kOuterMult[i];
        }

        double best_head_loss = 1e300;
        float best_hs = base_hs;
        std::vector<uint8_t> best_sc(nb, 0u);
        std::vector<uint8_t> best_nibs(hd, 0u);

        std::vector<uint8_t> cur_sc(nb, 0u);
        std::vector<uint8_t> cur_nibs(hd, 0u);

        for (int oi = 0; oi < n_outer; ++oi) {
            const float hs = outer_cands[oi];
            const float inv6 = 1.0f / (6.0f * hs);
            const float inv4 = 1.0f / (4.0f * hs);
            double head_loss = 0.0;

            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t d0 = b << 4u;
                const uint32_t d1 = std::min(d0 + 16u, hd);
                float bam = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bam = std::max(bam, std::fabs(tmp[d]));
                if (!(bam > 0.0f)) {
                    cur_sc[b] = 0u;
                    for (uint32_t d = d0; d < d1; ++d) cur_nibs[d] = 0u;
                    continue;
                }

                const uint8_t sc6 = f32_to_e4m3_pos(bam * inv6);
                uint8_t cands[8];
                int nc = 0;
                auto push_unique = [&](uint8_t c) {
                    if (c == 0u || c > 0x7Eu) return;
                    for (int k = 0; k < nc; ++k) if (cands[k] == c) return;
                    cands[nc++] = c;
                };
                push_unique(sc6);
                if (opt.v_x05_4over6 || opt.v_soar_joint) {
                    // Always include non-clipping ceil E4M3 scale (sc6+1 if rounded down) + 4-over-6 sc4!
                    if (sc6 < 0x7Eu && hs * e4m3_pos_to_f32(sc6) * 6.0f < bam)
                        push_unique(static_cast<uint8_t>(sc6 + 1u));
                    const uint8_t sc4 = f32_to_e4m3_pos(bam * inv4);
                    push_unique(sc4);
                    if (opt.v_soar_joint) {
                        // Tail-safe neighbor search: test sc6, sc6+1, sc4, sc4+1 (and sc6-1 ONLY if bam <= 6.25 * eff)
                        if (sc6 > 1u && bam <= 6.25f * hs * e4m3_pos_to_f32(static_cast<uint8_t>(sc6 - 1u)))
                            push_unique(static_cast<uint8_t>(sc6 - 1u));
                        if (sc6 < 0x7Eu) push_unique(static_cast<uint8_t>(sc6 + 1u));
                        if (sc4 < 0x7Eu) push_unique(static_cast<uint8_t>(sc4 + 1u));
                    }
                }

                // Evaluate candidate encode/stored scales (SOAR decoupled stored scale!)
                double best_bloss = 1e300;
                uint8_t b_best_sc = sc6;
                uint8_t b_best_nibs[16] = {};

                for (int ci = 0; ci < nc; ++ci) {
                    const uint8_t enc_c = cands[ci];
                    const float enc_eff = hs * e4m3_pos_to_f32(enc_c);
                    const float inv_enc = 1.0f / enc_eff;
                    uint8_t nibs[16];
                    double w_num = 0.0, w_den = 0.0;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const uint8_t nb_code = f32_to_e2m1(tmp[d] * inv_enc);
                        nibs[d - d0] = nb_code;
                        const float cval = kFp4Lut[nb_code];
                        const double w = (opt.v_sens_weight && v_sens) ? static_cast<double>(v_sens[d]) : 1.0;
                        w_num += w * static_cast<double>(tmp[d]) * static_cast<double>(cval);
                        w_den += w * static_cast<double>(cval) * static_cast<double>(cval);
                    }
                    // Test stored scale = enc_c AND (if SOAR) optimal LS stored scale snapped to E4M3FN!
                    uint8_t st_list[2] = {enc_c, enc_c};
                    int n_st = 1;
                    if (opt.v_soar_joint && w_den > 0.0) {
                        const float opt_eff = static_cast<float>(w_num / w_den);
                        const uint8_t ls_c = f32_to_e4m3_pos(opt_eff / hs);
                        if (ls_c > 0u && ls_c != enc_c) {
                            st_list[1] = ls_c;
                            n_st = 2;
                        }
                    }
                    for (int si = 0; si < n_st; ++si) {
                        const uint8_t st_c = st_list[si];
                        const float st_eff = hs * e4m3_pos_to_f32(st_c);
                        double loss = 0.0;
                        for (uint32_t d = d0; d < d1; ++d) {
                            double w = (opt.v_sens_weight && v_sens) ? static_cast<double>(v_sens[d]) : 1.0;
                            if (!opt.v_sens_weight && opt.v_headroom > 1.02f) {
                                const double rel = std::fabs(tmp[d]) / std::max(1e-6f, bam);
                                w = 1.0 + 2.0 * rel * rel; // protect large-magnitude tail elements from clipping!
                            }
                            const double diff = static_cast<double>(kFp4Lut[nibs[d - d0]]) * st_eff - tmp[d];
                            loss += w * diff * diff;
                        }
                        if (loss < best_bloss - 1e-12 || (std::fabs(loss - best_bloss) <= 1e-12 && st_c < b_best_sc)) {
                            best_bloss = loss;
                            b_best_sc = st_c;
                            std::memcpy(b_best_nibs, nibs, d1 - d0);
                        }
                    }
                }
                cur_sc[b] = b_best_sc;
                for (uint32_t d = d0; d < d1; ++d) cur_nibs[d] = b_best_nibs[d - d0];
                head_loss += best_bloss;
            }
            if (head_loss < best_head_loss - 1e-12) {
                best_head_loss = head_loss;
                best_hs = hs;
                best_sc = cur_sc;
                best_nibs = cur_nibs;
            }
        }

        std::memcpy(dp, &best_hs, 4);
        uint8_t* sc_p = dp + 4u;
        uint8_t* dat_p = dp + 4u + sc_b;
        for (uint32_t b = 0; b < nb; ++b) sc_p[b] = best_sc[b];
        for (uint32_t d = 0; d < hd; ++d) {
            dat_p[d >> 1u] |= static_cast<uint8_t>((best_nibs[d] & 0x0Fu) << ((d & 1u) * 4u));
        }
    }
}

void attn_direct_q8_nvfp4(const float* q, const uint8_t* kb, const uint8_t* vb,
                          float* out, uint32_t seq_q, uint32_t seq_kv,
                          uint32_t nh, uint32_t nkv, uint32_t hd, float scale, float softcap,
                          const EncoderOpts& opt, const float* k_mean, const float* inv_tk, const float* v_mean) {
    const uint32_t gqa = nh / nkv;
    const uint32_t nb = (hd + 15u) >> 4u;
    const std::size_t sc_b = (static_cast<std::size_t>(nb) + 3u) & ~std::size_t(3u);
    const std::size_t k_str = 4u + hd;
    const std::size_t v_str = 4u + sc_b + ((hd + 1u) >> 1u);

    std::vector<float> q_eff(hd);
    std::vector<float> scores(seq_kv);
    for (uint32_t tq = 0; tq < seq_q; ++tq) {
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh = h / gqa;
            const float* qv = q + (static_cast<std::size_t>(tq) * nh + h) * hd;
            float* ov = out + (static_cast<std::size_t>(tq) * nh + h) * hd;
            std::fill_n(ov, hd, 0.0f);

            float q_dot_kmean = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) {
                if (opt.k_center && k_mean) q_dot_kmean += qv[d] * k_mean[d];
                q_eff[d] = (opt.k_static_eq && inv_tk) ? (qv[d] * inv_tk[d]) : qv[d];
            }

            const uint32_t max_kv = std::min(seq_kv, tq + 1u);
            float max_s = -1e30f;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                const uint8_t* kp = kb + (static_cast<std::size_t>(tk) * nkv + kvh) * k_str;
                float k_sc = 0.0f;
                std::memcpy(&k_sc, kp, 4);
                const auto* qp = reinterpret_cast<const int8_t*>(kp + 4u);
                // Direct code-domain score (zero expanded float K!)
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += static_cast<double>(q_eff[d]) * static_cast<double>(qp[d]);
                float s = static_cast<float>(dot) * k_sc;
                // Under softcap (nonlinear logit transform), restore Q·mu_K before tanh!
                if (softcap > 0.0f && opt.k_center && k_mean) {
                    s += q_dot_kmean;
                }
                s *= scale;
                if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
                scores[tk] = s;
                max_s = std::max(max_s, s);
            }
            float sum_e = 0.0f;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                scores[tk] = std::exp(scores[tk] - max_s);
                sum_e += scores[tk];
            }
            const float inv_e = 1.0f / sum_e;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                const uint8_t* vp = vb + (static_cast<std::size_t>(tk) * nkv + kvh) * v_str;
                float v_hs = 0.0f;
                std::memcpy(&v_hs, vp, 4);
                const float w_base = scores[tk] * inv_e * 0.5f * v_hs;
                const uint8_t* sc_p = vp + 4u;
                const uint8_t* dat_p = vp + 4u + sc_b;
                for (uint32_t b = 0; b < nb; ++b) {
                    const float eff = w_base * e4m3_pos_to_f32(sc_p[b]);
                    const uint8_t* p8 = dat_p + (b << 3u);
                    for (uint32_t i = 0; i < 8u; ++i) {
                        ov[b * 16u + 2u * i + 0u] += eff * static_cast<float>(kE2m1Int[p8[i] & 0x0Fu]);
                        ov[b * 16u + 2u * i + 1u] += eff * static_cast<float>(kE2m1Int[(p8[i] >> 4u) & 0x0Fu]);
                    }
                }
            }
            // X04 V centering: add calibrated mean ONCE after normalized nonempty attention!
            if (opt.v_center && v_mean && max_kv > 0u) {
                for (uint32_t d = 0; d < hd; ++d) ov[d] += v_mean[d];
            }
        }
    }
}

void attn_fp16_ref(const float* q, const float* k, const float* v, float* out,
                   uint32_t seq_q, uint32_t seq_kv, uint32_t nh, uint32_t nkv,
                   uint32_t hd, float scale, float softcap) {
    const uint32_t gqa = nh / nkv;
    std::vector<float> scores(seq_kv);
    auto to_f16 = [](float x) {
        uint8_t b[2];
        si::kv_encode_heads(si::KVDType::F16, &x, b, 1u, 1u);
        float y = 0.0f;
        si::kv_decode_head(si::KVDType::F16, b, &y, 1u, false);
        return y;
    };
    std::vector<float> k16(seq_kv * nkv * hd), v16(seq_kv * nkv * hd);
    for (std::size_t i = 0; i < k16.size(); ++i) { k16[i] = to_f16(k[i]); v16[i] = to_f16(v[i]); }
    for (uint32_t tq = 0; tq < seq_q; ++tq) {
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh = h / gqa;
            const float* qv = q + (static_cast<std::size_t>(tq) * nh + h) * hd;
            float* ov = out + (static_cast<std::size_t>(tq) * nh + h) * hd;
            std::fill_n(ov, hd, 0.0f);
            const uint32_t max_kv = std::min(seq_kv, tq + 1u);
            float max_s = -1e30f;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                const float* kv = k16.data() + (static_cast<std::size_t>(tk) * nkv + kvh) * hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                float s = static_cast<float>(dot) * scale;
                if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
                scores[tk] = s;
                max_s = std::max(max_s, s);
            }
            float sum_e = 0.0f;
            for (uint32_t tk = 0; tk < max_kv; ++tk) { scores[tk] = std::exp(scores[tk] - max_s); sum_e += scores[tk]; }
            const float inv_e = 1.0f / sum_e;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                const float w = scores[tk] * inv_e;
                const float* vv = v16.data() + (static_cast<std::size_t>(tk) * nkv + kvh) * hd;
                for (uint32_t d = 0; d < hd; ++d) ov[d] += w * vv[d];
            }
        }
    }
}

void project_logits(const std::vector<float>& o, const std::vector<float>& W,
                    uint32_t seq_q, uint32_t dim, uint32_t vocab,
                    std::vector<std::vector<float>>& logits) {
    logits.assign(seq_q, std::vector<float>(vocab, 0.0f));
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* a = o.data() + static_cast<std::size_t>(t) * dim;
        for (uint32_t v = 0; v < vocab; ++v) {
            const float* w = W.data() + static_cast<std::size_t>(v) * dim;
            double acc = 0.0;
            for (uint32_t d = 0; d < dim; ++d) acc += static_cast<double>(a[d]) * w[d];
            logits[t][v] = static_cast<float>(acc);
        }
    }
}

void run_regime(const char* title, uint32_t seed, float scale, float softcap, bool dist_shift) {
    const uint32_t seq_q = 128u, seq_kv = 256u, nh = 8u, nkv = 2u, hd = 128u, vocab = 256u;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.55f);

    // Separate calibration split (first 128 tokens) vs held-out evaluation split!
    std::vector<float> k_cal(128u * nkv * hd), v_cal(128u * nkv * hd), q_cal(64u * nh * hd);
    std::vector<float> k_ev(seq_kv * nkv * hd), v_ev(seq_kv * nkv * hd), q_ev(seq_q * nh * hd);

    auto gen_kv = [&](std::vector<float>& q, std::vector<float>& k, std::vector<float>& v, bool shift) {
        for (float& x : q) x = nd(rng);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);
        const uint32_t nkt = static_cast<uint32_t>(k.size() / hd);
        const uint32_t nqt = static_cast<uint32_t>(q.size() / hd);
        for (uint32_t t = 0; t < nkt; ++t) {
            // Persistent post-RoPE K outliers + DC offset (realistic Llama/Qwen/Gemma 4)
            for (uint32_t c = 0; c < 4u; ++c) k[t * hd + c] = k[t * hd + c] * 18.0f + 6.5f;
            for (uint32_t c = 4u; c < 8u; ++c) k[t * hd + c] = k[t * hd + c] * 6.0f - 2.5f;
            // Asymmetric V with channel DC bias + high-sensitivity channels 0..15
            for (uint32_t c = 0; c < 16u; ++c) v[t * hd + c] = v[t * hd + c] * 3.5f + 2.2f;
            for (uint32_t c = 16u; c < 48u; ++c) v[t * hd + c] = v[t * hd + c] * 0.9f - 1.1f;
            if (shift && (t % 17u == 0u)) {
                // X17 distribution-shift unseen 3x outlier spike on held-out tokens
                k[t * hd + 12u] *= 8.0f;
                v[t * hd + 20u] *= 5.0f;
            }
        }
        for (uint32_t t = 0; t < nqt; ++t) {
            for (uint32_t c = 0; c < 4u; ++c) q[t * hd + c] *= 0.25f;
        }
    };
    gen_kv(q_cal, k_cal, v_cal, false);
    gen_kv(q_ev, k_ev, v_ev, dist_shift);

    // Output projection W with realistic channel sensitivity (channels 0..15 have 2.5x larger W norm!)
    std::vector<float> W(vocab * nh * hd);
    for (uint32_t v_i = 0; v_i < vocab; ++v_i) {
        for (uint32_t h = 0; h < nh; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                const float gain = (d < 16u) ? 2.5f : 1.0f;
                W[(v_i * nh + h) * hd + d] = nd(rng) * gain * (6.0f / std::sqrt(static_cast<float>(nh * hd)));
            }
        }
    }

    // Fit calibration stats strictly on k_cal / v_cal / W (ZERO leakage from held-out k_ev/v_ev!)
    std::vector<float> k_mean(hd, 0.0f), v_mean(hd, 0.0f), tk(hd, 1.0f), inv_tk(hd, 1.0f), v_sens(hd, 0.0f);
    for (uint32_t t = 0; t < 128u * nkv; ++t) {
        for (uint32_t d = 0; d < hd; ++d) {
            k_mean[d] += k_cal[t * hd + d];
            v_mean[d] += v_cal[t * hd + d];
        }
    }
    for (uint32_t d = 0; d < hd; ++d) {
        k_mean[d] /= static_cast<float>(128u * nkv);
        v_mean[d] /= static_cast<float>(128u * nkv);
    }
    // Centered K equalizer (also compute uncentered K equalizer for standalone T03)
    std::vector<float> k_cal_c = k_cal;
    for (uint32_t t = 0; t < 128u * nkv; ++t)
        for (uint32_t d = 0; d < hd; ++d) k_cal_c[t * hd + d] -= k_mean[d];
    std::vector<float> tk_raw(hd), inv_tk_raw(hd), tk_cen(hd), inv_tk_cen(hd);
    si::kv_compute_kq_equalizer(k_cal.data(), q_cal.data(), 128u * nkv, 64u * nh, hd, 0.5f, 8.0f, tk_raw.data(), inv_tk_raw.data());
    si::kv_compute_kq_equalizer(k_cal_c.data(), q_cal.data(), 128u * nkv, 64u * nh, hd, 0.5f, 8.0f, tk_cen.data(), inv_tk_cen.data());

    // Channel sensitivity w_d = mean_h ||W[:, h, d]||_2^2 (exact diagonal Hessian of logit error w.r.t. V_d!)
    for (uint32_t v_i = 0; v_i < vocab; ++v_i)
        for (uint32_t h = 0; h < nh; ++h)
            for (uint32_t d = 0; d < hd; ++d) {
                const float w = W[(v_i * nh + h) * hd + d];
                v_sens[d] += w * w;
            }
    float smean = 0.0f;
    for (float x : v_sens) smean += x;
    smean /= static_cast<float>(hd);
    for (float& x : v_sens) x /= std::max(1e-9f, smean);

    // Reference FP16/FP16 on held-out eval split
    std::vector<float> o_ref(q_ev.size());
    attn_fp16_ref(q_ev.data(), k_ev.data(), v_ev.data(), o_ref.data(), seq_q, seq_kv, nh, nkv, hd, scale, softcap);
    std::vector<std::vector<float>> ref_logits, cand_logits;
    project_logits(o_ref, W, seq_q, nh * hd, vocab, ref_logits);
    std::vector<int32_t> targets(seq_q);
    for (uint32_t t = 0; t < seq_q; ++t)
        targets[t] = static_cast<int32_t>(std::max_element(ref_logits[t].begin(), ref_logits[t].end()) - ref_logits[t].begin());

    const std::vector<EncoderOpts> configs = {
        {"0. Baseline Q8/NVFP4 (std)",          false, false, false, 1.00f, false, false, false, false, 1.00f},
        {"1. +X05 Four-Over-Six (unweighted)",  false, false, false, 1.00f, true,  false, false, false, 1.00f},
        {"2. +X05+X07 Sens-Weighted 4/6",       false, false, false, 1.00f, true,  true,  false, false, 1.00f},
        {"3. +X02 SOAR V joint+decoupled",      false, false, false, 1.00f, true,  false, true,  false, 1.00f},
        {"4. +X02 SOAR K+V joint+decoupled",    true,  false, false, 1.00f, true,  false, true,  false, 1.00f},
        {"5. +T03/X03 Static K/Q eq",           false, true,  false, 1.00f, false, false, false, false, 1.00f},
        {"6. +X04 Calibrated K+V centering",    false, false, true,  1.00f, false, false, false, true,  1.00f},
        {"7. +X17 Headroom (K=0.95, V=0.96)",   false, false, false, 0.95f, true,  false, false, false, 0.96f},
        {"8. +X17 Headroom (K=1.03, V=1.03)",   false, false, false, 1.03f, true,  false, false, false, 1.03f},
        {"9. Combined: SOAR+Sens46+T03",        true,  true,  false, 1.00f, true,  true,  true,  false, 1.00f},
        {"10. Combined: SOAR+Sens46+T03+Cen",   true,  true,  true,  1.00f, true,  true,  true,  true,  1.00f},
        {"11. Combined: ALL + Headroom(0.98)",  true,  true,  true,  0.98f, true,  true,  true,  true,  0.98f},
        {"12. Online Tail-Safe SOAR+4/6 (0cal)",true,  false, false, 1.02f, true,  false, true,  false, 1.03f},
        {"13. Online Norm+Headroom 4/6 (0cal)", false, false, false, 1.00f, true,  false, false, false, 1.03f},
    };

    std::printf("\n=== %s (scale=%.4f, softcap=%.1f, shift=%d, 208 B/hd fixed) ===\n", title, scale, softcap, dist_shift ? 1 : 0);
    std::printf("%-36s | %9s | %9s | %9s | %9s | %7s | %6s | %7s\n",
                "Variant", "mean_kl", "p99_kl", "p999_kl", "max_kl", "PPL_rat", "Top-1", "vs_Base");
    std::printf("-------------------------------------+-----------+-----------+-----------+-----------+---------+--------+--------\n");

    double base_kl = 0.0;
    const std::size_t k_str = 4u + hd;
    const std::size_t v_str = 4u + (((hd + 15u) >> 4u) + 3u & ~3u) + (hd >> 1u);
    std::vector<uint8_t> ke(seq_kv * nkv * k_str), ve(seq_kv * nkv * v_str);
    std::vector<float> oc(q_ev.size());

    for (const auto& c : configs) {
        const float* use_tk = c.k_center ? tk_cen.data() : tk_raw.data();
        const float* use_inv_tk = c.k_center ? inv_tk_cen.data() : inv_tk_raw.data();
        encode_k_custom(k_ev.data(), ke.data(), seq_kv * nkv, hd, c, k_mean.data(), use_tk);
        encode_v_custom(v_ev.data(), ve.data(), seq_kv * nkv, hd, c, v_mean.data(), v_sens.data());
        attn_direct_q8_nvfp4(q_ev.data(), ke.data(), ve.data(), oc.data(),
                             seq_q, seq_kv, nh, nkv, hd, scale, softcap, c,
                             k_mean.data(), use_inv_tk, v_mean.data());
        project_logits(oc, W, seq_q, nh * hd, vocab, cand_logits);
        auto sm_or = si::compute_kld_summary_checked(ref_logits, cand_logits, targets, si::KldEvalOptions{});
        const auto& sm = *sm_or;
        if (base_kl == 0.0) base_kl = sm.mean_kl;
        const double gain = (sm.mean_kl > 0.0) ? (base_kl / sm.mean_kl) : 0.0;
        std::printf("%-36s | %9.6f | %9.6f | %9.6f | %9.6f | %7.4f | %5.1f%% | %6.2fx\n",
                    c.name, sm.mean_kl, sm.p99_kl, sm.p999_kl, sm.max_kl, sm.ppl_ratio,
                    100.0 * sm.top1_agreement, gain);
    }
}

} // namespace

int main() {
    run_regime("Regime A: Heavy K/V Outliers + DC Bias (Standard Scaled)", 20260420u, 1.0f / std::sqrt(128.0f), 0.0f, false);
    run_regime("Regime B: Distribution-Shift Unseen 3x-8x Outliers (X17)", 20260421u, 1.0f / std::sqrt(128.0f), 0.0f, true);
    run_regime("Regime C: Gemma4-Style Unscaled Softcap (scale=1.0, cap=50)", 20260422u, 1.0f, 50.0f, false);
    return 0;
}
