#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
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

// Orthonormal Walsh-Hadamard Transform (self-inverse when paired with signs s: H(s*x) -> s*H(y))
void fwht_inplace(float* x, uint32_t n) noexcept {
    for (uint32_t len = 1u; len < n; len <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0u; i < n; ++i) x[i] *= inv;
}

void apply_rht_fwd(float* x, uint32_t hd, uint32_t blk, const float* signs) noexcept {
    for (uint32_t i = 0u; i < hd; ++i) x[i] *= signs[i];
    for (uint32_t off = 0u; off < hd; off += blk) fwht_inplace(x + off, blk);
}

void apply_rht_inv(float* x, uint32_t hd, uint32_t blk, const float* signs) noexcept {
    for (uint32_t off = 0u; off < hd; off += blk) fwht_inplace(x + off, blk);
    for (uint32_t i = 0u; i < hd; ++i) x[i] *= signs[i];
}

inline uint16_t ablate_f32_to_f16(float f) noexcept {
    uint8_t b[2];
    si::kv_encode_heads(si::KVDType::F16, &f, b, 1u, 1u);
    uint16_t h = 0u;
    std::memcpy(&h, b, 2);
    return h;
}
inline float ablate_f16_to_f32(uint16_t h) noexcept {
    float f = 0.0f;
    si::kv_decode_head(si::KVDType::F16, reinterpret_cast<const uint8_t*>(&h), &f, 1u, false);
    return f;
}

struct EncoderOpts {
    const char* name = "";
    // K options: block size (128=FP32/HD, 64=FP32/64 ctrl, 32=FP16/32 primary, 16=FP16/16 ctrl)
    uint32_t k_blk_sz = 32u;
    bool k_f16_scale  = true;
    bool k_soar_scale = false;
    bool k_static_eq  = false;
    bool k_center     = false;
    float k_headroom  = 1.0f;
    uint32_t k_rht_blk = 0u;        // T01/T02: 0=off, 16=H16, 128=H128

    // V options (fixed 76 B @ d=128: FP32 outer + 8 x E4M3 + 64 B FP4)
    bool v_x05_4over6   = false;
    bool v_soar_ls      = false;
    bool v_sens_weight  = false;
    bool v_soar_joint   = false;
    bool v_center       = false;
    float v_headroom    = 1.0f;
    uint32_t v_rht_blk  = 0u;       // T01/T02: 0=off, 16=H16, 128=H128
    bool v_perm         = false;    // X10: static magnitude-sorted channel permutation

    // Prefill transient quantization mode (E02/E03/X08/X09)
    // q_bits: 0=F32, 8=INT8, 15=X08 dual-INT8
    // p_bits: 0=F32, 8=UINT8, 16=X09 two-level UINT8
    uint32_t q_bits = 0u;
    uint32_t p_bits = 0u;
};

void encode_k_custom(const float* src, uint8_t* dst, uint32_t n_heads, uint32_t hd,
                     const EncoderOpts& opt, const float* k_mean, const float* tk, const float* k_signs) {
    const uint32_t blk = (opt.k_blk_sz > 0u && opt.k_blk_sz <= hd) ? opt.k_blk_sz : hd;
    const uint32_t nbk = hd / blk;
    const std::size_t stride = 64u + hd;
    std::vector<float> tmp(hd);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            float x = sp[d];
            if (opt.k_center && k_mean) x -= k_mean[d];
            if (opt.k_static_eq && tk)  x *= tk[d];
            tmp[d] = x;
        }
        if (opt.k_rht_blk > 0u) apply_rht_fwd(tmp.data(), hd, opt.k_rht_blk, k_signs);

        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);
        auto* scp = reinterpret_cast<float*>(dp);
        auto* qp  = reinterpret_cast<int8_t*>(dp + 64u);
        for (uint32_t b = 0; b < nbk; ++b) {
            const uint32_t d0 = b * blk, d1 = d0 + blk;
            float amax = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) amax = std::max(amax, std::fabs(tmp[d]));
            if (!(amax > 0.0f)) continue;
            float best_store_s = (amax * opt.k_headroom) / 127.0f;
            if (opt.k_f16_scale) best_store_s = ablate_f16_to_f32(ablate_f32_to_f16(best_store_s));
            float best_enc_s = best_store_s;
            if (opt.k_soar_scale) {
                static constexpr float kGammas[] = {1.00f, 0.98f, 0.95f, 1.02f};
                double best_err = 1e300;
                for (float g : kGammas) {
                    const float enc_s = (amax * opt.k_headroom * g) / 127.0f;
                    const float inv = (enc_s > 0.0f) ? (1.0f / enc_s) : 0.0f;
                    double num = 0.0, den = 0.0;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127);
                        num += static_cast<double>(tmp[d]) * static_cast<double>(q);
                        den += static_cast<double>(q) * static_cast<double>(q);
                    }
                    float st_s = (den > 0.0) ? static_cast<float>(num / den) : enc_s;
                    if (opt.k_f16_scale) st_s = ablate_f16_to_f32(ablate_f32_to_f16(st_s));
                    double err = 0.0;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127);
                        const double diff = static_cast<double>(q) * st_s - tmp[d];
                        err += diff * diff;
                    }
                    if (err < best_err) { best_err = err; best_enc_s = enc_s; best_store_s = st_s; }
                }
            }
            scp[b] = best_store_s;
            const float inv = (best_enc_s > 0.0f) ? (1.0f / best_enc_s) : 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                qp[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127));
            }
        }
    }
}

void encode_v_custom(const float* src, uint8_t* dst, uint32_t n_heads, uint32_t hd,
                     const EncoderOpts& opt, const float* v_mean, const float* v_sens,
                     const float* v_signs, const uint32_t* v_perm) {
    const uint32_t nb = (hd + 15u) >> 4u;
    const std::size_t sc_b = (static_cast<std::size_t>(nb) + 3u) & ~std::size_t(3u);
    const std::size_t stride = 4u + sc_b + ((hd + 1u) >> 1u);
    std::vector<float> tmp(hd);
    std::vector<float> sens_eff(hd, 1.0f);
    if (v_sens) {
        for (uint32_t d = 0; d < hd; ++d) sens_eff[d] = opt.v_perm ? v_sens[v_perm[d]] : v_sens[d];
        if (opt.v_rht_blk > 0u) std::fill(sens_eff.begin(), sens_eff.end(), 1.0f);
    }

    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            const uint32_t sd = opt.v_perm ? v_perm[d] : d;
            tmp[d] = (opt.v_center && v_mean) ? (sp[sd] - v_mean[sd]) : sp[sd];
        }
        if (opt.v_rht_blk > 0u) apply_rht_fwd(tmp.data(), hd, opt.v_rht_blk, v_signs);

        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);

        float head_amax = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) head_amax = std::max(head_amax, std::fabs(tmp[d]));
        if (!(head_amax > 0.0f)) continue;

        const float base_hs = (head_amax * opt.v_headroom) / (6.0f * 448.0f);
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
        std::vector<uint8_t> best_sc(nb, 0u), cur_sc(nb, 0u);
        std::vector<uint8_t> best_nibs(hd, 0u), cur_nibs(hd, 0u);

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
                if (opt.v_x05_4over6 || opt.v_soar_ls || opt.v_soar_joint) {
                    if (sc6 < 0x7Eu && hs * e4m3_pos_to_f32(sc6) * 6.0f < bam)
                        push_unique(static_cast<uint8_t>(sc6 + 1u));
                    const uint8_t sc4 = f32_to_e4m3_pos(bam * inv4);
                    push_unique(sc4);
                    if (sc4 < 0x7Eu && hs * e4m3_pos_to_f32(sc4) * 4.0f < bam)
                        push_unique(static_cast<uint8_t>(sc4 + 1u));
                    if (opt.v_soar_joint) {
                        if (sc6 > 1u && bam <= 6.25f * hs * e4m3_pos_to_f32(static_cast<uint8_t>(sc6 - 1u)))
                            push_unique(static_cast<uint8_t>(sc6 - 1u));
                        if (sc6 < 0x7Eu) push_unique(static_cast<uint8_t>(sc6 + 1u));
                        if (sc4 < 0x7Eu) push_unique(static_cast<uint8_t>(sc4 + 1u));
                    }
                }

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
                        const double w = opt.v_sens_weight ? static_cast<double>(sens_eff[d]) : 1.0;
                        w_num += w * static_cast<double>(tmp[d]) * static_cast<double>(cval);
                        w_den += w * static_cast<double>(cval) * static_cast<double>(cval);
                    }
                    uint8_t st_list[2] = {enc_c, enc_c};
                    int n_st = 1;
                    if ((opt.v_soar_ls || opt.v_soar_joint) && w_den > 0.0 && w_num > 0.0) {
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
                            const double w = opt.v_sens_weight ? static_cast<double>(sens_eff[d]) : 1.0;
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
                          const EncoderOpts& opt, const float* k_mean, const float* inv_tk, const float* v_mean,
                          const float* k_signs, const float* v_signs, const uint32_t* v_perm) {
    const uint32_t gqa = nh / nkv;
    const uint32_t nb = (hd + 15u) >> 4u;
    const std::size_t sc_b = (static_cast<std::size_t>(nb) + 3u) & ~std::size_t(3u);
    const uint32_t k_blk = (opt.k_blk_sz > 0u && opt.k_blk_sz <= hd) ? opt.k_blk_sz : hd;
    const uint32_t k_nbk = hd / k_blk;
    const std::size_t k_str = 64u + hd;
    const std::size_t v_str = 4u + sc_b + ((hd + 1u) >> 1u);

    std::vector<float> q_eff(hd), o_tmp(hd), scores(seq_kv);
    std::vector<int8_t> q_hi(hd), q_lo(hd);

    for (uint32_t tq = 0; tq < seq_q; ++tq) {
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh = h / gqa;
            const float* qv = q + (static_cast<std::size_t>(tq) * nh + h) * hd;
            float* ov = out + (static_cast<std::size_t>(tq) * nh + h) * hd;
            std::fill(o_tmp.begin(), o_tmp.end(), 0.0f);

            float q_dot_kmean = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) {
                if (opt.k_center && k_mean) q_dot_kmean += qv[d] * k_mean[d];
                q_eff[d] = (opt.k_static_eq && inv_tk) ? (qv[d] * inv_tk[d]) : qv[d];
            }
            if (opt.k_rht_blk > 0u) apply_rht_fwd(q_eff.data(), hd, opt.k_rht_blk, k_signs);

            // Optional transient Q quantization (E02/X08)
            float q_sc = 1.0f;
            if (opt.q_bits == 8u || opt.q_bits == 15u) {
                float qam = 0.0f;
                for (float x : q_eff) qam = std::max(qam, std::fabs(x));
                q_sc = (qam > 0.0f) ? (qam / 127.0f) : 0.0f;
                const float inv_q = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                for (uint32_t d = 0; d < hd; ++d) {
                    const float qs = q_eff[d] * inv_q;
                    const int hi = std::clamp(static_cast<int>(std::lrintf(qs)), -127, 127);
                    q_hi[d] = static_cast<int8_t>(hi);
                    if (opt.q_bits == 15u) {
                        const int lo = std::clamp(static_cast<int>(std::lrintf((qs - static_cast<float>(hi)) * 128.0f)), -127, 127);
                        q_lo[d] = static_cast<int8_t>(lo);
                    }
                }
            }

            const uint32_t max_kv = std::min(seq_kv, tq + 1u);
            float max_s = -1e30f;
            for (uint32_t tk = 0; tk < max_kv; ++tk) {
                const uint8_t* kp = kb + (static_cast<std::size_t>(tk) * nkv + kvh) * k_str;
                const auto* kscp = reinterpret_cast<const float*>(kp);
                const auto* qp   = reinterpret_cast<const int8_t*>(kp + 64u);
                float s = 0.0f;
                for (uint32_t b = 0; b < k_nbk; ++b) {
                    const uint32_t d0 = b * k_blk, d1 = d0 + k_blk;
                    const float k_sc = kscp[b];
                    if (opt.q_bits == 8u) {
                        int32_t dot_hi = 0;
                        for (uint32_t d = d0; d < d1; ++d) dot_hi += static_cast<int32_t>(q_hi[d]) * qp[d];
                        s += static_cast<float>(dot_hi) * (q_sc * k_sc);
                    } else if (opt.q_bits == 15u) {
                        int32_t dot_hi = 0, dot_lo = 0;
                        for (uint32_t d = d0; d < d1; ++d) {
                            dot_hi += static_cast<int32_t>(q_hi[d]) * qp[d];
                            dot_lo += static_cast<int32_t>(q_lo[d]) * qp[d];
                        }
                        s += (static_cast<float>(dot_hi) + static_cast<float>(dot_lo) * (1.0f / 128.0f)) * (q_sc * k_sc);
                    } else {
                        double dot = 0.0;
                        for (uint32_t d = d0; d < d1; ++d) dot += static_cast<double>(q_eff[d]) * static_cast<double>(qp[d]);
                        s += static_cast<float>(dot) * k_sc;
                    }
                }
                if (softcap > 0.0f && opt.k_center && k_mean) s += q_dot_kmean;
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

            // Optional 32-token tile transient P quantization (E03/X09) matching FA2 prefill tiles
            for (uint32_t t0 = 0; t0 < max_kv; t0 += 32u) {
                const uint32_t t1 = std::min(t0 + 32u, max_kv);
                float pv_max = 0.0f;
                float p_tile[32] = {};
                for (uint32_t tk = t0; tk < t1; ++tk) {
                    const uint8_t* vp = vb + (static_cast<std::size_t>(tk) * nkv + kvh) * v_str;
                    float v_hs = 0.0f;
                    std::memcpy(&v_hs, vp, 4);
                    const float pv = scores[tk] * inv_e * v_hs;
                    p_tile[tk - t0] = pv;
                    pv_max = std::max(pv_max, pv);
                }
                for (uint32_t tk = t0; tk < t1; ++tk) {
                    const uint8_t* vp = vb + (static_cast<std::size_t>(tk) * nkv + kvh) * v_str;
                    float pv = p_tile[tk - t0];
                    if (opt.p_bits == 8u && pv_max > 0.0f) {
                        const int q8 = std::clamp(static_cast<int>(std::lrintf(pv * (255.0f / pv_max))), 0, 255);
                        pv = static_cast<float>(q8) * (pv_max / 255.0f);
                    } else if (opt.p_bits == 16u && pv_max > 0.0f) {
                        const int q16 = std::clamp(static_cast<int>(std::lrintf(pv * (65535.0f / pv_max))), 0, 65535);
                        pv = static_cast<float>(q16) * (pv_max / 65535.0f);
                    }
                    const float w_base = pv * 0.5f;
                    const uint8_t* sc_p = vp + 4u;
                    const uint8_t* dat_p = vp + 4u + sc_b;
                    for (uint32_t b = 0; b < nb; ++b) {
                        const float eff = w_base * e4m3_pos_to_f32(sc_p[b]);
                        const uint8_t* p8 = dat_p + (b << 3u);
                        for (uint32_t i = 0; i < 8u; ++i) {
                            o_tmp[b * 16u + 2u * i + 0u] += eff * static_cast<float>(kE2m1Int[p8[i] & 0x0Fu]);
                            o_tmp[b * 16u + 2u * i + 1u] += eff * static_cast<float>(kE2m1Int[(p8[i] >> 4u) & 0x0Fu]);
                        }
                    }
                }
            }
            if (opt.v_rht_blk > 0u) apply_rht_inv(o_tmp.data(), hd, opt.v_rht_blk, v_signs);
            for (uint32_t d = 0; d < hd; ++d) {
                const uint32_t dst_d = opt.v_perm ? v_perm[d] : d;
                ov[dst_d] = o_tmp[d] + ((opt.v_center && v_mean && max_kv > 0u) ? v_mean[dst_d] : 0.0f);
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

    std::vector<float> k_cal(128u * nkv * hd), v_cal(128u * nkv * hd), q_cal(64u * nh * hd);
    std::vector<float> k_ev(seq_kv * nkv * hd), v_ev(seq_kv * nkv * hd), q_ev(seq_q * nh * hd);

    auto gen_kv = [&](std::vector<float>& q, std::vector<float>& k, std::vector<float>& v, bool shift) {
        for (float& x : q) x = nd(rng);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);
        const uint32_t nkt = static_cast<uint32_t>(k.size() / hd);
        const uint32_t nqt = static_cast<uint32_t>(q.size() / hd);
        for (uint32_t t = 0; t < nkt; ++t) {
            // Realistic scattered & grouped K/V outliers + DC bias + attention sink at t==0
            for (uint32_t c = 0; c < 4u; ++c) k[t * hd + c] = k[t * hd + c] * 18.0f + 6.5f;
            for (uint32_t c = 4u; c < 8u; ++c) k[t * hd + c] = k[t * hd + c] * 6.0f - 2.5f;
            // Scattered V outliers across blocks (channels 0, 17, 34, 51, 68, 85, 102, 119) + high-sens 0..15
            for (uint32_t c = 0; c < 16u; ++c) v[t * hd + c] = v[t * hd + c] * 3.5f + 2.2f;
            for (uint32_t b = 0; b < 8u; ++b) {
                const uint32_t oc = b * 16u + (b % 3u);
                v[t * hd + oc] *= 4.0f;
            }
            for (uint32_t c = 16u; c < 48u; ++c) v[t * hd + c] = v[t * hd + c] * 0.9f - 1.1f;
            if (t == 0u || t == 1u) {
                for (uint32_t d = 0; d < hd; ++d) k[t * hd + d] *= 2.5f; // attention sink
            }
            if (shift && (t % 17u == 0u)) {
                k[t * hd + 12u] *= 8.0f;
                v[t * hd + 20u] *= 5.0f;
            }
        }
        for (uint32_t t = 0; t < nqt; ++t) {
            for (uint32_t c = 0; c < 4u; ++c) q[t * hd + c] *= 0.25f;
            // Realistic Q outlier channel (tests X08 dual-component Q!)
            q[t * hd + 10u] *= 14.0f;
        }
    };
    gen_kv(q_cal, k_cal, v_cal, false);
    gen_kv(q_ev, k_ev, v_ev, dist_shift);

    std::vector<float> W(vocab * nh * hd);
    for (uint32_t v_i = 0; v_i < vocab; ++v_i) {
        for (uint32_t h = 0; h < nh; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                const float gain = (d < 16u) ? 2.5f : 1.0f;
                W[(v_i * nh + h) * hd + d] = nd(rng) * gain * (6.0f / std::sqrt(static_cast<float>(nh * hd)));
            }
        }
    }

    // Fit calibration stats strictly on k_cal / v_cal / W
    std::vector<float> k_mean(hd, 0.0f), v_mean(hd, 0.0f), v_rms(hd, 0.0f), v_sens(hd, 0.0f);
    for (uint32_t t = 0; t < 128u * nkv; ++t) {
        for (uint32_t d = 0; d < hd; ++d) {
            k_mean[d] += k_cal[t * hd + d];
            v_mean[d] += v_cal[t * hd + d];
            v_rms[d]  += v_cal[t * hd + d] * v_cal[t * hd + d];
        }
    }
    for (uint32_t d = 0; d < hd; ++d) {
        k_mean[d] /= static_cast<float>(128u * nkv);
        v_mean[d] /= static_cast<float>(128u * nkv);
        v_rms[d]   = std::sqrt(v_rms[d] / static_cast<float>(128u * nkv));
    }
    // X10 static V channel permutation sorted by calibrated channel RMS (groups outlier channels together!)
    std::vector<uint32_t> v_perm(hd);
    std::iota(v_perm.begin(), v_perm.end(), 0u);
    std::sort(v_perm.begin(), v_perm.end(), [&](uint32_t a, uint32_t b) { return v_rms[a] > v_rms[b]; });

    // Deterministic RHT signs
    std::vector<float> k_signs(hd), v_signs(hd);
    std::mt19937 srng(seed ^ 0x9E3779B9u);
    for (uint32_t d = 0; d < hd; ++d) {
        k_signs[d] = (srng() & 1u) ? 1.0f : -1.0f;
        v_signs[d] = (srng() & 1u) ? 1.0f : -1.0f;
    }

    std::vector<float> k_cal_c = k_cal;
    for (uint32_t t = 0; t < 128u * nkv; ++t)
        for (uint32_t d = 0; d < hd; ++d) k_cal_c[t * hd + d] -= k_mean[d];
    std::vector<float> tk_raw(hd), inv_tk_raw(hd), tk_cen(hd), inv_tk_cen(hd);
    si::kv_compute_kq_equalizer(k_cal.data(), q_cal.data(), 128u * nkv, 64u * nh, hd, 0.5f, 8.0f, tk_raw.data(), inv_tk_raw.data());
    si::kv_compute_kq_equalizer(k_cal_c.data(), q_cal.data(), 128u * nkv, 64u * nh, hd, 0.5f, 8.0f, tk_cen.data(), inv_tk_cen.data());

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

    std::vector<float> o_ref(q_ev.size());
    attn_fp16_ref(q_ev.data(), k_ev.data(), v_ev.data(), o_ref.data(), seq_q, seq_kv, nh, nkv, hd, scale, softcap);
    std::vector<std::vector<float>> ref_logits, cand_logits;
    project_logits(o_ref, W, seq_q, nh * hd, vocab, ref_logits);
    std::vector<int32_t> targets(seq_q);
    for (uint32_t t = 0; t < seq_q; ++t)
        targets[t] = static_cast<int32_t>(std::max_element(ref_logits[t].begin(), ref_logits[t].end()) - ref_logits[t].begin());

    const std::vector<EncoderOpts> configs = {
        {"0. Legacy FP32/HD + NV4_std (208 B)",  128u, false, false, false, false, 1.00f, 0u,   false, false, false, false, false, 1.00f, 0u,   false, 0u,  0u},
        {"C1. Ctrl FP32/64 + NV4_x05 (212 B)",    64u, false, false, false, false, 1.00f, 0u,   true,  false, false, false, false, 1.00f, 0u,   false, 0u,  0u},
        {"K0. Primary FP16/32 + NV4_x05 (212)",   32u, true,  false, false, false, 1.00f, 0u,   true,  false, false, false, false, 1.00f, 0u,   false, 0u,  0u},
        {"K1. Primary FP16/32 + SOAR-LS (212)",   32u, true,  false, false, false, 1.00f, 0u,   true,  true,  false, false, false, 1.00f, 0u,   false, 0u,  0u},
        {"C2. Ctrl FP16/16 + SOAR-LS (220 B)",    16u, true,  false, false, false, 1.00f, 0u,   true,  true,  false, false, false, 1.00f, 0u,   false, 0u,  0u},
        {"K2. Primary FP16/32 + SOAR-LS + T03",   32u, true,  false, true,  false, 1.00f, 0u,   true,  true,  false, false, false, 1.00f, 0u,   false, 0u,  0u},
        {"K3. Primary + SOAR+Sens46+T03+Cen",     32u, true,  true,  true,  true,  1.00f, 0u,   true,  true,  true,  true,  true,  1.00f, 0u,   false, 0u,  0u},
        {"K4. Primary + T01_V_H128 (rejected)",   32u, true,  false, false, false, 1.00f, 0u,   true,  true,  false, false, false, 1.00f, 128u, false, 0u,  0u},
        {"P0. Primary Prefill Q_i8 + P_u8",       32u, true,  false, false, false, 1.00f, 0u,   true,  true,  false, false, false, 1.00f, 0u,   false, 8u,  8u},
        {"P1. Primary Prefill Q_i15(X08)+P_u8",   32u, true,  false, false, false, 1.00f, 0u,   true,  true,  false, false, false, 1.00f, 0u,   false, 15u, 8u},
        {"P2. Primary Prefill Q_i15+P_u16(X09)",  32u, true,  false, false, false, 1.00f, 0u,   true,  true,  false, false, false, 1.00f, 0u,   false, 15u, 16u},
    };

    std::printf("\n=== %s (scale=%.4f, softcap=%.1f, shift=%d, 208 B/hd fixed) ===\n", title, scale, softcap, dist_shift ? 1 : 0);
    std::printf("%-36s | %9s | %9s | %9s | %9s | %7s | %6s | %7s\n",
                "Variant", "mean_kl", "p99_kl", "p999_kl", "max_kl", "PPL_rat", "Top-1", "vs_Base");
    std::printf("-------------------------------------+-----------+-----------+-----------+-----------+---------+--------+--------\n");

    double base_kl = 0.0;
    const std::size_t k_str = 64u + hd;
    const std::size_t v_str = 4u + (((hd + 15u) >> 4u) + 3u & ~3u) + (hd >> 1u);
    std::vector<uint8_t> ke(seq_kv * nkv * k_str), ve(seq_kv * nkv * v_str);
    std::vector<float> oc(q_ev.size());

    for (const auto& c : configs) {
        const float* use_tk = c.k_center ? tk_cen.data() : tk_raw.data();
        const float* use_inv_tk = c.k_center ? inv_tk_cen.data() : inv_tk_raw.data();
        encode_k_custom(k_ev.data(), ke.data(), seq_kv * nkv, hd, c, k_mean.data(), use_tk, k_signs.data());
        encode_v_custom(v_ev.data(), ve.data(), seq_kv * nkv, hd, c, v_mean.data(), v_sens.data(), v_signs.data(), v_perm.data());
        attn_direct_q8_nvfp4(q_ev.data(), ke.data(), ve.data(), oc.data(),
                             seq_q, seq_kv, nh, nkv, hd, scale, softcap, c,
                             k_mean.data(), use_inv_tk, v_mean.data(), k_signs.data(), v_signs.data(), v_perm.data());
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

void run_1m_splitk_numerical_floor() {
    // X13/X19: Verify 128-split FP32 hierarchical online-softmax reduction at 1,048,576 tokens vs FP64 single-pass oracle!
    constexpr uint32_t kSeqKv = 1048576u;
    constexpr uint32_t kSplits = 128u;
    constexpr uint32_t kHd = 128u;
    std::mt19937 rng(147147u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Deterministic synthetic logits: attention sink at t=0 (+18.0), distant needle at t=777,777 (+17.8), diffuse background N(0,1.5)
    std::vector<float> scores(kSeqKv);
    for (uint32_t t = 0; t < kSeqKv; ++t) scores[t] = nd(rng) * 1.5f;
    scores[0] = 18.0f;
    scores[777777] = 17.8f;

    // 16 distinct V prototypes hashed by (t & 15) so we test full 1M accumulation in <0.1s
    float v_proto[16][kHd];
    for (uint32_t p = 0; p < 16u; ++p)
        for (uint32_t d = 0; d < kHd; ++d) v_proto[p][d] = nd(rng) * 0.8f;

    // Exact FP64 single-pass oracle
    double max_d = -1e300;
    for (uint32_t t = 0; t < kSeqKv; ++t) max_d = std::max(max_d, static_cast<double>(scores[t]));
    double sum_d = 0.0;
    double out_ref[kHd] = {};
    for (uint32_t t = 0; t < kSeqKv; ++t) {
        const double w = std::exp(static_cast<double>(scores[t]) - max_d);
        sum_d += w;
        const float* vp = v_proto[t & 15u];
        for (uint32_t d = 0; d < kHd; ++d) out_ref[d] += w * static_cast<double>(vp[d]);
    }
    for (uint32_t d = 0; d < kHd; ++d) out_ref[d] /= sum_d;

    // 128-split FP32 hierarchical online-softmax reduction (exact mirror of CUDA/HIP Split-K!)
    std::vector<float> pm(kSplits), pl(kSplits);
    std::vector<float> po(kSplits * kHd, 0.0f);
    const uint32_t per_sp = (kSeqKv + kSplits - 1u) / kSplits;
    for (uint32_t sp = 0; sp < kSplits; ++sp) {
        const uint32_t t0 = sp * per_sp;
        const uint32_t t1 = std::min(kSeqKv, t0 + per_sp);
        float m = -3.402823466e+38f, l = 0.0f;
        float* acc = po.data() + sp * kHd;
        for (uint32_t t = t0; t < t1; ++t) {
            const float s = scores[t];
            const float m_new = std::max(m, s);
            const float alpha = (m > -1e30f) ? std::exp(m - m_new) : 0.0f;
            const float w = std::exp(s - m_new);
            l = l * alpha + w;
            const float* vp = v_proto[t & 15u];
            for (uint32_t d = 0; d < kHd; ++d) acc[d] = acc[d] * alpha + w * vp[d];
            m = m_new;
        }
        pm[sp] = m;
        pl[sp] = l;
    }
    float gm = -3.402823466e+38f;
    for (uint32_t sp = 0; sp < kSplits; ++sp) gm = std::max(gm, pm[sp]);
    float gl = 0.0f;
    float out_sp[kHd] = {};
    for (uint32_t sp = 0; sp < kSplits; ++sp) {
        const float sc = std::exp(pm[sp] - gm);
        gl += pl[sp] * sc;
        const float* acc = po.data() + sp * kHd;
        for (uint32_t d = 0; d < kHd; ++d) out_sp[d] += acc[d] * sc;
    }
    for (uint32_t d = 0; d < kHd; ++d) out_sp[d] /= gl;

    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (uint32_t d = 0; d < kHd; ++d) {
        const double diff = static_cast<double>(out_sp[d]) - out_ref[d];
        max_abs = std::max(max_abs, std::fabs(diff));
        num += diff * diff;
        den += out_ref[d] * out_ref[d];
    }
    std::printf("\n=== X13/X19 1M-Token 128-Split Hierarchical Reduction vs FP64 Oracle ===\n");
    std::printf("  seq_kv=%u splits=%u max_abs_err=%.3e rel_l2_err=%.3e (gl_rel_err=%.3e)\n",
                kSeqKv, kSplits, max_abs, std::sqrt(num / std::max(den, 1e-30)),
                std::fabs(static_cast<double>(gl) - sum_d) / sum_d);
}

} // namespace

int main() {
    run_regime("Regime A: Heavy K/V Outliers + Q Outlier + Sink (Standard Scaled)", 20260420u, 1.0f / std::sqrt(128.0f), 0.0f, false);
    run_regime("Regime B: Distribution-Shift Unseen 3x-8x Outliers (X17)", 20260421u, 1.0f / std::sqrt(128.0f), 0.0f, true);
    run_regime("Regime C: Gemma4-Style Unscaled Softcap (scale=1.0, cap=50)", 20260422u, 1.0f, 50.0f, false);
    run_1m_splitk_numerical_floor();
    return 0;
}
