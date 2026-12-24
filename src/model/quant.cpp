#include "smoothinfer/quant.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace si {

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            float v = static_cast<float>(frac) * (1.0f / 16777216.0f);  // 2^-24
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}

uint16_t f32_to_f16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        frac = (frac | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((frac + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (frac ? 0x0200u : 0u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                                 ((frac + 0x00001000u) >> 13));
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

uint16_t f32_to_bf16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

float fp8_e4m3_to_f32(uint8_t v) noexcept {
    const bool neg = (v & 0x80u) != 0;
    const uint32_t exp = (v >> 3) & 0x0Fu;
    const uint32_t mant = v & 0x07u;
    if (exp == 15 && mant == 7) return std::numeric_limits<float>::quiet_NaN();
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return neg ? -val : val;
}

uint8_t f32_to_fp8_e4m3(float f) noexcept {
    if (std::isnan(f)) return 0x7Fu;
    const uint8_t sign = std::signbit(f) ? 0x80u : 0x00u;
    float ax = std::fabs(f);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    int exp_unb = 0;
    float m = std::frexp(ax, &exp_unb);
    int e = exp_unb - 1 + 7;
    if (e <= 0) {
        const int mant = std::clamp(static_cast<int>(std::lround(std::ldexp(ax, 9))), 0, 7);
        return static_cast<uint8_t>(sign | mant);
    }
    int mant = static_cast<int>(std::lround((m * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) {
        mant = 0;
        ++e;
    }
    if (e >= 15 && mant >= 7) {
        e = 15;
        mant = 6;
    }
    return static_cast<uint8_t>(sign | ((e & 0x0F) << 3) | (mant & 0x07));
}

namespace {

constexpr float kFp4E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float e8m0_to_f32(uint8_t e) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(e) << 23);
}

inline uint8_t nearest_fp4_e2m1(float v) noexcept {
    uint8_t best = 0;
    float best_d = 1e30f;
    for (uint8_t i = 0; i < 16; ++i) {
        const float d = std::fabs(v - kFp4E2M1[i]);
        if (d < best_d) {
            best_d = d;
            best = i;
        }
    }
    return best;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

} // namespace

bool dequantize_row(DType dt, const void* src, float* dst, uint32_t k) noexcept {
    switch (dt) {
        case DType::F32:
            std::memcpy(dst, src, static_cast<std::size_t>(k) * sizeof(float));
            return true;

        case DType::F16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < k; ++i) dst[i] = f16_to_f32(p[i]);
            return true;
        }

        case DType::BF16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < k; ++i) dst[i] = bf16_to_f32(p[i]);
            return true;
        }

        case DType::Q4_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ4_0*>(src);
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = blks[b].qs[j];
                    out[j]      = static_cast<float>(static_cast<int>(v & 0x0Fu) - 8) * d;
                    out[j + 16] = static_cast<float>(static_cast<int>(v >> 4) - 8) * d;
                }
            }
            return true;
        }

        case DType::Q8_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ8_0*>(src);
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                float* out = dst + b * 32;
                for (int j = 0; j < 32; ++j) {
                    out[j] = static_cast<float>(blks[b].qs[j]) * d;
                }
            }
            return true;
        }

        case DType::Q4_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ4_K*>(src);
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* q = blks[b].qs;
                float* out = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        out[j + l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
                        out[j + l + 32] = d2 * static_cast<float>(q[l] >> 4) - min2;
                    }
                    q += 32;
                    is += 2;
                }
            }
            return true;
        }

        case DType::Q5_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ5_K*>(src);
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* ql = blks[b].qs;
                const uint8_t* qh = blks[b].qh;
                float* out = dst + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        out[j + l]      = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1;
                        out[j + l + 32] = d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - min2;
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return true;
        }

        case DType::FP8_E4M3: {
            const auto* p = static_cast<const uint8_t*>(src);
            for (uint32_t i = 0; i < k; ++i) dst[i] = fp8_e4m3_to_f32(p[i]);
            return true;
        }

        case DType::MXFP4: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockMXFP4*>(src);
            for (uint32_t b = 0; b < nb; ++b) {
                const float sc = e8m0_to_f32(blks[b].e);
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t pk = blks[b].qs[j];
                    out[2 * j]     = kFp4E2M1[pk & 0x0Fu] * sc;
                    out[2 * j + 1] = kFp4E2M1[pk >> 4]    * sc;
                }
            }
            return true;
        }

        case DType::Q6_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ6_K*>(src);
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const uint8_t* ql = blks[b].ql;
                const uint8_t* qh = blks[b].qh;
                const int8_t* sc = blks[b].scales;
                float* out = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>(((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        const int8_t q3 = static_cast<int8_t>(((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                        const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
                        out[n + l + 0]  = d * sc[is + 0] * q1;
                        out[n + l + 32] = d * sc[is + 2] * q2;
                        out[n + l + 64] = d * sc[is + 4] * q3;
                        out[n + l + 96] = d * sc[is + 6] * q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }

        default:
            return false;
    }
}

void quantize_row_q8_0(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32;
    auto* blks = static_cast<BlockQ8_0*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        blks[b].d = f32_to_f16(d);
        for (int j = 0; j < 32; ++j) {
            const int v = static_cast<int>(std::lround(x[j] * id));
            blks[b].qs[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

void quantize_row_q4_0(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32;
    auto* blks = static_cast<BlockQ4_0*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) {
                amax = av;
                maxv = x[j];
            }
        }
        const float d = maxv / -8.0f;
        const float id = d != 0.0f ? (1.0f / d) : 0.0f;
        blks[b].d = f32_to_f16(d);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::lround(x[j] * id + 8.0f)), 0, 15);
            const int q1 = std::clamp(static_cast<int>(std::lround(x[j + 16] * id + 8.0f)), 0, 15);
            blks[b].qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void quantize_row_q4_k(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 256;
    auto* blks = static_cast<BlockQ4_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        std::memset(&blks[b], 0, sizeof(BlockQ4_K));
        const float* x = src + b * 256;
        float sub_scales[8], sub_mins[8];
        float max_sc = 0.0f, max_min = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float mn = x[s * 32], mx = x[s * 32];
            for (int l = 1; l < 32; ++l) {
                mn = std::min(mn, x[s * 32 + l]);
                mx = std::max(mx, x[s * 32 + l]);
            }
            const float m_pos = std::max(0.0f, -mn);
            const float sc = (mx + m_pos) / 15.0f;
            sub_scales[s] = sc;
            sub_mins[s] = m_pos;
            max_sc = std::max(max_sc, sc);
            max_min = std::max(max_min, m_pos);
        }
        const float d = max_sc / 63.0f;
        const float dmin = max_min / 63.0f;
        blks[b].d = f32_to_f16(d);
        blks[b].dmin = f32_to_f16(dmin);
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        const float im = dmin > 0.0f ? (1.0f / dmin) : 0.0f;

        uint8_t sc_q[8], mn_q[8];
        for (int s = 0; s < 8; ++s) {
            sc_q[s] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_scales[s] * id)), 0, 63));
            mn_q[s] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_mins[s] * im)), 0, 63));
        }
        for (int j = 0; j < 4; ++j) {
            blks[b].scales[j] = sc_q[j] | static_cast<uint8_t>((sc_q[j + 4] >> 4) << 6);
            blks[b].scales[j + 4] = mn_q[j] | static_cast<uint8_t>((mn_q[j + 4] >> 4) << 6);
            blks[b].scales[j + 8] = (sc_q[j + 4] & 0x0Fu) | static_cast<uint8_t>((mn_q[j + 4] & 0x0Fu) << 4);
        }
        for (int s = 0; s < 8; s += 2) {
            const float d1 = f16_to_f32(blks[b].d) * sc_q[s];
            const float m1 = f16_to_f32(blks[b].dmin) * mn_q[s];
            const float d2 = f16_to_f32(blks[b].d) * sc_q[s + 1];
            const float m2 = f16_to_f32(blks[b].dmin) * mn_q[s + 1];
            const float id1 = d1 > 0.0f ? (1.0f / d1) : 0.0f;
            const float id2 = d2 > 0.0f ? (1.0f / d2) : 0.0f;
            uint8_t* qout = blks[b].qs + (s / 2) * 32;
            for (int l = 0; l < 32; ++l) {
                const int q0 = std::clamp<int>(static_cast<int>(std::lround((x[s * 32 + l] + m1) * id1)), 0, 15);
                const int q1 = std::clamp<int>(static_cast<int>(std::lround((x[(s + 1) * 32 + l] + m2) * id2)), 0, 15);
                qout[l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

void quantize_row_q6_k(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 256;
    auto* blks = static_cast<BlockQ6_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        std::memset(&blks[b], 0, sizeof(BlockQ6_K));
        const float* x = src + b * 256;
        float sub_sc[16];
        float max_sc = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[s * 16 + l]));
            sub_sc[s] = amax / 31.0f;
            max_sc = std::max(max_sc, sub_sc[s]);
        }
        const float d = max_sc / 127.0f;
        blks[b].d = f32_to_f16(d);
        const float d_eff = f16_to_f32(blks[b].d);
        const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
        int8_t sc_q[16];
        for (int s = 0; s < 16; ++s) {
            sc_q[s] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_sc[s] * id)), 0, 127));
            blks[b].scales[s] = sc_q[s];
        }
        uint8_t q6[256];
        for (int s = 0; s < 16; ++s) {
            const float step = d_eff * sc_q[s];
            const float istep = step > 0.0f ? (1.0f / step) : 0.0f;
            for (int l = 0; l < 16; ++l) {
                const int v = std::clamp<int>(static_cast<int>(std::lround(x[s * 16 + l] * istep)) + 32, 0, 63);
                q6[s * 16 + l] = static_cast<uint8_t>(v);
            }
        }
        for (int n = 0; n < 256; n += 128) {
            uint8_t* ql = blks[b].ql + (n / 2);
            uint8_t* qh = blks[b].qh + (n / 4);
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = q6[n + l + 0];
                const uint8_t q2 = q6[n + l + 32];
                const uint8_t q3 = q6[n + l + 64];
                const uint8_t q4 = q6[n + l + 96];
                ql[l + 0]  = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                qh[l]      = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                                  (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
            }
        }
    }
}

void quantize_row_mxfp4(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32;
    auto* blks = static_cast<BlockMXFP4*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        int exp_unb = 0;
        if (amax > 0.0f) (void)std::frexp(amax / 6.0f, &exp_unb);
        const uint8_t e = static_cast<uint8_t>(std::clamp(exp_unb + 127, 1, 254));
        blks[b].e = e;
        const float inv_sc = 1.0f / e8m0_to_f32(e);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q0 = nearest_fp4_e2m1(x[2 * j] * inv_sc);
            const uint8_t q1 = nearest_fp4_e2m1(x[2 * j + 1] * inv_sc);
            blks[b].qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

float vec_dot_quant_f32(DType b_dt, const float* a, const void* b_row, uint32_t k) noexcept {
    switch (b_dt) {
        case DType::F32: {
            const auto* b = static_cast<const float*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * b[i];
            return sum;
        }
        case DType::F16: {
            const auto* b = static_cast<const uint16_t*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * f16_to_f32(b[i]);
            return sum;
        }
        case DType::BF16: {
            const auto* b = static_cast<const uint16_t*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * bf16_to_f32(b[i]);
            return sum;
        }
        case DType::Q8_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ8_0*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float* ab = a + b * 32;
                float s = 0.0f;
                for (int j = 0; j < 32; ++j) s += ab[j] * static_cast<float>(blks[b].qs[j]);
                total += s * d;
            }
            return total;
        }
        case DType::Q4_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ4_0*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float* ab = a + b * 32;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = blks[b].qs[j];
                    s += ab[j]      * static_cast<float>(static_cast<int>(v & 0x0Fu) - 8);
                    s += ab[j + 16] * static_cast<float>(static_cast<int>(v >> 4) - 8);
                }
                total += s * d;
            }
            return total;
        }
        case DType::Q4_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ4_K*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* q = blks[b].qs;
                const float* ab = a + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        total += ab[j + l]      * (d1 * static_cast<float>(q[l] & 0x0Fu) - min1);
                        total += ab[j + l + 32] * (d2 * static_cast<float>(q[l] >> 4) - min2);
                    }
                    q += 32;
                    is += 2;
                }
            }
            return total;
        }
        case DType::Q5_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ5_K*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* ql = blks[b].qs;
                const uint8_t* qh = blks[b].qh;
                const float* ab = a + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        total += ab[j + l]      * (d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1);
                        total += ab[j + l + 32] * (d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - min2);
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return total;
        }
        case DType::FP8_E4M3: {
            const auto* p = static_cast<const uint8_t*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * fp8_e4m3_to_f32(p[i]);
            return sum;
        }
        case DType::MXFP4: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockMXFP4*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float sc = e8m0_to_f32(blks[b].e);
                const float* ab = a + b * 32;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t pk = blks[b].qs[j];
                    s += ab[2 * j]     * kFp4E2M1[pk & 0x0Fu];
                    s += ab[2 * j + 1] * kFp4E2M1[pk >> 4];
                }
                total += s * sc;
            }
            return total;
        }
        case DType::Q6_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ6_K*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const uint8_t* ql = blks[b].ql;
                const uint8_t* qh = blks[b].qh;
                const int8_t* sc = blks[b].scales;
                const float* ab = a + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>(((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        const int8_t q3 = static_cast<int8_t>(((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                        const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
                        total += ab[n + l + 0]  * (d * sc[is + 0] * q1);
                        total += ab[n + l + 32] * (d * sc[is + 2] * q2);
                        total += ab[n + l + 64] * (d * sc[is + 4] * q3);
                        total += ab[n + l + 96] * (d * sc[is + 6] * q4);
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return total;
        }
        default:
            return 0.0f;
    }
}

} // namespace si
