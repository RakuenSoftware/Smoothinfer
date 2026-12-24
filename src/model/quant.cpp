#include "smoothinfer/quant.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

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

namespace {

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
