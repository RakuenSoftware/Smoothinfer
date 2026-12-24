#include "runtime/kv_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "smoothinfer/quant.h"

namespace si {

namespace {

inline bool is_pow2(uint32_t n) noexcept {
    return n >= 2u && (n & (n - 1u)) == 0u;
}

inline bool sign_bit(uint32_t d) noexcept {
    return ((kKvI4rSigns[(d >> 5) & 15u] >> (d & 31u)) & 1u) != 0u;
}

void fwht_inplace(float* v, uint32_t n) noexcept {
    for (uint32_t stride = 1u; stride < n; stride <<= 1u) {
        const uint32_t step = stride << 1u;
        for (uint32_t i = 0; i < n; i += step) {
            for (uint32_t j = 0; j < stride; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + stride];
                v[i + j]          = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
}

} // namespace

void kv_fwht_rotate(float* x, uint32_t n) noexcept {
    if (!is_pow2(n)) return;
    for (uint32_t i = 0; i < n; ++i) {
        if (sign_bit(i)) x[i] = -x[i];
    }
    fwht_inplace(x, n);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv_sqrt;
}

void kv_fwht_unrotate(float* y, uint32_t n) noexcept {
    if (!is_pow2(n)) return;
    fwht_inplace(y, n);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) {
        const float v = y[i] * inv_sqrt;
        y[i] = sign_bit(i) ? -v : v;
    }
}

void kv_encode_heads(KVDType dt, const float* src, uint8_t* dst,
                     uint32_t n_heads, uint32_t head_dim) noexcept {
    const std::size_t stride = kv_head_stride_bytes(dt, head_dim);
    if (dt == KVDType::F32) {
        std::memcpy(dst, src, static_cast<std::size_t>(n_heads) * stride);
        return;
    }
    if (dt == KVDType::F16) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            auto* dp = reinterpret_cast<uint16_t*>(dst + static_cast<std::size_t>(h) * stride);
            for (uint32_t d = 0; d < head_dim; ++d) {
                dp[d] = f32_to_f16(sp[d]);
            }
        }
        return;
    }
    if (dt == KVDType::I8) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            float amax = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) amax = std::max(amax, std::fabs(sp[d]));
            const float scale = amax / 127.0f;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            std::memcpy(dp, &scale, sizeof(float));
            auto* qs = reinterpret_cast<int8_t*>(dp + 4);
            for (uint32_t d = 0; d < head_dim; ++d) {
                qs[d] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(sp[d] * inv)), -127, 127));
            }
        }
        return;
    }
    // KVDType::I4R / KVDType::I6R — Smooth-Radiance FWHT-rotated 4-bit / 6-bit
    // with 16-candidate MSE-optimal scale search (exact r3d_kv_i4r.h cand<BITS>).
    const bool is_6bit = (dt == KVDType::I6R);
    const float q_min = is_6bit ? -32.0f : -8.0f;
    const float q_max = is_6bit ?  31.0f :  7.0f;
    const float s_max = is_6bit ? 2048.0f : 8192.0f;
    const std::size_t lo_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));

    std::vector<float> rot(head_dim);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * head_dim;
        std::memcpy(rot.data(), sp, static_cast<std::size_t>(head_dim) * sizeof(float));
        kv_fwht_rotate(rot.data(), head_dim);

        float amax = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) amax = std::max(amax, std::fabs(rot[d]));

        float best_s = 0.0f;
        float best_err = 0.0f;
        for (int c = 0; c < 16; ++c) {
            const float mult = is_6bit ? (static_cast<float>(128 - c) / 4032.0f)
                                       : (static_cast<float>(32 - c) / 240.0f);
            const float s = std::min(amax * mult, s_max);
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            float err = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {
                float diff = -rot[d];
                if (s > 0.0f) {
                    const float q = std::clamp(std::floor(rot[d] * inv), q_min, q_max);
                    diff = (q + 0.5f) * s - rot[d];
                }
                err += diff * diff;
            }
            if (c == 0 || err < best_err) {
                best_err = err;
                best_s = s;
            }
        }

        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);
        std::memcpy(dp, &best_s, sizeof(float));
        uint8_t* lo_p = dp + 4;
        uint8_t* hi_p = dp + 4 + lo_bytes;
        const float inv = (best_s > 0.0f) ? (1.0f / best_s) : 0.0f;
        const int bias = is_6bit ? 32 : 8;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const int q = (best_s > 0.0f)
                ? std::clamp<int>(static_cast<int>(std::floor(rot[d] * inv)), static_cast<int>(q_min), static_cast<int>(q_max))
                : 0;
            const uint32_t u = static_cast<uint32_t>(q + bias);
            lo_p[d >> 1] |= static_cast<uint8_t>((u & 0x0Fu) << ((d & 1u) * 4u));
            if (is_6bit) {
                hi_p[d >> 2] |= static_cast<uint8_t>(((u >> 4) & 0x03u) << ((d & 3u) * 2u));
            }
        }
    }
}

void kv_decode_head(KVDType dt, const uint8_t* src, float* dst,
                    uint32_t head_dim, bool unrotate_i4r) noexcept {
    if (dt == KVDType::F32) {
        std::memcpy(dst, src, static_cast<std::size_t>(head_dim) * sizeof(float));
        return;
    }
    if (dt == KVDType::F16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t d = 0; d < head_dim; ++d) dst[d] = f16_to_f32(hp[d]);
        return;
    }
    if (dt == KVDType::I8) {
        float scale = 0.0f;
        std::memcpy(&scale, src, sizeof(float));
        const auto* qs = reinterpret_cast<const int8_t*>(src + 4);
        for (uint32_t d = 0; d < head_dim; ++d) dst[d] = static_cast<float>(qs[d]) * scale;
        return;
    }
    // KVDType::I4R or KVDType::I6R
    float scale = 0.0f;
    std::memcpy(&scale, src, sizeof(float));
    const uint8_t* lo_p = src + 4;
    if (dt == KVDType::I4R) {
        for (uint32_t d = 0; d < head_dim; d += 2) {
            const uint8_t pk = lo_p[d >> 1];
            dst[d] = (static_cast<float>(pk & 0x0Fu) - 7.5f) * scale;
            if (d + 1 < head_dim) {
                dst[d + 1] = (static_cast<float>(pk >> 4) - 7.5f) * scale;
            }
        }
    } else {
        const std::size_t lo_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        const uint8_t* hi_p = src + 4 + lo_bytes;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const uint32_t lo4 = (lo_p[d >> 1] >> ((d & 1u) * 4u)) & 0x0Fu;
            const uint32_t hi2 = (hi_p[d >> 2] >> ((d & 3u) * 2u)) & 0x03u;
            dst[d] = (static_cast<float>(lo4 | (hi2 << 4u)) - 31.5f) * scale;
        }
    }
    if (unrotate_i4r) {
        kv_fwht_unrotate(dst, head_dim);
    }
}

} // namespace si
