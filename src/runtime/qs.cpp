#include "smoothinfer/qs.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace si {

std::string qs_format_plan_summary(const QsResolvedPlan& plan,
                                   std::string_view device_id,
                                   std::string_view backend_name) {
    char buf[384];
    std::snprintf(
        buf, sizeof(buf),
        "qs_plan dev=%.*s(%.*s) tier=%s kv=%s(%s) act=%s kv_arith=%s gemm_arith=%s packed_kv=%s mp_gemm=%s id=0x%08x",
        static_cast<int>(device_id.size()), device_id.data(),
        static_cast<int>(backend_name.size()), backend_name.data(),
        qs_tier_name(plan.requested_tier),
        kv_dtype_name(plan.effective_kv_dtype),
        qs_kv_codec_name(plan.kv_codec),
        qs_act_levels_name(plan.effective_act_levels),
        qs_arithmetic_name(plan.kv_arith),
        qs_arithmetic_name(plan.gemm_arith),
        plan.packed_kv_native ? "native" : "fallback",
        plan.multiplane_gemm_native ? "native" : "compat",
        plan.policy_id);
    return std::string(buf);
}

void qs_act_quantize_sm4_planes(const float* src,
                                uint32_t n,
                                uint32_t block_size,
                                uint32_t levels,
                                uint8_t* dst_nibbles,
                                float* dst_scales) noexcept {
    if (!src || !dst_nibbles || !dst_scales || n == 0u || block_size == 0u || (block_size & 1u) != 0u ||
        (n % block_size) != 0u) {
        return;
    }
    const uint32_t L = (levels >= 3u) ? 3u : ((levels == 2u) ? 2u : 1u);
    const uint32_t n_blocks = n / block_size;
    const uint32_t plane_bytes = n >> 1u;
    const uint32_t blk_bytes = block_size >> 1u;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint32_t base = b * block_size;
        // Stack buffer handles standard block sizes (16/32/64/128) with zero heap allocations.
        float res_stack[128];
        if (block_size <= 128u) {
            for (uint32_t i = 0u; i < block_size; ++i) {
                res_stack[i] = src[base + i];
            }
            for (uint32_t l = 0u; l < L; ++l) {
                float amax = 0.0f;
                for (uint32_t i = 0u; i < block_size; ++i) {
                    const float a = std::fabs(res_stack[i]);
                    if (a > amax) amax = a;
                }
                const float scale = (amax > 1e-30f) ? (amax / 7.0f) : 0.0f;
                const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                dst_scales[l * n_blocks + b] = scale;
                uint8_t* p_nib = dst_nibbles + l * plane_bytes + b * blk_bytes;
                for (uint32_t i = 0u; i < block_size; i += 2u) {
                    int32_t q0 = static_cast<int32_t>(std::lrintf(res_stack[i] * inv_scale));
                    int32_t q1 = static_cast<int32_t>(std::lrintf(res_stack[i + 1u] * inv_scale));
                    if (q0 > 7) q0 = 7; else if (q0 < -7) q0 = -7;
                    if (q1 > 7) q1 = 7; else if (q1 < -7) q1 = -7;
                    p_nib[i >> 1u] = qs_sm4_pack2(q0, q1);
                    res_stack[i]      -= static_cast<float>(q0) * scale;
                    res_stack[i + 1u] -= static_cast<float>(q1) * scale;
                }
            }
        } else {
            // Fallback for arbitrarily large blocks without heap allocation: recompute residual per plane.
            for (uint32_t l = 0u; l < L; ++l) {
                float amax = 0.0f;
                for (uint32_t i = 0u; i < block_size; ++i) {
                    float v = src[base + i];
                    for (uint32_t pl = 0u; pl < l; ++pl) {
                        const uint8_t pk = dst_nibbles[pl * plane_bytes + b * blk_bytes + (i >> 1u)];
                        const uint8_t nib = (i & 1u) ? static_cast<uint8_t>(pk >> 4u)
                                                     : static_cast<uint8_t>(pk & 0x0Fu);
                        v -= static_cast<float>(qs_sm4_decode(nib)) * dst_scales[pl * n_blocks + b];
                    }
                    const float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                const float scale = (amax > 1e-30f) ? (amax / 7.0f) : 0.0f;
                const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                dst_scales[l * n_blocks + b] = scale;
                uint8_t* p_nib = dst_nibbles + l * plane_bytes + b * blk_bytes;
                for (uint32_t i = 0u; i < block_size; i += 2u) {
                    float v0 = src[base + i];
                    float v1 = src[base + i + 1u];
                    for (uint32_t pl = 0u; pl < l; ++pl) {
                        int32_t pq0 = 0, pq1 = 0;
                        qs_sm4_unpack2(dst_nibbles[pl * plane_bytes + b * blk_bytes + (i >> 1u)], pq0, pq1);
                        const float ps = dst_scales[pl * n_blocks + b];
                        v0 -= static_cast<float>(pq0) * ps;
                        v1 -= static_cast<float>(pq1) * ps;
                    }
                    int32_t q0 = static_cast<int32_t>(std::lrintf(v0 * inv_scale));
                    int32_t q1 = static_cast<int32_t>(std::lrintf(v1 * inv_scale));
                    if (q0 > 7) q0 = 7; else if (q0 < -7) q0 = -7;
                    if (q1 > 7) q1 = 7; else if (q1 < -7) q1 = -7;
                    p_nib[i >> 1u] = qs_sm4_pack2(q0, q1);
                }
            }
        }
    }
}

void qs_act_dequantize_sm4_planes(const uint8_t* src_nibbles,
                                  const float* src_scales,
                                  uint32_t n,
                                  uint32_t block_size,
                                  uint32_t levels,
                                  float* dst) noexcept {
    if (!src_nibbles || !src_scales || !dst || n == 0u || block_size == 0u || (block_size & 1u) != 0u ||
        (n % block_size) != 0u) {
        return;
    }
    const uint32_t L = (levels >= 3u) ? 3u : ((levels == 2u) ? 2u : 1u);
    const uint32_t n_blocks = n / block_size;
    const uint32_t plane_bytes = n >> 1u;
    const uint32_t blk_bytes = block_size >> 1u;

    std::memset(dst, 0, static_cast<std::size_t>(n) * sizeof(float));
    for (uint32_t l = 0u; l < L; ++l) {
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const float scale = src_scales[l * n_blocks + b];
            if (scale == 0.0f) continue;
            const uint8_t* p_nib = src_nibbles + l * plane_bytes + b * blk_bytes;
            float* out = dst + b * block_size;
            for (uint32_t i = 0u; i < block_size; i += 2u) {
                int32_t q0 = 0, q1 = 0;
                qs_sm4_unpack2(p_nib[i >> 1u], q0, q1);
                out[i]      += static_cast<float>(q0) * scale;
                out[i + 1u] += static_cast<float>(q1) * scale;
            }
        }
    }
}

float qs_act_dot_sm4_planes_f32(const uint8_t* a_nibbles,
                                const float* a_scales,
                                const float* b,
                                uint32_t n,
                                uint32_t block_size,
                                uint32_t levels) noexcept {
    if (!a_nibbles || !a_scales || !b || n == 0u || block_size == 0u || (block_size & 1u) != 0u ||
        (n % block_size) != 0u) {
        return 0.0f;
    }
    const uint32_t L = (levels >= 3u) ? 3u : ((levels == 2u) ? 2u : 1u);
    const uint32_t n_blocks = n / block_size;
    const uint32_t plane_bytes = n >> 1u;
    const uint32_t blk_bytes = block_size >> 1u;

    double total = 0.0;
    for (uint32_t l = 0u; l < L; ++l) {
        for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
            const float scale = a_scales[l * n_blocks + blk];
            if (scale == 0.0f) continue;
            const uint8_t* p_nib = a_nibbles + l * plane_bytes + blk * blk_bytes;
            const float* bp = b + blk * block_size;
            double acc = 0.0;
            for (uint32_t i = 0u; i < block_size; i += 2u) {
                int32_t q0 = 0, q1 = 0;
                qs_sm4_unpack2(p_nib[i >> 1u], q0, q1);
                acc += static_cast<double>(q0) * static_cast<double>(bp[i]) +
                       static_cast<double>(q1) * static_cast<double>(bp[i + 1u]);
            }
            total += acc * static_cast<double>(scale);
        }
    }
    return static_cast<float>(total);
}

} // namespace si
