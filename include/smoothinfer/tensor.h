#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace si {

enum class DType : uint32_t {
    F32 = 0,
    F16,
    BF16,
    I8,
    I32,
    FP8_E4M3,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_NL,
    IQ4_XS,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ1_S,
    IQ1_M,
    MXFP4,
    MXFP8,
    NVFP4,
    NVFP4_SPLIT,
};

inline const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::F32:      return "f32";
        case DType::F16:      return "f16";
        case DType::BF16:     return "bf16";
        case DType::I8:       return "i8";
        case DType::I32:      return "i32";
        case DType::FP8_E4M3: return "fp8_e4m3";
        case DType::Q4_0:     return "q4_0";
        case DType::Q4_1:     return "q4_1";
        case DType::Q5_0:     return "q5_0";
        case DType::Q5_1:     return "q5_1";
        case DType::Q8_0:     return "q8_0";
        case DType::Q2_K:     return "q2_k";
        case DType::Q3_K:     return "q3_k";
        case DType::Q4_K:     return "q4_k";
        case DType::Q5_K:     return "q5_k";
        case DType::Q6_K:     return "q6_k";
        case DType::IQ4_NL:   return "iq4_nl";
        case DType::IQ4_XS:   return "iq4_xs";
        case DType::IQ2_XXS:  return "iq2_xxs";
        case DType::IQ2_XS:   return "iq2_xs";
        case DType::IQ2_S:    return "iq2_s";
        case DType::IQ3_XXS:  return "iq3_xxs";
        case DType::IQ3_S:    return "iq3_s";
        case DType::IQ1_S:    return "iq1_s";
        case DType::IQ1_M:    return "iq1_m";
        case DType::MXFP4:       return "mxfp4";
        case DType::MXFP8:       return "mxfp8";
        case DType::NVFP4:       return "nvfp4";
        case DType::NVFP4_SPLIT: return "nvfp4_split";
    }
    return "unknown";
}

inline constexpr std::size_t dtype_block_elements(DType dt) noexcept {
    switch (dt) {
        case DType::F32:
        case DType::F16:
        case DType::BF16:
        case DType::I8:
        case DType::I32:
        case DType::FP8_E4M3:
            return 1;
        case DType::Q4_0:
        case DType::Q4_1:
        case DType::Q5_0:
        case DType::Q5_1:
        case DType::Q8_0:
        case DType::IQ4_NL:
        case DType::MXFP4:
        case DType::MXFP8:
            return 32;
        case DType::NVFP4:
            return 64;
        case DType::NVFP4_SPLIT:
            return 16;
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::IQ4_XS:
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::IQ3_XXS:
        case DType::IQ3_S:
        case DType::IQ1_S:
        case DType::IQ1_M:
            return 256;
    }
    return 1;
}

inline constexpr std::size_t dtype_block_bytes(DType dt) noexcept {
    switch (dt) {
        case DType::F32:      return 4;
        case DType::F16:      return 2;
        case DType::BF16:     return 2;
        case DType::I8:       return 1;
        case DType::I32:      return 4;
        case DType::FP8_E4M3: return 1;
        case DType::Q4_0:     return 18;
        case DType::Q4_1:     return 20;
        case DType::Q5_0:     return 22;
        case DType::Q5_1:     return 24;
        case DType::Q8_0:     return 34;
        case DType::IQ4_NL:   return 18;
        case DType::MXFP4:       return 17;
        case DType::MXFP8:       return 33;
        case DType::NVFP4:       return 40;
        case DType::NVFP4_SPLIT: return 9;
        case DType::Q2_K:     return 84;
        case DType::Q3_K:     return 110;
        case DType::Q4_K:     return 144;
        case DType::Q5_K:     return 176;
        case DType::Q6_K:     return 210;
        case DType::IQ4_XS:   return 136;
        case DType::IQ2_XXS:  return 66;
        case DType::IQ2_XS:   return 74;
        case DType::IQ2_S:    return 82;
        case DType::IQ3_XXS:  return 98;
        case DType::IQ3_S:    return 110;
        case DType::IQ1_S:    return 50;
        case DType::IQ1_M:    return 56;
    }
    return 0;
}

inline constexpr std::size_t dtype_nbytes(DType dt, std::size_t numel) noexcept {
    const std::size_t blk_el = dtype_block_elements(dt);
    const std::size_t blk_sz = dtype_block_bytes(dt);
    return ((numel + blk_el - 1) / blk_el) * blk_sz;
}

// KV-cache storage quantization modes (adapted from Smooth-Radiance r3d_kv_i4r + Blackwell NVFP4):
//   F32:   32-bit float (1.0x memory)
//   F16:   IEEE float16 (2.0x savings)
//   I8:    per-head symmetric int8 with float scale (4 + aligned(head_dim) bytes, ~3.9x savings)
//   I4R:   FWHT-rotated 4-bit per-head with MSE-optimal scale (4 + aligned(head_dim/2) bytes, ~7.5x savings)
//   I6R:   FWHT-rotated 6-bit per-head with MSE-optimal scale (4 + aligned(hd/2) + aligned(hd/4), ~5.1x savings)
//   NVFP4: FP4 E2M1 with per-16-elem FP8 E4M3 micro-scales + per-head FP32 scale (~6.7x savings, zero FWHT!)
//   FP8:   FP8 E4M3FN with per-head FP32 scale (4 + aligned(hd) bytes, ~3.9x savings, direct FP8/INT8 TC!)
//   MXFP8: OCP MXFP8 E4M3FN with per-32-elem UE8M0 scales (aligned(hd/32) + aligned(hd), ~3.9x savings)
//   MXFP4: OCP MXFP4 E2M1 with per-32-elem UE8M0 scales (aligned(hd/32) + aligned(hd/2), ~7.5x savings)
//   Q8_NVFP4:  Mixed KV (PR #147): planar FP16-per-32 Q8_0 K (136 B @ d=128) + NVFP4 X05/SOAR-LS V (76 B @ d=128) = 212 B/head/tok
//   F16_NVFP4: Mixed KV (QS4): IEEE FP16 K (256 B @ d=128, zero K quant error) + NVFP4 SOAR-LS v2 V (76 B @ d=128) = 332 B/head/tok
enum class KVDType : uint32_t {
    F32            = 0,
    F16            = 1,
    I8             = 2,
    I4R            = 3,
    I6R            = 4,
    NVFP4          = 5,
    FP8            = 6,
    MXFP8          = 7,
    MXFP4          = 8,
    Q8_NVFP4       = 9,
    F16_NVFP4      = 10,
    Q8_INT4_2P     = 11, // Explicit 2P: Q8_0 K (136B) + Shared-2P Signed-Mag INT4 V (140B, bijective R=15) = 276 B/hd
    F16_INT4_2P    = 12, // Explicit 2P: F16  K (256B) + Shared-2P Signed-Mag INT4 V (140B, bijective R=15) = 396 B/hd
    Q8_INT4_J2P    = 13, // Explicit J2P: Q8_0 K (136B) + Joint-2P  Signed-Mag INT4 V (148B, indep s0/s1) = 284 B/hd
    F16_INT4_J2P   = 14, // Explicit J2P: F16  K (256B) + Joint-2P  Signed-Mag INT4 V (148B, indep s0/s1) = 404 B/hd
    Q8_INT4        = 15, // Canonical qs4:  Q8_0 K (136B) + Single-Plane Affine Signed-Mag INT4 V (84B) = 220 B/hd
    F16_INT4       = 16, // Explicit 16/4:  F16  K (256B) + Single-Plane Affine Signed-Mag INT4 V (84B) = 340 B/hd
    Q8_INT5        = 17, // Canonical qs5:  Q8_0 K (136B) + TightAff lo4+hi1 INT5 V (100B) = 236 B/hd
    Q8_INT6        = 18, // Canonical qs6:  Q8_0 K (136B) + TightAff lo4+hi2 INT6 V (116B, beats I8 KLD) = 252 B/hd
    Q8_INT8        = 19, // Canonical qs8:  Q8_0 K (136B) + Planar block-32 Q8_0 INT8 V (136B) = 272 B/hd
    F16_INT8       = 20, // Canonical qs16: F16  K (256B) + Planar block-32 Q8_0 INT8 V (136B) = 392 B/hd
    K4_INT4        = 21, // Canonical sk4: Paged-32 per-channel INT6 K (112B/hd) + RHT-32 sym block-32 INT4 V (72B/hd)  = 184 B/hd
    K5_INT5        = 22, // Canonical sk5: Paged-32 per-channel INT6 K (112B/hd) + RHT-32 sym block-32 INT5 V (88B/hd)  = 200 B/hd
    K6_INT6        = 23, // Canonical sk6: Paged-32 per-channel INT6 K (112B/hd) + RHT-32 sym block-32 INT6 V (104B/hd) = 216 B/hd
};

inline constexpr const char* kv_dtype_name(KVDType dt) noexcept {
    switch (dt) {
        case KVDType::F32:            return "f32";
        case KVDType::F16:            return "f16";
        case KVDType::I8:             return "i8";
        case KVDType::I4R:            return "i4r";
        case KVDType::I6R:            return "i6r";
        case KVDType::NVFP4:          return "nvfp4";
        case KVDType::FP8:            return "fp8";
        case KVDType::MXFP8:          return "mxfp8";
        case KVDType::MXFP4:          return "mxfp4";
        case KVDType::Q8_NVFP4:       return "q8-nvfp4";
        case KVDType::F16_NVFP4:      return "f16-nvfp4";
        case KVDType::Q8_INT4_2P:     return "q8-int4-2p";
        case KVDType::F16_INT4_2P:    return "f16-int4-2p";
        case KVDType::Q8_INT4_J2P:    return "q8-int4-j2p";
        case KVDType::F16_INT4_J2P:   return "f16-int4-j2p";
        case KVDType::Q8_INT4:        return "q8-int4";
        case KVDType::F16_INT4:       return "f16-int4";
        case KVDType::Q8_INT5:        return "q8-int5";
        case KVDType::Q8_INT6:        return "q8-int6";
        case KVDType::Q8_INT8:        return "q8-int8";
        case KVDType::F16_INT8:       return "f16-int8";
        case KVDType::K4_INT4:        return "sk4";
        case KVDType::K5_INT5:        return "sk5";
        case KVDType::K6_INT6:        return "sk6";
    }
    return "unknown";
}

// Activation quantization policy for native W8A8 SmoothQuant linear GEMM (HAL ABI v7).
enum class W8A8ActMode : uint8_t {
    None = 0,            // Not a native W8A8 tensor (legacy raw I8 / float fallback)
    DynamicPerToken = 1, // Quantize each row of A[M, K] by max(|A[m,:]|) / 127.0f
    StaticPerTensor = 2, // Quantize A[M, K] using fixed a_static_scale (> 0)
};

inline uint32_t w8a8_scale_policy_id(W8A8ActMode mode, float static_scale) noexcept {
    if (mode == W8A8ActMode::None) return 0u;
    if (mode == W8A8ActMode::DynamicPerToken) return 1u;
    uint32_t bits = 0u;
    static_assert(sizeof(bits) == sizeof(static_scale));
    __builtin_memcpy(&bits, &static_scale, sizeof(bits));
    const uint32_t h = bits ^ 0x9e3779b9u;
    return (h <= 1u) ? (h + 2u) : h;
}

inline constexpr bool kv_dtype_is_int4_1p(KVDType dt) noexcept {
    return dt == KVDType::Q8_INT4 || dt == KVDType::F16_INT4;
}

inline constexpr bool kv_dtype_is_int4_2p(KVDType dt) noexcept {
    return dt == KVDType::Q8_INT4_2P || dt == KVDType::F16_INT4_2P ||
           dt == KVDType::Q8_INT4_J2P || dt == KVDType::F16_INT4_J2P;
}

inline constexpr bool kv_dtype_is_int4(KVDType dt) noexcept {
    return kv_dtype_is_int4_1p(dt) || kv_dtype_is_int4_2p(dt);
}

inline constexpr bool kv_dtype_is_int4_j2p(KVDType dt) noexcept {
    return dt == KVDType::Q8_INT4_J2P || dt == KVDType::F16_INT4_J2P;
}

inline constexpr bool kv_dtype_is_int56(KVDType dt) noexcept {
    return dt == KVDType::Q8_INT5 || dt == KVDType::Q8_INT6;
}

inline constexpr bool kv_dtype_is_q8_blk32_v(KVDType dt) noexcept {
    return dt == KVDType::Q8_INT8 || dt == KVDType::F16_INT8;
}

inline constexpr uint32_t kKvKpcPageTokens = 32u;

inline constexpr bool kv_dtype_is_kpc(KVDType dt) noexcept {
    return dt == KVDType::K4_INT4 || dt == KVDType::K5_INT5 || dt == KVDType::K6_INT6;
}

// All sk tiers (sk4/sk5/sk6) use 6-bit per-channel paged-32 K (112 B/hd) with Page-0 BOS sink isolation
// (token 0 occupies Page 0 alone -> exact FP16 zp with sc=0; tokens 1..32 occupy Page 1, etc.),
// while V varies across 4/5/6-bit RHT-32 symmetric block-32 (72/88/104 B/hd -> 184/200/216 B/hd total).
inline constexpr uint32_t kv_kpc_k_bits(KVDType dt) noexcept {
    return kv_dtype_is_kpc(dt) ? 6u : 0u;
}

inline constexpr uint32_t kv_kpc_v_bits(KVDType dt) noexcept {
    if (dt == KVDType::K4_INT4) return 4u;
    if (dt == KVDType::K5_INT5) return 5u;
    if (dt == KVDType::K6_INT6) return 6u;
    return 0u;
}

inline constexpr uint32_t kv_kpc_bits(KVDType dt) noexcept { return kv_kpc_v_bits(dt); }

inline constexpr uint32_t kv_kpc_tok_page(uint32_t tok) noexcept {
    return (tok == 0u) ? 0u : (((tok - 1u) >> 5u) + 1u);
}

inline constexpr uint32_t kv_kpc_tok_slot(uint32_t tok) noexcept {
    return (tok == 0u) ? 0u : ((tok - 1u) & 31u);
}

inline constexpr uint32_t kv_kpc_page_t0(uint32_t pg) noexcept {
    return (pg == 0u) ? 0u : (((pg - 1u) << 5u) + 1u);
}

inline constexpr uint32_t kv_kpc_page_len(uint32_t pg) noexcept {
    return (pg == 0u) ? 1u : 32u;
}

inline constexpr uint32_t kv_kpc_num_pages(uint32_t seq_len) noexcept {
    return (seq_len == 0u) ? 0u : (((seq_len + 30u) >> 5u) + 1u);
}

inline constexpr bool kv_dtype_is_qs_int(KVDType dt) noexcept {
    return kv_dtype_is_int4(dt) || kv_dtype_is_int56(dt) || kv_dtype_is_q8_blk32_v(dt) || kv_dtype_is_kpc(dt);
}

inline constexpr bool kv_dtype_is_fp_micro(KVDType dt) noexcept {
    return dt == KVDType::NVFP4 || dt == KVDType::FP8 || dt == KVDType::MXFP8 ||
           dt == KVDType::MXFP4 || dt == KVDType::Q8_NVFP4 || dt == KVDType::F16_NVFP4 ||
           kv_dtype_is_qs_int(dt);
}

inline constexpr KVDType kv_k_dtype(KVDType dt) noexcept {
    if (dt == KVDType::F16_NVFP4 || dt == KVDType::F16_INT4 ||
        dt == KVDType::F16_INT4_2P || dt == KVDType::F16_INT4_J2P ||
        dt == KVDType::F16_INT8)
        return KVDType::F16;
    if (dt == KVDType::Q8_INT4 || dt == KVDType::Q8_INT4_2P || dt == KVDType::Q8_INT4_J2P ||
        dt == KVDType::Q8_INT5 || dt == KVDType::Q8_INT6 || dt == KVDType::Q8_INT8)
        return KVDType::Q8_NVFP4;
    return dt;
}

inline constexpr KVDType kv_v_dtype(KVDType dt) noexcept {
    if (dt == KVDType::Q8_NVFP4 || dt == KVDType::F16_NVFP4) return KVDType::NVFP4;
    if (dt == KVDType::Q8_INT4 || dt == KVDType::F16_INT4) return KVDType::Q8_INT4;
    if (dt == KVDType::Q8_INT4_2P || dt == KVDType::F16_INT4_2P) return KVDType::Q8_INT4_2P;
    if (dt == KVDType::Q8_INT4_J2P || dt == KVDType::F16_INT4_J2P) return KVDType::Q8_INT4_J2P;
    if (dt == KVDType::Q8_INT5) return KVDType::Q8_INT5;
    if (dt == KVDType::Q8_INT6) return KVDType::Q8_INT6;
    if (dt == KVDType::Q8_INT8 || dt == KVDType::F16_INT8) return KVDType::Q8_NVFP4;
    return dt;
}

inline constexpr bool kv_dtype_is_mixed(KVDType dt) noexcept {
    return dt == KVDType::Q8_NVFP4 || dt == KVDType::F16_NVFP4 || kv_dtype_is_qs_int(dt);
}

// Per-block Randomized Hadamard Transform (RHT) block size (0 = none, 16 or 32).
// Matches each plane's quantization scale block size to spread intra-block outliers
// without cross-block smearing (verified 2x-4.65x KLD reduction across Llama/Muse/Gemma-4).
inline constexpr uint32_t kv_k_rht_block(KVDType dt) noexcept {
    switch (dt) {
        case KVDType::Q8_INT4:
        case KVDType::Q8_INT5:
        case KVDType::Q8_INT6:
        case KVDType::Q8_INT8: return 32u;
        default:               return 0u;
    }
}

inline constexpr uint32_t kv_v_rht_block(KVDType dt) noexcept {
    switch (dt) {
        case KVDType::Q8_INT4:
        case KVDType::F16_INT4:
        case KVDType::Q8_INT5:
        case KVDType::Q8_INT6: return 16u;
        case KVDType::Q8_INT8:
        case KVDType::F16_INT8:
        case KVDType::K4_INT4:
        case KVDType::K5_INT5:
        case KVDType::K6_INT6:  return 32u;
        default:                return 0u;
    }
}

inline constexpr std::size_t kv_head_stride_bytes(KVDType dt, uint32_t head_dim) noexcept {
    switch (dt) {
        case KVDType::F32: return static_cast<std::size_t>(head_dim) * 4u;
        case KVDType::F16:
        case KVDType::F16_NVFP4: return static_cast<std::size_t>(head_dim) * 2u;
        case KVDType::I8:
        case KVDType::FP8: return 4u + ((static_cast<std::size_t>(head_dim) + 3u) & ~std::size_t(3u));
        case KVDType::Q8_NVFP4: {
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 31u) / 32u;
            const std::size_t sc_b   = ((n_blks * 2u) + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = (static_cast<std::size_t>(head_dim) + 3u) & ~std::size_t(3u);
            return sc_b + dat_b;
        }
        case KVDType::I4R: return 4u + ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        case KVDType::I6R: {
            const std::size_t lo = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            const std::size_t hi = ((((static_cast<std::size_t>(head_dim) + 3u) / 4u) + 3u) & ~std::size_t(3u));
            return 4u + lo + hi;
        }
        case KVDType::NVFP4: {
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 15u) / 16u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            return 4u + sc_b + dat_b;
        }
        case KVDType::MXFP8: {
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 31u) / 32u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = (static_cast<std::size_t>(head_dim) + 3u) & ~std::size_t(3u);
            return sc_b + dat_b;
        }
        case KVDType::MXFP4: {
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 31u) / 32u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            return sc_b + dat_b;
        }
        case KVDType::Q8_INT4_2P:
        case KVDType::F16_INT4_2P: {
            // Canonical Shared-2P Signed-Magnitude INT4 V: 4B f32 g + align4(ceil(hd/16)) UE4M3 s + 2 * align4(ceil(hd/2)) signed-mag INT4 planes
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 15u) / 16u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            return 4u + sc_b + 2u * dat_b;
        }
        case KVDType::Q8_INT4_J2P:
        case KVDType::F16_INT4_J2P: {
            // Explicit Joint-2P Signed-Magnitude INT4 V: 4B f32 g + 2 * align4(ceil(hd/16)) UE4M3 s0,s1 + 2 * align4(ceil(hd/2)) signed-mag INT4 planes
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 15u) / 16u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            return 4u + 2u * sc_b + 2u * dat_b;
        }
        case KVDType::Q8_INT4:
        case KVDType::F16_INT4: {
            // Canonical Single-Plane Affine Signed-Magnitude INT4 V: 4B f32 g + align4(ceil(hd/16)) UE4M3 s + align4(ceil(hd/16)) SE4M3 z + align4(ceil(hd/2)) signed-mag INT4 nibbles
            // 44 B @ d=64, 84 B @ d=128 (Q8_INT4 = 220 B/hd, -16.7% vs I8; F16_INT4 = 340 B/hd, -33.6% vs F16)
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 15u) / 16u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            return 4u + 2u * sc_b + dat_b;
        }
        case KVDType::Q8_INT5: {
            // TightAff INT5 V: 4B f16(g_span, g_z) + sc_b u8 s + sc_b i8 z + lo4 + hi1
            // 52 B @ d=64, 100 B @ d=128 (Q8_INT5 = 236 B/hd, -10.6% vs I8)
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 15u) / 16u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t lo4_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            const std::size_t hi1_b  = ((((static_cast<std::size_t>(head_dim) + 7u) / 8u) + 3u) & ~std::size_t(3u));
            return 4u + 2u * sc_b + lo4_b + hi1_b;
        }
        case KVDType::Q8_INT6: {
            // TightAff INT6 V: 4B f16(g_span, g_z) + sc_b u8 s + sc_b i8 z + lo4 + hi2
            // 60 B @ d=64, 116 B @ d=128 (Q8_INT6 = 252 B/hd, -4.5% vs I8, beats I8 KLD across models)
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 15u) / 16u;
            const std::size_t sc_b   = (n_blks + 3u) & ~std::size_t(3u);
            const std::size_t lo4_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            const std::size_t hi2_b  = ((((static_cast<std::size_t>(head_dim) + 3u) / 4u) + 3u) & ~std::size_t(3u));
            return 4u + 2u * sc_b + lo4_b + hi2_b;
        }
        case KVDType::Q8_INT8: {
            // Planar FP16-per-32 Q8_0 (same layout as Q8_NVFP4 K): 68 B @ d=64, 136 B @ d=128 (total 272 B/hd)
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 31u) / 32u;
            const std::size_t sc_b   = ((n_blks * 2u) + 3u) & ~std::size_t(3u);
            const std::size_t dat_b  = (static_cast<std::size_t>(head_dim) + 3u) & ~std::size_t(3u);
            return sc_b + dat_b;
        }
        case KVDType::F16_INT8:
            return static_cast<std::size_t>(head_dim) * 2u;
        case KVDType::K4_INT4: {
            // V: symmetric block-32 INT4 (RHT-32): align4(ceil(hd/32)*2) FP16 scales + align4(ceil(hd/2)) lo4 = 72 B @ d=128
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 31u) / 32u;
            const std::size_t sc_b   = ((n_blks * 2u) + 3u) & ~std::size_t(3u);
            const std::size_t lo4_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            return sc_b + lo4_b;
        }
        case KVDType::K5_INT5: {
            // V: symmetric block-32 INT5 (RHT-32): sc_b + lo4 + hi1 = 88 B @ d=128
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 31u) / 32u;
            const std::size_t sc_b   = ((n_blks * 2u) + 3u) & ~std::size_t(3u);
            const std::size_t lo4_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            const std::size_t hi1_b  = ((((static_cast<std::size_t>(head_dim) + 7u) / 8u) + 3u) & ~std::size_t(3u));
            return sc_b + lo4_b + hi1_b;
        }
        case KVDType::K6_INT6: {
            // V: symmetric block-32 INT6 (RHT-32): sc_b + lo4 + hi2 = 104 B @ d=128
            const std::size_t n_blks = (static_cast<std::size_t>(head_dim) + 31u) / 32u;
            const std::size_t sc_b   = ((n_blks * 2u) + 3u) & ~std::size_t(3u);
            const std::size_t lo4_b  = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
            const std::size_t hi2_b  = ((((static_cast<std::size_t>(head_dim) + 3u) / 4u) + 3u) & ~std::size_t(3u));
            return sc_b + lo4_b + hi2_b;
        }
    }
    return static_cast<std::size_t>(head_dim) * 4u;
}

inline constexpr std::size_t kv_k_head_stride_bytes(KVDType dt, uint32_t head_dim) noexcept {
    // Paged-32 per-channel affine INT6 K amortized bytes per head-token (all sk4/sk5/sk6 use 6-bit K):
    //   page_k_bytes(32 tokens) = hd * (2B zp + 2B sc + 16B lo4 + 8B hi2) = 28 * hd
    //   => k_head_stride = page_k_bytes / 32 = (7/8) * hd = 112 B @ d=128
    if (kv_dtype_is_kpc(dt)) return (static_cast<std::size_t>(head_dim) * 7u + 7u) / 8u;
    return kv_head_stride_bytes(kv_k_dtype(dt), head_dim);
}

inline constexpr std::size_t kv_kpc_page_head_bytes(KVDType dt, uint32_t head_dim) noexcept {
    return static_cast<std::size_t>(kKvKpcPageTokens) * kv_k_head_stride_bytes(dt, head_dim);
}

inline constexpr std::size_t kv_v_head_stride_bytes(KVDType dt, uint32_t head_dim) noexcept;

// Versioned KV cache binary layout contract (Item #8):
// Q8_NVFP4 transitioned from v1 (208 B/head/tok @ d=128: FP32/HD keys + NVFP4 values) to
// v2 (212 B/head/tok @ d=128: planar FP16/32 Q8_0 keys + NVFP4 values) while keeping enum ID 9.
// All persisted caches and distributed/disaggregated transfers MUST verify layout_version and
// explicit K/V byte strides and fail closed on mismatch.
inline constexpr uint32_t kKVBinaryMagic = 0x564B4953u; // "SIKV"
inline constexpr uint16_t kKVBinaryFormatVersion = 2u;
inline constexpr uint32_t kKVLayoutVersionLegacy = 1u;
inline constexpr uint32_t kKVLayoutVersionQ8Nvfp4PlanarF16 = 2u;

inline constexpr uint32_t kv_dtype_layout_version(KVDType dt) noexcept {
    return kv_dtype_is_mixed(dt)
               ? kKVLayoutVersionQ8Nvfp4PlanarF16
               : kKVLayoutVersionLegacy;
}

struct KVBinaryLayoutDescriptor {
    uint32_t magic = kKVBinaryMagic;
    uint16_t format_version = kKVBinaryFormatVersion;
    uint16_t kv_dtype = 0u;
    uint32_t kv_layout_version = kKVLayoutVersionLegacy;
    uint32_t head_dim = 0u;
    uint32_t k_head_stride_bytes = 0u;
    uint32_t v_head_stride_bytes = 0u;
    uint32_t num_layers = 0u;
    uint32_t num_kv_heads = 0u;
    uint32_t seq_len = 0u;
    uint32_t reserved = 0u;
};

inline constexpr KVBinaryLayoutDescriptor kv_make_layout_descriptor(
    KVDType dt, uint32_t head_dim, uint32_t num_layers, uint32_t num_kv_heads, uint32_t seq_len) noexcept {
    KVBinaryLayoutDescriptor d{};
    d.magic = kKVBinaryMagic;
    d.format_version = kKVBinaryFormatVersion;
    d.kv_dtype = static_cast<uint16_t>(dt);
    d.kv_layout_version = kv_dtype_layout_version(dt);
    d.head_dim = head_dim;
    d.k_head_stride_bytes = static_cast<uint32_t>(kv_k_head_stride_bytes(dt, head_dim));
    d.v_head_stride_bytes = static_cast<uint32_t>(kv_head_stride_bytes(kv_v_dtype(dt), head_dim));
    d.num_layers = num_layers;
    d.num_kv_heads = num_kv_heads;
    d.seq_len = seq_len;
    d.reserved = 0u;
    return d;
}

inline constexpr bool kv_layout_descriptor_matches(
    const KVBinaryLayoutDescriptor& a, const KVBinaryLayoutDescriptor& expected) noexcept {
    return a.magic == kKVBinaryMagic &&
           a.format_version == kKVBinaryFormatVersion &&
           a.kv_dtype == expected.kv_dtype &&
           a.kv_layout_version == expected.kv_layout_version &&
           a.head_dim == expected.head_dim &&
           a.k_head_stride_bytes == expected.k_head_stride_bytes &&
           a.v_head_stride_bytes == expected.v_head_stride_bytes &&
           a.num_layers == expected.num_layers &&
           a.num_kv_heads == expected.num_kv_heads;
}

inline constexpr std::size_t kv_v_head_stride_bytes(KVDType dt, uint32_t head_dim) noexcept {
    return kv_head_stride_bytes(kv_v_dtype(dt), head_dim);
}

// Capability bitmasks advertised per device.
namespace OpBit {
inline constexpr uint64_t None      = 0;
inline constexpr uint64_t Gemm      = 1ull << 0;
inline constexpr uint64_t RmsNorm   = 1ull << 1;
inline constexpr uint64_t Rope      = 1ull << 2;
inline constexpr uint64_t SiluMul   = 1ull << 3;
inline constexpr uint64_t Softmax   = 1ull << 4;
inline constexpr uint64_t Attention = 1ull << 5;
inline constexpr uint64_t Add       = 1ull << 6;
inline constexpr uint64_t Copy      = 1ull << 7;
inline constexpr uint64_t Quantize  = 1ull << 8;
inline constexpr uint64_t MoeRoute  = 1ull << 9;

inline constexpr uint64_t CoreM0 = Gemm | RmsNorm | Rope | SiluMul | Softmax | Attention | Add | Copy;
} // namespace OpBit

namespace QuantBit {
inline constexpr uint64_t None     = 0;
inline constexpr uint64_t F32      = 1ull << 0;
inline constexpr uint64_t F16      = 1ull << 1;
inline constexpr uint64_t BF16     = 1ull << 2;
inline constexpr uint64_t FP8_E4M3 = 1ull << 3;
inline constexpr uint64_t I8       = 1ull << 4;
inline constexpr uint64_t Q4_0     = 1ull << 5;
inline constexpr uint64_t Q4_K     = 1ull << 6;
inline constexpr uint64_t Q5_K     = 1ull << 7;
inline constexpr uint64_t Q6_K     = 1ull << 8;
inline constexpr uint64_t Q8_0     = 1ull << 9;
inline constexpr uint64_t MXFP4    = 1ull << 10;
inline constexpr uint64_t Q4_1     = 1ull << 11;
inline constexpr uint64_t Q5_0     = 1ull << 12;
inline constexpr uint64_t Q5_1     = 1ull << 13;
inline constexpr uint64_t Q2_K     = 1ull << 14;
inline constexpr uint64_t Q3_K     = 1ull << 15;
inline constexpr uint64_t IQ4_NL   = 1ull << 16;
inline constexpr uint64_t IQ4_XS   = 1ull << 17;
inline constexpr uint64_t IQ2_XXS  = 1ull << 18;
inline constexpr uint64_t IQ2_XS   = 1ull << 19;
inline constexpr uint64_t IQ2_S    = 1ull << 20;
inline constexpr uint64_t IQ3_XXS  = 1ull << 21;
inline constexpr uint64_t IQ3_S    = 1ull << 22;
inline constexpr uint64_t IQ1_S    = 1ull << 23;
inline constexpr uint64_t IQ1_M    = 1ull << 24;
inline constexpr uint64_t NVFP4       = 1ull << 25;
inline constexpr uint64_t MXFP8       = 1ull << 26;
inline constexpr uint64_t NVFP4_SPLIT = 1ull << 27;
inline constexpr uint64_t W8A8_NATIVE = 1ull << 28;

inline constexpr uint64_t AllGgml =
    Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K |
    IQ4_NL | IQ4_XS | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S | IQ1_M;
} // namespace QuantBit

inline constexpr uint64_t dtype_to_quant_bit(DType dt) noexcept {
    switch (dt) {
        case DType::F32:         return QuantBit::F32;
        case DType::F16:         return QuantBit::F16;
        case DType::BF16:        return QuantBit::BF16;
        case DType::FP8_E4M3:    return QuantBit::FP8_E4M3;
        case DType::I8:          return QuantBit::I8;
        case DType::Q4_0:        return QuantBit::Q4_0;
        case DType::Q4_1:        return QuantBit::Q4_1;
        case DType::Q5_0:        return QuantBit::Q5_0;
        case DType::Q5_1:        return QuantBit::Q5_1;
        case DType::Q8_0:        return QuantBit::Q8_0;
        case DType::Q2_K:        return QuantBit::Q2_K;
        case DType::Q3_K:        return QuantBit::Q3_K;
        case DType::Q4_K:        return QuantBit::Q4_K;
        case DType::Q5_K:        return QuantBit::Q5_K;
        case DType::Q6_K:        return QuantBit::Q6_K;
        case DType::IQ4_NL:      return QuantBit::IQ4_NL;
        case DType::IQ4_XS:      return QuantBit::IQ4_XS;
        case DType::IQ2_XXS:     return QuantBit::IQ2_XXS;
        case DType::IQ2_XS:      return QuantBit::IQ2_XS;
        case DType::IQ2_S:       return QuantBit::IQ2_S;
        case DType::IQ3_XXS:     return QuantBit::IQ3_XXS;
        case DType::IQ3_S:       return QuantBit::IQ3_S;
        case DType::IQ1_S:       return QuantBit::IQ1_S;
        case DType::IQ1_M:       return QuantBit::IQ1_M;
        case DType::MXFP4:       return QuantBit::MXFP4;
        case DType::MXFP8:       return QuantBit::MXFP8;
        case DType::NVFP4:       return QuantBit::NVFP4;
        case DType::NVFP4_SPLIT: return QuantBit::NVFP4_SPLIT;
        default:                 return QuantBit::None;
    }
}

struct Shape {
    static constexpr uint32_t kMaxRank = 4;

    uint32_t rank = 0;
    std::array<int64_t, kMaxRank> dims{1, 1, 1, 1};

    Shape() = default;
    Shape(int64_t d0) : rank(1), dims{d0, 1, 1, 1} {}
    Shape(int64_t d0, int64_t d1) : rank(2), dims{d0, d1, 1, 1} {}
    Shape(int64_t d0, int64_t d1, int64_t d2) : rank(3), dims{d0, d1, d2, 1} {}
    Shape(int64_t d0, int64_t d1, int64_t d2, int64_t d3) : rank(4), dims{d0, d1, d2, d3} {}

    std::size_t numel() const noexcept {
        if (rank == 0) return 0;
        std::size_t n = 1;
        for (uint32_t i = 0; i < rank; ++i) {
            n *= static_cast<std::size_t>(dims[i]);
        }
        return n;
    }
};

struct TensorDesc {
    DType dtype = DType::F32;
    Shape shape{};

    std::size_t nbytes() const noexcept {
        return dtype_nbytes(dtype, shape.numel());
    }
};

std::string format_ops_bitmask(uint64_t ops);
std::string format_quants_bitmask(uint64_t quants);

} // namespace si
