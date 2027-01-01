#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "smoothinfer/tensor.h"

namespace si {

// =============================================================================
// Generalized Backend-Agnostic Quality/Speed (QS) Core Contract
// =============================================================================
//
// Canonical semantic contract shared by CLI, runtime, planner, model runner,
// KLD/benchmark harnesses, and all architecture-specific backends (CUDA, HIP,
// Vulkan, Intel XPU, CPU). Architecture-specific backends implement fast
// packed INT4/FP4/INT8 execution paths underneath this shared contract.

enum class QsTier : uint8_t {
    Off  = 0, // No QS preset active; preserve default runtime behavior
    QS1  = 1, // Legacy throughput alias: Q8_INT4 KV (220 B/hd) + 1-plane (L=1) quantized activations
    QS2  = 2, // Legacy balanced alias:   Q8_INT4 KV (220 B/hd) + 2-plane (L=2) quantized activations
    QS3  = 3, // Legacy fidelity alias:   Q8_INT6 KV (252 B/hd) + 3-plane (L=3) quantized activations
    QS4  = 4, // Compact 8b/4b tier:      Q8_INT4 KV (220 B/hd, -16.7% vs I8) + L2 activations
    Auto = 5, // Adaptive tier:           dynamically selects qs4/qs5/qs6/qs8 KV + adaptive L2/L3 activations
    QS5  = 6, // Compact 8b/5b tier:      Q8_INT5 KV (236 B/hd, -10.6% vs I8) + adaptive L2/L3 activations
    QS6  = 7, // Balanced 8b/6b tier:     Q8_INT6 KV (252 B/hd, -4.5% vs I8, beats I8 KLD) + adaptive L2/L3
    QS8  = 8, // Full-fidelity 8b/8b:     Q8_INT8 KV (272 B/hd, planar Q8_0 K/V) + L3 activations
    QS16 = 9,  // Reference 16b/8b tier:   F16_INT8 KV (392 B/hd, FP16 K + planar Q8_0 V) + L3 activations
    SK4  = 10, // Compact 6bK/4bV tier:    sk4 (K4_INT4, 184 B/hd, -32.4% vs qs8) + L2 activations
    SK5  = 11, // Balanced 6bK/5bV tier:   sk5 (K5_INT5, 200 B/hd, -26.5% vs qs8) + adaptive L2/L3
    SK6  = 12, // High-fid 6bK/6bV tier:   sk6 (K6_INT6, 216 B/hd, -20.6% vs qs8) + adaptive L2/L3
};

enum class QsGemmRole : uint8_t {
    General   = 0, // General projection / conservative high-precision default
    NormInput = 1, // RMSNorm-conditioned input before multi-output linear
    Qkv       = 2, // Attention Q/K/V/G projection from normalized hidden state
    FfnGateUp = 3, // FFN Gate / Up projection from normalized hidden state
    FfnDown   = 4, // Post-activation FFN Down projection (heavy-tailed outliers)
    OProj     = 5, // Attention output projection writing directly into residual
    LmHead    = 6, // Large-vocabulary output head projection
};

enum class QsActLevels : uint8_t {
    Default = 0, // Backend default (highest qualified precision)
    L1      = 1, // Single-plane compact activation quantization
    L2      = 2, // Dual-plane residual activation quantization
    L3      = 3, // Triple-plane / full-fidelity residual activation quantization
    Auto    = 4, // Fidelity-first adaptive L2/L3 (C223 policy)
};

enum class QsKvCodec : uint8_t {
    None            = 0, // Non-QS KV format (F32, F16, I8, FP8, MXFP8, etc.)
    SinglePlaneFp4  = 1, // Legacy single-plane E2M1 FP4 with SOAR-LS v3 (NVFP4, Q8_NVFP4, F16_NVFP4)
    Shared2pInt4    = 2, // Explicit bijective R=15 Shared-2P signed-magnitude INT4 (Q8_INT4_2P, F16_INT4_2P)
    Joint2pInt4     = 3, // Explicit Joint-2P signed-magnitude INT4 with independent scales (Q8_INT4_J2P, F16_INT4_J2P)
    SinglePlaneInt4 = 4, // Canonical qs4 single-plane affine signed-magnitude INT4 (Q8_INT4, F16_INT4)
    TightAffInt5    = 5, // Canonical qs5 TightAff lo4+hi1 INT5 (Q8_INT5)
    TightAffInt6    = 6, // Canonical qs6 TightAff lo4+hi2 INT6 (Q8_INT6)
    BlockQ8Int8     = 7, // Canonical qs8/qs16 planar block-32 Q8_0 INT8 (Q8_INT8, F16_INT8)
    PagedKpcInt4    = 8, // Paged-32 per-channel INT6 K (Page-0 FP16 sink) + RHT-32 sym INT4 V (K4_INT4, 184 B/hd)
    PagedKpcInt5    = 9, // Paged-32 per-channel INT6 K (Page-0 FP16 sink) + RHT-32 sym INT5 V (K5_INT5, 200 B/hd)
    PagedKpcInt6    = 10, // Paged-32 per-channel INT6 K (Page-0 FP16 sink) + RHT-32 sym INT6 V (K6_INT6, 216 B/hd)
};

enum class QsArithmetic : uint8_t {
    ScalarF32      = 0,
    CpuSimdAvx2    = 1,
    CpuSimdAvx512  = 2,
    GpuFp16Wmma    = 3,
    GpuDp4a        = 4,
    GpuInt8Mma     = 5,
    GpuFp8Mma      = 6,
    GpuFp4Mma      = 7,
    GpuSm120E0M3   = 8,
};

struct QsPolicy {
    QsTier tier = QsTier::Off;
    KVDType kv_dtype = KVDType::F32;
    QsActLevels act_levels = QsActLevels::Default;
    bool kv_explicit = false;    // True when caller explicitly overrode KV dtype
    bool strict_packed = false;  // Fail closed instead of falling back to unpacked execution
    uint32_t policy_id = 0u;     // Deterministic non-zero identity hash when QS is active
};

struct QsBackendCaps {
    bool has_avx2 = false;
    bool has_avx512 = false;
    bool has_avx512_vnni = false;
    bool has_dp4a = false;
    bool has_int8_mma = false;
    bool has_int4_mma = false;
    bool has_fp16_mma = false;
    bool has_fp8_mma = false;
    bool has_fp4_mma = false;
    bool has_sm120_e0m3 = false;
    bool supports_packed_int4_kv = false;
    bool supports_multiplane_gemm = false;
    uint8_t max_act_planes = 1u;
    QsArithmetic preferred_kv_arith = QsArithmetic::ScalarF32;
    QsArithmetic preferred_gemm_arith = QsArithmetic::ScalarF32;
};

struct QsResolvedPlan {
    QsTier requested_tier = QsTier::Off;
    KVDType effective_kv_dtype = KVDType::F32;
    QsKvCodec kv_codec = QsKvCodec::None;
    QsActLevels effective_act_levels = QsActLevels::Default;
    QsArithmetic kv_arith = QsArithmetic::ScalarF32;
    QsArithmetic gemm_arith = QsArithmetic::ScalarF32;
    bool packed_kv_native = false;
    bool multiplane_gemm_native = false;
    bool compatible = true;
    uint32_t policy_id = 0u;
};

// -----------------------------------------------------------------------------
// Canonical names and parsers
// -----------------------------------------------------------------------------

inline constexpr const char* qs_tier_name(QsTier t) noexcept {
    switch (t) {
        case QsTier::Off:  return "off";
        case QsTier::QS1:  return "qs1";
        case QsTier::QS2:  return "qs2";
        case QsTier::QS3:  return "qs3";
        case QsTier::QS4:  return "qs4";
        case QsTier::Auto: return "auto";
        case QsTier::QS5:  return "qs5";
        case QsTier::QS6:  return "qs6";
        case QsTier::QS8:  return "qs8";
        case QsTier::QS16: return "qs16";
        case QsTier::SK4:  return "sk4";
        case QsTier::SK5:  return "sk5";
        case QsTier::SK6:  return "sk6";
    }
    return "unknown";
}

inline constexpr const char* qs_role_name(QsGemmRole r) noexcept {
    switch (r) {
        case QsGemmRole::General:   return "general";
        case QsGemmRole::NormInput: return "norm_input";
        case QsGemmRole::Qkv:       return "qkv";
        case QsGemmRole::FfnGateUp: return "ffn_gate_up";
        case QsGemmRole::FfnDown:   return "ffn_down";
        case QsGemmRole::OProj:     return "o_proj";
        case QsGemmRole::LmHead:    return "lm_head";
    }
    return "unknown";
}

inline constexpr const char* qs_act_levels_name(QsActLevels l) noexcept {
    switch (l) {
        case QsActLevels::Default: return "default";
        case QsActLevels::L1:      return "L1";
        case QsActLevels::L2:      return "L2";
        case QsActLevels::L3:      return "L3";
        case QsActLevels::Auto:    return "auto(L2/L3)";
    }
    return "unknown";
}

inline constexpr const char* qs_kv_codec_name(QsKvCodec c) noexcept {
    switch (c) {
        case QsKvCodec::None:            return "none";
        case QsKvCodec::SinglePlaneFp4:  return "fp4-e2m1-1p";
        case QsKvCodec::Shared2pInt4:    return "int4-shared-2p";
        case QsKvCodec::Joint2pInt4:     return "int4-joint-2p";
        case QsKvCodec::SinglePlaneInt4: return "int4-affine-1p";
        case QsKvCodec::TightAffInt5:    return "int5-tightaff";
        case QsKvCodec::TightAffInt6:    return "int6-tightaff";
        case QsKvCodec::BlockQ8Int8:     return "int8-blk32";
        case QsKvCodec::PagedKpcInt4:    return "sk4-rht32";
        case QsKvCodec::PagedKpcInt5:    return "sk5-rht32";
        case QsKvCodec::PagedKpcInt6:    return "sk6-rht32";
    }
    return "unknown";
}

inline constexpr const char* qs_arithmetic_name(QsArithmetic a) noexcept {
    switch (a) {
        case QsArithmetic::ScalarF32:     return "scalar_f32";
        case QsArithmetic::CpuSimdAvx2:   return "cpu_avx2";
        case QsArithmetic::CpuSimdAvx512: return "cpu_avx512";
        case QsArithmetic::GpuFp16Wmma:   return "gpu_fp16_wmma";
        case QsArithmetic::GpuDp4a:       return "gpu_dp4a";
        case QsArithmetic::GpuInt8Mma:    return "gpu_int8_mma";
        case QsArithmetic::GpuFp8Mma:     return "gpu_fp8_mma";
        case QsArithmetic::GpuFp4Mma:     return "gpu_fp4_mma";
        case QsArithmetic::GpuSm120E0M3:  return "gpu_sm120_e0m3";
    }
    return "unknown";
}

inline bool parse_qs_tier(std::string_view s, QsTier& out) noexcept {
    auto eq_ci = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            char ca = a[i];
            char cb = b[i];
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
            if (ca != cb) return false;
        }
        return true;
    };
    if (eq_ci(s, "off") || eq_ci(s, "none")) { out = QsTier::Off; return true; }
    if (eq_ci(s, "qs1") || eq_ci(s, "1"))    { out = QsTier::QS1; return true; }
    if (eq_ci(s, "qs2") || eq_ci(s, "2"))    { out = QsTier::QS2; return true; }
    if (eq_ci(s, "qs3") || eq_ci(s, "3"))    { out = QsTier::QS3; return true; }
    if (eq_ci(s, "qs4") || eq_ci(s, "4"))    { out = QsTier::QS4; return true; }
    if (eq_ci(s, "qs5") || eq_ci(s, "5"))    { out = QsTier::QS5; return true; }
    if (eq_ci(s, "qs6") || eq_ci(s, "6"))    { out = QsTier::QS6; return true; }
    if (eq_ci(s, "qs8") || eq_ci(s, "8"))    { out = QsTier::QS8; return true; }
    if (eq_ci(s, "qs16") || eq_ci(s, "16"))  { out = QsTier::QS16; return true; }
    if (eq_ci(s, "sk4"))                     { out = QsTier::SK4;  return true; }
    if (eq_ci(s, "sk5"))                     { out = QsTier::SK5;  return true; }
    if (eq_ci(s, "sk6"))                     { out = QsTier::SK6;  return true; }
    if (eq_ci(s, "auto") || eq_ci(s, "qs-auto") || eq_ci(s, "qs_auto")) {
        out = QsTier::Auto;
        return true;
    }
    return false;
}

inline constexpr KVDType qs_tier_default_kv_dtype(QsTier tier) noexcept {
    switch (tier) {
        case QsTier::Off:  return KVDType::F32;
        case QsTier::QS1:  return KVDType::Q8_INT4;
        case QsTier::QS2:  return KVDType::Q8_INT4;
        case QsTier::QS3:  return KVDType::Q8_INT6;
        case QsTier::QS4:  return KVDType::Q8_INT4;
        case QsTier::QS5:  return KVDType::Q8_INT5;
        case QsTier::QS6:  return KVDType::Q8_INT6;
        case QsTier::QS8:  return KVDType::Q8_INT8;
        case QsTier::QS16: return KVDType::F16_INT8;
        case QsTier::SK4:  return KVDType::K4_INT4;
        case QsTier::SK5:  return KVDType::K5_INT5;
        case QsTier::SK6:  return KVDType::K6_INT6;
        case QsTier::Auto: return KVDType::K6_INT6;
    }
    return KVDType::F32;
}

inline constexpr QsActLevels qs_tier_default_act_levels(QsTier tier) noexcept {
    switch (tier) {
        case QsTier::Off:  return QsActLevels::Default;
        case QsTier::QS1:  return QsActLevels::L1;
        case QsTier::QS2:  return QsActLevels::L2;
        case QsTier::QS3:  return QsActLevels::L3;
        case QsTier::QS4:  return QsActLevels::L2;
        case QsTier::QS5:  return QsActLevels::Auto;
        case QsTier::QS6:  return QsActLevels::Auto;
        case QsTier::QS8:  return QsActLevels::L3;
        case QsTier::QS16: return QsActLevels::L3;
        case QsTier::SK4:  return QsActLevels::L2;
        case QsTier::SK5:  return QsActLevels::Auto;
        case QsTier::SK6:  return QsActLevels::Auto;
        case QsTier::Auto: return QsActLevels::Auto;
    }
    return QsActLevels::Default;
}

inline constexpr QsKvCodec qs_kv_codec_for_dtype(KVDType dt) noexcept {
    if (dt == KVDType::Q8_INT4 || dt == KVDType::F16_INT4) {
        return QsKvCodec::SinglePlaneInt4;
    }
    if (dt == KVDType::Q8_INT5) {
        return QsKvCodec::TightAffInt5;
    }
    if (dt == KVDType::Q8_INT6) {
        return QsKvCodec::TightAffInt6;
    }
    if (dt == KVDType::Q8_INT8 || dt == KVDType::F16_INT8) {
        return QsKvCodec::BlockQ8Int8;
    }
    if (dt == KVDType::NVFP4 || dt == KVDType::Q8_NVFP4 || dt == KVDType::F16_NVFP4) {
        return QsKvCodec::SinglePlaneFp4;
    }
    if (dt == KVDType::Q8_INT4_2P || dt == KVDType::F16_INT4_2P) {
        return QsKvCodec::Shared2pInt4;
    }
    if (dt == KVDType::Q8_INT4_J2P || dt == KVDType::F16_INT4_J2P) {
        return QsKvCodec::Joint2pInt4;
    }
    if (dt == KVDType::K4_INT4) return QsKvCodec::PagedKpcInt4;
    if (dt == KVDType::K5_INT5) return QsKvCodec::PagedKpcInt5;
    if (dt == KVDType::K6_INT6) return QsKvCodec::PagedKpcInt6;
    return QsKvCodec::None;
}

struct QsAutoHints {
    // Models with logit softcapping or wide heads (HD >= 256, e.g. Gemma-4 / Qwen-256)
    // exhibit steep KLD cliffs at 4-bit V; guard them onto qs8/qs6 unless qs6 cannot fit.
    bool high_sensitivity = false;
    bool is_moe = false;
    bool has_fast_int4_decode = false;
    bool is_low_bw_backend = false;
    bool is_hybrid_recurrent = false;
    // SWA-capped effective per-token attention-read KV bytes for Q8_INT6 (0 -> use kv_bytes_qs6).
    uint64_t eff_read_bytes_qs6 = 0u;
};

// Adaptive KV selector for QsTier::Auto across qs4 (Q8_INT4), qs6 (Q8_INT6), and qs8 (Q8_INT8).
//   - High-sensitivity models (softcap / HD>=256): prefer qs8 up to 80% post-reserve budget (<=32K ctx),
//     fall back to qs6 up to 92% budget, and only drop to qs4 if qs6 does not fit.
//   - Hybrid-recurrent models (GDN/Mamba-2 + sparse attention): protect small KV caches (<=384 MiB)
//     onto qs8 up to 64K ctx because few attention layers carry high semantic weight at low memory cost.
//   - Standard models: pick qs8 at short/medium ctx when headroom is ample (faster AND lower KLD across
//     CUDA/Vulkan/XPU/CPU); use SWA-aware effective attention-read footprint so sliding-window models
//     don't drop to qs4 prematurely; downshift to qs4 under tight memory pressure, Blackwell SM120
//     long-context E0M3 bandwidth, low-BW CPU/iGPU long context, or >=32K full-attention >512 MiB.
inline constexpr KVDType qs_select_auto_kv_dtype(uint64_t kv_bytes_qs8,
                                                 uint64_t kv_bytes_qs6,
                                                 uint64_t /*kv_bytes_qs4*/,
                                                 uint64_t avail_kv_budget,
                                                 uint32_t kv_max_seq_len,
                                                 const char** out_reason = nullptr,
                                                 QsAutoHints hints = {}) noexcept {
    constexpr uint64_t kLongCtxKvThresh     = 512ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kFastInt4ReadThresh  = 384ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kLowBwLongReadThresh = 256ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kHybridSmallKvThresh = 384ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMoeSmallKvThresh    = 256ULL * 1024ULL * 1024ULL;
    if (avail_kv_budget == 0u) {
        if (out_reason) *out_reason = "mem_pressure_no_headroom";
        return KVDType::Q8_INT4;
    }
    const uint64_t read_b6 = (hints.eff_read_bytes_qs6 > 0u) ? hints.eff_read_bytes_qs6 : kv_bytes_qs6;
    // MoE models evaluated post-trunk share remaining VRAM with hot expert cache; cap KV share tightly
    // while still protecting small/hybrid KV caches (e.g. Qwen4-35B GDN+attn) from needless 4-bit drop.
    if (hints.high_sensitivity) {
        const uint64_t pct8 = hints.is_moe ? 40u : 80u;
        const uint64_t pct6 = hints.is_moe ? 65u : 92u;
        const uint64_t small_cap = hints.is_hybrid_recurrent ? kHybridSmallKvThresh : kMoeSmallKvThresh;
        const bool hybrid_small_64k = hints.is_hybrid_recurrent && kv_max_seq_len <= 65536u &&
                                      kv_bytes_qs8 <= kHybridSmallKvThresh &&
                                      kv_bytes_qs8 * 100u <= avail_kv_budget * 80u;
        if (kv_bytes_qs8 <= avail_kv_budget &&
            (hybrid_small_64k ||
             (kv_max_seq_len <= 32768u &&
              (kv_bytes_qs8 * 100u <= avail_kv_budget * pct8 ||
               ((hints.is_moe || hints.is_hybrid_recurrent) && kv_bytes_qs8 <= small_cap &&
                kv_bytes_qs8 * 100u <= avail_kv_budget * 80u))))) {
            if (out_reason) *out_reason = "high_sens_qs8";
            return KVDType::Q8_INT8;
        }
        if (kv_bytes_qs6 <= avail_kv_budget && (kv_bytes_qs6 * 100u <= avail_kv_budget * pct6)) {
            if (out_reason) *out_reason = "high_sens_qs6";
            return KVDType::Q8_INT6;
        }
        if (out_reason) *out_reason = "high_sens_mem_pressure_qs4";
        return KVDType::Q8_INT4;
    }
    const uint64_t pct_p = hints.is_moe ? 55u : 75u;
    if (kv_bytes_qs6 > avail_kv_budget || (kv_bytes_qs6 * 100u > avail_kv_budget * pct_p)) {
        if (out_reason) *out_reason = "mem_pressure_gt75pct";
        return KVDType::Q8_INT4;
    }
    if (hints.is_hybrid_recurrent && kv_max_seq_len <= 65536u &&
        kv_bytes_qs8 <= kHybridSmallKvThresh && kv_bytes_qs8 <= avail_kv_budget &&
        kv_bytes_qs8 * 100u <= avail_kv_budget * (hints.is_moe ? 55u : 65u)) {
        if (out_reason) *out_reason = "hybrid_small_kv_qs8";
        return KVDType::Q8_INT8;
    }
    if (hints.has_fast_int4_decode && kv_max_seq_len >= 24576u && read_b6 > kFastInt4ReadThresh) {
        if (out_reason) *out_reason = "long_ctx_fast_int4_bw";
        return KVDType::Q8_INT4;
    }
    if (hints.is_low_bw_backend && kv_max_seq_len >= 16384u && read_b6 > kLowBwLongReadThresh) {
        if (!hints.has_fast_int4_decode && kv_max_seq_len < 24576u &&
            kv_bytes_qs6 <= avail_kv_budget && kv_bytes_qs6 * 100u <= avail_kv_budget * 55u) {
            if (out_reason) *out_reason = "low_bw_med_ctx_qs6";
            return KVDType::Q8_INT6;
        }
        if (out_reason) *out_reason = "low_bw_long_ctx_qs4";
        return KVDType::Q8_INT4;
    }
    if (kv_max_seq_len >= 32768u && read_b6 > kLongCtxKvThresh) {
        if (out_reason) *out_reason = "long_ctx_bandwidth";
        return KVDType::Q8_INT4;
    }
    if (hints.is_low_bw_backend && kv_max_seq_len <= 8192u && kv_bytes_qs8 <= avail_kv_budget &&
        kv_bytes_qs8 * 100u <= avail_kv_budget * (hints.is_moe ? 35u : 55u)) {
        if (out_reason) *out_reason = "low_bw_short_ctx_qs8";
        return KVDType::Q8_INT8;
    }
    const uint64_t pct8_std = hints.is_moe ? 25u : 45u;
    if (kv_max_seq_len <= 16384u && kv_bytes_qs8 <= avail_kv_budget &&
        (kv_bytes_qs8 * 100u <= avail_kv_budget * pct8_std ||
         (hints.is_moe && kv_bytes_qs8 <= kMoeSmallKvThresh && kv_bytes_qs8 * 100u <= avail_kv_budget * 50u))) {
        if (out_reason) *out_reason = "ample_headroom_qs8";
        return KVDType::Q8_INT8;
    }
    if (((kv_max_seq_len <= 16384u && hints.eff_read_bytes_qs6 <= 256ULL * 1024ULL * 1024ULL &&
          kv_bytes_qs8 * 100u <= avail_kv_budget * (hints.is_moe ? 40u : 60u)) ||
         (kv_max_seq_len <= 32768u && hints.eff_read_bytes_qs6 <= 192ULL * 1024ULL * 1024ULL &&
          kv_bytes_qs8 * 100u <= avail_kv_budget * (hints.is_moe ? 35u : 45u))) &&
        hints.eff_read_bytes_qs6 > 0u &&
        hints.eff_read_bytes_qs6 * 2u <= kv_bytes_qs6 &&
        kv_bytes_qs8 <= avail_kv_budget) {
        if (out_reason) *out_reason = "swa_low_read_qs8";
        return KVDType::Q8_INT8;
    }
    if (out_reason) *out_reason = "balanced_default";
    return KVDType::Q8_INT6;
}

inline constexpr uint32_t qs_compute_policy_id(const QsPolicy& p) noexcept {
    if (p.tier == QsTier::Off && p.act_levels == QsActLevels::Default && !p.strict_packed) {
        return 0u;
    }
    uint32_t h = 2166136261u;
    auto mix = [&](uint32_t v) noexcept {
        h ^= v;
        h *= 16777619u;
    };
    mix(static_cast<uint32_t>(p.tier));
    mix(static_cast<uint32_t>(p.kv_dtype));
    mix(static_cast<uint32_t>(p.act_levels));
    mix(p.kv_explicit ? 1u : 0u);
    mix(p.strict_packed ? 2u : 0u);
    return (h == 0u) ? 1u : h;
}

inline constexpr QsPolicy make_qs_policy(QsTier tier,
                                         KVDType kv_dtype = KVDType::F32,
                                         bool kv_explicit = false,
                                         bool strict_packed = false) noexcept {
    QsPolicy p{};
    p.tier = tier;
    p.kv_explicit = kv_explicit;
    p.strict_packed = strict_packed;
    if (tier == QsTier::Off) {
        p.kv_dtype = kv_dtype;
        p.act_levels = QsActLevels::Default;
    } else {
        p.kv_dtype = kv_explicit ? kv_dtype : qs_tier_default_kv_dtype(tier);
        p.act_levels = qs_tier_default_act_levels(tier);
    }
    p.policy_id = qs_compute_policy_id(p);
    return p;
}

// -----------------------------------------------------------------------------
// Canonical activation-level & backend capability resolution
// -----------------------------------------------------------------------------

// Optional explicit debug/test override via SI_QS_LEVELS or legacy SI_CUDA_NVFP4_GEMM_LEVELS.
// Public CLI paths never mutate process environment variables; they pass QsPolicy explicitly.
inline bool qs_env_override_act_levels(QsActLevels& out) noexcept {
    const char* v = std::getenv("SI_QS_LEVELS");
    if (!v || !v[0]) v = std::getenv("SI_CUDA_NVFP4_GEMM_LEVELS");
    if (!v || !v[0]) return false;
    if (v[0] == 'a' || v[0] == 'A' || (v[0] == '0' && v[1] == '\0')) {
        out = QsActLevels::Auto;
        return true;
    }
    const int n = std::atoi(v);
    if (n >= 3) out = QsActLevels::L3;
    else if (n == 2) out = QsActLevels::L2;
    else out = QsActLevels::L1;
    return true;
}

inline QsActLevels qs_effective_act_levels(const QsPolicy& policy) noexcept {
    QsActLevels env_ov = QsActLevels::Default;
    if (qs_env_override_act_levels(env_ov)) return env_ov;
    return policy.act_levels;
}

// Canonical activation plane count (1..3) for a given policy, batch size M, role, and output width N.
// Implements the fidelity-first C223 policy for QsActLevels::Auto:
//   - Bandwidth-bound decode/verify (M <= 32), large-vocab lm_head (N >= 32768),
//     heavy-tailed FfnDown, residual-writing OProj, and General: L=3.
//   - Compute-bound prefill (M > 32) on RMSNorm-conditioned NormInput/Qkv/FfnGateUp: L=2.
inline uint32_t qs_resolve_act_levels(const QsPolicy& policy,
                                      uint32_t M,
                                      QsGemmRole role = QsGemmRole::General,
                                      uint32_t N = 0u,
                                      uint8_t explicit_levels = 0u) noexcept {
    if (explicit_levels >= 1u) {
        return (explicit_levels >= 3u) ? 3u : static_cast<uint32_t>(explicit_levels);
    }
    const QsActLevels mode = qs_effective_act_levels(policy);
    switch (mode) {
        case QsActLevels::L1: return 1u;
        case QsActLevels::L2: return 2u;
        case QsActLevels::L3:
        case QsActLevels::Default:
            return 3u;
        case QsActLevels::Auto:
            if (M <= 32u || N >= 32768u ||
                role == QsGemmRole::FfnDown ||
                role == QsGemmRole::OProj ||
                role == QsGemmRole::LmHead ||
                role == QsGemmRole::General) {
                return 3u;
            }
            return 2u;
    }
    return 3u;
}

inline uint32_t qs_resolve_max_act_levels(const QsPolicy& policy) noexcept {
    const QsActLevels mode = qs_effective_act_levels(policy);
    switch (mode) {
        case QsActLevels::L1: return 1u;
        case QsActLevels::L2: return 2u;
        case QsActLevels::L3:
        case QsActLevels::Auto:
        case QsActLevels::Default:
            return 3u;
    }
    return 3u;
}

// Map canonical QS activation levels (1..3) to signed INT8 plane count (1 or 2)
// for native INT8 MMA / WMMA / DP4A / VNNI multi-plane GEMM backends:
//   - lv <= 2 (QS1, QS2, Auto Qkv/GateUp prefill M>32): 1 INT8 plane (W4A8_I8, ~8-bit)
//   - lv >= 3 (QS3, QS4, Auto FfnDown/OProj/LmHead/M<=32, Default): 2 INT8 planes (W4A15_I8, ~15-bit)
inline uint32_t qs_resolve_i8_planes(const QsPolicy& policy,
                                     uint32_t M,
                                     QsGemmRole role = QsGemmRole::General,
                                     uint32_t N = 0u,
                                     uint8_t explicit_levels = 0u) noexcept {
    return (qs_resolve_act_levels(policy, M, role, N, explicit_levels) >= 3u) ? 2u : 1u;
}

inline QsResolvedPlan qs_resolve_plan(const QsPolicy& policy, const QsBackendCaps& caps) noexcept {
    QsResolvedPlan plan{};
    plan.requested_tier = policy.tier;
    plan.effective_kv_dtype = policy.kv_dtype;
    plan.kv_codec = qs_kv_codec_for_dtype(policy.kv_dtype);
    plan.effective_act_levels = qs_effective_act_levels(policy);
    plan.policy_id = policy.policy_id;
    plan.packed_kv_native = (plan.kv_codec == QsKvCodec::None) || caps.supports_packed_int4_kv;
    plan.multiplane_gemm_native = caps.supports_multiplane_gemm;

    if (plan.kv_codec == QsKvCodec::SinglePlaneInt4 ||
        plan.kv_codec == QsKvCodec::Shared2pInt4 || plan.kv_codec == QsKvCodec::Joint2pInt4) {
        if (caps.has_sm120_e0m3) plan.kv_arith = QsArithmetic::GpuSm120E0M3;
        else plan.kv_arith = caps.preferred_kv_arith;
    } else if (plan.kv_codec == QsKvCodec::TightAffInt5 ||
               plan.kv_codec == QsKvCodec::TightAffInt6 ||
               plan.kv_codec == QsKvCodec::BlockQ8Int8) {
        plan.kv_arith = caps.preferred_kv_arith;
    } else if (plan.kv_codec == QsKvCodec::SinglePlaneFp4) {
        if (caps.has_fp4_mma) plan.kv_arith = QsArithmetic::GpuFp4Mma;
        else plan.kv_arith = caps.preferred_kv_arith;
    } else {
        plan.kv_arith = caps.preferred_kv_arith;
    }
    plan.gemm_arith = caps.preferred_gemm_arith;

    if (policy.strict_packed && plan.kv_codec != QsKvCodec::None && !plan.packed_kv_native) {
        plan.compatible = false;
    } else {
        plan.compatible = true;
    }
    return plan;
}

// -----------------------------------------------------------------------------
// Canonical vendor-neutral signed-magnitude INT4 & bijective R=15 2P math
// -----------------------------------------------------------------------------

// Encode signed integer q in [-7, +7] into 4-bit sign-magnitude nibble:
//   bit 3 = sign (1 if q < 0), bits 2..0 = |q| in [0..7]. (0x0 and 0x8 both represent 0.)
inline constexpr uint8_t qs_sm4_encode(int32_t q) noexcept {
    if (q > 7) q = 7;
    if (q < -7) q = -7;
    const uint8_t sign = (q < 0) ? 8u : 0u;
    const uint8_t mag  = static_cast<uint8_t>((q < 0) ? -q : q);
    return static_cast<uint8_t>(sign | (mag & 0x7u));
}

inline constexpr int32_t qs_sm4_decode(uint8_t nib) noexcept {
    const int32_t mag = static_cast<int32_t>(nib & 0x7u);
    return (nib & 0x8u) ? -mag : mag;
}

inline constexpr uint8_t qs_sm4_pack2(int32_t q0, int32_t q1) noexcept {
    return static_cast<uint8_t>((qs_sm4_encode(q0) & 0x0Fu) |
                                ((qs_sm4_encode(q1) & 0x0Fu) << 4u));
}

inline constexpr void qs_sm4_unpack2(uint8_t byte, int32_t& q0, int32_t& q1) noexcept {
    q0 = qs_sm4_decode(static_cast<uint8_t>(byte & 0x0Fu));
    q1 = qs_sm4_decode(static_cast<uint8_t>((byte >> 4u) & 0x0Fu));
}

// Bijective radix-15 Shared-2P decomposition of signed integer q112 in [-112, +112]:
//   15 * p0 + p1 == q112 with p0, p1 in [-7, +7] (225 unique uniform levels).
inline constexpr void qs_shared2p_encode_pair(int32_t q112, int32_t& p0, int32_t& p1) noexcept {
    if (q112 > 112) q112 = 112;
    if (q112 < -112) q112 = -112;
    p0 = (q112 >= 0) ? ((q112 + 7) / 15) : ((q112 - 7) / 15);
    if (p0 > 7) p0 = 7;
    if (p0 < -7) p0 = -7;
    p1 = q112 - 15 * p0;
    if (p1 > 7) p1 = 7;
    if (p1 < -7) p1 = -7;
}

inline constexpr int32_t qs_shared2p_decode_pair(int32_t p0, int32_t p1) noexcept {
    return 15 * p0 + p1;
}

// -----------------------------------------------------------------------------
// Core QS runtime formatting and canonical multi-plane INT4 activation codec
// (implemented in src/runtime/qs.cpp)
// -----------------------------------------------------------------------------

std::string qs_format_plan_summary(const QsResolvedPlan& plan,
                                   std::string_view device_id,
                                   std::string_view backend_name);

// Quantize float vector src[n] into L in {1, 2, 3} residual planes of packed
// signed-magnitude INT4 nibbles (dst_nibbles: [levels * (n/2)]) and per-block
// FP32 scales (dst_scales: [levels * (n / block_size)]).
// Layout: plane l occupies nibbles [l * (n/2) .. (l+1) * (n/2)) and
// scales [l * n_blocks .. (l+1) * n_blocks), so A[i] ~= sum_{l=0..L-1} s[l,b] * q[l,i].
void qs_act_quantize_sm4_planes(const float* src,
                                uint32_t n,
                                uint32_t block_size,
                                uint32_t levels,
                                uint8_t* dst_nibbles,
                                float* dst_scales) noexcept;

void qs_act_dequantize_sm4_planes(const uint8_t* src_nibbles,
                                  const float* src_scales,
                                  uint32_t n,
                                  uint32_t block_size,
                                  uint32_t levels,
                                  float* dst) noexcept;

// Reference dot product between multi-plane signed-magnitude INT4 activation
// and dense float vector b[n]: sum_{l=0..L-1} sum_b s[l,b] * dot(q[l,b], b[b]).
float qs_act_dot_sm4_planes_f32(const uint8_t* a_nibbles,
                                const float* a_scales,
                                const float* b,
                                uint32_t n,
                                uint32_t block_size,
                                uint32_t levels) noexcept;


// Per-layer data-sensitivity descriptor for heterogeneous QS-Auto assignment (qs4 / qs6 / qs8 per layer).
// Rather than picking one global tier purely from memory cutoffs, QS-Auto scores every attention layer
// from its actual weight-data outlier/amplification statistics (W_v crest factor, W_o RMS gain) plus
// structural data role (boundary sink/readout, global-in-SWA, sparse hybrid-GDN, softcap/HD>=256),
// assigns qs8 / qs6 / qs4 per layer by sensitivity, and uses memory budget only as a safety cap
// stepping down the least-sensitive layers first.
struct QsLayerAutoInput {
    uint32_t layer_idx        = 0u;
    bool     active           = false;
    bool     is_boundary      = false; // First or last active attention layer (sink anchor / logit readout)
    bool     is_penultimate   = false; // Second-to-last active attention layer (feeds directly into final readout)
    bool     is_global_in_swa = false; // Global full-attention layer inside an SWA model
    bool     is_swa_local     = false; // Local sliding-window attention layer
    bool     is_sparse_hybrid = false; // Sparse attention layer inside a hybrid GDN/SSM model
    bool     high_sens_arch   = false; // logit_softcap > 0 or head_dim >= 256
    uint32_t gqa_fanout       = 1u;    // n_heads / n_kv_heads
    float    wv_crest         = 0.0f;  // Legacy fallback: within-row W_v crest (0 = unavailable)
    float    wv_chan_skew     = 0.0f;  // Output-axis 16-channel block norm skew of W_v (0 = fallback to wv_crest)
    float    wv_head_skew     = 0.0f;  // Inter-head RMS imbalance of W_v: max_h rms / mean_h rms
    float    wv_rms           = 0.0f;  // Sampled W_v RMS energy (0 = unavailable)
    float    wo_rms           = 0.0f;  // Sampled W_o RMS energy (0 = unavailable)
    float    wo_crest         = 0.0f;  // Sampled W_o within-row spikiness (concentrates Delta_V into residual)
    uint64_t bytes_qs8        = 0u;
    uint64_t bytes_qs6        = 0u;
    uint64_t bytes_qs5        = 0u;
    uint64_t bytes_qs4        = 0u;
};

struct QsLayerAutoPlan {
    std::vector<KVDType> layer_dtypes;
    std::vector<KVDType> min_dtypes;     // Sensitivity floor for live runtime adaptation (never demote below)
    std::vector<float>   layer_scores;
    KVDType              representative = KVDType::Q8_INT6;
    uint32_t             n_qs8          = 0u;
    uint32_t             n_qs6          = 0u;
    uint32_t             n_qs5          = 0u;
    uint32_t             n_qs4          = 0u;
    uint64_t             total_bytes    = 0u;
    bool                 budget_capped  = false;
};

inline QsLayerAutoPlan qs_plan_auto_layer_kv_dtypes(
    const std::vector<QsLayerAutoInput>& layers,
    uint64_t avail_kv_budget,
    uint32_t kv_max_seq_len,
    const QsAutoHints& hints = {}) {
    QsLayerAutoPlan out{};
    const std::size_t n = layers.size();
    out.layer_dtypes.assign(n, KVDType::K6_INT6);
    out.min_dtypes.assign(n, KVDType::K4_INT4);
    out.layer_scores.assign(n, 0.0f);

    std::vector<std::size_t> active_idx;
    active_idx.reserve(n);
    std::vector<float> cskews, hskews, gains, ocrests;
    for (std::size_t i = 0u; i < n; ++i) {
        if (!layers[i].active) continue;
        active_idx.push_back(i);
        const float cs = (layers[i].wv_chan_skew > 0.0f) ? layers[i].wv_chan_skew : layers[i].wv_crest;
        if (cs > 0.0f) cskews.push_back(cs);
        if (layers[i].wv_head_skew > 0.0f) hskews.push_back(layers[i].wv_head_skew);
        if (layers[i].wo_crest     > 0.0f) ocrests.push_back(layers[i].wo_crest);
        const float g = (layers[i].wv_rms > 0.0f && layers[i].wo_rms > 0.0f)
            ? std::sqrt(layers[i].wv_rms * layers[i].wo_rms)
            : ((layers[i].wv_rms > 0.0f) ? layers[i].wv_rms : layers[i].wo_rms);
        if (g > 0.0f) gains.push_back(g);
    }
    if (active_idx.empty()) return out;

    auto median_of = [](std::vector<float>& v, float fallback) -> float {
        if (v.empty()) return fallback;
        std::sort(v.begin(), v.end());
        const std::size_t m = v.size() / 2u;
        return (v.size() & 1u) ? v[m] : 0.5f * (v[m - 1u] + v[m]);
    };
    const float med_cskew  = std::max(1e-4f, median_of(cskews, 1.0f));
    const float med_hskew  = std::max(1e-4f, median_of(hskews, 1.0f));
    const float med_gain   = std::max(1e-6f, median_of(gains, 1.0f));
    const float med_ocrest = std::max(1e-4f, median_of(ocrests, 1.0f));
    const bool  has_wdata  = !cskews.empty() || !gains.empty() || !hskews.empty() || !ocrests.empty();

    // 1. Score every active attention layer from multiplicative attention-path amplification sqrt(||W_v||*||W_o||),
    //    true output-axis 16-channel V-block skew, inter-head energy imbalance, W_o spikiness, GQA fanout,
    //    and downstream error-propagation depth (early roots + penultimate/final readout).
    const std::size_t n_act = active_idx.size();
    for (std::size_t rank = 0u; rank < n_act; ++rank) {
        const std::size_t i = active_idx[rank];
        const auto& L = layers[i];
        const float cs = (L.wv_chan_skew > 0.0f) ? L.wv_chan_skew : L.wv_crest;
        const float g  = (L.wv_rms > 0.0f && L.wo_rms > 0.0f)
            ? std::sqrt(L.wv_rms * L.wo_rms)
            : ((L.wv_rms > 0.0f) ? L.wv_rms : L.wo_rms);
        const float rel_gain   = (g > 0.0f)            ? std::clamp(g            / med_gain,   0.55f, 2.50f) : 1.0f;
        const float rel_cskew  = (cs > 0.0f)           ? std::clamp(cs           / med_cskew,  0.70f, 2.10f) : 1.0f;
        const float rel_hskew  = (L.wv_head_skew > 0.0f) ? std::clamp(L.wv_head_skew / med_hskew,  0.80f, 1.90f) : 1.0f;
        const float rel_ocrest = (L.wo_crest > 0.0f)   ? std::clamp(L.wo_crest   / med_ocrest, 0.75f, 1.80f) : 1.0f;
        float score = has_wdata
            ? (0.45f * rel_gain + 0.30f * rel_cskew + 0.15f * rel_hskew + 0.10f * rel_ocrest)
            : 1.0f;

        // Error-propagation depth sensitivity:
        // - Early layers (frac <= 0.25) compound nonlinearly through every downstream layer.
        // - Penultimate layer (rank == n_act - 2) feeds directly into final readout with minimal residual damping.
        // - Deep interior layers (frac > 0.50) sit on a large residual norm and tolerate pure-INT4 (qs4) cleanly.
        const float frac = (n_act > 1u) ? (static_cast<float>(rank) / static_cast<float>(n_act - 1u)) : 0.5f;
        const bool penultimate = L.is_penultimate || (n_act >= 4u && rank == n_act - 2u);
        if (frac <= 0.25f) {
            score += 0.36f * (1.0f - frac / 0.30f);
        } else if (frac <= 0.50f) {
            score += 0.06f * (1.0f - (frac - 0.25f) / 0.25f);
        } else if (penultimate) {
            score += 0.12f;
        } else {
            score -= 0.18f * std::min(1.0f, (frac - 0.50f) / 0.35f);
        }

        if (L.is_boundary)      score += 0.45f;
        if (L.is_global_in_swa) score += 0.50f;
        if (L.is_sparse_hybrid) score += 0.55f;
        if (L.high_sens_arch)   score += 0.45f;
        if (L.is_swa_local)     score -= 0.14f;
        // High GQA fanout broadcasts each KV head's Delta_V error across many query heads (e.g. 16:1 in Muse-30B).
        if (L.gqa_fanout >= 16u)     score += 0.22f;
        else if (L.gqa_fanout >= 8u) score += 0.11f;

        out.layer_scores[i] = score;

        // 4-tier convex rate-distortion assignment on the KPC paged-32 ladder:
        //   qs8 (Q8_INT8, 272 B/hd) -> sk6 (K6_INT6, 216 B/hd, -20.6%) ->
        //   sk5 (K5_INT5, 200 B/hd, -26.5%) -> sk4 (K4_INT4, 184 B/hd, -32.4%).
        // Under unconstrained memory, allocate across {Q8_INT8, K6_INT6} (~30-40% critical/early/global/readout
        // layers on Q8_INT8, ~60-70% interior/SWA layers on K6_INT6 -> ~233 B/hd, -14% vs qs8 & -54% vs fp16)
        // delivering major real B/hd savings while matching or beating qs6 in KLD.
        // Under tight VRAM or long-context pressure, convex water-filling smoothly compresses the lowest-sensitivity
        // layers down through K6_INT6 -> K5_INT5 -> K4_INT4 (all 6-bit K + Page-0 FP16 sink; up to -32.4% vs qs8 / -64% vs fp16).
        KVDType dt = (score >= 1.12f || frac >= 0.90f) ? KVDType::Q8_INT8 : KVDType::K6_INT6;

        // Sensitivity floor for live runtime adaptation (prevents demoting critical structural anchors and
        // allows zero-sync GPU skipping on locked qs8 anchors like sparse-hybrid or global-in-SWA layers).
        if (dt == KVDType::Q8_INT8 &&
            (L.is_boundary || L.is_global_in_swa || L.is_sparse_hybrid || L.high_sens_arch)) {
            out.min_dtypes[i] = KVDType::Q8_INT8;
        } else if (L.is_boundary || L.is_global_in_swa || L.is_sparse_hybrid || L.high_sens_arch ||
                   frac <= 0.25f || frac >= 0.88f || penultimate ||
                   (dt == KVDType::Q8_INT8 && frac <= 0.50f && !L.is_swa_local)) {
            out.min_dtypes[i] = KVDType::K6_INT6;
        }
        if (out.min_dtypes[i] == KVDType::Q8_INT8) {
            dt = KVDType::Q8_INT8;
        } else if (out.min_dtypes[i] == KVDType::K6_INT6 && dt == KVDType::K5_INT5) {
            dt = KVDType::K6_INT6;
        }
        out.layer_dtypes[i] = dt;
    }

    auto bytes_qs5_for = [&](std::size_t i) -> uint64_t {
        return (layers[i].bytes_qs5 > 0u) ? layers[i].bytes_qs5
                                          : ((layers[i].bytes_qs6 + layers[i].bytes_qs4) / 2u);
    };
    auto layer_bytes = [&](std::size_t i, KVDType dt) -> uint64_t {
        if (dt == KVDType::Q8_INT8) return layers[i].bytes_qs8;
        if (dt == KVDType::K6_INT6 || dt == KVDType::Q8_INT6) return layers[i].bytes_qs6;
        if (dt == KVDType::K5_INT5 || dt == KVDType::Q8_INT5) return bytes_qs5_for(i);
        return layers[i].bytes_qs4;
    };
    uint64_t total = 0u;
    for (std::size_t i : active_idx) total += layer_bytes(i, out.layer_dtypes[i]);

    // 2. Bandwidth / memory budget safety cap: ONLY tighten if total exceeds avail_kv_budget
    //    (or extreme long-context low-BW decode read pressure). Step down LEAST-sensitive layers first
    //    along the convex marginal-KL-per-byte ladder: Q8_INT8 (272) -> K6_INT6 (216) -> K5_INT5 (200) -> K4_INT4 (184)!
    const bool bw_pressure = hints.is_low_bw_backend && kv_max_seq_len >= 24576u &&
                             avail_kv_budget > 0u && total * 100u > avail_kv_budget * 55u;
    const uint64_t target_budget = bw_pressure ? ((avail_kv_budget * 55u) / 100u) : avail_kv_budget;
    if (target_budget > 0u && total > target_budget) {
        out.budget_capped = true;
        auto next_lower = [](KVDType dt) -> KVDType {
            if (dt == KVDType::Q8_INT8) return KVDType::K6_INT6;
            if (dt == KVDType::K6_INT6) return KVDType::K5_INT5;
            if (dt == KVDType::K5_INT5) return KVDType::K4_INT4;
            return KVDType::K4_INT4;
        };
        auto step_cost_mult = [](KVDType dt) -> double {
            if (dt == KVDType::Q8_INT8) return 1.0;  // saves 56 B/hd (-20.6%)
            if (dt == KVDType::K6_INT6) return 4.0;  // K6V6 -> K6V5 (saves 16 B/hd, 6-bit K preserved!)
            return 18.0;                             // K6V5 -> K6V4 (saves 16 B/hd, ~4.5x steeper V noise/byte)
        };
        while (total > target_budget) {
            std::size_t best_i = active_idx.size();
            double best_cost = 1e30;
            for (std::size_t idx = 0u; idx < active_idx.size(); ++idx) {
                const std::size_t i = active_idx[idx];
                const KVDType dt = out.layer_dtypes[i];
                if (dt == KVDType::K4_INT4) continue;
                const KVDType ndt = next_lower(dt);
                const uint64_t cur_b = layer_bytes(i, dt);
                const uint64_t nxt_b = layer_bytes(i, ndt);
                if (nxt_b >= cur_b) continue;
                const double w = std::exp(4.0 * static_cast<double>(std::clamp(out.layer_scores[i], 0.5f, 2.5f) - 1.0f));
                const double cost = w * step_cost_mult(dt);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_i = i;
                }
            }
            if (best_i >= n) break;
            const KVDType dt = out.layer_dtypes[best_i];
            const KVDType ndt = next_lower(dt);
            total = total - layer_bytes(best_i, dt) + layer_bytes(best_i, ndt);
            out.layer_dtypes[best_i] = ndt;
            if (ndt == KVDType::K6_INT6 && out.min_dtypes[best_i] == KVDType::Q8_INT8) out.min_dtypes[best_i] = KVDType::K6_INT6;
            else if (ndt == KVDType::K5_INT5 && (out.min_dtypes[best_i] == KVDType::Q8_INT8 || out.min_dtypes[best_i] == KVDType::K6_INT6)) out.min_dtypes[best_i] = KVDType::K5_INT5;
            else if (ndt == KVDType::K4_INT4) out.min_dtypes[best_i] = KVDType::K4_INT4;
        }
    }

    out.total_bytes = total;
    for (std::size_t i : active_idx) {
        if (out.layer_dtypes[i] == KVDType::Q8_INT8) ++out.n_qs8;
        else if (out.layer_dtypes[i] == KVDType::K6_INT6 || out.layer_dtypes[i] == KVDType::Q8_INT6) ++out.n_qs6;
        else if (out.layer_dtypes[i] == KVDType::K5_INT5 || out.layer_dtypes[i] == KVDType::Q8_INT5) ++out.n_qs5;
        else ++out.n_qs4;
    }
    if (out.n_qs8 >= out.n_qs6 && out.n_qs8 >= out.n_qs5 && out.n_qs8 >= out.n_qs4) out.representative = KVDType::Q8_INT8;
    else if (out.n_qs6 >= out.n_qs5 && out.n_qs6 >= out.n_qs4) out.representative = KVDType::K6_INT6;
    else if (out.n_qs5 >= out.n_qs4) out.representative = KVDType::K5_INT5;
    else out.representative = KVDType::K4_INT4;
    return out;
}

// Returns true iff live V-activation probing could actually promote or demote this layer.
// Allows GPU backends to skip D2H sync completely on immutable/locked qs8 anchors (0 ms overhead).
inline constexpr bool qs_layer_can_adapt_live(
    KVDType current_dt,
    KVDType min_dt,
    bool allow_promote_qs6,
    bool allow_promote_qs8,
    bool allow_promote_qs5 = false) noexcept {
    const bool min_is_4 = (min_dt == KVDType::K4_INT4 || min_dt == KVDType::Q8_INT4);
    const bool min_is_5 = (min_dt == KVDType::K5_INT5 || min_dt == KVDType::Q8_INT5);
    if (current_dt == KVDType::K4_INT4 || current_dt == KVDType::Q8_INT4) return allow_promote_qs5 || allow_promote_qs6 || allow_promote_qs8;
    if (current_dt == KVDType::K5_INT5 || current_dt == KVDType::Q8_INT5) return allow_promote_qs6 || allow_promote_qs8 || min_is_4;
    if (current_dt == KVDType::K6_INT6 || current_dt == KVDType::Q8_INT6) return allow_promote_qs8 || min_is_4 || min_is_5;
    if (current_dt == KVDType::Q8_INT8) return min_is_4 || min_is_5;
    return false;
}

// Live runtime prompt-data sensitivity decision for a single layer across the 4-tier ladder (qs4/qs5/qs6/qs8):
//   1) True post-RHT pure-INT4 (Q8_INT4) V reconstruction error:
//      rel_err_int4 (overall L2), max_head_rel_err_int4 (worst head), max_chan_err_int4 (worst channel / head RMS).
//   2) Dimensionless live residual-stream injection ratio:
//      R_l = ||V_l||_rms * gate_l * ||W_o||_rms * sqrt(Q_dim) / ||h_in_l||_rms
//      normalized against early-layer baseline (rel_res_ratio = R_l / R_early) and recent 6-layer local median
//      (loc_res_ratio = R_l / R_local). Pass 0.0f when residual telemetry is unavailable.
inline constexpr KVDType qs_adapt_layer_kv_dtype_from_live_v(
    KVDType current_dt,
    KVDType min_dt,
    float rel_err_int4,
    float max_head_rel_err_int4,
    float max_chan_err_int4,
    bool allow_promote_qs6,
    bool allow_promote_qs8,
    float rel_res_ratio = 0.0f,
    float loc_res_ratio = 0.0f,
    float layer_frac = 0.5f,
    bool allow_promote_qs5 = true,
    float k_rel_err_6 = 0.0f) noexcept {
    // Only adapt QS-Auto integer KV tiers (supports both KPC {K4/K5/K6/Q8_INT8} and legacy {Q8_INT4/5/6/8}).
    const bool is_kpc_ladder = kv_dtype_is_kpc(current_dt) || kv_dtype_is_kpc(min_dt);
    const KVDType t4 = is_kpc_ladder ? KVDType::K4_INT4 : KVDType::Q8_INT4;
    const KVDType t5 = is_kpc_ladder ? KVDType::K5_INT5 : KVDType::Q8_INT5;
    const KVDType t6 = is_kpc_ladder ? KVDType::K6_INT6 : KVDType::Q8_INT6;
    const KVDType t8 = KVDType::Q8_INT8;
    const bool is4 = (current_dt == KVDType::K4_INT4 || current_dt == KVDType::Q8_INT4);
    const bool is5 = (current_dt == KVDType::K5_INT5 || current_dt == KVDType::Q8_INT5);
    const bool is6 = (current_dt == KVDType::K6_INT6 || current_dt == KVDType::Q8_INT6);
    const bool is8 = (current_dt == KVDType::Q8_INT8);
    if (!is4 && !is5 && !is6 && !is8) {
        return current_dt;
    }
    const bool min_is_4 = (min_dt == KVDType::K4_INT4 || min_dt == KVDType::Q8_INT4);
    const bool min_is_5 = (min_dt == KVDType::K5_INT5 || min_dt == KVDType::Q8_INT5);
    const bool is_sub6  = (is4 || is5);

    // 0. Live K-probe: extreme intra-page K-channel spikes that stress 6-bit per-channel K -> promote to qs8 (8-bit RHT-32 K).
    if (is_kpc_ladder && !is8 && k_rel_err_6 >= 0.025f && allow_promote_qs8) {
        return t8;
    }

    // 1. Genuine post-RHT INT4 outlier spike -> promote to qs8 (else t6, else t5 under tight budget).
    const bool severe_v_spike = (rel_err_int4 >= 0.088f || max_head_rel_err_int4 >= 0.125f || max_chan_err_int4 >= 0.68f);
    const bool mod_v_spike    = (rel_err_int4 >= 0.070f || max_head_rel_err_int4 >= 0.095f || max_chan_err_int4 >= 0.50f);
    if (severe_v_spike) {
        if (allow_promote_qs8) return t8;
        if (is_sub6 && allow_promote_qs6) return t6;
        if (is4 && allow_promote_qs5) return t5;
        return current_dt;
    }
    if (is_sub6 && mod_v_spike) {
        if (allow_promote_qs6) return t6;
        if (is4 && allow_promote_qs5) return t5;
    }

    // 2. Live residual-stream injection sensitivity (dimensionless R_l / R_early & local spike R_l / R_local):
    if (rel_res_ratio > 0.0f && loc_res_ratio > 0.0f) {
        const bool strong_res_to_8 =
            (rel_res_ratio >= 1.35f && loc_res_ratio >= 1.20f) ||
            (is6 &&
             ((rel_res_ratio >= 0.85f && loc_res_ratio >= 0.98f && layer_frac <= 0.22f) ||
              (loc_res_ratio >= 1.22f && rel_res_ratio >= 0.22f)));
        const bool mod_res_to_6 =
            (rel_res_ratio >= 1.22f && loc_res_ratio >= 1.10f) ||
            (loc_res_ratio >= 1.24f && rel_res_ratio >= 0.18f);
        if (strong_res_to_8) {
            if (allow_promote_qs8) return t8;
            if (is_sub6 && allow_promote_qs6) return t6;
            if (is4 && allow_promote_qs5) return t5;
            return current_dt;
        }
        if (is_sub6 && mod_res_to_6) {
            if (allow_promote_qs6) return t6;
            if (is4 && allow_promote_qs5) return t5;
        }
        if (layer_frac < 0.88f && rel_err_int4 > 0.0f) {
            if (is8 && (min_is_4 || min_is_5) &&
                rel_res_ratio < 0.24f && loc_res_ratio < 0.78f &&
                rel_err_int4 < 0.066f && max_head_rel_err_int4 < 0.086f) {
                return t6;
            }
            if (is6 && (min_is_4 || min_is_5) &&
                ((!allow_promote_qs8 && rel_res_ratio < 0.22f && loc_res_ratio < 0.72f) ||
                 (rel_res_ratio < 0.12f && loc_res_ratio < 0.50f)) &&
                rel_err_int4 < 0.064f && max_head_rel_err_int4 < 0.082f) {
                return t5;
            }
            if (is5 && min_is_4 &&
                rel_res_ratio < 0.12f && loc_res_ratio < 0.50f &&
                rel_err_int4 < 0.060f && max_head_rel_err_int4 < 0.075f) {
                return t4;
            }
        }
    }

    // 3. Fallback smooth-V demotion when residual telemetry is absent or neutral (never demote in readout zone).
    if (layer_frac < 0.88f && rel_err_int4 > 0.0f) {
        if (is8 && (min_is_4 || min_is_5) &&
            rel_err_int4 < 0.052f && max_head_rel_err_int4 < 0.065f && max_chan_err_int4 < 0.30f) {
            return t6;
        }
        if (is6 && (min_is_4 || min_is_5) && !allow_promote_qs8 &&
            rel_err_int4 < 0.052f && max_head_rel_err_int4 < 0.066f && max_chan_err_int4 < 0.30f) {
            return t5;
        }
        if (is5 && min_is_4 &&
            rel_err_int4 < 0.048f && max_head_rel_err_int4 < 0.060f && max_chan_err_int4 < 0.26f) {
            return t4;
        }
    }
    return current_dt;
}

} // namespace si
