#pragma once

#include <cstdint>
#include <string_view>

#include <vector>
#include "smoothinfer/tensor.h"

namespace si {

// Exact deterministic Hadamard sign-flip mask from Smooth-Radiance r3d_kv_i4r.h (up to head_dim=512).
inline constexpr uint32_t kKvI4rSigns[16] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
    0x9d1c3a5bu, 0x2f48e163u, 0xc7a904d2u, 0x518b6e0fu,
    0xe432d987u, 0x7b6510acu, 0x0c9fa374u, 0xd8534be1u,
};

inline bool parse_kv_dtype(std::string_view s, KVDType& out) noexcept {
    if (s == "f32" || s == "F32" || s == "fp32") { out = KVDType::F32; return true; }
    if (s == "f16" || s == "F16" || s == "fp16") { out = KVDType::F16; return true; }
    if (s == "i8"  || s == "I8"  || s == "q8" || s == "q8_0") { out = KVDType::I8; return true; }
    if (s == "i4r" || s == "I4R" || s == "q4r") { out = KVDType::I4R; return true; }
    if (s == "i6r" || s == "I6R" || s == "q6r") { out = KVDType::I6R; return true; }
    if (s == "nvfp4" || s == "NVFP4" || s == "fp4" || s == "FP4") { out = KVDType::NVFP4; return true; }
    if (s == "fp8"   || s == "FP8"   || s == "e4m3") { out = KVDType::FP8; return true; }
    if (s == "mxfp8" || s == "MXFP8" || s == "mx8")  { out = KVDType::MXFP8; return true; }
    if (s == "mxfp4" || s == "MXFP4" || s == "mx4")  { out = KVDType::MXFP4; return true; }
    if (s == "q8-nvfp4" || s == "q8_nvfp4" || s == "Q8_NVFP4" || s == "Q8-NVFP4") { out = KVDType::Q8_NVFP4; return true; }
    if (s == "f16-nvfp4" || s == "f16_nvfp4" || s == "F16_NVFP4" || s == "F16-NVFP4" ||
        s == "fp16-nvfp4" || s == "fp16_nvfp4" || s == "FP16_NVFP4" || s == "FP16-NVFP4") {
        out = KVDType::F16_NVFP4;
        return true;
    }
    if (s == "q8-int4" || s == "q8_int4" || s == "Q8_INT4" || s == "Q8-INT4" ||
        s == "q8-int4-1p" || s == "q8_int4_1p" || s == "Q8_INT4_1P" || s == "Q8-INT4-1P" ||
        s == "q8-nvint4" || s == "q8_nvint4" || s == "Q8_NVINT4" || s == "Q8-NVINT4" ||
        s == "q8-e0m3" || s == "q8_e0m3") {
        out = KVDType::Q8_INT4;
        return true;
    }
    if (s == "f16-int4" || s == "f16_int4" || s == "F16_INT4" || s == "F16-INT4" ||
        s == "fp16-int4" || s == "fp16_int4" || s == "FP16_INT4" || s == "FP16-INT4" ||
        s == "f16-int4-1p" || s == "f16_int4_1p" || s == "F16_INT4_1P" || s == "F16-INT4-1P" ||
        s == "f16-nvint4" || s == "f16_nvint4" || s == "F16_NVINT4" || s == "F16-NVINT4" ||
        s == "fp16-nvint4" || s == "fp16_nvint4" || s == "f16-e0m3" || s == "f16_e0m3") {
        out = KVDType::F16_INT4;
        return true;
    }
    if (s == "q8-int4-2p" || s == "q8_int4_2p" || s == "Q8_INT4_2P" || s == "Q8-INT4-2P" ||
        s == "q8-nvint4-2p" || s == "q8_nvint4_2p") {
        out = KVDType::Q8_INT4_2P;
        return true;
    }
    if (s == "f16-int4-2p" || s == "f16_int4_2p" || s == "F16_INT4_2P" || s == "F16-INT4-2P" ||
        s == "fp16-int4-2p" || s == "fp16_int4_2p" ||
        s == "f16-nvint4-2p" || s == "f16_nvint4_2p") {
        out = KVDType::F16_INT4_2P;
        return true;
    }
    if (s == "q8-int4-j2p" || s == "q8_int4_j2p" || s == "Q8_INT4_J2P" || s == "Q8-INT4-J2P" ||
        s == "q8-nvint4-j2p" || s == "q8_nvint4_j2p" || s == "Q8_NVINT4_J2P" || s == "Q8-NVINT4-J2P" ||
        s == "q8-e0m3-j2p" || s == "q8_e0m3_j2p") {
        out = KVDType::Q8_INT4_J2P;
        return true;
    }
    if (s == "f16-int4-j2p" || s == "f16_int4_j2p" || s == "F16_INT4_J2P" || s == "F16-INT4-J2P" ||
        s == "fp16-int4-j2p" || s == "fp16_int4_j2p" ||
        s == "f16-nvint4-j2p" || s == "f16_nvint4_j2p" || s == "F16_NVINT4_J2P" || s == "F16-NVINT4-J2P" ||
        s == "fp16-nvint4-j2p" || s == "fp16_nvint4_j2p" || s == "f16-e0m3-j2p" || s == "f16_e0m3_j2p") {
        out = KVDType::F16_INT4_J2P;
        return true;
    }
    if (s == "q8-int5" || s == "q8_int5" || s == "Q8_INT5" || s == "Q8-INT5") {
        out = KVDType::Q8_INT5;
        return true;
    }
    if (s == "q8-int6" || s == "q8_int6" || s == "Q8_INT6" || s == "Q8-INT6") {
        out = KVDType::Q8_INT6;
        return true;
    }
    if (s == "q8-int8" || s == "q8_int8" || s == "Q8_INT8" || s == "Q8-INT8" ||
        s == "q8-q8" || s == "q8_q8") {
        out = KVDType::Q8_INT8;
        return true;
    }
    if (s == "f16-int8" || s == "f16_int8" || s == "F16_INT8" || s == "F16-INT8" ||
        s == "fp16-int8" || s == "fp16_int8" || s == "FP16_INT8" || s == "FP16-INT8" ||
        s == "f16-q8" || s == "f16_q8" || s == "fp16-q8" || s == "fp16_q8") {
        out = KVDType::F16_INT8;
        return true;
    }
    if (s == "sk4" || s == "SK4" || s == "k4-int4" || s == "k4_int4" || s == "K4_INT4" || s == "K4-INT4" || s == "kpc4") {
        out = KVDType::K4_INT4;
        return true;
    }
    if (s == "sk5" || s == "SK5" || s == "k5-int5" || s == "k5_int5" || s == "K5_INT5" || s == "K5-INT5" || s == "kpc5") {
        out = KVDType::K5_INT5;
        return true;
    }
    if (s == "sk6" || s == "SK6" || s == "k6-int6" || s == "k6_int6" || s == "K6_INT6" || s == "K6-INT6" || s == "kpc6") {
        out = KVDType::K6_INT6;
        return true;
    }
    return false;
}

inline constexpr bool kv_dtype_is_rotated(KVDType dt) noexcept {
    return dt == KVDType::I4R || dt == KVDType::I6R;
}

// Forward orthogonal rotation R x = H (D x) / sqrt(n) for power-of-2 n (no-op if non-pow2).
void kv_fwht_rotate(float* x, uint32_t n) noexcept;

// Inverse orthogonal rotation R^T y = D (H y) / sqrt(n) for power-of-2 n (exact inverse of kv_fwht_rotate).
void kv_fwht_unrotate(float* y, uint32_t n) noexcept;

// Per-block orthogonal Randomized Hadamard Transform R_B x = H_B (D x) / sqrt(B)
// applied independently to each B-element block (B = 16 or 32, using kKvI4rSigns).
void kv_rht_block_rotate(float* x, uint32_t head_dim, uint32_t blk) noexcept;
void kv_rht_block_unrotate(float* y, uint32_t head_dim, uint32_t blk) noexcept;

// Encodes n_heads contiguous F32 heads [n_heads, head_dim] into packed KVDType format
// (stride = kv_head_stride_bytes(dt, head_dim)).
void kv_encode_heads(KVDType dt, const float* src, uint8_t* dst,
                     uint32_t n_heads, uint32_t head_dim) noexcept;

// Decodes a single head in packed KVDType format into dst[0..head_dim-1].
// Note: for I4R, decodes into the rotated basis (if unrotate == false) or model basis (if true).
void kv_decode_head(KVDType dt, const uint8_t* src, float* dst,
                    uint32_t head_dim, bool unrotate_i4r = false) noexcept;

// X05 Four-Over-Six NVFP4 encoder: evaluates both amax/6 and amax/4 E4M3FN micro-scales per
// 16-element block and selects the lower block MSE at zero extra storage bits.
void kv_encode_nvfp4_heads_x05(const float* src, uint8_t* dst,
                               uint32_t n_heads, uint32_t head_dim) noexcept;
void kv_encode_nvfp4_heads_plain(const float* src, uint8_t* dst,
                                 uint32_t n_heads, uint32_t head_dim) noexcept;

// Independent K/V encoders & decoders (support mixed KVDType::Q8_NVFP4 where K=I8, V=NVFP4+X05).
void kv_encode_k_heads(KVDType dt, const float* src, uint8_t* dst,
                       uint32_t n_heads, uint32_t head_dim) noexcept;
void kv_encode_v_heads(KVDType dt, const float* src, uint8_t* dst,
                       uint32_t n_heads, uint32_t head_dim) noexcept;
void kv_decode_k_head(KVDType dt, const uint8_t* src, float* dst,
                      uint32_t head_dim, bool unrotate_i4r = false) noexcept;
void kv_decode_v_head(KVDType dt, const uint8_t* src, float* dst,
                      uint32_t head_dim, bool unrotate_i4r = false) noexcept;

// Paged-32 per-channel affine K store (supports full-page batch prefill AND in-place incremental
// partial-page M=1 streaming append with zero separate tail buffer) & single-token decoder.
void kv_store_kpc_pages(KVDType dt, const float* k_src, uint8_t* k_dst_base,
                        uint32_t dst_pos_offset, uint32_t seq_q,
                        uint32_t n_kv_heads, uint32_t head_dim,
                        uint32_t base_pg = 0u) noexcept;
void kv_decode_kpc_head(KVDType dt, const uint8_t* k_base,
                        uint32_t token_pos, uint32_t kv_h,
                        uint32_t n_kv_heads, uint32_t head_dim,
                        float* dst) noexcept;

// T03/X03 bounded post-RoPE diagonal K/Q equalization:
// Computes t_k[d] in [1/cap, cap] and inv_t_k[d] = 1/t_k[d] so that K' = K * t_k and Q' = Q * inv_t_k
// preserve Q'.K' == Q.K identically in float while suppressing K channel outliers before quantization.
void kv_compute_kq_equalizer(const float* k_calib, const float* q_calib,
                             uint32_t n_k_vecs, uint32_t n_q_vecs,
                             uint32_t head_dim, float alpha, float cap,
                             float* out_tk, float* out_inv_tk) noexcept;

void kv_apply_diag_scale(const float* src, float* dst, const float* diag,
                         uint32_t n_vecs, uint32_t head_dim) noexcept;

// Calibrated per-head Q8/NVFP4 fidelity profile (PR #147 X02/X03/X04/X05/X07/X17).
// Preserves fixed 208 B/head/token layout at d=128 with zero per-token residual metadata.
struct Q8NVFP4CalibProfile {
    uint32_t head_dim = 0u;
    std::vector<float> k_mean;     // Optional X04 calibrated post-RoPE K channel mean
    std::vector<float> v_mean;     // Optional X04 calibrated V channel mean (added once to normalized O)
    std::vector<float> tk;         // Optional T03/X03 diagonal K equalizer
    std::vector<float> inv_tk;     // Exact inverse 1/tk absorbed into Q once
    std::vector<float> v_sens;     // Optional X07 per-channel V sensitivity weights
    float k_headroom = 1.00f;      // X17 scale headroom multiplier for K
    float v_headroom = 1.03f;      // X17 scale headroom multiplier for V (prevents E4M3 round-down clip)
    bool use_soar = true;          // X02 joint outer+micro scale & decoupled least-squares stored scale
};

// Fits a calibrated Q8NVFP4CalibProfile from held-out calibration K/Q/V samples (and optional W sensitivity).
Q8NVFP4CalibProfile kv_fit_q8_nvfp4_profile(const float* k_calib, const float* q_calib,
                                            const float* v_calib, uint32_t n_kv_vecs,
                                            uint32_t n_q_vecs, uint32_t head_dim,
                                            const float* v_sens_opt = nullptr,
                                            bool enable_centering = true,
                                            bool enable_kq_eq = true,
                                            float eq_alpha = 0.5f, float eq_cap = 8.0f) noexcept;

// Encodes K (132B@128) and V (76B@128) using a calibrated Q8NVFP4CalibProfile (SOAR + Sens46 + Centering + T03).
void kv_encode_q8_nvfp4_k_calibrated(const float* src, uint8_t* dst, uint32_t n_heads,
                                     const Q8NVFP4CalibProfile& prof) noexcept;
void kv_encode_q8_nvfp4_v_calibrated(const float* src, uint8_t* dst, uint32_t n_heads,
                                     const Q8NVFP4CalibProfile& prof) noexcept;

} // namespace si
