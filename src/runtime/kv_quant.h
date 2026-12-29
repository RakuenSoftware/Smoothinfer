#pragma once

#include <cstdint>
#include <string_view>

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
    return false;
}

inline constexpr bool kv_dtype_is_rotated(KVDType dt) noexcept {
    return dt == KVDType::I4R || dt == KVDType::I6R;
}

// Forward orthogonal rotation R x = H (D x) / sqrt(n) for power-of-2 n (no-op if non-pow2).
void kv_fwht_rotate(float* x, uint32_t n) noexcept;

// Inverse orthogonal rotation R^T y = D (H y) / sqrt(n) for power-of-2 n (exact inverse of kv_fwht_rotate).
void kv_fwht_unrotate(float* y, uint32_t n) noexcept;

// Encodes n_heads contiguous F32 heads [n_heads, head_dim] into packed KVDType format
// (stride = kv_head_stride_bytes(dt, head_dim)).
void kv_encode_heads(KVDType dt, const float* src, uint8_t* dst,
                     uint32_t n_heads, uint32_t head_dim) noexcept;

// Decodes a single head in packed KVDType format into dst[0..head_dim-1].
// Note: for I4R, decodes into the rotated basis (if unrotate == false) or model basis (if true).
void kv_decode_head(KVDType dt, const uint8_t* src, float* dst,
                    uint32_t head_dim, bool unrotate_i4r = false) noexcept;

} // namespace si
