#pragma once

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "model/model_config.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

// Shared device-resident weight matrix handle for multimodal encoders (VisionEncoder / AudioEncoder).
struct MmDevMat {
    BufferPtr buf;
    DType dtype = DType::F32;
    float scale = 1.0f;
    bool valid() const noexcept { return buf != nullptr; }
};

// Reusable device scratch buffers for multimodal linear & bidirectional attention ops.
struct MmScratch {
    BufferPtr a, c, q, k, v, o;
};

inline float mm_gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float mm_gelu_exact_f32(float x) noexcept {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float mm_silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

void mm_layer_norm_f32(const float* x, const std::vector<float>& w, const std::vector<float>& b,
                       float* y, uint32_t rows, uint32_t cols, float eps) noexcept;

void mm_rms_norm_f32(const float* x, const std::vector<float>& w,
                     float* y, uint32_t rows, uint32_t cols, float eps) noexcept;

void mm_add_inplace_f32(float* dst, const float* src, std::size_t n) noexcept;
void mm_swiglu_inplace_f32(float* gate, const float* up, std::size_t n) noexcept;
void mm_act_inplace_f32(float* x, std::size_t n, bool use_gelu, bool gelu_tanh) noexcept;

// Decodes standard or URL-safe base64 bytes (strips optional data:...;base64, prefix and whitespace).
StatusOr<std::vector<uint8_t>> mm_decode_base64_bytes(std::string_view input);

const WeightTensor* mm_find_any(const ModelArchive& ar, std::initializer_list<std::string> names) noexcept;
std::vector<float> mm_decode_tensor_f32(const WeightTensor& wt);

Status mm_ensure_dev_buf(Device& dev, BufferPtr& slot, std::size_t bytes);
StatusOr<MmDevMat> mm_upload_weight(Device& dev, const WeightTensor& wt);

// Runs C = A @ W^T + bias on dev using persistent scratch buffers.
Status mm_run_linear(Device& dev, MmScratch& sc,
                     const std::vector<float>& a_host, const MmDevMat& w,
                     const std::vector<float>& bias, std::vector<float>& c_host,
                     uint32_t M, uint32_t N, uint32_t K);

// Runs bidirectional multi-head self-attention on dev using persistent scratch buffers.
Status mm_run_bidirectional_attn(Device& dev, MmScratch& sc,
                                 const std::vector<float>& q, const std::vector<float>& k,
                                 const std::vector<float>& v, std::vector<float>& out,
                                 uint32_t seq, uint32_t n_heads, uint32_t head_dim);

} // namespace si
