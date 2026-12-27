#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "model/model_config.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"

namespace si {

inline const WeightTensor* arch_find_tensor(const ModelArchive& archive,
                                            std::initializer_list<std::string> names) noexcept {
    for (const auto& n : names) {
        if (const WeightTensor* w = archive.find_tensor(n)) return w;
    }
    return nullptr;
}

inline std::size_t arch_tensor_numel(const WeightTensor& wt) noexcept {
    if (wt.shape.empty()) return 0u;
    std::size_t n = 1u;
    for (int64_t d : wt.shape) n *= static_cast<std::size_t>(std::max<int64_t>(0, d));
    return n;
}

inline Status arch_decode_tensor_f32(const WeightTensor& wt, std::vector<float>& out) {
    if (!wt.data) return Status::invalid_argument("Null weight tensor data: " + wt.name);
    const std::size_t total = arch_tensor_numel(wt);
    out.resize(total);
    if (total == 0u) return Status::ok();
    if (wt.dtype == DType::F32) {
        std::memcpy(out.data(), wt.data, total * sizeof(float));
    } else if (wt.shape.size() >= 2u) {
        const uint64_t cols = static_cast<uint64_t>(wt.shape.back());
        const uint64_t rows = (cols > 0u) ? (total / cols) : 0u;
        const std::size_t rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(cols));
        const auto* base = static_cast<const uint8_t*>(wt.data);
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(wt.dtype, base + r * rb, out.data() + r * cols, static_cast<uint32_t>(cols))) {
                return Status::invalid_argument("Unsupported F32 decode dtype for " + wt.name);
            }
        }
    } else if (!dequantize_row(wt.dtype, wt.data, out.data(), static_cast<uint32_t>(total))) {
        return Status::invalid_argument("Unsupported F32 decode dtype for " + wt.name);
    }
    if (wt.tensor_scale != 1.0f && wt.tensor_scale != 0.0f) {
        for (float& v : out) v *= wt.tensor_scale;
    }
    return Status::ok();
}

inline Status arch_upload_f32_vec(Device& dev, const std::vector<float>& vec, BufferPtr& out_buf) {
    const std::size_t bytes = vec.size() * sizeof(float);
    auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    if (bytes > 0u) {
        Status st = dev.copy_to_device(**b_or, 0, vec.data(), bytes);
        if (!st) return st;
    }
    out_buf = std::move(*b_or);
    return Status::ok();
}

inline StatusOr<WeightBuf> arch_upload_f32_vec_wb(Device& dev, const std::vector<float>& vec) {
    BufferPtr buf;
    if (Status st = arch_upload_f32_vec(dev, vec, buf); !st) return st;
    WeightBuf wb;
    wb.device = &dev;
    wb.buf = std::move(buf);
    wb.dtype = DType::F32;
    wb.tensor_scale = 1.0f;
    return wb;
}

inline Status arch_upload_matrix(Device& dev, const WeightTensor& wt,
                                 BufferPtr& out_buf, DType& out_dt, float& out_scale) {
    if (!wt.data) return Status::invalid_argument("Null matrix weight: " + wt.name);
    out_dt = wt.dtype;
    out_scale = (wt.tensor_scale != 0.0f) ? wt.tensor_scale : 1.0f;
    if (wt.shape.size() >= 2u) {
        const uint32_t rows = static_cast<uint32_t>(wt.shape[0]);
        const uint32_t cols = static_cast<uint32_t>(wt.shape[1]);
        auto opt = dev.upload_quantized_weight(wt.dtype, wt.data, rows, cols, MemDomain::DeviceLocal);
        if (opt.is_ok()) {
            out_buf = std::move(*opt);
            return Status::ok();
        }
    }
    auto b_or = dev.allocate(wt.nbytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    if (wt.nbytes > 0u) {
        Status st = dev.copy_to_device(**b_or, 0, wt.data, wt.nbytes);
        if (!st) return st;
    }
    out_buf = std::move(*b_or);
    return Status::ok();
}

inline StatusOr<WeightBuf> arch_upload_matrix_wb(Device& dev, const WeightTensor& wt) {
    WeightBuf wb;
    wb.device = &dev;
    if (Status st = arch_upload_matrix(dev, wt, wb.buf, wb.dtype, wb.tensor_scale); !st) return st;
    return wb;
}

inline float arch_sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float arch_silu_f32(float x) noexcept {
    return x * arch_sigmoid_f32(x);
}

inline void arch_rmsnorm_f32_rows(const float* in, const float* w, float* out,
                                  uint32_t rows, uint32_t cols, float eps) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = in + static_cast<std::size_t>(r) * cols;
        float* y = out + static_cast<std::size_t>(r) * cols;
        double sum_sq = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            const double v = static_cast<double>(x[c]);
            sum_sq += v * v;
        }
        const float inv = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(cols) + static_cast<double>(eps)));
        if (w) {
            for (uint32_t c = 0; c < cols; ++c) y[c] = x[c] * inv * w[c];
        } else {
            for (uint32_t c = 0; c < cols; ++c) y[c] = x[c] * inv;
        }
    }
}

} // namespace si
