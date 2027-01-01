#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "comm/transfer.h"
#include "core/log.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "model/mmap_file.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {


const WeightTensor* find_any(const ModelArchive& ar, std::initializer_list<std::string> names) {
    return arch_find_tensor(ar, names);
}

uint64_t query_host_mem_available_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t val_kb = 0;
    std::string unit;
    while (f >> key >> val_kb >> unit) {
        if (key == "MemAvailable:") return val_kb * 1024ULL;
    }
    return 0;
}

StatusOr<WeightBuf> upload_raw_slice(Device& dev, DType src_dt, const void* src_data,
                                     uint64_t rows, uint64_t cols, bool force_f32,
                                     MemDomain pref_domain = MemDomain::DeviceLocal,
                                     bool quant_bf16_to_q8 = false) {
    if (!force_f32 && quant_bf16_to_q8 && src_dt == DType::BF16 && rows > 0 && cols >= 32u && (cols & 31u) == 0u &&
        (dev.info().supported_quants & QuantBit::Q8_0) != 0) {
        const std::size_t nb = static_cast<std::size_t>(cols) >> 5u;
        const std::size_t row_q8_bytes = nb * sizeof(BlockQ8_0);
        std::vector<uint8_t> q8_buf(static_cast<std::size_t>(rows) * row_q8_bytes);
        const auto* src_bf = static_cast<const uint16_t*>(src_data);
        auto quant_rows = [&](std::size_t rb_i, std::size_t re_i) {
            for (std::size_t r = rb_i; r < re_i; ++r) {
                const uint16_t* srow = src_bf + r * cols;
                auto* dst_b = reinterpret_cast<BlockQ8_0*>(q8_buf.data() + r * row_q8_bytes);
                for (std::size_t b = 0; b < nb; ++b) {
                    float fv[32];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        fv[j] = bf16_to_f32(srow[b * 32u + j]);
                        const float av = std::fabs(fv[j]);
                        if (av > amax) amax = av;
                    }
                    const float d = amax / 127.0f;
                    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    dst_b[b].d = f32_to_f16(d);
                    for (int j = 0; j < 32; ++j) {
                        const int q = std::clamp<int>(static_cast<int>(std::lround(fv[j] * id)), -127, 127);
                        dst_b[b].qs[j] = static_cast<int8_t>(q);
                    }
                }
            }
        };
        if (rows >= 256u) {
            static ThreadPool q8_pool;
            q8_pool.parallel_for(static_cast<std::size_t>(rows), quant_rows);
        } else {
            quant_rows(0u, static_cast<std::size_t>(rows));
        }
        auto buf_or = dev.allocate(q8_buf.size(), pref_domain);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, q8_buf.data(), q8_buf.size());
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::Q8_0, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
    }
    // On HIP, transparently repack uniform-scale 2D BlockNVFP4 (40B/64) to per-row split NVFP4_SPLIT (36B/64)
    // for 10% lower VRAM bandwidth + RDNA3 fast 2-op FP8/E2M1 GEMV, fused QKVG & fused Gate+Up+SiLU!
    if (!force_f32 && dev.info().backend_name == "hip" && src_dt == DType::NVFP4 &&
        rows > 0 && cols >= 64u && (cols & 63u) == 0u &&
        (dev.info().supported_quants & QuantBit::NVFP4_SPLIT) != 0) {
        const std::size_t nb = static_cast<std::size_t>(cols) >> 6u;
        const std::size_t total_blks = static_cast<std::size_t>(rows) * nb;
        const auto* src_blk = static_cast<const BlockNVFP4*>(src_data);
        const float d0 = src_blk[0].d;
        bool uniform_d = true;
        for (std::size_t i = 1; i < total_blks; ++i) {
            if (src_blk[i].d != d0) { uniform_d = false; break; }
        }
        if (uniform_d) {
            const std::size_t nib_cols = static_cast<std::size_t>(cols) >> 1u;
            const std::size_t sc_cols = static_cast<std::size_t>(cols) >> 4u;
            const std::size_t dst_rb = nib_cols + sc_cols;
            const std::size_t dst_bytes = static_cast<std::size_t>(rows) * dst_rb;
            std::vector<uint8_t> split_buf(dst_bytes);
            auto pack_rows = [&](std::size_t rb_i, std::size_t re_i) {
                for (std::size_t r = rb_i; r < re_i; ++r) {
                    const BlockNVFP4* br = src_blk + r * nb;
                    uint8_t* drow = split_buf.data() + r * dst_rb;
                    uint8_t* dsc = drow + nib_cols;
                    for (std::size_t b = 0; b < nb; ++b) {
                        std::memcpy(drow + (b << 5u), br[b].qs, 32u);
                        std::memcpy(dsc + (b << 2u), br[b].sc, 4u);
                    }
                }
            };
            if (rows >= 256u) {
                static ThreadPool nv_pool;
                nv_pool.parallel_for(static_cast<std::size_t>(rows), pack_rows);
            } else {
                pack_rows(0u, static_cast<std::size_t>(rows));
            }
            auto buf_or = dev.allocate(dst_bytes, pref_domain);
            if (!buf_or) return buf_or.status();
            Status st = dev.copy_to_device(**buf_or, 0, split_buf.data(), dst_bytes);
            if (!st) return st;
            WeightBuf wb{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::NVFP4_SPLIT, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
            wb.tensor_scale = d0;
            return wb;
        }
    }
    const uint64_t numel = rows * cols;
    if (force_f32) {
        std::vector<float> tmp(static_cast<std::size_t>(numel));
        if (src_dt == DType::F32) {
            std::memcpy(tmp.data(), src_data, tmp.size() * sizeof(float));
        } else {
            const std::size_t row_bytes = dtype_nbytes(src_dt, static_cast<std::size_t>(cols));
            const auto* sb = static_cast<const uint8_t*>(src_data);
            for (uint64_t r = 0; r < rows; ++r) {
                if (!dequantize_row(src_dt, sb + r * row_bytes,
                                    tmp.data() + r * cols, static_cast<uint32_t>(cols))) {
                    return Status::unimplemented(std::string("Cannot dequantize dtype ") + dtype_name(src_dt));
                }
            }
        }
        auto buf_or = dev.allocate(tmp.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, tmp.data(), tmp.size() * sizeof(float));
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::F32, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
    }

    // Keep native compressed/quantized format if target device supports it natively!
    if ((dev.info().supported_quants & dtype_to_quant_bit(src_dt)) != 0) {
        if (auto opt_buf = dev.upload_quantized_weight(src_dt, src_data, rows, cols, pref_domain); opt_buf.is_ok()) {
            return WeightBuf{.device = &dev, .buf = std::move(*opt_buf), .dtype = src_dt, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
        }
        const std::size_t nbytes = static_cast<std::size_t>(rows) *
                                   dtype_nbytes(src_dt, static_cast<std::size_t>(cols));
        auto buf_or = dev.allocate(nbytes, pref_domain);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, src_data, nbytes);
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = src_dt, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
    }

    // Fallback: dequantize row-by-row into F16 (if supported) or F32 for devices without native K-quant shaders.
    const bool use_f16 = (dev.info().supported_quants & QuantBit::F16) != 0;
    const std::size_t row_bytes = dtype_nbytes(src_dt, static_cast<std::size_t>(cols));
    const auto* sb = static_cast<const uint8_t*>(src_data);
    std::vector<float> row_f32(static_cast<std::size_t>(cols));

    if (use_f16) {
        std::vector<uint16_t> out_f16(static_cast<std::size_t>(numel));
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(src_dt, sb + r * row_bytes, row_f32.data(), static_cast<uint32_t>(cols))) {
                return Status::unimplemented(std::string("Cannot dequantize dtype ") + dtype_name(src_dt));
            }
            for (uint64_t c = 0; c < cols; ++c) {
                out_f16[r * cols + c] = f32_to_f16(row_f32[c]);
            }
        }
        auto buf_or = dev.allocate(out_f16.size() * sizeof(uint16_t), MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, out_f16.data(), out_f16.size() * sizeof(uint16_t));
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::F16, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
    } else {
        std::vector<float> out_f32(static_cast<std::size_t>(numel));
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(src_dt, sb + r * row_bytes,
                                out_f32.data() + r * cols, static_cast<uint32_t>(cols))) {
                return Status::unimplemented(std::string("Cannot dequantize dtype ") + dtype_name(src_dt));
            }
        }
        auto buf_or = dev.allocate(out_f32.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, out_f32.data(), out_f32.size() * sizeof(float));
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::F32, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
    }
}

StatusOr<WeightBuf> upload_w8a8_slice(Device& dev, const void* src_data,
                                      const float* row_scales, uint64_t rows, uint64_t cols,
                                      float tensor_scale, float act_scale,
                                      W8A8ActMode act_mode, uint32_t policy_id,
                                      bool force_f32,
                                      MemDomain pref_domain = MemDomain::DeviceLocal) {
    const auto* src_i8 = static_cast<const int8_t*>(src_data);
    const std::size_t numel = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);

    if (!force_f32 && (dev.info().supported_quants & QuantBit::W8A8_NATIVE) != 0u) {
        auto wbuf_or = dev.allocate(numel, pref_domain);
        if (!wbuf_or) return wbuf_or.status();
        Status st = dev.copy_to_device(**wbuf_or, 0, src_data, numel);
        if (!st) return st;

        const std::size_t sc_bytes = static_cast<std::size_t>(rows) * sizeof(float);
        auto sc_or = dev.allocate(sc_bytes, pref_domain);
        if (!sc_or) return sc_or.status();
        st = dev.copy_to_device(**sc_or, 0, row_scales, sc_bytes);
        if (!st) return st;

        WeightBuf wb{};
        wb.device = &dev;
        wb.buf = std::move(*wbuf_or);
        wb.dtype = DType::I8;
        wb.tensor_scale = tensor_scale;
        wb.w8_row_scales = std::move(*sc_or);
        wb.a_static_scale = act_scale;
        wb.w8a8_act_mode = act_mode;
        wb.a_scale_policy_id = policy_id;
        wb.f16_compat_fallback = false;
        return wb;
    }

    // Explicit F16 (or F32) compatibility fallback when force_f32 is requested or backend lacks W8A8_NATIVE.
    const bool use_f16 = !force_f32 && ((dev.info().supported_quants & QuantBit::F16) != 0u);
    if (use_f16) {
        std::vector<uint16_t> out_f16(numel);
        for (uint64_t r = 0; r < rows; ++r) {
            const float rs = row_scales[r];
            for (uint64_t c = 0; c < cols; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
                out_f16[idx] = f32_to_f16(static_cast<float>(src_i8[idx]) * rs);
            }
        }
        auto buf_or = dev.allocate(out_f16.size() * sizeof(uint16_t), MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, out_f16.data(), out_f16.size() * sizeof(uint16_t));
        if (!st) return st;
        WeightBuf wb{};
        wb.device = &dev;
        wb.buf = std::move(*buf_or);
        wb.dtype = DType::F16;
        wb.tensor_scale = tensor_scale;
        wb.f16_compat_fallback = true;
        return wb;
    }

    std::vector<float> out_f32(numel);
    for (uint64_t r = 0; r < rows; ++r) {
        const float rs = row_scales[r];
        for (uint64_t c = 0; c < cols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
            out_f32[idx] = static_cast<float>(src_i8[idx]) * rs;
        }
    }
    auto buf_or = dev.allocate(out_f32.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!buf_or) return buf_or.status();
    Status st = dev.copy_to_device(**buf_or, 0, out_f32.data(), out_f32.size() * sizeof(float));
    if (!st) return st;
    WeightBuf wb{};
    wb.device = &dev;
    wb.buf = std::move(*buf_or);
    wb.dtype = DType::F32;
    wb.tensor_scale = tensor_scale;
    wb.f16_compat_fallback = !force_f32;
    return wb;
}

StatusOr<WeightBuf> upload_tensor(Device& dev, const WeightTensor& wt, bool force_f32,
                                  MemDomain pref_domain = MemDomain::DeviceLocal,
                                  bool quant_bf16_to_q8 = false) {
    uint64_t rows = 1;
    uint64_t cols = 1;
    if (wt.shape.size() == 1) {
        rows = 1;
        cols = static_cast<uint64_t>(wt.shape[0]);
    } else if (wt.shape.size() >= 2) {
        cols = static_cast<uint64_t>(wt.shape.back());
        rows = 1;
        for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
            rows *= static_cast<uint64_t>(wt.shape[i]);
        }
    }
    if (wt.dtype == DType::I8 && wt.w8a8_act_mode != W8A8ActMode::None &&
        wt.row_scales != nullptr && wt.row_scale_count >= rows) {
        return upload_w8a8_slice(dev, wt.data, wt.row_scales, rows, cols,
                                 wt.tensor_scale, wt.act_scale, wt.w8a8_act_mode,
                                 wt.a_scale_policy_id, force_f32, pref_domain);
    }
    auto up = upload_raw_slice(dev, wt.dtype, wt.data, rows, cols, force_f32, pref_domain, quant_bf16_to_q8);
    if (up) up->tensor_scale *= wt.tensor_scale;
    return up;
}

// Slices rows [row_start .. row_start + row_count) from a 2D [total_rows, cols] tensor.
StatusOr<WeightBuf> upload_row_slice(Device& dev, const WeightTensor& wt,
                                     uint64_t row_start, uint64_t row_count, bool force_f32) {
    const uint64_t cols = (wt.shape.size() >= 2) ? static_cast<uint64_t>(wt.shape.back()) : 1;
    const std::size_t row_bytes = dtype_nbytes(wt.dtype, static_cast<std::size_t>(cols));
    const auto* base = static_cast<const uint8_t*>(wt.data) + row_start * row_bytes;
    if (wt.dtype == DType::I8 && wt.w8a8_act_mode != W8A8ActMode::None &&
        wt.row_scales != nullptr && row_start + row_count <= wt.row_scale_count) {
        return upload_w8a8_slice(dev, base, wt.row_scales + row_start, row_count, cols,
                                 wt.tensor_scale, wt.act_scale, wt.w8a8_act_mode,
                                 wt.a_scale_policy_id, force_f32);
    }
    auto up = upload_raw_slice(dev, wt.dtype, base, row_count, cols, force_f32);
    if (up) up->tensor_scale = wt.tensor_scale;
    return up;
}

// Slices columns [col_start .. col_start + col_count) from a 2D [rows, total_cols] tensor.
StatusOr<WeightBuf> upload_col_slice(Device& dev, const WeightTensor& wt,
                                     uint64_t col_start, uint64_t col_count) {
    const uint64_t rows = (wt.shape.size() >= 2) ? static_cast<uint64_t>(wt.shape[0]) : 1;
    const uint64_t total_cols = (wt.shape.size() >= 2) ? static_cast<uint64_t>(wt.shape[1])
                                                       : static_cast<uint64_t>(wt.shape[0]);
    const std::size_t blk_el = dtype_block_elements(wt.dtype);
    const std::size_t blk_sz = dtype_block_bytes(wt.dtype);

    // Zero-dequant raw packed slice when column boundaries align to quantization block size!
    if ((col_start % blk_el) == 0 && (col_count % blk_el) == 0) {
        const std::size_t src_row_bytes = dtype_nbytes(wt.dtype, static_cast<std::size_t>(total_cols));
        const std::size_t dst_row_bytes = dtype_nbytes(wt.dtype, static_cast<std::size_t>(col_count));
        std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * dst_row_bytes);
        const auto* src_bytes = static_cast<const uint8_t*>(wt.data);
        if (wt.dtype == DType::MXFP8 || wt.dtype == DType::NVFP4_SPLIT) {
            const bool is_mx8 = (wt.dtype == DType::MXFP8);
            const std::size_t src_data_b = is_mx8 ? static_cast<std::size_t>(total_cols) : static_cast<std::size_t>(total_cols >> 1u);
            const std::size_t dst_data_b = is_mx8 ? static_cast<std::size_t>(col_count)  : static_cast<std::size_t>(col_count >> 1u);
            const std::size_t data_off   = is_mx8 ? static_cast<std::size_t>(col_start)  : static_cast<std::size_t>(col_start >> 1u);
            const std::size_t sc_off     = is_mx8 ? static_cast<std::size_t>(col_start >> 5u) : static_cast<std::size_t>(col_start >> 4u);
            const std::size_t sc_cnt     = is_mx8 ? static_cast<std::size_t>(col_count >> 5u) : static_cast<std::size_t>(col_count >> 4u);
            for (uint64_t r = 0; r < rows; ++r) {
                const uint8_t* sr = src_bytes + r * src_row_bytes;
                uint8_t* dr = packed.data() + r * dst_row_bytes;
                std::memcpy(dr, sr + data_off, dst_data_b);
                std::memcpy(dr + dst_data_b, sr + src_data_b + sc_off, sc_cnt);
            }
        } else {
            const std::size_t col_byte_off = (col_start / blk_el) * blk_sz;
            for (uint64_t r = 0; r < rows; ++r) {
                std::memcpy(packed.data() + r * dst_row_bytes,
                            src_bytes + r * src_row_bytes + col_byte_off, dst_row_bytes);
            }
        }
        if (wt.dtype == DType::I8 && wt.w8a8_act_mode != W8A8ActMode::None &&
            wt.row_scales != nullptr && wt.row_scale_count >= rows) {
            // Column-sharded TP weights (o_proj, down_proj) retain the FULL row_scales[0..N) on every rank!
            return upload_w8a8_slice(dev, packed.data(), wt.row_scales, rows, col_count,
                                     wt.tensor_scale, wt.act_scale, wt.w8a8_act_mode,
                                     wt.a_scale_policy_id, false);
        }
        auto up = upload_raw_slice(dev, wt.dtype, packed.data(), rows, col_count, false);
        if (up) up->tensor_scale = wt.tensor_scale;
        return up;
    }

    // Sub-block fallback: dequantize each row and extract exact [col_start..col_start+col_count).
    const std::size_t src_row_bytes = dtype_nbytes(wt.dtype, static_cast<std::size_t>(total_cols));
    const auto* src_bytes = static_cast<const uint8_t*>(wt.data);
    std::vector<float> full_row(static_cast<std::size_t>(total_cols));
    std::vector<float> sliced(static_cast<std::size_t>(rows * col_count));
    for (uint64_t r = 0; r < rows; ++r) {
        if (!dequantize_row(wt.dtype, src_bytes + r * src_row_bytes,
                            full_row.data(), static_cast<uint32_t>(total_cols))) {
            return Status::unimplemented(std::string("Cannot col-slice dtype ") + dtype_name(wt.dtype));
        }
        std::memcpy(sliced.data() + r * col_count, full_row.data() + col_start,
                    static_cast<std::size_t>(col_count) * sizeof(float));
    }
    auto up = upload_raw_slice(dev, DType::F32, sliced.data(), rows, col_count, false);
    if (up) up->tensor_scale = wt.tensor_scale;
    return up;
}

StatusOr<WeightBuf> upload_tensor_with_npu_dmabuf(Device& gpu_dev, Device* npu_dev,
                                                  const WeightTensor& wt,
                                                  uint64_t& shared_counter,
                                                  bool prefer_cached_shared = false) {
    if (!npu_dev || npu_dev == &gpu_dev || wt.w8a8_act_mode != W8A8ActMode::None) {
        return upload_tensor(gpu_dev, wt, false,
                             prefer_cached_shared ? MemDomain::UnifiedShared : MemDomain::DeviceLocal);
    }

    // Allocate the weight ONCE on the NPU as AMDXDNA_BO_SHMEM DMA-BUF, then zero-copy import
    // onto the GPU (e.g. Radeon 780M Vulkan) so both accelerators read the exact same DDR5 pages!
    const bool native_ok =
        ((gpu_dev.info().supported_quants & dtype_to_quant_bit(wt.dtype)) != 0) &&
        ((npu_dev->info().supported_quants & dtype_to_quant_bit(wt.dtype)) != 0);

    if (native_ok && npu_dev->info().supports_dmabuf && gpu_dev.info().supports_dmabuf) {
        auto npu_bo_or = npu_dev->allocate(wt.nbytes, MemDomain::DmaBuf);
        if (npu_bo_or) {
            Status st = npu_dev->copy_to_device(**npu_bo_or, 0, wt.data, wt.nbytes);
            if (st) {
                auto gpu_imp = TransferEngine::share_dmabuf(**npu_bo_or, gpu_dev);
                if (gpu_imp) {
                    ++shared_counter;
                    return WeightBuf{
                        .device = &gpu_dev,
                        .buf = std::move(*gpu_imp),
                        .dtype = wt.dtype,
                        .tensor_scale = wt.tensor_scale,
                        .npu_device = npu_dev,
                        .npu_buf = std::move(*npu_bo_or),
                        .lora_target = {},
                    };
                }
            }
        }
    }

    // On unified-memory APU iGPUs without DMA-BUF import (e.g. ROCm hip:0), never duplicate
    // the full model (~5 GB on 8B) into pinned AMDXDNA_BO_SHMEM; keep 100% of GPU weights in
    // full-speed DeviceLocal and let load_linear mirror only the compact ffn_up tail slice.
    if (gpu_dev.info().unified_memory && gpu_dev.info().kind == DeviceKind::IntegratedGpu) {
        return upload_tensor(gpu_dev, wt, false);
    }

    // Fallback if DMA-BUF import is unavailable on a discrete GPU: upload separate handles.
    auto gpu_w = upload_tensor(gpu_dev, wt, false);
    if (!gpu_w) return gpu_w;
    auto npu_w = upload_tensor(*npu_dev, wt, false);
    if (npu_w) {
        gpu_w->npu_device = npu_dev;
        gpu_w->npu_buf = std::move(npu_w->buf);
    }
    return gpu_w;
}


uint64_t host_ram_headroom_bytes(uint64_t avail_ram) noexcept {
    return (avail_ram >= 8ULL * 1024ULL * 1024ULL * 1024ULL)
               ? (4ULL * 1024ULL * 1024ULL * 1024ULL)
               : (512ULL * 1024ULL * 1024ULL);
}

void parallel_memcpy(void* dst, const void* src, std::size_t nbytes) {
    if (nbytes == 0u) return;
    constexpr std::size_t kChunk = 16ULL * 1024ULL * 1024ULL;
    const std::size_t n_chunks = (nbytes + kChunk - 1u) / kChunk;
    if (n_chunks > 1u) {
        static ThreadPool copy_pool;
        copy_pool.parallel_for(n_chunks, [&](std::size_t b, std::size_t e) {
            auto* dp = static_cast<uint8_t*>(dst);
            const auto* sp = static_cast<const uint8_t*>(src);
            for (std::size_t c = b; c < e; ++c) {
                const std::size_t off = c * kChunk;
                const std::size_t len = std::min(kChunk, nbytes - off);
                std::memcpy(dp + off, sp + off, len);
            }
        });
    } else {
        std::memcpy(dst, src, nbytes);
    }
}

void fill_table_view(const WeightTensor& wt, const uint8_t* data, PleTableView& out) {
    const uint32_t rdim = static_cast<uint32_t>(wt.shape.back());
    uint64_t nrows = 1u;
    for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
        nrows *= static_cast<uint64_t>(wt.shape[i]);
    }
    out.data = data;
    out.dtype = wt.dtype;
    out.num_rows = nrows;
    out.row_dim = rdim;
    out.row_bytes = dtype_nbytes(wt.dtype, rdim);
}

void split_fused_gate_up(const uint8_t* src, uint32_t num_experts, std::size_t half_eb,
                         uint8_t* dst_g, uint8_t* dst_u) {
    for (uint32_t e = 0u; e < num_experts; ++e) {
        std::memcpy(dst_g + static_cast<std::size_t>(e) * half_eb,
                    src + static_cast<std::size_t>(e) * 2u * half_eb, half_eb);
        std::memcpy(dst_u + static_cast<std::size_t>(e) * half_eb,
                    src + (static_cast<std::size_t>(e) * 2u + 1u) * half_eb, half_eb);
    }
}

} // namespace

struct ModelLoader {
    using LayerWeights = TransformerModel::LayerWeights;
    using MhcWeights = TransformerModel::MhcWeights;
    using HostStackedExps = TransformerModel::HostStackedExps;
    const ModelArchive& archive;
    const PlacementPlan& plan;
    const ModelConfig& cfg;
    uint32_t max_seq_len = 0u;
    KVDType kv_dtype = KVDType::F16;
    QsPolicy qs_policy{};

    std::unique_ptr<TransformerModel> model{};
    const WeightTensor* emb_wt = nullptr;
    uint64_t total_archive_bytes = 0u;
    uint64_t free_vram_start = 0u;
    uint64_t total_vram_start = 0u;
    bool emb_dev_is_gpu = false;
    bool single_q8_dense = false;
    bool use_lang_model_prefix = false;
    bool defer_auto_kv_init = false;
    uint32_t kv_max_cached = 0u;

    std::unordered_map<Device*, std::pair<BufferPtr, BufferPtr>> weightless_qk_bufs{};

    struct DeferredMoeLayer {
        uint32_t layer_idx = 0u;
        const WeightTensor* stacked_gate = nullptr;
        const WeightTensor* stacked_up = nullptr;
        const WeightTensor* stacked_down = nullptr;
        const WeightTensor* stacked_gate_up = nullptr;
    };
    std::vector<DeferredMoeLayer> deferred_moe_layers{};

    uint32_t moe_gpu_layers = 0u;
    uint32_t moe_host_layers = 0u;
    uint64_t moe_gpu_bytes = 0u;
    uint64_t moe_host_bytes = 0u;

    // Release OS page cache for large GPU-uploaded FILE-BACKED mmap regions so cold host experts keep RAM cache.
    // CRITICAL: Never call MADV_DONTNEED on anonymous heap allocations (archive.owned_storage), which zeroes them on Linux.
    void advise_dontneed(const void* ptr, std::size_t nbytes) const {
#if defined(__linux__)
        if (!ptr || nbytes < (4ULL * 1024ULL * 1024ULL)) return;
        const auto* uptr = static_cast<const uint8_t*>(ptr);
        bool is_file_mmap = false;
        for (const auto& mm : archive.mapped_files) {
            if (mm.data() && uptr >= mm.data() && (uptr + nbytes) <= (mm.data() + mm.size())) {
                is_file_mmap = true;
                break;
            }
        }
        if (!is_file_mmap) return;
        const std::size_t pg = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
        const uintptr_t start = (reinterpret_cast<uintptr_t>(ptr) + pg - 1u) & ~(pg - 1u);
        const uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + nbytes) & ~(pg - 1u);
        if (end > start) {
            (void)::madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
        }
#else
        (void)ptr;
        (void)nbytes;
#endif
    }

    const uint8_t* find_or_open_host_mmap(const MmapFile& src_mm) {
        for (const auto& existing : model->host_mmaps_) {
            if (existing.path() == src_mm.path()) return existing.data();
        }
        auto reopened = MmapFile::open(src_mm.path());
        if (!reopened) return nullptr;
        model->host_mmaps_.push_back(std::move(*reopened));
        return model->host_mmaps_.back().data();
    }

    const uint8_t* retain_mmap_ptr(const WeightTensor& wt) {
        if (!wt.data) return nullptr;
        const auto* ptr = static_cast<const uint8_t*>(wt.data);
        for (const auto& mm : archive.mapped_files) {
            const uint8_t* base = mm.data();
            if (ptr >= base && ptr < base + mm.size()) {
                const uint8_t* host_base = find_or_open_host_mmap(mm);
                if (!host_base) return nullptr;
                return host_base + static_cast<std::size_t>(ptr - base);
            }
        }
        return nullptr;
    }

    bool retain_mmap_view(const WeightTensor& wt, PleTableView& out_view) {
        if (!wt.data || wt.shape.size() < 2) return false;
        const uint8_t* p_host = retain_mmap_ptr(wt);
        if (!p_host) return false;
        fill_table_view(wt, p_host, out_view);
        return true;
    }

    // Retain archive.owned_buffers (e.g. Safetensors-packed MXFP4 experts) with zero-copy shared_ptr.
    const uint8_t* retain_owned_ram_ptr(const WeightTensor& wt) {
        if (!wt.data || wt.nbytes == 0u) return nullptr;
        const auto* p_raw = static_cast<const uint8_t*>(wt.data);
        for (const auto& sp : archive.owned_buffers) {
            if (!sp || sp->empty()) continue;
            const uint8_t* beg = sp->data();
            const uint8_t* end = beg + sp->size();
            if (p_raw >= beg && p_raw + wt.nbytes <= end) {
                if (std::find(model->ram_shared_bufs_.begin(), model->ram_shared_bufs_.end(), sp) ==
                    model->ram_shared_bufs_.end()) {
                    model->ram_shared_bufs_.push_back(sp);
                }
                return p_raw;
            }
        }
        return nullptr;
    }

    bool try_pin_host_mem(Device* dev, void* ptr, std::size_t nbytes) {
        if (!dev || dev->info().kind == DeviceKind::Cpu) return true;
        if (dev->register_host_memory(ptr, nbytes)) {
            model->pinned_ram_regs_.emplace_back(dev, ptr);
            return true;
        }
        return false;
    }

    const uint8_t* preload_tensor_to_ram(const WeightTensor& wt, Device* pin_dev) {
        if (!wt.data || wt.nbytes == 0u) return nullptr;
        auto buf = std::make_unique_for_overwrite<uint8_t[]>(wt.nbytes);
        parallel_memcpy(buf.get(), wt.data, wt.nbytes);
        const uint8_t* p = buf.get();
        if (pin_dev && pin_dev->info().kind != DeviceKind::Cpu) {
            if (!try_pin_host_mem(pin_dev, buf.get(), wt.nbytes)) {
                model->ram_full_pinned_ = false;
            }
        }
        model->ram_full_bufs_.push_back(std::move(buf));
        return p;
    }

    bool load_host_f32(std::initializer_list<std::string> names, std::vector<float>& dst) const {
        return arch_load_host_f32(archive, names, dst);
    }

    Status load_req(uint32_t l, Device& dev, std::initializer_list<std::string> names,
                    bool force_f32, WeightBuf& dst, bool allow_q8 = false) const {
        const WeightTensor* wt = find_any(archive, names);
        if (!wt) {
            return Status::not_found("Missing tensor for layer " + std::to_string(l) +
                                     " (e.g. " + *names.begin() + ")");
        }
        auto up = upload_tensor(dev, *wt, force_f32, MemDomain::DeviceLocal, allow_q8 && single_q8_dense);
        if (!up) return up.status();
        dst = std::move(*up);
        return Status::ok();
    }

    Status load_opt(Device& dev, std::initializer_list<std::string> names,
                    bool force_f32, WeightBuf& dst) const {
        const WeightTensor* wt = find_any(archive, names);
        if (!wt) return Status::ok();
        auto up = upload_tensor(dev, *wt, force_f32);
        if (!up) return up.status();
        dst = std::move(*up);
        return Status::ok();
    }

    Status upload_concat_tensors(Device& dev, std::initializer_list<const WeightTensor*> wts,
                                 WeightBuf& dst) const {
        std::size_t total_bytes = 0u;
        DType dt = DType::F32;
        bool first = true;
        for (const WeightTensor* wt : wts) {
            if (first) {
                dt = wt->dtype;
                first = false;
            }
            total_bytes += wt->nbytes;
        }
        auto buf_or = dev.allocate(total_bytes, MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        std::size_t off = 0u;
        for (const WeightTensor* wt : wts) {
            if (Status st = dev.copy_to_device(**buf_or, off, wt->data, wt->nbytes); !st) return st;
            off += wt->nbytes;
        }
        dst.device = &dev;
        dst.buf = std::move(*buf_or);
        dst.dtype = dt;
        if (dev.info().kind != DeviceKind::Cpu) {
            for (const WeightTensor* wt : wts) {
                advise_dontneed(wt->data, wt->nbytes);
            }
        }
        return Status::ok();
    }

    Status load_linear(uint32_t l, const LayerPlacement& lp, Device& dev, Device* npu_dev,
                       std::initializer_list<std::string> names, WeightBuf& dst) {
        const WeightTensor* wt = find_any(archive, names);
        if (!wt) {
            return Status::not_found("Missing tensor for layer " + std::to_string(l) +
                                     " (e.g. " + *names.begin() + ")");
        }
        if (single_q8_dense && !npu_dev && wt->dtype == DType::BF16) {
            auto up_q8 = upload_tensor(dev, *wt, false, MemDomain::DeviceLocal, true);
            if (!up_q8) return up_q8.status();
            dst = std::move(*up_q8);
            return Status::ok();
        }
        auto up = upload_tensor_with_npu_dmabuf(dev, npu_dev, *wt,
                                                model->stats_.npu_dmabuf_shared_weights, false);
        if (!up) return up.status();
        dst = std::move(*up);
        // Keep 100% of GPU weights in full-speed DeviceLocal (~79.4 GB/s) and store only a compact
        // WB-cached host tail copy of ffn_up[rows-tail..rows) for concurrent NPU/CPU N-split (~225-285 MB on 8B).
        if ((lp.co_prefill_device != nullptr || npu_dev != nullptr) && !dst.npu_buf && wt->shape.size() >= 2 && wt->data) {
            const bool is_up = (wt->name.find("ffn_up") != std::string::npos || wt->name.find("up_proj") != std::string::npos);
            const bool ldc_ok = (wt->dtype == DType::Q8_0 || wt->dtype == DType::Q4_K || wt->dtype == DType::Q5_K ||
                                 wt->dtype == DType::Q6_K || wt->dtype == DType::NVFP4 || wt->dtype == DType::NVFP4_SPLIT);
            if (is_up && ldc_ok) {
                const uint32_t rows = static_cast<uint32_t>(wt->shape[0]);
                const uint32_t cols = static_cast<uint32_t>(wt->shape[1]);
                const std::size_t rb = dtype_nbytes(wt->dtype, cols);
                const uint32_t max_tail = std::min<uint32_t>(rows / 2u, std::max<uint32_t>(3072u, rows / 4u));
                const uint32_t row_start = (rows > max_tail) ? ((rows - max_tail) & ~63u) : 0u;
                if (row_start < rows && static_cast<std::size_t>(rows) * rb <= wt->nbytes) {
                    const std::size_t tail_bytes = static_cast<std::size_t>(rows - row_start) * rb;
                    dst.co_tail_host.resize(tail_bytes);
                    std::memcpy(dst.co_tail_host.data(),
                                static_cast<const uint8_t*>(wt->data) + static_cast<std::size_t>(row_start) * rb,
                                tail_bytes);
                    dst.co_tail_row_start = row_start;
                }
            }
        }
        attach_linear_metadata(*wt, dst);
        return Status::ok();
    }

    void attach_linear_metadata(const WeightTensor& wt, WeightBuf& dst) {
        dst.lora_target = LoraAdapter::canonical_target_name(wt.name);
        if (wt.name.size() > 7 && wt.name.ends_with(".weight")) {
            const std::string stem = wt.name.substr(0, wt.name.size() - 7);
            const WeightTensor* ta = archive.find_tensor(stem + ".lora_A");
            const WeightTensor* tb = archive.find_tensor(stem + ".lora_B");
            if (ta && tb && ta->shape.size() == 3 && tb->shape.size() == 3 &&
                ta->shape[0] == tb->shape[0] && ta->shape[1] == tb->shape[2]) {
                auto tl = std::make_shared<TaskLoraWeights>();
                tl->num_tasks = static_cast<uint32_t>(ta->shape[0]);
                tl->rank      = static_cast<uint32_t>(ta->shape[1]);
                tl->in_dim    = static_cast<uint32_t>(ta->shape[2]);
                tl->out_dim   = static_cast<uint32_t>(tb->shape[1]);
                tl->scale     = (cfg.lora_rank > 0u && cfg.lora_alpha > 0.0f)
                                    ? (cfg.lora_alpha / static_cast<float>(cfg.lora_rank))
                                    : 1.0f;
                if (arch_decode_tensor_f32(*ta, tl->a).is_ok() &&
                    arch_decode_tensor_f32(*tb, tl->b).is_ok()) {
                    dst.task_lora = std::move(tl);
                }
            }
        }
    }

    // Direct zero-temporary-GPU-allocation upload of 2..4 N%128==0 NVFP4 linear projections into one concatenated buffer.
    bool try_load_concat_nvfp4_linear(const LayerPlacement& lp, Device& dev, Device* npu_dev,
                                      const WeightTensor* const* wts, WeightBuf* const* dsts,
                                      uint32_t count, uint64_t expected_cols,
                                      BufferPtr& out_cat, float* out_rel, uint32_t* out_count = nullptr) {
        if (npu_dev != nullptr || lp.co_prefill_device != nullptr || count < 2u || count > 4u ||
            expected_cols == 0u || (expected_cols & 63u) != 0u) {
            return false;
        }
        const void* srcs[4]{};
        uint64_t rows[4]{};
        for (uint32_t i = 0u; i < count; ++i) {
            const WeightTensor* wt = wts[i];
            if (!wt || !wt->data || wt->dtype != DType::NVFP4 || wt->tensor_scale != 1.0f ||
                wt->shape.size() != 2u || static_cast<uint64_t>(wt->shape[1]) != expected_cols ||
                wt->shape[0] <= 0 || (static_cast<uint64_t>(wt->shape[0]) & 127u) != 0u) {
                return false;
            }
            srcs[i] = wt->data;
            rows[i] = static_cast<uint64_t>(wt->shape[0]);
        }
        std::vector<BufferPtr> views;
        std::vector<float> rel;
        auto cat_or = dev.upload_concat_nvfp4_weights(srcs, rows, count, expected_cols,
                                                      MemDomain::DeviceLocal, views, rel);
        if (!cat_or.is_ok() || views.size() != count || rel.size() != count) {
            return false;
        }
        out_cat = std::move(*cat_or);
        for (uint32_t i = 0u; i < count; ++i) {
            WeightBuf& d = *dsts[i];
            d = WeightBuf{};
            d.device = &dev;
            d.buf = std::move(views[i]);
            d.dtype = DType::NVFP4;
            d.tensor_scale = 1.0f;
            attach_linear_metadata(*wts[i], d);
            out_rel[i] = rel[i];
        }
        if (out_count) *out_count = count;
        return true;
    }

    uint64_t est_kv_bytes_for_dtype(KVDType dt, uint32_t kv_max) const {
        const uint32_t kv_blocks = (std::max<uint32_t>(PagedKVCache::kBlockSize, kv_max) + PagedKVCache::kBlockSize - 1u) /
                                   PagedKVCache::kBlockSize;
        const uint64_t kv_toks = static_cast<uint64_t>(kv_blocks) * PagedKVCache::kBlockSize;
        uint64_t total = 0u;
        const uint32_t n_slots = model->cfg_.has_loop() ? model->cfg_.num_layer_apps() : model->cfg_.num_layers;
        for (uint32_t l = 0u; l < n_slots; ++l) {
            const uint32_t phys = model->cfg_.has_loop() ? model->cfg_.app_to_phys_layer(l) : l;
            const uint32_t src_l = model->cfg_.has_loop() ? l : model->cfg_.layer_kv_src(l);
            if (model->cfg_.is_hy4_flash() || model->cfg_.is_gdn_layer(phys) ||
                model->cfg_.layer_num_kv_heads(phys) == 0u || src_l != l) continue;
            const uint32_t lhd = model->cfg_.layer_hd(phys);
            const uint32_t lkvh = model->cfg_.layer_num_kv_heads(phys);
            if (kv_dtype_is_kpc(dt)) {
                total += static_cast<uint64_t>(kv_kpc_num_pages(static_cast<uint32_t>(kv_toks))) * lkvh * kv_kpc_page_head_bytes(dt, lhd) +
                         kv_toks * lkvh * kv_v_head_stride_bytes(dt, lhd);
            } else {
                total += kv_toks * lkvh * (kv_k_head_stride_bytes(dt, lhd) + kv_v_head_stride_bytes(dt, lhd));
            }
        }
        return total;
    }

    uint64_t est_effective_kv_read_bytes(KVDType dt, uint32_t kv_max) const {
        uint64_t total = 0u;
        const uint32_t n_slots = model->cfg_.has_loop() ? model->cfg_.num_layer_apps() : model->cfg_.num_layers;
        for (uint32_t l = 0u; l < n_slots; ++l) {
            const uint32_t phys = model->cfg_.has_loop() ? model->cfg_.app_to_phys_layer(l) : l;
            const uint32_t src_l = model->cfg_.has_loop() ? l : model->cfg_.layer_kv_src(l);
            if (model->cfg_.is_hy4_flash() || model->cfg_.is_gdn_layer(phys) ||
                model->cfg_.layer_num_kv_heads(phys) == 0u || src_l != l) continue;
            const uint32_t lw = model->cfg_.layer_window(phys);
            const uint32_t eff_toks = (lw > 0u) ? std::min<uint32_t>(kv_max, lw) : kv_max;
            const uint32_t lhd = model->cfg_.layer_hd(phys);
            const uint64_t per_tok = static_cast<uint64_t>(model->cfg_.layer_num_kv_heads(phys)) *
                (kv_k_head_stride_bytes(dt, lhd) + kv_v_head_stride_bytes(dt, lhd));
            total += static_cast<uint64_t>(eff_toks) * per_tok;
        }
        return total;
    }

    // Fast sampled weight-data statistics (within-row crest = max_abs / rms, and overall RMS) over up to 16 rows.
    static bool sample_weight_stats(const WeightTensor* wt, float& out_crest, float& out_rms) {
        out_crest = 0.0f;
        out_rms   = 0.0f;
        if (!wt || !wt->data || wt->shape.size() < 2u) return false;
        const uint64_t rows = wt->shape[0];
        const uint64_t cols = wt->shape[1];
        if (rows == 0u || cols == 0u || cols > 65536u) return false;
        const std::size_t row_b = wt->nbytes / static_cast<std::size_t>(rows);
        if (row_b == 0u || row_b * static_cast<std::size_t>(rows) > wt->nbytes) return false;
        const uint64_t n_samp = std::min<uint64_t>(rows, 16u);
        const uint64_t stride = std::max<uint64_t>(1u, rows / n_samp);
        std::vector<float> buf(static_cast<std::size_t>(cols));
        const auto* base = static_cast<const uint8_t*>(wt->data);
        double sum_sq = 0.0;
        double sum_crest = 0.0;
        uint64_t ok_rows = 0u;
        for (uint64_t si = 0u; si < n_samp; ++si) {
            const uint64_t r = std::min<uint64_t>(si * stride, rows - 1u);
            if (!dequantize_row(wt->dtype, base + static_cast<std::size_t>(r) * row_b,
                                buf.data(), static_cast<uint32_t>(cols))) {
                return false;
            }
            double rss = 0.0;
            float ram = 0.0f;
            for (uint64_t c = 0u; c < cols; ++c) {
                const float av = std::fabs(buf[c]);
                if (av > ram) ram = av;
                rss += static_cast<double>(av) * static_cast<double>(av);
            }
            sum_sq += rss;
            if (rss > 1e-12) {
                const float rms_r = std::sqrt(static_cast<float>(rss / static_cast<double>(cols)));
                sum_crest += static_cast<double>(ram / rms_r);
            }
            ++ok_rows;
        }
        if (ok_rows == 0u) return false;
        out_rms   = std::sqrt(static_cast<float>(sum_sq / (static_cast<double>(ok_rows) * static_cast<double>(cols))));
        out_crest = static_cast<float>(sum_crest / static_cast<double>(ok_rows));
        return out_rms > 0.0f;
    }

    // Output-axis W_v sensitivity sampler: measures actual 16-channel block output norm skew
    // (max_{r in blk16} ||W_v[r]||_2 / rms_{r in blk16} ||W_v[r]||_2) and inter-head RMS imbalance
    // across up to 4 KV heads (<= 64 rows total). Supports both standalone W_v and fused QKV row slices.
    static bool sample_wv_output_stats(const WeightTensor* wt, uint64_t row_offset, uint64_t v_rows,
                                       uint32_t n_kv_heads, uint32_t head_dim,
                                       float& out_rms, float& out_chan_skew, float& out_head_skew) {
        out_rms = 0.0f;
        out_chan_skew = 0.0f;
        out_head_skew = 0.0f;
        if (!wt || !wt->data || wt->shape.size() < 2u || n_kv_heads == 0u || head_dim < 16u) return false;
        const uint64_t total_rows = wt->shape[0];
        const uint64_t cols = wt->shape[1];
        if (total_rows == 0u || cols == 0u || cols > 65536u || row_offset + v_rows > total_rows) return false;
        if (v_rows < static_cast<uint64_t>(n_kv_heads) * head_dim) return false;
        const std::size_t row_b = wt->nbytes / static_cast<std::size_t>(total_rows);
        if (row_b == 0u || row_b * static_cast<std::size_t>(total_rows) > wt->nbytes) return false;
        const uint32_t h_samp = std::min<uint32_t>(n_kv_heads, 4u);
        const uint32_t blk_rows = std::min<uint32_t>(head_dim, 16u);
        std::vector<float> buf(static_cast<std::size_t>(cols));
        const auto* base = static_cast<const uint8_t*>(wt->data);
        double total_sq = 0.0;
        uint64_t total_ok = 0u;
        double sum_cskew = 0.0;
        uint32_t n_cskew = 0u;
        double sum_hrms = 0.0;
        float max_hrms = 0.0f;
        uint32_t n_hrms = 0u;
        for (uint32_t hi = 0u; hi < h_samp; ++hi) {
            const uint32_t h = (h_samp > 1u) ? ((hi * (n_kv_heads - 1u)) / (h_samp - 1u)) : 0u;
            // Sample a contiguous 16-channel block inside head h (staggered across heads for coverage).
            const uint32_t blk_off = (head_dim >= 32u) ? (((hi * 16u) % (head_dim - blk_rows + 1u)) & ~15u) : 0u;
            const uint64_t r0 = row_offset + static_cast<uint64_t>(h) * head_dim + blk_off;
            double h_sq = 0.0;
            double blk_norm_sq = 0.0;
            float blk_max_norm = 0.0f;
            for (uint32_t bi = 0u; bi < blk_rows; ++bi) {
                const uint64_t r = r0 + bi;
                if (!dequantize_row(wt->dtype, base + static_cast<std::size_t>(r) * row_b,
                                    buf.data(), static_cast<uint32_t>(cols))) {
                    return false;
                }
                double rss = 0.0;
                for (uint64_t c = 0u; c < cols; ++c) {
                    const double v = static_cast<double>(buf[c]);
                    rss += v * v;
                }
                h_sq += rss;
                const float r_rms = std::sqrt(static_cast<float>(rss / static_cast<double>(cols)));
                if (r_rms > blk_max_norm) blk_max_norm = r_rms;
                blk_norm_sq += static_cast<double>(r_rms) * static_cast<double>(r_rms);
                ++total_ok;
            }
            total_sq += h_sq;
            const float h_rms = std::sqrt(static_cast<float>(h_sq / (static_cast<double>(blk_rows) * static_cast<double>(cols))));
            if (h_rms > 1e-8f) {
                sum_hrms += static_cast<double>(h_rms);
                if (h_rms > max_hrms) max_hrms = h_rms;
                ++n_hrms;
            }
            if (blk_norm_sq > 1e-16) {
                const float b_rms = std::sqrt(static_cast<float>(blk_norm_sq / static_cast<double>(blk_rows)));
                sum_cskew += static_cast<double>(blk_max_norm / b_rms);
                ++n_cskew;
            }
        }
        if (total_ok == 0u) return false;
        out_rms = std::sqrt(static_cast<float>(total_sq / (static_cast<double>(total_ok) * static_cast<double>(cols))));
        out_chan_skew = (n_cskew > 0u) ? static_cast<float>(sum_cskew / static_cast<double>(n_cskew)) : 1.0f;
        out_head_skew = (n_hrms > 1u && sum_hrms > 1e-10)
            ? static_cast<float>(max_hrms / (sum_hrms / static_cast<double>(n_hrms))) : 1.0f;
        return out_rms > 0.0f;
    }

    struct AutoKvSelection {
        KVDType representative = KVDType::Q8_INT6;
        std::vector<KVDType> layer_dtypes;
        std::vector<KVDType> min_dtypes;
        std::vector<float>   wo_rms;
        std::vector<float>   layer_scores;
        uint64_t avail_kv_budget = 0u;
    };

    AutoKvSelection select_auto_kv_plan_for_budget(uint32_t kv_max, bool post_weights) const {
        const uint64_t kv_b8 = est_kv_bytes_for_dtype(KVDType::Q8_INT8, kv_max);
        const uint64_t kv_b6 = est_kv_bytes_for_dtype(KVDType::K6_INT6, kv_max);
        const uint64_t kv_b4 = est_kv_bytes_for_dtype(KVDType::K4_INT4, kv_max);
        uint64_t free_mem = 0u, total_mem = 0u;
        if (emb_dev_is_gpu) {
            for (Device* d : plan.active_devices) {
                if (d && d->info().kind != DeviceKind::Cpu) {
                    free_mem += d->query_free_mem_bytes();
                    total_mem += d->info().mem_total_bytes;
                }
            }
            if (free_mem == 0u) {
                free_mem = plan.embed_device->query_free_mem_bytes();
                total_mem = plan.embed_device->info().mem_total_bytes;
            }
        } else {
            free_mem = query_host_mem_available_bytes();
            total_mem = free_mem;
        }
        uint64_t avail_kv_budget = 0u;
        if (post_weights) {
            const uint64_t reserve = emb_dev_is_gpu
                ? ((total_mem >= 4ULL * 1024ULL * 1024ULL * 1024ULL) ? (256ULL * 1024ULL * 1024ULL) : (64ULL * 1024ULL * 1024ULL))
                : host_ram_headroom_bytes(free_mem);
            avail_kv_budget = (free_mem > reserve) ? (free_mem - reserve) : 0u;
        } else {
            // Pre-weight estimate (MoE / TP2 / early-return paths): exclude host-kept embeddings, optional
            // vision/audio towers, and CPU-placed layers so GPU VRAM headroom isn't falsely zeroed.
            const uint64_t reserve = emb_dev_is_gpu
                ? ((total_mem >= 4ULL * 1024ULL * 1024ULL * 1024ULL) ? (512ULL * 1024ULL * 1024ULL) : (64ULL * 1024ULL * 1024ULL))
                : host_ram_headroom_bytes(free_mem);
            uint64_t est_weights = total_archive_bytes;
            if (emb_dev_is_gpu) {
                uint64_t excl = 0u;
                for (const auto& [tname, wt] : archive.tensors) {
                    if (is_vision_tensor_name(tname) || is_audio_tensor_name(tname)) {
                        excl += wt.nbytes;
                    }
                }
                const WeightTensor* ew = find_any(archive, {"token_embd.weight", "model.embed_tokens.weight",
                                                            "model.language_model.embed_tokens.weight", "model.embed.weight"});
                if (ew && (cfg.embed_norm || ew->dtype == DType::NVFP4 || ew->dtype == DType::NVFP4_SPLIT ||
                           ew->dtype == DType::MXFP8)) {
                    excl += ew->nbytes;
                }
                if (excl < est_weights) est_weights -= excl; else est_weights = 0u;
                uint32_t gpu_layers = 0u;
                for (const auto& lp : plan.layers) {
                    if ((lp.ffn_device && lp.ffn_device->info().kind != DeviceKind::Cpu) || (lp.attn_device && lp.attn_device->info().kind != DeviceKind::Cpu)) ++gpu_layers;
                }
                if (!plan.layers.empty() && gpu_layers < plan.layers.size()) {
                    est_weights = static_cast<uint64_t>(
                        static_cast<double>(est_weights) * (static_cast<double>(gpu_layers) / static_cast<double>(plan.layers.size())));
                }
            }
            const uint64_t need_weights = est_weights + reserve;
            avail_kv_budget = (free_mem > need_weights) ? (free_mem - need_weights) : 0u;
        }
        uint32_t max_hd = cfg.head_dim;
        uint32_t n_attn_layers = 0u, n_non_attn_layers = 0u;
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            max_hd = std::max(max_hd, cfg.layer_hd(l));
            if (cfg.is_gdn_layer(l) || cfg.layer_num_kv_heads(l) == 0u) ++n_non_attn_layers;
            else ++n_attn_layers;
        }
        QsAutoHints hints{};
        hints.high_sensitivity = (cfg.attn_logit_softcapping > 0.0f) || (max_hd >= 256u);
        hints.is_moe = cfg.is_moe();
        hints.is_hybrid_recurrent = (n_non_attn_layers > 0u && n_attn_layers > 0u);
        hints.eff_read_bytes_qs6 = est_effective_kv_read_bytes(KVDType::K6_INT6, kv_max);
        if (plan.embed_device) {
            const auto& di = plan.embed_device->info();
            hints.has_fast_int4_decode = plan.embed_device->qs_caps().has_sm120_e0m3;
            hints.is_low_bw_backend = (!emb_dev_is_gpu) || di.unified_memory ||
                                      (di.bw_read_gbps > 0.0 && di.bw_read_gbps < 150.0);
        } else {
            hints.is_low_bw_backend = !emb_dev_is_gpu;
        }
        // Build per-layer data-sensitivity inputs from actual loaded weight tensors + architectural role.
        const uint32_t n_slots = model->cfg_.has_loop() ? model->cfg_.num_layer_apps() : model->cfg_.num_layers;
        const uint32_t kv_blocks = (std::max<uint32_t>(PagedKVCache::kBlockSize, kv_max) + PagedKVCache::kBlockSize - 1u) /
                                   PagedKVCache::kBlockSize;
        const uint64_t kv_toks = static_cast<uint64_t>(kv_blocks) * PagedKVCache::kBlockSize;
        bool has_any_swa = false;
        uint32_t first_active = n_slots, last_active = 0u, penult_active = n_slots;
        uint32_t n_active_seen = 0u;
        for (uint32_t l = 0u; l < n_slots; ++l) {
            const uint32_t phys = model->cfg_.has_loop() ? model->cfg_.app_to_phys_layer(l) : l;
            const uint32_t src_l = model->cfg_.has_loop() ? l : model->cfg_.layer_kv_src(l);
            if (model->cfg_.is_hy4_flash() || model->cfg_.is_gdn_layer(phys) ||
                model->cfg_.layer_num_kv_heads(phys) == 0u || src_l != l) continue;
            if (model->cfg_.layer_window(phys) > 0u) has_any_swa = true;
            if (first_active == n_slots) first_active = l;
            if (n_active_seen >= 1u) penult_active = last_active;
            last_active = l;
            ++n_active_seen;
        }
        std::vector<QsLayerAutoInput> lin(n_slots);
        uint32_t sampled_layers = 0u;
        for (uint32_t l = 0u; l < n_slots; ++l) {
            const uint32_t phys = model->cfg_.has_loop() ? model->cfg_.app_to_phys_layer(l) : l;
            const uint32_t src_l = model->cfg_.has_loop() ? l : model->cfg_.layer_kv_src(l);
            lin[l].layer_idx = l;
            if (model->cfg_.is_hy4_flash() || model->cfg_.is_gdn_layer(phys) ||
                model->cfg_.layer_num_kv_heads(phys) == 0u || src_l != l) {
                continue;
            }
            const uint32_t lhd = model->cfg_.layer_hd(phys);
            const uint32_t lkvh = model->cfg_.layer_num_kv_heads(phys);
            const uint32_t lwin = model->cfg_.layer_window(phys);
            lin[l].active           = true;
            lin[l].is_boundary      = (l == first_active || l == last_active);
            lin[l].is_penultimate   = (n_active_seen >= 4u && l == penult_active);
            lin[l].is_swa_local     = (lwin > 0u);
            lin[l].is_global_in_swa = (has_any_swa && lwin == 0u);
            lin[l].is_sparse_hybrid = hints.is_hybrid_recurrent;
            lin[l].high_sens_arch   = (cfg.attn_logit_softcapping > 0.0f) || (lhd >= 256u);
            lin[l].gqa_fanout       = (lkvh > 0u) ? (cfg.num_heads / lkvh) : 1u;
            const uint64_t kpc_k_b  = static_cast<uint64_t>(kv_kpc_num_pages(static_cast<uint32_t>(kv_toks))) * lkvh * kv_kpc_page_head_bytes(KVDType::K6_INT6, lhd);
            lin[l].bytes_qs8        = kv_toks * lkvh * (kv_k_head_stride_bytes(KVDType::Q8_INT8, lhd) + kv_v_head_stride_bytes(KVDType::Q8_INT8, lhd));
            lin[l].bytes_qs6        = kpc_k_b + kv_toks * lkvh * kv_v_head_stride_bytes(KVDType::K6_INT6, lhd);
            lin[l].bytes_qs5        = kpc_k_b + kv_toks * lkvh * kv_v_head_stride_bytes(KVDType::K5_INT5, lhd);
            lin[l].bytes_qs4        = kpc_k_b + kv_toks * lkvh * kv_v_head_stride_bytes(KVDType::K4_INT4, lhd);

            const std::string g_pre  = "blk." + std::to_string(phys) + ".";
            const std::string h_pre  = "model.layers." + std::to_string(phys) + ".";
            const std::string lm_pre = "model.language_model.layers." + std::to_string(phys) + ".";
            const WeightTensor* twv = find_any(archive, {
                g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight", lm_pre + "self_attn.v_proj.weight"});
            const WeightTensor* two = find_any(archive, {
                g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight", lm_pre + "self_attn.o_proj.weight"});
            float vr = 0.0f, vcs = 0.0f, vhs = 0.0f, oc = 0.0f, orm = 0.0f;
            bool ok_v = false;
            const uint64_t kv_rows = static_cast<uint64_t>(lkvh) * lhd;
            if (twv) {
                ok_v = sample_wv_output_stats(twv, 0u, kv_rows, lkvh, lhd, vr, vcs, vhs);
            } else {
                const WeightTensor* tqkv = find_any(archive, {
                    g_pre + "attn_qkv.weight", h_pre + "self_attn.qkv_proj.weight", lm_pre + "self_attn.qkv_proj.weight"});
                const uint64_t q_rows = static_cast<uint64_t>(cfg.num_heads) * lhd;
                if (tqkv && tqkv->shape.size() >= 2u && static_cast<uint64_t>(tqkv->shape[0]) >= q_rows + 2u * kv_rows) {
                    ok_v = sample_wv_output_stats(tqkv, q_rows + kv_rows, kv_rows, lkvh, lhd, vr, vcs, vhs);
                }
            }
            const bool ok_o = sample_weight_stats(two, oc, orm);
            if (ok_v) { lin[l].wv_rms = vr; lin[l].wv_chan_skew = vcs; lin[l].wv_head_skew = vhs; }
            if (ok_o) { lin[l].wo_rms = orm; lin[l].wo_crest = oc; }
            if (ok_v || ok_o) ++sampled_layers;
        }

        const QsLayerAutoPlan lplan = qs_plan_auto_layer_kv_dtypes(lin, avail_kv_budget, kv_max, hints);
        if (const char* tr = std::getenv("SI_QS_AUTO_TRACE"); tr && tr[0] == '1') {
            for (uint32_t l = 0u; l < n_slots; ++l) {
                if (!lin[l].active) continue;
                SI_LOG_INFO("qs_auto_trace L=%02u dt=%-7s min=%-7s score=%.3f wv_rms=%.4f wo_rms=%.4f cskew=%.2f hskew=%.2f oc=%.2f gqa=%u swa=%d glob=%d bnd=%d pen=%d",
                            l, kv_dtype_name(lplan.layer_dtypes[l]), kv_dtype_name(lplan.min_dtypes[l]),
                            lplan.layer_scores[l], lin[l].wv_rms, lin[l].wo_rms,
                            lin[l].wv_chan_skew, lin[l].wv_head_skew, lin[l].wo_crest,
                            lin[l].gqa_fanout, lin[l].is_swa_local ? 1 : 0, lin[l].is_global_in_swa ? 1 : 0,
                            lin[l].is_boundary ? 1 : 0, lin[l].is_penultimate ? 1 : 0);
            }
        }
        const uint32_t n_act = lplan.n_qs8 + lplan.n_qs6 + lplan.n_qs5 + lplan.n_qs4;
        const double avg_b_hd = (n_act > 0u)
            ? (static_cast<double>(lplan.n_qs8) * 272.0 + static_cast<double>(lplan.n_qs6) * 216.0 +
               static_cast<double>(lplan.n_qs5) * 200.0 + static_cast<double>(lplan.n_qs4) * 184.0) / static_cast<double>(n_act)
            : 216.0;
        SI_LOG_INFO("qs_auto: sensitivity-driven per-layer plan [qs8=%u, sk6=%u, sk5=%u, sk4=%u] rep=%s avg=%.1f B/hd (total=%.1f MiB, qs8=%.1f, sk6=%.1f, sk4=%.1f, kv_budget=%.1f MiB, w_sampled=%u/%u, swa=%d, hybrid=%d, capped=%d, mode=%s)",
                    lplan.n_qs8, lplan.n_qs6, lplan.n_qs5, lplan.n_qs4, kv_dtype_name(lplan.representative), avg_b_hd,
                    static_cast<double>(lplan.total_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(kv_b8) / (1024.0 * 1024.0),
                    static_cast<double>(kv_b6) / (1024.0 * 1024.0),
                    static_cast<double>(kv_b4) / (1024.0 * 1024.0),
                    static_cast<double>(avail_kv_budget) / (1024.0 * 1024.0),
                    sampled_layers, n_act,
                    has_any_swa ? 1 : 0,
                    hints.is_hybrid_recurrent ? 1 : 0,
                    lplan.budget_capped ? 1 : 0,
                    post_weights ? "post_weights" : "pre_weights");
        AutoKvSelection sel{};
        sel.representative  = lplan.representative;
        sel.layer_dtypes    = std::move(lplan.layer_dtypes);
        sel.min_dtypes      = std::move(lplan.min_dtypes);
        sel.layer_scores    = std::move(lplan.layer_scores);
        sel.wo_rms.resize(n_slots, 0.0f);
        for (uint32_t l = 0u; l < n_slots; ++l) sel.wo_rms[l] = lin[l].wo_rms;
        sel.avail_kv_budget = avail_kv_budget;
        return sel;
    }

    Status apply_qs_and_init_kv(uint32_t kv_max, KVDType eff_kv_dtype,
                                const std::vector<KVDType>& layer_kv_dtypes = {},
                                const std::vector<KVDType>& min_kv_dtypes = {},
                                uint64_t auto_budget = 0u,
                                const std::vector<float>& layer_wo_rms = {},
                                const std::vector<float>& layer_scores = {}) {
        QsPolicy eff_qs = qs_policy;
        eff_qs.kv_dtype = eff_kv_dtype;
        eff_qs.policy_id = qs_compute_policy_id(eff_qs);
        model->qs_policy_ = eff_qs;
        model->qs_auto_kv_budget_bytes_ = auto_budget;
        model->qs_auto_layer_min_dtypes_ = min_kv_dtypes;
        model->qs_auto_layer_wo_rms_ = layer_wo_rms;
        model->qs_auto_layer_scores_ = layer_scores;
        model->qs_auto_live_res_ratios_.assign(layer_kv_dtypes.size(), 0.0f);
        model->qs_auto_layer_live_probed_.assign(layer_kv_dtypes.size(), 0u);
        model->qs_auto_live_adapted_count_ = 0u;
        model->qs_auto_last_h_rms_ = 0.0f;
        model->qs_auto_last_active_slot_ = 0u;
        model->qs_auto_any_adaptable_ = false;
        for (std::size_t i = 0u; i < layer_kv_dtypes.size(); ++i) {
            const uint32_t phys = model->cfg_.has_loop() ? model->cfg_.app_to_phys_layer(static_cast<uint32_t>(i)) : static_cast<uint32_t>(i);
            const uint32_t src_l = model->cfg_.has_loop() ? static_cast<uint32_t>(i) : model->cfg_.layer_kv_src(static_cast<uint32_t>(i));
            if (model->cfg_.is_hy4_flash() || model->cfg_.is_gdn_layer(phys) ||
                model->cfg_.layer_num_kv_heads(phys) == 0u || src_l != i) continue;
            model->qs_auto_last_active_slot_ = static_cast<uint32_t>(i);
            const KVDType mdt = (i < min_kv_dtypes.size()) ? min_kv_dtypes[i] : KVDType::Q8_INT4;
            if (qs_layer_can_adapt_live(layer_kv_dtypes[i], mdt, true, true, true)) {
                model->qs_auto_any_adaptable_ = true;
            }
        }
        model->apply_qs_policy_to_devices();
        if (eff_qs.tier != QsTier::Off || qs_kv_codec_for_dtype(eff_kv_dtype) != QsKvCodec::None || eff_qs.strict_packed) {
            std::unordered_set<Device*> seen_qs_devs;
            auto log_qs_dev = [&](Device* d) -> Status {
                if (!d || !seen_qs_devs.insert(d).second) return Status::ok();
                const QsResolvedPlan rp = qs_resolve_plan(eff_qs, d->qs_caps());
                SI_LOG_INFO("%s", qs_format_plan_summary(rp, d->info().id, d->info().backend_name).c_str());
                if (!rp.compatible) {
                    return Status::invalid_argument(
                        "QS strict_packed policy incompatible with device " + d->info().id +
                        " for kv=" + kv_dtype_name(eff_qs.kv_dtype));
                }
                return Status::ok();
            };
            if (Status qst = log_qs_dev(plan.embed_device); !qst) return qst;
            if (Status qst = log_qs_dev(plan.lm_head_device); !qst) return qst;
            for (Device* d : plan.active_devices) {
                if (Status qst = log_qs_dev(d); !qst) return qst;
            }
        }
        return model->kv_cache_.init(model->cfg_, plan, kv_max, eff_kv_dtype, layer_kv_dtypes);
    }

    Status init_model_and_kv() {
        model = std::make_unique<TransformerModel>();
        model->cfg_ = cfg;
        if (model->cfg_.is_mla()) {
            if (model->cfg_.qk_nope_head_dim == 0 && model->cfg_.qk_rope_head_dim == 0) {
                model->cfg_.qk_rope_head_dim = model->cfg_.head_dim / 2;
                model->cfg_.qk_nope_head_dim = model->cfg_.head_dim - model->cfg_.qk_rope_head_dim;
            }
            model->cfg_.head_dim = model->cfg_.qk_nope_head_dim + model->cfg_.qk_rope_head_dim;
            if (model->cfg_.v_head_dim == 0) model->cfg_.v_head_dim = model->cfg_.head_dim;
            model->cfg_.num_kv_heads = model->cfg_.num_heads;
        }
        model->plan_ = plan;
        model->tokenizer_ = Tokenizer(archive.tokenizer);
        model->chat_template_ = archive.tokenizer.chat_template;

        // Compute total archive weight footprint (excluding optional PLE table which has its own RAM/NVMe tiering)
        // so both adaptive QsTier::Auto and Regime 1/2/3 placement see exact memory pressure.
        for (const auto& [tname, wt] : archive.tensors) {
            if (tname == "per_layer_token_embd.weight" || tname == "model.embed_tokens_per_layer.weight") continue;
            total_archive_bytes += wt.nbytes;
        }
        emb_dev_is_gpu = (plan.embed_device->info().kind != DeviceKind::Cpu);

        const uint32_t kv_max = (max_seq_len > 0) ? max_seq_len : std::min<uint32_t>(model->cfg_.max_seq_len, 4096);
        kv_max_cached = kv_max;

        const bool is_tp2_fast = (plan.parallel_mode == "hetero_tp" && !plan.layers.empty() &&
            plan.layers[0].tp_shards.size() == 2 &&
            (cfg.is_moe() || cfg.is_hc() || !cfg.layer_is_gdn.empty() || cfg.arch == "museglimmer" || cfg.arch == "gemma4"));
        const bool can_defer_auto_kv =
            (qs_policy.tier == QsTier::Auto && !qs_policy.kv_explicit) &&
            !cfg.is_inkling2() && !cfg.is_hy4_flash() && !is_tp2_fast;

        if (can_defer_auto_kv) {
            // Defer adaptive Auto KV tier selection & allocation until right after load_dense_trunk()
            // so we read true post-weight free VRAM/RAM instead of overestimating from raw archive bytes.
            defer_auto_kv_init = true;
            model->qs_policy_ = qs_policy;
            model->apply_qs_policy_to_devices();
        } else {
            if (qs_policy.tier == QsTier::Auto && !qs_policy.kv_explicit) {
                const auto sel = select_auto_kv_plan_for_budget(kv_max, /*post_weights=*/false);
                if (Status st = apply_qs_and_init_kv(kv_max, sel.representative, sel.layer_dtypes, sel.min_dtypes, sel.avail_kv_budget, sel.wo_rms, sel.layer_scores); !st) return st;
            } else {
                if (Status st = apply_qs_and_init_kv(kv_max, kv_dtype); !st) return st;
            }
        }
        if (cfg.is_moe()) {
            model->moe_heat_.init(cfg.num_layers, cfg.num_experts);
        }
        for (Device* d : plan.active_devices) {
            if (d && d->info().kind != DeviceKind::Cpu) {
                free_vram_start += d->query_free_mem_bytes();
                total_vram_start += d->info().mem_total_bytes;
            }
        }
        if (free_vram_start == 0u && emb_dev_is_gpu) {
            free_vram_start = plan.embed_device->query_free_mem_bytes();
            total_vram_start = plan.embed_device->info().mem_total_bytes;
        }
        single_q8_dense = (cfg.arch == "nemochonk" || (cfg.arch == "gemma4" && cfg.is_moe())) &&
                          !std::getenv("SI_NO_Q8_DENSE") &&
                          plan.embed_device && plan.embed_device->info().backend_name == "hip";
        use_lang_model_prefix =
            (archive.find_tensor("model.language_model.layers.0.input_layernorm.weight") != nullptr);
        return Status::ok();
    }

    Status load_token_and_ple_embeddings() {
        // 1. Token embeddings (keep zero-copy host mmap when Qwen4-HC has tight GPU VRAM to free ~540 MiB!)
        emb_wt = find_any(archive, {"token_embd.weight", "model.embed_tokens.weight",
                                    "model.language_model.embed_tokens.weight", "model.embed.weight"});
        if (!emb_wt) return Status::not_found("Missing token embedding weight tensor");

        const uint64_t vram_headroom_start = (total_vram_start >= 4ULL * 1024ULL * 1024ULL * 1024ULL)
                                                 ? (512ULL * 1024ULL * 1024ULL)
                                                 : (64ULL * 1024ULL * 1024ULL);
        const bool model_exceeds_vram = emb_dev_is_gpu && (total_archive_bytes + vram_headroom_start > free_vram_start);
        const bool keep_emb_on_host =
            cfg.embed_norm || emb_wt->dtype == DType::NVFP4 || emb_wt->dtype == DType::NVFP4_SPLIT ||
            emb_wt->dtype == DType::MXFP8 ||
            (model_exceeds_vram && emb_wt->nbytes >= (256ULL * 1024ULL * 1024ULL));
        model->host_tok_embd_scale_ = emb_wt->tensor_scale;

        if (keep_emb_on_host) {
            const uint64_t avail_ram = query_host_mem_available_bytes();
            const uint64_t ram_headroom = host_ram_headroom_bytes(avail_ram);
            if (emb_wt->data && avail_ram >= emb_wt->nbytes + ram_headroom) {
                auto buf = std::make_unique_for_overwrite<uint8_t[]>(emb_wt->nbytes);
                std::memcpy(buf.get(), emb_wt->data, emb_wt->nbytes);
                fill_table_view(*emb_wt, buf.get(), model->host_tok_embd_);
                model->ram_full_bufs_.push_back(std::move(buf));
                SI_LOG_INFO("Preloaded token_embd.weight (%.1f MiB) into Host RAM (Regime 2/3, 0 MiB VRAM)",
                            static_cast<double>(emb_wt->nbytes) / (1024.0 * 1024.0));
            } else if (retain_mmap_view(*emb_wt, model->host_tok_embd_)) {
                SI_LOG_INFO("Keeping token_embd.weight (%.1f MiB) zero-copy NVMe-mmap'd (Regime 3, 0 MiB VRAM)",
                            static_cast<double>(emb_wt->nbytes) / (1024.0 * 1024.0));
            } else {
                auto emb_or = upload_tensor(*plan.embed_device, *emb_wt, false);
                if (!emb_or) return emb_or.status();
                model->token_embd_ = std::move(*emb_or);
            }
        } else {
            auto emb_or = upload_tensor(*plan.embed_device, *emb_wt, false);
            if (!emb_or) return emb_or.status();
            model->token_embd_ = std::move(*emb_or);
        }

        // 1b. Optional Qwen4-Exp Per-Layer Embedding (PLE) n-gram table:
        //     Offload directly into Host RAM (0 MiB VRAM, 0 NVMe page-faults during inference!),
        //     falling back to zero-copy host mmap only when free host RAM is insufficient.
        if (!cfg.is_hy4_flash()) {
            if (const WeightTensor* ple_wt = find_any(archive, {"per_layer_token_embd.weight",
                                                                "model.embed_tokens_per_layer.weight"})) {
                const uint64_t avail_ram = query_host_mem_available_bytes();
                bool any_uma_gpu = (emb_dev_is_gpu && plan.embed_device->info().unified_memory);
                for (Device* d : plan.active_devices) {
                    if (d && d->info().kind != DeviceKind::Cpu && d->info().unified_memory) any_uma_gpu = true;
                }
                const bool copy_to_ram = should_preload_ple_to_ram(
                    ple_wt->nbytes, avail_ram, total_archive_bytes, free_vram_start, any_uma_gpu);

                if (copy_to_ram && ple_wt->data && ple_wt->nbytes > 0u) {
                    model->ple_ram_buf_.resize(ple_wt->nbytes);
                    parallel_memcpy(model->ple_ram_buf_.data(), ple_wt->data, ple_wt->nbytes);
                    fill_table_view(*ple_wt, model->ple_ram_buf_.data(), model->ple_table_);
                    if (cfg.gemma4_ple_dim == 0u) model->ple_state_.init(cfg);
                    SI_LOG_INFO("Offloaded PLE table to host RAM (%.2f GiB, %llu rows x %u, dtype=%s, 0 MiB VRAM)",
                                static_cast<double>(ple_wt->nbytes) / (1024.0 * 1024.0 * 1024.0),
                                static_cast<unsigned long long>(model->ple_table_.num_rows),
                                model->ple_table_.row_dim, dtype_name(model->ple_table_.dtype));
                } else if (retain_mmap_view(*ple_wt, model->ple_table_)) {
                    if (cfg.gemma4_ple_dim == 0u) model->ple_state_.init(cfg);
                    SI_LOG_INFO("Mapped PLE table via host mmap (%.2f GiB, %llu rows x %u, dtype=%s, 0 MiB VRAM)",
                                static_cast<double>(ple_wt->nbytes) / (1024.0 * 1024.0 * 1024.0),
                                static_cast<unsigned long long>(model->ple_table_.num_rows),
                                model->ple_table_.row_dim, dtype_name(model->ple_table_.dtype));
                }
            }
        }

        if (cfg.gemma4_ple_dim > 0u && model->ple_table_.valid()) {
            if (const WeightTensor* mp = find_any(archive, {"per_layer_model_proj.weight",
                                                            "model.per_layer_model_projection.weight"})) {
                auto mp_or = upload_tensor(*plan.embed_device, *mp, false);
                if (!mp_or) return mp_or.status();
                model->g4_ple_model_proj_ = std::move(*mp_or);
            }
            if (const WeightTensor* pn = find_any(archive, {"per_layer_proj_norm.weight",
                                                            "model.per_layer_projection_norm.weight"})) {
                const uint32_t pd = cfg.gemma4_ple_dim;
                std::vector<float> pnv(pd, 1.0f);
                dequantize_row(pn->dtype, pn->data, pnv.data(), pd);
                const float inv_sq2 = 1.0f / std::sqrt(2.0f);
                for (float& v : pnv) v *= inv_sq2;
                auto wb_or = arch_upload_f32_vec_wb(*plan.embed_device, pnv);
                if (!wb_or) return wb_or.status();
                model->g4_ple_proj_norm_ = std::move(*wb_or);
            }
        }
        return Status::ok();
    }

    Status load_output_and_encoder_heads() {
        // 2. Final RMSNorm (or Qwen4-Exp / NemoChonk final Hyper-Connection collapse) & LM head
        if (cfg.is_hc() && cfg.hc_static) {
            const WeightTensor* norm_wt = find_any(archive, {"output_norm.weight", "model.norm.weight"});
            const WeightTensor* head_rd = find_any(archive, {"hc_head_read.weight"});
            if (!norm_wt || !head_rd) {
                return Status::not_found("Missing NemoChonk output_norm.weight or hc_head_read.weight");
            }
            auto onorm_or = upload_tensor(*plan.lm_head_device, *norm_wt, true);
            if (!onorm_or) return onorm_or.status();
            auto hrd_or = upload_tensor(*plan.lm_head_device, *head_rd, true);
            if (!hrd_or) return hrd_or.status();
            model->output_norm_  = std::move(*onorm_or);
            model->hc_head_read_ = std::move(*hrd_or);
        } else if (cfg.is_hc()) {
            const WeightTensor* hc_n = find_any(archive, {"output_hc_norm.weight"});
            const WeightTensor* hc_d = find_any(archive, {"output_hc_down.weight"});
            const WeightTensor* hc_u = find_any(archive, {"output_hc_up.weight"});
            if (!hc_n || !hc_d || !hc_u) {
                return Status::not_found("Missing Qwen4 output_hc_{norm,down,up}.weight tensors");
            }
            auto un = upload_tensor(*plan.lm_head_device, *hc_n, true);  if (!un) return un.status();
            auto ud = upload_tensor(*plan.lm_head_device, *hc_d, false); if (!ud) return ud.status();
            auto uu = upload_tensor(*plan.lm_head_device, *hc_u, false); if (!uu) return uu.status();
            model->output_hc_.norm = std::move(*un);
            model->output_hc_.down = std::move(*ud);
            model->output_hc_.up   = std::move(*uu);
        } else {
            const WeightTensor* norm_wt = find_any(archive, {"output_norm.weight", "model.norm.weight",
                                                             "model.language_model.norm.weight"});
            if (norm_wt) {
                auto onorm_or = upload_tensor(*plan.lm_head_device, *norm_wt, true);
                if (!onorm_or) return onorm_or.status();
                model->output_norm_ = std::move(*onorm_or);
                if (cfg.use_layernorm) {
                    load_host_f32({"output_norm.weight", "model.norm.weight"}, model->output_norm_w_);
                    load_host_f32({"output_norm.bias", "model.norm.bias"}, model->output_norm_b_);
                }
            } else if (!cfg.is_encoder_only) {
                return Status::not_found("Missing final output norm weight");
            }
        }

        // Optional encoder embeddings (learned position_embeddings, token_type_embeddings, embeddings.LayerNorm)
        if (const WeightTensor* pe = find_any(archive, {"position_embd.weight", "embeddings.position_embeddings.weight"})) {
            if (Status pst = arch_decode_tensor_f32(*pe, model->pos_embd_host_); !pst) return pst;
            model->pos_embd_rows_ = (!pe->shape.empty()) ? static_cast<uint32_t>(pe->shape[0]) : 0u;
        }
        if (const WeightTensor* tte = find_any(archive, {"token_type_embd.weight", "embeddings.token_type_embeddings.weight"})) {
            if (Status tst = arch_decode_tensor_f32(*tte, model->token_type_embd_host_); !tst) return tst;
            model->token_type_embd_rows_ = (!tte->shape.empty()) ? static_cast<uint32_t>(tte->shape[0]) : 0u;
        }
        if (find_any(archive, {"token_embd_norm.weight", "embeddings.LayerNorm.weight"})) {
            load_host_f32({"token_embd_norm.weight", "embeddings.LayerNorm.weight"}, model->embed_ln_w_);
            load_host_f32({"token_embd_norm.bias", "embeddings.LayerNorm.bias"}, model->embed_ln_b_);
        }

        // Optional Jina Reranker v3 / v3.5 2-layer MLP projector (projector.0.weight -> ReLU -> projector.2.weight)
        if (const WeightTensor* p0 = archive.find_tensor("projector.0.weight")) {
            if (const WeightTensor* p2 = archive.find_tensor("projector.2.weight");
                p2 && p0->shape.size() >= 2 && p2->shape.size() >= 2) {
                if (Status s0 = arch_decode_tensor_f32(*p0, model->jina_proj_.w0); !s0) return s0;
                if (Status s2 = arch_decode_tensor_f32(*p2, model->jina_proj_.w2); !s2) return s2;
                load_host_f32({"projector.0.bias"}, model->jina_proj_.b0);
                load_host_f32({"projector.2.bias"}, model->jina_proj_.b2);
                model->jina_proj_.hid_dim = static_cast<uint32_t>(p0->shape[0]);
                model->jina_proj_.in_dim  = static_cast<uint32_t>(p0->shape[1]);
                model->jina_proj_.out_dim = static_cast<uint32_t>(p2->shape[0]);
                model->jina_proj_.active = (model->jina_proj_.hid_dim > 0u && model->jina_proj_.in_dim > 0u &&
                                            model->jina_proj_.out_dim > 0u &&
                                            static_cast<uint32_t>(p2->shape[1]) == model->jina_proj_.hid_dim);
            }
        }

        // Optional Sentence-Transformers 2_Dense head
        if (const WeightTensor* dh = archive.find_tensor("dense_head.weight"); dh && dh->shape.size() >= 2) {
            if (Status ds = arch_decode_tensor_f32(*dh, model->dense_head_.w); !ds) return ds;
            load_host_f32({"dense_head.bias"}, model->dense_head_.b);
            model->dense_head_.out_dim = static_cast<uint32_t>(dh->shape[0]);
            model->dense_head_.in_dim  = static_cast<uint32_t>(dh->shape[1]);
            model->dense_head_.use_tanh = cfg.dense_head_use_tanh;
            model->dense_head_.active = (model->dense_head_.out_dim > 0u && model->dense_head_.in_dim > 0u);
        }

        // Optional Cross-Encoder classification / reranking head (RoBERTa dense+tanh+out_proj OR BERT/Qwen3 classifier/score/cls.output)
        if (const WeightTensor* co = archive.find_tensor("classifier.out_proj.weight"); co && co->shape.size() >= 2) {
            model->cls_head_.roberta_style = true;
            if (const WeightTensor* cd = archive.find_tensor("classifier.dense.weight"); cd && cd->shape.size() >= 2) {
                if (Status ds = arch_decode_tensor_f32(*cd, model->cls_head_.dense_w); !ds) return ds;
                load_host_f32({"classifier.dense.bias"}, model->cls_head_.dense_b);
                model->cls_head_.hid_dim = static_cast<uint32_t>(cd->shape[0]);
                model->cls_head_.in_dim  = static_cast<uint32_t>(cd->shape[1]);
            }
            if (Status os = arch_decode_tensor_f32(*co, model->cls_head_.out_w); !os) return os;
            load_host_f32({"classifier.out_proj.bias"}, model->cls_head_.out_b);
            model->cls_head_.out_dim = static_cast<uint32_t>(co->shape[0]);
            if (model->cls_head_.in_dim == 0u) model->cls_head_.in_dim = static_cast<uint32_t>(co->shape[1]);
            model->cls_head_.active = (model->cls_head_.out_dim > 0u);
        } else if (const WeightTensor* cw = find_any(archive, {"classifier.weight", "score.weight",
                                                               "cls.output.weight", "cls.weight"});
                   cw && cw->shape.size() >= 2) {
            if (const WeightTensor* pw = archive.find_tensor("pooler.dense.weight"); pw && pw->shape.size() >= 2) {
                if (Status ps = arch_decode_tensor_f32(*pw, model->cls_head_.pool_w); !ps) return ps;
                load_host_f32({"pooler.dense.bias"}, model->cls_head_.pool_b);
            }
            if (Status os = arch_decode_tensor_f32(*cw, model->cls_head_.out_w); !os) return os;
            load_host_f32({"classifier.bias", "score.bias", "cls.output.bias", "cls.bias"}, model->cls_head_.out_b);
            model->cls_head_.out_dim = static_cast<uint32_t>(cw->shape[0]);
            model->cls_head_.in_dim  = static_cast<uint32_t>(cw->shape[1]);
            model->cls_head_.active = (model->cls_head_.out_dim > 0u && model->cls_head_.in_dim > 0u);
        }

        const WeightTensor* head_wt = find_any(archive, {"output.weight", "lm_head.weight", "model.unembed.weight"});
        if (head_wt) {
            const bool q8_lm = single_q8_dense && !std::getenv("SI_BF16_LM_HEAD");
            auto h_or = upload_tensor(*plan.lm_head_device, *head_wt, false, MemDomain::DeviceLocal, q8_lm);
            if (!h_or) return h_or.status();
            model->lm_head_ = std::move(*h_or);
            if (plan.lm_head_device->info().kind != DeviceKind::Cpu) {
                advise_dontneed(head_wt->data, head_wt->nbytes);
            }
        } else if (cfg.tie_word_embeddings) {
            const bool q8_lm = single_q8_dense && !std::getenv("SI_BF16_LM_HEAD") && (emb_wt->dtype == DType::BF16);
            if (plan.lm_head_device == plan.embed_device && model->token_embd_.buf && !q8_lm) {
                model->lm_head_ = model->token_embd_;
            } else {
                auto h_or = upload_tensor(*plan.lm_head_device, *emb_wt, false, MemDomain::DeviceLocal, q8_lm);
                if (!h_or) return h_or.status();
                model->lm_head_ = std::move(*h_or);
                if (q8_lm && plan.lm_head_device == plan.embed_device && model->token_embd_.buf) {
                    model->token_embd_ = model->lm_head_;
                }
                if (plan.lm_head_device->info().kind != DeviceKind::Cpu) {
                    advise_dontneed(emb_wt->data, emb_wt->nbytes);
                }
            }
        } else if (cfg.is_encoder_only || cfg.has_classifier_head || cfg.has_jina_projector) {
            // Encoder / embedder / reranker models do not require an LM head.
        } else {
            return Status::not_found("Missing lm_head/output weight and tie_word_embeddings=false");
        }
        return Status::ok();
    }

    Status load_tp_sharded_layer(uint32_t l, const LayerPlacement& lp, LayerWeights& lw,
                                 const std::string& g_pre, const std::string& h_pre) const {
        std::vector<Device*> tp_devs;
        tp_devs.reserve(lp.tp_shards.size());
        lw.tp_shards.resize(lp.tp_shards.size());

        const WeightTensor* t_anorm = find_any(archive, {g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"});
        const WeightTensor* t_wq    = find_any(archive, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"});
        const WeightTensor* t_wk    = find_any(archive, {g_pre + "attn_k.weight", h_pre + "self_attn.k_proj.weight"});
        const WeightTensor* t_wv    = find_any(archive, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"});
        const WeightTensor* t_wo    = find_any(archive, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"});
        const WeightTensor* t_bq    = find_any(archive, {g_pre + "attn_q.bias", h_pre + "self_attn.q_proj.bias"});
        const WeightTensor* t_bk    = find_any(archive, {g_pre + "attn_k.bias", h_pre + "self_attn.k_proj.bias"});
        const WeightTensor* t_bv    = find_any(archive, {g_pre + "attn_v.bias", h_pre + "self_attn.v_proj.bias"});
        const WeightTensor* t_qn    = find_any(archive, {g_pre + "attn_q_norm.weight", h_pre + "self_attn.q_norm.weight"});
        const WeightTensor* t_kn    = find_any(archive, {g_pre + "attn_k_norm.weight", h_pre + "self_attn.k_norm.weight"});
        const WeightTensor* t_fnorm = find_any(archive, {g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"});
        const WeightTensor* t_gate  = find_any(archive, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"});
        const WeightTensor* t_up    = find_any(archive, {g_pre + "ffn_up.weight", h_pre + "mlp.up_proj.weight"});
        const WeightTensor* t_down  = find_any(archive, {g_pre + "ffn_down.weight", h_pre + "mlp.down_proj.weight"});
        if (!t_anorm || !t_wq || !t_wk || !t_wv || !t_wo || !t_fnorm || !t_gate || !t_up || !t_down) {
            return Status::not_found("Missing required weight tensor for TP layer " + std::to_string(l));
        }

        for (std::size_t s = 0; s < lp.tp_shards.size(); ++s) {
            const auto& sh = lp.tp_shards[s];
            Device& sdev = *sh.device;
            tp_devs.push_back(&sdev);
            auto& sw = lw.tp_shards[s];
            sw.spec = sh;

            const uint64_t q_off = static_cast<uint64_t>(sh.q_head_start) * cfg.head_dim;
            const uint64_t q_cnt = static_cast<uint64_t>(sh.q_head_count) * cfg.head_dim;
            const uint64_t kv_off = static_cast<uint64_t>(sh.kv_head_start) * cfg.head_dim;
            const uint64_t kv_cnt = static_cast<uint64_t>(sh.kv_head_count) * cfg.head_dim;

            auto u_an = upload_tensor(sdev, *t_anorm, true);           if (!u_an) return u_an.status(); sw.attn_norm = std::move(*u_an);
            auto u_wq = upload_row_slice(sdev, *t_wq, q_off, q_cnt, false);   if (!u_wq) return u_wq.status(); sw.wq = std::move(*u_wq);
            auto u_wk = upload_row_slice(sdev, *t_wk, kv_off, kv_cnt, false); if (!u_wk) return u_wk.status(); sw.wk = std::move(*u_wk);
            auto u_wv = upload_row_slice(sdev, *t_wv, kv_off, kv_cnt, false); if (!u_wv) return u_wv.status(); sw.wv = std::move(*u_wv);
            auto u_wo = upload_col_slice(sdev, *t_wo, q_off, q_cnt);          if (!u_wo) return u_wo.status(); sw.wo = std::move(*u_wo);
            if (t_bq) { auto u = upload_col_slice(sdev, *t_bq, q_off, q_cnt);   if (!u) return u.status(); sw.bq = std::move(*u); }
            if (t_bk) { auto u = upload_col_slice(sdev, *t_bk, kv_off, kv_cnt); if (!u) return u.status(); sw.bk = std::move(*u); }
            if (t_bv) { auto u = upload_col_slice(sdev, *t_bv, kv_off, kv_cnt); if (!u) return u.status(); sw.bv = std::move(*u); }
            if (t_qn) { auto u = upload_tensor(sdev, *t_qn, true);              if (!u) return u.status(); sw.q_norm = std::move(*u); }
            if (t_kn) { auto u = upload_tensor(sdev, *t_kn, true);              if (!u) return u.status(); sw.k_norm = std::move(*u); }

            auto u_fn = upload_tensor(sdev, *t_fnorm, true);           if (!u_fn) return u_fn.status(); sw.ffn_norm = std::move(*u_fn);
            auto u_gt = upload_row_slice(sdev, *t_gate, sh.ffn_start, sh.ffn_count, false); if (!u_gt) return u_gt.status(); sw.ffn_gate = std::move(*u_gt);
            auto u_up = upload_row_slice(sdev, *t_up, sh.ffn_start, sh.ffn_count, false);   if (!u_up) return u_up.status(); sw.ffn_up = std::move(*u_up);
            auto u_dn = upload_col_slice(sdev, *t_down, sh.ffn_start, sh.ffn_count);        if (!u_dn) return u_dn.status(); sw.ffn_down = std::move(*u_dn);
        }
        lw.tp_comm = std::make_unique<CommGroup>(std::move(tp_devs));
        return Status::ok();
    }

    Status load_layer_ple_and_mhc(uint32_t l, LayerWeights& lw,
                                  const std::string& g_pre, const std::string& h_pre) const {
        Status st = Status::ok();
        // Optional Qwen4-Exp Per-Layer Embedding (PLE) projections & norms
        if (cfg.is_ple_layer(l) && archive.find_tensor(g_pre + "ple_key.weight") != nullptr) {
            lw.ple.active = true;
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "ple_key.weight"}, false, lw.ple.key_proj))) return st;
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "ple_value.weight"}, false, lw.ple.value_proj))) return st;
            load_host_f32({g_pre + "ple_norm_key.weight"}, lw.ple.norm_key);
            load_host_f32({g_pre + "ple_norm_query.weight"}, lw.ple.norm_query);
            load_host_f32({g_pre + "ple_norm_conv.weight"}, lw.ple.norm_conv);
            load_host_f32({g_pre + "ple_conv1d.weight"}, lw.ple.conv1d);

            auto up_ple_f32 = [&](const std::vector<float>& v, BufferPtr& dst) {
                if (v.empty()) return;
                (void)arch_upload_f32_vec(*lw.attn_dev, v, dst);
            };
            up_ple_f32(lw.ple.norm_key, lw.ple.norm_key_dev);
            up_ple_f32(lw.ple.norm_query, lw.ple.norm_query_dev);
            up_ple_f32(lw.ple.norm_conv, lw.ple.norm_conv_dev);
            up_ple_f32(lw.ple.conv1d, lw.ple.conv1d_dev);
            if (!model->ple_state_.conv_hist.empty()) {
                up_ple_f32(model->ple_state_.conv_hist, lw.ple.conv_hist_dev);
            }
        }

        // Optional DeepSeek-V4.1 / GLM-5.3 Single-Pass Sinkhorn-Knopp mHC weights
        auto load_mhc_block = [&](const std::string& tag, MhcWeights& dst) {
            auto load_scalar_f32 = [&](std::initializer_list<std::string> names, float def_val) -> float {
                std::vector<float> tmp;
                if (load_host_f32(names, tmp) && !tmp.empty()) return tmp[0];
                return def_val;
            };
            const bool has_any =
                load_host_f32({h_pre + tag + ".phi_pre.weight", g_pre + tag + "_phi_pre.weight"}, dst.phi_pre) ||
                load_host_f32({h_pre + tag + ".phi_res.weight", g_pre + tag + "_phi_res.weight"}, dst.phi_res) ||
                load_host_f32({h_pre + tag + ".b_pre", g_pre + tag + "_b_pre"}, dst.b_pre);
            if (!has_any) return;
            load_host_f32({h_pre + tag + ".rms.weight", h_pre + tag + ".norm.weight", g_pre + tag + "_norm.weight"}, dst.rms_w);
            load_host_f32({h_pre + tag + ".phi_post.weight", g_pre + tag + "_phi_post.weight"}, dst.phi_post);
            if (dst.phi_res.empty()) load_host_f32({h_pre + tag + ".phi_res.weight", g_pre + tag + "_phi_res.weight"}, dst.phi_res);
            if (dst.b_pre.empty()) load_host_f32({h_pre + tag + ".b_pre", h_pre + tag + ".b_pre.weight", g_pre + tag + "_b_pre"}, dst.b_pre);
            load_host_f32({h_pre + tag + ".b_post", h_pre + tag + ".b_post.weight", g_pre + tag + "_b_post"}, dst.b_post);
            load_host_f32({h_pre + tag + ".b_res", h_pre + tag + ".b_res.weight", g_pre + tag + "_b_res"}, dst.b_res);
            dst.alpha_pre  = load_scalar_f32({h_pre + tag + ".alpha_pre",  g_pre + tag + "_alpha_pre"},  0.01f);
            dst.alpha_post = load_scalar_f32({h_pre + tag + ".alpha_post", g_pre + tag + "_alpha_post"}, 0.01f);
            dst.alpha_res  = load_scalar_f32({h_pre + tag + ".alpha_res",  g_pre + tag + "_alpha_res"},  0.01f);
            dst.active = true;
        };
        if (cfg.is_mhc()) {
            load_mhc_block("mhc_attn", lw.mhc_attn);
            load_mhc_block("mhc_ffn", lw.mhc_ffn);
        }
        if (cfg.attn_res_block_size > 0u) {
            load_host_f32({h_pre + "attn_res.proj.weight", h_pre + "attn_res_query.weight", g_pre + "attn_res_q.weight"}, lw.attn_res_q);
            load_host_f32({h_pre + "attn_res.norm.weight", h_pre + "attn_res_norm.weight", g_pre + "attn_res_norm.weight"}, lw.attn_res_norm);
            load_host_f32({h_pre + "ffn_res.proj.weight", h_pre + "ffn_res_query.weight", g_pre + "ffn_res_q.weight"}, lw.ffn_res_q);
            load_host_f32({h_pre + "ffn_res.norm.weight", h_pre + "ffn_res_norm.weight", g_pre + "ffn_res_norm.weight"}, lw.ffn_res_norm);
        }
        return Status::ok();
    }

    Status load_layer_attn(uint32_t l, const LayerPlacement& lp, LayerWeights& lw,
                           const std::string& g_pre, const std::string& h_pre) {
        Status st = Status::ok();
        // Pre-attention norm OR Hyper-Connection (Qwen4-Exp dynamic OR NemoChonk static)
        if (cfg.is_hc() && cfg.hc_static) {
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "attn_norm.weight"}, true, lw.attn_norm))) return st;
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_read.weight"}, true, lw.shc_attn.read))) return st;
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_write.weight"}, true, lw.shc_attn.write))) return st;
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_mix.weight"}, true, lw.shc_attn.mix))) return st;
            if (archive.find_tensor(g_pre + "hc_moe_read.weight")) {
                if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_moe_read.weight"}, true, lw.shc_moe_read))) return st;
                if (!(st = load_req(l, *lw.attn_dev, {g_pre + "ffn_pre_exp_norm.weight"}, true, lw.ffn_pre_exp_norm))) return st;
            }
        } else if (cfg.is_hc()) {
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_norm.weight"}, true, lw.hc_attn.norm))) return st;
            if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_up.weight"}, false, lw.hc_attn.up))) return st;
            if (archive.find_tensor(g_pre + "hc_attn_down_inject.weight")) {
                if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_down_inject.weight"}, false, lw.hc_attn.down_inject))) return st;
            } else {
                if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_down.weight"}, false, lw.hc_attn.down))) return st;
                if (!(st = load_req(l, *lw.attn_dev, {g_pre + "hc_attn_inject.weight"}, false, lw.hc_attn.inject))) return st;
            }
        } else {
            const bool opt_attn_norm = (cfg.post_norm_only || cfg.post_layernorm || cfg.arch == "modernbert");
            if (opt_attn_norm) {
                if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, true, lw.attn_norm))) return st;
            } else {
                if (!(st = load_req(l, *lw.attn_dev, {g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, true, lw.attn_norm))) return st;
            }
            if (cfg.use_layernorm) {
                load_host_f32({g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, lw.attn_norm_w);
                load_host_f32({g_pre + "attn_norm.bias", h_pre + "input_layernorm.bias"}, lw.attn_norm_b);
            }
        }

        const bool has_kda_weights = (find_any(archive, {
            h_pre + "linear_attn.f_a_proj.weight", h_pre + "self_attn.f_a_proj.weight", g_pre + "ssm_f_a.weight"}) != nullptr);
        if (cfg.is_gdn_layer(l) || has_kda_weights ||
            find_any(archive, {g_pre + "attn_qkv_gate.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"}) != nullptr) {
            if (!(st = load_layer_gdn(l, lp, lw, g_pre, h_pre, has_kda_weights))) return st;
        } else if (cfg.is_mla() &&
            (!cfg.layer_has_kv(l) || find_any(archive, {g_pre + "attn_kv_a_mqa.weight", h_pre + "self_attn.kv_a_proj_with_mqa.weight"}))) {
            if (!(st = load_layer_mla(l, lp, lw, g_pre, h_pre))) return st;
        } else {
            if (!(st = load_layer_std_attn(l, lp, lw, g_pre, h_pre))) return st;
        }

        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q.bias", h_pre + "self_attn.q_proj.bias"}, true, lw.bq))) return st;
        if (lw.has_own_kv) {
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_k.bias", h_pre + "self_attn.k_proj.bias"}, true, lw.bk))) return st;
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_v.bias", h_pre + "self_attn.v_proj.bias"}, true, lw.bv))) return st;
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_k_norm.weight", h_pre + "self_attn.k_norm.weight"}, true, lw.k_norm))) return st;
        }
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_output.bias", h_pre + "self_attn.o_proj.bias"}, true, lw.bo))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q_norm.weight", h_pre + "self_attn.q_norm.weight"}, true, lw.q_norm))) return st;
        if (const WeightTensor* qn_wt = find_any(archive, {g_pre + "attn_q_norm.weight", h_pre + "self_attn.q_norm.weight"})) {
            const uint32_t eff_hd = (lw.layer_head_dim > 0u) ? lw.layer_head_dim : cfg.head_dim;
            if (eff_hd > 0u && arch_tensor_numel(*qn_wt) > eff_hd) {
                lw.qk_norm_full = true;
            }
        }
        const bool want_weightless_qk = cfg.weightless_qk_norm || (cfg.use_qk_norm_rope_only && !cfg.layer_is_no_rope(l));
        if (want_weightless_qk && (!lw.q_norm.buf || !lw.k_norm.buf)) {
            auto& pair = weightless_qk_bufs[lw.attn_dev];
            if (!pair.first) {
                const float q_sc = cfg.weightless_qk_norm ? cfg.qk_scale_factor : 1.0f;
                std::vector<float> qv(cfg.head_dim, q_sc);
                std::vector<float> kv(cfg.head_dim, 1.0f);
                if (!(st = arch_upload_f32_vec(*lw.attn_dev, qv, pair.first))) return st;
                if (!(st = arch_upload_f32_vec(*lw.attn_dev, kv, pair.second))) return st;
            }
            if (!lw.q_norm.buf) { lw.q_norm.device = lw.attn_dev; lw.q_norm.buf = pair.first;  lw.q_norm.dtype = DType::F32; }
            if (!lw.k_norm.buf) { lw.k_norm.device = lw.attn_dev; lw.k_norm.buf = pair.second; lw.k_norm.dtype = DType::F32; }
        }
        return Status::ok();
    }

    Status load_layer_gdn(uint32_t l, const LayerPlacement& lp, LayerWeights& lw,
                          const std::string& g_pre, const std::string& h_pre, bool has_kda_weights) {
        Status st = Status::ok();
        lw.is_gdn = true;
        lw.gdn_is_kda = cfg.gdn_channel_wise_decay || has_kda_weights;
        if (archive.find_tensor(g_pre + "attn_qkv_gate.weight")) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_qkv_gate.weight"}, lw.gdn_in_qkvz))) return st;
        } else if (find_any(archive, {g_pre + "attn_qkv.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"})) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev,
                                   {g_pre + "attn_qkv.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"}, lw.gdn_in_qkv))) return st;
            if (find_any(archive, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight"})) {
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight"}, lw.gdn_in_z))) return st;
            }
        } else {
            // NemoChonk GDP / Kimi-K3 & GLM-5.3 KDA: separate Q, K, V, gate projections.
            // Fuse attn_q + attn_k + attn_v (+ attn_gate!) into ONE contiguous lw.gdn_in_qkvz buffer!
            const WeightTensor* tq = find_any(archive, {g_pre + "attn_q.weight", h_pre + "linear_attn.q_proj.weight", h_pre + "self_attn.q_proj.weight"});
            const WeightTensor* tk = find_any(archive, {g_pre + "attn_k.weight", h_pre + "linear_attn.k_proj.weight", h_pre + "self_attn.k_proj.weight"});
            const WeightTensor* tv = find_any(archive, {g_pre + "attn_v.weight", h_pre + "linear_attn.v_proj.weight", h_pre + "self_attn.v_proj.weight"});
            const WeightTensor* tz = find_any(archive, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight", h_pre + "self_attn.in_proj_z.weight"});
            const uint64_t sq_bits = lw.attn_dev->info().supported_quants;
            const bool can_fuse_qkvz = (tq && tk && tv && tz && !lw.prefill_npu_dev &&
                                        tq->dtype == tk->dtype && tq->dtype == tv->dtype && tq->dtype == tz->dtype &&
                                        (sq_bits & dtype_to_quant_bit(tq->dtype)) != 0u);
            const bool can_fuse_qkv = (!can_fuse_qkvz && tq && tk && tv && !lw.prefill_npu_dev &&
                                       tq->dtype == tk->dtype && tq->dtype == tv->dtype &&
                                       (sq_bits & dtype_to_quant_bit(tq->dtype)) != 0u);
            if (can_fuse_qkvz) {
                if (!(st = upload_concat_tensors(*lw.attn_dev, {tq, tk, tv, tz}, lw.gdn_in_qkvz))) return st;
            } else if (can_fuse_qkv) {
                if (!(st = upload_concat_tensors(*lw.attn_dev, {tq, tk, tv}, lw.gdn_in_qkv))) return st;
                if (tz) {
                    if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_gate.weight"}, lw.gdn_in_z))) return st;
                }
            } else {
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "linear_attn.q_proj.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_k.weight", h_pre + "linear_attn.k_proj.weight", h_pre + "self_attn.k_proj.weight"}, lw.wk))) return st;
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_v.weight", h_pre + "linear_attn.v_proj.weight", h_pre + "self_attn.v_proj.weight"}, lw.wv))) return st;
                if (tz) {
                    if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight", h_pre + "self_attn.in_proj_z.weight"}, lw.gdn_in_z))) return st;
                }
            }
        }
        if (archive.find_tensor(g_pre + "ssm_beta_alpha.weight")) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_beta_alpha.weight"}, lw.gdn_in_ba))) return st;
        } else {
            if (const WeightTensor* fa_wt = find_any(archive, {h_pre + "linear_attn.f_a_proj.weight", h_pre + "self_attn.f_a_proj.weight", g_pre + "ssm_f_a.weight"})) {
                lw.gdn_is_kda = true;
                lw.gdn_f_rank = (!fa_wt->shape.empty()) ? static_cast<uint32_t>(fa_wt->shape[0]) : 0u;
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.f_a_proj.weight", h_pre + "self_attn.f_a_proj.weight", g_pre + "ssm_f_a.weight"}, lw.gdn_f_a))) return st;
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.f_b_proj.weight", h_pre + "self_attn.f_b_proj.weight", g_pre + "ssm_f_b.weight"}, lw.gdn_f_b))) return st;
            } else if (find_any(archive, {g_pre + "ssm_alpha.weight", h_pre + "linear_attn.in_proj_a.weight", h_pre + "self_attn.in_proj_a.weight"})) {
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_alpha.weight", h_pre + "linear_attn.in_proj_a.weight", h_pre + "self_attn.in_proj_a.weight"}, lw.gdn_in_a))) return st;
            }
            if (const WeightTensor* ga_wt = find_any(archive, {h_pre + "linear_attn.g_a_proj.weight", h_pre + "self_attn.g_a_proj.weight", g_pre + "ssm_g_a.weight"})) {
                lw.gdn_g_rank = (!ga_wt->shape.empty()) ? static_cast<uint32_t>(ga_wt->shape[0]) : 0u;
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.g_a_proj.weight", h_pre + "self_attn.g_a_proj.weight", g_pre + "ssm_g_a.weight"}, lw.gdn_g_a))) return st;
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.g_b_proj.weight", h_pre + "self_attn.g_b_proj.weight", g_pre + "ssm_g_b.weight"}, lw.gdn_g_b))) return st;
            }
            if (find_any(archive, {g_pre + "ssm_beta.weight", h_pre + "linear_attn.in_proj_b.weight", h_pre + "linear_attn.b_proj.weight", h_pre + "self_attn.b_proj.weight"})) {
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_beta.weight", h_pre + "linear_attn.in_proj_b.weight", h_pre + "linear_attn.b_proj.weight", h_pre + "self_attn.b_proj.weight"}, lw.gdn_in_b))) return st;
            }
        }
        if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev,
                               {h_pre + "linear_attn.out_proj.weight", h_pre + "linear_attn.o_proj.weight", h_pre + "self_attn.o_proj.weight", g_pre + "ssm_out.weight", g_pre + "attn_output.weight"}, lw.gdn_out))) return st;

        load_host_f32({h_pre + "linear_attn.conv1d.weight", h_pre + "self_attn.conv1d.weight", g_pre + "ssm_conv1d.weight"}, lw.gdn_conv_w);
        load_host_f32({h_pre + "linear_attn.conv1d.bias", h_pre + "self_attn.conv1d.bias", g_pre + "ssm_conv1d.bias"}, lw.gdn_conv_b);
        if (lw.gdn_conv_w.empty()) {
            std::vector<float> qc, kc, vc;
            if (load_host_f32({h_pre + "linear_attn.q_conv1d.weight", h_pre + "self_attn.q_conv1d.weight"}, qc) &&
                load_host_f32({h_pre + "linear_attn.k_conv1d.weight", h_pre + "self_attn.k_conv1d.weight"}, kc) &&
                load_host_f32({h_pre + "linear_attn.v_conv1d.weight", h_pre + "self_attn.v_conv1d.weight"}, vc)) {
                lw.gdn_conv_w.reserve(qc.size() + kc.size() + vc.size());
                lw.gdn_conv_w.insert(lw.gdn_conv_w.end(), qc.begin(), qc.end());
                lw.gdn_conv_w.insert(lw.gdn_conv_w.end(), kc.begin(), kc.end());
                lw.gdn_conv_w.insert(lw.gdn_conv_w.end(), vc.begin(), vc.end());
            }
        }
        lw.gdn_a_is_neg_exp = (archive.find_tensor(g_pre + "ssm_a") != nullptr ||
                               archive.find_tensor(g_pre + "ssm_a.weight") != nullptr);
        load_host_f32({h_pre + "linear_attn.A_log", h_pre + "self_attn.A_log", g_pre + "ssm_a", g_pre + "ssm_a.weight"}, lw.gdn_a_log);
        load_host_f32({h_pre + "linear_attn.dt_bias", h_pre + "self_attn.dt_bias", g_pre + "ssm_dt.bias"}, lw.gdn_dt_bias);
        load_host_f32({h_pre + "linear_attn.norm.weight", h_pre + "linear_attn.o_norm.weight", h_pre + "self_attn.o_norm.weight", g_pre + "ssm_norm.weight"}, lw.gdn_norm_w);

        const uint32_t R = std::max<uint32_t>(1u, cfg.gdn_householder_count);
        const uint32_t nk = cfg.gdn_num_k_heads > 0 ? cfg.gdn_num_k_heads : cfg.num_kv_heads;
        const uint32_t nv = cfg.gdn_num_v_heads > 0 ? cfg.gdn_num_v_heads : cfg.num_heads;
        const uint32_t hk = cfg.gdn_head_k_dim > 0 ? cfg.gdn_head_k_dim : cfg.head_dim;
        const uint32_t hv = cfg.gdn_head_v_dim > 0 ? cfg.gdn_head_v_dim : cfg.head_dim;
        const uint32_t conv_d = (1u + R) * nk * hk + R * nv * hv;
        lw.gdn_state.init(conv_d, cfg.gdn_conv_kernel, nk, nv, hk, hv);

        // Stage GDN weights & recurrent state onto attn_dev for zero-sync GPU GDN execution!
        auto upload_f32_vec = [&](const std::vector<float>& v, BufferPtr& dst) -> Status {
            return v.empty() ? Status::ok() : arch_upload_f32_vec(*lw.attn_dev, v, dst);
        };
        if (!(st = upload_f32_vec(lw.gdn_conv_w, lw.gdn_conv_w_dev))) return st;
        if (!(st = upload_f32_vec(lw.gdn_a_log, lw.gdn_a_log_dev))) return st;
        if (!(st = upload_f32_vec(lw.gdn_dt_bias, lw.gdn_dt_bias_dev))) return st;
        if (!(st = upload_f32_vec(lw.gdn_norm_w, lw.gdn_norm_w_dev))) return st;
        if (!(st = upload_f32_vec(lw.gdn_state.conv_state, lw.gdn_conv_state_dev))) return st;
        if (!(st = upload_f32_vec(lw.gdn_state.ssm_state, lw.gdn_ssm_state_dev))) return st;
        return Status::ok();
    }

    Status load_layer_mla(uint32_t l, const LayerPlacement& lp, LayerWeights& lw,
                          const std::string& g_pre, const std::string& h_pre) {
        Status st = Status::ok();
        if (cfg.q_lora_rank > 0 &&
            find_any(archive, {g_pre + "attn_q_a.weight", h_pre + "self_attn.q_a_proj.weight"})) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q_a.weight", h_pre + "self_attn.q_a_proj.weight"}, lw.wq_a))) return st;
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q_a_norm.weight", h_pre + "self_attn.q_a_layernorm.weight"}, true, lw.q_a_norm))) return st;
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q_b.weight", h_pre + "self_attn.q_b_proj.weight"}, lw.wq_b))) return st;
        } else {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
        }
        lw.has_own_kv = cfg.layer_has_kv(l);
        if (lw.has_own_kv) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_kv_a_mqa.weight", h_pre + "self_attn.kv_a_proj_with_mqa.weight"}, lw.wkv_a))) return st;
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_kv_a_norm.weight", h_pre + "self_attn.kv_a_layernorm.weight"}, true, lw.kv_a_norm))) return st;
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_kv_b.weight", h_pre + "self_attn.kv_b_proj.weight"}, lw.wkv_b))) return st;
        }
        if (find_any(archive, {g_pre + "attn_gate.weight", h_pre + "self_attn.o_gate.weight", h_pre + "self_attn.gate_proj.weight"})) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev,
                                   {g_pre + "attn_gate.weight", h_pre + "self_attn.o_gate.weight", h_pre + "self_attn.gate_proj.weight"}, lw.attn_gate))) return st;
        }
        if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"}, lw.wo))) return st;
        if (cfg.indexer_head_count > 0u && cfg.indexer_head_dim > 0u && cfg.indexer_top_k > 0u &&
            find_any(archive, {h_pre + "self_attn.indexer.wq_b.weight", g_pre + "attn_idx_q_b.weight"}) &&
            find_any(archive, {h_pre + "self_attn.indexer.wk.weight", g_pre + "attn_idx_k.weight"}) &&
            find_any(archive, {h_pre + "self_attn.indexer.weights_proj.weight", g_pre + "attn_idx_weights_proj.weight"})) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.wq_b.weight", g_pre + "attn_idx_q_b.weight"}, lw.dsa_idx.wq_b))) return st;
            if (!(st = load_linear(l, lp, *lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.wk.weight", g_pre + "attn_idx_k.weight"}, lw.dsa_idx.wk))) return st;
            if (!(st = load_linear(l, lp, *lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.weights_proj.weight", g_pre + "attn_idx_weights_proj.weight"}, lw.dsa_idx.weights_proj))) return st;
            load_host_f32({h_pre + "self_attn.indexer.k_norm.weight", g_pre + "attn_idx_k_norm.weight"}, lw.dsa_idx.k_norm_w);
            load_host_f32({h_pre + "self_attn.indexer.k_norm.bias", g_pre + "attn_idx_k_norm.bias"}, lw.dsa_idx.k_norm_b);
            lw.dsa_idx.k_cache.assign(static_cast<std::size_t>(max_seq_len) * cfg.indexer_head_dim, 0.0f);
            lw.dsa_idx.active = true;
        }
        return Status::ok();
    }

    Status load_layer_std_attn(uint32_t l, const LayerPlacement& lp, LayerWeights& lw,
                               const std::string& g_pre, const std::string& h_pre) {
        Status st = Status::ok();
        lw.layer_head_dim = cfg.layer_hd(l);
        if (const WeightTensor* wq_wt = find_any(archive, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"})) {
            const uint64_t q_dim = static_cast<uint64_t>(cfg.num_heads) * lw.layer_head_dim;
            if (!wq_wt->shape.empty() && static_cast<uint64_t>(wq_wt->shape[0]) == 2u * q_dim) {
                lw.attn_has_output_gate = true;
            }
        }
        const WeightTensor* wq_wt   = find_any(archive, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"});
        const WeightTensor* gate_wt = find_any(archive, {h_pre + "self_attn.gate_proj.weight"});
        const WeightTensor* wk_wt   = find_any(archive, {g_pre + "attn_k.weight", h_pre + "self_attn.k_proj.weight"});
        const WeightTensor* wv_wt   = find_any(archive, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"});
        lw.has_own_kv = cfg.layer_has_kv(l);

        bool loaded_qkvg_cat = false;
        if (lw.has_own_kv && !lw.attn_has_output_gate && wq_wt && wk_wt && wv_wt) {
            if (gate_wt) {
                const WeightTensor* wts4[4] = {wq_wt, gate_wt, wk_wt, wv_wt};
                WeightBuf* dsts4[4] = {&lw.wq, &lw.attn_gate, &lw.wk, &lw.wv};
                loaded_qkvg_cat = try_load_concat_nvfp4_linear(lp, *lw.attn_dev, lw.prefill_npu_dev,
                                                               wts4, dsts4, 4u, cfg.hidden_size,
                                                               lw.attn_qkvg_cat, lw.attn_qkvg_rel, &lw.attn_qkvg_count);
            } else {
                const WeightTensor* wts3[3] = {wq_wt, wk_wt, wv_wt};
                WeightBuf* dsts3[3] = {&lw.wq, &lw.wk, &lw.wv};
                loaded_qkvg_cat = try_load_concat_nvfp4_linear(lp, *lw.attn_dev, lw.prefill_npu_dev,
                                                               wts3, dsts3, 3u, cfg.hidden_size,
                                                               lw.attn_qkvg_cat, lw.attn_qkvg_rel, &lw.attn_qkvg_count);
            }
        }
        if (!loaded_qkvg_cat) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
            if (gate_wt) {
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {h_pre + "self_attn.gate_proj.weight"}, lw.attn_gate))) return st;
            }
            if (lw.has_own_kv) {
                if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_k.weight", h_pre + "self_attn.k_proj.weight"}, lw.wk))) return st;
                if (wv_wt) {
                    if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"}, lw.wv))) return st;
                } else if (cfg.attn_k_eq_v) {
                    lw.attn_k_eq_v = true;
                } else {
                    return Status::not_found("Missing attn_v weight for layer " + std::to_string(l));
                }
            }
        }
        if (!(st = load_linear(l, lp, *lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"}, lw.wo))) return st;
        if (cfg.layer_has_msa(l) &&
            find_any(archive, {h_pre + "self_attn.indexer.q_proj.weight", g_pre + "attn_idx_q.weight"}) &&
            find_any(archive, {h_pre + "self_attn.indexer.k_proj.weight", g_pre + "attn_idx_k.weight"})) {
            if (!(st = load_linear(l, lp, *lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.q_proj.weight", g_pre + "attn_idx_q.weight"}, lw.msa_idx.q_proj))) return st;
            if (!(st = load_linear(l, lp, *lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.k_proj.weight", g_pre + "attn_idx_k.weight"}, lw.msa_idx.k_proj))) return st;
            const uint32_t inh = (cfg.indexer_head_count > 0u) ? cfg.indexer_head_count : cfg.num_kv_heads;
            const uint32_t ihd = (cfg.indexer_head_dim > 0u) ? cfg.indexer_head_dim : lw.layer_head_dim;
            lw.msa_idx.k_cache.assign(static_cast<std::size_t>(max_seq_len) * inh * ihd, 0.0f);
            lw.msa_idx.active = true;
        }
        return Status::ok();
    }

    Status load_layer_ffn(uint32_t l, const LayerPlacement& lp, LayerWeights& lw,
                          const std::string& g_pre, const std::string& h_pre) {
        Status st = Status::ok();
        // Pre-FFN norm OR Hyper-Connection (Qwen4-Exp dynamic OR NemoChonk static)
        if (cfg.is_hc() && cfg.hc_static) {
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_norm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_read.weight"}, true, lw.shc_ffn.read))) return st;
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_write.weight"}, true, lw.shc_ffn.write))) return st;
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_mix.weight"}, true, lw.shc_ffn.mix))) return st;
        } else if (cfg.is_hc()) {
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_norm.weight"}, true, lw.hc_ffn.norm))) return st;
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_up.weight"}, false, lw.hc_ffn.up))) return st;
            if (archive.find_tensor(g_pre + "hc_ffn_down_inject.weight")) {
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_down_inject.weight"}, false, lw.hc_ffn.down_inject))) return st;
            } else {
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_down.weight"}, false, lw.hc_ffn.down))) return st;
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "hc_ffn_inject.weight"}, false, lw.hc_ffn.inject))) return st;
            }
        } else if (cfg.post_layernorm) {
            load_host_f32({g_pre + "attn_output_norm.weight", h_pre + "post_attention_layernorm.weight"}, lw.post_attn_norm_w);
            load_host_f32({g_pre + "attn_output_norm.bias", h_pre + "post_attention_layernorm.bias"}, lw.post_attn_norm_b);
            load_host_f32({g_pre + "layer_output_norm.weight", h_pre + "post_feedforward_layernorm.weight"}, lw.post_ffn_norm_w);
            load_host_f32({g_pre + "layer_output_norm.bias", h_pre + "post_feedforward_layernorm.bias"}, lw.post_ffn_norm_b);
        } else if (cfg.post_norm_only) {
            if (!(st = load_opt(*lw.attn_dev, {h_pre + "post_attention_layernorm.weight", g_pre + "post_attention_norm.weight", g_pre + "attn_post_norm.weight"}, true, lw.post_attn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "pre_feedforward_layernorm.weight", g_pre + "ffn_norm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm.weight", g_pre + "post_ffw_norm.weight", g_pre + "ffn_post_norm.weight"}, true, lw.post_ffn_norm))) return st;
        } else if (find_any(archive, {h_pre + "pre_feedforward_layernorm.weight"})) {
            if (!(st = load_opt(*lw.attn_dev, {h_pre + "post_attention_layernorm.weight"}, true, lw.post_attn_norm))) return st;
            if (!(st = load_req(l, *lw.ffn_dev, {h_pre + "pre_feedforward_layernorm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm.weight"}, true, lw.post_ffn_norm))) return st;
        } else {
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "post_attention_norm.weight", g_pre + "attn_post_norm.weight"}, true, lw.post_attn_norm))) return st;
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "post_ffw_norm.weight", g_pre + "ffn_post_norm.weight"}, true, lw.post_ffn_norm))) return st;
            if (cfg.use_layernorm) {
                load_host_f32({g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"}, lw.ffn_norm_w);
                load_host_f32({g_pre + "ffn_norm.bias", h_pre + "post_attention_layernorm.bias"}, lw.ffn_norm_b);
            }
        }

        if (!lw.is_moe_layer) {
            const WeightTensor* gate_wt = find_any(archive, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"});
            const WeightTensor* up_wt   = find_any(archive, {g_pre + "ffn_up.weight", h_pre + "mlp.up_proj.weight"});
            bool loaded_gu_cat = false;
            if (gate_wt && up_wt) {
                const WeightTensor* wts2[2] = {gate_wt, up_wt};
                WeightBuf* dsts2[2] = {&lw.ffn_gate, &lw.ffn_up};
                loaded_gu_cat = try_load_concat_nvfp4_linear(lp, *lw.ffn_dev, lw.prefill_npu_dev,
                                                             wts2, dsts2, 2u, cfg.hidden_size,
                                                             lw.ffn_gate_up_cat, lw.ffn_gu_rel);
            }
            if (!loaded_gu_cat) {
                if (gate_wt) {
                    if (!(st = load_linear(l, lp, *lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"}, lw.ffn_gate))) return st;
                }
                if (!(st = load_linear(l, lp, *lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_up.weight", h_pre + "mlp.up_proj.weight"}, lw.ffn_up))) return st;
            }
            if (!(st = load_linear(l, lp, *lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_down.weight", h_pre + "mlp.down_proj.weight"}, lw.ffn_down))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_gate.bias", h_pre + "mlp.gate_proj.bias"}, true, lw.b_ffn_gate))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_up.bias", h_pre + "mlp.up_proj.bias"}, true, lw.b_ffn_up))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_down.bias", h_pre + "mlp.down_proj.bias"}, true, lw.b_ffn_down))) return st;
            if (model->g4_ple_active_ || cfg.gemma4_ple_dim > 0u) {
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "inp_gate.weight", h_pre + "per_layer_input_gate.weight"}, false, lw.g4_ple_inp_gate))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "proj.weight", h_pre + "per_layer_projection.weight"}, false, lw.g4_ple_proj))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "post_norm.weight", h_pre + "post_per_layer_input_norm.weight"}, true, lw.g4_ple_post_norm))) return st;
            }
        } else {
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm_1.weight", g_pre + "post_ffw_norm_1.weight"}, true, lw.post_ffn_norm_1))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "pre_feedforward_layernorm_2.weight", g_pre + "pre_ffw_norm_2.weight", g_pre + "ffn_norm_2.weight"}, true, lw.pre_ffn_norm_2))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm_2.weight", g_pre + "post_ffw_norm_2.weight"}, true, lw.post_ffn_norm_2))) return st;
            if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_gate_inp.weight", h_pre + "mlp.gate.weight",
                                                 h_pre + "router.proj.weight", h_pre + "mlp.router.proj.weight"}, false, lw.moe_router))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_gate_inp.bias", h_pre + "mlp.gate.bias"}, true, lw.moe_router_bias))) return st;
            if (cfg.gemma4_router) {
                std::vector<float> rscale_h;
                load_host_f32({h_pre + "router.scale", h_pre + "router.scale.weight",
                               h_pre + "mlp.router.scale", g_pre + "ffn_gate_inp.scale", g_pre + "ffn_gate_inp_scale.weight"}, rscale_h);
                if (rscale_h.size() < cfg.hidden_size) rscale_h.assign(cfg.hidden_size, 1.0f);
                const float inv_sq_h = 1.0f / std::sqrt(static_cast<float>(cfg.hidden_size));
                for (float& v : rscale_h) v *= inv_sq_h;
                auto rsb_or = arch_upload_f32_vec_wb(*lw.ffn_dev, rscale_h);
                if (!rsb_or) return rsb_or.status();
                lw.moe_router_scale = std::move(*rsb_or);
            } else {
                if (!(st = load_opt(*lw.ffn_dev, {h_pre + "router.scale", h_pre + "router.scale.weight",
                                                  h_pre + "mlp.router.scale", g_pre + "ffn_gate_inp_scale.weight"}, true, lw.moe_router_scale))) return st;
            }
            load_host_f32({h_pre + "router.per_expert_scale", h_pre + "router.per_expert_scale.weight",
                           h_pre + "mlp.router.per_expert_scale", g_pre + "ffn_down_exps.scale", g_pre + "ffn_exp_scale.weight"}, lw.moe_per_expert_scale);
            if (!lw.moe_per_expert_scale.empty()) {
                auto pesb_or = arch_upload_f32_vec_wb(*lw.ffn_dev, lw.moe_per_expert_scale);
                if (!pesb_or) return pesb_or.status();
                lw.moe_per_expert_scale_dev = std::move(*pesb_or);
            }
            if (archive.find_tensor(g_pre + "exp_probs_b.bias")) {
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "exp_probs_b.bias"}, true, lw.moe_exp_probs_b))) return st;
                load_host_f32({g_pre + "exp_probs_b.bias"}, lw.moe_exp_probs_b_host);
            }
            if (archive.find_tensor(g_pre + "ffn_latent_down.weight")) {
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_latent_down.weight"}, false, lw.moe_latent_down, true))) return st;
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_latent_up.weight"}, false, lw.moe_latent_up, true))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_routed_norm.weight"}, true, lw.moe_routed_norm))) return st;
            }

            // Optional gated or non-gated shared expert (Qwen3-Next / Qwen4-Exp / NemoChonk / Gemma 4 parallel dense MLP)
            if (archive.find_tensor(g_pre + "ffn_up_shexp.weight")) {
                if (archive.find_tensor(g_pre + "ffn_gate_shexp.weight")) {
                    if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_gate_shexp.weight"}, false, lw.shexp_gate, true))) return st;
                }
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_up_shexp.weight"}, false, lw.shexp_up, true))) return st;
                if (!(st = load_req(l, *lw.ffn_dev, {g_pre + "ffn_down_shexp.weight"}, false, lw.shexp_down, true))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_gate_inp_shexp.weight"}, false, lw.shexp_gate_inp))) return st;
            } else if (cfg.parallel_dense_and_moe &&
                       find_any(archive, {h_pre + "mlp.up_proj.weight", g_pre + "ffn_up.weight"})) {
                if (find_any(archive, {h_pre + "mlp.gate_proj.weight", g_pre + "ffn_gate.weight"})) {
                    if (!(st = load_req(l, *lw.ffn_dev, {h_pre + "mlp.gate_proj.weight", g_pre + "ffn_gate.weight"}, false, lw.shexp_gate, true))) return st;
                }
                if (!(st = load_req(l, *lw.ffn_dev, {h_pre + "mlp.up_proj.weight", g_pre + "ffn_up.weight"}, false, lw.shexp_up, true))) return st;
                if (!(st = load_req(l, *lw.ffn_dev, {h_pre + "mlp.down_proj.weight", g_pre + "ffn_down.weight"}, false, lw.shexp_down, true))) return st;
            }

            const WeightTensor* stacked_gate = archive.find_tensor(g_pre + "ffn_gate_exps.weight");
            const WeightTensor* stacked_up   = archive.find_tensor(g_pre + "ffn_up_exps.weight");
            const WeightTensor* stacked_down = archive.find_tensor(g_pre + "ffn_down_exps.weight");
            const WeightTensor* stacked_gu   = (!stacked_gate && !stacked_up) ? archive.find_tensor(g_pre + "ffn_gate_up_exps.weight") : nullptr;
            deferred_moe_layers.push_back(DeferredMoeLayer{l, stacked_gate, stacked_up, stacked_down, stacked_gu});
        }

        std::vector<float> ls_v;
        load_host_f32({h_pre + "layer_scalar", h_pre + "layer_scalar.weight",
                       g_pre + "layer_scalar", g_pre + "layer_output_scale.weight"}, ls_v);
        if (!ls_v.empty()) lw.layer_scalar = ls_v[0];
        return Status::ok();
    }

    Status load_dense_trunk() {
        // 3. Pass 1: Upload all dense trunk weights, norms, routers & shared experts FIRST so GPU VRAM
        //    is guaranteed for the full trunk before budgeting remaining VRAM for stacked MXFP4 MoE experts!
        if (cfg.embed_norm && plan.embed_device) {
            std::vector<float> ones(cfg.hidden_size, 1.0f);
            if (Status st = arch_upload_f32_vec(*plan.embed_device, ones, model->weightless_emb_norm_buf_); !st) return st;
        }
        model->layers_.resize(cfg.num_layers);

        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            const auto& lp = plan.layers[l];
            auto& lw = model->layers_[l];
            lw.attn_dev = lp.attn_device;
            lw.ffn_dev = lp.ffn_device;
            lw.prefill_npu_dev = lp.prefill_gemm_device;
            lw.npu_prefill_thresh = lp.npu_prefill_thresh;
            lw.co_prefill_dev = lp.co_prefill_device;
            lw.co_prefill_cpu_frac = lp.co_prefill_cpu_frac;
            if (lp.prefill_gemm_device) {
                model->has_npu_prefill_ = true;
            }
            if (lp.co_prefill_device && !model->co_prefill_dev_) {
                model->co_prefill_dev_ = lp.co_prefill_device;
                model->co_prefill_cpu_frac_ = lp.co_prefill_cpu_frac;
            }
            lw.has_ffn = cfg.layer_has_ffn(l);
            lw.is_moe_layer = cfg.layer_is_moe(l);
            lw.layer_ffn_dim = cfg.layer_dense_ffn(l);
            lw.layer_moe_ffn_dim = cfg.layer_moe_ffn(l);

            const std::string g_pre = "blk." + std::to_string(l) + ".";
            const std::string h_pre = (use_lang_model_prefix ? "model.language_model.layers." : "model.layers.") +
                                      std::to_string(l) + ".";

            if (!lp.tp_shards.empty()) {
                if (Status st = load_tp_sharded_layer(l, lp, lw, g_pre, h_pre); !st) return st;
                continue;
            }
            if (Status st = load_layer_ple_and_mhc(l, lw, g_pre, h_pre); !st) return st;
            if (Status st = load_layer_attn(l, lp, lw, g_pre, h_pre); !st) return st;
            if (!lw.has_ffn) continue;
            if (Status st = load_layer_ffn(l, lp, lw, g_pre, h_pre); !st) return st;
        }
        return Status::ok();
    }

    void init_moe_expert_caches(bool& use_unified_gpu_cache, bool& use_full_ram_regime, Device*& cache_dev) {
        uint32_t forced_cache_slots = 0u;
        if (const char* env_slots = std::getenv("SI_GPU_EXP_CACHE_SLOTS")) {
            const long v = std::strtol(env_slots, nullptr, 10);
            if (v > 0) forced_cache_slots = static_cast<uint32_t>(v);
        }
        uint32_t forced_ram_slots = 0u;
        bool disable_ram_cache = false;
        bool has_ram_env = false;
        if (const char* env_rslots = std::getenv("SI_RAM_EXP_CACHE_SLOTS")) {
            has_ram_env = true;
            const long rv = std::strtol(env_rslots, nullptr, 10);
            if (rv == 0) disable_ram_cache = true;
            else if (rv > 0) forced_ram_slots = static_cast<uint32_t>(rv);
        }
        const bool force_nvme_regime = (std::getenv("SI_FORCE_NVME_TIER") != nullptr &&
                                        std::getenv("SI_FORCE_NVME_TIER")[0] == '1') ||
                                       has_ram_env;

        // Group deferred MoE layers by their target GPU device so multi-GPU (e.g. dual 7900 XTX)
        // allocates an independent GpuExpertCache on EVERY GPU using its full free VRAM!
        bool uniform_gpu_moe = !deferred_moe_layers.empty();
        cache_dev = nullptr;
        bool cache_is_gated = false;
        DType cache_gate_dt = DType::MXFP4;
        DType cache_up_dt = DType::MXFP4;
        DType cache_dn_dt = DType::MXFP4;
        uint32_t cache_lat_dim = 0u;
        uint32_t cache_ff_dim = 0u;
        std::size_t cache_gate_exp_bytes = 0u;
        std::size_t cache_up_exp_bytes = 0u;
        std::size_t cache_dn_exp_bytes = 0u;
        uint64_t total_moe_bytes = 0u;
        for (const auto& dm : deferred_moe_layers) {
            const uint32_t l = dm.layer_idx;
            const auto& lp = plan.layers[l];
            const auto& lw = model->layers_[l];
            const bool is_gpu = (lw.ffn_dev && lw.ffn_dev->info().kind != DeviceKind::Cpu);
            const bool has_pair = ((dm.stacked_up || dm.stacked_gate_up) && dm.stacked_down);
            const bool gated = (dm.stacked_gate != nullptr || dm.stacked_gate_up != nullptr);
            const DType g_dt = dm.stacked_gate ? dm.stacked_gate->dtype
                                               : (dm.stacked_gate_up ? dm.stacked_gate_up->dtype
                                                                     : (dm.stacked_up ? dm.stacked_up->dtype : DType::F32));
            const DType u_dt = dm.stacked_up ? dm.stacked_up->dtype : (dm.stacked_gate_up ? dm.stacked_gate_up->dtype : DType::F32);
            bool all_co = is_gpu && has_pair;
            if (all_co) {
                const uint64_t sq = lw.ffn_dev->info().supported_quants;
                if ((sq & dtype_to_quant_bit(u_dt)) == 0 ||
                    (sq & dtype_to_quant_bit(dm.stacked_down->dtype)) == 0 ||
                    (gated && (sq & dtype_to_quant_bit(g_dt)) == 0)) {
                    all_co = false;
                }
            }
            if (all_co) {
                for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                    Device* edev = (e < lp.expert_devices.size() && lp.expert_devices[e]) ? lp.expert_devices[e] : lw.ffn_dev;
                    if (edev != lw.ffn_dev) { all_co = false; break; }
                }
            }
            if (!all_co) { uniform_gpu_moe = false; break; }
            const uint32_t ff = lw.layer_moe_ffn_dim > 0 ? lw.layer_moe_ffn_dim
                                                         : (cfg.moe_intermediate_size > 0 ? cfg.moe_intermediate_size : cfg.intermediate_size);
            const uint32_t exp_in_dim = (cfg.moe_latent_size > 0 && lw.moe_latent_down.buf) ? cfg.moe_latent_size : cfg.hidden_size;
            const std::size_t gate_eb = gated ? (static_cast<std::size_t>(ff) * dtype_nbytes(g_dt, exp_in_dim)) : 0u;
            const std::size_t up_eb   = static_cast<std::size_t>(ff) * dtype_nbytes(u_dt, exp_in_dim);
            const std::size_t dn_eb   = static_cast<std::size_t>(exp_in_dim) * dtype_nbytes(dm.stacked_down->dtype, ff);
            if (!cache_dev) {
                cache_dev = lw.ffn_dev;
                cache_is_gated = gated;
                cache_gate_dt = gated ? g_dt : u_dt;
                cache_up_dt = u_dt;
                cache_dn_dt = dm.stacked_down->dtype;
                cache_lat_dim = exp_in_dim;
                cache_ff_dim = ff;
                cache_gate_exp_bytes = gate_eb;
                cache_up_exp_bytes = up_eb;
                cache_dn_exp_bytes = dn_eb;
            } else if (cache_dev != lw.ffn_dev || cache_is_gated != gated ||
                       cache_gate_dt != (gated ? g_dt : u_dt) ||
                       cache_up_dt != u_dt || cache_dn_dt != dm.stacked_down->dtype ||
                       cache_lat_dim != exp_in_dim || cache_ff_dim != ff) {
                uniform_gpu_moe = false;
                break;
            }
            const uint64_t gu_bytes = dm.stacked_gate_up ? dm.stacked_gate_up->nbytes
                                                         : ((dm.stacked_gate ? dm.stacked_gate->nbytes : 0u) + dm.stacked_up->nbytes);
            total_moe_bytes += gu_bytes + dm.stacked_down->nbytes;
        }

        if (uniform_gpu_moe && cache_dev) {
            const uint64_t free_vram = cache_dev->query_free_mem_bytes();
            // Reserve 1.5 GiB on >= 12 GiB GPUs for very large host-backed MoE models (> 20 GiB, e.g. NemoChonk-95B)
            // so M=2048 prefill chunks + tail chunks + PCIe streaming tiles fit with zero OOM while keeping ~2,950 hot VRAM slots!
            const uint64_t vram_reserve = (cache_dev->info().mem_total_bytes >= 12ULL * 1024ULL * 1024ULL * 1024ULL &&
                                           total_moe_bytes >= 20ULL * 1024ULL * 1024ULL * 1024ULL)
                                              ? (1664ULL * 1024ULL * 1024ULL)
                                              : (cache_dev->info().mem_total_bytes >= 8ULL * 1024ULL * 1024ULL * 1024ULL)
                                                    ? (896ULL * 1024ULL * 1024ULL)
                                                    : (cache_dev->info().mem_total_bytes >= 4ULL * 1024ULL * 1024ULL * 1024ULL)
                                                          ? (256ULL * 1024ULL * 1024ULL)
                                                          : (64ULL * 1024ULL * 1024ULL);
            const uint64_t slot_bytes = cache_gate_exp_bytes + cache_up_exp_bytes + cache_dn_exp_bytes;
            const bool exceeds_vram = (total_moe_bytes + vram_reserve > free_vram);
            if ((exceeds_vram || forced_cache_slots > 0u) && slot_bytes > 0u && free_vram > vram_reserve + slot_bytes) {
                // On coherent UMA APUs (e.g. Radeon 780M sharing physical RAM with CPU), avoid allocating a massive
                // DeviceLocal expert cache on top of full host-resident experts (which would double RAM usage and OOM/swap).
                // Cap the hot DeviceLocal expert cache to 35% of free UMA so hot experts stay in fast GPU pools while
                // cold experts stay zero-copy in unified RAM with ample headroom!
                const uint64_t usable_vram = cache_dev->info().unified_memory
                    ? ((free_vram - vram_reserve) * 35ULL / 100ULL)
                    : (free_vram - vram_reserve);
                const uint64_t max_slots_vram = usable_vram / slot_bytes;
                const uint64_t max_slots_model = static_cast<uint64_t>(deferred_moe_layers.size()) * cfg.num_experts;
                uint64_t cap = std::min(max_slots_vram, max_slots_model);
                if (forced_cache_slots > 0u) cap = std::min<uint64_t>(cap, forced_cache_slots);
                if (cap >= 2u) {
                    StatusOr<BufferPtr> gate_pool_or = BufferPtr{};
                    if (cache_is_gated) {
                        gate_pool_or = cache_dev->allocate(static_cast<std::size_t>(cap) * cache_gate_exp_bytes, MemDomain::DeviceLocal);
                    }
                    auto up_pool_or = cache_dev->allocate(static_cast<std::size_t>(cap) * cache_up_exp_bytes, MemDomain::DeviceLocal);
                    auto dn_pool_or = cache_dev->allocate(static_cast<std::size_t>(cap) * cache_dn_exp_bytes, MemDomain::DeviceLocal);
                    if ((!cache_is_gated || gate_pool_or) && up_pool_or && dn_pool_or) {
                        auto& gc = model->gpu_exp_cache_;
                        gc.dev = cache_dev;
                        if (cache_is_gated) gc.gate_buf = std::move(*gate_pool_or);
                        gc.up_buf = std::move(*up_pool_or);
                        gc.down_buf = std::move(*dn_pool_or);
                        gc.is_gated = cache_is_gated;
                        gc.gate_dtype = cache_gate_dt;
                        gc.up_dtype = cache_up_dt;
                        gc.down_dtype = cache_dn_dt;
                        gc.capacity = static_cast<uint32_t>(cap);
                        gc.used = 0u;
                        gc.clock_hand = 0u;
                        gc.num_layers = cfg.num_layers;
                        gc.num_experts = cfg.num_experts;
                        gc.lat_dim = cache_lat_dim;
                        gc.ff_dim = cache_ff_dim;
                        gc.gate_exp_bytes = cache_gate_exp_bytes;
                        gc.up_exp_bytes = cache_up_exp_bytes;
                        gc.dn_exp_bytes = cache_dn_exp_bytes;
                        gc.slots.resize(gc.capacity);
                        gc.slot_map.assign(static_cast<std::size_t>(cfg.num_layers) * cfg.num_experts, -1);
                        gc.hit_counts.assign(static_cast<std::size_t>(cfg.num_layers) * cfg.num_experts, 0u);
                        gc.worker = std::thread([m = model.get()] { m->gpu_promo_worker_loop(); });
                        use_unified_gpu_cache = true;

                        // Choose Regime 2 (Full-RAM + Hot-VRAM) vs Regime 3 (NVMe + Async RAM & VRAM Caches)!
                        const uint64_t avail_ram = query_host_mem_available_bytes();
                        const uint64_t ram_headroom = host_ram_headroom_bytes(avail_ram);
                        if (!force_nvme_regime && avail_ram >= total_moe_bytes + ram_headroom) {
                            // Regime 2: all MoE experts fit comfortably in Host RAM -> preload 100% into RAM (0 NVMe I/O!).
                            use_full_ram_regime = true;
                        } else if (!disable_ram_cache) {
                            // Regime 3: NVMe backing + async Tier 2 RAM cache for warmer experts!
                            const uint64_t max_slots_ram = (avail_ram > ram_headroom)
                                                               ? (((avail_ram - ram_headroom) / 2ULL) / slot_bytes)
                                                               : 0u;
                            uint64_t rcap = std::min(max_slots_ram, max_slots_model);
                            if (forced_ram_slots > 0u) rcap = std::min<uint64_t>(max_slots_model, forced_ram_slots);
                            if (rcap >= 2u) {
                                auto& rc = model->ram_exp_cache_;
                                rc.is_gated = cache_is_gated;
                                rc.capacity = static_cast<uint32_t>(rcap);
                                rc.used = 0u;
                                rc.clock_hand = 0u;
                                rc.num_layers = cfg.num_layers;
                                rc.num_experts = cfg.num_experts;
                                rc.gate_exp_bytes = cache_gate_exp_bytes;
                                rc.up_exp_bytes = cache_up_exp_bytes;
                                rc.dn_exp_bytes = cache_dn_exp_bytes;
                                rc.slots.resize(rc.capacity);
                                rc.slot_map.assign(static_cast<std::size_t>(cfg.num_layers) * cfg.num_experts, -1);
                                rc.worker = std::thread([m = model.get()] { m->ram_cache_worker_loop(); });
                            }
                        }
                    }
                }
            }
        } else if (!deferred_moe_layers.empty()) {
            // Non-uniform MoE (e.g. Unsloth Dynamic UD quants with per-layer mixed IQ2_XS / IQ2_S / IQ3_XXS):
            // if overflow MoE layers fit comfortably in Host RAM, still preload them into RAM to avoid NVMe thrashing!
            uint64_t all_moe_bytes = 0u;
            for (const auto& dm : deferred_moe_layers) {
                const uint64_t gu_b = dm.stacked_gate_up ? dm.stacked_gate_up->nbytes
                                                         : ((dm.stacked_gate ? dm.stacked_gate->nbytes : 0u) +
                                                            (dm.stacked_up ? dm.stacked_up->nbytes : 0u));
                all_moe_bytes += gu_b + (dm.stacked_down ? dm.stacked_down->nbytes : 0u);
            }
            const uint64_t avail_ram = query_host_mem_available_bytes();
            const uint64_t ram_headroom = host_ram_headroom_bytes(avail_ram);
            if (!force_nvme_regime && all_moe_bytes > 0u && avail_ram >= all_moe_bytes + ram_headroom) {
                use_full_ram_regime = true;
            }
        }
    }

    bool try_pack_nvfp4_split_moe(const DeferredMoeLayer& dm, LayerWeights& lw,
                                  uint32_t ff, uint32_t exp_in_dim) const {
        auto pack_split = [&](const WeightTensor& wt, uint32_t r_cnt, uint32_t c_cnt) -> StatusOr<WeightBuf> {
            const uint32_t E = cfg.num_experts;
            const std::size_t src_nb = static_cast<std::size_t>(c_cnt) >> 6u;
            const std::size_t src_eb = static_cast<std::size_t>(r_cnt) * src_nb;
            const auto* sb = static_cast<const BlockNVFP4*>(wt.data);
            for (uint32_t e = 0u; e < E; ++e) {
                const BlockNVFP4* eb = sb + static_cast<std::size_t>(e) * src_eb;
                const float d0 = eb[0].d;
                for (std::size_t i = 1u; i < src_eb; ++i) {
                    if (eb[i].d != d0) return Status::unimplemented("non-uniform d");
                }
            }
            const std::size_t nib_rb = static_cast<std::size_t>(c_cnt) >> 1u;
            const std::size_t sc_rb  = static_cast<std::size_t>(c_cnt) >> 4u;
            const std::size_t nib_eb = static_cast<std::size_t>(r_cnt) * nib_rb;
            const std::size_t sc_eb  = static_cast<std::size_t>(r_cnt) * sc_rb;
            const std::size_t d_off  = (nib_eb + sc_eb + 15u) & ~static_cast<std::size_t>(15u);
            const std::size_t dst_eb = d_off + 16u;
            std::vector<uint8_t> packed(static_cast<std::size_t>(E) * dst_eb, 0u);
            static ThreadPool nv1_pool;
            nv1_pool.parallel_for(static_cast<std::size_t>(E), [&](std::size_t be, std::size_t ee) {
                for (std::size_t e = be; e < ee; ++e) {
                    const BlockNVFP4* se = sb + e * src_eb;
                    uint8_t* de = packed.data() + e * dst_eb;
                    uint8_t* dn = de;
                    uint8_t* ds = de + nib_eb;
                    const float d0 = se[0].d;
                    std::memcpy(de + d_off, &d0, sizeof(float));
                    for (uint32_t r = 0u; r < r_cnt; ++r) {
                        const BlockNVFP4* sr = se + static_cast<std::size_t>(r) * src_nb;
                        uint8_t* rn = dn + static_cast<std::size_t>(r) * nib_rb;
                        uint8_t* rs = ds + static_cast<std::size_t>(r) * sc_rb;
                        for (std::size_t b = 0u; b < src_nb; ++b) {
                            std::memcpy(rn + (b << 5u), sr[b].qs, 32u);
                            std::memcpy(rs + (b << 2u), sr[b].sc, 4u);
                        }
                    }
                }
            });
            auto bo = lw.ffn_dev->allocate(packed.size(), MemDomain::DeviceLocal);
            if (!bo) return bo.status();
            Status cst = lw.ffn_dev->copy_to_device(**bo, 0, packed.data(), packed.size());
            if (!cst) return cst;
            WeightBuf wb{};
            wb.device = lw.ffn_dev;
            wb.buf = std::move(*bo);
            wb.dtype = DType::NVFP4_SPLIT;
            return wb;
        };
        auto g_or = pack_split(*dm.stacked_gate, ff, exp_in_dim);
        auto u_or = g_or ? pack_split(*dm.stacked_up, ff, exp_in_dim) : StatusOr<WeightBuf>(g_or.status());
        auto d_or = u_or ? pack_split(*dm.stacked_down, exp_in_dim, ff) : StatusOr<WeightBuf>(u_or.status());
        if (!(g_or && u_or && d_or)) return false;
        lw.moe_gate_exps = std::move(*g_or);
        lw.moe_up_exps   = std::move(*u_or);
        lw.moe_down_exps = std::move(*d_or);
        advise_dontneed(dm.stacked_gate->data, dm.stacked_gate->nbytes);
        advise_dontneed(dm.stacked_up->data, dm.stacked_up->nbytes);
        advise_dontneed(dm.stacked_down->data, dm.stacked_down->nbytes);
        return true;
    }

    void prepopulate_and_log_moe_placement(bool use_full_ram_regime) {
        if (model->gpu_exp_cache_.active()) {
            auto& gc = model->gpu_exp_cache_;
            const double vram_gib = static_cast<double>(gc.capacity) *
                                    static_cast<double>(gc.gate_exp_bytes + gc.up_exp_bytes + gc.dn_exp_bytes) /
                                    (1024.0 * 1024.0 * 1024.0);
            const auto& rc = model->ram_exp_cache_;
            if (use_full_ram_regime) {
                // Pre-populate Tier 1 VRAM evenly across all Regime-2 MoE layers at load time via fast pinned DMA!
                // Gives immediate ~20% VRAM hit rate on Chunk 1 of prefill AND eliminates cold-start decode misses.
                if (moe_host_layers > 0u && gc.used == 0u && gc.capacity > 0u && !std::getenv("SI_NO_PREPOP_VRAM_CACHE")) {
                    const uint32_t base_per_layer = gc.capacity / moe_host_layers;
                    const uint32_t rem_slots      = gc.capacity % moe_host_layers;
                    const bool use_bias_sort      = !std::getenv("SI_NO_BIAS_SORT_PREPOP");
                    std::vector<uint32_t> order(cfg.num_experts);
                    uint32_t slot = 0u;
                    uint32_t host_li = 0u;
                    bool sorted_by_bias = false;
                    for (const auto& dm : deferred_moe_layers) {
                        const uint32_t l = dm.layer_idx;
                        const auto& lw = model->layers_[l];
                        if (!lw.host_moe_up_exps.valid() || !lw.host_moe_down_exps.valid()) continue;
                        const uint32_t want = std::min<uint32_t>(
                            cfg.num_experts, base_per_layer + (host_li < rem_slots ? 1u : 0u));
                        ++host_li;
                        const uint32_t cnt = std::min<uint32_t>(want, gc.capacity - slot);
                        if (cnt == 0u) break;
                        for (uint32_t e = 0u; e < cfg.num_experts; ++e) order[e] = e;
                        const bool layer_bias_sorted =
                            use_bias_sort && lw.moe_exp_probs_b_host.size() >= cfg.num_experts;
                        if (layer_bias_sorted) {
                            const float* bp = lw.moe_exp_probs_b_host.data();
                            // Auxiliary-loss-free load balancing assigns negative bias to naturally hot/over-selected
                            // experts and positive bias to under-used experts, so sort ascending (most negative first).
                            std::sort(order.begin(), order.end(), [bp](uint32_t a, uint32_t b) {
                                if (bp[a] != bp[b]) return bp[a] < bp[b];
                                return a < b;
                            });
                            sorted_by_bias = true;
                        }
                        bool ok_all = true;
                        if (!layer_bias_sorted) {
                            ok_all =
                                ((!gc.is_gated || !lw.host_moe_gate_exps.valid()) ||
                                 gc.dev->copy_to_device_bg(*gc.gate_buf, static_cast<std::size_t>(slot) * gc.gate_exp_bytes,
                                                           lw.host_moe_gate_exps.data, static_cast<std::size_t>(cnt) * gc.gate_exp_bytes,
                                                           model->ram_full_pinned_).is_ok()) &&
                                gc.dev->copy_to_device_bg(*gc.up_buf, static_cast<std::size_t>(slot) * gc.up_exp_bytes,
                                                          lw.host_moe_up_exps.data, static_cast<std::size_t>(cnt) * gc.up_exp_bytes,
                                                          model->ram_full_pinned_).is_ok() &&
                                gc.dev->copy_to_device_bg(*gc.down_buf, static_cast<std::size_t>(slot) * gc.dn_exp_bytes,
                                                          lw.host_moe_down_exps.data, static_cast<std::size_t>(cnt) * gc.dn_exp_bytes,
                                                          model->ram_full_pinned_).is_ok();
                        } else {
                            // Pipeline async pinned DMA for all bias-sorted top experts in this layer, sync once at end!
                            for (uint32_t i = 0u; i < cnt && ok_all; ++i) {
                                const uint32_t eid = order[i];
                                const uint32_t s_idx = slot + i;
                                const bool last = (i + 1u == cnt);
                                if (gc.is_gated && lw.host_moe_gate_exps.valid()) {
                                    ok_all = gc.dev->copy_to_device_bg_async(
                                        *gc.gate_buf, static_cast<std::size_t>(s_idx) * gc.gate_exp_bytes,
                                        lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes,
                                        gc.gate_exp_bytes, 0u, model->ram_full_pinned_).is_ok();
                                }
                                if (ok_all) {
                                    ok_all = gc.dev->copy_to_device_bg_async(
                                        *gc.up_buf, static_cast<std::size_t>(s_idx) * gc.up_exp_bytes,
                                        lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                                        gc.up_exp_bytes, 0u, model->ram_full_pinned_).is_ok();
                                }
                                if (ok_all) {
                                    if (last) {
                                        ok_all = gc.dev->copy_to_device_bg(
                                            *gc.down_buf, static_cast<std::size_t>(s_idx) * gc.dn_exp_bytes,
                                            lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes,
                                            gc.dn_exp_bytes, model->ram_full_pinned_).is_ok();
                                    } else {
                                        ok_all = gc.dev->copy_to_device_bg_async(
                                            *gc.down_buf, static_cast<std::size_t>(s_idx) * gc.dn_exp_bytes,
                                            lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes,
                                            gc.dn_exp_bytes, 0u, model->ram_full_pinned_).is_ok();
                                    }
                                }
                            }
                        }
                        if (!ok_all) break;
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            const uint32_t eid = order[i];
                            const uint32_t s_idx = slot + i;
                            gc.slots[s_idx] = {l, eid, 0u, true, 0u};
                            gc.slot_map[static_cast<std::size_t>(l) * gc.num_experts + eid] = static_cast<int32_t>(s_idx);
                        }
                        slot += cnt;
                    }
                    gc.used = slot;
                    if (sorted_by_bias) {
                        SI_LOG_INFO("Pre-warmed %u/%u VRAM expert slots sorted by descending router bias", gc.used, gc.capacity);
                    }
                }
                SI_LOG_INFO("Memory Regime 2 (Full-RAM + Hot-VRAM): Tier1 VRAM=%u/%u pre-warmed slots (%.2f GiB), "
                            "Full RAM=%.2f GiB preloaded across %u MoE layers (0 NVMe I/O)",
                            gc.used, gc.capacity, vram_gib,
                            static_cast<double>(moe_host_bytes) / (1024.0 * 1024.0 * 1024.0),
                            moe_host_layers);
            } else {
                const double slot_gib = static_cast<double>(gc.gate_exp_bytes + gc.up_exp_bytes + gc.dn_exp_bytes) /
                                        (1024.0 * 1024.0 * 1024.0);
                const double vram_gib_r3 = static_cast<double>(gc.capacity) * slot_gib;
                const double ram_gib = static_cast<double>(rc.capacity) * slot_gib;
                SI_LOG_INFO("Memory Regime 3 (VRAM -> RAM -> NVMe): Tier1 VRAM=%u slots (%.2f GiB), "
                            "Tier2 RAM=%u slots (%.2f GiB async), Tier3 NVMe=%.2f GiB mmap (%u MoE layers)",
                            gc.capacity, vram_gib_r3, rc.capacity, ram_gib,
                            static_cast<double>(moe_host_bytes) / (1024.0 * 1024.0 * 1024.0),
                            moe_host_layers);
            }
        } else if (moe_host_layers > 0u) {
            SI_LOG_INFO("Heterogeneous MoE placement: %u/%zu layers on GPU (%.2f GiB VRAM), %u/%zu host-backed (%.2f GiB)",
                        moe_gpu_layers, deferred_moe_layers.size(),
                        static_cast<double>(moe_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
                        moe_host_layers, deferred_moe_layers.size(),
                        static_cast<double>(moe_host_bytes) / (1024.0 * 1024.0 * 1024.0));
        } else if (moe_gpu_layers > 0u && plan.embed_device && plan.embed_device->info().kind != DeviceKind::Cpu) {
            SI_LOG_INFO("Memory Regime 1 (All-in-VRAM): 100%% of %u MoE layers resident in VRAM (%.2f GiB)",
                        moe_gpu_layers, static_cast<double>(moe_gpu_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    Status load_moe_experts_3regime() {
        // 3b. Pass 2: Universal 3-Regime MoE Placement (ALL models & dtypes, gated & non-gated!):
        //     Regime 1 (All-in-VRAM):      all MoE layers fit in VRAM -> 100% resident in VRAM (0 host I/O)
        //     Regime 2 (Full-RAM+VRAM):    exceeds VRAM, fits in RAM  -> 100% preloaded in RAM + hot VRAM cache (0 NVMe I/O)
        //     Regime 3 (VRAM->RAM->NVMe):  exceeds VRAM & RAM         -> immutable NVMe mmap + async RAM cache + hot VRAM cache
        bool use_unified_gpu_cache = false;
        bool use_full_ram_regime = false;
        Device* cache_dev = nullptr;
        init_moe_expert_caches(use_unified_gpu_cache, use_full_ram_regime, cache_dev);

        model->ram_full_pinned_ = (use_full_ram_regime && cache_dev && cache_dev->info().kind != DeviceKind::Cpu);

        for (const auto& dm : deferred_moe_layers) {
            const uint32_t l = dm.layer_idx;
            const auto& lp = plan.layers[l];
            auto& lw = model->layers_[l];
            const std::string g_pre = "blk." + std::to_string(l) + ".";
            const std::string h_pre = "model.layers." + std::to_string(l) + ".";
            const uint32_t ff = lw.layer_moe_ffn_dim > 0 ? lw.layer_moe_ffn_dim
                                                         : (cfg.moe_intermediate_size > 0 ? cfg.moe_intermediate_size : cfg.intermediate_size);
            const uint32_t exp_in_dim = (cfg.moe_latent_size > 0 && lw.moe_latent_down.buf) ? cfg.moe_latent_size : cfg.hidden_size;

            const bool fused_gu_stacked = (dm.stacked_gate_up != nullptr && dm.stacked_down != nullptr);
            const bool non_gated_stacked = (!dm.stacked_gate && !dm.stacked_gate_up && dm.stacked_up && dm.stacked_down);
            bool all_on_ffn_dev = ((dm.stacked_gate && dm.stacked_up && dm.stacked_down) || fused_gu_stacked || non_gated_stacked);
            if (all_on_ffn_dev) {
                for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                    Device* edev = (e < lp.expert_devices.size() && lp.expert_devices[e]) ? lp.expert_devices[e] : lw.ffn_dev;
                    if (edev != lw.ffn_dev) { all_on_ffn_dev = false; break; }
                }
            }

            auto split_fused_gu_to_ram = [&](const WeightTensor& gu_wt, const uint8_t*& out_g, const uint8_t*& out_u, bool pin_reg) {
                const std::size_t rb = dtype_nbytes(gu_wt.dtype, exp_in_dim);
                const std::size_t half_eb = static_cast<std::size_t>(ff) * rb;
                const std::size_t total_half = static_cast<std::size_t>(cfg.num_experts) * half_eb;
                auto gb = std::make_unique_for_overwrite<uint8_t[]>(total_half);
                auto ub = std::make_unique_for_overwrite<uint8_t[]>(total_half);
                split_fused_gate_up(static_cast<const uint8_t*>(gu_wt.data), cfg.num_experts, half_eb, gb.get(), ub.get());
                if (pin_reg && cache_dev && cache_dev->info().kind != DeviceKind::Cpu) {
                    if (!try_pin_host_mem(cache_dev, gb.get(), total_half)) model->ram_full_pinned_ = false;
                    if (!try_pin_host_mem(cache_dev, ub.get(), total_half)) model->ram_full_pinned_ = false;
                }
                out_g = gb.get();
                out_u = ub.get();
                model->ram_full_bufs_.push_back(std::move(gb));
                model->ram_full_bufs_.push_back(std::move(ub));
            };

            if (all_on_ffn_dev) {
                const uint64_t needed_bytes = (fused_gu_stacked ? dm.stacked_gate_up->nbytes
                                                                : ((dm.stacked_gate ? dm.stacked_gate->nbytes : 0u) + dm.stacked_up->nbytes)) +
                                              dm.stacked_down->nbytes;
                const bool is_gpu = (lw.ffn_dev->info().kind != DeviceKind::Cpu);
                const uint64_t vram_reserve = 256ULL * 1024ULL * 1024ULL;
                const uint64_t free_vram = is_gpu ? lw.ffn_dev->query_free_mem_bytes() : 0u;
                const bool can_host_backed = ((dm.stacked_up || fused_gu_stacked) && dm.stacked_down);

                if (is_gpu && can_host_backed && (use_unified_gpu_cache || free_vram < needed_bytes + vram_reserve)) {
                    const uint8_t* p_gt = nullptr;
                    const uint8_t* p_up = nullptr;
                    const uint8_t* p_dn = nullptr;
                    bool ram_res = false;
                    if (use_full_ram_regime || fused_gu_stacked) {
                        auto retain_or_preload = [&](const WeightTensor& wt) -> const uint8_t* {
                            if (const uint8_t* owned = retain_owned_ram_ptr(wt)) {
                                if (cache_dev && cache_dev->info().kind != DeviceKind::Cpu) {
                                    if (!try_pin_host_mem(cache_dev, const_cast<uint8_t*>(owned), wt.nbytes)) {
                                        model->ram_full_pinned_ = false;
                                    }
                                }
                                return owned;
                            }
                            return preload_tensor_to_ram(wt, cache_dev);
                        };
                        if (fused_gu_stacked) {
                            split_fused_gu_to_ram(*dm.stacked_gate_up, p_gt, p_up, use_full_ram_regime);
                        } else {
                            if (dm.stacked_gate) p_gt = retain_or_preload(*dm.stacked_gate);
                            p_up = retain_or_preload(*dm.stacked_up);
                        }
                        p_dn = use_full_ram_regime ? retain_or_preload(*dm.stacked_down) : retain_mmap_ptr(*dm.stacked_down);
                        ram_res = (use_full_ram_regime && p_up && p_dn && ((!dm.stacked_gate && !fused_gu_stacked) || p_gt));
                    }
                    if (!ram_res && !fused_gu_stacked) {
                        if (dm.stacked_gate) p_gt = retain_mmap_ptr(*dm.stacked_gate);
                        p_up = retain_mmap_ptr(*dm.stacked_up);
                        p_dn = retain_mmap_ptr(*dm.stacked_down);
                    }
                    if (p_up && p_dn && ((!dm.stacked_gate && !fused_gu_stacked) || p_gt)) {
                        const DType g_dt = fused_gu_stacked ? dm.stacked_gate_up->dtype : (dm.stacked_gate ? dm.stacked_gate->dtype : DType::F32);
                        const DType u_dt = fused_gu_stacked ? dm.stacked_gate_up->dtype : dm.stacked_up->dtype;
                        if (dm.stacked_gate || fused_gu_stacked) {
                            const std::size_t gt_rb = dtype_nbytes(g_dt, exp_in_dim);
                            lw.host_moe_gate_exps = HostStackedExps{p_gt, g_dt, gt_rb, static_cast<std::size_t>(ff) * gt_rb, ram_res};
                        }
                        const std::size_t up_rb = dtype_nbytes(u_dt, exp_in_dim);
                        const std::size_t dn_rb = dtype_nbytes(dm.stacked_down->dtype, ff);
                        lw.host_moe_up_exps = HostStackedExps{p_up, u_dt, up_rb, static_cast<std::size_t>(ff) * up_rb, ram_res};
                        lw.host_moe_down_exps = HostStackedExps{p_dn, dm.stacked_down->dtype, dn_rb, static_cast<std::size_t>(exp_in_dim) * dn_rb, ram_res};
                        ++moe_host_layers;
                        moe_host_bytes += needed_bytes;
                        continue;
                    }
                }

                const bool pack_nvfp4_split_moe =
                    is_gpu && lw.ffn_dev && (lw.ffn_dev->info().backend_name == "hip") &&
                    dm.stacked_gate && dm.stacked_up && dm.stacked_down &&
                    dm.stacked_gate->dtype == DType::NVFP4 && dm.stacked_up->dtype == DType::NVFP4 &&
                    dm.stacked_down->dtype == DType::NVFP4 &&
                    ((lw.ffn_dev->info().supported_quants & QuantBit::NVFP4_SPLIT) != 0) &&
                    (exp_in_dim & 63u) == 0u && (ff & 63u) == 0u;
                const bool split_moe_done = pack_nvfp4_split_moe && try_pack_nvfp4_split_moe(dm, lw, ff, exp_in_dim);
                if (!split_moe_done) {
                    if (fused_gu_stacked) {
                        const DType gu_dt = dm.stacked_gate_up->dtype;
                        const std::size_t rb = dtype_nbytes(gu_dt, exp_in_dim);
                        const std::size_t half_eb = static_cast<std::size_t>(ff) * rb;
                        const std::size_t total_half = static_cast<std::size_t>(cfg.num_experts) * half_eb;
                        std::vector<uint8_t> g_tmp(total_half), u_tmp(total_half);
                        split_fused_gate_up(static_cast<const uint8_t*>(dm.stacked_gate_up->data),
                                            cfg.num_experts, half_eb, g_tmp.data(), u_tmp.data());
                        WeightTensor gwt{g_pre + "ffn_gate_exps.weight", gu_dt,
                                         {static_cast<int64_t>(cfg.num_experts), static_cast<int64_t>(ff), static_cast<int64_t>(exp_in_dim)},
                                         g_tmp.data(), g_tmp.size(), dm.stacked_gate_up->tensor_scale};
                        WeightTensor uwt{g_pre + "ffn_up_exps.weight", gu_dt,
                                         {static_cast<int64_t>(cfg.num_experts), static_cast<int64_t>(ff), static_cast<int64_t>(exp_in_dim)},
                                         u_tmp.data(), u_tmp.size(), dm.stacked_gate_up->tensor_scale};
                        auto ug = upload_tensor(*lw.ffn_dev, gwt, false); if (!ug) return ug.status();
                        auto uu = upload_tensor(*lw.ffn_dev, uwt, false); if (!uu) return uu.status();
                        lw.moe_gate_exps = std::move(*ug);
                        lw.moe_up_exps   = std::move(*uu);
                        if (is_gpu) advise_dontneed(dm.stacked_gate_up->data, dm.stacked_gate_up->nbytes);
                    } else {
                        if (dm.stacked_gate) {
                            auto ug = upload_tensor(*lw.ffn_dev, *dm.stacked_gate, false); if (!ug) return ug.status();
                            lw.moe_gate_exps = std::move(*ug);
                            if (is_gpu) advise_dontneed(dm.stacked_gate->data, dm.stacked_gate->nbytes);
                        }
                        auto uu = upload_tensor(*lw.ffn_dev, *dm.stacked_up, false); if (!uu) return uu.status();
                        lw.moe_up_exps = std::move(*uu);
                        if (is_gpu) advise_dontneed(dm.stacked_up->data, dm.stacked_up->nbytes);
                    }
                    auto ud = upload_tensor(*lw.ffn_dev, *dm.stacked_down, false); if (!ud) return ud.status();
                    lw.moe_down_exps = std::move(*ud);
                }
                if (is_gpu) {
                    advise_dontneed(dm.stacked_down->data, dm.stacked_down->nbytes);
                }
                ++moe_gpu_layers;
                moe_gpu_bytes += needed_bytes;
            } else {
                lw.experts.resize(cfg.num_experts);
                for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                    Device* edev = (e < lp.expert_devices.size() && lp.expert_devices[e]) ? lp.expert_devices[e] : lw.ffn_dev;
                    auto& ew = lw.experts[e];
                    ew.device = edev;

                    if (dm.stacked_up && dm.stacked_down) {
                        const std::size_t up_exp_bytes   = static_cast<std::size_t>(ff) * dtype_nbytes(dm.stacked_up->dtype, exp_in_dim);
                        const std::size_t down_exp_bytes = static_cast<std::size_t>(exp_in_dim) * dtype_nbytes(dm.stacked_down->dtype, ff);
                        if (dm.stacked_gate) {
                            const std::size_t gate_exp_bytes = static_cast<std::size_t>(ff) * dtype_nbytes(dm.stacked_gate->dtype, exp_in_dim);
                            auto g_or = upload_raw_slice(*edev, dm.stacked_gate->dtype,
                                static_cast<const uint8_t*>(dm.stacked_gate->data) + e * gate_exp_bytes, ff, exp_in_dim, false);
                            if (!g_or) return g_or.status();
                            ew.gate = std::move(*g_or);
                        }
                        auto u_or = upload_raw_slice(*edev, dm.stacked_up->dtype,
                            static_cast<const uint8_t*>(dm.stacked_up->data) + e * up_exp_bytes, ff, exp_in_dim, false);
                        if (!u_or) return u_or.status();
                        auto d_or = upload_raw_slice(*edev, dm.stacked_down->dtype,
                            static_cast<const uint8_t*>(dm.stacked_down->data) + e * down_exp_bytes, exp_in_dim, ff, false);
                        if (!d_or) return d_or.status();
                        ew.up   = std::move(*u_or);
                        ew.down = std::move(*d_or);
                    } else {
                        const std::string es = std::to_string(e);
                        auto load_exp = [&](std::initializer_list<std::string> names, WeightBuf& dst) -> Status {
                            const WeightTensor* wt = find_any(archive, names);
                            if (!wt) return Status::not_found("Missing MoE expert tensor for layer " + std::to_string(l));
                            auto up = upload_tensor(*edev, *wt, false);
                            if (!up) return up.status();
                            dst = std::move(*up);
                            return Status::ok();
                        };
                        Status st = Status::ok();
                        if (find_any(archive, {g_pre + "ffn_gate." + es + ".weight", h_pre + "mlp.experts." + es + ".gate_proj.weight"})) {
                            if (!(st = load_exp({g_pre + "ffn_gate." + es + ".weight", h_pre + "mlp.experts." + es + ".gate_proj.weight"}, ew.gate))) return st;
                        }
                        if (!(st = load_exp({g_pre + "ffn_up." + es + ".weight", h_pre + "mlp.experts." + es + ".up_proj.weight"}, ew.up))) return st;
                        if (!(st = load_exp({g_pre + "ffn_down." + es + ".weight", h_pre + "mlp.experts." + es + ".down_proj.weight"}, ew.down))) return st;
                    }
                }
            }
        }
        prepopulate_and_log_moe_placement(use_full_ram_regime);
        return Status::ok();
    }

    void finalize_runtime_flags_and_streaming() {
        if (cfg.attn_res_block_size > 0u) {
            load_host_f32({"model.output_attn_res.proj.weight", "output_attn_res_query.weight", "output_attn_res_q.weight"}, model->output_attn_res_q_);
            load_host_f32({"model.output_attn_res.norm.weight", "output_attn_res_norm.weight"}, model->output_attn_res_norm_);
        }
        if (cfg.indexer_head_dim > 0u) {
            const uint32_t n_apps = cfg.num_layer_apps();
            model->dsa_app_k_caches_.resize(n_apps);
            for (uint32_t app = 0u; app < n_apps; ++app) {
                const uint32_t pl = cfg.app_to_phys_layer(app);
                if (pl < model->layers_.size() && model->layers_[pl].dsa_idx.active) {
                    model->dsa_app_k_caches_[app].assign(static_cast<std::size_t>(max_seq_len) * cfg.indexer_head_dim, 0.0f);
                }
            }
        }

        // Determine whether single-GPU M==1 decode CUDA Graph capture is eligible.
        model->ple_layer_count_ = 0u;
        bool single_ok = (plan.embed_device != nullptr && plan.embed_device == plan.lm_head_device &&
                          plan.embed_device->supports_decode_graph() && moe_host_layers == 0u &&
                          !cfg.is_mla() && !cfg.is_mhc() && !cfg.has_loop() && cfg.attn_res_block_size == 0u &&
                          cfg.effective_ffn_act() != ModelConfig::FfnActKind::SwiGLUOAI &&
                          cfg.effective_moe_gating() != ModelConfig::MoEGatingFunc::SqrtSoftplus &&
                          !(cfg.moe_n_group > 1u && cfg.moe_topk_group > 0u) &&
                          !cfg.attn_temperature_tuning && cfg.attention_chunk_size == 0u &&
                          !cfg.is_encoder_only && !cfg.use_bidirectional_attn && !cfg.use_layernorm &&
                          !cfg.post_layernorm);
        for (const auto& lw : model->layers_) {
            if (lw.ple.active) ++model->ple_layer_count_;
            if (lw.attn_dev != plan.embed_device || lw.ffn_dev != plan.embed_device ||
                !lw.tp_shards.empty() || lw.host_moe_up_exps.valid() || !lw.experts.empty() ||
                lw.gdn_is_kda || lw.msa_idx.active || lw.dsa_idx.active) {
                single_ok = false;
            }
        }
        if (model->ple_layer_count_ > 1u) single_ok = false;

        // Precompute next host-mmap MoE layer index for speculative NVMe lookahead prefetching.
        model->next_moe_layer_.assign(cfg.num_layers, -1);
        model->layer_nvme_prefetch_.assign(cfg.num_layers, {-1, -1, -1, -1});
        int32_t last_host_moe = -1;
        for (int32_t l = static_cast<int32_t>(cfg.num_layers) - 1; l >= 0; --l) {
            model->next_moe_layer_[static_cast<std::size_t>(l)] = last_host_moe;
            if (model->layers_[static_cast<std::size_t>(l)].host_moe_up_exps.valid()) {
                last_host_moe = l;
            }
        }

        static const bool prof_decode_env = []() {
            const char* v = std::getenv("SI_PROFILE_DECODE");
            return v && v[0] == '1';
        }();
        if (prof_decode_env) single_ok = false;
        model->single_gpu_graph_eligible_ = single_ok;
        if (const char* pm = std::getenv("SI_PROFILE_MOE"); pm && pm[0] == '1') {
            model->profile_moe_ = true;
        }

        // Detect discrete GPU accelerator for PCIe-overlapped prefill streaming of CPU-offloaded dense layers (e.g. Gemma 4 31B).
        {
            bool has_cpu_dense = false;
            Device* discrete_gpu = nullptr;
            auto is_discrete_cuda = [](const Device* d) -> bool {
                return d != nullptr && !d->info().unified_memory && d->info().id.rfind("cuda:", 0) == 0;
            };
            if (is_discrete_cuda(plan.embed_device)) {
                discrete_gpu = plan.embed_device;
            }
            for (const auto& ly : model->layers_) {
                if (!ly.is_moe_layer &&
                    ((ly.attn_dev && ly.attn_dev->info().kind == DeviceKind::Cpu) ||
                     (ly.ffn_dev && ly.ffn_dev->info().kind == DeviceKind::Cpu))) {
                    has_cpu_dense = true;
                }
                if (!discrete_gpu) {
                    if (is_discrete_cuda(ly.attn_dev)) discrete_gpu = ly.attn_dev;
                    else if (is_discrete_cuda(ly.ffn_dev)) discrete_gpu = ly.ffn_dev;
                }
            }
            if (has_cpu_dense && discrete_gpu) {
                model->dense_prefill_gpu_ = discrete_gpu;
                SI_LOG_INFO("Enabled pinned-RAM PCIe -> %s prefill streaming for CPU-offloaded dense layers (M >= %u)",
                            discrete_gpu->info().id.c_str(), dense_gpu_stream_min_m());
            }
        }

        // Set up GPU async double-buffered DeviceLocal FFN streaming (M>=16 prefill) for CPU-overflow dense layers
        // (e.g. Gemma 4 31B NVFP4 split across hip:0 + cpu:0 on a 15.3 GiB UMA APU: 6,132 vs 1,148 GFLOP/s = 5.3x faster prefill,
        // while keeping M<16 decode directly on cpu:0 AVX-512 with zero copy overhead!).
        if (!model->ffn_stream_dev_) {
            Device* stream_gpu = nullptr;
            auto is_hip_gpu = [](Device* d) {
                return d && d->info().id.rfind("hip:", 0) == 0;
            };
            if (is_hip_gpu(plan.embed_device)) stream_gpu = plan.embed_device;
            if (!stream_gpu) {
                for (const auto& lw : model->layers_) {
                    if (is_hip_gpu(lw.ffn_dev)) { stream_gpu = lw.ffn_dev; break; }
                    if (is_hip_gpu(lw.attn_dev)) { stream_gpu = lw.attn_dev; break; }
                }
            }
            if (stream_gpu) {
                auto dt_ok = [&](DType dt) {
                    if (dt == DType::F32 || dt == DType::F16 || dt == DType::BF16) return true;
                    return (stream_gpu->info().supported_quants & dtype_to_quant_bit(dt)) != 0u;
                };
                std::vector<uint32_t> cpu_ffn_layers;
                std::size_t max_w_bytes = 0u;
                for (uint32_t l = 0u; l < model->layers_.size(); ++l) {
                    const auto& lw = model->layers_[l];
                    if (lw.is_moe_layer || !lw.has_ffn || !lw.ffn_dev || lw.ffn_dev->info().kind != DeviceKind::Cpu) continue;
                    if (!lw.ffn_gate.buf || !lw.ffn_up.buf || !lw.ffn_down.buf) continue;
                    if (!lw.ffn_gate.buf->host_ptr() || !lw.ffn_up.buf->host_ptr() || !lw.ffn_down.buf->host_ptr()) continue;
                    if (!dt_ok(lw.ffn_gate.dtype) || !dt_ok(lw.ffn_up.dtype) || !dt_ok(lw.ffn_down.dtype)) continue;
                    cpu_ffn_layers.push_back(l);
                    max_w_bytes = std::max({max_w_bytes, lw.ffn_gate.buf->size_bytes(),
                                            lw.ffn_up.buf->size_bytes(), lw.ffn_down.buf->size_bytes()});
                }
                if (!cpu_ffn_layers.empty() && max_w_bytes > 0u) {
                    const std::size_t free_vram = stream_gpu->query_free_mem_bytes();
                    const std::size_t need_stage = 2ull * max_w_bytes + (256ull << 20);
                    if (free_vram == 0u || free_vram >= need_stage) {
                        auto s0 = stream_gpu->allocate(max_w_bytes, MemDomain::DeviceLocal);
                        auto s1 = stream_gpu->allocate(max_w_bytes, MemDomain::DeviceLocal);
                        if (s0 && s1) {
                            model->ffn_stream_stage_[0] = std::move(*s0);
                            model->ffn_stream_stage_[1] = std::move(*s1);
                            model->ffn_stream_dev_ = stream_gpu;
                            for (uint32_t l : cpu_ffn_layers) {
                                auto& lw = model->layers_[l];
                                bool pin_ok = true;
                                pin_ok &= try_pin_host_mem(stream_gpu, lw.ffn_gate.buf->host_ptr(), lw.ffn_gate.buf->size_bytes());
                                pin_ok &= try_pin_host_mem(stream_gpu, lw.ffn_up.buf->host_ptr(), lw.ffn_up.buf->size_bytes());
                                pin_ok &= try_pin_host_mem(stream_gpu, lw.ffn_down.buf->host_ptr(), lw.ffn_down.buf->size_bytes());
                                lw.cpu_stream_ffn_pinned = pin_ok;
                                lw.cpu_stream_ffn_ready = true;
                            }
                            SI_LOG_INFO("CPU-overflow GPU-streamed FFN prefill: %zu dense layers pinned for %s async streaming (2x %.1f MiB staging, M>=16)",
                                        cpu_ffn_layers.size(),
                                        stream_gpu->info().id.c_str(),
                                        static_cast<double>(max_w_bytes) / (1024.0 * 1024.0));
                        }
                    }
                }
            }
        }
    }

    void load_optional_mtp_and_multimodal() {
        // Load native Qwen4 blk.40 MTP speculative decoding head if present in the archive!
        if (plan.lm_head_device && plan.embed_device == plan.lm_head_device && moe_host_layers == 0u) {
            Status mtp_st = model->load_qwen4_mtp(archive, *plan.lm_head_device, max_seq_len, kv_dtype);
            if (!mtp_st) {
                SI_LOG_WARN("Qwen4 MTP load skipped: %s", mtp_st.message().c_str());
            }
        }

        // Auto-load embedded multimodal vision tower when present (with automatic VRAM headroom check
        // so full-VRAM GPU models cleanly defer to CPU attachment without risking OOM).
        if (VisionEncoder::archive_has_vision_tower(archive)) {
            std::size_t vis_bytes = 0u;
            for (const auto& [tn, wt] : archive.tensors) {
                if (is_vision_tensor_name(tn)) vis_bytes += wt.nbytes;
            }
            Device* vdev = plan.embed_device;
            if (vdev && vdev->info().kind != DeviceKind::Cpu) {
                const std::size_t free_b = vdev->query_free_mem_bytes();
                const std::size_t need_b = vis_bytes + (512ull << 20);
                if (free_b > 0u && free_b < need_b) {
                    Device* cpu_fb = nullptr;
                    for (Device* d : plan.active_devices) {
                        if (d && d->info().kind == DeviceKind::Cpu) { cpu_fb = d; break; }
                    }
                    vdev = cpu_fb; // May be nullptr if plan is GPU-only; caller (main.cpp) can attach on cpu:0
                }
            }
            if (vdev) {
                auto venc_or = VisionEncoder::load_embedded(archive, *vdev);
                if (venc_or) {
                    model->vision_encoder_ = std::move(*venc_or);
                } else {
                    SI_LOG_WARN("Embedded VisionEncoder load skipped on %s: %s",
                                vdev->info().id.c_str(), venc_or.status().message().c_str());
                }
            }
        }
        if (AudioEncoder::archive_has_audio_tower(archive)) {
            std::size_t aud_bytes = 0u;
            for (const auto& [tn, wt] : archive.tensors) {
                if (is_audio_tensor_name(tn)) aud_bytes += wt.nbytes;
            }
            Device* adev = plan.embed_device;
            if (adev && adev->info().kind != DeviceKind::Cpu) {
                const std::size_t free_b = adev->query_free_mem_bytes();
                if (free_b > 0u && free_b < aud_bytes + (256ull << 20)) {
                    adev = nullptr;
                }
            }
            if (adev) {
                auto aenc_or = AudioEncoder::load_embedded(archive, *adev);
                if (aenc_or) {
                    model->audio_encoder_ = std::move(*aenc_or);
                } else {
                    SI_LOG_WARN("Embedded AudioEncoder load skipped on %s: %s",
                                adev->info().id.c_str(), aenc_or.status().message().c_str());
                }
            }
        }
    }

    StatusOr<std::unique_ptr<TransformerModel>> run() {
        if (Status st = init_model_and_kv(); !st) return st;
        if (Status st = load_token_and_ple_embeddings(); !st) return st;

        // Dual-GPU P2P TP=2 for MoE / Qwen4 / NemoChonk / Muse-Glimmer models (handled cleanly in transformer_tp2.cpp)
        if (plan.parallel_mode == "hetero_tp" && !plan.layers.empty() &&
            plan.layers[0].tp_shards.size() == 2 &&
            (cfg.is_moe() || cfg.is_hc() || !cfg.layer_is_gdn.empty() || cfg.arch == "museglimmer" || cfg.arch == "gemma4")) {
            model->tp_full_active_ = true;
            if (const char* pm = std::getenv("SI_PROFILE_MOE"); pm && pm[0] == '1') {
                model->profile_moe_ = true;
            }
            if (Status tp_st = model->load_tp2_model(archive); !tp_st) return tp_st;
            return std::move(model);
        }

        if (Status st = load_output_and_encoder_heads(); !st) return st;

        if (cfg.is_inkling2()) {
            if (Status ik_st = model->load_inkling2_model(archive); !ik_st) return ik_st;
            model->single_gpu_graph_eligible_ = false;
            return std::move(model);
        }
        if (cfg.is_hy4_flash()) {
            model->ram_shared_bufs_.insert(model->ram_shared_bufs_.end(),
                                           archive.owned_buffers.begin(), archive.owned_buffers.end());
            if (Status hy_st = model->load_hy4_flash_model(archive); !hy_st) return hy_st;
            model->single_gpu_graph_eligible_ = false;
            return std::move(model);
        }

        if (Status st = load_dense_trunk(); !st) return st;
        if (defer_auto_kv_init) {
            const auto sel = select_auto_kv_plan_for_budget(kv_max_cached, /*post_weights=*/true);
            if (Status st = apply_qs_and_init_kv(kv_max_cached, sel.representative, sel.layer_dtypes, sel.min_dtypes, sel.avail_kv_budget, sel.wo_rms, sel.layer_scores); !st) return st;
        }
        if (Status st = load_moe_experts_3regime(); !st) return st;
        finalize_runtime_flags_and_streaming();
        load_optional_mtp_and_multimodal();
        return std::move(model);
    }
};

StatusOr<std::unique_ptr<TransformerModel>> TransformerModel::load(
    const ModelArchive& archive,
    const PlacementPlan& plan,
    uint32_t max_seq_len,
    KVDType kv_dtype,
    QsPolicy qs_policy) {
    const ModelConfig& cfg = archive.config;
    if (cfg.num_layers == 0 || cfg.hidden_size == 0 || cfg.num_heads == 0 || cfg.vocab_size == 0) {
        return Status::invalid_argument("Incomplete ModelConfig in ModelArchive");
    }
    if (plan.layers.size() != cfg.num_layers || !plan.embed_device || !plan.lm_head_device) {
        return Status::invalid_argument("PlacementPlan does not match ModelConfig");
    }
    ModelLoader loader{archive, plan, cfg, max_seq_len, kv_dtype, qs_policy};
    return loader.run();
}

} // namespace si
