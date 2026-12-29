#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "comm/transfer.h"
#include "core/log.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {


uint64_t tp2_query_host_avail_bytes() noexcept {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    uint64_t val_kb = 0;
    while (f >> key >> val_kb >> unit) {
        if (key == "MemAvailable:") return val_kb * 1024ULL;
    }
    return 0;
}

const WeightTensor* tp2_find_any(const ModelArchive& archive, std::initializer_list<std::string> names) {
    return arch_find_tensor(archive, names);
}

enum class Tp2UploadMode : uint8_t {
    KeepNative = 0,
    ForceF32 = 1,
    QuantizeBf16ToQ8_0 = 2,
};

StatusOr<WeightBuf> tp2_upload_raw_mode(Device& dev, DType dt, const void* raw_data,
                                        uint64_t rows, uint64_t cols, Tp2UploadMode mode,
                                        uint64_t* saved_bytes = nullptr) {
    if (mode == Tp2UploadMode::QuantizeBf16ToQ8_0 && dt == DType::BF16 &&
        rows > 0 && cols >= 32u && (cols & 31u) == 0u &&
        (dev.info().supported_quants & QuantBit::Q8_0) != 0) {
        const std::size_t dst_rb = dtype_nbytes(DType::Q8_0, static_cast<std::size_t>(cols));
        const std::size_t dst_bytes = static_cast<std::size_t>(rows) * dst_rb;
        const std::size_t src_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
        std::vector<uint8_t> q8(dst_bytes);
        const auto* src16 = static_cast<const uint16_t*>(raw_data);
        if (rows >= 256u) {
            static ThreadPool q8_pool;
            q8_pool.parallel_for(static_cast<std::size_t>(rows), [&](std::size_t rb_i, std::size_t re_i) {
                for (std::size_t r = rb_i; r < re_i; ++r) {
                    quantize_bf16_row_to_q8_0(src16 + r * static_cast<std::size_t>(cols),
                                              q8.data() + r * dst_rb,
                                              static_cast<uint32_t>(cols));
                }
            });
        } else {
            for (uint64_t r = 0; r < rows; ++r) {
                quantize_bf16_row_to_q8_0(src16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols),
                                          q8.data() + static_cast<std::size_t>(r) * dst_rb,
                                          static_cast<uint32_t>(cols));
            }
        }
        auto buf_or = dev.allocate(dst_bytes, MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, q8.data(), dst_bytes);
        if (!st) return st;
        if (saved_bytes && src_bytes > dst_bytes) *saved_bytes += (src_bytes - dst_bytes);
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::Q8_0, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
    }

    const bool force_f32 = (mode == Tp2UploadMode::ForceF32);
    if (!force_f32 && dt == DType::NVFP4 && rows > 0 && cols >= 64u && (cols & 63u) == 0u &&
        (dev.info().supported_quants & QuantBit::NVFP4_SPLIT) != 0) {
        const std::size_t nb = static_cast<std::size_t>(cols) >> 6u;
        const std::size_t total_blks = static_cast<std::size_t>(rows) * nb;
        const auto* src_blk = static_cast<const BlockNVFP4*>(raw_data);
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
            const std::size_t src_bytes = total_blks * sizeof(BlockNVFP4);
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
            auto buf_or = dev.allocate(dst_bytes, MemDomain::DeviceLocal);
            if (!buf_or) return buf_or.status();
            Status st = dev.copy_to_device(**buf_or, 0, split_buf.data(), dst_bytes);
            if (!st) return st;
            if (saved_bytes && src_bytes > dst_bytes) *saved_bytes += (src_bytes - dst_bytes);
            WeightBuf wb{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::NVFP4_SPLIT, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
            wb.tensor_scale = d0;
            return wb;
        }
    }
    const bool keep_native =
        !force_f32 && ((dev.info().supported_quants & dtype_to_quant_bit(dt)) != 0);

    if (keep_native) {
        const std::size_t row_bytes = dtype_nbytes(dt, static_cast<std::size_t>(cols));
        const std::size_t total_bytes = static_cast<std::size_t>(rows) * row_bytes;
        auto buf_or = dev.allocate(total_bytes, MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, raw_data, total_bytes);
        if (!st) return st;
        return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = dt, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
    }

    const std::size_t total_elems = static_cast<std::size_t>(rows * cols);
    std::vector<float> f32(total_elems);
    if (dt == DType::F32) {
        std::memcpy(f32.data(), raw_data, total_elems * sizeof(float));
    } else {
        const std::size_t row_bytes = dtype_nbytes(dt, static_cast<std::size_t>(cols));
        const auto* src = static_cast<const uint8_t*>(raw_data);
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(dt, src + r * row_bytes, f32.data() + r * cols,
                                static_cast<uint32_t>(cols))) {
                return Status::unimplemented(std::string("tp2 cannot dequantize ") + dtype_name(dt));
            }
        }
    }
    auto buf_or = dev.allocate(total_elems * sizeof(float), MemDomain::DeviceLocal);
    if (!buf_or) return buf_or.status();
    Status st = dev.copy_to_device(**buf_or, 0, f32.data(), total_elems * sizeof(float));
    if (!st) return st;
    return WeightBuf{.device = &dev, .buf = std::move(*buf_or), .dtype = DType::F32, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
}

StatusOr<WeightBuf> tp2_upload_raw(Device& dev, DType dt, const void* raw_data,
                                   uint64_t rows, uint64_t cols, bool force_f32) {
    return tp2_upload_raw_mode(dev, dt, raw_data, rows, cols,
                               force_f32 ? Tp2UploadMode::ForceF32 : Tp2UploadMode::KeepNative);
}

StatusOr<WeightBuf> tp2_upload_w8a8_slice(Device& dev, const void* raw_data,
                                          const float* row_scales, uint64_t rows, uint64_t cols,
                                          float tensor_scale, float act_scale,
                                          W8A8ActMode act_mode, uint32_t policy_id, bool force_f32) {
    const auto* src_i8 = static_cast<const int8_t*>(raw_data);
    const std::size_t numel = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (!force_f32 && (dev.info().supported_quants & QuantBit::W8A8_NATIVE) != 0u) {
        auto wbuf_or = dev.allocate(numel, MemDomain::DeviceLocal);
        if (!wbuf_or) return wbuf_or.status();
        Status st = dev.copy_to_device(**wbuf_or, 0, raw_data, numel);
        if (!st) return st;
        const std::size_t sc_bytes = static_cast<std::size_t>(rows) * sizeof(float);
        auto sc_or = dev.allocate(sc_bytes, MemDomain::DeviceLocal);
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
        return wb;
    }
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

StatusOr<WeightBuf> tp2_upload_tensor(Device& dev, const WeightTensor& wt, bool force_f32,
                                      Tp2UploadMode mode_override = Tp2UploadMode::KeepNative,
                                      uint64_t* saved_bytes = nullptr) {
    uint64_t rows = 1, cols = 1;
    if (wt.shape.size() >= 2) {
        cols = static_cast<uint64_t>(wt.shape.back());
        for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) rows *= static_cast<uint64_t>(wt.shape[i]);
    } else if (wt.shape.size() == 1) {
        cols = static_cast<uint64_t>(wt.shape[0]);
    }
    if (wt.dtype == DType::I8 && wt.w8a8_act_mode != W8A8ActMode::None &&
        wt.row_scales != nullptr && wt.row_scale_count >= rows) {
        return tp2_upload_w8a8_slice(dev, wt.data, wt.row_scales, rows, cols,
                                     wt.tensor_scale, wt.act_scale, wt.w8a8_act_mode,
                                     wt.a_scale_policy_id, force_f32);
    }
    const Tp2UploadMode mode = force_f32 ? Tp2UploadMode::ForceF32 : mode_override;
    auto up = tp2_upload_raw_mode(dev, wt.dtype, wt.data, rows, cols, mode, saved_bytes);
    if (up) up->tensor_scale *= wt.tensor_scale;
    return up;
}

// Concatenates one or more [row_start, row_count) slices from a 2D [rows, cols] tensor (zero dequant!).
StatusOr<WeightBuf> tp2_upload_row_ranges(Device& dev, const WeightTensor& wt,
                                          const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                                          bool force_f32,
                                          Tp2UploadMode mode_override = Tp2UploadMode::KeepNative,
                                          uint64_t* saved_bytes = nullptr) {
    const uint64_t cols = (wt.shape.size() >= 2) ? static_cast<uint64_t>(wt.shape.back()) : 1u;
    const std::size_t rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(cols));
    const Tp2UploadMode mode = force_f32 ? Tp2UploadMode::ForceF32 : mode_override;
    uint64_t total_rows = 0;
    for (const auto& [rs, rc] : ranges) total_rows += rc;
    const bool is_w8a8 = (wt.dtype == DType::I8 && wt.w8a8_act_mode != W8A8ActMode::None &&
                          wt.row_scales != nullptr);
    if (ranges.size() == 1) {
        const auto* base = static_cast<const uint8_t*>(wt.data) + ranges[0].first * rb;
        if (is_w8a8 && ranges[0].first + total_rows <= wt.row_scale_count) {
            return tp2_upload_w8a8_slice(dev, base, wt.row_scales + ranges[0].first, total_rows, cols,
                                         wt.tensor_scale, wt.act_scale, wt.w8a8_act_mode,
                                         wt.a_scale_policy_id, force_f32);
        }
        auto up = tp2_upload_raw_mode(dev, wt.dtype, base, total_rows, cols, mode, saved_bytes);
        if (up) up->tensor_scale *= wt.tensor_scale;
        return up;
    }
    std::vector<uint8_t> packed(static_cast<std::size_t>(total_rows) * rb);
    std::vector<float> packed_sc;
    if (is_w8a8) packed_sc.reserve(static_cast<std::size_t>(total_rows));
    const auto* src = static_cast<const uint8_t*>(wt.data);
    std::size_t dst_off = 0;
    for (const auto& [rs, rc] : ranges) {
        const std::size_t bytes = static_cast<std::size_t>(rc) * rb;
        std::memcpy(packed.data() + dst_off, src + rs * rb, bytes);
        dst_off += bytes;
        if (is_w8a8 && rs + rc <= wt.row_scale_count) {
            packed_sc.insert(packed_sc.end(), wt.row_scales + rs, wt.row_scales + rs + rc);
        }
    }
    if (is_w8a8 && packed_sc.size() == total_rows) {
        return tp2_upload_w8a8_slice(dev, packed.data(), packed_sc.data(), total_rows, cols,
                                     wt.tensor_scale, wt.act_scale, wt.w8a8_act_mode,
                                     wt.a_scale_policy_id, force_f32);
    }
    auto up = tp2_upload_raw_mode(dev, wt.dtype, packed.data(), total_rows, cols, mode, saved_bytes);
    if (up) up->tensor_scale *= wt.tensor_scale;
    return up;
}

// Concatenates one or more [col_start, col_count) slices from a 2D [rows, total_cols] tensor
// (zero-dequant raw packed slicing when every range boundary aligns to dtype_block_elements!).
StatusOr<WeightBuf> tp2_upload_col_ranges(Device& dev, const WeightTensor& wt,
                                          const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                                          Tp2UploadMode mode = Tp2UploadMode::KeepNative,
                                          uint64_t* saved_bytes = nullptr) {
    const uint64_t rows = (wt.shape.size() >= 2) ? static_cast<uint64_t>(wt.shape[0]) : 1u;
    const uint64_t total_cols = (wt.shape.size() >= 2) ? static_cast<uint64_t>(wt.shape[1])
                                                       : static_cast<uint64_t>(wt.shape[0]);
    const std::size_t blk_el = dtype_block_elements(wt.dtype);
    const std::size_t blk_sz = dtype_block_bytes(wt.dtype);

    uint64_t out_cols = 0;
    bool all_aligned = true;
    for (const auto& [cs, cc] : ranges) {
        out_cols += cc;
        if ((cs % blk_el) != 0 || (cc % blk_el) != 0) all_aligned = false;
    }

    const std::size_t src_rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(total_cols));
    const auto* src_bytes = static_cast<const uint8_t*>(wt.data);

    if (all_aligned && (wt.dtype == DType::MXFP8 || wt.dtype == DType::NVFP4_SPLIT)) {
        // Per-row split layout: [data_plane | scale_plane]
        const bool is_mx8 = (wt.dtype == DType::MXFP8);
        const std::size_t src_data_b = is_mx8 ? static_cast<std::size_t>(total_cols) : static_cast<std::size_t>(total_cols >> 1u);
        const std::size_t dst_data_b = is_mx8 ? static_cast<std::size_t>(out_cols) : static_cast<std::size_t>(out_cols >> 1u);
        const std::size_t dst_rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(out_cols));
        std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * dst_rb);
        for (uint64_t r = 0; r < rows; ++r) {
            uint8_t* dst_row = packed.data() + r * dst_rb;
            const uint8_t* src_row = src_bytes + r * src_rb;
            std::size_t doff = 0, soff = 0;
            for (const auto& [cs, cc] : ranges) {
                const std::size_t d_off = is_mx8 ? static_cast<std::size_t>(cs) : static_cast<std::size_t>(cs >> 1u);
                const std::size_t d_len = is_mx8 ? static_cast<std::size_t>(cc) : static_cast<std::size_t>(cc >> 1u);
                const std::size_t s_off = is_mx8 ? static_cast<std::size_t>(cs >> 5u) : static_cast<std::size_t>(cs >> 4u);
                const std::size_t s_len = is_mx8 ? static_cast<std::size_t>(cc >> 5u) : static_cast<std::size_t>(cc >> 4u);
                std::memcpy(dst_row + doff, src_row + d_off, d_len);
                std::memcpy(dst_row + dst_data_b + soff, src_row + src_data_b + s_off, s_len);
                doff += d_len;
                soff += s_len;
            }
        }
        auto up = tp2_upload_raw_mode(dev, wt.dtype, packed.data(), rows, out_cols, mode, saved_bytes);
        if (up) up->tensor_scale *= wt.tensor_scale;
        return up;
    }
    if (all_aligned) {
        const std::size_t dst_rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(out_cols));
        std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * dst_rb);
        for (uint64_t r = 0; r < rows; ++r) {
            uint8_t* dst_row = packed.data() + r * dst_rb;
            const uint8_t* src_row = src_bytes + r * src_rb;
            std::size_t off = 0;
            for (const auto& [cs, cc] : ranges) {
                const std::size_t c_off = (cs / blk_el) * blk_sz;
                const std::size_t c_len = (cc / blk_el) * blk_sz;
                std::memcpy(dst_row + off, src_row + c_off, c_len);
                off += c_len;
            }
        }
        if (wt.dtype == DType::I8 && wt.w8a8_act_mode != W8A8ActMode::None &&
            wt.row_scales != nullptr && wt.row_scale_count >= rows) {
            return tp2_upload_w8a8_slice(dev, packed.data(), wt.row_scales, rows, out_cols,
                                         wt.tensor_scale, wt.act_scale, wt.w8a8_act_mode,
                                         wt.a_scale_policy_id, false);
        }
        auto up = tp2_upload_raw_mode(dev, wt.dtype, packed.data(), rows, out_cols, mode, saved_bytes);
        if (up) up->tensor_scale *= wt.tensor_scale;
        return up;
    }

    std::vector<float> full_row(static_cast<std::size_t>(total_cols));
    std::vector<float> sliced(static_cast<std::size_t>(rows * out_cols));
    for (uint64_t r = 0; r < rows; ++r) {
        if (!dequantize_row(wt.dtype, src_bytes + r * src_rb, full_row.data(),
                            static_cast<uint32_t>(total_cols))) {
            return Status::unimplemented(std::string("tp2 cannot col-slice ") + dtype_name(wt.dtype));
        }
        float* dst_row = sliced.data() + r * out_cols;
        uint64_t off = 0;
        for (const auto& [cs, cc] : ranges) {
            std::memcpy(dst_row + off, full_row.data() + cs, static_cast<std::size_t>(cc) * sizeof(float));
            off += cc;
        }
    }
    return tp2_upload_raw(dev, DType::F32, sliced.data(), rows, out_cols, false);
}

// Parallel FF-slice of stacked MoE experts [E, FF, H] (gate/up) or [E, H, FF] (down).
StatusOr<WeightBuf> tp2_upload_stacked_exps_ff(Device& dev, const WeightTensor& wt,
                                               uint32_t E, uint32_t total_ff, uint32_t in_dim,
                                               uint32_t ff_start, uint32_t ff_count, bool is_down) {
    const DType dt = wt.dtype;
    const auto* src_base = static_cast<const uint8_t*>(wt.data);
    static ThreadPool slice_pool;

    if (!is_down) {
        // [E, total_ff, in_dim] -> [E, ff_count, in_dim]
        const std::size_t rb = dtype_nbytes(dt, in_dim);
        const std::size_t src_eb = static_cast<std::size_t>(total_ff) * rb;
        const std::size_t dst_eb = static_cast<std::size_t>(ff_count) * rb;
        const std::size_t row_off = static_cast<std::size_t>(ff_start) * rb;
        std::vector<uint8_t> packed(static_cast<std::size_t>(E) * dst_eb);
        slice_pool.parallel_for(E, [&](std::size_t b, std::size_t e) {
            for (std::size_t ei = b; ei < e; ++ei) {
                std::memcpy(packed.data() + ei * dst_eb, src_base + ei * src_eb + row_off, dst_eb);
            }
        });
        return tp2_upload_raw(dev, dt, packed.data(), static_cast<uint64_t>(E) * ff_count, in_dim, false);
    }

    // [E, in_dim, total_ff] -> [E, in_dim, ff_count] (column slice along FF)
    const std::size_t blk_el = dtype_block_elements(dt);
    const std::size_t blk_sz = dtype_block_bytes(dt);
    if ((ff_start % blk_el) != 0 || (ff_count % blk_el) != 0) {
        return Status::invalid_argument("TP=2 MoE down_exps FF slice must align to quant block size");
    }
    const std::size_t src_rb = dtype_nbytes(dt, total_ff);
    const std::size_t dst_rb = dtype_nbytes(dt, ff_count);
    const std::size_t src_eb = static_cast<std::size_t>(in_dim) * src_rb;
    const std::size_t dst_eb = static_cast<std::size_t>(in_dim) * dst_rb;
    const std::size_t col_off = (ff_start / blk_el) * blk_sz;

    std::vector<uint8_t> packed(static_cast<std::size_t>(E) * dst_eb);
    slice_pool.parallel_for(E, [&](std::size_t b, std::size_t e) {
        for (std::size_t ei = b; ei < e; ++ei) {
            const uint8_t* s_exp = src_base + ei * src_eb + col_off;
            uint8_t* d_exp = packed.data() + ei * dst_eb;
            for (uint32_t r = 0; r < in_dim; ++r) {
                std::memcpy(d_exp + static_cast<std::size_t>(r) * dst_rb,
                            s_exp + static_cast<std::size_t>(r) * src_rb, dst_rb);
            }
        }
    });
    return tp2_upload_raw(dev, dt, packed.data(), static_cast<uint64_t>(E) * in_dim, ff_count, false);
}

// Repack stacked BlockNVFP4 MoE experts [E, full_rows, full_cols] with arbitrary row slice [row_start, row_cnt)
// and 32-aligned col slice [col_start, col_cnt) into coalesced DType::NVFP4_SPLIT stacked format!
// Per-expert layout: [nibbles: row_cnt*(col_cnt/2) B] [scales: row_cnt*(col_cnt/16) B] [pad16] [float d (16B)]
StatusOr<WeightBuf> tp2_upload_stacked_exps_nvfp4_split(
    Device& dev, const WeightTensor& wt,
    uint32_t E, uint32_t full_rows, uint32_t full_cols,
    uint32_t row_start, uint32_t row_cnt,
    uint32_t col_start, uint32_t col_cnt) {
    if (wt.dtype != DType::NVFP4 || (full_cols & 63u) != 0u || (col_start & 31u) != 0u || (col_cnt & 31u) != 0u) {
        return Status::unimplemented("NVFP4_SPLIT MoE requires BlockNVFP4 and 32-aligned col slice");
    }
    const std::size_t src_nb = static_cast<std::size_t>(full_cols) >> 6u;
    const std::size_t src_eb = static_cast<std::size_t>(full_rows) * src_nb;
    const auto* src_blks = static_cast<const BlockNVFP4*>(wt.data);
    for (uint32_t e = 0u; e < E; ++e) {
        const BlockNVFP4* eb = src_blks + static_cast<std::size_t>(e) * src_eb;
        const float d0 = eb[0].d;
        for (std::size_t i = 1u; i < src_eb; ++i) {
            if (eb[i].d != d0) return Status::unimplemented("non-uniform per-expert BlockNVFP4::d");
        }
    }
    const std::size_t dst_nib_rb = static_cast<std::size_t>(col_cnt) >> 1u;
    const std::size_t dst_sc_rb  = static_cast<std::size_t>(col_cnt) >> 4u;
    const std::size_t dst_nib_eb = static_cast<std::size_t>(row_cnt) * dst_nib_rb;
    const std::size_t dst_sc_eb  = static_cast<std::size_t>(row_cnt) * dst_sc_rb;
    const std::size_t dst_d_off  = (dst_nib_eb + dst_sc_eb + 15u) & ~static_cast<std::size_t>(15u);
    const std::size_t dst_eb     = dst_d_off + 16u;
    const std::size_t total_b    = static_cast<std::size_t>(E) * dst_eb;
    std::vector<uint8_t> packed(total_b, 0u);

    const uint32_t n_u32 = col_cnt >> 5u;
    static ThreadPool nv_moe_pool;
    nv_moe_pool.parallel_for(static_cast<std::size_t>(E), [&](std::size_t b_e, std::size_t e_e) {
        for (std::size_t e = b_e; e < e_e; ++e) {
            const BlockNVFP4* se = src_blks + e * src_eb;
            uint8_t* de = packed.data() + e * dst_eb;
            uint8_t* d_nib = de;
            uint8_t* d_sc  = de + dst_nib_eb;
            const float d0 = se[0].d;
            std::memcpy(de + dst_d_off, &d0, sizeof(float));
            for (uint32_t r = 0u; r < row_cnt; ++r) {
                const BlockNVFP4* sr = se + static_cast<std::size_t>(row_start + r) * src_nb;
                uint8_t* rn = d_nib + static_cast<std::size_t>(r) * dst_nib_rb;
                uint8_t* rs = d_sc  + static_cast<std::size_t>(r) * dst_sc_rb;
                for (uint32_t u = 0u; u < n_u32; ++u) {
                    const uint32_t c = col_start + (u << 5u);
                    const uint32_t bi = c >> 6u;
                    const uint32_t hf = (c >> 5u) & 1u;
                    std::memcpy(rn + static_cast<std::size_t>(u) * 16u, sr[bi].qs + hf * 16u, 16u);
                    std::memcpy(rs + static_cast<std::size_t>(u) * 2u,  sr[bi].sc + hf * 2u,  2u);
                }
            }
        }
    });
    auto buf_or = dev.allocate(total_b, MemDomain::DeviceLocal);
    if (!buf_or) return buf_or.status();
    Status st = dev.copy_to_device(**buf_or, 0, packed.data(), total_b);
    if (!st) return st;
    WeightBuf wb{};
    wb.device = &dev;
    wb.buf = std::move(*buf_or);
    wb.dtype = DType::NVFP4_SPLIT;
    return wb;
}

// Expert-Parallel (EP) contiguous slice of stacked MoE experts [e_start .. e_start+e_count).
// Keeps native expert dtype intact (including BlockNVFP4 and Q8_0) with zero repacking!
StatusOr<WeightBuf> tp2_upload_stacked_exps_ep(Device& dev, const WeightTensor& wt,
                                               uint32_t e_start, uint32_t e_count,
                                               std::size_t exp_bytes) {
    const std::size_t total_bytes = static_cast<std::size_t>(e_count) * exp_bytes;
    const auto* src = static_cast<const uint8_t*>(wt.data) + static_cast<std::size_t>(e_start) * exp_bytes;
    auto b = dev.allocate(total_bytes, MemDomain::DeviceLocal);
    if (!b) return b.status();
    Status st = dev.copy_to_device(**b, 0, src, total_bytes);
    if (!st) return st;
    WeightBuf wb{};
    wb.device = &dev;
    wb.buf = std::move(*b);
    wb.dtype = wt.dtype;
    wb.tensor_scale = wt.tensor_scale;
    return wb;
}

// Slices a single expert's [in_dim, total_ff] down matrix into [in_dim, ff_count] contiguous bytes.
void tp2_pack_single_down_slice(const uint8_t* src_exp, DType dt,
                                uint32_t in_dim, uint32_t total_ff,
                                uint32_t ff_start, uint32_t ff_count,
                                uint8_t* dst) noexcept {
    const std::size_t blk_el = dtype_block_elements(dt);
    const std::size_t blk_sz = dtype_block_bytes(dt);
    const std::size_t src_rb = dtype_nbytes(dt, total_ff);
    const std::size_t dst_rb = dtype_nbytes(dt, ff_count);
    const std::size_t col_off = (ff_start / blk_el) * blk_sz;
    const uint8_t* s = src_exp + col_off;
    for (uint32_t r = 0; r < in_dim; ++r) {
        std::memcpy(dst + static_cast<std::size_t>(r) * dst_rb,
                    s + static_cast<std::size_t>(r) * src_rb, dst_rb);
    }
}

// Reuse shared si::pack_mxfp4_split from quant.h
inline void tp2_pack_mxfp4_split(const uint8_t* src, uint32_t N, uint32_t K,
                                 std::size_t src_row_bytes, uint32_t col_blk_start,
                                 uint8_t* dst) noexcept {
    pack_mxfp4_split(src, N, K, src_row_bytes, col_blk_start, dst);
}

} // namespace

// ============================================================================
// 1. Dual-GPU P2P TP=2 Model Loader
// ============================================================================
Status TransformerModel::load_tp2_model(const ModelArchive& archive) {
    Device* dev0 = plan_.layers[0].tp_shards[0].device;
    Device* dev1 = plan_.layers[0].tp_shards[1].device;
    tp_peer_dev_ = dev1;
    tp_full_comm_ = std::make_unique<CommGroup>(std::vector<Device*>{dev0, dev1});

    const uint32_t H = cfg_.hidden_size;
    Device* devs[2] = {dev0, dev1};

    // 1. Final Norm / HC collapse (replicated on both GPUs) & Vocab-Split LM head
    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        WeightBuf& out_norm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
        WeightBuf& hc_rd    = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
        HcWeights& out_hc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
        if (cfg_.is_hc() && cfg_.hc_static) {
            const WeightTensor* norm_wt = tp2_find_any(archive, {"output_norm.weight", "model.norm.weight"});
            const WeightTensor* head_rd = tp2_find_any(archive, {"hc_head_read.weight"});
            if (!norm_wt || !head_rd) return Status::not_found("Missing NemoChonk output_norm/hc_head_read");
            auto un = tp2_upload_tensor(d, *norm_wt, true); if (!un) return un.status();
            auto ur = tp2_upload_tensor(d, *head_rd, true); if (!ur) return ur.status();
            out_norm = std::move(*un);
            hc_rd    = std::move(*ur);
        } else if (cfg_.is_hc()) {
            const WeightTensor* hc_n = tp2_find_any(archive, {"output_hc_norm.weight"});
            const WeightTensor* hc_d = tp2_find_any(archive, {"output_hc_down.weight"});
            const WeightTensor* hc_u = tp2_find_any(archive, {"output_hc_up.weight"});
            if (!hc_n || !hc_d || !hc_u) return Status::not_found("Missing Qwen4 output_hc weights");
            auto un = tp2_upload_tensor(d, *hc_n, true);  if (!un) return un.status();
            auto ud = tp2_upload_tensor(d, *hc_d, false); if (!ud) return ud.status();
            auto uu = tp2_upload_tensor(d, *hc_u, false); if (!uu) return uu.status();
            out_hc.norm = std::move(*un);
            out_hc.down = std::move(*ud);
            out_hc.up   = std::move(*uu);
        } else {
            const WeightTensor* norm_wt = tp2_find_any(archive, {"output_norm.weight", "model.norm.weight", "model.language_model.norm.weight"});
            if (!norm_wt) return Status::not_found("Missing final output norm");
            auto un = tp2_upload_tensor(d, *norm_wt, true); if (!un) return un.status();
            out_norm = std::move(*un);
        }
    }

    if (cfg_.gemma4_ple_dim > 0u && ple_table_.valid()) {
        const WeightTensor* pmp = tp2_find_any(archive, {"per_layer_model_proj.weight", "model.per_layer_model_projection.weight"});
        const WeightTensor* ppn = tp2_find_any(archive, {"per_layer_proj_norm.weight", "model.per_layer_projection_norm.weight"});
        if (pmp && ppn) {
            std::vector<float> pn_h(cfg_.gemma4_ple_dim, 1.0f);
            if (ppn->dtype == DType::F32) {
                std::memcpy(pn_h.data(), ppn->data, pn_h.size() * sizeof(float));
            } else {
                dequantize_row(ppn->dtype, ppn->data, pn_h.data(), cfg_.gemma4_ple_dim);
            }
            const float inv_s2 = 1.0f / std::sqrt(2.0f);
            for (float& v : pn_h) v *= inv_s2;
            for (int r = 0; r < 2; ++r) {
                Device& d = *devs[r];
                auto mp_or = tp2_upload_tensor(d, *pmp, false);
                if (!mp_or) return mp_or.status();
                auto pnb = d.allocate(pn_h.size() * sizeof(float), MemDomain::DeviceLocal);
                if (!pnb) return pnb.status();
                Status st_pn = d.copy_to_device(**pnb, 0, pn_h.data(), pn_h.size() * sizeof(float));
                if (!st_pn) return st_pn;
                WeightBuf pn_wb{.device = &d, .buf = std::move(*pnb), .dtype = DType::F32, .npu_device = nullptr, .npu_buf = nullptr, .lora_target = {}};
                if (r == 0) {
                    g4_ple_model_proj_ = std::move(*mp_or);
                    g4_ple_proj_norm_ = std::move(pn_wb);
                } else {
                    tp_peer_g4_ple_model_proj_ = std::move(*mp_or);
                    tp_peer_g4_ple_proj_norm_ = std::move(pn_wb);
                }
            }
            g4_ple_active_ = true;
        }
    }

    if (!host_tok_embd_.valid()) {
        if (const WeightTensor* emb_wt = tp2_find_any(archive, {"token_embd.weight", "model.embed_tokens.weight", "model.language_model.embed_tokens.weight"})) {
            auto e1 = tp2_upload_tensor(*dev1, *emb_wt, false);
            if (e1) tp_peer_token_embd_ = std::move(*e1);
        }
    }

    const WeightTensor* head_wt = tp2_find_any(archive, {"output.weight", "lm_head.weight"});
    if (!head_wt && cfg_.tie_word_embeddings) {
        head_wt = tp2_find_any(archive, {"token_embd.weight", "model.embed_tokens.weight", "model.language_model.embed_tokens.weight"});
    }
    if (!head_wt) return Status::not_found("Missing lm_head/output weight for TP=2");

    if (plan_.tp_lm_head_shards.size() == 2) {
        tp_vocab_starts_[0] = plan_.tp_lm_head_shards[0].vocab_start;
        tp_vocab_counts_[0] = plan_.tp_lm_head_shards[0].vocab_count;
        tp_vocab_starts_[1] = plan_.tp_lm_head_shards[1].vocab_start;
        tp_vocab_counts_[1] = plan_.tp_lm_head_shards[1].vocab_count;
    } else {
        tp_vocab_starts_[0] = 0u;
        tp_vocab_counts_[0] = cfg_.vocab_size / 2u;
        tp_vocab_starts_[1] = tp_vocab_counts_[0];
        tp_vocab_counts_[1] = cfg_.vocab_size - tp_vocab_counts_[0];
    }
    // NemoChonk dense projections are trained with block-32 FP8 E4M3 fake-quant (params.json),
    // so load-time Q8_0 (block-32 int8 + FP16 scale) preserves accuracy while cutting dense GEMV
    // bandwidth ~1.88x and freeing ~1.8 GiB/GPU (~1,150 extra VRAM MoE expert slots!).
    const bool q8_dense_enabled = (cfg_.arch == "nemochonk" || (cfg_.arch == "gemma4" && cfg_.is_moe())) && !std::getenv("SI_NO_Q8_DENSE");
    const Tp2UploadMode dense_mode = q8_dense_enabled ? Tp2UploadMode::QuantizeBf16ToQ8_0 : Tp2UploadMode::KeepNative;
    const Tp2UploadMode lm_mode = (q8_dense_enabled && !std::getenv("SI_BF16_LM_HEAD"))
                                ? Tp2UploadMode::QuantizeBf16ToQ8_0 : Tp2UploadMode::KeepNative;
    const Tp2UploadMode router_mode = (q8_dense_enabled && std::getenv("SI_Q8_ROUTER"))
                                    ? Tp2UploadMode::QuantizeBf16ToQ8_0 : Tp2UploadMode::KeepNative;
    uint64_t q8_saved_bytes[2] = {0, 0};

    {
        auto h0 = tp2_upload_row_ranges(*dev0, *head_wt, {{tp_vocab_starts_[0], tp_vocab_counts_[0]}}, false, lm_mode, &q8_saved_bytes[0]);
        if (!h0) return h0.status();
        lm_head_ = std::move(*h0);
        auto h1 = tp2_upload_row_ranges(*dev1, *head_wt, {{tp_vocab_starts_[1], tp_vocab_counts_[1]}}, false, lm_mode, &q8_saved_bytes[1]);
        if (!h1) return h1.status();
        tp_peer_lm_head_ = std::move(*h1);
    }

    // Helper: load host F32 vector from archive tensor
    auto load_host_f32 = [&](std::initializer_list<std::string> names, std::vector<float>& dst) -> bool {
        return arch_load_host_f32(archive, names, dst);
    };

    layers_.resize(cfg_.num_layers);
    tp_peer_layers_.resize(cfg_.num_layers);

    struct DeferredTpMoe {
        uint32_t layer_idx = 0;
        const WeightTensor* gate = nullptr;
        const WeightTensor* up = nullptr;
        const WeightTensor* down = nullptr;
        uint32_t total_ff = 0;
        uint32_t exp_in_dim = 0;
    };
    std::vector<DeferredTpMoe> deferred_moe;

    // 2. Pass 1: Upload all trunk, Attention, GDN/GDP, Dense FFN, Router, Latent & Shared Expert shards!
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& lp = plan_.layers[l];
        const std::string g_pre = "blk." + std::to_string(l) + ".";
        const std::string h_pre = "model.layers." + std::to_string(l) + ".";
        Status st = Status::ok();

        for (int r = 0; r < 2; ++r) {
            const auto& sh = lp.tp_shards[static_cast<std::size_t>(r)];
            Device& rdev = *sh.device;
            LayerWeights& lw = (r == 0) ? layers_[l] : tp_peer_layers_[l];
            lw.attn_dev = &rdev;
            lw.ffn_dev  = &rdev;
            lw.has_ffn = cfg_.layer_has_ffn(l);
            lw.is_moe_layer = cfg_.layer_is_moe(l);
            lw.layer_ffn_dim = sh.ffn_count;
            lw.layer_moe_ffn_dim = sh.moe_ffn_count;
            lw.tp_num_q_heads = sh.q_head_count;
            lw.tp_num_kv_heads = sh.kv_head_count;
            lw.tp_shexp_ffn_dim = sh.shexp_ffn_count;

            auto load_req = [&](std::initializer_list<std::string> names, bool force_f32, WeightBuf& dst) -> Status {
                const WeightTensor* wt = tp2_find_any(archive, names);
                if (!wt) return Status::not_found("TP=2 missing tensor L" + std::to_string(l) + " " + *names.begin());
                auto up = tp2_upload_tensor(rdev, *wt, force_f32);
                if (!up) return up.status();
                dst = std::move(*up);
                return Status::ok();
            };
            auto load_opt = [&](std::initializer_list<std::string> names, bool force_f32, WeightBuf& dst) -> Status {
                const WeightTensor* wt = tp2_find_any(archive, names);
                if (!wt) return Status::ok();
                auto up = tp2_upload_tensor(rdev, *wt, force_f32);
                if (!up) return up.status();
                dst = std::move(*up);
                return Status::ok();
            };

            // 2a. Optional PLE (replicated on both GPUs so h_wide stays identical!)
            if (cfg_.is_ple_layer(l) && archive.find_tensor(g_pre + "ple_key.weight") != nullptr) {
                lw.ple.active = true;
                if (!(st = load_req({g_pre + "ple_key.weight"}, false, lw.ple.key_proj))) return st;
                if (!(st = load_req({g_pre + "ple_value.weight"}, false, lw.ple.value_proj))) return st;
                load_host_f32({g_pre + "ple_norm_key.weight"}, lw.ple.norm_key);
                load_host_f32({g_pre + "ple_norm_query.weight"}, lw.ple.norm_query);
                load_host_f32({g_pre + "ple_norm_conv.weight"}, lw.ple.norm_conv);
                load_host_f32({g_pre + "ple_conv1d.weight"}, lw.ple.conv1d);
                auto up_f32 = [&](const std::vector<float>& v, BufferPtr& dst) {
                    if (v.empty()) return;
                    auto b = rdev.allocate(v.size() * sizeof(float), MemDomain::DeviceLocal);
                    if (b && rdev.copy_to_device(**b, 0, v.data(), v.size() * sizeof(float)).is_ok()) dst = std::move(*b);
                };
                up_f32(lw.ple.norm_key, lw.ple.norm_key_dev);
                up_f32(lw.ple.norm_query, lw.ple.norm_query_dev);
                up_f32(lw.ple.norm_conv, lw.ple.norm_conv_dev);
                up_f32(lw.ple.conv1d, lw.ple.conv1d_dev);
                if (!ple_state_.conv_hist.empty()) up_f32(ple_state_.conv_hist, lw.ple.conv_hist_dev);
            }

            // 2b. Pre-attention norm / HC (replicated)
            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = load_req({g_pre + "attn_norm.weight"}, true, lw.attn_norm))) return st;
                if (!(st = load_req({g_pre + "hc_attn_read.weight"}, true, lw.shc_attn.read))) return st;
                if (!(st = load_req({g_pre + "hc_attn_write.weight"}, true, lw.shc_attn.write))) return st;
                if (!(st = load_req({g_pre + "hc_attn_mix.weight"}, true, lw.shc_attn.mix))) return st;
                if (archive.find_tensor(g_pre + "hc_moe_read.weight")) {
                    if (!(st = load_req({g_pre + "hc_moe_read.weight"}, true, lw.shc_moe_read))) return st;
                    if (!(st = load_req({g_pre + "ffn_pre_exp_norm.weight"}, true, lw.ffn_pre_exp_norm))) return st;
                }
            } else if (cfg_.is_hc()) {
                if (!(st = load_req({g_pre + "hc_attn_norm.weight"}, true, lw.hc_attn.norm))) return st;
                if (!(st = load_req({g_pre + "hc_attn_up.weight"}, false, lw.hc_attn.up))) return st;
                if (archive.find_tensor(g_pre + "hc_attn_down_inject.weight")) {
                    if (!(st = load_req({g_pre + "hc_attn_down_inject.weight"}, false, lw.hc_attn.down_inject))) return st;
                } else {
                    if (!(st = load_req({g_pre + "hc_attn_down.weight"}, false, lw.hc_attn.down))) return st;
                    if (!(st = load_req({g_pre + "hc_attn_inject.weight"}, false, lw.hc_attn.inject))) return st;
                }
            } else {
                if (!(st = load_req({g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, true, lw.attn_norm))) return st;
            }

            // 2c. GDN / GDP vs Standard Attention (head-split across GPU0 & GPU1!)
            if (cfg_.is_gdn_layer(l) ||
                tp2_find_any(archive, {g_pre + "attn_qkv_gate.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"}) != nullptr) {
                lw.is_gdn = true;
                const uint32_t R  = std::max<uint32_t>(1u, cfg_.gdn_householder_count);
                const uint32_t nk = cfg_.gdn_num_k_heads > 0 ? cfg_.gdn_num_k_heads : cfg_.num_kv_heads;
                const uint32_t nv = cfg_.gdn_num_v_heads > 0 ? cfg_.gdn_num_v_heads : cfg_.num_heads;
                const uint32_t hk = cfg_.gdn_head_k_dim > 0 ? cfg_.gdn_head_k_dim : cfg_.head_dim;
                const uint32_t hv = cfg_.gdn_head_v_dim > 0 ? cfg_.gdn_head_v_dim : cfg_.head_dim;
                const uint32_t k0 = sh.gdn_k_head_start;
                const uint32_t kc = sh.gdn_k_head_count;
                const uint32_t v0 = sh.gdn_v_head_start;
                const uint32_t vc = sh.gdn_v_head_count;

                // Build exact V-head ranges (handles tiled_v_heads=true where kh = vh % nk!)
                std::vector<std::pair<uint64_t, uint64_t>> v_head_ranges;
                if (cfg_.gdn_tiled_v_heads && nk > 0 && (nv % nk) == 0) {
                    const uint32_t reps = nv / nk;
                    for (uint32_t rep = 0; rep < reps; ++rep) {
                        v_head_ranges.emplace_back(static_cast<uint64_t>(k0 + rep * nk), static_cast<uint64_t>(kc));
                    }
                } else {
                    v_head_ranges.emplace_back(static_cast<uint64_t>(v0), static_cast<uint64_t>(vc));
                }

                // Helper: scale head ranges by dim + base offset
                auto scaled_ranges = [](const std::vector<std::pair<uint64_t, uint64_t>>& hr,
                                        uint64_t base, uint64_t dim) {
                    std::vector<std::pair<uint64_t, uint64_t>> out;
                    for (const auto& [s, c] : hr) out.emplace_back(base + s * dim, c * dim);
                    return out;
                };

                // QKV(Z) projections
                if (const WeightTensor* qkvz_wt = archive.find_tensor(g_pre + "attn_qkv_gate.weight")) {
                    // Qwen4 GDN: [q(nk*hk) | k(R*nk*hk) | v(R*nv*hv) | z(nv*hv)]
                    std::vector<std::pair<uint64_t, uint64_t>> rows;
                    rows.emplace_back(static_cast<uint64_t>(k0) * hk, static_cast<uint64_t>(kc) * hk);
                    for (uint32_t step = 0; step < R; ++step) {
                        rows.emplace_back(static_cast<uint64_t>(nk) * hk + (static_cast<uint64_t>(step) * nk + k0) * hk,
                                          static_cast<uint64_t>(kc) * hk);
                    }
                    const uint64_t v_base = static_cast<uint64_t>(1u + R) * nk * hk;
                    for (uint32_t step = 0; step < R; ++step) {
                        for (const auto& [vs, vcnt] : v_head_ranges) {
                            rows.emplace_back(v_base + (static_cast<uint64_t>(step) * nv + vs) * hv, vcnt * hv);
                        }
                    }
                    const uint64_t z_base = v_base + static_cast<uint64_t>(R) * nv * hv;
                    for (const auto& [vs, vcnt] : v_head_ranges) {
                        rows.emplace_back(z_base + vs * hv, vcnt * hv);
                    }
                    auto up = tp2_upload_row_ranges(rdev, *qkvz_wt, rows, false, dense_mode, &q8_saved_bytes[r]);
                    if (!up) return up.status();
                    lw.gdn_in_qkvz = std::move(*up);
                } else if (const WeightTensor* qkv_wt = tp2_find_any(archive, {g_pre + "attn_qkv.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"})) {
                    std::vector<std::pair<uint64_t, uint64_t>> rows;
                    rows.emplace_back(static_cast<uint64_t>(k0) * hk, static_cast<uint64_t>(kc) * hk);
                    for (uint32_t step = 0; step < R; ++step) {
                        rows.emplace_back(static_cast<uint64_t>(nk) * hk + (static_cast<uint64_t>(step) * nk + k0) * hk,
                                          static_cast<uint64_t>(kc) * hk);
                    }
                    const uint64_t v_base = static_cast<uint64_t>(1u + R) * nk * hk;
                    for (uint32_t step = 0; step < R; ++step) {
                        for (const auto& [vs, vcnt] : v_head_ranges) {
                            rows.emplace_back(v_base + (static_cast<uint64_t>(step) * nv + vs) * hv, vcnt * hv);
                        }
                    }
                    auto up = tp2_upload_row_ranges(rdev, *qkv_wt, rows, false, dense_mode, &q8_saved_bytes[r]);
                    if (!up) return up.status();
                    lw.gdn_in_qkv = std::move(*up);
                    if (const WeightTensor* z_wt = tp2_find_any(archive, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight"})) {
                        auto uz = tp2_upload_row_ranges(rdev, *z_wt, scaled_ranges(v_head_ranges, 0, hv), false, dense_mode, &q8_saved_bytes[r]);
                        if (!uz) return uz.status();
                        lw.gdn_in_z = std::move(*uz);
                    }
                } else {
                    // NemoChonk GDP: slice & fuse wq + wk + wv into ONE contiguous gdn_in_qkv per GPU!
                    const WeightTensor* tq = archive.find_tensor(g_pre + "attn_q.weight");
                    const WeightTensor* tk = archive.find_tensor(g_pre + "attn_k.weight");
                    const WeightTensor* tv = archive.find_tensor(g_pre + "attn_v.weight");
                    if (!tq || !tk || !tv) return Status::not_found("TP=2 missing GDP q/k/v weights");
                    const std::size_t rb = dtype_nbytes(tq->dtype, H);
                    const uint64_t loc_q = static_cast<uint64_t>(kc) * hk;
                    const uint64_t loc_k = static_cast<uint64_t>(R) * kc * hk;
                    const uint64_t loc_v = static_cast<uint64_t>(R) * vc * hv;
                    std::vector<uint8_t> merged((loc_q + loc_k + loc_v) * rb);
                    std::size_t dst_off = 0;
                    // Q
                    std::memcpy(merged.data() + dst_off,
                                static_cast<const uint8_t*>(tq->data) + static_cast<std::size_t>(k0) * hk * rb,
                                loc_q * rb);
                    dst_off += loc_q * rb;
                    // K (Householder-major [R, nk, hk])
                    for (uint32_t step = 0; step < R; ++step) {
                        const std::size_t src_row = (static_cast<std::size_t>(step) * nk + k0) * hk;
                        const std::size_t bytes = static_cast<std::size_t>(kc) * hk * rb;
                        std::memcpy(merged.data() + dst_off, static_cast<const uint8_t*>(tk->data) + src_row * rb, bytes);
                        dst_off += bytes;
                    }
                    // V (Householder-major [R, nv, hv])
                    for (uint32_t step = 0; step < R; ++step) {
                        for (const auto& [vs, vcnt] : v_head_ranges) {
                            const std::size_t src_row = (static_cast<std::size_t>(step) * nv + vs) * hv;
                            const std::size_t bytes = static_cast<std::size_t>(vcnt) * hv * rb;
                            std::memcpy(merged.data() + dst_off, static_cast<const uint8_t*>(tv->data) + src_row * rb, bytes);
                            dst_off += bytes;
                        }
                    }
                    auto up = tp2_upload_raw_mode(rdev, tq->dtype, merged.data(), loc_q + loc_k + loc_v, H, dense_mode, &q8_saved_bytes[r]);
                    if (!up) return up.status();
                    lw.gdn_in_qkv = std::move(*up);
                    if (const WeightTensor* z_wt = archive.find_tensor(g_pre + "attn_gate.weight")) {
                        auto uz = tp2_upload_row_ranges(rdev, *z_wt, scaled_ranges(v_head_ranges, 0, hv), false, dense_mode, &q8_saved_bytes[r]);
                        if (!uz) return uz.status();
                        lw.gdn_in_z = std::move(*uz);
                    }
                }

                // Beta / Alpha projections
                if (const WeightTensor* ba_wt = archive.find_tensor(g_pre + "ssm_beta_alpha.weight")) {
                    std::vector<std::pair<uint64_t, uint64_t>> rows;
                    for (const auto& [vs, vcnt] : v_head_ranges) rows.emplace_back(vs, vcnt);
                    for (const auto& [vs, vcnt] : v_head_ranges) rows.emplace_back(nv + vs, vcnt);
                    auto up = tp2_upload_row_ranges(rdev, *ba_wt, rows, false, dense_mode, &q8_saved_bytes[r]);
                    if (!up) return up.status();
                    lw.gdn_in_ba = std::move(*up);
                } else {
                    if (const WeightTensor* a_wt = tp2_find_any(archive, {g_pre + "ssm_alpha.weight", h_pre + "linear_attn.in_proj_a.weight"})) {
                        auto ua = tp2_upload_row_ranges(rdev, *a_wt, v_head_ranges, false, dense_mode, &q8_saved_bytes[r]);
                        if (!ua) return ua.status();
                        lw.gdn_in_a = std::move(*ua);
                    }
                    if (const WeightTensor* b_wt = tp2_find_any(archive, {g_pre + "ssm_beta.weight", h_pre + "linear_attn.in_proj_b.weight"})) {
                        std::vector<std::pair<uint64_t, uint64_t>> b_rows;
                        for (uint32_t step = 0; step < R; ++step) {
                            for (const auto& [vs, vcnt] : v_head_ranges) {
                                b_rows.emplace_back(static_cast<uint64_t>(step) * nv + vs, vcnt);
                            }
                        }
                        auto ub = tp2_upload_row_ranges(rdev, *b_wt, b_rows, false, dense_mode, &q8_saved_bytes[r]);
                        if (!ub) return ub.status();
                        lw.gdn_in_b = std::move(*ub);
                    }
                }

                // Output projection (column-sliced by V-heads!)
                const WeightTensor* out_wt = tp2_find_any(archive, {h_pre + "linear_attn.out_proj.weight", g_pre + "ssm_out.weight", g_pre + "attn_output.weight"});
                if (!out_wt) return Status::not_found("TP=2 missing GDN output weight");
                auto uo = tp2_upload_col_ranges(rdev, *out_wt, scaled_ranges(v_head_ranges, 0, hv), dense_mode, &q8_saved_bytes[r]);
                if (!uo) return uo.status();
                lw.gdn_out = std::move(*uo);

                // Conv1d, A_log, dt_bias, norm_w sliced cleanly
                std::vector<float> full_cw, full_al, full_dt, full_nw;
                load_host_f32({h_pre + "linear_attn.conv1d.weight", g_pre + "ssm_conv1d.weight"}, full_cw);
                lw.gdn_a_is_neg_exp = (archive.find_tensor(g_pre + "ssm_a") != nullptr ||
                                       archive.find_tensor(g_pre + "ssm_a.weight") != nullptr);
                load_host_f32({h_pre + "linear_attn.A_log", g_pre + "ssm_a", g_pre + "ssm_a.weight"}, full_al);
                load_host_f32({h_pre + "linear_attn.dt_bias", g_pre + "ssm_dt.bias"}, full_dt);
                load_host_f32({h_pre + "linear_attn.norm.weight", g_pre + "ssm_norm.weight"}, full_nw);

                const uint32_t cw_k = cfg_.gdn_conv_kernel;
                const uint32_t loc_conv_d = (1u + R) * kc * hk + R * vc * hv;
                if (!full_cw.empty()) {
                    lw.gdn_conv_w.reserve(static_cast<std::size_t>(loc_conv_d) * cw_k);
                    auto append_cw = [&](uint64_t ch_start, uint64_t ch_cnt) {
                        const float* p = full_cw.data() + ch_start * cw_k;
                        lw.gdn_conv_w.insert(lw.gdn_conv_w.end(), p, p + ch_cnt * cw_k);
                    };
                    append_cw(static_cast<uint64_t>(k0) * hk, static_cast<uint64_t>(kc) * hk);
                    for (uint32_t step = 0; step < R; ++step) {
                        append_cw(static_cast<uint64_t>(nk) * hk + (static_cast<uint64_t>(step) * nk + k0) * hk,
                                  static_cast<uint64_t>(kc) * hk);
                    }
                    const uint64_t v_base = static_cast<uint64_t>(1u + R) * nk * hk;
                    for (uint32_t step = 0; step < R; ++step) {
                        for (const auto& [vs, vcnt] : v_head_ranges) {
                            append_cw(v_base + (static_cast<uint64_t>(step) * nv + vs) * hv, vcnt * hv);
                        }
                    }
                }
                auto slice_vec_by_vh = [&](const std::vector<float>& src, std::vector<float>& dst, uint32_t stride) {
                    if (src.empty()) return;
                    if (src.size() == stride) {
                        dst = src;  // shared across all heads (e.g. Qwen4 gdn_norm_w[128])
                        return;
                    }
                    for (const auto& [vs, vcnt] : v_head_ranges) {
                        const float* p = src.data() + vs * stride;
                        dst.insert(dst.end(), p, p + vcnt * stride);
                    }
                };
                slice_vec_by_vh(full_al, lw.gdn_a_log, 1u);
                slice_vec_by_vh(full_dt, lw.gdn_dt_bias, 1u);
                slice_vec_by_vh(full_nw, lw.gdn_norm_w, hv);

                lw.gdn_state.init(loc_conv_d, cw_k, kc, vc, hk, hv);
                auto up_f32_vec = [&](const std::vector<float>& v, BufferPtr& dst) -> Status {
                    if (v.empty()) return Status::ok();
                    auto b = rdev.allocate(v.size() * sizeof(float), MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    Status rv = rdev.copy_to_device(**b, 0, v.data(), v.size() * sizeof(float));
                    if (!rv) return rv;
                    dst = std::move(*b);
                    return Status::ok();
                };
                if (!(st = up_f32_vec(lw.gdn_conv_w, lw.gdn_conv_w_dev))) return st;
                if (!(st = up_f32_vec(lw.gdn_a_log, lw.gdn_a_log_dev))) return st;
                if (!(st = up_f32_vec(lw.gdn_dt_bias, lw.gdn_dt_bias_dev))) return st;
                if (!(st = up_f32_vec(lw.gdn_norm_w, lw.gdn_norm_w_dev))) return st;
                if (!(st = up_f32_vec(lw.gdn_state.conv_state, lw.gdn_conv_state_dev))) return st;
                if (!(st = up_f32_vec(lw.gdn_state.ssm_state, lw.gdn_ssm_state_dev))) return st;
            } else {
                // Attention layer: per-layer head_dim (Gemma 4), shared-KV (E2B/E4B), attn_k_eq_v, head-split Q/KV, col-split O
                const uint32_t lhd = cfg_.layer_hd(l);
                lw.layer_head_dim = lhd;
                const int32_t kv_src_l = cfg_.kv_source_layer(l);
                const WeightTensor* wq_wt = tp2_find_any(archive, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"});
                const WeightTensor* wk_wt = (kv_src_l < 0) ? tp2_find_any(archive, {g_pre + "attn_k.weight", h_pre + "self_attn.k_proj.weight"}) : nullptr;
                const WeightTensor* wv_wt = (kv_src_l < 0) ? tp2_find_any(archive, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"}) : nullptr;
                const WeightTensor* wo_wt = tp2_find_any(archive, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"});
                if (!wq_wt || !wo_wt || (kv_src_l < 0 && !wk_wt)) {
                    return Status::not_found("TP=2 missing attn weights L" + std::to_string(l));
                }
                if (kv_src_l < 0 && !wv_wt) {
                    if (cfg_.attn_k_eq_v) lw.attn_k_eq_v = true;
                    else return Status::not_found("TP=2 missing attn_v weight L" + std::to_string(l));
                }

                const uint64_t full_q_dim = static_cast<uint64_t>(cfg_.num_heads) * lhd;
                lw.attn_has_output_gate = (wq_wt->shape.size() >= 2 && static_cast<uint64_t>(wq_wt->shape[0]) == 2u * full_q_dim);
                const uint64_t q_mult = lw.attn_has_output_gate ? 2u : 1u;
                const uint64_t q_off = static_cast<uint64_t>(sh.q_head_start) * lhd;
                const uint64_t q_cnt = static_cast<uint64_t>(sh.q_head_count) * lhd;
                const uint64_t kv_off = static_cast<uint64_t>(sh.kv_head_start) * lhd;
                const uint64_t kv_cnt = static_cast<uint64_t>(sh.kv_head_count) * lhd;

                auto uq = tp2_upload_row_ranges(rdev, *wq_wt, {{q_off * q_mult, q_cnt * q_mult}}, false, dense_mode, &q8_saved_bytes[r]); if (!uq) return uq.status(); lw.wq = std::move(*uq);
                if (wk_wt) {
                    auto uk = tp2_upload_row_ranges(rdev, *wk_wt, {{kv_off, kv_cnt}}, false, dense_mode, &q8_saved_bytes[r]); if (!uk) return uk.status(); lw.wk = std::move(*uk);
                }
                if (wv_wt) {
                    auto uv = tp2_upload_row_ranges(rdev, *wv_wt, {{kv_off, kv_cnt}}, false, dense_mode, &q8_saved_bytes[r]); if (!uv) return uv.status(); lw.wv = std::move(*uv);
                }
                auto uo = tp2_upload_col_ranges(rdev, *wo_wt, {{q_off, q_cnt}}, dense_mode, &q8_saved_bytes[r]); if (!uo) return uo.status(); lw.wo = std::move(*uo);
                if (const WeightTensor* wgate_wt = tp2_find_any(archive, {h_pre + "self_attn.gate_proj.weight"})) {
                    auto ug = tp2_upload_row_ranges(rdev, *wgate_wt, {{q_off, q_cnt}}, false, dense_mode, &q8_saved_bytes[r]);
                    if (!ug) return ug.status();
                    lw.attn_gate = std::move(*ug);
                }

                if (const WeightTensor* bq = tp2_find_any(archive, {g_pre + "attn_q.bias", h_pre + "self_attn.q_proj.bias"})) {
                    auto u = tp2_upload_col_ranges(rdev, *bq, {{q_off * q_mult, q_cnt * q_mult}}); if (!u) return u.status(); lw.bq = std::move(*u);
                }
                if (kv_src_l < 0) {
                    if (const WeightTensor* bk = tp2_find_any(archive, {g_pre + "attn_k.bias", h_pre + "self_attn.k_proj.bias"})) {
                        auto u = tp2_upload_col_ranges(rdev, *bk, {{kv_off, kv_cnt}}); if (!u) return u.status(); lw.bk = std::move(*u);
                    }
                    if (const WeightTensor* bv = tp2_find_any(archive, {g_pre + "attn_v.bias", h_pre + "self_attn.v_proj.bias"})) {
                        auto u = tp2_upload_col_ranges(rdev, *bv, {{kv_off, kv_cnt}}); if (!u) return u.status(); lw.bv = std::move(*u);
                    }
                    if (!(st = load_opt({g_pre + "attn_k_norm.weight", h_pre + "self_attn.k_norm.weight"}, true, lw.k_norm))) return st;
                }
                if (!(st = load_opt({g_pre + "attn_q_norm.weight", h_pre + "self_attn.q_norm.weight"}, true, lw.q_norm))) return st;
            }

            const bool has_pre_ffn_ln = (archive.find_tensor(h_pre + "pre_feedforward_layernorm.weight") != nullptr);
            if (has_pre_ffn_ln) {
                if (!(st = load_opt({h_pre + "post_attention_layernorm.weight"}, true, lw.post_attn_norm))) return st;
            } else {
                if (!(st = load_opt({g_pre + "post_attention_norm.weight", g_pre + "attn_post_norm.weight"}, true, lw.post_attn_norm))) return st;
            }
            if (!lw.has_ffn) continue;

            // 2d. Pre-FFN norm / HC (replicated)
            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = load_req({g_pre + "ffn_norm.weight"}, true, lw.ffn_norm))) return st;
                if (!(st = load_req({g_pre + "hc_ffn_read.weight"}, true, lw.shc_ffn.read))) return st;
                if (!(st = load_req({g_pre + "hc_ffn_write.weight"}, true, lw.shc_ffn.write))) return st;
                if (!(st = load_req({g_pre + "hc_ffn_mix.weight"}, true, lw.shc_ffn.mix))) return st;
            } else if (cfg_.is_hc()) {
                if (!(st = load_req({g_pre + "hc_ffn_norm.weight"}, true, lw.hc_ffn.norm))) return st;
                if (!(st = load_req({g_pre + "hc_ffn_up.weight"}, false, lw.hc_ffn.up))) return st;
                if (archive.find_tensor(g_pre + "hc_ffn_down_inject.weight")) {
                    if (!(st = load_req({g_pre + "hc_ffn_down_inject.weight"}, false, lw.hc_ffn.down_inject))) return st;
                } else {
                    if (!(st = load_req({g_pre + "hc_ffn_down.weight"}, false, lw.hc_ffn.down))) return st;
                    if (!(st = load_req({g_pre + "hc_ffn_inject.weight"}, false, lw.hc_ffn.inject))) return st;
                }
            } else if (has_pre_ffn_ln) {
                if (!(st = load_req({h_pre + "pre_feedforward_layernorm.weight"}, true, lw.ffn_norm))) return st;
            } else {
                if (!(st = load_req({g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"}, true, lw.ffn_norm))) return st;
            }
            if (!(st = load_opt({g_pre + "post_ffw_norm.weight", g_pre + "ffn_post_norm.weight", h_pre + "post_feedforward_layernorm.weight"}, true, lw.post_ffn_norm))) return st;

            {
                std::vector<float> ls_v;
                load_host_f32({h_pre + "layer_scalar", h_pre + "layer_scalar.weight", g_pre + "layer_scalar", g_pre + "layer_output_scale.weight"}, ls_v);
                if (!ls_v.empty()) lw.layer_scalar = ls_v[0];
            }
            if (!lw.is_moe_layer) {
                // Dense FFN (FF-split across GPU0 & GPU1!)
                const WeightTensor* gt = tp2_find_any(archive, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"});
                const WeightTensor* up = tp2_find_any(archive, {g_pre + "ffn_up.weight", h_pre + "mlp.up_proj.weight"});
                const WeightTensor* dn = tp2_find_any(archive, {g_pre + "ffn_down.weight", h_pre + "mlp.down_proj.weight"});
                if (!up || !dn) return Status::not_found("TP=2 missing dense FFN weights L" + std::to_string(l));
                if (gt) { auto u = tp2_upload_row_ranges(rdev, *gt, {{sh.ffn_start, sh.ffn_count}}, false, dense_mode, &q8_saved_bytes[r]); if (!u) return u.status(); lw.ffn_gate = std::move(*u); }
                { auto u = tp2_upload_row_ranges(rdev, *up, {{sh.ffn_start, sh.ffn_count}}, false, dense_mode, &q8_saved_bytes[r]); if (!u) return u.status(); lw.ffn_up = std::move(*u); }
                { auto u = tp2_upload_col_ranges(rdev, *dn, {{sh.ffn_start, sh.ffn_count}}, dense_mode, &q8_saved_bytes[r]);        if (!u) return u.status(); lw.ffn_down = std::move(*u); }
                if (g4_ple_active_) {
                    if (!(st = load_opt({g_pre + "inp_gate.weight", h_pre + "per_layer_input_gate.weight"}, false, lw.g4_ple_inp_gate))) return st;
                    if (!(st = load_opt({g_pre + "proj.weight", h_pre + "per_layer_projection.weight"}, false, lw.g4_ple_proj))) return st;
                    if (!(st = load_opt({g_pre + "post_norm.weight", h_pre + "post_per_layer_input_norm.weight"}, true, lw.g4_ple_post_norm))) return st;
                }
            } else {
                // MoE trunk: optional Gemma 4 norms/router, latent projections, and FF-split shared/parallel dense MLP!
                if (!(st = load_opt({h_pre + "post_feedforward_layernorm_1.weight", g_pre + "post_ffw_norm_1.weight"}, true, lw.post_ffn_norm_1))) return st;
                if (!(st = load_opt({h_pre + "pre_feedforward_layernorm_2.weight", g_pre + "pre_ffw_norm_2.weight", g_pre + "ffn_norm_2.weight"}, true, lw.pre_ffn_norm_2))) return st;
                if (!(st = load_opt({h_pre + "post_feedforward_layernorm_2.weight", g_pre + "post_ffw_norm_2.weight"}, true, lw.post_ffn_norm_2))) return st;
                {
                    const WeightTensor* rwt = tp2_find_any(archive, {g_pre + "ffn_gate_inp.weight", h_pre + "mlp.gate.weight",
                                                                     h_pre + "router.proj.weight", h_pre + "mlp.router.proj.weight"});
                    if (!rwt) return Status::not_found("TP=2 missing router L" + std::to_string(l));
                    auto ur = tp2_upload_tensor(rdev, *rwt, false, router_mode, &q8_saved_bytes[r]);
                    if (!ur) return ur.status();
                    lw.moe_router = std::move(*ur);
                }
                if (cfg_.gemma4_router) {
                    std::vector<float> rscale_h;
                    load_host_f32({h_pre + "router.scale", h_pre + "router.scale.weight",
                                   h_pre + "mlp.router.scale", g_pre + "ffn_gate_inp.scale", g_pre + "ffn_gate_inp_scale.weight"}, rscale_h);
                    if (rscale_h.size() < H) rscale_h.assign(H, 1.0f);
                    const float inv_sq_h = 1.0f / std::sqrt(static_cast<float>(H));
                    for (float& v : rscale_h) v *= inv_sq_h;
                    auto rsb = rdev.allocate(static_cast<std::size_t>(H) * sizeof(float), MemDomain::DeviceLocal);
                    if (!rsb) return rsb.status();
                    if (!(st = rdev.copy_to_device(**rsb, 0, rscale_h.data(), static_cast<std::size_t>(H) * sizeof(float)))) return st;
                    lw.moe_router_scale.buf = std::move(*rsb);
                    lw.moe_router_scale.dtype = DType::F32;
                }
                load_host_f32({h_pre + "router.per_expert_scale", h_pre + "router.per_expert_scale.weight",
                               h_pre + "mlp.router.per_expert_scale", g_pre + "ffn_down_exps.scale", g_pre + "ffn_exp_scale.weight"}, lw.moe_per_expert_scale);
                if (!lw.moe_per_expert_scale.empty()) {
                    auto pesb = rdev.allocate(lw.moe_per_expert_scale.size() * sizeof(float), MemDomain::DeviceLocal);
                    if (!pesb) return pesb.status();
                    if (!(st = rdev.copy_to_device(**pesb, 0, lw.moe_per_expert_scale.data(),
                                                   lw.moe_per_expert_scale.size() * sizeof(float)))) return st;
                    lw.moe_per_expert_scale_dev.buf = std::move(*pesb);
                    lw.moe_per_expert_scale_dev.dtype = DType::F32;
                }
                if (archive.find_tensor(g_pre + "exp_probs_b.bias") != nullptr) {
                    if (!(st = load_req({g_pre + "exp_probs_b.bias"}, true, lw.moe_exp_probs_b))) return st;
                    load_host_f32({g_pre + "exp_probs_b.bias"}, lw.moe_exp_probs_b_host);
                }
                if (const WeightTensor* ld = archive.find_tensor(g_pre + "ffn_latent_down.weight")) {
                    auto u = tp2_upload_tensor(rdev, *ld, false, dense_mode, &q8_saved_bytes[r]);
                    if (!u) return u.status();
                    lw.moe_latent_down = std::move(*u);
                }
                if (const WeightTensor* lu = archive.find_tensor(g_pre + "ffn_latent_up.weight")) {
                    const uint32_t h0 = H / 2u;
                    const uint32_t lu_start = (r == 0) ? 0u : h0;
                    const uint32_t lu_cnt   = (r == 0) ? h0 : (H - h0);
                    auto u = tp2_upload_row_ranges(rdev, *lu, {{lu_start, lu_cnt}}, false, dense_mode, &q8_saved_bytes[r]);
                    if (!u) return u.status();
                    lw.moe_latent_up = std::move(*u);
                }
                if (!(st = load_opt({g_pre + "ffn_routed_norm.weight"}, true, lw.moe_routed_norm))) return st;

                // Shared expert OR Gemma 4 parallel dense MLP (FF-split across GPU0 & GPU1!)
                if (const WeightTensor* su = archive.find_tensor(g_pre + "ffn_up_shexp.weight")) {
                    const WeightTensor* sd = archive.find_tensor(g_pre + "ffn_down_shexp.weight");
                    const WeightTensor* sg = archive.find_tensor(g_pre + "ffn_gate_shexp.weight");
                    if (!sd) return Status::not_found("TP=2 missing shexp down L" + std::to_string(l));
                    const uint32_t s_start = sh.shexp_ffn_start;
                    const uint32_t s_cnt   = sh.shexp_ffn_count;
                    if (sg) { auto u = tp2_upload_row_ranges(rdev, *sg, {{s_start, s_cnt}}, false, dense_mode, &q8_saved_bytes[r]); if (!u) return u.status(); lw.shexp_gate = std::move(*u); }
                    { auto u = tp2_upload_row_ranges(rdev, *su, {{s_start, s_cnt}}, false, dense_mode, &q8_saved_bytes[r]); if (!u) return u.status(); lw.shexp_up = std::move(*u); }
                    { auto u = tp2_upload_col_ranges(rdev, *sd, {{s_start, s_cnt}}, dense_mode, &q8_saved_bytes[r]);        if (!u) return u.status(); lw.shexp_down = std::move(*u); }
                    if (!(st = load_opt({g_pre + "ffn_gate_inp_shexp.weight"}, false, lw.shexp_gate_inp))) return st;
                } else if (cfg_.parallel_dense_and_moe) {
                    const WeightTensor* su = tp2_find_any(archive, {h_pre + "mlp.up_proj.weight", g_pre + "ffn_up.weight"});
                    const WeightTensor* sd = tp2_find_any(archive, {h_pre + "mlp.down_proj.weight", g_pre + "ffn_down.weight"});
                    const WeightTensor* sg = tp2_find_any(archive, {h_pre + "mlp.gate_proj.weight", g_pre + "ffn_gate.weight"});
                    if (su && sd) {
                        const uint32_t s_start = sh.shexp_ffn_start;
                        const uint32_t s_cnt   = sh.shexp_ffn_count;
                        if (sg) { auto u = tp2_upload_row_ranges(rdev, *sg, {{s_start, s_cnt}}, false, dense_mode, &q8_saved_bytes[r]); if (!u) return u.status(); lw.shexp_gate = std::move(*u); }
                        { auto u = tp2_upload_row_ranges(rdev, *su, {{s_start, s_cnt}}, false, dense_mode, &q8_saved_bytes[r]); if (!u) return u.status(); lw.shexp_up = std::move(*u); }
                        { auto u = tp2_upload_col_ranges(rdev, *sd, {{s_start, s_cnt}}, dense_mode, &q8_saved_bytes[r]);        if (!u) return u.status(); lw.shexp_down = std::move(*u); }
                    }
                }

                if (r == 0) {
                    const uint32_t total_ff = cfg_.layer_moe_ffn(l) > 0 ? cfg_.layer_moe_ffn(l) : cfg_.moe_intermediate_size;
                    const uint32_t exp_in_dim = (cfg_.moe_latent_size > 0 && lw.moe_latent_down.buf) ? cfg_.moe_latent_size : H;
                    deferred_moe.push_back(DeferredTpMoe{
                        l,
                        archive.find_tensor(g_pre + "ffn_gate_exps.weight"),
                        archive.find_tensor(g_pre + "ffn_up_exps.weight"),
                        archive.find_tensor(g_pre + "ffn_down_exps.weight"),
                        total_ff, exp_in_dim,
                    });
                }
            }
        }
    }

    if (q8_saved_bytes[0] > 0 || q8_saved_bytes[1] > 0) {
        const char* rtr_dt = "n/a";
        for (const auto& lw : layers_) {
            if (lw.moe_router.buf) { rtr_dt = dtype_name(lw.moe_router.dtype); break; }
        }
        SI_LOG_INFO("TP=2 load-time Q8_0 dense quantization freed %.2f + %.2f GiB VRAM (lm_head=%s, router=%s)",
                    static_cast<double>(q8_saved_bytes[0]) / 1073741824.0,
                    static_cast<double>(q8_saved_bytes[1]) / 1073741824.0,
                    dtype_name(lm_head_.dtype), rtr_dt);
    }

    // 3. Pass 2: Dual-GPU TP=2 MoE Stacked Experts!
    // For parallel_dense_and_moe (Gemma 4 26B-A4B):
    //   - NVFP4 experts -> 50/50 FF-split (352+352) coalesced NVFP4_SPLIT (0% EP load imbalance + 10% smaller!)
    //   - Q8_0 / GGML experts -> fall through to standard 50/50 FF-split Regime 1/2 (0% imbalance + 2x half-warp down_reduce!)
    //   - EP (64+64) fallback only if FF-split NVFP4_SPLIT isn't applicable.
    const bool par_use_nvfp4_split_ff =
        !deferred_moe.empty() && cfg_.parallel_dense_and_moe &&
        dev0->info().backend_name == "hip" && dev1->info().backend_name == "hip" &&
        deferred_moe[0].gate && deferred_moe[0].up && deferred_moe[0].down &&
        deferred_moe[0].gate->dtype == DType::NVFP4 &&
        deferred_moe[0].up->dtype == DType::NVFP4 &&
        deferred_moe[0].down->dtype == DType::NVFP4 &&
        ((dev0->info().supported_quants & QuantBit::NVFP4_SPLIT) != 0) &&
        ((dev1->info().supported_quants & QuantBit::NVFP4_SPLIT) != 0) &&
        ((plan_.layers[0].tp_shards[0].moe_ffn_count & 31u) == 0u) &&
        ((plan_.layers[0].tp_shards[1].moe_ffn_count & 31u) == 0u);
    const bool par_use_ep =
        !deferred_moe.empty() && cfg_.parallel_dense_and_moe && !par_use_nvfp4_split_ff &&
        ((plan_.layers[0].tp_shards[0].moe_ffn_count & 31u) != 0u ||
         (plan_.layers[0].tp_shards[1].moe_ffn_count & 31u) != 0u ||
         deferred_moe[0].up->dtype == DType::NVFP4);

    if (par_use_nvfp4_split_ff) {
        const auto& sh0 = plan_.layers[0].tp_shards[0];
        const auto& sh1 = plan_.layers[0].tp_shards[1];
        const uint32_t mf0 = sh0.moe_ffn_count;
        const uint32_t mf1 = sh1.moe_ffn_count;
        const uint32_t E = cfg_.num_experts;
        uint64_t b0 = 0, b1 = 0;
        for (const auto& dm : deferred_moe) {
            auto& lw0 = layers_[dm.layer_idx];
            auto& lw1 = tp_peer_layers_[dm.layer_idx];
            lw0.layer_moe_ffn_dim = mf0;
            lw1.layer_moe_ffn_dim = mf1;
            lw0.tp_ep_start = 0u; lw0.tp_ep_count = 0u;
            lw1.tp_ep_start = 0u; lw1.tp_ep_count = 0u;
            auto g0 = tp2_upload_stacked_exps_nvfp4_split(*dev0, *dm.gate, E, dm.total_ff, dm.exp_in_dim, sh0.moe_ffn_start, mf0, 0u, dm.exp_in_dim);
            if (!g0) return g0.status();
            b0 += g0->buf->size_bytes(); lw0.moe_gate_exps = std::move(*g0);
            auto g1 = tp2_upload_stacked_exps_nvfp4_split(*dev1, *dm.gate, E, dm.total_ff, dm.exp_in_dim, sh1.moe_ffn_start, mf1, 0u, dm.exp_in_dim);
            if (!g1) return g1.status();
            b1 += g1->buf->size_bytes(); lw1.moe_gate_exps = std::move(*g1);
            auto u0 = tp2_upload_stacked_exps_nvfp4_split(*dev0, *dm.up, E, dm.total_ff, dm.exp_in_dim, sh0.moe_ffn_start, mf0, 0u, dm.exp_in_dim);
            if (!u0) return u0.status();
            b0 += u0->buf->size_bytes(); lw0.moe_up_exps = std::move(*u0);
            auto u1 = tp2_upload_stacked_exps_nvfp4_split(*dev1, *dm.up, E, dm.total_ff, dm.exp_in_dim, sh1.moe_ffn_start, mf1, 0u, dm.exp_in_dim);
            if (!u1) return u1.status();
            b1 += u1->buf->size_bytes(); lw1.moe_up_exps = std::move(*u1);
            auto d0 = tp2_upload_stacked_exps_nvfp4_split(*dev0, *dm.down, E, dm.exp_in_dim, dm.total_ff, 0u, dm.exp_in_dim, sh0.moe_ffn_start, mf0);
            if (!d0) return d0.status();
            b0 += d0->buf->size_bytes(); lw0.moe_down_exps = std::move(*d0);
            auto d1 = tp2_upload_stacked_exps_nvfp4_split(*dev1, *dm.down, E, dm.exp_in_dim, dm.total_ff, 0u, dm.exp_in_dim, sh1.moe_ffn_start, mf1);
            if (!d1) return d1.status();
            b1 += d1->buf->size_bytes(); lw1.moe_down_exps = std::move(*d1);
        }
        SI_LOG_INFO("TP=2 FF-Split NVFP4_SPLIT MoE (All-in-VRAM): 100%% of %zu layers (FF=%u+%u, %.2f + %.2f GiB VRAM)",
                    deferred_moe.size(), mf0, mf1, b0 / 1073741824.0, b1 / 1073741824.0);
    } else if (par_use_ep) {
        const uint32_t E = cfg_.num_experts;
        const uint32_t e0 = E / 2u;
        const uint32_t e1 = E - e0;
        uint64_t ep0_bytes = 0, ep1_bytes = 0;
        for (const auto& dm : deferred_moe) {
            if (!dm.up || !dm.down) return Status::not_found("TP=2 EP requires stacked MoE experts");
            const std::size_t g_eb = dm.gate ? (static_cast<std::size_t>(dm.total_ff) * dtype_nbytes(dm.gate->dtype, dm.exp_in_dim)) : 0u;
            const std::size_t u_eb = static_cast<std::size_t>(dm.total_ff) * dtype_nbytes(dm.up->dtype, dm.exp_in_dim);
            const std::size_t d_eb = static_cast<std::size_t>(dm.exp_in_dim) * dtype_nbytes(dm.down->dtype, dm.total_ff);
            ep0_bytes += static_cast<uint64_t>(e0) * (g_eb + u_eb + d_eb);
            ep1_bytes += static_cast<uint64_t>(e1) * (g_eb + u_eb + d_eb);
        }
        const uint64_t free0 = dev0->query_free_mem_bytes();
        const uint64_t free1 = dev1->query_free_mem_bytes();
        SI_LOG_INFO("TP=2 Expert-Parallel MoE VRAM check: need=%.2f+%.2f GiB (%u+%u exps), free=%.2f+%.2f GiB",
                    ep0_bytes / 1073741824.0, ep1_bytes / 1073741824.0, e0, e1,
                    free0 / 1073741824.0, free1 / 1073741824.0);
        for (const auto& dm : deferred_moe) {
            auto& lw0 = layers_[dm.layer_idx];
            auto& lw1 = tp_peer_layers_[dm.layer_idx];
            lw0.layer_moe_ffn_dim = dm.total_ff;
            lw1.layer_moe_ffn_dim = dm.total_ff;
            lw0.tp_ep_start = 0u; lw0.tp_ep_count = e0;
            lw1.tp_ep_start = e0; lw1.tp_ep_count = e1;
            if (dm.gate) {
                const std::size_t g_eb = static_cast<std::size_t>(dm.total_ff) * dtype_nbytes(dm.gate->dtype, dm.exp_in_dim);
                auto g0 = tp2_upload_stacked_exps_ep(*dev0, *dm.gate, 0u, e0, g_eb); if (!g0) return g0.status(); lw0.moe_gate_exps = std::move(*g0);
                auto g1 = tp2_upload_stacked_exps_ep(*dev1, *dm.gate, e0, e1, g_eb); if (!g1) return g1.status(); lw1.moe_gate_exps = std::move(*g1);
            }
            const std::size_t u_eb = static_cast<std::size_t>(dm.total_ff) * dtype_nbytes(dm.up->dtype, dm.exp_in_dim);
            auto u0 = tp2_upload_stacked_exps_ep(*dev0, *dm.up, 0u, e0, u_eb); if (!u0) return u0.status(); lw0.moe_up_exps = std::move(*u0);
            auto u1 = tp2_upload_stacked_exps_ep(*dev1, *dm.up, e0, e1, u_eb); if (!u1) return u1.status(); lw1.moe_up_exps = std::move(*u1);
            const std::size_t d_eb = static_cast<std::size_t>(dm.exp_in_dim) * dtype_nbytes(dm.down->dtype, dm.total_ff);
            auto d0 = tp2_upload_stacked_exps_ep(*dev0, *dm.down, 0u, e0, d_eb); if (!d0) return d0.status(); lw0.moe_down_exps = std::move(*d0);
            auto d1 = tp2_upload_stacked_exps_ep(*dev1, *dm.down, e0, e1, d_eb); if (!d1) return d1.status(); lw1.moe_down_exps = std::move(*d1);
        }
        SI_LOG_INFO("TP=2 Expert-Parallel MoE (All-in-VRAM): 100%% of %zu layers (%u+%u whole experts, %.2f + %.2f GiB VRAM)",
                    deferred_moe.size(), e0, e1, ep0_bytes / 1073741824.0, ep1_bytes / 1073741824.0);
    } else if (!deferred_moe.empty()) {
        const auto& sh0 = plan_.layers[0].tp_shards[0];
        const auto& sh1 = plan_.layers[0].tp_shards[1];
        const uint32_t mf0 = sh0.moe_ffn_count;
        const uint32_t mf1 = sh1.moe_ffn_count;
        const uint32_t E   = cfg_.num_experts;

        uint64_t half0_total_bytes = 0, half1_total_bytes = 0;
        for (const auto& dm : deferred_moe) {
            if (!dm.up || !dm.down) return Status::not_found("TP=2 requires stacked MoE experts");
            auto half_bytes = [&](uint32_t mf) -> uint64_t {
                uint64_t b = 0;
                if (dm.gate) b += static_cast<uint64_t>(E) * mf * dtype_nbytes(dm.gate->dtype, dm.exp_in_dim);
                b += static_cast<uint64_t>(E) * mf * dtype_nbytes(dm.up->dtype, dm.exp_in_dim);
                b += static_cast<uint64_t>(E) * dm.exp_in_dim * dtype_nbytes(dm.down->dtype, mf);
                return b;
            };
            half0_total_bytes += half_bytes(mf0);
            half1_total_bytes += half_bytes(mf1);
        }

        // Auto-load built-in NemoChonk MTP head (1 layer, ~0.85 GiB/GPU) BEFORE Regime 2 cache sizing
        // so MTP drafting runs 100% in VRAM with zero CPU misses!
        if (archive.find_tensor("mtp.eh_proj.weight") && archive.find_tensor("mtp.ffn_up_exps.weight") &&
            !std::getenv("SI_NO_BUILTIN_MTP")) {
            Status mst = load_mtp_nemochonk_tp2(archive);
            if (!mst) {
                SI_LOG_WARN("Built-in NemoChonk MTP load skipped: %s", mst.to_string().c_str());
            }
        }

        const uint64_t free0 = dev0->query_free_mem_bytes();
        const uint64_t free1 = dev1->query_free_mem_bytes();
        const uint64_t reserve = 192ULL * 1024ULL * 1024ULL;
        SI_LOG_INFO("TP=2 MoE VRAM check: need=%.2f+%.2f GiB, free=%.2f+%.2f GiB", half0_total_bytes/1073741824.0, half1_total_bytes/1073741824.0, free0/1073741824.0, free1/1073741824.0);
        const bool all_in_vram = (dev0->info().kind == DeviceKind::Cpu) ||
                                 (half0_total_bytes + reserve <= free0 && half1_total_bytes + reserve <= free1);

        if (all_in_vram) {
            for (const auto& dm : deferred_moe) {
                auto& lw0 = layers_[dm.layer_idx];
                auto& lw1 = tp_peer_layers_[dm.layer_idx];
                if (dm.gate) {
                    auto g0 = tp2_upload_stacked_exps_ff(*dev0, *dm.gate, E, dm.total_ff, dm.exp_in_dim, sh0.moe_ffn_start, mf0, false);
                    if (!g0) return g0.status();
                    lw0.moe_gate_exps = std::move(*g0);
                    auto g1 = tp2_upload_stacked_exps_ff(*dev1, *dm.gate, E, dm.total_ff, dm.exp_in_dim, sh1.moe_ffn_start, mf1, false);
                    if (!g1) return g1.status();
                    lw1.moe_gate_exps = std::move(*g1);
                }
                auto u0 = tp2_upload_stacked_exps_ff(*dev0, *dm.up, E, dm.total_ff, dm.exp_in_dim, sh0.moe_ffn_start, mf0, false);
                if (!u0) return u0.status();
                lw0.moe_up_exps = std::move(*u0);
                auto u1 = tp2_upload_stacked_exps_ff(*dev1, *dm.up, E, dm.total_ff, dm.exp_in_dim, sh1.moe_ffn_start, mf1, false);
                if (!u1) return u1.status();
                lw1.moe_up_exps = std::move(*u1);
                auto d0 = tp2_upload_stacked_exps_ff(*dev0, *dm.down, E, dm.total_ff, dm.exp_in_dim, sh0.moe_ffn_start, mf0, true);
                if (!d0) return d0.status();
                lw0.moe_down_exps = std::move(*d0);
                auto d1 = tp2_upload_stacked_exps_ff(*dev1, *dm.down, E, dm.total_ff, dm.exp_in_dim, sh1.moe_ffn_start, mf1, true);
                if (!d1) return d1.status();
                lw1.moe_down_exps = std::move(*d1);
            }
            SI_LOG_INFO("TP=2 Memory Regime 1 (All-in-VRAM): 100%% of %zu MoE layers FF-split across 2 GPUs (%.2f + %.2f GiB VRAM)",
                        deferred_moe.size(),
                        static_cast<double>(half0_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<double>(half1_total_bytes) / (1024.0 * 1024.0 * 1024.0));
        } else {
            // Regime 2: Full-RAM host experts (zero-copy owned_buffers) + Synchronized 2-GPU Half-Width Hot-VRAM Caches!
            auto retain_owned_ram_ptr = [&](const WeightTensor& wt) -> const uint8_t* {
                if (!wt.data || wt.nbytes == 0) return nullptr;
                const auto* p_raw = static_cast<const uint8_t*>(wt.data);
                for (const auto& sp : archive.owned_buffers) {
                    if (!sp || sp->empty()) continue;
                    const uint8_t* beg = sp->data();
                    if (p_raw >= beg && p_raw + wt.nbytes <= beg + sp->size()) {
                        if (std::find(ram_shared_bufs_.begin(), ram_shared_bufs_.end(), sp) == ram_shared_bufs_.end()) {
                            ram_shared_bufs_.push_back(sp);
                        }
                        return p_raw;
                    }
                }
                return nullptr;
            };
            auto preload_ram = [&](const WeightTensor& wt) -> const uint8_t* {
                if (const uint8_t* p = retain_owned_ram_ptr(wt)) return p;
                auto buf = std::make_unique_for_overwrite<uint8_t[]>(wt.nbytes);
                std::memcpy(buf.get(), wt.data, wt.nbytes);
                const uint8_t* p = buf.get();
                ram_full_bufs_.push_back(std::move(buf));
                return p;
            };

            const auto& d0 = deferred_moe[0];
            const bool gated = (d0.gate != nullptr);
            const std::size_t g0_eb = gated ? (static_cast<std::size_t>(mf0) * dtype_nbytes(d0.gate->dtype, d0.exp_in_dim)) : 0u;
            const std::size_t u0_eb = static_cast<std::size_t>(mf0) * dtype_nbytes(d0.up->dtype, d0.exp_in_dim);
            const std::size_t d0_eb = static_cast<std::size_t>(d0.exp_in_dim) * dtype_nbytes(d0.down->dtype, mf0);
            const std::size_t g1_eb = gated ? (static_cast<std::size_t>(mf1) * dtype_nbytes(d0.gate->dtype, d0.exp_in_dim)) : 0u;
            const std::size_t u1_eb = static_cast<std::size_t>(mf1) * dtype_nbytes(d0.up->dtype, d0.exp_in_dim);
            const std::size_t d1_eb = static_cast<std::size_t>(d0.exp_in_dim) * dtype_nbytes(d0.down->dtype, mf1);
            // Regime 2 consumes all remaining VRAM; reserve enough headroom per GPU for
            // chunked prefill scratch (512-token chunks), MTP buffers, and HIP graph pools.
            uint64_t cache_reserve = 640ULL * 1024ULL * 1024ULL;
            if (const char* env_res = std::getenv("SI_VRAM_RESERVE_MIB")) {
                const long mb = std::strtol(env_res, nullptr, 10);
                if (mb >= 128) cache_reserve = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
            }
            const uint64_t slot0_b = g0_eb + u0_eb + d0_eb;
            const uint64_t slot1_b = g1_eb + u1_eb + d1_eb;
            const uint64_t max_s0 = (free0 > cache_reserve + slot0_b) ? ((free0 - cache_reserve) / slot0_b) : 0u;
            const uint64_t max_s1 = (free1 > cache_reserve + slot1_b) ? ((free1 - cache_reserve) / slot1_b) : 0u;
            const uint64_t total_slots = static_cast<uint64_t>(deferred_moe.size()) * E;
            uint64_t cap = std::min({max_s0, max_s1, total_slots});
            if (const char* env_slots = std::getenv("SI_GPU_EXP_CACHE_SLOTS")) {
                const long v = std::strtol(env_slots, nullptr, 10);
                if (v > 0) cap = std::min<uint64_t>(cap, static_cast<uint64_t>(v));
            }

            if (cap >= 2u) {
                for (int r = 0; r < 2; ++r) {
                    Device* rd = devs[r];
                    const uint32_t mf = (r == 0) ? mf0 : mf1;
                    const std::size_t g_eb = (r == 0) ? g0_eb : g1_eb;
                    const std::size_t u_eb = (r == 0) ? u0_eb : u1_eb;
                    const std::size_t d_eb = (r == 0) ? d0_eb : d1_eb;
                    auto& gc = gpu_exp_caches_[rd];
                    gc.dev = rd;
                    if (gated) {
                        auto gb = rd->allocate(static_cast<std::size_t>(cap) * g_eb, MemDomain::DeviceLocal);
                        if (!gb) return gb.status();
                        gc.gate_buf = std::move(*gb);
                    }
                    auto ub = rd->allocate(static_cast<std::size_t>(cap) * u_eb, MemDomain::DeviceLocal);
                    if (!ub) return ub.status();
                    auto db = rd->allocate(static_cast<std::size_t>(cap) * d_eb, MemDomain::DeviceLocal);
                    if (!db) return db.status();
                    gc.up_buf = std::move(*ub);
                    gc.down_buf = std::move(*db);
                    gc.is_gated = gated;
                    gc.gate_dtype = gated ? d0.gate->dtype : d0.up->dtype;
                    gc.up_dtype = d0.up->dtype;
                    gc.down_dtype = d0.down->dtype;
                    gc.capacity = static_cast<uint32_t>(cap);
                    gc.used = 0u;
                    gc.clock_hand = 0u;
                    gc.num_layers = cfg_.num_layers;
                    gc.num_experts = E;
                    gc.split_mxfp4 = (!gated && d0.up->dtype == DType::MXFP4 && d0.down->dtype == DType::MXFP4 &&
                                      !std::getenv("SI_NO_SPLIT_MXFP4") && !std::getenv("SI_ZC_MOE") &&
                                      d0.exp_in_dim <= 1024u && mf <= 2048u &&
                                      (d0.exp_in_dim & 31u) == 0u && (mf & 31u) == 0u);
                    gc.lat_dim = d0.exp_in_dim;
                    gc.ff_dim = mf;
                    gc.gate_exp_bytes = g_eb;
                    gc.up_exp_bytes = u_eb;
                    gc.dn_exp_bytes = d_eb;
                    gc.slots.resize(gc.capacity);
                    gc.slot_map.assign(static_cast<std::size_t>(cfg_.num_layers) * E, -1);
                    gc.hit_counts.assign(static_cast<std::size_t>(cfg_.num_layers) * E, 0u);
                }
            }

            uint64_t ram_bytes = 0;
            for (const auto& dm : deferred_moe) {
                auto& lw0 = layers_[dm.layer_idx];
                const uint8_t* p_gt = dm.gate ? preload_ram(*dm.gate) : nullptr;
                const uint8_t* p_up = preload_ram(*dm.up);
                const uint8_t* p_dn = preload_ram(*dm.down);
                if (dm.gate) {
                    const std::size_t rb = dtype_nbytes(dm.gate->dtype, dm.exp_in_dim);
                    lw0.host_moe_gate_exps = {p_gt, dm.gate->dtype, rb, static_cast<std::size_t>(dm.total_ff) * rb, true};
                    ram_bytes += dm.gate->nbytes;
                }
                const std::size_t up_rb = dtype_nbytes(dm.up->dtype, dm.exp_in_dim);
                const std::size_t dn_rb = dtype_nbytes(dm.down->dtype, dm.total_ff);
                lw0.host_moe_up_exps   = {p_up, dm.up->dtype,   up_rb, static_cast<std::size_t>(dm.total_ff) * up_rb, true};
                lw0.host_moe_down_exps = {p_dn, dm.down->dtype, dn_rb, static_cast<std::size_t>(dm.exp_in_dim) * dn_rb, true};
                ram_bytes += dm.up->nbytes + dm.down->nbytes;
            }

            // Pre-populate synchronized 2-GPU VRAM caches sorted by router bias (hottest experts in VRAM on Token #1!)
            // with multi-threaded MXFP4 split packing!
            extern ThreadPool& tp2_moe_ram_pool_ref();
            GpuExpertCache* gc0 = gpu_cache_for(dev0);
            GpuExpertCache* gc1 = gpu_cache_for(dev1);
            if (gc0 && gc1 && !std::getenv("SI_NO_PREPOP_VRAM_CACHE")) {
                const uint32_t n_dm = static_cast<uint32_t>(deferred_moe.size());
                const uint32_t base_per_layer = gc0->capacity / n_dm;
                const uint32_t rem_slots      = gc0->capacity % n_dm;
                Stream& s0 = dev0->default_stream();
                Stream& s1 = dev1->default_stream();
                const std::size_t up_src_rb = dtype_nbytes(DType::MXFP4, gc0->lat_dim);
                const std::size_t dn_src_rb = dtype_nbytes(DType::MXFP4, d0.total_ff);
                constexpr uint32_t kBatch = 32u;
                std::vector<uint8_t> up_b0(static_cast<std::size_t>(kBatch) * gc0->up_exp_bytes);
                std::vector<uint8_t> up_b1(static_cast<std::size_t>(kBatch) * gc1->up_exp_bytes);
                std::vector<uint8_t> dn_b0(static_cast<std::size_t>(kBatch) * gc0->dn_exp_bytes);
                std::vector<uint8_t> dn_b1(static_cast<std::size_t>(kBatch) * gc1->dn_exp_bytes);
                std::vector<uint32_t> order(E);
                bool sorted_by_bias = false;
                for (uint32_t dmi = 0u; dmi < n_dm; ++dmi) {
                    const auto& dm = deferred_moe[dmi];
                    const auto& lw0 = layers_[dm.layer_idx];
                    const uint32_t per_layer = std::min<uint32_t>(E, base_per_layer + (dmi < rem_slots ? 1u : 0u));
                    for (uint32_t e = 0u; e < E; ++e) order[e] = e;
                    if (lw0.moe_exp_probs_b_host.size() >= E && !std::getenv("SI_NO_BIAS_SORT_PREPOP")) {
                        const float* bp = lw0.moe_exp_probs_b_host.data();
                        std::sort(order.begin(), order.end(), [bp](uint32_t a, uint32_t b) {
                            return bp[a] > bp[b];
                        });
                        sorted_by_bias = true;
                    }
                    uint32_t idx = 0u;
                    while (idx < per_layer && gc0->used < gc0->capacity) {
                        const uint32_t cnt = std::min<uint32_t>({kBatch, per_layer - idx, gc0->capacity - gc0->used});
                        const uint32_t slot0 = gc0->used;
                        if (gc0->split_mxfp4) {
                            tp2_moe_ram_pool_ref().parallel_for_static(cnt, [&](std::size_t bi, std::size_t ei) {
                                for (std::size_t j = bi; j < ei; ++j) {
                                    const uint32_t e = order[idx + static_cast<uint32_t>(j)];
                                    const uint8_t* up_e = lw0.host_moe_up_exps.data + static_cast<std::size_t>(e) * lw0.host_moe_up_exps.exp_bytes;
                                    const uint8_t* dn_e = lw0.host_moe_down_exps.data + static_cast<std::size_t>(e) * lw0.host_moe_down_exps.exp_bytes;
                                    tp2_pack_mxfp4_split(up_e, mf0, gc0->lat_dim, up_src_rb, 0u, up_b0.data() + j * gc0->up_exp_bytes);
                                    tp2_pack_mxfp4_split(up_e + gc0->up_exp_bytes, mf1, gc1->lat_dim, up_src_rb, 0u, up_b1.data() + j * gc1->up_exp_bytes);
                                    tp2_pack_mxfp4_split(dn_e, gc0->lat_dim, mf0, dn_src_rb, sh0.moe_ffn_start >> 5u, dn_b0.data() + j * gc0->dn_exp_bytes);
                                    tp2_pack_mxfp4_split(dn_e, gc1->lat_dim, mf1, dn_src_rb, sh1.moe_ffn_start >> 5u, dn_b1.data() + j * gc1->dn_exp_bytes);
                                }
                            });
                            (void)dev0->copy_to_device_async(s0, *gc0->up_buf, static_cast<std::size_t>(slot0) * gc0->up_exp_bytes,
                                                             up_b0.data(), static_cast<std::size_t>(cnt) * gc0->up_exp_bytes);
                            (void)dev1->copy_to_device_async(s1, *gc1->up_buf, static_cast<std::size_t>(slot0) * gc1->up_exp_bytes,
                                                             up_b1.data(), static_cast<std::size_t>(cnt) * gc1->up_exp_bytes);
                            (void)dev0->copy_to_device_async(s0, *gc0->down_buf, static_cast<std::size_t>(slot0) * gc0->dn_exp_bytes,
                                                             dn_b0.data(), static_cast<std::size_t>(cnt) * gc0->dn_exp_bytes);
                            (void)dev1->copy_to_device_async(s1, *gc1->down_buf, static_cast<std::size_t>(slot0) * gc1->dn_exp_bytes,
                                                             dn_b1.data(), static_cast<std::size_t>(cnt) * gc1->dn_exp_bytes);
                            (void)dev0->synchronize();
                            (void)dev1->synchronize();
                            for (uint32_t j = 0u; j < cnt; ++j) {
                                const uint32_t e = order[idx + j];
                                const uint32_t slot = slot0 + j;
                                gc0->slots[slot] = {dm.layer_idx, e, 0u, true};
                                gc1->slots[slot] = {dm.layer_idx, e, 0u, true};
                                const std::size_t key = static_cast<std::size_t>(dm.layer_idx) * E + e;
                                gc0->slot_map[key] = static_cast<int32_t>(slot);
                                gc1->slot_map[key] = static_cast<int32_t>(slot);
                            }
                            gc0->used += cnt;
                            gc1->used = gc0->used;
                        } else {
                            for (uint32_t j = 0u; j < cnt; ++j) {
                                const uint32_t e = order[idx + j];
                                const uint32_t slot = gc0->used++;
                                gc1->used = gc0->used;
                                const uint8_t* up_e = lw0.host_moe_up_exps.data + static_cast<std::size_t>(e) * lw0.host_moe_up_exps.exp_bytes;
                                const uint8_t* dn_e = lw0.host_moe_down_exps.data + static_cast<std::size_t>(e) * lw0.host_moe_down_exps.exp_bytes;
                                if (gc0->is_gated && lw0.host_moe_gate_exps.valid()) {
                                    const uint8_t* gt_e = lw0.host_moe_gate_exps.data + static_cast<std::size_t>(e) * lw0.host_moe_gate_exps.exp_bytes;
                                    (void)dev0->copy_to_device_async(s0, *gc0->gate_buf, static_cast<std::size_t>(slot) * gc0->gate_exp_bytes,
                                                                     gt_e, gc0->gate_exp_bytes);
                                    (void)dev1->copy_to_device_async(s1, *gc1->gate_buf, static_cast<std::size_t>(slot) * gc1->gate_exp_bytes,
                                                                     gt_e + gc0->gate_exp_bytes, gc1->gate_exp_bytes);
                                }
                                (void)dev0->copy_to_device_async(s0, *gc0->up_buf, static_cast<std::size_t>(slot) * gc0->up_exp_bytes,
                                                                 up_e, gc0->up_exp_bytes);
                                (void)dev1->copy_to_device_async(s1, *gc1->up_buf, static_cast<std::size_t>(slot) * gc1->up_exp_bytes,
                                                                 up_e + gc0->up_exp_bytes, gc1->up_exp_bytes);
                                tp2_pack_single_down_slice(dn_e, gc0->down_dtype, gc0->lat_dim, dm.total_ff, sh0.moe_ffn_start, mf0, dn_b0.data());
                                tp2_pack_single_down_slice(dn_e, gc1->down_dtype, gc1->lat_dim, dm.total_ff, sh1.moe_ffn_start, mf1, dn_b1.data());
                                (void)dev0->copy_to_device_async(s0, *gc0->down_buf, static_cast<std::size_t>(slot) * gc0->dn_exp_bytes,
                                                                 dn_b0.data(), gc0->dn_exp_bytes);
                                (void)dev1->copy_to_device_async(s1, *gc1->down_buf, static_cast<std::size_t>(slot) * gc1->dn_exp_bytes,
                                                                 dn_b1.data(), gc1->dn_exp_bytes);
                                gc0->slots[slot] = {dm.layer_idx, e, 0u, true};
                                gc1->slots[slot] = {dm.layer_idx, e, 0u, true};
                                const std::size_t key = static_cast<std::size_t>(dm.layer_idx) * E + e;
                                gc0->slot_map[key] = static_cast<int32_t>(slot);
                                gc1->slot_map[key] = static_cast<int32_t>(slot);
                            }
                        }
                        idx += cnt;
                    }
                }
                (void)dev0->synchronize();
                (void)dev1->synchronize();
                if (sorted_by_bias) SI_LOG_INFO("TP=2 VRAM prepop sorted by router bias (moe_exp_probs_b)");
                const double vram_gib = static_cast<double>(gc0->capacity) * static_cast<double>(slot0_b + slot1_b) / (1024.0 * 1024.0 * 1024.0);
                SI_LOG_INFO("TP=2 Memory Regime 2 (Full-RAM + Synchronized 2-GPU Hot-VRAM): Tier1 VRAM=%u/%u paired half-slots across 2 GPUs (%.2f GiB), Full RAM=%.2f GiB across %zu MoE layers (0 NVMe I/O)",
                            gc0->used, gc0->capacity, vram_gib,
                            static_cast<double>(ram_bytes) / (1024.0 * 1024.0 * 1024.0), deferred_moe.size());

                // Zero-Copy GPU-Mapped Pinned Host Pool for remaining cold MXFP4 experts (eliminates ALL D2H/CPU syncs & enables HIP Graph!)
                if (!gated && d0.up->dtype == DType::MXFP4 && d0.down->dtype == DType::MXFP4 &&
                    dev0->info().kind != DeviceKind::Cpu && std::getenv("SI_ZC_MOE")) {
                    const uint64_t cold_total = total_slots - gc0->used;
                    const uint64_t cold_alloc = std::max<uint64_t>(1u, cold_total);
                    bool zc_ok = true;
                    for (int r = 0; r < 2; ++r) {
                        const std::size_t u_eb = (r == 0) ? u0_eb : u1_eb;
                        const std::size_t d_eb = (r == 0) ? d0_eb : d1_eb;
                        auto hub = devs[r]->allocate(static_cast<std::size_t>(cold_alloc) * u_eb, MemDomain::HostPinned);
                        auto hdb = devs[r]->allocate(static_cast<std::size_t>(cold_alloc) * d_eb, MemDomain::HostPinned);
                        if (!hub || !hdb || !(*hub)->host_ptr() || !(*hdb)->host_ptr()) {
                            zc_ok = false;
                            break;
                        }
                        zc_host_up_buf_[r]   = std::move(*hub);
                        zc_host_down_buf_[r] = std::move(*hdb);
                    }
                    if (zc_ok) {
                        auto* up_dst0 = static_cast<uint8_t*>(zc_host_up_buf_[0]->host_ptr());
                        auto* dn_dst0 = static_cast<uint8_t*>(zc_host_down_buf_[0]->host_ptr());
                        auto* up_dst1 = static_cast<uint8_t*>(zc_host_up_buf_[1]->host_ptr());
                        auto* dn_dst1 = static_cast<uint8_t*>(zc_host_down_buf_[1]->host_ptr());
                        struct ColdItem { uint32_t layer_idx; uint32_t eid; uint32_t hslot; uint32_t total_ff; };
                        std::vector<ColdItem> cold_items;
                        cold_items.reserve(static_cast<std::size_t>(cold_total));
                        std::vector<std::vector<int32_t>> layer_sms(deferred_moe.size(), std::vector<int32_t>(E, -1));
                        uint32_t next_hslot = 0u;
                        for (std::size_t di = 0; di < deferred_moe.size(); ++di) {
                            const auto& dm = deferred_moe[di];
                            for (uint32_t e = 0u; e < E; ++e) {
                                const int32_t vs = gc0->slot_map[static_cast<std::size_t>(dm.layer_idx) * E + e];
                                if (vs >= 0) {
                                    layer_sms[di][e] = vs;
                                } else {
                                    const uint32_t hs = next_hslot++;
                                    layer_sms[di][e] = -static_cast<int32_t>(hs) - 1;
                                    cold_items.push_back({dm.layer_idx, e, hs, dm.total_ff});
                                }
                            }
                        }
                        static ThreadPool zc_pack_pool;
                        zc_pack_pool.parallel_for(cold_items.size(), [&](std::size_t b, std::size_t e) {
                            for (std::size_t i = b; i < e; ++i) {
                                const auto& ci = cold_items[i];
                                const auto& lw0 = layers_[ci.layer_idx];
                                const uint8_t* up_e = lw0.host_moe_up_exps.data + static_cast<std::size_t>(ci.eid) * lw0.host_moe_up_exps.exp_bytes;
                                const uint8_t* dn_e = lw0.host_moe_down_exps.data + static_cast<std::size_t>(ci.eid) * lw0.host_moe_down_exps.exp_bytes;
                                std::memcpy(up_dst0 + static_cast<std::size_t>(ci.hslot) * u0_eb, up_e, u0_eb);
                                std::memcpy(up_dst1 + static_cast<std::size_t>(ci.hslot) * u1_eb, up_e + u0_eb, u1_eb);
                                tp2_pack_single_down_slice(dn_e, gc0->down_dtype, gc0->lat_dim, ci.total_ff, sh0.moe_ffn_start, mf0,
                                                           dn_dst0 + static_cast<std::size_t>(ci.hslot) * d0_eb);
                                tp2_pack_single_down_slice(dn_e, gc1->down_dtype, gc1->lat_dim, ci.total_ff, sh1.moe_ffn_start, mf1,
                                                           dn_dst1 + static_cast<std::size_t>(ci.hslot) * d1_eb);
                            }
                        });
                        for (std::size_t di = 0; di < deferred_moe.size(); ++di) {
                            const uint32_t li = deferred_moe[di].layer_idx;
                            const std::size_t sm_b = static_cast<std::size_t>(E) * sizeof(int32_t);
                            for (int r = 0; r < 2; ++r) {
                                auto smb = devs[r]->allocate(sm_b, MemDomain::DeviceLocal);
                                if (!smb) return smb.status();
                                Status cst = devs[r]->copy_to_device(**smb, 0, layer_sms[di].data(), sm_b);
                                if (!cst) return cst;
                                auto& lw = (r == 0) ? layers_[li] : tp_peer_layers_[li];
                                lw.zc_moe_slot_map = std::move(*smb);
                            }
                        }
                        tp_zc_moe_active_ = true;
                        SI_LOG_INFO("TP=2 Zero-Copy GPU-Mapped MoE enabled: %u VRAM slots (%.1f%%) + %u zero-copy PCIe host slots (%.2f GiB pinned, 0 CPU syncs!)",
                                    gc0->used, 100.0 * static_cast<double>(gc0->used) / static_cast<double>(total_slots),
                                    next_hslot,
                                    static_cast<double>(next_hslot) * static_cast<double>(slot0_b + slot1_b) / (1024.0 * 1024.0 * 1024.0));
                    } else {
                        zc_host_up_buf_[0].reset(); zc_host_up_buf_[1].reset();
                        zc_host_down_buf_[0].reset(); zc_host_down_buf_[1].reset();
                    }
                } else if (!gated && d0.up->dtype == DType::MXFP4 && d0.down->dtype == DType::MXFP4 &&
                           dev0->info().kind != DeviceKind::Cpu && !std::getenv("SI_NO_CPUTAIL")) {
                    const uint32_t n_ml = static_cast<uint32_t>(deferred_moe.size());
                    auto rb = dev0->allocate(static_cast<std::size_t>(n_ml) * sizeof(CpuTailLayerSlot), MemDomain::HostPinned);
                    auto sb = dev0->allocate(static_cast<std::size_t>(n_ml) * 2u * sizeof(uint32_t), MemDomain::DeviceLocal);
                    auto hb = dev0->allocate(static_cast<std::size_t>(cfg_.num_layers) * E * sizeof(uint32_t), MemDomain::HostPinned);
                    if (rb && sb && hb && (*rb)->host_ptr() && (*hb)->host_ptr()) {
                        std::memset((*rb)->host_ptr(), 0, static_cast<std::size_t>(n_ml) * sizeof(CpuTailLayerSlot));
                        std::memset((*hb)->host_ptr(), 0, static_cast<std::size_t>(cfg_.num_layers) * E * sizeof(uint32_t));
                        (void)dev0->fill_zero(s0, **sb, 0, static_cast<std::size_t>(n_ml) * 2u * sizeof(uint32_t));
                        cputail_ring_buf_ = std::move(*rb);
                        cputail_dseq_buf_ = std::move(*sb);
                        cputail_hits_buf_ = std::move(*hb);
                        cputail_last_hits_.assign(static_cast<std::size_t>(cfg_.num_layers) * E, 0u);
                        cputail_cpu_miss_hits_.assign(static_cast<std::size_t>(cfg_.num_layers) * E, 0u);
                        cputail_hits_sync_step_ = 0u;
                        cputail_moe_layers_.clear();
                        cputail_moe_layers_.reserve(n_ml);
                        cputail_lat_dim_  = gc0->lat_dim;
                        cputail_total_ff_ = mf0 + mf1;
                        bool sm_ok = true;
                        for (uint32_t di = 0u; di < n_ml; ++di) {
                            const uint32_t li = deferred_moe[di].layer_idx;
                            cputail_moe_layers_.push_back(li);
                            layers_[li].moe_layer_ordinal = di;
                            tp_peer_layers_[li].moe_layer_ordinal = di;
                            std::vector<int32_t> lsm(E, -1);
                            for (uint32_t e = 0u; e < E; ++e) {
                                lsm[e] = gc0->slot_map[static_cast<std::size_t>(li) * E + e];
                            }
                            const std::size_t sm_b = static_cast<std::size_t>(E) * sizeof(int32_t);
                            for (int r = 0; r < 2; ++r) {
                                auto smb = devs[r]->allocate(sm_b, MemDomain::DeviceLocal);
                                if (!smb || !devs[r]->copy_to_device(**smb, 0, lsm.data(), sm_b).is_ok()) {
                                    sm_ok = false; break;
                                }
                                auto& lw = (r == 0) ? layers_[li] : tp_peer_layers_[li];
                                lw.zc_moe_slot_map = std::move(*smb);
                            }
                            if (!sm_ok) break;
                        }
                        if (sm_ok) {
                            (void)dev0->synchronize();
                            (void)dev1->synchronize();
                            tp_cputail_active_ = true;
                            SI_LOG_INFO("TP=2 Zero-Sync GPU-Driven CPU Tail enabled: %u VRAM slots (%.1f%%) + %u-layer mapped mailbox (%.2f MiB, 0 d2h syncs, HIP Graph ready!)",
                                        gc0->used, 100.0 * static_cast<double>(gc0->used) / static_cast<double>(total_slots),
                                        n_ml, static_cast<double>(n_ml * sizeof(CpuTailLayerSlot)) / (1024.0 * 1024.0));
                        } else {
                            cputail_ring_buf_.reset();
                            cputail_dseq_buf_.reset();
                            cputail_hits_buf_.reset();
                        }
                    }
                }
            }
        }
    }

    ple_layer_count_ = 0u;
    bool has_host_moe = false;
    for (const auto& lw : layers_) {
        if (lw.ple.active) ++ple_layer_count_;
        if (!tp_zc_moe_active_ && !tp_cputail_active_ && lw.host_moe_up_exps.valid()) has_host_moe = true;
    }
    tp2_graph_eligible_ = !has_host_moe && (ple_layer_count_ <= 1u) &&
                          dev0->supports_decode_graph() && dev1->supports_decode_graph() &&
                          (host_tok_embd_.valid() || tp_peer_token_embd_.buf != nullptr);
    SI_LOG_INFO("TP=2 decode graph eligibility: eligible=%d has_host_moe=%d ple_layers=%u dev0_g=%d dev1_g=%d host_emb=%d peer_emb=%d",
                int(tp2_graph_eligible_), int(has_host_moe), ple_layer_count_,
                int(dev0->supports_decode_graph()), int(dev1->supports_decode_graph()),
                int(host_tok_embd_.valid()), int(tp_peer_token_embd_.buf != nullptr));
    (void)tp2_query_host_avail_bytes();
    return Status::ok();
}

// ============================================================================
// 2. Synchronized 2-GPU Hot-Expert Promotion (TP=2 Regime 2)
// ============================================================================
ThreadPool& tp2_moe_ram_pool_ref();
bool TransformerModel::promote_gpu_expert_tp2(uint32_t layer_idx, uint32_t eid,
                                              const HostStackedExps& host_gate,
                                              const HostStackedExps& host_up,
                                              const HostStackedExps& host_dn,
                                              bool use_bg_stream) {
    Device* dev0 = plan_.layers[0].tp_shards[0].device;
    Device* dev1 = tp_peer_dev_;
    GpuExpertCache* gc0 = gpu_cache_for(dev0);
    GpuExpertCache* gc1 = gpu_cache_for(dev1);
    if (!gc0 || !gc1) return false;
    const std::size_t key = static_cast<std::size_t>(layer_idx) * gc0->num_experts + eid;
    if (gc0->slot_map[key] >= 0) return true;

    const auto& sh0 = plan_.layers[0].tp_shards[0];
    const auto& sh1 = plan_.layers[0].tp_shards[1];
    const uint32_t total_ff = sh0.moe_ffn_count + sh1.moe_ffn_count;

    uint32_t slot = 0u;
    if (gc0->used < gc0->capacity) {
        slot = gc0->used++;
        gc1->used = gc0->used;
    } else {
        const uint32_t cand_hits = gc0->hit_counts[key];
        uint32_t best_slot = gc0->clock_hand;
        uint32_t best_score = std::numeric_limits<uint32_t>::max();
        const uint32_t max_probe = std::min<uint32_t>(gc0->capacity, 64u);
        uint32_t h = gc0->clock_hand;
        bool found = false;
        for (uint32_t p = 0; p < max_probe; ++p) {
            auto& sm = gc0->slots[h];
            if (sm.valid && sm.layer != layer_idx) {
                const std::size_t vkey = static_cast<std::size_t>(sm.layer) * gc0->num_experts + sm.eid;
                const uint32_t vhits = gc0->hit_counts[vkey];
                const uint32_t score = vhits + static_cast<uint32_t>(sm.clock_ref) * 2u;
                if (sm.clock_ref > 0u) --sm.clock_ref;
                if (score < best_score) {
                    best_score = score;
                    best_slot = h;
                    found = true;
                    if (score == 0u) { h = (h + 1u) % gc0->capacity; break; }
                }
            }
            h = (h + 1u) % gc0->capacity;
        }
        gc0->clock_hand = h;
        gc1->clock_hand = h;
        if (!found) return false;
        const auto& vsm = gc0->slots[best_slot];
        const uint32_t vlayer = vsm.layer;
        const uint32_t veid   = vsm.eid;
        const std::size_t vkey = static_cast<std::size_t>(vlayer) * gc0->num_experts + veid;
        if (cand_hits < gc0->hit_counts[vkey]) return false;
        slot = best_slot;
        gc0->slot_map[vkey] = -1;
        gc1->slot_map[vkey] = -1;
        ++gc0->total_evictions;
        ++gc1->total_evictions;
        // Lazily allocate HostPinned staging rings so hipMemcpyAsync never stalls on pageable/stack memory!
        if (!promo_slot_pin_[0]) {
            auto p0 = dev0->allocate(static_cast<std::size_t>(kPromoRingSlots) * 2u * sizeof(int32_t), MemDomain::HostPinned);
            auto p1 = dev1->allocate(static_cast<std::size_t>(kPromoRingSlots) * 2u * sizeof(int32_t), MemDomain::HostPinned);
            if (p0 && p1) { promo_slot_pin_[0] = std::move(*p0); promo_slot_pin_[1] = std::move(*p1); }
        }
        if (tp_cputail_active_ && layers_[vlayer].zc_moe_slot_map && tp_peer_layers_[vlayer].zc_moe_slot_map) {
            const std::size_t voff = static_cast<std::size_t>(veid) * sizeof(int32_t);
            const int32_t neg1 = -1;
            if (use_bg_stream) {
                (void)dev0->copy_to_device_bg(*layers_[vlayer].zc_moe_slot_map, voff, &neg1, sizeof(int32_t));
                (void)dev1->copy_to_device_bg(*tp_peer_layers_[vlayer].zc_moe_slot_map, voff, &neg1, sizeof(int32_t));
            } else {
                (void)dev0->copy_to_device_async(dev0->default_stream(), *layers_[vlayer].zc_moe_slot_map, voff, &neg1, sizeof(int32_t));
                (void)dev1->copy_to_device_async(dev1->default_stream(), *tp_peer_layers_[vlayer].zc_moe_slot_map, voff, &neg1, sizeof(int32_t));
            }
        }
    }

    Stream& s0 = dev0->default_stream();
    Stream& s1 = dev1->default_stream();
    if (!use_bg_stream && promo_ring_epoch_used_ >= kPromoRingSlots) {
        (void)s0.synchronize();
        (void)s1.synchronize();
        promo_ring_epoch_used_ = 0u;
    }
    const uint32_t ridx = promo_ring_idx_++ % kPromoRingSlots;
    ++promo_ring_epoch_used_;

    const uint8_t* up_e = host_up.data + static_cast<std::size_t>(eid) * host_up.exp_bytes;
    const uint8_t* dn_e = host_dn.data + static_cast<std::size_t>(eid) * host_dn.exp_bytes;
    auto h2d = [&](Device* d, Stream& s, Buffer& dst, std::size_t off, const void* src, std::size_t bytes, bool is_pin = false) -> bool {
        return use_bg_stream ? d->copy_to_device_bg(dst, off, src, bytes, is_pin).is_ok()
                             : d->copy_to_device_async(s, dst, off, src, bytes).is_ok();
    };

    if (gc0->is_gated && host_gate.valid()) {
        const uint8_t* gt_e = host_gate.data + static_cast<std::size_t>(eid) * host_gate.exp_bytes;
        if (!h2d(dev0, s0, *gc0->gate_buf, static_cast<std::size_t>(slot) * gc0->gate_exp_bytes, gt_e, gc0->gate_exp_bytes) ||
            !h2d(dev1, s1, *gc1->gate_buf, static_cast<std::size_t>(slot) * gc1->gate_exp_bytes, gt_e + gc0->gate_exp_bytes, gc1->gate_exp_bytes)) {
            return false;
        }
    }
    if (true) {
        // Pack directly into coherent HostPinned staging ring (0 intermediate single-threaded memcpy in copy_to_device_bg!)
        static thread_local std::vector<uint8_t> up_tmp0, up_tmp1, dn_tmp0, dn_tmp1;
        const std::size_t up_need = static_cast<std::size_t>(kPromoRingSlots) * gc0->up_exp_bytes;
        const std::size_t dn_need = static_cast<std::size_t>(kPromoRingSlots) * gc0->dn_exp_bytes;
        if (use_bg_stream && gc0->split_mxfp4 && gc0->up_exp_bytes == gc1->up_exp_bytes && gc0->dn_exp_bytes == gc1->dn_exp_bytes) {
            if (!promo_up_pin_[0] || promo_up_pin_[0]->size_bytes() < up_need) {
                auto p0 = dev0->allocate(up_need, MemDomain::HostPinned);
                auto p1 = dev1->allocate(up_need, MemDomain::HostPinned);
                if (p0 && p1) { promo_up_pin_[0] = std::move(*p0); promo_up_pin_[1] = std::move(*p1); }
            }
            if (!promo_dn_pin_[0] || promo_dn_pin_[0]->size_bytes() < dn_need) {
                auto p0 = dev0->allocate(dn_need, MemDomain::HostPinned);
                auto p1 = dev1->allocate(dn_need, MemDomain::HostPinned);
                if (p0 && p1) { promo_dn_pin_[0] = std::move(*p0); promo_dn_pin_[1] = std::move(*p1); }
            }
        }
        const bool use_direct_pin = use_bg_stream && gc0->split_mxfp4 &&
                                    promo_up_pin_[0] && promo_up_pin_[1] && promo_dn_pin_[0] && promo_dn_pin_[1] &&
                                    promo_up_pin_[0]->host_ptr() && promo_dn_pin_[0]->host_ptr();
        const uint8_t* up0_src = up_e;
        const uint8_t* up1_src = up_e + gc0->up_exp_bytes;
        uint8_t* d0d = nullptr;
        uint8_t* d1d = nullptr;
        if (use_direct_pin) {
            d0d = static_cast<uint8_t*>(promo_dn_pin_[0]->host_ptr()) + static_cast<std::size_t>(ridx) * gc0->dn_exp_bytes;
            d1d = static_cast<uint8_t*>(promo_dn_pin_[1]->host_ptr()) + static_cast<std::size_t>(ridx) * gc1->dn_exp_bytes;
        } else {
            dn_tmp0.resize(gc0->dn_exp_bytes);
            dn_tmp1.resize(gc1->dn_exp_bytes);
            d0d = dn_tmp0.data();
            d1d = dn_tmp1.data();
        }
        if (gc0->split_mxfp4) {
            uint8_t* u0d = nullptr;
            uint8_t* u1d = nullptr;
            if (use_direct_pin) {
                u0d = static_cast<uint8_t*>(promo_up_pin_[0]->host_ptr()) + static_cast<std::size_t>(ridx) * gc0->up_exp_bytes;
                u1d = static_cast<uint8_t*>(promo_up_pin_[1]->host_ptr()) + static_cast<std::size_t>(ridx) * gc1->up_exp_bytes;
            } else {
                up_tmp0.resize(gc0->up_exp_bytes);
                up_tmp1.resize(gc1->up_exp_bytes);
                u0d = up_tmp0.data();
                u1d = up_tmp1.data();
            }
            const std::size_t up_src_rb = dtype_nbytes(DType::MXFP4, gc0->lat_dim);
            const std::size_t dn_src_rb = dtype_nbytes(DType::MXFP4, total_ff);
            const uint32_t lat_d = gc0->lat_dim;
            const uint32_t mf0_c = sh0.moe_ffn_count, mf1_c = sh1.moe_ffn_count;
            const uint32_t s0_b = sh0.moe_ffn_start >> 5u, s1_b = sh1.moe_ffn_start >> 5u;
            const uint8_t* up1_e = up_e + gc0->up_exp_bytes;
            const uint32_t chunks = 16u;
            tp2_moe_ram_pool_ref().parallel_for_static(chunks, [&](std::size_t b, std::size_t e) {
                const uint32_t nb_u = lat_d >> 5u;
                const std::size_t nib_u = static_cast<std::size_t>(lat_d >> 1u);
                const uint32_t nb_d0 = mf0_c >> 5u;
                const std::size_t nib_d0 = static_cast<std::size_t>(mf0_c >> 1u);
                for (std::size_t ci = b; ci < e; ++ci) {
                    const uint32_t r0_u = (mf0_c * static_cast<uint32_t>(ci)) / chunks;
                    const uint32_t r1_u = (mf0_c * static_cast<uint32_t>(ci + 1u)) / chunks;
                    for (uint32_t r = r0_u; r < r1_u; ++r) {
                        const uint8_t* su0 = up_e  + static_cast<std::size_t>(r) * up_src_rb;
                        const uint8_t* su1 = up1_e + static_cast<std::size_t>(r) * up_src_rb;
                        uint8_t* du0 = u0d + static_cast<std::size_t>(r) * nib_u;
                        uint8_t* ds0 = u0d + static_cast<std::size_t>(mf0_c) * nib_u + static_cast<std::size_t>(r) * nb_u;
                        uint8_t* du1 = u1d + static_cast<std::size_t>(r) * nib_u;
                        uint8_t* ds1 = u1d + static_cast<std::size_t>(mf1_c) * nib_u + static_cast<std::size_t>(r) * nb_u;
                        for (uint32_t k = 0u; k < nb_u; ++k) {
                            ds0[k] = su0[k * 17u]; std::memcpy(du0 + k * 16u, su0 + k * 17u + 1u, 16u);
                            ds1[k] = su1[k * 17u]; std::memcpy(du1 + k * 16u, su1 + k * 17u + 1u, 16u);
                        }
                    }
                    const uint32_t r0_d = (lat_d * static_cast<uint32_t>(ci)) / chunks;
                    const uint32_t r1_d = (lat_d * static_cast<uint32_t>(ci + 1u)) / chunks;
                    for (uint32_t r = r0_d; r < r1_d; ++r) {
                        const uint8_t* sd0 = dn_e + static_cast<std::size_t>(r) * dn_src_rb + static_cast<std::size_t>(s0_b) * 17u;
                        const uint8_t* sd1 = dn_e + static_cast<std::size_t>(r) * dn_src_rb + static_cast<std::size_t>(s1_b) * 17u;
                        uint8_t* dd0 = d0d + static_cast<std::size_t>(r) * nib_d0;
                        uint8_t* sc0 = d0d + static_cast<std::size_t>(lat_d) * nib_d0 + static_cast<std::size_t>(r) * nb_d0;
                        uint8_t* dd1 = d1d + static_cast<std::size_t>(r) * nib_d0;
                        uint8_t* sc1 = d1d + static_cast<std::size_t>(lat_d) * nib_d0 + static_cast<std::size_t>(r) * nb_d0;
                        for (uint32_t k = 0u; k < nb_d0; ++k) {
                            sc0[k] = sd0[k * 17u]; std::memcpy(dd0 + k * 16u, sd0 + k * 17u + 1u, 16u);
                            sc1[k] = sd1[k * 17u]; std::memcpy(dd1 + k * 16u, sd1 + k * 17u + 1u, 16u);
                        }
                    }
                }
            });
            up0_src = u0d;
            up1_src = u1d;
        } else {
            tp2_pack_single_down_slice(dn_e, gc0->down_dtype, gc0->lat_dim, total_ff, sh0.moe_ffn_start, sh0.moe_ffn_count, d0d);
            tp2_pack_single_down_slice(dn_e, gc1->down_dtype, gc1->lat_dim, total_ff, sh1.moe_ffn_start, sh1.moe_ffn_count, d1d);
        }
        if (!h2d(dev0, s0, *gc0->up_buf, static_cast<std::size_t>(slot) * gc0->up_exp_bytes, up0_src, gc0->up_exp_bytes, use_direct_pin) ||
            !h2d(dev1, s1, *gc1->up_buf, static_cast<std::size_t>(slot) * gc1->up_exp_bytes, up1_src, gc1->up_exp_bytes, use_direct_pin) ||
            !h2d(dev0, s0, *gc0->down_buf, static_cast<std::size_t>(slot) * gc0->dn_exp_bytes, d0d, gc0->dn_exp_bytes, use_direct_pin) ||
            !h2d(dev1, s1, *gc1->down_buf, static_cast<std::size_t>(slot) * gc1->dn_exp_bytes, d1d, gc1->dn_exp_bytes, use_direct_pin)) {
            return false;
        }
    }

    gc0->slots[slot] = {layer_idx, eid, 2u, true};
    gc1->slots[slot] = {layer_idx, eid, 2u, true};
    gc0->slot_map[key] = static_cast<int32_t>(slot);
    gc1->slot_map[key] = static_cast<int32_t>(slot);
    if (tp_cputail_active_ && layers_[layer_idx].zc_moe_slot_map && tp_peer_layers_[layer_idx].zc_moe_slot_map) {
        const std::size_t eoff = static_cast<std::size_t>(eid) * sizeof(int32_t);
        const int32_t s32 = static_cast<int32_t>(slot);
        (void)h2d(dev0, s0, *layers_[layer_idx].zc_moe_slot_map, eoff, &s32, sizeof(int32_t));
        (void)h2d(dev1, s1, *tp_peer_layers_[layer_idx].zc_moe_slot_map, eoff, &s32, sizeof(int32_t));
    }
    ++stats_.moe_expert_promotions;
    return true;
}


} // namespace si
