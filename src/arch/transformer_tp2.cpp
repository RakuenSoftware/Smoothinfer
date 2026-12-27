#include "arch/transformer.h"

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
    for (const auto& name : names) {
        if (const auto* t = archive.find_tensor(name)) return t;
    }
    return nullptr;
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
    if (ranges.size() == 1) {
        const auto* base = static_cast<const uint8_t*>(wt.data) + ranges[0].first * rb;
        auto up = tp2_upload_raw_mode(dev, wt.dtype, base, total_rows, cols, mode, saved_bytes);
        if (up) up->tensor_scale *= wt.tensor_scale;
        return up;
    }
    std::vector<uint8_t> packed(static_cast<std::size_t>(total_rows) * rb);
    const auto* src = static_cast<const uint8_t*>(wt.data);
    std::size_t dst_off = 0;
    for (const auto& [rs, rc] : ranges) {
        const std::size_t bytes = static_cast<std::size_t>(rc) * rb;
        std::memcpy(packed.data() + dst_off, src + rs * rb, bytes);
        dst_off += bytes;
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

inline float tp2_fast_tanh_pos(float x) noexcept {
    if (x >= 10.0f) return 1.0f;
    const float e = std::exp(-2.0f * x);
    return (1.0f - e) / (1.0f + e);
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
        const WeightTensor* wt = tp2_find_any(archive, names);
        if (!wt) return false;
        std::size_t n = 1;
        for (int64_t d : wt->shape) n *= static_cast<std::size_t>(d);
        dst.resize(n);
        if (wt->dtype == DType::F32) {
            std::memcpy(dst.data(), wt->data, n * sizeof(float));
        } else if (wt->shape.size() >= 2) {
            const uint64_t cols = static_cast<uint64_t>(wt->shape.back());
            const uint64_t rows = n / cols;
            const std::size_t rb = dtype_nbytes(wt->dtype, static_cast<std::size_t>(cols));
            const auto* sb = static_cast<const uint8_t*>(wt->data);
            for (uint64_t r = 0; r < rows; ++r) {
                dequantize_row(wt->dtype, sb + r * rb, dst.data() + r * cols, static_cast<uint32_t>(cols));
            }
        } else {
            dequantize_row(wt->dtype, wt->data, dst.data(), static_cast<uint32_t>(n));
        }
        if (wt->tensor_scale != 1.0f) {
            for (float& v : dst) v *= wt->tensor_scale;
        }
        return true;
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
static ThreadPool& tp2_moe_ram_pool();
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
            tp2_moe_ram_pool().parallel_for_static(chunks, [&](std::size_t b, std::size_t e) {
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

static ThreadPool& tp2_moe_ram_pool();
ThreadPool& tp2_moe_ram_pool_ref() { return tp2_moe_ram_pool(); }
static ThreadPool& tp2_moe_ram_pool() {
    static ThreadPool pool([]() -> std::size_t {
        if (const char* env_t = std::getenv("SI_MOE_THREADS")) {
            const long v = std::strtol(env_t, nullptr, 10);
            if (v > 0) return static_cast<std::size_t>(v);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned phys = (hw >= 8u) ? (hw / 2u) : (hw > 0u ? hw : 4u);
        return std::max<std::size_t>(1u, std::min<std::size_t>(phys, 32u));
    }());
    return pool;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void tp2_wc_stream_copy_avx2(void* dst, const void* src, std::size_t bytes) noexcept {
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    std::size_t i = 0;
    while (i < bytes && (reinterpret_cast<std::uintptr_t>(s + i) & 31u) != 0u) {
        d[i] = s[i];
        ++i;
    }
    for (; i + 32u <= bytes; i += 32u) {
        __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), v);
    }
    for (; i < bytes; ++i) d[i] = s[i];
}
#endif

static void tp2_wc_copy(void* dst, const void* src, std::size_t bytes) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = (__builtin_cpu_init(), __builtin_cpu_supports("avx2") != 0);
    if (has_avx2) { tp2_wc_stream_copy_avx2(dst, src, bytes); return; }
#endif
    std::memcpy(dst, src, bytes);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static void tp2_quantize_relu32_avx2(const float* src, BlockQ8_1& dst) noexcept {
    const __m256 f0 = _mm256_loadu_ps(src + 0);
    const __m256 f1 = _mm256_loadu_ps(src + 8);
    const __m256 f2 = _mm256_loadu_ps(src + 16);
    const __m256 f3 = _mm256_loadu_ps(src + 24);
    __m256 mx = _mm256_max_ps(_mm256_max_ps(f0, f1), _mm256_max_ps(f2, f3));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);
    if (amax <= 0.0f) {
        dst.d = 0.0f; dst.sum_q0 = 0; dst.sum_q1 = 0; dst.s = 0.0f;
        return;
    }
    const float d = amax * (1.0f / 127.0f);
    const __m256 v_inv  = _mm256_set1_ps(127.0f / amax);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256i v_127 = _mm256_set1_epi32(127);
    const __m256i i0 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f0, v_inv, v_half)), v_127);
    const __m256i i1 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f1, v_inv, v_half)), v_127);
    const __m256i i2 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f2, v_inv, v_half)), v_127);
    const __m256i i3 = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_fmadd_ps(f3, v_inv, v_half)), v_127);

    const __m256i sum01 = _mm256_add_epi32(i0, i1);
    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(sum01), _mm256_extracti128_si256(sum01, 1));
    s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(1, 0, 3, 2)));
    s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(2, 3, 0, 1)));
    const int32_t s0_v = _mm_cvtsi128_si32(s0);

    const __m256i sum23 = _mm256_add_epi32(i2, i3);
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(sum23), _mm256_extracti128_si256(sum23, 1));
    s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(1, 0, 3, 2)));
    s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
    const int32_t s1_v = _mm_cvtsi128_si32(s1);

    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
    const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs + 0),  _mm_packs_epi16(p0, p1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs + 16), _mm_packs_epi16(p2, p3));
    dst.d = d; dst.sum_q0 = s0_v; dst.sum_q1 = s1_v;
    dst.s = d * static_cast<float>(s0_v + s1_v);
}
#endif

void TransformerModel::tp_launch_stop_worker() {
    if (!tp_launch_worker_.joinable()) return;
    tp_launch_stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(tp_launch_mu_);
        tp_launch_req_.fetch_add(1, std::memory_order_release);
    }
    tp_launch_cv_.notify_one();
    tp_launch_worker_.join();
    tp_launch_stop_.store(false, std::memory_order_relaxed);
    tp_launch_sleeping_.store(false, std::memory_order_relaxed);
}

Status TransformerModel::launch_tp2_graph_pair(Device& dev0, Device& dev1,
                                               uint32_t pos_offset, uint32_t gslot) {
    if (!tp_launch_worker_.joinable()) {
        tp_launch_stop_.store(false, std::memory_order_relaxed);
        tp_launch_sleeping_.store(false, std::memory_order_relaxed);
        tp_launch_worker_ = std::thread([this]() {
            uint64_t seen = tp_launch_done_.load(std::memory_order_relaxed);
            for (;;) {
                // Bounded ~250us active spin between consecutive decode steps -> <0.5us wakeup & 0.0% idle CPU!
                bool got = false;
                for (uint32_t iter = 0u; iter < 4000u; ++iter) {
                    if (tp_launch_req_.load(std::memory_order_acquire) != seen) { got = true; break; }
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
                if (!got) {
                    tp_launch_sleeping_.store(true, std::memory_order_seq_cst);
                    if (tp_launch_req_.load(std::memory_order_seq_cst) == seen) {
                        std::unique_lock<std::mutex> lk(tp_launch_mu_);
                        tp_launch_cv_.wait(lk, [&]() {
                            return tp_launch_stop_.load(std::memory_order_acquire) ||
                                   tp_launch_req_.load(std::memory_order_acquire) != seen;
                        });
                    }
                    tp_launch_sleeping_.store(false, std::memory_order_relaxed);
                }
                if (tp_launch_stop_.load(std::memory_order_acquire)) break;
                const uint64_t req = tp_launch_req_.load(std::memory_order_acquire);
                if (req == seen) continue;
                tp_launch_status_ = tp_launch_dev_->launch_decode_graph(tp_launch_pos_, tp_launch_slot_);
                seen = req;
                tp_launch_done_.store(req, std::memory_order_release);
            }
        });
    }
    tp_launch_dev_  = &dev1;
    tp_launch_pos_  = pos_offset;
    tp_launch_slot_ = gslot;
    const uint64_t ticket = tp_launch_req_.load(std::memory_order_relaxed) + 1u;
    tp_launch_req_.store(ticket, std::memory_order_seq_cst);
    if (tp_launch_sleeping_.load(std::memory_order_seq_cst)) {
        { std::lock_guard<std::mutex> lk(tp_launch_mu_); }
        tp_launch_cv_.notify_one();
    }
    Status s0 = dev0.launch_decode_graph(pos_offset, gslot);
    while (tp_launch_done_.load(std::memory_order_acquire) < ticket) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    if (!s0) return s0;
    return tp_launch_status_;
}

void TransformerModel::cputail_stop_worker() {
    cputail_finish_async_promote_tp2();
    if (promo_bg_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(promo_bg_mu_);
            promo_bg_stop_ = true;
        }
        promo_bg_cv_.notify_one();
        promo_bg_thread_.join();
    }
    tp2_moe_ram_pool().set_active_spin(false);
    if (!cputail_worker_.joinable()) return;
    cputail_abort_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(cputail_mu_);
        cputail_stop_ = true;
    }
    cputail_cv_.notify_all();
    cputail_worker_.join();
}

void TransformerModel::cputail_begin_step(uint32_t /*seq_q*/) {
    if (!tp_cputail_active_ || !cputail_ring_buf_) return;
    cputail_armed_ = true;
    if (!cputail_worker_.joinable()) {
        cputail_stop_ = false;
        cputail_worker_ = std::thread([this]() {
            const uint32_t lat_dim  = cputail_lat_dim_;
            const uint32_t total_ff = cputail_total_ff_;
            const uint32_t nb_lat   = lat_dim >> 5u;
            const uint32_t nb_ff    = total_ff >> 5u;
            const float cap         = cfg_.relu_clamp;
            const uint32_t E        = cfg_.num_experts;
            auto* slots = static_cast<CpuTailLayerSlot*>(cputail_ring_buf_->host_ptr());
            auto& pool  = tp2_moe_ram_pool();

#if defined(__x86_64__) || defined(_M_X64)
            const bool has_avx2_fma = (__builtin_cpu_init(),
                                       __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0);
#endif
            auto quantize_32 = [&](const float* src, BlockQ8_1& dst) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
                if (has_avx2_fma) { tp2_quantize_relu32_avx2(src, dst); return; }
#endif
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) if (src[i] > amax) amax = src[i];
                if (amax <= 0.0f) {
                    dst.d = 0.0f; dst.sum_q0 = 0; dst.sum_q1 = 0; dst.s = 0.0f;
                    return;
                }
                const float d = amax * (1.0f / 127.0f);
                const float inv = 127.0f / amax;
                int32_t s0_v = 0, s1_v = 0;
                for (int i = 0; i < 16; ++i) {
                    int q = static_cast<int>(src[i] * inv + 0.5f);
                    if (q > 127) q = 127;
                    dst.qs[i] = static_cast<int8_t>(q);
                    s0_v += q;
                }
                for (int i = 16; i < 32; ++i) {
                    int q = static_cast<int>(src[i] * inv + 0.5f);
                    if (q > 127) q = 127;
                    dst.qs[i] = static_cast<int8_t>(q);
                    s1_v += q;
                }
                dst.d = d; dst.sum_q0 = s0_v; dst.sum_q1 = s1_v;
                dst.s = d * static_cast<float>(s0_v + s1_v);
            };
            auto apply_act = [cap](float v) noexcept -> float {
                if (v <= 0.0f) return 0.0f;
                const float a = (cap > 0.0f) ? (cap * tp2_fast_tanh_pos(v / cap)) : v;
                return a * a;
            };

            std::vector<BlockQ8_1> lat_q8(8u * nb_lat);
            std::vector<BlockQ8_1> act_q8(64u * nb_ff);
            std::vector<uint16_t> active_blks(64u * nb_ff);
            std::vector<uint32_t> active_cnt(64u);
            struct TokSlot { uint32_t tok; float w; uint32_t act_slot; };
            std::vector<std::vector<TokSlot>> by_exp(E);
            std::vector<const uint8_t*> exp_up_ptr(E, nullptr), exp_dn_ptr(E, nullptr);
            std::vector<uint32_t> active_eids;
            active_eids.reserve(64u);

            for (;;) {
                uint32_t want_seq = 0u;
                {
                    std::unique_lock<std::mutex> lk(cputail_mu_);
                    cputail_cv_.wait(lk, [&]() { return cputail_stop_ || cputail_busy_; });
                    if (cputail_stop_) break;
                    want_seq = cputail_target_seq_;
                }

                const uint32_t n_ml = static_cast<uint32_t>(cputail_moe_layers_.size());
                for (uint32_t mi = 0u; mi < n_ml; ++mi) {
                    CpuTailLayerSlot& slot = slots[mi];
                    uint32_t req_v = 0u;
                    while (((req_v = __atomic_load_n(&slot.req_seq, __ATOMIC_ACQUIRE)) >> 1u) < want_seq) {
                        if (cputail_abort_.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(__i386__)
                        __builtin_ia32_pause();
#endif
                    }
                    if (cputail_abort_.load(std::memory_order_acquire)) break;
                    if ((req_v & 1u) == 0u) continue;

                    const uint32_t n_miss = slot.n_miss;
                    if (n_miss == 0u) continue;
                    const uint32_t seq_q = slot.seq_q;
                    const uint32_t li = cputail_moe_layers_[mi];
                    const auto& lw0 = layers_[li];
                    const std::size_t up_rb = lw0.host_moe_up_exps.row_bytes;
                    const std::size_t dn_rb = lw0.host_moe_down_exps.row_bytes;

                    const uint32_t cap_miss = std::min<uint32_t>(n_miss, 64u);
                    alignas(32) uint32_t m_tok[64];
                    alignas(32) uint32_t m_eid[64];
                    alignas(32) float    m_w[64];
                    tp2_wc_copy(m_tok, slot.miss_tok, cap_miss * sizeof(uint32_t));
                    tp2_wc_copy(m_eid, slot.miss_eid, cap_miss * sizeof(uint32_t));
                    tp2_wc_copy(m_w,   slot.miss_w,   cap_miss * sizeof(float));

                    uint32_t tok_mask = slot.miss_tok_mask;
                    if (tok_mask == 0u) {
                        for (uint32_t i = 0u; i < cap_miss; ++i) {
                            if (m_tok[i] < seq_q) tok_mask |= (1u << m_tok[i]);
                        }
                    }

                    alignas(32) float lat_in_local[8u * 1024u];
                    alignas(32) float lat_out_local[8u * 1024u];
                    const std::size_t tok_bytes = static_cast<std::size_t>(lat_dim) * sizeof(float);
                    for (uint32_t t = 0u; t < seq_q; ++t) {
                        if (((tok_mask >> t) & 1u) == 0u) continue;
                        const std::size_t off = static_cast<std::size_t>(t) * lat_dim;
                        tp2_wc_copy(lat_in_local + off, slot.lat_in + off, tok_bytes);
                        quantize_row_q8_1(lat_in_local + off,
                                          lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
                        std::memset(lat_out_local + off, 0, tok_bytes);
                    }
                    const BlockQ8_1* lat_q8_ptr = lat_q8.data();
                    float* out_ptr = lat_out_local;

                    for (uint32_t eid : active_eids) by_exp[eid].clear();
                    active_eids.clear();
                    uint32_t total_pairs = 0u;
                    const std::size_t miss_base = static_cast<std::size_t>(li) * E;
                    for (uint32_t i = 0u; i < cap_miss; ++i) {
                        const uint32_t eid = m_eid[i];
                        if (eid >= E) continue;
                        ++cputail_cpu_miss_hits_[miss_base + eid];
                        if (by_exp[eid].empty()) {
                            active_eids.push_back(eid);
                            exp_up_ptr[eid] = lw0.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_up_exps.exp_bytes;
                            exp_dn_ptr[eid] = lw0.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_down_exps.exp_bytes;
                        }
                        by_exp[eid].push_back({m_tok[i], m_w[i], total_pairs++});
                    }

                    BlockQ8_1* act_q8_ptr = act_q8.data();
                    const uint32_t* active_eids_ptr = active_eids.data();
                    const std::size_t n_ae = active_eids.size();
                    const auto* by_exp_ptr = by_exp.data();
                    const uint8_t* const* exp_up_arr = exp_up_ptr.data();
                    const uint8_t* const* exp_dn_arr = exp_dn_ptr.data();

                    // Fused single-dispatch UP + active-block scan + DOWN (eliminates 1 full ThreadPool wake/join per layer!)
                    const std::size_t n_thr = pool.num_threads();
                    const std::size_t up_total = n_ae * nb_ff;
                    const std::size_t lat_groups = lat_dim >> 2u;
                    uint16_t* ab_mut = active_blks.data();
                    uint32_t* ac_mut = active_cnt.data();
                    alignas(64) std::atomic<uint32_t> up_done{0u};
                    alignas(64) std::atomic<uint32_t> scan_done{0u};
                    pool.parallel_for_static(n_thr, [&](std::size_t t_beg, std::size_t /*t_end*/) {
                        const std::size_t tid = t_beg;
                        const std::size_t b = (up_total * tid) / n_thr;
                        const std::size_t e = (up_total * (tid + 1u)) / n_thr;
                        float tmp32[64 * 32];
                        for (std::size_t task = b; task < e; ++task) {
                            const uint32_t eid = active_eids_ptr[task / nb_ff];
                            const uint32_t blk = static_cast<uint32_t>(task % nb_ff);
                            const auto& batch = by_exp_ptr[eid];
                            const uint32_t B = static_cast<uint32_t>(batch.size());
                            const uint8_t* blk_base = exp_up_arr[eid] + static_cast<std::size_t>(blk * 32u) * up_rb;
                            for (uint32_t j = 0u; j < 32u; j += 4u) {
                                const uint8_t* r0 = blk_base + static_cast<std::size_t>(j) * up_rb;
                                for (uint32_t bi = 0u; bi < B; ++bi) {
                                    float v4[4];
                                    vec_dot_mxfp4_q8_1_x4(lat_q8_ptr + static_cast<std::size_t>(batch[bi].tok) * nb_lat,
                                                          r0, r0 + up_rb, r0 + 2u * up_rb, r0 + 3u * up_rb, lat_dim, v4);
                                    float* dst = tmp32 + static_cast<std::size_t>(bi) * 32u + j;
                                    dst[0] = apply_act(v4[0]); dst[1] = apply_act(v4[1]);
                                    dst[2] = apply_act(v4[2]); dst[3] = apply_act(v4[3]);
                                }
                            }
                            for (uint32_t bi = 0u; bi < B; ++bi) {
                                quantize_32(tmp32 + static_cast<std::size_t>(bi) * 32u,
                                            act_q8_ptr[static_cast<std::size_t>(batch[bi].act_slot) * nb_ff + blk]);
                            }
                        }

                        auto build_active = [&]() {
                            for (uint32_t s = 0u; s < total_pairs; ++s) {
                                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(s) * nb_ff;
                                uint16_t* dst = ab_mut + static_cast<std::size_t>(s) * nb_ff;
                                uint32_t cnt = 0u;
                                for (uint32_t blk = 0u; blk < nb_ff; ++blk) {
                                    if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                                }
                                ac_mut[s] = cnt;
                            }
                        };
                        if (n_thr > 1u) {
                            if (up_done.fetch_add(1u, std::memory_order_acq_rel) + 1u == static_cast<uint32_t>(n_thr)) {
                                build_active();
                                scan_done.store(1u, std::memory_order_release);
                            } else {
                                while (scan_done.load(std::memory_order_acquire) == 0u) {
#if defined(__x86_64__) || defined(__i386__)
                                    __builtin_ia32_pause();
#endif
                                }
                            }
                        } else {
                            build_active();
                        }

                        const std::size_t bg = (lat_groups * tid) / n_thr;
                        const std::size_t eg = (lat_groups * (tid + 1u)) / n_thr;
                        for (std::size_t ai = 0; ai < n_ae; ++ai) {
                            const uint32_t eid = active_eids_ptr[ai];
                            const auto& batch = by_exp_ptr[eid];
                            const uint8_t* exp_dn = exp_dn_arr[eid];
                            for (const auto& ts : batch) {
                                const uint32_t n_act = ac_mut[ts.act_slot];
                                if (n_act == 0u) continue;
                                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(ts.act_slot) * nb_ff;
                                const uint16_t* ab  = ab_mut + static_cast<std::size_t>(ts.act_slot) * nb_ff;
                                float* tok_out = out_ptr + static_cast<std::size_t>(ts.tok) * lat_dim;
                                const float tw = ts.w;
                                for (std::size_t g = bg; g < eg; ++g) {
                                    const uint32_t r = static_cast<uint32_t>(g << 2u);
                                    const uint8_t* r0 = exp_dn + static_cast<std::size_t>(r) * dn_rb;
                                    float d4[4];
                                    vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act,
                                                                 r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                                    tok_out[r + 0u] += tw * d4[0]; tok_out[r + 1u] += tw * d4[1];
                                    tok_out[r + 2u] += tw * d4[2]; tok_out[r + 3u] += tw * d4[3];
                                }
                            }
                        }
                    });

                    for (uint32_t t = 0u; t < seq_q; ++t) {
                        if (((tok_mask >> t) & 1u) == 0u) continue;
                        const std::size_t off = static_cast<std::size_t>(t) * lat_dim;
                        std::memcpy(slot.lat_out + off, lat_out_local + off, tok_bytes);
                    }
                    __atomic_store_n(&slot.done_seq, want_seq, __ATOMIC_RELEASE);
                    cputail_total_misses_ += n_miss;
                }

                {
                    std::lock_guard<std::mutex> lk(cputail_mu_);
                    cputail_busy_ = false;
                }
                cputail_cv_.notify_all();
            }
        });
    }
    tp2_moe_ram_pool().set_active_spin(true);
    cputail_abort_.store(false, std::memory_order_release);
    ++cputail_step_seq_;
    {
        std::lock_guard<std::mutex> lk(cputail_mu_);
        cputail_target_seq_ = cputail_step_seq_;
        cputail_busy_ = true;
    }
    cputail_cv_.notify_all();
}

void TransformerModel::cputail_end_step(bool abort, bool keep_spin) {
    cputail_armed_ = false;
    if (!tp_cputail_active_ || !cputail_worker_.joinable()) return;
    if (abort) cputail_abort_.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lk(cputail_mu_);
    cputail_cv_.wait(lk, [&]() { return !cputail_busy_; });
    if (!keep_spin || abort) tp2_moe_ram_pool().set_active_spin(false);
}

void TransformerModel::cputail_release_spin() {
    if (tp_cputail_active_) tp2_moe_ram_pool().set_active_spin(false);
}

void TransformerModel::cputail_promote_hot_experts_tp2(uint32_t max_promos, bool use_bg_stream) {
    if (!tp_cputail_active_ || !cputail_hits_buf_ || max_promos == 0u) return;
    promo_ring_epoch_used_ = 0u;
    Device* dev0 = plan_.layers[0].tp_shards[0].device;
    GpuExpertCache* gc0 = gpu_cache_for(dev0);
    if (!gc0) return;

    const uint32_t E = cfg_.num_experts;
    struct Cand { uint32_t hits; uint32_t li; uint32_t eid; };
    static thread_local std::vector<Cand> cands;
    cands.clear();

    ++cputail_hits_sync_step_;
    const bool sync_gpu_hits = (cputail_hits_sync_step_ == 1u) || ((cputail_hits_sync_step_ & 15u) == 0u);
    if (sync_gpu_hits) {
        static thread_local std::vector<uint32_t> dev_hits_local;
        const std::size_t total_n = static_cast<std::size_t>(cfg_.num_layers) * E;
        dev_hits_local.resize(total_n);
        tp2_wc_copy(dev_hits_local.data(), cputail_hits_buf_->host_ptr(), total_n * sizeof(uint32_t));
        for (uint32_t li : cputail_moe_layers_) {
            const std::size_t base = static_cast<std::size_t>(li) * E;
            for (uint32_t e = 0u; e < E; ++e) {
                const std::size_t key = base + e;
                const uint32_t dh = dev_hits_local[key];
                const uint32_t prev = cputail_last_hits_[key];
                if (dh > prev) {
                    const uint32_t delta = dh - prev;
                    cputail_last_hits_[key] = dh;
                    const int32_t vs = gc0->slot_map[key];
                    if (vs >= 0) {
                        gc0->hit_counts[key] += delta;
                        gc0->slots[static_cast<std::size_t>(vs)].clock_ref = 2u;
                        stats_.moe_gpu_cache_hits += delta;
                    }
                }
            }
        }
    }

    const uint32_t min_h = (cputail_step_seq_ <= 20u) ? 2u : (cputail_step_seq_ <= 60u ? 4u : 6u);
    for (uint32_t li : cputail_moe_layers_) {
        const std::size_t base = static_cast<std::size_t>(li) * E;
        for (uint32_t e = 0u; e < E; ++e) {
            const std::size_t key = base + e;
            const uint32_t mh = cputail_cpu_miss_hits_[key];
            if (mh > 0u) {
                cputail_cpu_miss_hits_[key] = 0u;
                gc0->hit_counts[key] += mh;
                stats_.moe_ram_cache_hits += mh;
                if (gc0->slot_map[key] < 0 && gc0->hit_counts[key] >= min_h) {
                    cands.push_back({gc0->hit_counts[key], li, e});
                }
            }
        }
    }
    if (cands.empty()) return;
    const std::size_t k = std::min<std::size_t>(cands.size(), max_promos);
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.hits > b.hits; });
    const auto t_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < k; ++i) {
        // When overlapping with the ~1.9ms MTP draft window, cap promotion work at 1.1ms so verify never stalls!
        if (use_bg_stream && i > 0u) {
            const double el_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            if (el_ms >= 1.6) break;
        }
        const auto& lw0 = layers_[cands[i].li];
        (void)promote_gpu_expert_tp2(cands[i].li, cands[i].eid,
                                     lw0.host_moe_gate_exps, lw0.host_moe_up_exps, lw0.host_moe_down_exps,
                                     use_bg_stream);
    }
}

void TransformerModel::cputail_start_async_promote_tp2(uint32_t max_promos) {
    cputail_finish_async_promote_tp2();
    if (!tp_cputail_active_ || !cputail_hits_buf_ || max_promos == 0u) {
        cputail_release_spin();
        return;
    }
    if (!promo_bg_thread_.joinable()) {
        promo_bg_stop_ = false;
        promo_bg_busy_ = false;
        promo_bg_thread_ = std::thread([this]() {
            for (;;) {
                uint32_t budget = 0u;
                {
                    std::unique_lock<std::mutex> lk(promo_bg_mu_);
                    promo_bg_cv_.wait(lk, [&]() { return promo_bg_stop_ || promo_bg_busy_; });
                    if (promo_bg_stop_) return;
                    budget = promo_bg_budget_;
                }
                cputail_promote_hot_experts_tp2(budget, true);
                cputail_release_spin();
                {
                    std::lock_guard<std::mutex> lk(promo_bg_mu_);
                    promo_bg_busy_ = false;
                }
                promo_bg_cv_.notify_one();
            }
        });
    }
    {
        std::lock_guard<std::mutex> lk(promo_bg_mu_);
        promo_bg_budget_ = max_promos;
        promo_bg_busy_ = true;
    }
    promo_bg_cv_.notify_one();
}

void TransformerModel::cputail_finish_async_promote_tp2() {
    if (!promo_bg_thread_.joinable()) return;
    bool did_wait = false;
    {
        std::unique_lock<std::mutex> lk(promo_bg_mu_);
        if (promo_bg_busy_) {
            did_wait = true;
            promo_bg_cv_.wait(lk, [&]() { return !promo_bg_busy_; });
        }
    }
    if (did_wait || promo_bg_budget_ > 0u) {
        promo_bg_budget_ = 0u;
        if (tp_peer_dev_ && !plan_.layers.empty() && !plan_.layers[0].tp_shards.empty()) {
            Device* dev0 = plan_.layers[0].tp_shards[0].device;
            (void)dev0->sync_bg_copies_on_default();
            (void)tp_peer_dev_->sync_bg_copies_on_default();
        }
    }
}

// ============================================================================
// 3. Synchronized 2-GPU Hybrid MoE Execution (TP=2 Regime 2 — NemoChonk!)
// ============================================================================
Status TransformerModel::run_hybrid_moe_tp2(
    uint32_t layer_idx,
    const Buffer& exp_in0, const Buffer& exp_in1,
    Buffer& exp_out0, Buffer& exp_out1,
    const float* latent_host, const float* router_logits_host,
    float* host_out_ptr, uint32_t seq_q,
    uint32_t lat_dim, uint32_t total_ff) {
    Device& dev0 = *plan_.layers[0].tp_shards[0].device;
    Device& dev1 = *tp_peer_dev_;
    Stream& s0 = dev0.default_stream();
    Stream& s1 = dev1.default_stream();
    auto& sc0 = scratch_for(dev0);
    auto& sc1 = scratch_for(dev1);
    const auto& lw0 = layers_[layer_idx];

    const uint32_t E = cfg_.num_experts;
    const uint32_t K_top = cfg_.num_experts_per_tok;
    const float cap = cfg_.relu_clamp;
    const float* bias_p = lw0.moe_exp_probs_b_host.empty() ? nullptr : lw0.moe_exp_probs_b_host.data();
        const uint32_t nb_lat = lat_dim >> 5u;
    const uint32_t nb_ff  = total_ff >> 5u;
    const std::size_t exp_bytes_tok = static_cast<std::size_t>(seq_q) * lat_dim * sizeof(float);

    ThreadPool& moe_ram_pool = tp2_moe_ram_pool();

    static thread_local std::vector<uint32_t> top_ids;
    static thread_local std::vector<float> top_w;
    static thread_local std::vector<std::pair<float, uint32_t>> scored;
    static thread_local std::vector<BlockQ8_1> lat_q8, act_q8;

    auto quantize_32_to_q8_1 = [](const float* src, BlockQ8_1& dst) noexcept {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t s0_v = 0, s1_v = 0;
        for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::nearbyint(src[i] * inv));
            q = std::max(-127, std::min(127, q));
            dst.qs[i] = static_cast<int8_t>(q);
            if (i < 16) s0_v += q;
            else        s1_v += q;
        }
        dst.d = d;
        dst.sum_q0 = s0_v;
        dst.sum_q1 = s1_v;
        dst.s = d * static_cast<float>(s0_v + s1_v);
    };

    auto apply_act = [cap](float v) noexcept -> float {
        if (v <= 0.0f) return 0.0f;
        const float a = (cap > 0.0f) ? (cap * tp2_fast_tanh_pos(v / cap)) : v;
        return a * a;
    };

    // 1. Exact Top-K routing on CPU
    top_ids.resize(static_cast<std::size_t>(seq_q) * K_top);
    top_w.resize(static_cast<std::size_t>(seq_q) * K_top);
    scored.reserve(E);
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* rl = router_logits_host + static_cast<std::size_t>(t) * E;
        scored.clear();
        if (cfg_.expert_gating_sigmoid) {
            for (uint32_t e = 0; e < E; ++e) {
                const float prob = 1.0f / (1.0f + std::exp(-rl[e]));
                const float sel = (cfg_.router_bias_on_logits ? rl[e] : prob) + (bias_p ? bias_p[e] : 0.0f);
                scored.emplace_back(sel, e);
            }
            std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                              [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            float w_sum = 0.0f;
            for (uint32_t k = 0; k < K_top; ++k) {
                const uint32_t eid = scored[k].second;
                top_ids[static_cast<std::size_t>(t) * K_top + k] = eid;
                const float prob = 1.0f / (1.0f + std::exp(-rl[eid]));
                top_w[static_cast<std::size_t>(t) * K_top + k] = prob;
                w_sum += prob;
            }
            const float mult = cfg_.expert_weights_scale / (cfg_.norm_topk_prob ? std::max(w_sum, 6.103515625e-5f) : 1.0f);
            for (uint32_t k = 0; k < K_top; ++k) top_w[static_cast<std::size_t>(t) * K_top + k] *= mult;
        } else {
            float max_l = rl[0];
            for (uint32_t e = 1; e < E; ++e) max_l = std::max(max_l, rl[e]);
            double exp_sum = 0.0;
            for (uint32_t e = 0; e < E; ++e) exp_sum += std::exp(static_cast<double>(rl[e] - max_l));
            const float inv_sum = 1.0f / static_cast<float>(std::max(exp_sum, 1e-12));
            for (uint32_t e = 0; e < E; ++e) scored.emplace_back(std::exp(rl[e] - max_l) * inv_sum, e);
            std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                              [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            float w_sum = 0.0f;
            for (uint32_t k = 0; k < K_top; ++k) {
                top_ids[static_cast<std::size_t>(t) * K_top + k] = scored[k].second;
                top_w[static_cast<std::size_t>(t) * K_top + k] = scored[k].first;
                w_sum += scored[k].first;
            }
            const float mult = cfg_.expert_weights_scale / (cfg_.norm_topk_prob ? std::max(w_sum, 1e-6f) : 1.0f);
            for (uint32_t k = 0; k < K_top; ++k) top_w[static_cast<std::size_t>(t) * K_top + k] *= mult;
        }
        stats_.moe_expert_dispatches += K_top;
    }

    // 2. Synchronized 2-GPU VRAM cache lookup
    GpuExpertCache* gc0 = gpu_cache_for(&dev0);
    GpuExpertCache* gc1 = gpu_cache_for(&dev1);
    const bool use_gpu_cache = (gc0 != nullptr && gc1 != nullptr);

    struct HostItem { uint32_t tok; uint32_t eid; float w; const uint8_t* up_ptr; const uint8_t* dn_ptr; };
    static thread_local std::vector<int32_t> gpu_slots_flat;
    static thread_local std::vector<float> gpu_w_flat;
    static thread_local std::vector<uint32_t> tok_gpu_cnt;
    static thread_local std::vector<HostItem> host_items;
    host_items.clear();
    tok_gpu_cnt.assign(seq_q, 0u);
    uint32_t max_gpu_k = 0u;
    if (use_gpu_cache) {
        gpu_slots_flat.assign(static_cast<std::size_t>(seq_q) * K_top, -1);
        gpu_w_flat.assign(static_cast<std::size_t>(seq_q) * K_top, 0.0f);
    }

    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t k = 0; k < K_top; ++k) {
            const uint32_t eid = top_ids[static_cast<std::size_t>(t) * K_top + k];
            const float w = top_w[static_cast<std::size_t>(t) * K_top + k];
            if (use_gpu_cache) {
                ++gc0->hit_counts[static_cast<std::size_t>(layer_idx) * gc0->num_experts + eid];
                const int32_t vslot = gc0->lookup(layer_idx, eid);
                if (vslot >= 0) {
                    const uint32_t gi = tok_gpu_cnt[t]++;
                    gpu_slots_flat[static_cast<std::size_t>(t) * K_top + gi] = vslot;
                    gpu_w_flat[static_cast<std::size_t>(t) * K_top + gi] = w;
                    max_gpu_k = std::max(max_gpu_k, gi + 1u);
                    ++stats_.moe_gpu_cache_hits;
                    continue;
                }
            }
            ++stats_.moe_ram_cache_hits;
            host_items.push_back({
                t, eid, w,
                lw0.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_up_exps.exp_bytes,
                lw0.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw0.host_moe_down_exps.exp_bytes,
            });
        }
    }

    // 3. Launch GPU0 AND GPU1 concurrently on all cached VRAM half-experts (1,920 GB/s!)
    Timer prof_t;
    bool gpu_launched = false;
    Status st = Status::ok();
    if (use_gpu_cache && max_gpu_k > 0u) {
        static thread_local std::vector<int32_t> packed_ids, unique_vslots, vslot_to_local;
        static thread_local std::vector<float> packed_w;
        packed_ids.assign(static_cast<std::size_t>(seq_q) * max_gpu_k, -1);
        packed_w.assign(static_cast<std::size_t>(seq_q) * max_gpu_k, 0.0f);

        const bool use_slot_map = ((seq_q >= 2u || gc0->split_mxfp4) && !gc0->is_gated &&
                                   gc0->up_dtype == DType::MXFP4 && gc0->down_dtype == DType::MXFP4);
        unique_vslots.clear();
        if (use_slot_map) {
            if (vslot_to_local.size() < gc0->capacity) vslot_to_local.assign(gc0->capacity, -1);
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t k = 0; k < tok_gpu_cnt[t]; ++k) {
                    const int32_t vs = gpu_slots_flat[static_cast<std::size_t>(t) * K_top + k];
                    int32_t lid = vslot_to_local[static_cast<std::size_t>(vs)];
                    if (lid < 0) {
                        lid = static_cast<int32_t>(unique_vslots.size());
                        vslot_to_local[static_cast<std::size_t>(vs)] = lid;
                        unique_vslots.push_back(vs);
                    }
                    packed_ids[static_cast<std::size_t>(t) * max_gpu_k + k] = lid;
                    packed_w[static_cast<std::size_t>(t) * max_gpu_k + k] = gpu_w_flat[static_cast<std::size_t>(t) * K_top + k];
                }
            }
            for (int32_t vs : unique_vslots) vslot_to_local[static_cast<std::size_t>(vs)] = -1;
        } else {
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t k = 0; k < tok_gpu_cnt[t]; ++k) {
                    packed_ids[static_cast<std::size_t>(t) * max_gpu_k + k] = gpu_slots_flat[static_cast<std::size_t>(t) * K_top + k];
                    packed_w[static_cast<std::size_t>(t) * max_gpu_k + k]   = gpu_w_flat[static_cast<std::size_t>(t) * K_top + k];
                }
            }
        }
        const bool sm_active = use_slot_map && !unique_vslots.empty() && unique_vslots.size() <= 512u;
        const std::size_t id_bytes = packed_ids.size() * sizeof(int32_t);
        const std::size_t w_bytes  = packed_w.size() * sizeof(float);
        const std::size_t sm_bytes = sm_active ? (unique_vslots.size() * sizeof(int32_t)) : 0u;

        auto launch_rank = [&](Device& rd, Stream& rs, DeviceScratch& rsc, GpuExpertCache& gc,
                               const Buffer& ein, Buffer& eout) -> bool {
            auto ids_or = ensure_scratch(rd, rsc.moe_gpu_ids, id_bytes);
            auto w_or   = ensure_scratch(rd, rsc.moe_gpu_w, w_bytes);
            if (!ids_or || !w_or) return false;
            Buffer* sm_ptr = nullptr;
            if (sm_active) {
                auto sm_or = ensure_scratch(rd, rsc.moe_gpu_slot_map, sm_bytes);
                if (!sm_or || !rd.copy_to_device_async(rs, **sm_or, 0, unique_vslots.data(), sm_bytes).is_ok()) return false;
                sm_ptr = sm_or->get();
            }
            if (!rd.copy_to_device_async(rs, **ids_or, 0, packed_ids.data(), id_bytes).is_ok() ||
                !rd.copy_to_device_async(rs, **w_or, 0, packed_w.data(), w_bytes).is_ok()) return false;
            const MoeFusedParams mp{
                .M = seq_q, .H = lat_dim, .FF = gc.ff_dim,
                .num_experts = sm_active ? static_cast<uint32_t>(unique_vslots.size()) : gc.capacity,
                .top_k = max_gpu_k,
                .norm_topk_prob = false, .gelu = cfg_.use_gelu,
                .gate_dtype = gc.gate_dtype, .up_dtype = gc.up_dtype, .down_dtype = gc.down_dtype,
                .non_gated = !gc.is_gated, .relu_clamp = cap,
                .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                .preselected_topk = true,
                .split_mxfp4 = gc.split_mxfp4,
            };
            const Buffer& gbuf = gc.is_gated ? *gc.gate_buf : *gc.up_buf;
            return rd.op_moe_fused_ffn(rs, ein, **ids_or, gbuf, *gc.up_buf, *gc.down_buf, eout, mp,
                                       nullptr, nullptr, nullptr, nullptr, w_or->get(), sm_ptr).is_ok();
        };

        if (launch_rank(dev0, s0, sc0, *gc0, exp_in0, exp_out0) &&
            launch_rank(dev1, s1, sc1, *gc1, exp_in1, exp_out1)) {
            gpu_launched = true;
        }
    }
    if (profile_moe_) { prof_gpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 4. Compute CPU-tail RAM misses on 32-core Threadripper IN PARALLEL while BOTH GPUs execute!
    const uint32_t n_host = static_cast<uint32_t>(host_items.size());
    if (n_host > 0u) {
        lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
        for (uint32_t t = 0; t < seq_q; ++t) {
            quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                              lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
        }
        const BlockQ8_1* lat_q8_ptr = lat_q8.data();
        const std::size_t up_rb = lw0.host_moe_up_exps.row_bytes;
        const std::size_t dn_rb = lw0.host_moe_down_exps.row_bytes;

        if (seq_q == 1u) {
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const HostItem* h_ptr = host_items.data();
            moe_ram_pool.parallel_for(static_cast<std::size_t>(n_host) * nb_ff, [&](std::size_t b, std::size_t e) {
                float tmp32[32];
                for (std::size_t bi = b; bi < e; ++bi) {
                    const uint32_t k = static_cast<uint32_t>(bi / nb_ff);
                    const uint32_t blk = static_cast<uint32_t>(bi % nb_ff);
                    const uint8_t* exp_base = h_ptr[k].up_ptr + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* r0 = exp_base + static_cast<std::size_t>(j) * up_rb;
                        float v4[4];
                        vec_dot_mxfp4_q8_1_x4(lat_q8_ptr, r0, r0 + up_rb, r0 + 2u * up_rb, r0 + 3u * up_rb, lat_dim, v4);
                        tmp32[j + 0u] = apply_act(v4[0]);
                        tmp32[j + 1u] = apply_act(v4[1]);
                        tmp32[j + 2u] = apply_act(v4[2]);
                        tmp32[j + 3u] = apply_act(v4[3]);
                    }
                    quantize_32_to_q8_1(tmp32, act_q8_ptr[bi]);
                }
            });
            static thread_local std::vector<uint16_t> active_blks;
            static thread_local std::vector<uint32_t> active_cnt;
            active_blks.resize(static_cast<std::size_t>(n_host) * nb_ff);
            active_cnt.resize(n_host);
            for (uint32_t k = 0; k < n_host; ++k) {
                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                uint16_t* dst = active_blks.data() + static_cast<std::size_t>(k) * nb_ff;
                uint32_t cnt = 0;
                for (uint32_t blk = 0; blk < nb_ff; ++blk) {
                    if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                }
                active_cnt[k] = cnt;
            }
            const uint16_t* active_blks_ptr = active_blks.data();
            const uint32_t* active_cnt_ptr  = active_cnt.data();
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_ram_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t g = bg; g < eg; ++g) {
                    const uint32_t r = static_cast<uint32_t>(g << 2u);
                    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t k = 0; k < n_host; ++k) {
                        const uint32_t n_act = active_cnt_ptr[k];
                        if (n_act == 0u) continue;
                        const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                        const uint16_t* ab  = active_blks_ptr + static_cast<std::size_t>(k) * nb_ff;
                        const uint8_t* r0   = h_ptr[k].dn_ptr + static_cast<std::size_t>(r) * dn_rb;
                        float d4[4];
                        vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act, r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                        const float w = h_ptr[k].w;
                        acc4[0] += w * d4[0]; acc4[1] += w * d4[1]; acc4[2] += w * d4[2]; acc4[3] += w * d4[3];
                    }
                    host_out_ptr[r + 0u] = acc4[0]; host_out_ptr[r + 1u] = acc4[1];
                    host_out_ptr[r + 2u] = acc4[2]; host_out_ptr[r + 3u] = acc4[3];
                }
            });
        } else {
            std::memset(host_out_ptr, 0, exp_bytes_tok);
            struct TokSlot { uint32_t tok; float w; uint32_t act_slot; };
            static thread_local std::vector<std::vector<TokSlot>> by_exp;
            static thread_local std::vector<const uint8_t*> exp_up_ptr, exp_dn_ptr;
            static thread_local std::vector<uint32_t> active_eids;
            if (by_exp.size() < E) by_exp.resize(E);
            if (exp_up_ptr.size() < E) { exp_up_ptr.assign(E, nullptr); exp_dn_ptr.assign(E, nullptr); }
            for (uint32_t eid : active_eids) by_exp[eid].clear();
            active_eids.clear();
            uint32_t total_pairs = 0;
            for (const auto& hi : host_items) {
                if (by_exp[hi.eid].empty()) {
                    active_eids.push_back(hi.eid);
                    exp_up_ptr[hi.eid] = hi.up_ptr;
                    exp_dn_ptr[hi.eid] = hi.dn_ptr;
                }
                by_exp[hi.eid].push_back({hi.tok, hi.w, total_pairs++});
            }
            act_q8.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const uint32_t* active_eids_ptr = active_eids.data();
            const std::size_t n_active_eids = active_eids.size();
            const auto* by_exp_ptr = by_exp.data();
            const uint8_t* const* exp_up_arr = exp_up_ptr.data();
            const uint8_t* const* exp_dn_arr = exp_dn_ptr.data();
            moe_ram_pool.parallel_for(n_active_eids * nb_ff, [&](std::size_t b, std::size_t e) {
                thread_local std::vector<float> tmp32;
                for (std::size_t task = b; task < e; ++task) {
                    const uint32_t eid = active_eids_ptr[task / nb_ff];
                    const uint32_t blk = static_cast<uint32_t>(task % nb_ff);
                    const auto& batch = by_exp_ptr[eid];
                    const uint32_t B = static_cast<uint32_t>(batch.size());
                    tmp32.resize(static_cast<std::size_t>(B) * 32u);
                    const uint8_t* blk_base = exp_up_arr[eid] + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* r0 = blk_base + static_cast<std::size_t>(j) * up_rb;
                        for (uint32_t bi = 0; bi < B; ++bi) {
                            float v4[4];
                            vec_dot_mxfp4_q8_1_x4(lat_q8_ptr + static_cast<std::size_t>(batch[bi].tok) * nb_lat,
                                                  r0, r0 + up_rb, r0 + 2u * up_rb, r0 + 3u * up_rb, lat_dim, v4);
                            float* dst = tmp32.data() + static_cast<std::size_t>(bi) * 32u + j;
                            dst[0] = apply_act(v4[0]); dst[1] = apply_act(v4[1]);
                            dst[2] = apply_act(v4[2]); dst[3] = apply_act(v4[3]);
                        }
                    }
                    for (uint32_t bi = 0; bi < B; ++bi) {
                        quantize_32_to_q8_1(tmp32.data() + static_cast<std::size_t>(bi) * 32u,
                                            act_q8_ptr[static_cast<std::size_t>(batch[bi].act_slot) * nb_ff + blk]);
                    }
                }
            });
            // Build per-slot nonzero-block index so prefill down-proj skips ~80% zero ReLU^2 blocks!
            static thread_local std::vector<uint16_t> pf_active_blks;
            static thread_local std::vector<uint32_t> pf_active_cnt;
            pf_active_blks.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            pf_active_cnt.assign(total_pairs, 0u);
            uint16_t* pf_ab_mut = pf_active_blks.data();
            uint32_t* pf_ac_mut = pf_active_cnt.data();
            moe_ram_pool.parallel_for(total_pairs, [&](std::size_t b, std::size_t e) {
                for (std::size_t s = b; s < e; ++s) {
                    const BlockQ8_1* aq = act_q8_ptr + s * nb_ff;
                    uint16_t* dst = pf_ab_mut + s * nb_ff;
                    uint32_t cnt = 0u;
                    for (uint32_t blk = 0u; blk < nb_ff; ++blk) {
                        if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                    }
                    pf_ac_mut[s] = cnt;
                }
            });
            const uint16_t* pf_ab_ptr = pf_active_blks.data();
            const uint32_t* pf_ac_ptr = pf_active_cnt.data();
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_ram_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t g = bg; g < eg; ++g) {
                    const uint32_t r = static_cast<uint32_t>(g << 2u);
                    for (std::size_t ai = 0; ai < n_active_eids; ++ai) {
                        const uint32_t eid = active_eids_ptr[ai];
                        const auto& batch = by_exp_ptr[eid];
                        const uint8_t* r0 = exp_dn_arr[eid] + static_cast<std::size_t>(r) * dn_rb;
                        for (const auto& ts : batch) {
                            const uint32_t n_act = pf_ac_ptr[ts.act_slot];
                            if (n_act == 0u) continue;
                            float d4[4];
                            vec_dot_mxfp4_q8_1_sparse_x4(act_q8_ptr + static_cast<std::size_t>(ts.act_slot) * nb_ff,
                                                         pf_ab_ptr + static_cast<std::size_t>(ts.act_slot) * nb_ff, n_act,
                                                         r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                            float* dst = host_out_ptr + static_cast<std::size_t>(ts.tok) * lat_dim + r;
                            dst[0] += ts.w * d4[0]; dst[1] += ts.w * d4[1];
                            dst[2] += ts.w * d4[2]; dst[3] += ts.w * d4[3];
                        }
                    }
                }
            });
        }
    }
    if (profile_moe_) { prof_cpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 5. Combine CPU-tail onto GPU0's exp_out0 (async H2D — GPU0 & GPU1 will sum in P2P AllReduce!)
    if (!gpu_launched) {
        if (!(st = dev0.copy_to_device_async(s0, exp_out0, 0, host_out_ptr, exp_bytes_tok))) return st;
        if (!(st = dev1.fill_zero(s1, exp_out1, 0, exp_bytes_tok))) return st;
    } else if (n_host > 0u) {
        auto hp_or = ensure_scratch(dev0, sc0.moe_host_part, exp_bytes_tok);
        if (!hp_or) return hp_or.status();
        if (!(st = dev0.copy_to_device_async(s0, **hp_or, 0, host_out_ptr, exp_bytes_tok))) return st;
        if (!(st = dev0.op_add(s0, exp_out0, **hp_or, exp_out0, {.count = seq_q * lat_dim}))) return st;
    }
    if (profile_moe_) { prof_comb_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 6. Dynamic hot-expert promotion during decode & MTP verification (seq_q <= 8) + warm prefill seeding!
    if (use_gpu_cache && n_host > 0u) {
        uint32_t promos = 0u;
        const uint32_t max_promos = 2u;
        const uint32_t min_hits   = (seq_q <= 8u) ? 2u : 2u;
        for (const auto& hi : host_items) {
            if (promos >= max_promos) break;
            const std::size_t key = static_cast<std::size_t>(layer_idx) * gc0->num_experts + hi.eid;
            if (gc0->slot_map[key] >= 0) continue;
            if (gc0->used >= gc0->capacity && gc0->hit_counts[key] < min_hits) continue;
            if (promote_gpu_expert_tp2(layer_idx, hi.eid, lw0.host_moe_gate_exps,
                                       lw0.host_moe_up_exps, lw0.host_moe_down_exps)) {
                ++promos;
            }
        }
    }
    if (profile_moe_) prof_vpromo_ms_ += prof_t.elapsed_ms();
    return Status::ok();
}

// ============================================================================
// 4. Dual-GPU Zero-Sync P2P TP=2 Trunk Execution
// ============================================================================
StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk_tp2(
    BufferPtr h_buf0, uint32_t seq_q, uint32_t pos_offset, std::span<const int32_t> tokens,
    bool prune_shared_kv_to_last, bool skip_shared_kv_layers) {
    Device& dev0 = *plan_.layers[0].tp_shards[0].device;
    Device& dev1 = *tp_peer_dev_;
    Stream& s0 = dev0.default_stream();
    Stream& s1 = dev1.default_stream();
    auto& sc0 = scratch_for(dev0);
    auto& sc1 = scratch_for(dev1);

    const uint32_t orig_seq_q = seq_q;
    last_trunk_pruned_ = false;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.is_hc() ? cfg_.hc_count : 1u;
    const uint32_t stream_dim = HC * H;
    std::size_t h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
    std::size_t stream_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    Status st = Status::ok();

    // 1. Expand narrow embedding -> wide HC stream on GPU0 & GPU1 (zero cross-dev copy when pre_uploaded_decode_!)
    BufferPtr h0 = std::move(h_buf0);
    BufferPtr h1;
    if (pre_uploaded_decode_ && (host_tok_embd_.valid() || (tp_peer_token_embd_.buf && sc1.ids))) {
        auto h1_emb = ensure_scratch(dev1, sc1.h_a, h_bytes);
        if (!h1_emb) return h1_emb.status();
        if (!host_tok_embd_.valid()) {
            if (!(st = dev1.op_embedding(s1, *tp_peer_token_embd_.buf, *sc1.ids, **h1_emb,
                                         {.tokens = seq_q, .hidden_dim = H, .vocab_size = cfg_.vocab_size,
                                          .weight_dtype = tp_peer_token_embd_.dtype, .scale = tp_peer_token_embd_.tensor_scale * cfg_.embedding_scale}))) return st;
        }
        h1 = *h1_emb;
        if (cfg_.is_hc()) {
            auto hw0 = ensure_scratch(dev0, sc0.h_b, stream_bytes);
            auto hw1 = ensure_scratch(dev1, sc1.h_b, stream_bytes);
            if (!hw0 || !hw1) return Status::out_of_memory("TP=2 HC enter scratch failed");
            const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
            if (!(st = dev0.op_hc_enter(s0, *h0, **hw0, hp))) return st;
            if (!(st = dev1.op_hc_enter(s1, *h1, **hw1, hp))) return st;
            h0 = *hw0;
            h1 = *hw1;
        }
    } else {
        if (cfg_.is_hc()) {
            auto hw0 = ensure_scratch(dev0, sc0.h_b, stream_bytes);
            if (!hw0) return hw0.status();
            const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
            if (!(st = dev0.op_hc_enter(s0, *h0, **hw0, hp))) return st;
            h0 = *hw0;
        }
        auto h1_or = ensure_scratch(dev1, cfg_.is_hc() ? sc1.h_b : sc1.h_a, stream_bytes);
        if (!h1_or) return h1_or.status();
        h1 = *h1_or;
        if (!(st = transfer_buffer(dev0, *h0, 0, dev1, *h1, 0, stream_bytes))) return st;
    }

    Device* devs[2] = {&dev0, &dev1};
    Stream* streams[2] = {&s0, &s1};
    DeviceScratch* scs[2] = {&sc0, &sc1};
    BufferPtr hs[2] = {h0, h1};
    BufferPtr pending_hc_y[2], pending_hc_inj[2];

    auto flush_pending_hc = [&]() -> Status {
        for (int r = 0; r < 2; ++r) {
            if (pending_hc_y[r] && pending_hc_inj[r]) {
                Status rs = run_hc_write(*devs[r], *pending_hc_y[r], *pending_hc_inj[r], *hs[r], seq_q);
                pending_hc_y[r].reset();
                pending_hc_inj[r].reset();
                if (!rs) return rs;
            }
        }
        return Status::ok();
    };

    const bool do_prof = (seq_q > 1u) && []() {
        const char* v = std::getenv("SI_PROFILE_PREFILL");
        return v && v[0] == '1';
    }();
    Timer tp_total_t, tp_step_t;
    double tp_ple_ms = 0, tp_hc_ms = 0, tp_gdn_proj_ms = 0, tp_gdn_step_ms = 0, tp_gdn_out_ms = 0;
    double tp_attn_proj_ms = 0, tp_attn_sdpa_ms = 0, tp_moe_rtr_ms = 0, tp_moe_ffn_ms = 0, tp_shexp_ms = 0, tp_dense_ms = 0;
    auto tp_mark = [&](double& acc) {
        if (!do_prof) return;
        (void)dev0.synchronize();
        (void)dev1.synchronize();
        acc += tp_step_t.elapsed_ms();
        tp_step_t.reset();
    };

    // Gemma 4 E2B/E4B Per-Layer Inputs: compute replicated [seq_q, L, ple_d] on BOTH GPUs concurrently!
    BufferPtr g4_ple_all[2];
    if (g4_ple_active_ && ple_table_.valid() && g4_ple_model_proj_.buf && tp_peer_g4_ple_model_proj_.buf &&
        (!tokens.empty() || pre_uploaded_decode_)) {
        const uint32_t ple_d = cfg_.gemma4_ple_dim;
        const uint32_t ple_total_d = cfg_.num_layers * ple_d;
        const std::size_t ple_bytes = static_cast<std::size_t>(seq_q) * ple_total_d * sizeof(float);
        std::vector<float> ple_h;
        if (!pre_uploaded_decode_) {
            ple_h.assign(static_cast<std::size_t>(seq_q) * ple_total_d, 0.0f);
            const float tok_sc = std::sqrt(static_cast<float>(ple_d) * 0.5f);
            const auto* tb = static_cast<const uint8_t*>(ple_table_.data);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const int32_t tid = (t < tokens.size()) ? tokens[t] : 0;
                if (tid >= 0 && static_cast<uint64_t>(tid) < ple_table_.num_rows) {
                    float* dst = ple_h.data() + static_cast<std::size_t>(t) * ple_total_d;
                    dequantize_row(ple_table_.dtype, tb + static_cast<uint64_t>(tid) * ple_table_.row_bytes, dst, ple_total_d);
                    for (uint32_t j = 0; j < ple_total_d; ++j) dst[j] *= tok_sc;
                }
            }
        }
        const float proj_eps = cfg_.rms_norm_eps * static_cast<float>(H);
        for (int r = 0; r < 2; ++r) {
            auto pe_or = ensure_scratch(*devs[r], scs[r]->ple_emb, ple_bytes);
            auto pa_or = ensure_scratch(*devs[r], scs[r]->g4_ple_all, ple_bytes);
            if (!pe_or || !pa_or) return Status::out_of_memory("TP=2 Gemma4 PLE scratch failed");
            if (!pre_uploaded_decode_) {
                if (!(st = devs[r]->copy_to_device_async(*streams[r], **pe_or, 0, ple_h.data(), ple_bytes))) return st;
            }
            const WeightBuf& mproj = (r == 0) ? g4_ple_model_proj_ : tp_peer_g4_ple_model_proj_;
            const WeightBuf& pnorm = (r == 0) ? g4_ple_proj_norm_ : tp_peer_g4_ple_proj_norm_;
            if (!(st = devs[r]->op_gemm(*streams[r], *hs[r], *mproj.buf, **pa_or,
                                        {.M = seq_q, .N = ple_total_d, .K = H, .trans_b = true, .b_dtype = mproj.dtype}))) return st;
            if (!(st = devs[r]->op_rmsnorm(*streams[r], **pa_or, *pnorm.buf, **pa_or,
                                           {.rows = seq_q * cfg_.num_layers, .cols = ple_d, .eps = proj_eps, .add_one = false}))) return st;
            if (!(st = devs[r]->op_add(*streams[r], **pa_or, **pe_or, **pa_or, {.count = seq_q * ple_total_d}))) return st;
            g4_ple_all[r] = *pa_or;
        }
    }

    const uint32_t seq_kv = pos_offset + orig_seq_q;
    const uint32_t g4_n_own_kv = (cfg_.num_kv_shared_layers > 0u && cfg_.num_kv_shared_layers < cfg_.num_layers)
                                     ? (cfg_.num_layers - cfg_.num_kv_shared_layers) : cfg_.num_layers;
    bool attn_prenorm_ready = false;
    bool shortcut_prenorm_ready = false;

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (l == g4_n_own_kv && (prune_shared_kv_to_last || skip_shared_kv_layers) && seq_q > 1u && !dflash2_tap_active_) {
            if (skip_shared_kv_layers) {
                break;
            }
            const std::size_t last_h_off = static_cast<std::size_t>(seq_q - 1u) * stream_dim * sizeof(float);
            const std::size_t one_h_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
            const std::size_t ple_row_bytes = static_cast<std::size_t>(cfg_.num_layers) * cfg_.gemma4_ple_dim * sizeof(float);
            const std::size_t ple_last_off = static_cast<std::size_t>(seq_q - 1u) * ple_row_bytes;
            for (int r = 0; r < 2; ++r) {
                BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                auto h1_or = ensure_scratch(*devs[r], alt, one_h_bytes);
                if (!h1_or) return h1_or.status();
                if (!(st = devs[r]->copy_buffer(*streams[r], *hs[r], last_h_off, **h1_or, 0, one_h_bytes))) return st;
                hs[r] = *h1_or;
                if (g4_ple_all[r]) {
                    if (!(st = devs[r]->copy_buffer(*streams[r], *g4_ple_all[r], ple_last_off, *g4_ple_all[r], 0, ple_row_bytes))) return st;
                }
            }
            attn_prenorm_ready = false;
            pos_offset += (seq_q - 1u);
            seq_q = 1u;
            h_bytes = static_cast<std::size_t>(H) * sizeof(float);
            stream_bytes = one_h_bytes;
            last_trunk_pruned_ = true;
        }
        LayerWeights* lws[2] = {&layers_[l], &tp_peer_layers_[l]};

        // ---- 2a. Optional PLE (Qwen4 layer 1): lookup once on host, broadcast to both GPUs ----
        if (lws[0]->ple.active && ple_table_.valid() && !tokens.empty()) {
            if (!(st = flush_pending_hc())) return st;
            const uint32_t ple_ed = ple_state_.embed_dim();
            const std::size_t ple_bytes = static_cast<std::size_t>(seq_q) * ple_ed * sizeof(float);
            std::vector<float> ple_emb_h;
            if (!pre_uploaded_decode_) {
                ple_emb_h.assign(static_cast<std::size_t>(seq_q) * ple_ed, 0.0f);
                ple_hash_and_gather_f32(ple_state_, ple_table_, tokens,
                                        cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                        cfg_.ple_head_offsets, ple_emb_h.data());
            }
            const PleGpuParams pp{
                .seq_len = seq_q, .hidden_dim = H, .hc_count = HC,
                .conv_width = ple_state_.conv_width, .dilation = ple_state_.dilation,
                .rms_eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one,
            };
            for (int r = 0; r < 2; ++r) {
                auto pe = ensure_scratch(*devs[r], scs[r]->ple_emb, ple_bytes);
                auto pk = ensure_scratch(*devs[r], scs[r]->hc_gate, stream_bytes);
                auto pv = ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                if (!pe || !pk || !pv) return Status::out_of_memory("TP=2 PLE scratch failed");
                if (!pre_uploaded_decode_) {
                    if (!(st = devs[r]->copy_to_device_async(*streams[r], **pe, 0, ple_emb_h.data(), ple_bytes))) return st;
                }
                if (!(st = devs[r]->op_gemm(*streams[r], **pe, *lws[r]->ple.key_proj.buf, **pk,
                                            {.M = seq_q, .N = stream_dim, .K = ple_ed, .trans_b = true, .alpha = lws[r]->ple.key_proj.tensor_scale, .b_dtype = lws[r]->ple.key_proj.dtype}))) return st;
                if (!(st = devs[r]->op_gemm(*streams[r], **pe, *lws[r]->ple.value_proj.buf, **pv,
                                            {.M = seq_q, .N = H, .K = ple_ed, .trans_b = true, .alpha = lws[r]->ple.value_proj.tensor_scale, .b_dtype = lws[r]->ple.value_proj.dtype, .reuse_a_preq = true}))) return st;
                if (mtp_.snap_active && seq_q > 1u && seq_q <= MtpState::kMaxSnaps) {
                    const std::size_t pk_row_b = static_cast<std::size_t>(stream_dim) * sizeof(float);
                    const std::size_t pv_row_b = static_cast<std::size_t>(H) * sizeof(float);
                    auto pk1 = ensure_scratch(*devs[r], mtp_.ple_1_pk[r], pk_row_b);
                    auto pv1 = ensure_scratch(*devs[r], mtp_.ple_1_pv[r], pv_row_b);
                    auto h1s = ensure_scratch(*devs[r], mtp_.ple_1_h[r], pk_row_b);
                    if (!pk1 || !pv1 || !h1s) return Status::out_of_memory("MTP PLE 1-tok scratch failed");
                    PleGpuParams pp1 = pp;
                    pp1.seq_len = 1u;
                    for (uint32_t t = 0u; t < seq_q; ++t) {
                        if (!(st = devs[r]->copy_buffer(*streams[r], **pk, t * pk_row_b, **pk1, 0, pk_row_b))) return st;
                        if (!(st = devs[r]->copy_buffer(*streams[r], **pv, t * pv_row_b, **pv1, 0, pv_row_b))) return st;
                        if (!(st = devs[r]->copy_buffer(*streams[r], *hs[r], t * pk_row_b, **h1s, 0, pk_row_b))) return st;
                        if (!(st = devs[r]->op_ple_gate_conv_add(*streams[r], **pk1, **pv1,
                                                                 *lws[r]->ple.norm_key_dev, *lws[r]->ple.norm_query_dev,
                                                                 *lws[r]->ple.norm_conv_dev, *lws[r]->ple.conv1d_dev,
                                                                 *lws[r]->ple.conv_hist_dev, **h1s, pp1))) return st;
                        if (!(st = devs[r]->copy_buffer(*streams[r], **h1s, 0, *hs[r], t * pk_row_b, pk_row_b))) return st;
                        if (t + 1u < seq_q && mtp_.snap_ple[t][r]) {
                            if (!(st = devs[r]->copy_buffer(*streams[r], *lws[r]->ple.conv_hist_dev, 0,
                                                            *mtp_.snap_ple[t][r], 0,
                                                            lws[r]->ple.conv_hist_dev->size_bytes()))) return st;
                        }
                    }
                } else {
                    if (!(st = devs[r]->op_ple_gate_conv_add(*streams[r], **pk, **pv,
                                                             *lws[r]->ple.norm_key_dev, *lws[r]->ple.norm_query_dev,
                                                             *lws[r]->ple.norm_conv_dev, *lws[r]->ple.conv1d_dev,
                                                             *lws[r]->ple.conv_hist_dev, *hs[r], pp))) return st;
                }
            }
            tp_mark(tp_ple_ms);
        }

        // ---- 2b. Pre-Attention / GDN Norm or HC Read on BOTH GPUs concurrently ----
        BufferPtr norm_b[2], proj_out[2], attn_hc_inj[2], shortcut_b[2];
        for (int r = 0; r < 2; ++r) {
            auto nb = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
            auto po = ensure_scratch(*devs[r], scs[r]->proj_out, h_bytes);
            if (!nb || !po) return Status::out_of_memory("TP=2 attn scratch failed");
            norm_b[r] = *nb;
            proj_out[r] = *po;
            if (cfg_.is_hc() && cfg_.hc_static) {
                if (lws[r]->shc_moe_read.buf && lws[r]->ffn_pre_exp_norm.buf) {
                    auto sb = ensure_scratch(*devs[r], scs[r]->moe_shortcut, h_bytes);
                    if (!sb) return sb.status();
                    shortcut_b[r] = *sb;
                    if (!shortcut_prenorm_ready) {
                        if (!(st = run_static_hc_read(*devs[r], *hs[r], *lws[r]->shc_moe_read.buf, *lws[r]->ffn_pre_exp_norm.buf, *shortcut_b[r], seq_q))) return st;
                    }
                }
                if (!attn_prenorm_ready) {
                    if (!(st = run_static_hc_read(*devs[r], *hs[r], *lws[r]->shc_attn.read.buf, *lws[r]->attn_norm.buf, *norm_b[r], seq_q))) return st;
                }
            } else if (cfg_.is_hc()) {
                auto inj = ensure_scratch(*devs[r], scs[r]->hc_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
                if (!inj) return inj.status();
                attn_hc_inj[r] = *inj;
                if (!(st = run_hc_read(*devs[r], *hs[r], lws[r]->hc_attn, *norm_b[r], attn_hc_inj[r].get(), seq_q,
                                       pending_hc_y[r].get(), pending_hc_inj[r].get()))) return st;
                pending_hc_y[r].reset();
                pending_hc_inj[r].reset();
            } else if (!attn_prenorm_ready) {
                if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lws[r]->attn_norm.buf, *norm_b[r],
                                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
            }
        }
        attn_prenorm_ready = false;
        shortcut_prenorm_ready = false;
        tp_mark(tp_hc_ms);

        // ---- 2c. Head-Split GDN/GDP OR Attention on BOTH GPUs concurrently ----
        if (lws[0]->is_gdn) {
            const uint32_t R = std::max<uint32_t>(1u, cfg_.gdn_householder_count);
            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                const uint32_t conv_d = lw.gdn_state.conv_dim;
                const uint32_t nv = lw.gdn_state.n_v_heads;
                const uint32_t hv = lw.gdn_state.head_v_dim;
                const uint32_t v_dim = nv * hv;
                const bool has_qkvz = (lw.gdn_in_qkvz.buf != nullptr);
                const bool has_ba   = (lw.gdn_in_ba.buf != nullptr);
                const uint32_t qkvz_cols = has_qkvz ? (conv_d + v_dim) : conv_d;
                const uint32_t ba_cols   = has_ba ? (2u * nv) : (R * nv);

                auto qkvz_or = ensure_scratch(*devs[r], scs[r]->gdn_qkvz, static_cast<std::size_t>(seq_q) * qkvz_cols * sizeof(float));
                auto gdn_o   = ensure_scratch(*devs[r], scs[r]->gdn_out, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                if (!qkvz_or || !gdn_o) return Status::out_of_memory("TP=2 GDN scratch failed");

                BufferPtr z_sep, ba_b, a_sep;
                bool gdn_multi_done = false;
                const bool qkv_is_q8 = has_qkvz ? (lw.gdn_in_qkvz.dtype == DType::Q8_0)
                                                : (lw.gdn_in_qkv.buf != nullptr && lw.gdn_in_qkv.dtype == DType::Q8_0);
                if (seq_q <= 6u && qkv_is_q8) {
                    Device::GemmMultiOut mouts[4];
                    uint32_t mcnt = 0u;
                    if (has_qkvz) {
                        mouts[mcnt++] = {lw.gdn_in_qkvz.buf.get(), qkvz_or->get(), qkvz_cols, 0u, qkvz_cols, DType::Q8_0, lw.gdn_in_qkvz.tensor_scale, 0.0f};
                    } else {
                        mouts[mcnt++] = {lw.gdn_in_qkv.buf.get(), qkvz_or->get(), conv_d, 0u, conv_d, DType::Q8_0, lw.gdn_in_qkv.tensor_scale, 0.0f};
                    }
                    bool all_q8 = true;
                    if (!has_qkvz && lw.gdn_in_z.buf) {
                        if (lw.gdn_in_z.dtype == DType::Q8_0) {
                            auto zb = ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                            if (!zb) return zb.status();
                            z_sep = *zb;
                            mouts[mcnt++] = {lw.gdn_in_z.buf.get(), z_sep.get(), v_dim, 0u, v_dim, DType::Q8_0, lw.gdn_in_z.tensor_scale, 0.0f};
                        } else {
                            all_q8 = false;
                        }
                    }
                    if (has_ba) {
                        if (lw.gdn_in_ba.dtype == DType::Q8_0) {
                            auto bab = ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                            if (!bab) return bab.status();
                            ba_b = *bab;
                            mouts[mcnt++] = {lw.gdn_in_ba.buf.get(), ba_b.get(), ba_cols, 0u, ba_cols, DType::Q8_0, lw.gdn_in_ba.tensor_scale, 0.0f};
                        } else {
                            all_q8 = false;
                        }
                    } else {
                        if (lw.gdn_in_b.buf) {
                            if (lw.gdn_in_b.dtype == DType::Q8_0) {
                                auto bb = ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                                if (!bb) return bb.status();
                                ba_b = *bb;
                                mouts[mcnt++] = {lw.gdn_in_b.buf.get(), ba_b.get(), R * nv, 0u, R * nv, DType::Q8_0, lw.gdn_in_b.tensor_scale, 0.0f};
                            } else {
                                all_q8 = false;
                            }
                        }
                        if (lw.gdn_in_a.buf) {
                            if (lw.gdn_in_a.dtype == DType::Q8_0) {
                                auto ab = ensure_scratch(*devs[r], scs[r]->attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                                if (!ab) return ab.status();
                                a_sep = *ab;
                                mouts[mcnt++] = {lw.gdn_in_a.buf.get(), a_sep.get(), nv, 0u, nv, DType::Q8_0, lw.gdn_in_a.tensor_scale, 0.0f};
                            } else {
                                all_q8 = false;
                            }
                        }
                    }
                    if (all_q8 && mcnt >= 2u && devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, mcnt, seq_q, H).is_ok()) {
                        gdn_multi_done = true;
                    }
                }
                if (!gdn_multi_done) {
                    if (has_qkvz) {
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_qkvz.buf, **qkvz_or,
                                                    {.M = seq_q, .N = qkvz_cols, .K = H, .trans_b = true, .alpha = lw.gdn_in_qkvz.tensor_scale, .b_dtype = lw.gdn_in_qkvz.dtype, .reuse_a_preq = true}))) return st;
                    } else {
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_qkv.buf, **qkvz_or,
                                                    {.M = seq_q, .N = conv_d, .K = H, .trans_b = true, .alpha = lw.gdn_in_qkv.tensor_scale, .b_dtype = lw.gdn_in_qkv.dtype, .reuse_a_preq = true}))) return st;
                    }
                    if (!has_qkvz && lw.gdn_in_z.buf) {
                        auto zb = ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                        if (!zb) return zb.status();
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_z.buf, **zb,
                                                    {.M = seq_q, .N = v_dim, .K = H, .trans_b = true, .alpha = lw.gdn_in_z.tensor_scale, .b_dtype = lw.gdn_in_z.dtype, .reuse_a_preq = true}))) return st;
                        z_sep = *zb;
                    }
                    if (has_ba) {
                        auto bab = ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                        if (!bab) return bab.status();
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_ba.buf, **bab,
                                                    {.M = seq_q, .N = ba_cols, .K = H, .trans_b = true, .alpha = lw.gdn_in_ba.tensor_scale, .b_dtype = lw.gdn_in_ba.dtype, .reuse_a_preq = true}))) return st;
                        ba_b = *bab;
                    } else {
                        if (lw.gdn_in_b.buf) {
                            auto bb = ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                            if (!bb) return bb.status();
                            if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_b.buf, **bb,
                                                        {.M = seq_q, .N = R * nv, .K = H, .trans_b = true, .alpha = lw.gdn_in_b.tensor_scale, .b_dtype = lw.gdn_in_b.dtype, .reuse_a_preq = true}))) return st;
                            ba_b = *bb;
                        }
                        if (lw.gdn_in_a.buf) {
                            auto ab = ensure_scratch(*devs[r], scs[r]->attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                            if (!ab) return ab.status();
                            if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_a.buf, **ab,
                                                        {.M = seq_q, .N = nv, .K = H, .trans_b = true, .alpha = lw.gdn_in_a.tensor_scale, .b_dtype = lw.gdn_in_a.dtype, .reuse_a_preq = true}))) return st;
                            a_sep = *ab;
                        }
                    }
                }
            }
            tp_mark(tp_gdn_proj_ms);

            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                const uint32_t conv_d = lw.gdn_state.conv_dim;
                const uint32_t nv = lw.gdn_state.n_v_heads;
                const uint32_t hv = lw.gdn_state.head_v_dim;
                const uint32_t v_dim = nv * hv;
                const bool has_qkvz = (lw.gdn_in_qkvz.buf != nullptr);
                const bool has_ba   = (lw.gdn_in_ba.buf != nullptr);
                const GdnGpuParams gp{
                    .seq_len = seq_q, .conv_dim = conv_d, .conv_kernel = lw.gdn_state.conv_kernel,
                    .n_k_heads = lw.gdn_state.n_k_heads, .n_v_heads = nv, .head_k_dim = lw.gdn_state.head_k_dim, .head_v_dim = hv,
                    .qkvz_stride = has_qkvz ? (conv_d + v_dim) : conv_d,
                    .ba_stride = has_ba ? (2u * nv) : (R * nv),
                    .norm_eps = cfg_.rms_norm_eps,
                    .a_is_neg_exp = lw.gdn_a_is_neg_exp,
                    .sigmoid_gate = cfg_.gdn_sigmoid_gate,
                    .tiled_v_heads = cfg_.gdn_tiled_v_heads,
                    .householder_count = R,
                    .decay_min = cfg_.gdn_decay_min,
                    .gate_before_norm = cfg_.gdn_gate_before_norm,
                };
                Buffer* sc_slab = (mtp_.snap_active && seq_q > 1u && seq_q <= MtpState::kMaxSnaps && l < mtp_.snap_conv_slab.size())
                                      ? mtp_.snap_conv_slab[l][r].get() : nullptr;
                Buffer* ss_slab = (mtp_.snap_active && seq_q > 1u && seq_q <= MtpState::kMaxSnaps && l < mtp_.snap_ssm_slab.size())
                                      ? mtp_.snap_ssm_slab[l][r].get() : nullptr;
                if (!(st = devs[r]->op_gdn_step(
                          *streams[r], *scs[r]->gdn_qkvz,
                          (!has_qkvz && lw.gdn_in_z.buf) ? scs[r]->q_gate.get() : nullptr,
                          *scs[r]->gdn_ba,
                          (!has_ba && lw.gdn_in_a.buf) ? scs[r]->attn_out.get() : nullptr,
                          *lw.gdn_conv_w_dev, lw.gdn_a_log_dev.get(), lw.gdn_dt_bias_dev.get(),
                          lw.gdn_norm_w_dev.get(), *lw.gdn_conv_state_dev, *lw.gdn_ssm_state_dev,
                          *scs[r]->gdn_out, gp, sc_slab, ss_slab))) return st;
            }
            tp_mark(tp_gdn_step_ms);

            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                const uint32_t v_dim = lw.gdn_state.n_v_heads * lw.gdn_state.head_v_dim;
                if (!(st = devs[r]->op_gemm(*streams[r], *scs[r]->gdn_out, *lw.gdn_out.buf, *proj_out[r],
                                            {.M = seq_q, .N = H, .K = v_dim, .trans_b = true, .alpha = lw.gdn_out.tensor_scale, .b_dtype = lw.gdn_out.dtype, .reuse_a_preq = true}))) return st;
            }
            const bool fuse_attn_shc = (cfg_.is_hc() && cfg_.hc_static && !lws[0]->post_attn_norm.buf);
            const bool fuse_attn_dhc = (cfg_.is_hc() && !cfg_.hc_static && !lws[0]->post_attn_norm.buf &&
                                        seq_q <= 8u && lws[0]->has_ffn && lws[0]->hc_ffn.norm.buf != nullptr);
            if (!fuse_attn_shc && !fuse_attn_dhc) {
                std::vector<Buffer*> ar_ptrs = {proj_out[0].get(), proj_out[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
            }
            tp_mark(tp_gdn_out_ms);
        } else {
            // Head-Split Attention on BOTH GPUs concurrently (supports per-layer head_dim, shared-KV, attn_k_eq_v, v_norm, proportional_rope)!
            const uint32_t lhd = cfg_.layer_hd(l);
            const uint32_t layer_rdim = (l < cfg_.layer_rope_dim.size() && cfg_.layer_rope_dim[l] > 0u) ? cfg_.layer_rope_dim[l] : cfg_.rope_dim;
            const int32_t kv_src_l = cfg_.kv_source_layer(l);
            const uint32_t kv_layer = (kv_src_l >= 0) ? static_cast<uint32_t>(kv_src_l) : l;
            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                const uint32_t sq_h = lw.tp_num_q_heads;
                const uint32_t skv_h = lw.tp_num_kv_heads;
                const uint32_t sq_dim = sq_h * lhd;
                const uint32_t skv_dim = skv_h * lhd;
                auto qb = ensure_scratch(*devs[r], scs[r]->q, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                if (!qb) return Status::out_of_memory("TP=2 Q scratch failed");
                BufferPtr k_ptr, v_ptr;
                if (kv_src_l < 0) {
                    auto kb = ensure_scratch(*devs[r], scs[r]->k, static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
                    if (!kb) return Status::out_of_memory("TP=2 K scratch failed");
                    k_ptr = *kb;
                    if (lw.attn_k_eq_v) {
                        v_ptr = k_ptr;
                    } else {
                        auto vb = ensure_scratch(*devs[r], scs[r]->v, static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
                        if (!vb) return Status::out_of_memory("TP=2 V scratch failed");
                        v_ptr = *vb;
                    }
                }

                bool fused_qkvg_done = false;
                if (kv_src_l >= 0) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qb,
                                                {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .alpha = lw.wq.tensor_scale, .b_dtype = lw.wq.dtype, .reuse_a_preq = true}))) return st;
                    fused_qkvg_done = true;
                } else if (lw.attn_has_output_gate) {
                    auto qgb = ensure_scratch(*devs[r], scs[r]->qg, static_cast<std::size_t>(seq_q) * 2u * sq_dim * sizeof(float));
                    auto qgate = ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                    if (!qgb || !qgate) return Status::out_of_memory("TP=2 Q-gate scratch failed");
                    if (!lw.attn_k_eq_v && seq_q <= 6u && lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                        const Device::GemmMultiOut mouts[3] = {
                            {lw.wq.buf.get(), qgb->get(),  2u * sq_dim, 0u, 2u * sq_dim, DType::Q8_0, lw.wq.tensor_scale, 0.0f},
                            {lw.wk.buf.get(), k_ptr.get(), skv_dim,     0u, skv_dim,     DType::Q8_0, lw.wk.tensor_scale, 0.0f},
                            {lw.wv.buf.get(), v_ptr.get(), skv_dim,     0u, skv_dim,     DType::Q8_0, lw.wv.tensor_scale, 0.0f},
                        };
                        if (devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, 3u, seq_q, H).is_ok()) {
                            fused_qkvg_done = true;
                        }
                    }
                    if (!fused_qkvg_done) {
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qgb,
                                                    {.M = seq_q, .N = 2u * sq_dim, .K = H, .trans_b = true, .alpha = lw.wq.tensor_scale, .b_dtype = lw.wq.dtype, .reuse_a_preq = true}))) return st;
                    }
                    if (!(st = devs[r]->op_q_gate_split(*streams[r], **qgb, **qb, **qgate,
                                                        {.tokens = seq_q, .n_heads = sq_h, .head_dim = lhd}))) return st;
                } else {
                    const bool same_dt = (lw.wq.dtype == lw.wk.dtype && (lw.attn_k_eq_v || lw.wq.dtype == lw.wv.dtype) &&
                                          (!lw.attn_gate.buf || lw.wq.dtype == lw.attn_gate.dtype));
                    if (!lw.attn_k_eq_v && same_dt && (lw.wq.dtype == DType::NVFP4_SPLIT || lw.wq.dtype == DType::MXFP8) &&
                        seq_q >= 1u && seq_q <= 6u) {
                        Buffer* g_out = nullptr;
                        if (lw.attn_gate.buf) {
                            auto qgate = ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                            if (!qgate) return qgate.status();
                            g_out = qgate->get();
                        }
                        Status fq = devs[r]->op_fused_qkvg(
                            *streams[r], *norm_b[r],
                            *lw.wq.buf, lw.attn_gate.buf.get(), *lw.wk.buf, *lw.wv.buf,
                            **qb, g_out, *k_ptr, *v_ptr,
                            seq_q, sq_dim, lw.attn_gate.buf ? sq_dim : 0u, skv_dim, skv_dim, H,
                            lw.wq.dtype, lw.wq.tensor_scale, lw.attn_gate.tensor_scale,
                            lw.wk.tensor_scale, lw.wv.tensor_scale, true);
                        if (fq.is_ok()) fused_qkvg_done = true;
                        else if (fq.code() != StatusCode::Unimplemented) return fq;
                    } else if (same_dt && lw.wq.dtype == DType::Q8_0 && !lw.attn_gate.buf &&
                               seq_q >= 1u && seq_q <= 6u) {
                        const Device::GemmMultiOut mouts[3] = {
                            {lw.wq.buf.get(), qb->get(),   sq_dim,  0u, sq_dim,  DType::Q8_0, lw.wq.tensor_scale, 0.0f},
                            {lw.wk.buf.get(), k_ptr.get(), skv_dim, 0u, skv_dim, DType::Q8_0, lw.wk.tensor_scale, 0.0f},
                            {lw.wv.buf.get(), v_ptr.get(), skv_dim, 0u, skv_dim, DType::Q8_0, lw.wv.tensor_scale, 0.0f},
                        };
                        const uint32_t mcnt = lw.attn_k_eq_v ? 2u : 3u;
                        if (devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, mcnt, seq_q, H).is_ok()) {
                            fused_qkvg_done = true;
                        }
                    } else if (!lw.attn_k_eq_v && kv_src_l < 0 && !lw.attn_gate.buf && seq_q == 1u &&
                               lw.wq.dtype == DType::Q4_K && lw.wk.dtype == DType::Q4_K &&
                               (lw.wv.dtype == DType::Q4_K || lw.wv.dtype == DType::Q6_K) &&
                               lw.wq.tensor_scale == 1.0f && lw.wk.tensor_scale == 1.0f && lw.wv.tensor_scale == 1.0f) {
                        Status fq = devs[r]->op_fused_qkv(*streams[r], *norm_b[r],
                                                          *lw.wq.buf, *lw.wk.buf, *lw.wv.buf,
                                                          **qb, *k_ptr, *v_ptr,
                                                          seq_q, sq_dim, skv_dim, H, lw.wq.dtype, lw.wk.dtype, lw.wv.dtype);
                        if (fq.is_ok()) fused_qkvg_done = true;
                        else if (fq.code() != StatusCode::Unimplemented) return fq;
                    }
                    if (!fused_qkvg_done) {
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qb,
                                                    {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .alpha = lw.wq.tensor_scale, .b_dtype = lw.wq.dtype, .reuse_a_preq = true}))) return st;
                        if (lw.attn_gate.buf) {
                            auto qgate = ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                            if (!qgate) return qgate.status();
                            if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.attn_gate.buf, **qgate,
                                                        {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .alpha = lw.attn_gate.tensor_scale, .b_dtype = lw.attn_gate.dtype, .reuse_a_preq = true}))) return st;
                        }
                    }
                }
                if (!fused_qkvg_done && kv_src_l < 0) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wk.buf, *k_ptr,
                                                {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .alpha = lw.wk.tensor_scale, .b_dtype = lw.wk.dtype, .reuse_a_preq = true}))) return st;
                    if (!lw.attn_k_eq_v) {
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wv.buf, *v_ptr,
                                                    {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .alpha = lw.wv.tensor_scale, .b_dtype = lw.wv.dtype, .reuse_a_preq = true}))) return st;
                    }
                }
                if (lw.bq.buf && !(st = devs[r]->op_bias_add(*streams[r], *lw.bq.buf, **qb, {.rows = seq_q, .cols = sq_dim}))) return st;
                if (kv_src_l < 0) {
                    if (lw.bk.buf && !(st = devs[r]->op_bias_add(*streams[r], *lw.bk.buf, *k_ptr, {.rows = seq_q, .cols = skv_dim}))) return st;
                    if (!lw.attn_k_eq_v && lw.bv.buf && !(st = devs[r]->op_bias_add(*streams[r], *lw.bv.buf, *v_ptr, {.rows = seq_q, .cols = skv_dim}))) return st;
                }

                const bool l_no_rope = cfg_.layer_is_no_rope(l);
                const QkNormRopeParams qkrp{
                    .tokens = seq_q, .n_q_heads = sq_h, .n_kv_heads = (kv_src_l >= 0) ? 0u : skv_h,
                    .head_dim = lhd, .pos_offset = pos_offset,
                    .theta = cfg_.layer_theta(l), .eps = cfg_.rms_norm_eps,
                    .neox_style = cfg_.rope_neox, .add_one = cfg_.qk_norm_add_one,
                    .rope_dim = layer_rdim,
                    .weightless_qk_norm = cfg_.weightless_qk_norm,
                    .skip_rope = l_no_rope,
                    .v_norm = cfg_.has_v_norm,
                    .rope_proportional = cfg_.layer_is_rope_proportional(l)};
                if (kv_src_l >= 0) {
                    if (!(st = devs[r]->op_qk_norm_rope(*streams[r], **qb, **qb, lw.q_norm.buf.get(), nullptr, qkrp))) return st;
                } else {
                    bool fused_qk_kv = false;
                    if (kv_cache_.ensure_blocks_for(pos_offset + seq_q).is_ok()) {
                        Status fk = devs[r]->op_qk_norm_rope_kv_store(
                            *streams[r], **qb, *k_ptr, *v_ptr,
                            lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                            kv_cache_.k_buffer_mut(l, static_cast<uint32_t>(r)),
                            kv_cache_.v_buffer_mut(l, static_cast<uint32_t>(r)),
                            qkrp, kv_cache_.kv_dtype());
                        if (fk.is_ok()) fused_qk_kv = true;
                    }
                    if (!fused_qk_kv) {
                        BufferPtr v_norm_buf = v_ptr;
                        if (cfg_.has_v_norm || lw.attn_k_eq_v) {
                            const std::size_t v_elems = static_cast<std::size_t>(seq_q) * skv_dim;
                            std::vector<float> vh(v_elems);
                            if (!(st = devs[r]->copy_from_device(vh.data(), *v_ptr, 0, v_elems * sizeof(float)))) return st;
                            if (cfg_.has_v_norm) {
                                const uint32_t n_vh = seq_q * skv_h;
                                for (uint32_t hi = 0; hi < n_vh; ++hi) {
                                    float* hp = vh.data() + static_cast<std::size_t>(hi) * lhd;
                                    double ss = 0.0;
                                    for (uint32_t d = 0; d < lhd; ++d) ss += static_cast<double>(hp[d]) * hp[d];
                                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / lhd) + cfg_.rms_norm_eps);
                                    for (uint32_t d = 0; d < lhd; ++d) hp[d] *= inv;
                                }
                            }
                            auto vb_or = ensure_scratch(*devs[r], scs[r]->v, v_elems * sizeof(float));
                            if (!vb_or) return vb_or.status();
                            v_norm_buf = *vb_or;
                            if (!(st = devs[r]->copy_to_device(*v_norm_buf, 0, vh.data(), v_elems * sizeof(float)))) return st;
                        }
                        if (l_no_rope && !cfg_.weightless_qk_norm) {
                            if (lw.q_norm.buf && !(st = devs[r]->op_rmsnorm(*streams[r], **qb, *lw.q_norm.buf, **qb,
                                                                            {.rows = seq_q * sq_h, .cols = lhd, .eps = cfg_.rms_norm_eps, .add_one = cfg_.qk_norm_add_one}))) return st;
                            if (lw.k_norm.buf && !(st = devs[r]->op_rmsnorm(*streams[r], *k_ptr, *lw.k_norm.buf, *k_ptr,
                                                                            {.rows = seq_q * skv_h, .cols = lhd, .eps = cfg_.rms_norm_eps, .add_one = cfg_.qk_norm_add_one}))) return st;
                        } else {
                            if (!(st = devs[r]->op_qk_norm_rope(*streams[r], **qb, *k_ptr, lw.q_norm.buf.get(), lw.k_norm.buf.get(), qkrp))) return st;
                        }
                        if (!(st = kv_cache_.append(l, pos_offset, seq_q, *k_ptr, *v_norm_buf, static_cast<uint32_t>(r)))) return st;
                    }
                }
            }
            tp_mark(tp_attn_proj_ms);

            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                const uint32_t sq_h = lw.tp_num_q_heads;
                const uint32_t skv_h = (kv_src_l >= 0) ? ((r == 0) ? layers_[kv_layer].tp_num_kv_heads : tp_peer_layers_[kv_layer].tp_num_kv_heads) : lw.tp_num_kv_heads;
                const uint32_t sq_dim = sq_h * lhd;
                auto ao = ensure_scratch(*devs[r], scs[r]->attn_out, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                if (!ao) return ao.status();
                const bool wo_f16_preq = (lw.wo.dtype == DType::NVFP4_SPLIT || lw.wo.dtype == DType::MXFP8) && seq_q <= 6u;
                const bool wo_q8_preq  = (lw.wo.dtype == DType::Q8_0 || lw.wo.dtype == DType::Q6_K || lw.wo.dtype == DType::Q4_K) && seq_q <= 6u;
                const Buffer* gate_buf = (lw.attn_has_output_gate || lw.attn_gate.buf) ? scs[r]->q_gate.get() : nullptr;
                if (!(st = devs[r]->op_attention(*streams[r], *scs[r]->q,
                                                 kv_cache_.k_buffer(kv_layer, static_cast<uint32_t>(r)),
                                                 kv_cache_.v_buffer(kv_layer, static_cast<uint32_t>(r)), **ao,
                                                 {.seq_q = seq_q, .seq_kv = seq_kv,
                                                  .n_heads = sq_h, .n_kv_heads = skv_h,
                                                  .head_dim = lhd, .pos_offset = pos_offset,
                                                  .scale = cfg_.effective_attn_scale(), .causal = true,
                                                  .sliding_window = cfg_.layer_window(l),
                                                  .logit_softcap = cfg_.attn_logit_softcapping,
                                                  .kv_dtype = kv_cache_.kv_dtype(),
                                                  .out_gate = gate_buf,
                                                  .emit_f16_preq = wo_f16_preq,
                                                  .emit_q8_preq = wo_q8_preq}))) return st;
                if (!(st = devs[r]->op_gemm(*streams[r], **ao, *lw.wo.buf, *proj_out[r],
                                            {.M = seq_q, .N = H, .K = sq_dim, .trans_b = true, .alpha = lw.wo.tensor_scale, .b_dtype = lw.wo.dtype, .reuse_a_preq = (wo_f16_preq || wo_q8_preq)}))) return st;
            }
            const bool fuse_attn_shc = (cfg_.is_hc() && cfg_.hc_static && !lws[0]->post_attn_norm.buf);
            const bool fuse_attn_dhc = (cfg_.is_hc() && !cfg_.hc_static && !lws[0]->post_attn_norm.buf &&
                                        seq_q <= 8u && lws[0]->has_ffn && lws[0]->hc_ffn.norm.buf != nullptr);
            const bool try_fuse_attn_p2p_sand = (!cfg_.is_hc() && lws[0]->post_attn_norm.buf &&
                                                 lws[0]->has_ffn && lws[0]->ffn_norm.buf &&
                                                 seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
            if (!fuse_attn_shc && !fuse_attn_dhc && !try_fuse_attn_p2p_sand) {
                std::vector<Buffer*> ar_ptrs = {proj_out[0].get(), proj_out[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
            }
            tp_mark(tp_attn_sdpa_ms);
        }

        // ---- 2d. Post-Attention Residual / HC Write + Pre-FFN Norm / HC Read ----
        bool g4_rtr_pre2_fused = false;
        BufferPtr g4_rtr_fused[2], g4_exp_fused[2];
        if (cfg_.is_hc() && cfg_.hc_static && !lws[0]->post_attn_norm.buf) {
            Status fst = Status::unimplemented("try fused write+read");
            if (seq_q <= 8u && cfg_.hc_count == 3u && H <= 4096u && (H & 31u) == 0u) {
                if (lws[0]->has_ffn && lws[0]->shc_ffn.read.buf && lws[0]->ffn_norm.buf) {
                    auto fn0 = ensure_scratch(dev0, sc0.norm, h_bytes);
                    auto fn1 = ensure_scratch(dev1, sc1.norm, h_bytes);
                    if (fn0 && fn1) {
                        fst = dev0.op_allreduce_static_hc_write_read_peer_pair(
                            dev1, *proj_out[0], *proj_out[1], *hs[0], *hs[1],
                            *lws[0]->shc_attn.mix.buf, *lws[1]->shc_attn.mix.buf,
                            *lws[0]->shc_attn.write.buf, *lws[1]->shc_attn.write.buf,
                            *lws[0]->shc_ffn.read.buf, *lws[1]->shc_ffn.read.buf,
                            *lws[0]->ffn_norm.buf, *lws[1]->ffn_norm.buf,
                            **fn0, **fn1,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            seq_q, H, 3u, cfg_.rms_norm_eps, true);
                        if (fst) attn_prenorm_ready = true;
                    }
                } else if (!lws[0]->has_ffn && l + 1u < cfg_.num_layers && !layers_[l + 1u].ple.active &&
                           layers_[l + 1u].shc_attn.read.buf && layers_[l + 1u].attn_norm.buf) {
                    auto nn0 = ensure_scratch(dev0, sc0.norm, h_bytes);
                    auto nn1 = ensure_scratch(dev1, sc1.norm, h_bytes);
                    const bool has_next_sc = (layers_[l + 1u].shc_moe_read.buf != nullptr &&
                                              layers_[l + 1u].ffn_pre_exp_norm.buf != nullptr);
                    BufferPtr nsc0, nsc1;
                    bool sc_ok = true;
                    if (has_next_sc) {
                        auto sb0 = ensure_scratch(dev0, sc0.moe_shortcut, h_bytes);
                        auto sb1 = ensure_scratch(dev1, sc1.moe_shortcut, h_bytes);
                        if (sb0 && sb1) { nsc0 = *sb0; nsc1 = *sb1; }
                        else sc_ok = false;
                    }
                    if (nn0 && nn1 && sc_ok) {
                        fst = dev0.op_allreduce_static_hc_write_read_peer_pair(
                            dev1, *proj_out[0], *proj_out[1], *hs[0], *hs[1],
                            *lws[0]->shc_attn.mix.buf, *lws[1]->shc_attn.mix.buf,
                            *lws[0]->shc_attn.write.buf, *lws[1]->shc_attn.write.buf,
                            *layers_[l + 1u].shc_attn.read.buf, *tp_peer_layers_[l + 1u].shc_attn.read.buf,
                            *layers_[l + 1u].attn_norm.buf, *tp_peer_layers_[l + 1u].attn_norm.buf,
                            **nn0, **nn1,
                            has_next_sc ? layers_[l + 1u].shc_moe_read.buf.get() : nullptr,
                            has_next_sc ? tp_peer_layers_[l + 1u].shc_moe_read.buf.get() : nullptr,
                            has_next_sc ? layers_[l + 1u].ffn_pre_exp_norm.buf.get() : nullptr,
                            has_next_sc ? tp_peer_layers_[l + 1u].ffn_pre_exp_norm.buf.get() : nullptr,
                            has_next_sc ? nsc0.get() : nullptr,
                            has_next_sc ? nsc1.get() : nullptr,
                            seq_q, H, 3u, cfg_.rms_norm_eps, true);
                        if (fst) {
                            attn_prenorm_ready = true;
                            shortcut_prenorm_ready = has_next_sc;
                        }
                    }
                }
            }
            if (!fst) {
                fst = dev0.op_allreduce_static_hc_write_peer_pair(
                    dev1, *proj_out[0], *proj_out[1], *hs[0], *hs[1],
                    *lws[0]->shc_attn.mix.buf, *lws[1]->shc_attn.mix.buf,
                    *lws[0]->shc_attn.write.buf, *lws[1]->shc_attn.write.buf,
                    seq_q, H, cfg_.hc_count);
            }
            if (fst) {
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
            } else {
                std::vector<Buffer*> ar_ptrs = {proj_out[0].get(), proj_out[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
                for (int r = 0; r < 2; ++r) {
                    if (!(st = run_static_hc_write(*devs[r], *hs[r], *lws[r]->shc_attn.mix.buf, *lws[r]->shc_attn.write.buf, *proj_out[r], seq_q))) return st;
                }
            }
        } else if (cfg_.is_hc() && !cfg_.hc_static && !lws[0]->post_attn_norm.buf &&
                   seq_q <= 8u && lws[0]->has_ffn && lws[0]->hc_ffn.norm.buf != nullptr) {
            Status fst = dev0.op_allreduce_hc_write_norm_q8_peer_pair(
                dev1, *proj_out[0], *proj_out[1], *hs[0], *hs[1],
                *attn_hc_inj[0], *attn_hc_inj[1],
                *lws[0]->hc_ffn.norm.buf, *lws[1]->hc_ffn.norm.buf,
                seq_q, H, cfg_.hc_count, cfg_.rms_norm_eps, cfg_.rms_norm_add_one);
            if (fst) {
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
            } else {
                std::vector<Buffer*> ar_ptrs = {proj_out[0].get(), proj_out[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
                for (int r = 0; r < 2; ++r) {
                    pending_hc_y[r] = proj_out[r];
                    pending_hc_inj[r] = attn_hc_inj[r];
                }
            }
        } else {
            bool ffn_pre_fused = false;
            BufferPtr ffn_norm_fused[2];
            if (!cfg_.is_hc() && lws[0]->post_attn_norm.buf && lws[0]->has_ffn && lws[0]->ffn_norm.buf) {
                const bool emit_f16 = (((!lws[0]->is_moe_layer &&
                                         (lws[0]->ffn_up.dtype == DType::NVFP4_SPLIT || lws[0]->ffn_up.dtype == DType::MXFP8)) ||
                                        (cfg_.parallel_dense_and_moe && lws[0]->shexp_up.buf &&
                                         (lws[0]->shexp_up.dtype == DType::NVFP4_SPLIT || lws[0]->shexp_up.dtype == DType::MXFP8))) &&
                                       seq_q <= 6u);
                auto is_q8_in_dt = [](DType dt) { return dt == DType::Q8_0 || dt == DType::Q4_K || dt == DType::Q6_K; };
                const bool emit_q8 = (!emit_f16 && seq_q <= 6u && (H & 31u) == 0u &&
                                      ((!lws[0]->is_moe_layer && is_q8_in_dt(lws[0]->ffn_up.dtype)) ||
                                       (cfg_.parallel_dense_and_moe && lws[0]->shexp_up.buf && is_q8_in_dt(lws[0]->shexp_up.dtype))));
                const bool want_g4_rtr = (cfg_.parallel_dense_and_moe && cfg_.gemma4_router && lws[0]->moe_router_scale.buf && lws[1]->moe_router_scale.buf);
                const bool want_g4_pre2 = (cfg_.parallel_dense_and_moe && lws[0]->pre_ffn_norm_2.buf && lws[1]->pre_ffn_norm_2.buf);
                const bool emit_exp_q8  = (want_g4_pre2 && seq_q <= 6u && (H & 31u) == 0u && lws[0]->moe_up_exps.dtype == DType::Q8_0);
                const bool emit_exp_f16 = (want_g4_pre2 && seq_q <= 6u && (H & 31u) == 0u && lws[0]->moe_up_exps.dtype == DType::NVFP4_SPLIT);
                const bool deferred_ar = (!lws[0]->is_gdn && seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
                if (deferred_ar) {
                    BufferPtr hn_b[2], fn_b[2], rb_b[2], eb_b[2];
                    for (int r = 0; r < 2; ++r) {
                        BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                        auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                        auto fn = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                        if (!hn || !fn) return Status::out_of_memory("TP=2 fused P2P attn scratch failed");
                        hn_b[r] = *hn;
                        fn_b[r] = *fn;
                        if (want_g4_rtr) {
                            auto rb = ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                            if (!rb) return rb.status();
                            rb_b[r] = *rb;
                        }
                        if (want_g4_pre2) {
                            auto eb = ensure_scratch(*devs[r], scs[r]->co_norm, h_bytes);
                            if (!eb) return eb.status();
                            eb_b[r] = *eb;
                        }
                    }
                    Status fst = dev0.op_allreduce_postnorm_add_prenorm_peer_pair(
                        dev1, *proj_out[0], *proj_out[1], *hs[0], *hs[1],
                        *lws[0]->post_attn_norm.buf, *lws[1]->post_attn_norm.buf,
                        *lws[0]->ffn_norm.buf, *lws[1]->ffn_norm.buf,
                        *hn_b[0], *hn_b[1], *fn_b[0], *fn_b[1],
                        seq_q, H, cfg_.effective_post_norm_eps(), cfg_.rms_norm_eps,
                        cfg_.rms_norm_add_one, emit_f16, emit_q8,
                        want_g4_rtr ? lws[0]->moe_router_scale.buf.get() : nullptr,
                        want_g4_rtr ? lws[1]->moe_router_scale.buf.get() : nullptr,
                        want_g4_rtr ? rb_b[0].get() : nullptr,
                        want_g4_rtr ? rb_b[1].get() : nullptr,
                        want_g4_pre2 ? lws[0]->pre_ffn_norm_2.buf.get() : nullptr,
                        want_g4_pre2 ? lws[1]->pre_ffn_norm_2.buf.get() : nullptr,
                        want_g4_pre2 ? eb_b[0].get() : nullptr,
                        want_g4_pre2 ? eb_b[1].get() : nullptr,
                        emit_exp_q8, emit_exp_f16);
                    if (fst.is_ok()) {
                        ++stats_.all_reduce_collectives;
                        stats_.cross_device_bytes += h_bytes * 2u;
                        hs[0] = hn_b[0]; hs[1] = hn_b[1];
                        ffn_norm_fused[0] = fn_b[0]; ffn_norm_fused[1] = fn_b[1];
                        if (want_g4_rtr) { g4_rtr_fused[0] = rb_b[0]; g4_rtr_fused[1] = rb_b[1]; }
                        if (want_g4_pre2) { g4_exp_fused[0] = eb_b[0]; g4_exp_fused[1] = eb_b[1]; }
                        g4_rtr_pre2_fused = (want_g4_rtr || want_g4_pre2);
                        ffn_pre_fused = true;
                    } else {
                        if (fst.code() != StatusCode::Unimplemented) return fst;
                        std::vector<Buffer*> ar_ptrs = {proj_out[0].get(), proj_out[1].get()};
                        if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                        ++stats_.all_reduce_collectives;
                        stats_.cross_device_bytes += h_bytes * 2u;
                    }
                }
                if (!ffn_pre_fused) {
                    bool ok_both = true;
                    for (int r = 0; r < 2; ++r) {
                        auto& lw = *lws[r];
                        BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                        auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                        auto fn = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                        if (!hn || !fn) return Status::out_of_memory("TP=2 fused attn post/pre scratch failed");
                        Status fs = devs[r]->op_postnorm_add_prenorm(
                            *streams[r], *proj_out[r], *hs[r], *lw.post_attn_norm.buf, *lw.ffn_norm.buf,
                            **hn, **fn, seq_q, H, cfg_.effective_post_norm_eps(), cfg_.rms_norm_eps,
                            cfg_.rms_norm_add_one, emit_f16, 1.0f, emit_q8);
                        if (!fs.is_ok()) {
                            if (fs.code() != StatusCode::Unimplemented) return fs;
                            ok_both = false;
                            break;
                        }
                        hs[r] = *hn;
                        ffn_norm_fused[r] = *fn;
                    }
                    ffn_pre_fused = ok_both;
                }
            }
            if (!ffn_pre_fused) {
                for (int r = 0; r < 2; ++r) {
                    auto& lw = *lws[r];
                    if (lw.post_attn_norm.buf) {
                        auto pn = ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                        if (!pn) return pn.status();
                        if (!(st = devs[r]->op_rmsnorm(*streams[r], *proj_out[r], *lw.post_attn_norm.buf, **pn,
                                                       {.rows = seq_q, .cols = H, .eps = cfg_.effective_post_norm_eps(), .add_one = cfg_.rms_norm_add_one}))) return st;
                        proj_out[r] = *pn;
                    }
                    if (cfg_.is_hc() && cfg_.hc_static) {
                        if (!(st = run_static_hc_write(*devs[r], *hs[r], *lw.shc_attn.mix.buf, *lw.shc_attn.write.buf, *proj_out[r], seq_q))) return st;
                    } else if (cfg_.is_hc()) {
                        if (seq_q <= 8u && lw.has_ffn) {
                            pending_hc_y[r] = proj_out[r];
                            pending_hc_inj[r] = attn_hc_inj[r];
                        } else {
                            if (!(st = run_hc_write(*devs[r], *proj_out[r], *attn_hc_inj[r], *hs[r], seq_q))) return st;
                        }
                    } else {
                        BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                        auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                        if (!hn) return hn.status();
                        if (!(st = devs[r]->op_add(*streams[r], *hs[r], *proj_out[r], **hn, {.count = seq_q * H}))) return st;
                        hs[r] = *hn;
                    }
                }
            }
            if (!lws[0]->has_ffn) continue;
            // Hand off ffn_pre_fused via norm_b reuse below
            if (ffn_pre_fused) {
                // Skip pre-FFN norm loop below
                scs[0]->norm = ffn_norm_fused[0];
                scs[1]->norm = ffn_norm_fused[1];
                attn_prenorm_ready = true; // temporarily signals ffn_prenorm_done
            }
        }
        if (!lws[0]->has_ffn) continue;

        const bool ffn_prenorm_done = attn_prenorm_ready;
        attn_prenorm_ready = false;
        BufferPtr ffn_norm_b[2], ffn_hc_inj[2];
        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            auto fn = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
            if (!fn) return fn.status();
            ffn_norm_b[r] = *fn;
            if (ffn_prenorm_done) continue;
            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = run_static_hc_read(*devs[r], *hs[r], *lw.shc_ffn.read.buf, *lw.ffn_norm.buf, *ffn_norm_b[r], seq_q))) return st;
            } else if (cfg_.is_hc()) {
                auto inj = ensure_scratch(*devs[r], scs[r]->hc_inj_b, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
                if (!inj) return inj.status();
                ffn_hc_inj[r] = *inj;
                if (!(st = run_hc_read(*devs[r], *hs[r], lw.hc_ffn, *ffn_norm_b[r], ffn_hc_inj[r].get(), seq_q,
                                       pending_hc_y[r].get(), pending_hc_inj[r].get()))) return st;
                pending_hc_y[r].reset();
                pending_hc_inj[r].reset();
            } else {
                if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lw.ffn_norm.buf, *ffn_norm_b[r],
                                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
            }
        }
        tp_mark(tp_hc_ms);

        // ---- 2e. FF-Split Dense FFN OR MoE FFN on BOTH GPUs concurrently ----
        BufferPtr down_b[2];
        if (!lws[0]->is_moe_layer) {
            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                const uint32_t ff = lw.layer_ffn_dim;
                const std::size_t ff_bytes = static_cast<std::size_t>(seq_q) * ff * sizeof(float);
                auto ub = ensure_scratch(*devs[r], scs[r]->up, ff_bytes);
                auto ab = ensure_scratch(*devs[r], scs[r]->act, ff_bytes);
                auto db = ensure_scratch(*devs[r], scs[r]->down, h_bytes);
                if (!ub || !ab || !db) return Status::out_of_memory("TP=2 dense FFN scratch failed");
                down_b[r] = *db;
                if (lw.ffn_gate.buf) {
                    bool fused_gu_done = false;
                    if (!cfg_.use_gelu && lw.ffn_gate.dtype == lw.ffn_up.dtype &&
                        (lw.ffn_gate.dtype == DType::NVFP4_SPLIT || lw.ffn_gate.dtype == DType::MXFP8) &&
                        seq_q >= 1u && seq_q <= 6u) {
                        const bool emit_down_f16 = (lw.ffn_down.dtype == DType::NVFP4_SPLIT || lw.ffn_down.dtype == DType::MXFP8);
                        Status fg = devs[r]->op_fused_gate_up_silu_scaled(
                            *streams[r], *ffn_norm_b[r], *lw.ffn_gate.buf, *lw.ffn_up.buf, **ab,
                            seq_q, ff, H, lw.ffn_gate.dtype,
                            lw.ffn_gate.tensor_scale, lw.ffn_up.tensor_scale,
                            false, ffn_prenorm_done, emit_down_f16);
                        if (fg.is_ok()) fused_gu_done = true;
                        else if (fg.code() != StatusCode::Unimplemented) return fg;
                    }
                    if (!fused_gu_done && seq_q == 1u && lw.ffn_gate.dtype == lw.ffn_up.dtype &&
                        (lw.ffn_gate.dtype == DType::Q8_0 || lw.ffn_gate.dtype == DType::Q4_K) &&
                        lw.ffn_gate.tensor_scale == 1.0f && lw.ffn_up.tensor_scale == 1.0f) {
                        Status fg = devs[r]->op_fused_gate_up_silu(
                            *streams[r], *ffn_norm_b[r], *lw.ffn_gate.buf, *lw.ffn_up.buf, **ab,
                            1u, ff, H, lw.ffn_gate.dtype, lw.ffn_up.dtype, cfg_.use_gelu);
                        if (fg.is_ok()) fused_gu_done = true;
                        else if (fg.code() != StatusCode::Unimplemented) return fg;
                    }
                    if (!fused_gu_done) {
                        auto gb = ensure_scratch(*devs[r], scs[r]->gate, ff_bytes);
                        if (!gb) return gb.status();
                        bool multi_gu = false;
                        if (seq_q <= 6u && lw.ffn_gate.dtype == DType::Q8_0 && lw.ffn_up.dtype == DType::Q8_0) {
                            const Device::GemmMultiOut mouts[2] = {
                                {lw.ffn_gate.buf.get(), gb->get(), ff, 0u, ff, DType::Q8_0, lw.ffn_gate.tensor_scale, 0.0f},
                                {lw.ffn_up.buf.get(),   ub->get(), ff, 0u, ff, DType::Q8_0, lw.ffn_up.tensor_scale,   0.0f},
                            };
                            if (devs[r]->op_gemm_multi(*streams[r], *ffn_norm_b[r], mouts, 2u, seq_q, H).is_ok()) multi_gu = true;
                        }
                        if (!multi_gu) {
                            if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.ffn_gate.buf, **gb,
                                                        {.M = seq_q, .N = ff, .K = H, .trans_b = true, .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype, .reuse_a_preq = ffn_prenorm_done}))) return st;
                            if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.ffn_up.buf, **ub,
                                                        {.M = seq_q, .N = ff, .K = H, .trans_b = true, .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype, .reuse_a_preq = true}))) return st;
                        }
                        const bool silu_q8 = (seq_q <= 6u && (lw.ffn_down.dtype == DType::Q8_0 || lw.ffn_down.dtype == DType::Q4_K || lw.ffn_down.dtype == DType::Q6_K) && (ff & 31u) == 0u);
                        if (!(st = devs[r]->op_silu_mul(*streams[r], **gb, **ub, **ab,
                                                        {.count = seq_q * ff, .gelu = cfg_.use_gelu,
                                                         .emit_q8_preq = silu_q8, .preq_rows = seq_q, .preq_cols = ff}))) return st;
                    }
                } else {
                    if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.ffn_up.buf, **ub,
                                                {.M = seq_q, .N = ff, .K = H, .trans_b = true, .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype, .reuse_a_preq = true}))) return st;
                    if (!(st = run_relu_clamp_sqr(*devs[r], **ub, **ab, seq_q * ff))) return st;
                }
                if (!(st = devs[r]->op_gemm(*streams[r], **ab, *lw.ffn_down.buf, *down_b[r],
                                            {.M = seq_q, .N = H, .K = ff, .trans_b = true, .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype, .reuse_a_preq = true}))) return st;
            }
            const bool fuse_ffn_shc = (cfg_.is_hc() && cfg_.hc_static && !lws[0]->post_ffn_norm.buf);
            const bool has_g4_ple_here = (g4_ple_all[0] && lws[0]->g4_ple_inp_gate.buf &&
                                          lws[0]->g4_ple_proj.buf && lws[0]->g4_ple_post_norm.buf);
            const bool try_fuse_ffn_p2p_sand = (!cfg_.is_hc() &&
                                                lws[0]->post_ffn_norm.buf &&
                                                (has_g4_ple_here ||
                                                 ((l + 1u < cfg_.num_layers) && !layers_[l + 1u].ple.active &&
                                                  layers_[l + 1u].attn_norm.buf)) &&
                                                seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
            if (!fuse_ffn_shc && !try_fuse_ffn_p2p_sand) {
                std::vector<Buffer*> ar_ptrs = {down_b[0].get(), down_b[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
            }
            tp_mark(tp_dense_ms);
        } else if (cfg_.parallel_dense_and_moe) {
            // Gemma 4 26B-A4B: TP-split dense MLP + Expert-Parallel MoE (64+64 whole experts) -> Fused Dual-Arm P2P AllReduce!
            const uint32_t E = cfg_.num_experts;
            const uint32_t K_top = cfg_.num_experts_per_tok;
            BufferPtr dense_out[2], moe_out[2];
            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                const uint32_t sff = lw.tp_shexp_ffn_dim;
                const std::size_t sff_b = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                auto sg = ensure_scratch(*devs[r], scs[r]->shexp_gate, sff_b);
                auto su = ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
                auto sa = ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
                auto so = ensure_scratch(*devs[r], scs[r]->shexp_out, h_bytes);
                auto rl = ensure_scratch(*devs[r], scs[r]->moe_logits, static_cast<std::size_t>(seq_q) * E * sizeof(float));
                auto mo = ensure_scratch(*devs[r], scs[r]->moe_out, h_bytes);
                if (!sg || !su || !sa || !so || !rl || !mo) return Status::out_of_memory("TP=2 Gemma4 parallel MoE scratch failed");
                dense_out[r] = *so;
                moe_out[r] = *mo;

                // Fork aux_stream BEFORE launching MoE on primary stream so HIP Graph keeps the longer
                // MoE arm on queue 1 (0 cross-queue fork/join delay!) and hides the shorter dense MLP arm on queue 2!
                Stream* aux_s = nullptr;
                if (seq_q == 1u && g4_rtr_pre2_fused && sff <= 1152u &&
                    lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 && lw.shexp_down.dtype == DType::Q8_0 &&
                    lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f &&
                    devs[r]->aux_stream() != nullptr && devs[r]->fork_aux_stream().is_ok()) {
                    aux_s = devs[r]->aux_stream();
                }

                // 1) Gemma 4 MoE arm FIRST on primary stream (critical path -> stays on primary HW queue!)
                Buffer* rtr_in = ffn_norm_b[r].get();
                Buffer* exp_in = ffn_norm_b[r].get();
                if (cfg_.gemma4_router && lw.moe_router_scale.buf) {
                    if (g4_rtr_pre2_fused && g4_rtr_fused[r]) {
                        rtr_in = g4_rtr_fused[r].get();
                    } else {
                        auto rb = ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                        if (!rb) return rb.status();
                        if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lw.moe_router_scale.buf, **rb,
                                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
                        rtr_in = rb->get();
                    }
                }
                if (lw.pre_ffn_norm_2.buf) {
                    if (g4_rtr_pre2_fused && g4_exp_fused[r]) {
                        exp_in = g4_exp_fused[r].get();
                    } else {
                        auto en2 = ensure_scratch(*devs[r], scs[r]->co_norm, h_bytes);
                        if (!en2) return en2.status();
                        if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lw.pre_ffn_norm_2.buf, **en2,
                                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
                        exp_in = en2->get();
                    }
                }
                bool fused_rtr_ok = false;
                BufferPtr r_tids, r_tw;
                if (seq_q <= 6u && E <= 128u && !lw.moe_router_bias.buf) {
                    const std::size_t tb = static_cast<std::size_t>(seq_q) * K_top * sizeof(int32_t);
                    auto tid_or = ensure_scratch(*devs[r], scs[r]->moe_gpu_ids, tb);
                    auto tw_or  = ensure_scratch(*devs[r], scs[r]->moe_gpu_w, tb);
                    if (tid_or && tw_or) {
                        Status rs = devs[r]->op_moe_router_topk(
                            *streams[r], *rtr_in, *lw.moe_router.buf, **tid_or, **tw_or,
                            seq_q, H, E, K_top, lw.moe_router.dtype, lw.moe_router.tensor_scale,
                            cfg_.norm_topk_prob, lw.moe_per_expert_scale_dev.buf.get(),
                            lw.tp_ep_start, lw.tp_ep_count);
                        if (rs.is_ok()) {
                            r_tids = *tid_or;
                            r_tw = *tw_or;
                            fused_rtr_ok = true;
                        } else if (rs.code() != StatusCode::Unimplemented) return rs;
                    }
                }
                if (!fused_rtr_ok) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *rtr_in, *lw.moe_router.buf, **rl,
                                                {.M = seq_q, .N = E, .K = H, .trans_b = true, .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return st;
                }
                const MoeFusedParams mp{
                    .M = seq_q, .H = H, .FF = lw.layer_moe_ffn_dim, .num_experts = E, .top_k = K_top,
                    .norm_topk_prob = fused_rtr_ok ? false : cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                    .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                    .preselected_topk = fused_rtr_ok,
                    .post_topk_expert_scale = fused_rtr_ok ? false : !lw.moe_per_expert_scale.empty(),
                    .ep_start = fused_rtr_ok ? 0u : lw.tp_ep_start, .ep_count = fused_rtr_ok ? 0u : lw.tp_ep_count,
                };
                if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *exp_in, fused_rtr_ok ? *r_tids : **rl,
                                                     *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                     *lw.moe_down_exps.buf, *moe_out[r], mp,
                                                     nullptr, nullptr, nullptr, nullptr,
                                                     fused_rtr_ok ? r_tw.get() : lw.moe_per_expert_scale_dev.buf.get()))) return st;

                // 2) TP-split dense MLP arm SECOND on aux_stream (100% hidden behind MoE!)
                Stream& shexp_s = aux_s ? *aux_s : *streams[r];
                bool fused_sgu = false;
                if (seq_q == 1u && lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 &&
                    lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f) {
                    Status fg = devs[r]->op_fused_gate_up_silu(
                        shexp_s, *ffn_norm_b[r], *lw.shexp_gate.buf, *lw.shexp_up.buf, **sa,
                        1u, sff, H, DType::Q8_0, DType::Q8_0, cfg_.use_gelu);
                    if (fg.is_ok()) fused_sgu = true;
                    else if (fg.code() != StatusCode::Unimplemented) return fg;
                }
                const bool silu_q8 = (seq_q <= 6u && lw.shexp_down.dtype == DType::Q8_0 && (sff & 31u) == 0u);
                if (!fused_sgu) {
                    bool multi_sgu = false;
                    if (seq_q <= 6u && lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0) {
                        const Device::GemmMultiOut mouts[2] = {
                            {lw.shexp_gate.buf.get(), sg->get(), sff, 0u, sff, DType::Q8_0, lw.shexp_gate.tensor_scale, 0.0f},
                            {lw.shexp_up.buf.get(),   su->get(), sff, 0u, sff, DType::Q8_0, lw.shexp_up.tensor_scale,   0.0f},
                        };
                        if (devs[r]->op_gemm_multi(shexp_s, *ffn_norm_b[r], mouts, 2u, seq_q, H).is_ok()) multi_sgu = true;
                    }
                    if (!multi_sgu) {
                        if (!(st = devs[r]->op_gemm(shexp_s, *ffn_norm_b[r], *lw.shexp_gate.buf, **sg,
                                                    {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype, .reuse_a_preq = ffn_prenorm_done}))) return st;
                        if (!(st = devs[r]->op_gemm(shexp_s, *ffn_norm_b[r], *lw.shexp_up.buf, **su,
                                                    {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                    }
                    if (!(st = devs[r]->op_silu_mul(shexp_s, **sg, **su, **sa,
                                                    {.count = seq_q * sff, .gelu = cfg_.use_gelu,
                                                     .emit_q8_preq = silu_q8, .preq_rows = seq_q, .preq_cols = sff}))) return st;
                }
                if (!(st = devs[r]->op_gemm(shexp_s, **sa, *lw.shexp_down.buf, *dense_out[r],
                                            {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype, .reuse_a_preq = silu_q8 && !aux_s}))) return st;
                if (aux_s) {
                    if (!(st = devs[r]->join_aux_stream())) return st;
                }
            }
            stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;

            // 4) Try 1-kernel Fused Dual-Arm P2P AllReduce + PostNorm1 + PostNorm2 + Add + PostNorm + Residual + LayerScalar + Next AttnNorm!
            bool dual_fused_ok = false;
            if (!cfg_.is_hc() && !g4_ple_active_ && seq_q >= 1u && seq_q <= 6u && H <= 4096u && (H & 7u) == 0u &&
                lws[0]->post_ffn_norm_1.buf && lws[0]->post_ffn_norm_2.buf && lws[0]->post_ffn_norm.buf) {
                const bool has_next_attn = (l + 1u < cfg_.num_layers && !layers_[l + 1u].ple.active && layers_[l + 1u].attn_norm.buf);
                LayerWeights* nlws[2] = {has_next_attn ? &layers_[l + 1u] : nullptr,
                                         has_next_attn ? &tp_peer_layers_[l + 1u] : nullptr};
                const bool next_f16 = (has_next_attn && (nlws[0]->wq.dtype == DType::NVFP4_SPLIT || nlws[0]->wq.dtype == DType::MXFP8));
                const bool next_q8  = (has_next_attn && !next_f16 && (H & 31u) == 0u && nlws[0]->wq.dtype == DType::Q8_0);
                BufferPtr hn_b[2], nb_b[2];
                for (int r = 0; r < 2; ++r) {
                    BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                    auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                    if (!hn) return hn.status();
                    hn_b[r] = *hn;
                    if (has_next_attn) {
                        auto nb = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                        if (!nb) return nb.status();
                        nb_b[r] = *nb;
                    }
                }
                Status fst = dev0.op_allreduce_dual_postnorm_add_prenorm_peer_pair(
                    dev1, *dense_out[0], *dense_out[1], *moe_out[0], *moe_out[1],
                    *hs[0], *hs[1],
                    *lws[0]->post_ffn_norm_1.buf, *lws[1]->post_ffn_norm_1.buf,
                    *lws[0]->post_ffn_norm_2.buf, *lws[1]->post_ffn_norm_2.buf,
                    *lws[0]->post_ffn_norm.buf,   *lws[1]->post_ffn_norm.buf,
                    has_next_attn ? nlws[0]->attn_norm.buf.get() : nullptr,
                    has_next_attn ? nlws[1]->attn_norm.buf.get() : nullptr,
                    *hn_b[0], *hn_b[1],
                    has_next_attn ? nb_b[0].get() : nullptr,
                    has_next_attn ? nb_b[1].get() : nullptr,
                    seq_q, H, cfg_.rms_norm_eps, cfg_.effective_post_norm_eps(), lws[0]->layer_scalar,
                    cfg_.rms_norm_add_one, next_f16, next_q8);
                if (fst.is_ok()) {
                    ++stats_.all_reduce_collectives;
                    stats_.cross_device_bytes += h_bytes * 4u;
                    hs[0] = hn_b[0]; hs[1] = hn_b[1];
                    attn_prenorm_ready = has_next_attn;
                    dual_fused_ok = true;
                } else if (fst.code() != StatusCode::Unimplemented) {
                    return fst;
                }
            }
            if (!dual_fused_ok) {
                BufferPtr packed_ar[2];
                for (int r = 0; r < 2; ++r) {
                    auto pa = ensure_scratch(*devs[r], scs[r]->tp_packed_ar, 2u * h_bytes);
                    if (!pa) return pa.status();
                    packed_ar[r] = *pa;
                    if (!(st = devs[r]->copy_buffer(*streams[r], *dense_out[r], 0, *packed_ar[r], 0, h_bytes))) return st;
                    if (!(st = devs[r]->copy_buffer(*streams[r], *moe_out[r],   0, *packed_ar[r], h_bytes, h_bytes))) return st;
                }
                std::vector<Buffer*> ar_ptrs = {packed_ar[0].get(), packed_ar[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, 2u * seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 4u;

                for (int r = 0; r < 2; ++r) {
                    auto& lw = *lws[r];
                    if (!(st = devs[r]->copy_buffer(*streams[r], *packed_ar[r], 0,       *dense_out[r], 0, h_bytes))) return st;
                    if (!(st = devs[r]->copy_buffer(*streams[r], *packed_ar[r], h_bytes, *moe_out[r],   0, h_bytes))) return st;
                    if (lw.post_ffn_norm_1.buf) {
                        auto p1 = ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                        if (!p1) return p1.status();
                        if (!(st = devs[r]->op_rmsnorm(*streams[r], *dense_out[r], *lw.post_ffn_norm_1.buf, **p1,
                                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
                        dense_out[r] = *p1;
                    }
                    if (lw.post_ffn_norm_2.buf) {
                        auto p2 = ensure_scratch(*devs[r], scs[r]->down, h_bytes);
                        if (!p2) return p2.status();
                        if (!(st = devs[r]->op_rmsnorm(*streams[r], *moe_out[r], *lw.post_ffn_norm_2.buf, **p2,
                                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
                        moe_out[r] = *p2;
                    }
                    if (!(st = devs[r]->op_add(*streams[r], *moe_out[r], *dense_out[r], *moe_out[r], {.count = seq_q * H}))) return st;
                    down_b[r] = moe_out[r];
                }
            }
            tp_mark(tp_moe_ffn_ms);
            if (dual_fused_ok) continue;
        } else {
            const uint32_t E = cfg_.num_experts;
            const uint32_t K_top = cfg_.num_experts_per_tok;
            const bool is_latent_moe = (cfg_.moe_latent_size > 0 && lws[0]->moe_latent_down.buf && lws[0]->moe_latent_up.buf);
            const uint32_t exp_dim = is_latent_moe ? cfg_.moe_latent_size : H;
            const std::size_t exp_bytes_tok = static_cast<std::size_t>(seq_q) * exp_dim * sizeof(float);
            const bool has_shexp = (lws[0]->shexp_up.buf && lws[0]->shexp_down.buf);
            const bool shexp_gated = (lws[0]->shexp_gate.buf != nullptr);

            BufferPtr r_logits[2], moe_out[2], lat_in[2], lat_out[2];
            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                Buffer& routed_in = shortcut_b[r] ? *shortcut_b[r] : *ffn_norm_b[r];
                auto rl = ensure_scratch(*devs[r], scs[r]->moe_logits, static_cast<std::size_t>(seq_q) * E * sizeof(float));
                auto mo = ensure_scratch(*devs[r], scs[r]->moe_out, h_bytes);
                if (!rl || !mo) return Status::out_of_memory("TP=2 MoE scratch failed");
                r_logits[r] = *rl;
                moe_out[r]  = *mo;
                const bool use_cputail_gpu = tp_cputail_active_ && cputail_armed_ && seq_q <= 8u && lws[0]->zc_moe_slot_map != nullptr;
                const bool use_host_moe = !tp_zc_moe_active_ && !use_cputail_gpu && lws[0]->host_moe_up_exps.valid() && lws[0]->host_moe_down_exps.valid();
                if (r == 0 || !use_host_moe) {
                    if (!(st = devs[r]->op_gemm(*streams[r], routed_in, *lw.moe_router.buf, *r_logits[r],
                                                {.M = seq_q, .N = E, .K = H, .trans_b = true, .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return st;
                }
                if (is_latent_moe) {
                    auto li = ensure_scratch(*devs[r], scs[r]->moe_latent, exp_bytes_tok);
                    auto lo = ensure_scratch(*devs[r], scs[r]->moe_latent_out, exp_bytes_tok);
                    if (!li || !lo) return Status::out_of_memory("TP=2 latent MoE scratch failed");
                    lat_in[r] = *li;
                    lat_out[r] = *lo;
                    if (!(st = devs[r]->op_gemm(*streams[r], routed_in, *lw.moe_latent_down.buf, *lat_in[r],
                                                {.M = seq_q, .N = exp_dim, .K = H, .trans_b = true, .alpha = lw.moe_latent_down.tensor_scale, .b_dtype = lw.moe_latent_down.dtype, .reuse_a_preq = true}))) return st;
                }
            }
            tp_mark(tp_moe_rtr_ms);

            bool shexp_fused = false;
            bool shexp_async = false;
            bool shexp_aux_active[2] = {false, false};
            BufferPtr shexp_out[2];

            const bool use_cputail_gpu = tp_cputail_active_ && cputail_armed_ && seq_q <= 8u && lws[0]->zc_moe_slot_map != nullptr;
            if (!tp_zc_moe_active_ && !use_cputail_gpu && lws[0]->host_moe_up_exps.valid() && lws[0]->host_moe_down_exps.valid()) {
                // Regime 2 (NemoChonk): D2H router+latent from GPU0, overlap half-shexp on BOTH GPUs, run synchronized 2-GPU + 32-core CPU MoE!
                const std::size_t rl_bytes = static_cast<std::size_t>(seq_q) * E * sizeof(float);
                auto ensure_pin = [&](BufferPtr& slot, std::size_t bytes) -> float* {
                    if (!slot || slot->size_bytes() < bytes) {
                        auto p = dev0.allocate(bytes, MemDomain::HostPinned);
                        if (p && (*p)->host_ptr()) slot = std::move(*p);
                    }
                    return (slot && slot->host_ptr()) ? static_cast<float*>(slot->host_ptr()) : nullptr;
                };
                float* rl_ptr  = ensure_pin(sc0.moe_rl_pin[0], rl_bytes);
                float* lat_ptr = ensure_pin(sc0.moe_lat_pin[0], exp_bytes_tok);
                float* out_ptr = ensure_pin(sc0.moe_out_pin[0], exp_bytes_tok);
                std::vector<float> rl_fb, lat_fb, out_fb;
                if (!rl_ptr)  { rl_fb.resize(static_cast<std::size_t>(seq_q) * E); rl_ptr = rl_fb.data(); }
                if (!lat_ptr) { lat_fb.resize(static_cast<std::size_t>(seq_q) * exp_dim); lat_ptr = lat_fb.data(); }
                if (!out_ptr) { out_fb.resize(static_cast<std::size_t>(seq_q) * exp_dim, 0.0f); out_ptr = out_fb.data(); }

                Buffer* ein0 = is_latent_moe ? lat_in[0].get()  : (shortcut_b[0] ? shortcut_b[0].get() : ffn_norm_b[0].get());
                Buffer* ein1 = is_latent_moe ? lat_in[1].get()  : (shortcut_b[1] ? shortcut_b[1].get() : ffn_norm_b[1].get());
                Buffer* eout0 = is_latent_moe ? lat_out[0].get() : moe_out[0].get();
                Buffer* eout1 = is_latent_moe ? lat_out[1].get() : moe_out[1].get();

                // Enqueue GPU1 shared expert FIRST so GPU1 runs concurrently while GPU0 completes D2H!
                auto launch_shexp_rank = [&](int r) -> Status {
                    const uint32_t sff = lws[r]->tp_shexp_ffn_dim;
                    const std::size_t sff_b = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                    auto su = ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
                    auto sa = ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
                    auto so = ensure_scratch(*devs[r], scs[r]->shexp_out, h_bytes);
                    if (!su || !sa || !so) return Status::out_of_memory("TP=2 shexp scratch failed");
                    shexp_out[r] = *so;
                    if (Status s = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lws[r]->shexp_up.buf, **su,
                                                    {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lws[r]->shexp_up.tensor_scale, .b_dtype = lws[r]->shexp_up.dtype, .reuse_a_preq = true}); !s) return s;
                    if (Status s = run_relu_clamp_sqr(*devs[r], **su, **sa, seq_q * sff); !s) return s;
                    return devs[r]->op_gemm(*streams[r], **sa, *lws[r]->shexp_down.buf, *shexp_out[r],
                                            {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lws[r]->shexp_down.tensor_scale, .b_dtype = lws[r]->shexp_down.dtype});
                };
                if (has_shexp && !shexp_gated) {
                    shexp_async = true;
                    if (!(st = launch_shexp_rank(1))) return st;
                }

                Timer d2h_t;
                if (!(st = dev0.copy_from_device_async(s0, rl_ptr, *r_logits[0], 0, rl_bytes))) return st;
                if (!(st = dev0.copy_from_device_async(s0, lat_ptr, *ein0, 0, exp_bytes_tok))) return st;
                if (!(st = s0.synchronize())) return st;
                if (profile_moe_) prof_d2h_ms_ += d2h_t.elapsed_ms();

                if (shexp_async) {
                    if (!(st = launch_shexp_rank(0))) return st;
                }

                const uint32_t total_ff = lws[0]->layer_moe_ffn_dim + lws[1]->layer_moe_ffn_dim;
                if (!(st = run_hybrid_moe_tp2(l, *ein0, *ein1, *eout0, *eout1,
                                              lat_ptr, rl_ptr, out_ptr, seq_q, exp_dim, total_ff))) return st;
            } else {
                // Regime 1 (All-in-VRAM — Qwen4) OR Zero-Copy / Zero-Sync CPU-Tail Regime 2 (NemoChonk): 100% on-GPU MoE!
                const bool zc_layer = (tp_zc_moe_active_ && lws[0]->zc_moe_slot_map != nullptr);
                const bool ct_layer = use_cputail_gpu;
                const bool pooled_layer = zc_layer || ct_layer;
                const bool is_non_gated = pooled_layer || (!lws[0]->moe_gate_exps.buf && lws[0]->moe_up_exps.buf && lws[0]->moe_down_exps.buf);
                void* ct_slot0 = nullptr;
                uint32_t* ct_dseq0 = nullptr;
                if (ct_layer) {
                    const uint32_t ord = lws[0]->moe_layer_ordinal;
                    ct_slot0 = static_cast<CpuTailLayerSlot*>(cputail_ring_buf_->native_handle()) + ord;
                    ct_dseq0 = static_cast<uint32_t*>(cputail_dseq_buf_->native_handle()) + static_cast<std::size_t>(ord) * 2u;
                }
                for (int r = 0; r < 2; ++r) {
                    auto& lw = *lws[r];
                    const uint32_t ff = lw.layer_moe_ffn_dim;
                    const uint32_t sff = lw.tp_shexp_ffn_dim;
                    Buffer* ein = is_latent_moe ? lat_in[r].get() : (shortcut_b[r] ? shortcut_b[r].get() : ffn_norm_b[r].get());
                    Buffer* eout = is_latent_moe ? lat_out[r].get() : moe_out[r].get();

                    if (is_non_gated) {
                        GpuExpertCache* gc = pooled_layer ? gpu_cache_for(devs[r]) : nullptr;
                        const DType up_dt = pooled_layer ? gc->up_dtype : lw.moe_up_exps.dtype;
                        const DType dn_dt = pooled_layer ? gc->down_dtype : lw.moe_down_exps.dtype;
                        const Buffer& up_buf = pooled_layer ? *gc->up_buf : *lw.moe_up_exps.buf;
                        const Buffer& dn_buf = pooled_layer ? *gc->down_buf : *lw.moe_down_exps.buf;
                        const MoeFusedParams mp{
                            .M = seq_q, .H = exp_dim, .FF = ff, .num_experts = E, .top_k = K_top,
                            .norm_topk_prob = cfg_.norm_topk_prob, .gelu = false,
                            .gate_dtype = up_dt, .up_dtype = up_dt, .down_dtype = dn_dt,
                            .non_gated = true, .relu_clamp = cfg_.relu_clamp,
                            .sigmoid_gating = cfg_.expert_gating_sigmoid,
                            .router_bias_on_logits = cfg_.router_bias_on_logits,
                            .weights_scale = cfg_.expert_weights_scale,
                            .skip_neg_slots = ct_layer,
                            .split_mxfp4 = (pooled_layer && gc && gc->split_mxfp4),
                        };
                        uint32_t* ct_hits0 = (ct_layer && r == 0 && cputail_hits_buf_)
                            ? (static_cast<uint32_t*>(cputail_hits_buf_->native_handle()) + static_cast<std::size_t>(l) * E)
                            : nullptr;
                        // 2-stream overlap for NemoChonk latent MoE: fork aux_stream right before MoE (ffn_norm_b is ready!),
                        // enqueue longer MoE arm FIRST on streams[r] (q=1), then enqueue shexp_up->relu_clamp_sqr->shexp_down
                        // on aux_stream (q=2) so 100% of shexp (~53us/layer) overlaps with MoE + cputail + P2P AR+RMSNorm!
                        Stream* sh_stream = streams[r];
                        const bool want_lat_shexp = (is_latent_moe && has_shexp && !shexp_gated);
                        BufferPtr sh_su, sh_sa;
                        if (want_lat_shexp) {
                            const std::size_t sff_b = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                            auto su = ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
                            auto sa = ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
                            auto so = ensure_scratch(*devs[r], scs[r]->shexp_out, h_bytes);
                            if (!su || !sa || !so) return Status::out_of_memory("TP=2 zc shexp scratch failed");
                            sh_su = *su;
                            sh_sa = *sa;
                            shexp_out[r] = *so;
                            if (seq_q <= 8u && devs[r]->aux_stream() && devs[r]->fork_aux_stream().is_ok()) {
                                sh_stream = devs[r]->aux_stream();
                                shexp_aux_active[r] = true;
                            }
                        }
                        if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ein, *r_logits[r],
                                                             up_buf, up_buf, dn_buf, *eout, mp,
                                                             nullptr, nullptr, nullptr, nullptr,
                                                             lw.moe_exp_probs_b.buf.get(),
                                                             pooled_layer ? lw.zc_moe_slot_map.get() : nullptr,
                                                             zc_layer ? zc_host_up_buf_[r].get() : nullptr,
                                                             zc_layer ? zc_host_down_buf_[r].get() : nullptr,
                                                             (ct_layer && r == 0) ? ct_slot0 : nullptr,
                                                             (ct_layer && r == 0) ? ct_dseq0 : nullptr,
                                                             ct_hits0))) return st;
                        if (want_lat_shexp) {
                            if (!(st = devs[r]->op_gemm(*sh_stream, *ffn_norm_b[r], *lw.shexp_up.buf, *sh_su,
                                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                            if (shexp_aux_active[r]) {
                                if (!(st = devs[r]->op_relu_clamp_sqr(*sh_stream, *sh_su, *sh_sa, seq_q * sff, cfg_.relu_clamp))) return st;
                            } else {
                                if (!(st = run_relu_clamp_sqr(*devs[r], *sh_su, *sh_sa, seq_q * sff))) return st;
                            }
                            if (!(st = devs[r]->op_gemm(*sh_stream, *sh_sa, *lw.shexp_down.buf, *shexp_out[r],
                                                        {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype, .reuse_a_preq = true}))) return st;
                            if (r == 1) shexp_async = true;
                        }
                    } else {
                        const bool can_fuse_sh =
                            (seq_q <= 8u) && !is_latent_moe && !shortcut_b[r] &&
                            has_shexp && shexp_gated &&
                            lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 && lw.shexp_down.dtype == DType::Q8_0 &&
                            sff > 0u && sff <= 1024u && (sff & 31u) == 0u && (H & 31u) == 0u &&
                            (!lw.shexp_gate_inp.buf || lw.shexp_gate_inp.dtype == DType::F32);
                        if (can_fuse_sh) {
                            const MoeFusedParams mp{
                                .M = seq_q, .H = H, .FF = ff, .num_experts = E, .top_k = K_top,
                                .norm_topk_prob = cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                                .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                                .shexp_ff = sff, .shexp_dtype = lw.shexp_gate.dtype,
                            };
                            if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ein, *r_logits[r],
                                                                 *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                                 *lw.moe_down_exps.buf, *eout, mp,
                                                                 lw.shexp_gate.buf.get(), lw.shexp_up.buf.get(),
                                                                 lw.shexp_down.buf.get(), lw.shexp_gate_inp.buf.get()))) return st;
                            if (r == 1) shexp_fused = true;
                        } else {
                            const MoeFusedParams mp{
                                .M = seq_q, .H = exp_dim, .FF = ff, .num_experts = E, .top_k = K_top,
                                .norm_topk_prob = cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                                .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                            };
                            if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ein, *r_logits[r],
                                                                 *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                                 *lw.moe_down_exps.buf, *eout, mp))) return st;
                        }
                    }
                }
                if (ct_layer) {
                    Buffer* eout0 = is_latent_moe ? lat_out[0].get() : moe_out[0].get();
                    if (!(st = dev0.op_cputail_merge_add(s0, ct_slot0, ct_dseq0, *eout0, seq_q * exp_dim))) return st;
                }
                stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
            }
            tp_mark(tp_moe_ffn_ms);

            // Latent MoE: Fused P2P AllReduce+RMSNorm+Q8_1 -> HALF row-split latent_up -> 1 P2P AllReduce H!
            if (is_latent_moe) {
                BufferPtr lat_norm[2];
                bool fused_lat_norm = false;
                if (lws[0]->moe_routed_norm.buf && seq_q <= 8u && exp_dim <= 2048u && (exp_dim & 31u) == 0u) {
                    auto ln0 = ensure_scratch(dev0, sc0.moe_latent_norm, exp_bytes_tok);
                    auto ln1 = ensure_scratch(dev1, sc1.moe_latent_norm, exp_bytes_tok);
                    if (ln0 && ln1) {
                        Status fst = dev0.op_allreduce_rmsnorm_q8_peer_pair(
                            dev1, *lat_out[0], *lat_out[1],
                            *lws[0]->moe_routed_norm.buf, *lws[1]->moe_routed_norm.buf,
                            **ln0, **ln1, seq_q, exp_dim,
                            cfg_.rms_norm_eps, cfg_.rms_norm_add_one, true);
                        if (fst) {
                            lat_norm[0] = *ln0;
                            lat_norm[1] = *ln1;
                            fused_lat_norm = true;
                            ++stats_.all_reduce_collectives;
                            stats_.cross_device_bytes += exp_bytes_tok * 2u;
                        }
                    }
                }
                if (!fused_lat_norm) {
                    std::vector<Buffer*> lat_ar = {lat_out[0].get(), lat_out[1].get()};
                    if (!(st = tp_full_comm_->all_reduce_sum(lat_ar, seq_q * exp_dim))) return st;
                    ++stats_.all_reduce_collectives;
                    stats_.cross_device_bytes += exp_bytes_tok * 2u;
                }

                const uint32_t h0 = H / 2u;
                const uint32_t h_cnts[2] = {h0, H - h0};
                const uint32_t h_offs[2] = {0u, h0};
                for (int r = 0; r < 2; ++r) {
                    auto& lw = *lws[r];
                    Buffer* lu_in = lat_out[r].get();
                    if (fused_lat_norm) {
                        lu_in = lat_norm[r].get();
                    } else if (lw.moe_routed_norm.buf) {
                        auto ln = ensure_scratch(*devs[r], scs[r]->moe_latent_norm, exp_bytes_tok);
                        if (!ln) return ln.status();
                        if (!(st = devs[r]->op_rmsnorm(*streams[r], *lat_out[r], *lw.moe_routed_norm.buf, **ln,
                                                       {.rows = seq_q, .cols = exp_dim, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
                        lu_in = ln->get();
                    }
                    if (shexp_aux_active[r]) {
                        if (!(st = devs[r]->join_aux_stream())) return st;
                        shexp_aux_active[r] = false;
                    }
                    if (has_shexp && shexp_async) {
                        const Device::GemmMultiOut lu_out{
                            lw.moe_latent_up.buf.get(), shexp_out[r].get(),
                            h_cnts[r], h_offs[r], H, lw.moe_latent_up.dtype, lw.moe_latent_up.tensor_scale, 1.0f};
                        if (!(seq_q <= 6u && lw.moe_latent_up.dtype == DType::Q8_0 &&
                              devs[r]->op_gemm_multi(*streams[r], *lu_in, &lu_out, 1u, seq_q, exp_dim).is_ok())) {
                            if (!(st = devs[r]->op_gemm(*streams[r], *lu_in, *lw.moe_latent_up.buf, *moe_out[r],
                                                        {.M = seq_q, .N = h_cnts[r], .K = exp_dim, .trans_b = true, .alpha = lw.moe_latent_up.tensor_scale, .b_dtype = lw.moe_latent_up.dtype, .reuse_a_preq = (lw.moe_routed_norm.buf != nullptr)}))) return st;
                            if (!(st = devs[r]->op_add(*streams[r], *shexp_out[r], *moe_out[r], *shexp_out[r],
                                                       {.count = seq_q * h_cnts[r], .dst_stride = H, .src_stride = h_cnts[r], .dst_col_off = h_offs[r]}))) return st;
                        }
                        moe_out[r] = shexp_out[r];
                    } else {
                        auto tmp_half = ensure_scratch(*devs[r], scs[r]->down, static_cast<std::size_t>(seq_q) * h_cnts[r] * sizeof(float));
                        if (!tmp_half) return tmp_half.status();
                        if (!(st = devs[r]->fill_zero(*streams[r], *moe_out[r], 0, h_bytes))) return st;
                        if (!(st = devs[r]->op_gemm(*streams[r], *lu_in, *lw.moe_latent_up.buf, **tmp_half,
                                                    {.M = seq_q, .N = h_cnts[r], .K = exp_dim, .trans_b = true, .alpha = lw.moe_latent_up.tensor_scale, .b_dtype = lw.moe_latent_up.dtype}))) return st;
                        if (!(st = devs[r]->op_add(*streams[r], *moe_out[r], **tmp_half, *moe_out[r],
                                                   {.count = seq_q * h_cnts[r], .dst_stride = H, .src_stride = h_cnts[r], .dst_col_off = h_offs[r]}))) return st;
                    }
                }
                const bool fuse_ffn_shc = (cfg_.is_hc() && cfg_.hc_static && !lws[0]->post_ffn_norm.buf);
                if (!fuse_ffn_shc) {
                    std::vector<Buffer*> out_ar = {moe_out[0].get(), moe_out[1].get()};
                    if (!(st = tp_full_comm_->all_reduce_sum(out_ar, seq_q * H))) return st;
                    ++stats_.all_reduce_collectives;
                    stats_.cross_device_bytes += h_bytes * 2u;
                }
                down_b[0] = moe_out[0];
                down_b[1] = moe_out[1];
            } else {
                // Non-latent MoE (Qwen4): run unfused FF-split shexp (M > 1) on both GPUs, then 1 SINGLE P2P AllReduce!
                if (has_shexp && !shexp_fused) {
                    for (int r = 0; r < 2; ++r) {
                        auto& lw = *lws[r];
                        const uint32_t sff = lw.tp_shexp_ffn_dim;
                        const std::size_t sff_b = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                        auto su = ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
                        auto sa = ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
                        auto so = ensure_scratch(*devs[r], scs[r]->shexp_out, h_bytes);
                        if (!su || !sa || !so) return Status::out_of_memory("TP=2 shexp scratch failed");
                        if (shexp_gated) {
                            auto sg = ensure_scratch(*devs[r], scs[r]->shexp_gate, sff_b);
                            if (!sg) return sg.status();
                            if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_gate.buf, **sg,
                                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype}))) return st;
                            if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_up.buf, **su,
                                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                            if (!(st = devs[r]->op_silu_mul(*streams[r], **sg, **su, **sa, {.count = seq_q * sff, .gelu = cfg_.use_gelu}))) return st;
                        } else {
                            if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_up.buf, **su,
                                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                            if (!(st = run_relu_clamp_sqr(*devs[r], **su, **sa, seq_q * sff))) return st;
                        }
                        if (!(st = devs[r]->op_gemm(*streams[r], **sa, *lw.shexp_down.buf, **so,
                                                    {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype}))) return st;
                        if (lw.shexp_gate_inp.buf) {
                            auto sc = ensure_scratch(*devs[r], scs[r]->shexp_sg, static_cast<std::size_t>(seq_q) * sizeof(float));
                            if (!sc) return sc.status();
                            if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_gate_inp.buf, **sc,
                                                        {.M = seq_q, .N = 1u, .K = H, .trans_b = true, .alpha = lw.shexp_gate_inp.tensor_scale, .b_dtype = lw.shexp_gate_inp.dtype}))) return st;
                            if (!(st = devs[r]->op_sigmoid_mul(*streams[r], **sc, **so, {.rows = seq_q, .cols = H, .scalar_gate = true}))) return st;
                        }
                        if (!(st = devs[r]->op_add(*streams[r], *moe_out[r], **so, *moe_out[r], {.count = seq_q * H}))) return st;
                    }
                }
                const bool fuse_ffn_dhc = (cfg_.is_hc() && !cfg_.hc_static && !lws[0]->post_ffn_norm.buf &&
                                           seq_q <= 8u && l + 1u < cfg_.num_layers &&
                                           !layers_[l + 1u].ple.active && layers_[l + 1u].hc_attn.norm.buf != nullptr);
                if (!fuse_ffn_dhc) {
                    std::vector<Buffer*> out_ar = {moe_out[0].get(), moe_out[1].get()};
                    if (!(st = tp_full_comm_->all_reduce_sum(out_ar, seq_q * H))) return st;
                    ++stats_.all_reduce_collectives;
                    stats_.cross_device_bytes += h_bytes * 2u;
                }
                down_b[0] = moe_out[0];
                down_b[1] = moe_out[1];
            }
            tp_mark(tp_shexp_ms);
        }

        // ---- 2f. Post-FFN Residual / HC Write on BOTH GPUs concurrently ----
        bool layer_scalar_applied = false;
        if (cfg_.is_hc() && cfg_.hc_static && !lws[0]->post_ffn_norm.buf) {
            Status fst = Status::unimplemented("try fused write+read");
            if (seq_q <= 8u && cfg_.hc_count == 3u && H <= 4096u && (H & 31u) == 0u &&
                l + 1u < cfg_.num_layers && !layers_[l + 1u].ple.active &&
                layers_[l + 1u].shc_attn.read.buf && layers_[l + 1u].attn_norm.buf) {
                auto nn0 = ensure_scratch(dev0, sc0.norm, h_bytes);
                auto nn1 = ensure_scratch(dev1, sc1.norm, h_bytes);
                const bool has_next_sc = (layers_[l + 1u].shc_moe_read.buf != nullptr &&
                                          layers_[l + 1u].ffn_pre_exp_norm.buf != nullptr);
                BufferPtr nsc0, nsc1;
                bool sc_ok = true;
                if (has_next_sc) {
                    auto sb0 = ensure_scratch(dev0, sc0.moe_shortcut, h_bytes);
                    auto sb1 = ensure_scratch(dev1, sc1.moe_shortcut, h_bytes);
                    if (sb0 && sb1) { nsc0 = *sb0; nsc1 = *sb1; }
                    else sc_ok = false;
                }
                if (nn0 && nn1 && sc_ok) {
                    fst = dev0.op_allreduce_static_hc_write_read_peer_pair(
                        dev1, *down_b[0], *down_b[1], *hs[0], *hs[1],
                        *lws[0]->shc_ffn.mix.buf, *lws[1]->shc_ffn.mix.buf,
                        *lws[0]->shc_ffn.write.buf, *lws[1]->shc_ffn.write.buf,
                        *layers_[l + 1u].shc_attn.read.buf, *tp_peer_layers_[l + 1u].shc_attn.read.buf,
                        *layers_[l + 1u].attn_norm.buf, *tp_peer_layers_[l + 1u].attn_norm.buf,
                        **nn0, **nn1,
                        has_next_sc ? layers_[l + 1u].shc_moe_read.buf.get() : nullptr,
                        has_next_sc ? tp_peer_layers_[l + 1u].shc_moe_read.buf.get() : nullptr,
                        has_next_sc ? layers_[l + 1u].ffn_pre_exp_norm.buf.get() : nullptr,
                        has_next_sc ? tp_peer_layers_[l + 1u].ffn_pre_exp_norm.buf.get() : nullptr,
                        has_next_sc ? nsc0.get() : nullptr,
                        has_next_sc ? nsc1.get() : nullptr,
                        seq_q, H, 3u, cfg_.rms_norm_eps, true);
                    if (fst) {
                        attn_prenorm_ready = true;
                        shortcut_prenorm_ready = has_next_sc;
                    }
                }
            }
            if (!fst) {
                fst = dev0.op_allreduce_static_hc_write_peer_pair(
                    dev1, *down_b[0], *down_b[1], *hs[0], *hs[1],
                    *lws[0]->shc_ffn.mix.buf, *lws[1]->shc_ffn.mix.buf,
                    *lws[0]->shc_ffn.write.buf, *lws[1]->shc_ffn.write.buf,
                    seq_q, H, cfg_.hc_count);
            }
            if (fst) {
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
            } else {
                std::vector<Buffer*> ar_ptrs = {down_b[0].get(), down_b[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
                for (int r = 0; r < 2; ++r) {
                    if (!(st = run_static_hc_write(*devs[r], *hs[r], *lws[r]->shc_ffn.mix.buf, *lws[r]->shc_ffn.write.buf, *down_b[r], seq_q))) return st;
                }
            }
        } else if (cfg_.is_hc() && !cfg_.hc_static && !lws[0]->post_ffn_norm.buf &&
                   seq_q <= 8u && l + 1u < cfg_.num_layers && lws[0]->is_moe_layer &&
                   !lws[0]->moe_latent_down.buf &&
                   !layers_[l + 1u].ple.active && layers_[l + 1u].hc_attn.norm.buf != nullptr) {
            Status fst = dev0.op_allreduce_hc_write_norm_q8_peer_pair(
                dev1, *down_b[0], *down_b[1], *hs[0], *hs[1],
                *ffn_hc_inj[0], *ffn_hc_inj[1],
                *layers_[l + 1u].hc_attn.norm.buf, *tp_peer_layers_[l + 1u].hc_attn.norm.buf,
                seq_q, H, cfg_.hc_count, cfg_.rms_norm_eps, cfg_.rms_norm_add_one);
            if (fst) {
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
            } else {
                std::vector<Buffer*> out_ar = {down_b[0].get(), down_b[1].get()};
                if (!(st = tp_full_comm_->all_reduce_sum(out_ar, seq_q * H))) return st;
                ++stats_.all_reduce_collectives;
                stats_.cross_device_bytes += h_bytes * 2u;
                for (int r = 0; r < 2; ++r) {
                    pending_hc_y[r] = down_b[r];
                    pending_hc_inj[r] = ffn_hc_inj[r];
                }
            }
        } else {
            const bool has_g4_ple_here = (g4_ple_all[0] && lws[0]->g4_ple_inp_gate.buf &&
                                          lws[0]->g4_ple_proj.buf && lws[0]->g4_ple_post_norm.buf);
            bool fused_next_ok = false;
            if (!cfg_.is_hc() && has_g4_ple_here && !lws[0]->is_moe_layer &&
                lws[0]->post_ffn_norm.buf && seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u) {
                BufferPtr hn_b[2];
                for (int r = 0; r < 2; ++r) {
                    BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                    auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                    if (!hn) return hn.status();
                    hn_b[r] = *hn;
                }
                Status fst = dev0.op_allreduce_postnorm_add_prenorm_peer_pair(
                    dev1, *down_b[0], *down_b[1], *hs[0], *hs[1],
                    *lws[0]->post_ffn_norm.buf, *lws[1]->post_ffn_norm.buf,
                    *lws[0]->post_ffn_norm.buf, *lws[1]->post_ffn_norm.buf,
                    *hn_b[0], *hn_b[1], *hn_b[0], *hn_b[1],
                    seq_q, H, cfg_.effective_post_norm_eps(), cfg_.rms_norm_eps,
                    cfg_.rms_norm_add_one, false, false,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    false, false, 1.0f, /*skip_prenorm=*/true);
                if (fst.is_ok()) {
                    ++stats_.all_reduce_collectives;
                    stats_.cross_device_bytes += h_bytes * 2u;
                    hs[0] = hn_b[0]; hs[1] = hn_b[1];
                    fused_next_ok = true;
                } else {
                    if (fst.code() != StatusCode::Unimplemented) return fst;
                    std::vector<Buffer*> ar_ptrs = {down_b[0].get(), down_b[1].get()};
                    if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                    ++stats_.all_reduce_collectives;
                    stats_.cross_device_bytes += h_bytes * 2u;
                }
            } else if (!cfg_.is_hc() && !has_g4_ple_here &&
                lws[0]->post_ffn_norm.buf && (l + 1u < cfg_.num_layers) &&
                !layers_[l + 1u].ple.active && layers_[l + 1u].attn_norm.buf) {
                LayerWeights* nlws[2] = {&layers_[l + 1u], &tp_peer_layers_[l + 1u]};
                const bool emit_f16 = ((nlws[0]->wq.dtype == DType::NVFP4_SPLIT || nlws[0]->wq.dtype == DType::MXFP8) &&
                                       seq_q <= 6u);
                const bool emit_q8  = (!emit_f16 && seq_q <= 6u && (H & 31u) == 0u && (nlws[0]->wq.dtype == DType::Q8_0 || nlws[0]->wq.dtype == DType::Q4_K || nlws[0]->wq.dtype == DType::Q6_K));
                const bool deferred_ar = (!lws[0]->is_moe_layer && seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
                if (deferred_ar) {
                    BufferPtr hn_b[2], nb_b[2];
                    for (int r = 0; r < 2; ++r) {
                        BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                        auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                        auto nb = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                        if (!hn || !nb) return Status::out_of_memory("TP=2 fused P2P ffn scratch failed");
                        hn_b[r] = *hn;
                        nb_b[r] = *nb;
                    }
                    Status fst = dev0.op_allreduce_postnorm_add_prenorm_peer_pair(
                        dev1, *down_b[0], *down_b[1], *hs[0], *hs[1],
                        *lws[0]->post_ffn_norm.buf, *lws[1]->post_ffn_norm.buf,
                        *nlws[0]->attn_norm.buf, *nlws[1]->attn_norm.buf,
                        *hn_b[0], *hn_b[1], *nb_b[0], *nb_b[1],
                        seq_q, H, cfg_.effective_post_norm_eps(), cfg_.rms_norm_eps,
                        cfg_.rms_norm_add_one, emit_f16, emit_q8,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        false, false, lws[0]->layer_scalar);
                    if (fst.is_ok()) {
                        ++stats_.all_reduce_collectives;
                        stats_.cross_device_bytes += h_bytes * 2u;
                        hs[0] = hn_b[0]; hs[1] = hn_b[1];
                        fused_next_ok = true;
                        layer_scalar_applied = true;
                        attn_prenorm_ready = true;
                    } else {
                        if (fst.code() != StatusCode::Unimplemented) return fst;
                        std::vector<Buffer*> ar_ptrs = {down_b[0].get(), down_b[1].get()};
                        if (!(st = tp_full_comm_->all_reduce_sum(ar_ptrs, seq_q * H))) return st;
                        ++stats_.all_reduce_collectives;
                        stats_.cross_device_bytes += h_bytes * 2u;
                    }
                }
                if (!fused_next_ok) {
                    bool ok_both = true;
                    for (int r = 0; r < 2; ++r) {
                        auto& lw = *lws[r];
                        BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                        auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                        auto nb = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                        if (!hn || !nb) return Status::out_of_memory("TP=2 fused ffn post/next scratch failed");
                        Status fs = devs[r]->op_postnorm_add_prenorm(
                            *streams[r], *down_b[r], *hs[r], *lw.post_ffn_norm.buf, *nlws[r]->attn_norm.buf,
                            **hn, **nb, seq_q, H, cfg_.effective_post_norm_eps(), cfg_.rms_norm_eps,
                            cfg_.rms_norm_add_one, emit_f16, lw.layer_scalar, emit_q8);
                        if (!fs.is_ok()) {
                            if (fs.code() != StatusCode::Unimplemented) return fs;
                            ok_both = false;
                            break;
                        }
                        hs[r] = *hn;
                    }
                    if (ok_both) {
                        fused_next_ok = true;
                        layer_scalar_applied = true;
                        attn_prenorm_ready = true;
                    }
                }
            }
            if (!fused_next_ok) {
                for (int r = 0; r < 2; ++r) {
                    auto& lw = *lws[r];
                    if (lw.post_ffn_norm.buf) {
                        auto pn = ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                        if (!pn) return pn.status();
                        if (!(st = devs[r]->op_rmsnorm(*streams[r], *down_b[r], *lw.post_ffn_norm.buf, **pn,
                                                       {.rows = seq_q, .cols = H, .eps = cfg_.effective_post_norm_eps(), .add_one = cfg_.rms_norm_add_one}))) return st;
                        down_b[r] = *pn;
                    }
                    if (cfg_.is_hc() && cfg_.hc_static) {
                        if (!(st = run_static_hc_write(*devs[r], *hs[r], *lw.shc_ffn.mix.buf, *lw.shc_ffn.write.buf, *down_b[r], seq_q))) return st;
                    } else if (cfg_.is_hc()) {
                        if (seq_q <= 8u && l + 1u < cfg_.num_layers) {
                            pending_hc_y[r] = down_b[r];
                            pending_hc_inj[r] = ffn_hc_inj[r];
                        } else {
                            if (!(st = run_hc_write(*devs[r], *down_b[r], *ffn_hc_inj[r], *hs[r], seq_q))) return st;
                        }
                    } else {
                        BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                        auto hn = ensure_scratch(*devs[r], alt, h_bytes);
                        if (!hn) return hn.status();
                        if (!(st = devs[r]->op_add(*streams[r], *hs[r], *down_b[r], **hn, {.count = seq_q * H}))) return st;
                        hs[r] = *hn;
                    }
                }
            }
        }

        // Optional Gemma 4 E2B/E4B Per-Layer Input (PLE) residual (replicated on both GPUs -> 0 extra AllReduce!)
        if (g4_ple_all[0] && lws[0]->g4_ple_inp_gate.buf && lws[0]->g4_ple_proj.buf && lws[0]->g4_ple_post_norm.buf) {
            const uint32_t ple_d = cfg_.gemma4_ple_dim;
            const std::size_t ple_l_bytes = static_cast<std::size_t>(seq_q) * ple_d * sizeof(float);
            const bool has_next_attn = (!cfg_.is_hc() && (l + 1u < cfg_.num_layers) &&
                                        !layers_[l + 1u].ple.active && layers_[l + 1u].attn_norm.buf);
            LayerWeights* nlws[2] = {has_next_attn ? &layers_[l + 1u] : nullptr,
                                     has_next_attn ? &tp_peer_layers_[l + 1u] : nullptr};
            const bool next_f16 = (has_next_attn && seq_q <= 6u &&
                                   (nlws[0]->wq.dtype == DType::NVFP4_SPLIT || nlws[0]->wq.dtype == DType::MXFP8));
            const bool next_q8  = (has_next_attn && !next_f16 && seq_q <= 6u && (H & 31u) == 0u &&
                                   (nlws[0]->wq.dtype == DType::Q8_0 || nlws[0]->wq.dtype == DType::Q4_K || nlws[0]->wq.dtype == DType::Q6_K));
            bool ple_post_fused_all = true;
            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                auto ac_or = ensure_scratch(*devs[r], scs[r]->g4_ple_act, ple_l_bytes);
                auto pr_or = ensure_scratch(*devs[r], scs[r]->g4_ple_proj, h_bytes);
                if (!ac_or || !pr_or) return Status::out_of_memory("TP=2 Gemma4 PLE layer scratch failed");
                bool gate_fused = false;
                if (lw.g4_ple_inp_gate.dtype == DType::F32 && lw.g4_ple_inp_gate.tensor_scale == 1.0f && seq_q <= 8u) {
                    Status gs = devs[r]->op_gemv_f32_gelu_mul(
                        *streams[r], *hs[r], *lw.g4_ple_inp_gate.buf, *g4_ple_all[r],
                        l * ple_d, cfg_.num_layers * ple_d, **ac_or, seq_q, ple_d, H);
                    if (gs.is_ok()) {
                        gate_fused = true;
                    } else if (gs.code() != StatusCode::Unimplemented) {
                        return gs;
                    }
                }
                if (!gate_fused) {
                    auto sl_or = ensure_scratch(*devs[r], scs[r]->g4_ple_slice, ple_l_bytes);
                    auto gt_or = ensure_scratch(*devs[r], scs[r]->g4_ple_gate, ple_l_bytes);
                    if (!sl_or || !gt_or) return Status::out_of_memory("TP=2 Gemma4 PLE fallback scratch failed");
                    if (seq_q == 1u) {
                        if (!(st = devs[r]->copy_buffer(*streams[r], *g4_ple_all[r], static_cast<std::size_t>(l) * ple_d * sizeof(float),
                                                        **sl_or, 0, ple_l_bytes))) return st;
                    } else {
                        for (uint32_t t = 0; t < seq_q; ++t) {
                            const std::size_t soff = (static_cast<std::size_t>(t) * cfg_.num_layers + l) * ple_d * sizeof(float);
                            const std::size_t doff = static_cast<std::size_t>(t) * ple_d * sizeof(float);
                            if (!(st = devs[r]->copy_buffer(*streams[r], *g4_ple_all[r], soff, **sl_or, doff, ple_d * sizeof(float)))) return st;
                        }
                    }
                    if (!(st = devs[r]->op_gemm(*streams[r], *hs[r], *lw.g4_ple_inp_gate.buf, **gt_or,
                                                {.M = seq_q, .N = ple_d, .K = H, .trans_b = true, .b_dtype = lw.g4_ple_inp_gate.dtype}))) return st;
                    if (!(st = devs[r]->op_silu_mul(*streams[r], **gt_or, **sl_or, **ac_or, {.count = seq_q * ple_d, .gelu = true}))) return st;
                }
                if (!(st = devs[r]->op_gemm(*streams[r], **ac_or, *lw.g4_ple_proj.buf, **pr_or,
                                            {.M = seq_q, .N = H, .K = ple_d, .trans_b = true, .b_dtype = lw.g4_ple_proj.dtype}))) return st;
                BufferPtr& alt = (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
                auto hn_or = ensure_scratch(*devs[r], alt, h_bytes);
                if (!hn_or) return hn_or.status();
                BufferPtr nb_ptr;
                if (has_next_attn) {
                    auto nb_or = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                    if (!nb_or) return nb_or.status();
                    nb_ptr = *nb_or;
                }
                Status ps = devs[r]->op_postnorm_add_prenorm(
                    *streams[r], **pr_or, *hs[r], *lw.g4_ple_post_norm.buf,
                    has_next_attn ? *nlws[r]->attn_norm.buf : *lw.g4_ple_post_norm.buf,
                    **hn_or, has_next_attn ? *nb_ptr : **hn_or,
                    seq_q, H, cfg_.rms_norm_eps, cfg_.rms_norm_eps,
                    cfg_.rms_norm_add_one, next_f16, lw.layer_scalar, next_q8,
                    /*skip_prenorm=*/!has_next_attn, /*post_add_one_override=*/0);
                if (ps.is_ok()) {
                    hs[r] = *hn_or;
                } else {
                    if (ps.code() != StatusCode::Unimplemented) return ps;
                    ple_post_fused_all = false;
                    auto po_or = ensure_scratch(*devs[r], scs[r]->g4_ple_out, h_bytes);
                    if (!po_or) return po_or.status();
                    if (!(st = devs[r]->op_rmsnorm(*streams[r], **pr_or, *lw.g4_ple_post_norm.buf, **po_or,
                                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
                    if (!(st = devs[r]->op_add(*streams[r], *hs[r], **po_or, *hs[r], {.count = seq_q * H}))) return st;
                }
            }
            if (ple_post_fused_all) {
                layer_scalar_applied = true;
                attn_prenorm_ready = has_next_attn;
            } else {
                attn_prenorm_ready = false;
            }
        }
        if (!layer_scalar_applied && lws[0]->layer_scalar != 1.0f) {
            for (int r = 0; r < 2; ++r) {
                if (!(st = devs[r]->op_scale_add(*streams[r], *hs[r], *hs[r],
                                                 {.count = seq_q * H, .scale = lws[r]->layer_scalar - 1.0f}))) return st;
            }
            attn_prenorm_ready = false;
        }
    }

    if (!(st = flush_pending_hc())) return st;
    if (do_prof) {
        (void)dev0.synchronize();
        (void)dev1.synchronize();
        const double tot = tp_total_t.elapsed_ms();
        SI_LOG_INFO("PrefillProfile[TP=2] M=%u total=%.1fms (%.1f tok/s) | "
                    "ple=%.1f hc=%.1f gdn_proj=%.1f gdn_step=%.1f gdn_out=%.1f "
                    "attn_proj=%.1f attn_sdpa=%.1f moe_rtr=%.1f moe_ffn=%.1f shexp=%.1f dense=%.1f",
                    seq_q, tot, tot > 0.0 ? (1000.0 * seq_q / tot) : 0.0,
                    tp_ple_ms, tp_hc_ms, tp_gdn_proj_ms, tp_gdn_step_ms, tp_gdn_out_ms,
                    tp_attn_proj_ms, tp_attn_sdpa_ms, tp_moe_rtr_ms, tp_moe_ffn_ms, tp_shexp_ms, tp_dense_ms);
    }

    tp_last_h0_ = hs[0];
    tp_last_h1_ = hs[1];
    kv_cache_.advance(orig_seq_q);
    return std::make_pair(&dev0, std::move(hs[0]));
}

// ============================================================================
// 5. Vocab-Split TP=2 LM Head (Full Logits, Batched KLD, and Zero-D2H Greedy Argmax!)
// ============================================================================
StatusOr<std::vector<float>> TransformerModel::run_lm_head_last_tp2(
    Buffer& h0, Buffer& h1, uint32_t seq_q) {
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Buffer* hs[2] = {&h0, &h1};
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t last_in_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
    const std::size_t last_tok_bytes = static_cast<std::size_t>(H) * sizeof(float);
    const std::size_t last_tok_off = static_cast<std::size_t>(seq_q - 1u) * last_in_bytes;
    Status st = Status::ok();

    BufferPtr logits_b[2];
    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        Stream& ds = d.default_stream();
        auto& sc = scratch_for(d);
        Buffer* norm_in = hs[r];
        if (seq_q > 1u) {
            auto lh = ensure_scratch(d, sc.lm_h, last_in_bytes);
            if (!lh) return lh.status();
            if (!(st = d.copy_buffer(ds, *hs[r], last_tok_off, **lh, 0, last_in_bytes))) return st;
            norm_in = lh->get();
        }
        auto fn = ensure_scratch(d, sc.lm_norm, last_tok_bytes);
        if (!fn) return fn.status();
        const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
        const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
        const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
        const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(st = run_static_hc_read(d, *norm_in, *hrd.buf, *onorm.buf, **fn, 1u))) return st;
        } else if (cfg_.is_hc()) {
            if (!(st = run_hc_read(d, *norm_in, ohc, **fn, nullptr, 1u))) return st;
        } else {
            if (!(st = d.op_rmsnorm(ds, *norm_in, *onorm.buf, **fn,
                                    {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.final_norm_add_one}))) return st;
        }
        const uint32_t vc = tp_vocab_counts_[r];
        auto lb = ensure_scratch(d, sc.logits, static_cast<std::size_t>(vc) * sizeof(float));
        if (!lb) return lb.status();
        logits_b[r] = *lb;
        if (!(st = d.op_gemm(ds, **fn, *lmh.buf, *logits_b[r],
                             {.M = 1u, .N = vc, .K = H, .trans_b = true, .alpha = lmh.tensor_scale * cfg_.output_multiplier, .b_dtype = lmh.dtype, .reuse_a_preq = true}))) return st;
    }

    std::vector<float> logits(cfg_.vocab_size);
    for (int r = 0; r < 2; ++r) {
        if (!(st = devs[r]->copy_from_device(
                  logits.data() + tp_vocab_starts_[r], *logits_b[r], 0,
                  static_cast<std::size_t>(tp_vocab_counts_[r]) * sizeof(float)))) return st;
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        for (float& v : logits) v = cap * std::tanh(v / cap);
    }
    return logits;
}

StatusOr<int32_t> TransformerModel::forward_decode_greedy_tp2(int32_t token, uint32_t pos_offset) {
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    const uint32_t H = cfg_.hidden_size;
    const std::size_t last_tok_bytes = static_cast<std::size_t>(H) * sizeof(float);
    int32_t one[1] = {token};
    Status st = Status::ok();

    auto argmax_pair = [&]() -> StatusOr<int32_t> {
        int32_t idx[2] = {0, 0};
        float val[2] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        if (tp2_argmax_batched_) {
            Status r0 = devs[0]->op_argmax_batch_read(devs[0]->default_stream(), 1u, &idx[0], &val[0]);
            if (!r0) return r0;
            Status r1 = devs[1]->op_argmax_batch_read(devs[1]->default_stream(), 1u, &idx[1], &val[1]);
            if (!r1) return r1;
            return (val[1] > val[0]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + idx[1])
                                     : (static_cast<int32_t>(tp_vocab_starts_[0]) + idx[0]);
        }
        for (int r = 0; r < 2; ++r) {
            auto& sc = scratch_for(*devs[r]);
            auto id_or = devs[r]->op_argmax(devs[r]->default_stream(), *sc.logits, tp_vocab_counts_[r]);
            if (!id_or) return id_or.status();
            idx[r] = *id_or;
            if (!(st = devs[r]->copy_from_device(&val[r], *sc.logits,
                                                 static_cast<std::size_t>(idx[r]) * sizeof(float), sizeof(float)))) return st;
        }
        return (val[1] > val[0]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + idx[1])
                                 : (static_cast<int32_t>(tp_vocab_starts_[0]) + idx[0]);
    };

    auto run_lm_pair = [&](Buffer& h0, Buffer& h1) -> Status {
        Buffer* hs[2] = {&h0, &h1};
        bool both_batched = true;
        for (int r = 0; r < 2; ++r) {
            Device& d = *devs[r];
            Stream& ds = d.default_stream();
            auto& sc = scratch_for(d);
            auto fn = ensure_scratch(d, sc.lm_norm, last_tok_bytes);
            if (!fn) return fn.status();
            const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
            const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
            const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
            const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = run_static_hc_read(d, *hs[r], *hrd.buf, *onorm.buf, **fn, 1u))) return st;
            } else if (cfg_.is_hc()) {
                if (!(st = run_hc_read(d, *hs[r], ohc, **fn, nullptr, 1u))) return st;
            } else {
                if (!(st = d.op_rmsnorm(ds, *hs[r], *onorm.buf, **fn,
                                        {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.final_norm_add_one}))) return st;
            }
            const uint32_t vc = tp_vocab_counts_[r];
            auto lb = ensure_scratch(d, sc.logits, static_cast<std::size_t>(vc) * sizeof(float));
            if (!lb) return lb.status();
            if (!(st = d.op_gemm(ds, **fn, *lmh.buf, **lb,
                                 {.M = 1u, .N = vc, .K = H, .trans_b = true, .alpha = lmh.tensor_scale * cfg_.output_multiplier, .b_dtype = lmh.dtype, .reuse_a_preq = true}))) return st;
            if (!d.op_argmax_batch_launch(ds, **lb, 1u, vc).is_ok()) both_batched = false;
        }
        tp2_argmax_batched_ = both_batched;
        return Status::ok();
    };

    const bool can_graph = tp2_graph_eligible_ && tp2_graph_state_ != DecodeGraphState::Disabled &&
                           (host_tok_embd_.valid() || tp_peer_token_embd_.buf != nullptr) &&
                           !std::getenv("SI_NO_TP2_GRAPH");
    if (can_graph) {
        auto prep_inputs = [&]() -> Status {
            if (host_tok_embd_.valid()) {
                std::vector<float> emb_h(H, 0.0f);
                if (token >= 0 && static_cast<uint64_t>(token) < host_tok_embd_.num_rows) {
                    const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(token) * host_tok_embd_.row_bytes,
                                   emb_h.data(), H);
                    const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                    if (escale != 1.0f) {
                        for (uint32_t d = 0; d < H; ++d) emb_h[d] *= escale;
                    }
                    if (cfg_.embed_norm) {
                        float ss = 0.0f;
                        for (uint32_t d = 0; d < H; ++d) ss += emb_h[d] * emb_h[d];
                        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                        for (uint32_t d = 0; d < H; ++d) emb_h[d] *= inv_rms;
                    }
                }
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    auto hb = ensure_scratch(*devs[r], sc.h_a, last_tok_bytes);
                    if (!hb) return hb.status();
                    if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **hb, 0, emb_h.data(), last_tok_bytes))) return st;
                }
            } else {
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    if (!sc.ids || sc.ids->size_bytes() < sizeof(int32_t) || !sc.ids->host_ptr()) {
                        auto pb = devs[r]->allocate(64u, MemDomain::HostPinned);
                        if (pb && (*pb)->host_ptr()) sc.ids = std::move(*pb);
                    }
                    if (sc.ids && sc.ids->host_ptr()) {
                        *static_cast<int32_t*>(sc.ids->host_ptr()) = token;
                        std::atomic_thread_fence(std::memory_order_release);
                    } else {
                        auto id_b = ensure_scratch(*devs[r], sc.ids, sizeof(int32_t));
                        if (!id_b) return id_b.status();
                        if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **id_b, 0, one, sizeof(int32_t)))) return st;
                    }
                }
            }
            if (g4_ple_active_ && ple_table_.valid()) {
                const uint32_t ple_total_d = cfg_.num_layers * cfg_.gemma4_ple_dim;
                const std::size_t ple_bytes = static_cast<std::size_t>(ple_total_d) * sizeof(float);
                std::vector<float> ple_h(ple_total_d, 0.0f);
                if (token >= 0 && static_cast<uint64_t>(token) < ple_table_.num_rows) {
                    const auto* tb = static_cast<const uint8_t*>(ple_table_.data);
                    dequantize_row(ple_table_.dtype, tb + static_cast<uint64_t>(token) * ple_table_.row_bytes, ple_h.data(), ple_total_d);
                    const float tok_sc = std::sqrt(static_cast<float>(cfg_.gemma4_ple_dim) * 0.5f);
                    for (uint32_t j = 0; j < ple_total_d; ++j) ple_h[j] *= tok_sc;
                }
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    auto pe = ensure_scratch(*devs[r], sc.ple_emb, ple_bytes);
                    if (!pe) return pe.status();
                    if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **pe, 0, ple_h.data(), ple_bytes))) return st;
                }
            } else if (ple_layer_count_ == 1u && ple_table_.valid()) {
                const uint32_t ple_ed = ple_state_.embed_dim();
                const std::size_t ple_bytes = static_cast<std::size_t>(ple_ed) * sizeof(float);
                std::vector<float> ple_emb_h(ple_ed, 0.0f);
                ple_hash_and_gather_f32(ple_state_, ple_table_, std::span<const int32_t>(one, 1),
                                        cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                        cfg_.ple_head_offsets, ple_emb_h.data());
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    auto pe = ensure_scratch(*devs[r], sc.ple_emb, ple_bytes);
                    if (!pe) return pe.status();
                    if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **pe, 0, ple_emb_h.data(), ple_bytes))) return st;
                }
            }
            return Status::ok();
        };

        if (tp2_graph_state_ == DecodeGraphState::Captured) {
            if (!(st = prep_inputs())) return st;
            if (!(st = kv_cache_.ensure_blocks_for(pos_offset + 1u))) return st;
            cputail_begin_step(1u);
            if (!(st = launch_tp2_graph_pair(*devs[0], *devs[1], pos_offset, 0u))) { cputail_end_step(true); return st; }
            kv_cache_.advance(1u);
            if (cfg_.is_moe()) stats_.moe_expert_dispatches += static_cast<uint64_t>(cfg_.num_layers) * cfg_.num_experts_per_tok;
            auto res = argmax_pair();
            cputail_end_step(!res.is_ok());
            if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
            return res;
        }

        if (tp2_graph_state_ == DecodeGraphState::Warmed) {
            if (!(st = prep_inputs())) return st;
            if (!(st = kv_cache_.ensure_blocks_for(kv_cache_.max_seq_len()))) return st;
            (void)devs[0]->synchronize();
            (void)devs[1]->synchronize();
            Status b0 = devs[0]->begin_decode_graph_capture(pos_offset);
            Status b1 = b0.is_ok() ? devs[1]->begin_decode_graph_capture(pos_offset) : Status::ok();
            if (b0.is_ok() && b1.is_ok()) {
                pre_uploaded_decode_ = true;
                cputail_armed_ = tp_cputail_active_;
                auto trunk_or = forward_trunk(one, pos_offset);
                Status cap_st = trunk_or.status();
                if (cap_st.is_ok() && tp_last_h1_) cap_st = run_lm_pair(*trunk_or->second, *tp_last_h1_);
                cputail_armed_ = false;
                pre_uploaded_decode_ = false;
                Status e0 = devs[0]->end_decode_graph_capture();
                Status e1 = devs[1]->end_decode_graph_capture();
                if (cap_st.is_ok() && e0.is_ok() && e1.is_ok()) {
                    tp2_graph_state_ = DecodeGraphState::Captured;
                    SI_LOG_INFO("Captured Dual-GPU TP=2 decode HIP Graph across %s + %s",
                                devs[0]->info().id.c_str(), devs[1]->info().id.c_str());
                    cputail_begin_step(1u);
                    if (!(st = launch_tp2_graph_pair(*devs[0], *devs[1], pos_offset, 0u))) { cputail_end_step(true); return st; }
                    auto res = argmax_pair();
                    cputail_end_step(!res.is_ok());
                    if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
                    return res;
                }
                devs[0]->invalidate_decode_graph();
                devs[1]->invalidate_decode_graph();
                tp2_graph_state_ = DecodeGraphState::Disabled;
                SI_LOG_INFO("Dual-GPU TP=2 decode graph capture disabled: %s / %s / %s",
                            cap_st.to_string().c_str(), e0.to_string().c_str(), e1.to_string().c_str());
                kv_cache_.set_seq_len(pos_offset);
                pre_uploaded_decode_ = true;
                auto t2 = forward_trunk(one, pos_offset);
                pre_uploaded_decode_ = false;
                if (!t2) return t2.status();
                if (!(st = run_lm_pair(*t2->second, *tp_last_h1_))) return st;
                return argmax_pair();
            } else {
                SI_LOG_INFO("Dual-GPU TP=2 decode graph begin_capture failed: %s / %s",
                            b0.to_string().c_str(), b1.to_string().c_str());
                devs[0]->invalidate_decode_graph();
                devs[1]->invalidate_decode_graph();
                tp2_graph_state_ = DecodeGraphState::Disabled;
            }
        }

        if (tp2_graph_state_ == DecodeGraphState::Cold) {
            if (!(st = prep_inputs())) return st;
            cputail_begin_step(1u);
            pre_uploaded_decode_ = true;
            auto trunk_or = forward_trunk(one, pos_offset);
            pre_uploaded_decode_ = false;
            if (!trunk_or) { cputail_end_step(true); return trunk_or.status(); }
            if (!(st = run_lm_pair(*trunk_or->second, *tp_last_h1_))) { cputail_end_step(true); return st; }
            tp2_graph_state_ = DecodeGraphState::Warmed;
            auto res = argmax_pair();
            cputail_end_step(!res.is_ok());
            if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
            return res;
        }
    }

    cputail_begin_step(1u);
    auto trunk_or = forward_trunk(one, pos_offset);
    if (!trunk_or) { cputail_end_step(true); return trunk_or.status(); }
    if (!tp_last_h1_) { cputail_end_step(true); return Status::unimplemented("TP=2 peer hidden state missing"); }
    if (!(st = run_lm_pair(*trunk_or->second, *tp_last_h1_))) { cputail_end_step(true); return st; }
    auto res = argmax_pair();
    cputail_end_step(!res.is_ok());
    if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
    return res;
}

StatusOr<std::vector<std::vector<float>>> TransformerModel::forward_logits_batch_tp2(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    auto trunk_or = forward_trunk(tokens, pos_offset);
    if (!trunk_or) return trunk_or.status();
    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const std::size_t all_h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Buffer* hs[2] = {trunk_or->second.get(), tp_last_h1_.get()};
    Status st = Status::ok();

    std::vector<std::vector<float>> out(seq_q, std::vector<float>(cfg_.vocab_size));
    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        Stream& ds = d.default_stream();
        auto fn = d.allocate(all_h_bytes);
        if (!fn) return fn.status();
        const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
        const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
        const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
        const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(st = run_static_hc_read(d, *hs[r], *hrd.buf, *onorm.buf, **fn, seq_q))) return st;
        } else if (cfg_.is_hc()) {
            if (!(st = run_hc_read(d, *hs[r], ohc, **fn, nullptr, seq_q))) return st;
        } else {
            if (!(st = d.op_rmsnorm(ds, *hs[r], *onorm.buf, **fn,
                                    {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.final_norm_add_one}))) return st;
        }
        const uint32_t vc = tp_vocab_counts_[r];
        auto lb = d.allocate(static_cast<std::size_t>(seq_q) * vc * sizeof(float));
        if (!lb) return lb.status();
        if (!(st = d.op_gemm(ds, **fn, *lmh.buf, **lb,
                             {.M = seq_q, .N = vc, .K = H, .trans_b = true, .alpha = lmh.tensor_scale * cfg_.output_multiplier, .b_dtype = lmh.dtype}))) return st;
        std::vector<float> flat(static_cast<std::size_t>(seq_q) * vc);
        if (!(st = d.copy_from_device(flat.data(), **lb, 0, flat.size() * sizeof(float)))) return st;
        for (uint32_t t = 0; t < seq_q; ++t) {
            std::memcpy(out[t].data() + tp_vocab_starts_[r],
                        flat.data() + static_cast<std::size_t>(t) * vc,
                        static_cast<std::size_t>(vc) * sizeof(float));
        }
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        for (auto& row : out) for (float& v : row) v = cap * std::tanh(v / cap);
    }
    return out;
}

} // namespace si
