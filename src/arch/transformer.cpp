#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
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

// Asynchronous non-blocking NVMe readahead hint (read-only mmap_lock, 0 TLB shootdowns!)
// so Tier 3 NVMe reads overlap with GPU execution and CPU Stage 1 compute.
void advise_willneed_pages(const void* ptr, std::size_t nbytes) noexcept {
#if defined(__linux__) && defined(MADV_WILLNEED)
    if (!ptr || nbytes == 0u) return;
    static const std::size_t pg = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~(pg - 1u);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + nbytes + pg - 1u) & ~(pg - 1u);
    if (end > start) {
        (void)::madvise(reinterpret_cast<void*>(start), end - start, MADV_WILLNEED);
    }
#else
    (void)ptr; (void)nbytes;
#endif
}

// Fast Padé [3/4] rational tanh(x) for x >= 0, accurate to < 2e-7 across [0, 5] and ~8x faster than libm std::tanh.
inline float fast_tanh_pos(float x) noexcept {
    if (x >= 4.97f) return 1.0f;
    const float x2 = x * x;
    const float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return num / den;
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
    if (!npu_dev || npu_dev == &gpu_dev) {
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

} // namespace

Status TransformerModel::transfer_buffer(Device& src_dev, const Buffer& src, std::size_t src_off,
                                         Device& dst_dev, Buffer& dst, std::size_t dst_off,
                                         std::size_t bytes) {
    if (&src_dev != &dst_dev) {
        ++stats_.cross_device_transfers;
        stats_.cross_device_bytes += bytes;
    }
    return TransferEngine::copy(src_dev, src, src_off, dst_dev, dst, dst_off, bytes);
}

namespace {

// Zero-copy host-pointer view over a slice of a Unified-G1 mapped GPU buffer so a coherent CPU
// device can execute concurrently on the exact same DDR5 pages with zero extra RAM or memcpy.
class HostViewBuffer final : public Buffer {
public:
    HostViewBuffer(Device& dev, void* ptr, std::size_t bytes)
        : dev_(dev), ptr_(ptr), bytes_(bytes) {}
    Device& device() const noexcept override { return dev_; }
    std::size_t size_bytes() const noexcept override { return bytes_; }
    MemDomain domain() const noexcept override { return MemDomain::UnifiedShared; }
    void* host_ptr() const noexcept override { return ptr_; }
    void* native_handle() const noexcept override { return ptr_; }

private:
    Device& dev_;
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

} // namespace

static bool dtype_supports_dense_gpu_stream(DType dt) noexcept {
    switch (dt) {
        case DType::NVFP4:
        case DType::NVFP4_SPLIT:
        case DType::MXFP4:
        case DType::Q8_0:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::F16:
        case DType::BF16:
            return true;
        default:
            return false;
    }
}

static uint32_t dense_gpu_stream_min_m() noexcept {
    static const uint32_t val = []() -> uint32_t {
        if (const char* dis = std::getenv("SI_DISABLE_DENSE_GPU_STREAM"); dis && dis[0] == '1') {
            return 0xFFFFFFFFu;
        }
        if (const char* v = std::getenv("SI_DENSE_GPU_STREAM_MIN_M")) {
            const int n = std::atoi(v);
            if (n >= 1) return static_cast<uint32_t>(n);
        }
        return 32u;
    }();
    return val;
}

float TransformerModel::query_dense_nvfp4_uniform_d(const WeightBuf& w) {
    if (w.dtype != DType::NVFP4 || !w.buf || !w.buf->host_ptr()) return 0.0f;
    const void* ptr = w.buf->host_ptr();
    if (auto it = dense_nvfp4_uniform_d_.find(ptr); it != dense_nvfp4_uniform_d_.end()) return it->second;
    const std::size_t nb = w.buf->size_bytes() / sizeof(BlockNVFP4);
    float ud = 0.0f;
    if (nb > 0u && w.buf->size_bytes() == nb * sizeof(BlockNVFP4)) {
        const auto* blks = static_cast<const BlockNVFP4*>(ptr);
        const float d0 = blks[0].d;
        if (d0 > 0.0f && std::isfinite(d0)) {
            bool all_eq = true;
            for (std::size_t i = 1u; i < nb; ++i) {
                if (blks[i].d != d0) { all_eq = false; break; }
            }
            if (all_eq) ud = d0;
        }
    }
    dense_nvfp4_uniform_d_[ptr] = ud;
    return ud;
}

bool TransformerModel::pin_dense_host_once(Device& gdev, void* ptr, std::size_t bytes) {
    if (!ptr || bytes == 0u) return false;
    if (pinned_dense_ptrs_.find(ptr) != pinned_dense_ptrs_.end()) return true;
    if (gdev.register_host_memory(ptr, bytes)) {
        pinned_dense_ptrs_.insert(ptr);
        pinned_ram_regs_.emplace_back(&gdev, ptr);
        return true;
    }
    return false;
}

void TransformerModel::release_dense_stream_scratch() noexcept {
    dense_stream_stage_[0].reset();
    dense_stream_stage_[1].reset();
    dense_stream_a_.reset();
    dense_stream_c_.reset();
    dense_ffn_gate_.reset();
    dense_ffn_up_.reset();
    dense_ffn_act_.reset();
    dense_attn_k_.reset();
    dense_attn_v_.reset();
}

Status TransformerModel::run_linear(Device& gpu_dev, Device* npu_dev, uint32_t npu_thresh,
                                    const Buffer& a, const WeightBuf& w, Buffer& c,
                                    uint32_t M, uint32_t N, uint32_t K, bool reuse_a_preq) {
    Status st;
    // Pinned-RAM PCIe -> discrete GPU Tensor Core prefill streaming for CPU-offloaded dense layers (e.g. Gemma 4 31B!):
    // Decode (M < 32) stays on CPU DDR5 AVX-VNNI (50.9 GB/s > 24 GB/s PCIe); prefill (M >= 32) streams to GPU Tensor Cores!
    if (gpu_dev.info().kind == DeviceKind::Cpu && dense_prefill_gpu_ != nullptr &&
        M >= dense_gpu_stream_min_m() && N >= 256u && (K & 63u) == 0u &&
        dtype_supports_dense_gpu_stream(w.dtype) &&
        w.buf && w.buf->host_ptr() && a.host_ptr() && c.host_ptr()) {
        Device& gdev = *dense_prefill_gpu_;
        Stream& gs = gdev.default_stream();
        DeviceScratch& gsc = scratch_for(gdev);
        const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
        const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
        const std::size_t w_bytes = w.buf->size_bytes();
        std::size_t need_new = 0u;
        if (!gsc.norm || gsc.norm->size_bytes() < a_bytes) need_new += a_bytes;
        if (!gsc.q    || gsc.q->size_bytes()    < c_bytes) need_new += c_bytes;
        if (!dense_stream_stage_[0] || dense_stream_stage_[0]->size_bytes() < w_bytes) need_new += w_bytes;
        const uint64_t free_vram = (need_new > 0u) ? gdev.query_free_mem_bytes() : (1ull << 40);
        constexpr uint64_t kHeadroom = 128ull << 20;
        if (free_vram >= need_new + kHeadroom) {
            bool alloc_ok = true;
            if (!gsc.norm || gsc.norm->size_bytes() < a_bytes) {
                gsc.norm.reset();
                auto b_or = gdev.allocate(a_bytes, MemDomain::DeviceLocal);
                if (b_or) gsc.norm = std::move(*b_or); else alloc_ok = false;
            }
            if (alloc_ok && (!gsc.q || gsc.q->size_bytes() < c_bytes)) {
                gsc.q.reset();
                auto b_or = gdev.allocate(c_bytes, MemDomain::DeviceLocal);
                if (b_or) gsc.q = std::move(*b_or); else alloc_ok = false;
            }
            if (alloc_ok && (!dense_stream_stage_[0] || dense_stream_stage_[0]->size_bytes() < w_bytes)) {
                dense_stream_stage_[0].reset();
                auto b_or = gdev.allocate(w_bytes, MemDomain::DeviceLocal);
                if (b_or) dense_stream_stage_[0] = std::move(*b_or); else alloc_ok = false;
            }
            if (alloc_ok) {
                const bool pinned = pin_dense_host_once(gdev, w.buf->host_ptr(), w_bytes);
                if (!(st = gdev.copy_to_device_async(gs, *gsc.norm, 0u, a.host_ptr(), a_bytes))) return st;
                if (!(st = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, w.buf->host_ptr(), w_bytes, 0u, pinned))) return st;
                if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                const float ud = query_dense_nvfp4_uniform_d(w);
                st = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[0], *gsc.q,
                                  {.M = M, .N = N, .K = K, .trans_b = true,
                                   .alpha = w.tensor_scale, .b_dtype = w.dtype, .nvfp4_uniform_d = ud});
                if (st) {
                    if (!(st = gdev.copy_from_device(c.host_ptr(), *gsc.q, 0u, c_bytes))) return st;
                    // Run optional LoRA delta on host/gpu_dev if attached
                    if (active_lora_ && !w.lora_target.empty()) {
                        auto dp_or = active_lora_->get_for_device(gpu_dev, w.lora_target);
                        if (!dp_or) return dp_or.status();
                        if (const auto* dp = *dp_or; dp != nullptr && dp->rank > 0) {
                            auto tmp_or = gpu_dev.allocate(static_cast<std::size_t>(M) * dp->rank * sizeof(float), MemDomain::DeviceLocal);
                            if (!tmp_or) return tmp_or.status();
                            Stream& s = gpu_dev.default_stream();
                            st = gpu_dev.op_gemm(s, a, *dp->a_buf, **tmp_or,
                                                 {.M = M, .N = dp->rank, .K = K, .trans_b = true, .b_dtype = DType::F32});
                            if (!st) return st;
                            st = gpu_dev.op_gemm(s, **tmp_or, *dp->b_buf, c,
                                                 {.M = M, .N = N, .K = dp->rank, .trans_b = true,
                                                  .alpha = dp->scale, .beta = 1.0f, .b_dtype = DType::F32});
                            if (!st) return st;
                        }
                    }
                    return Status::ok();
                }
            }
        }
    }
    const bool has_npu_w = (npu_dev != nullptr && w.npu_buf != nullptr);
    const bool has_co_cpu = (co_prefill_dev_ != nullptr && &gpu_dev != co_prefill_dev_);
    if (has_npu_w && !has_co_cpu && M >= npu_thresh && M < 128u) {
        // Small-M NPU-hybrid offload path (zero-copy via WB-cached activation buffer or DMA-BUF).
        const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
        const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
        if (a.host_ptr() != nullptr && c.host_ptr() != nullptr &&
            gpu_dev.info().coherent_host_group_id != 0 &&
            gpu_dev.info().coherent_host_group_id == npu_dev->info().coherent_host_group_id) {
            st = gpu_dev.synchronize();
            if (!st) return st;
            HostViewBuffer a_v(*npu_dev, a.host_ptr(), a_bytes);
            HostViewBuffer c_v(*npu_dev, c.host_ptr(), c_bytes);
            st = npu_dev->op_gemm(npu_dev->default_stream(), a_v, *w.npu_buf, c_v,
                                  {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = w.dtype});
            if (st) ++stats_.npu_gemm_dispatches;
        } else {
            auto& nsc = scratch_for(*npu_dev);
            if (!nsc.npu_a || nsc.npu_a->size_bytes() < a_bytes) {
                auto b_or = npu_dev->allocate(a_bytes, MemDomain::DmaBuf);
                if (b_or) nsc.npu_a = std::move(*b_or);
            }
            if (!nsc.npu_c || nsc.npu_c->size_bytes() < c_bytes) {
                auto b_or = npu_dev->allocate(c_bytes, MemDomain::DmaBuf);
                if (b_or) nsc.npu_c = std::move(*b_or);
            }
            if (nsc.npu_a && nsc.npu_c) {
                st = transfer_buffer(gpu_dev, a, 0, *npu_dev, *nsc.npu_a, 0, a_bytes);
                if (!st) return st;
                st = npu_dev->op_gemm(npu_dev->default_stream(), *nsc.npu_a, *w.npu_buf, *nsc.npu_c,
                                      {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = w.dtype});
                if (!st) return st;
                ++stats_.npu_gemm_dispatches;
                st = transfer_buffer(*npu_dev, *nsc.npu_c, 0, gpu_dev, c, 0, c_bytes);
            } else {
                st = gpu_dev.op_gemm(gpu_dev.default_stream(), a, *w.buf, c,
                                     {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = w.dtype});
            }
        }
    } else if (gpu_dev.info().kind == DeviceKind::Cpu && M >= 16u && !active_lora_ &&
               ffn_stream_dev_ && ffn_stream_stage_[0] &&
               w.buf && w.buf->host_ptr() && a.host_ptr() && c.host_ptr() &&
               w.buf->size_bytes() <= ffn_stream_stage_[0]->size_bytes() &&
               (w.dtype == DType::F32 || w.dtype == DType::F16 || w.dtype == DType::BF16 ||
                (ffn_stream_dev_->info().supported_quants & dtype_to_quant_bit(w.dtype)) != 0u)) {
        // Accelerate CPU-overflow linear projections (wq/wk/wv/wo on oversized dense models like Gemma 4 31B)
        // on the companion GPU via DeviceLocal staging (5-9x faster than CPU prefill, 0 extra VRAM!).
        Device& gdev = *ffn_stream_dev_;
        Stream& gs = gdev.default_stream();
        DeviceScratch& gsc = scratch_for(gdev);
        const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
        const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
        auto ga_or = ensure_scratch(gdev, gsc.norm, a_bytes);
        auto gc_or = ensure_scratch(gdev, gsc.q, c_bytes);
        if (ga_or && gc_or) {
            st = gdev.copy_to_device(*ffn_stream_stage_[0], 0u, w.buf->host_ptr(), w.buf->size_bytes());
            if (st) st = gdev.copy_to_device(**ga_or, 0u, a.host_ptr(), a_bytes);
            if (st) st = gdev.op_gemm(gs, **ga_or, *ffn_stream_stage_[0], **gc_or,
                                      {.M = M, .N = N, .K = K, .trans_b = true,
                                       .alpha = w.tensor_scale, .b_dtype = w.dtype});
            if (st) st = gdev.copy_from_device(c.host_ptr(), **gc_or, 0u, c_bytes);
        } else {
            st = gpu_dev.op_gemm(gpu_dev.default_stream(), a, *w.buf, c,
                                 {.M = M, .N = N, .K = K, .trans_b = true, .alpha = w.tensor_scale, .b_dtype = w.dtype, .reuse_a_preq = reuse_a_preq});
        }
    } else {
        st = gpu_dev.op_gemm(gpu_dev.default_stream(), a, *w.buf, c,
                             {.M = M, .N = N, .K = K, .trans_b = true, .alpha = w.tensor_scale, .b_dtype = w.dtype, .reuse_a_preq = reuse_a_preq});
    }
    if (!st) return st;

    // Inline multi-task LoRA delta (Jina Embeddings v3): C += scale * (A @ lora_A[t]^T) @ lora_B[t]^T
    if (active_task_id_ >= 0 && w.task_lora && static_cast<uint32_t>(active_task_id_) < w.task_lora->num_tasks) {
        const auto& tl = *w.task_lora;
        const uint32_t r = tl.rank;
        const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
        const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
        std::vector<float> ah(static_cast<std::size_t>(M) * K);
        std::vector<float> ch(static_cast<std::size_t>(M) * N);
        if (gpu_dev.info().kind == DeviceKind::Cpu && a.host_ptr() && c.host_ptr()) {
            std::memcpy(ah.data(), a.host_ptr(), a_bytes);
            std::memcpy(ch.data(), c.host_ptr(), c_bytes);
        } else {
            if (!(st = gpu_dev.copy_from_device(ah.data(), a, 0, a_bytes))) return st;
            if (!(st = gpu_dev.copy_from_device(ch.data(), c, 0, c_bytes))) return st;
        }
        const float* la = tl.a.data() + static_cast<std::size_t>(active_task_id_) * r * K;
        const float* lb = tl.b.data() + static_cast<std::size_t>(active_task_id_) * N * r;
        std::vector<float> tmp(r);
        for (uint32_t m = 0u; m < M; ++m) {
            const float* a_row = ah.data() + static_cast<std::size_t>(m) * K;
            float* c_row = ch.data() + static_cast<std::size_t>(m) * N;
            for (uint32_t ri = 0u; ri < r; ++ri) {
                const float* lar = la + static_cast<std::size_t>(ri) * K;
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(a_row[k]) * lar[k];
                tmp[ri] = static_cast<float>(acc) * tl.scale;
            }
            for (uint32_t n = 0u; n < N; ++n) {
                const float* lbr = lb + static_cast<std::size_t>(n) * r;
                double acc = 0.0;
                for (uint32_t ri = 0u; ri < r; ++ri) acc += static_cast<double>(tmp[ri]) * lbr[ri];
                c_row[n] += static_cast<float>(acc);
            }
        }
        if (gpu_dev.info().kind == DeviceKind::Cpu && c.host_ptr()) {
            std::memcpy(c.host_ptr(), ch.data(), c_bytes);
        } else {
            if (!(st = gpu_dev.copy_to_device(c, 0, ch.data(), c_bytes))) return st;
        }
    }

    // Hot-swappable runtime LoRA delta: C += scale * (A @ lora_A^T) @ lora_B^T
    if (active_lora_ && !w.lora_target.empty()) {
        auto dp_or = active_lora_->get_for_device(gpu_dev, w.lora_target);
        if (!dp_or) return dp_or.status();
        if (const auto* dp = *dp_or; dp != nullptr && dp->rank > 0) {
            auto tmp_or = gpu_dev.allocate(static_cast<std::size_t>(M) * dp->rank * sizeof(float),
                                           MemDomain::DeviceLocal);
            if (!tmp_or) return tmp_or.status();
            Stream& s = gpu_dev.default_stream();
            st = gpu_dev.op_gemm(s, a, *dp->a_buf, **tmp_or,
                                 {.M = M, .N = dp->rank, .K = K, .trans_b = true, .b_dtype = DType::F32});
            if (!st) return st;
            st = gpu_dev.op_gemm(s, **tmp_or, *dp->b_buf, c,
                                 {.M = M, .N = N, .K = dp->rank, .trans_b = true,
                                  .alpha = dp->scale, .beta = 1.0f, .b_dtype = DType::F32});
            if (!st) return st;
        }
    }
    return Status::ok();
}

StatusOr<std::unique_ptr<TransformerModel>> TransformerModel::load(
    const ModelArchive& archive,
    const PlacementPlan& plan,
    uint32_t max_seq_len,
    KVDType kv_dtype) {
    const ModelConfig& cfg = archive.config;
    if (cfg.num_layers == 0 || cfg.hidden_size == 0 || cfg.num_heads == 0 || cfg.vocab_size == 0) {
        return Status::invalid_argument("Incomplete ModelConfig in ModelArchive");
    }
    if (plan.layers.size() != cfg.num_layers || !plan.embed_device || !plan.lm_head_device) {
        return Status::invalid_argument("PlacementPlan does not match ModelConfig");
    }

    auto model = std::make_unique<TransformerModel>();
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

    const uint32_t kv_max = (max_seq_len > 0) ? max_seq_len : std::min<uint32_t>(model->cfg_.max_seq_len, 4096);
    Status st = model->kv_cache_.init(model->cfg_, plan, kv_max, kv_dtype);
    if (!st) return st;
    if (cfg.is_moe()) {
        model->moe_heat_.init(cfg.num_layers, cfg.num_experts);
    }

    // 1. Token embeddings (keep zero-copy host mmap when Qwen4-HC has tight GPU VRAM to free ~540 MiB!)
    const WeightTensor* emb_wt = find_any(archive, {"token_embd.weight", "model.embed_tokens.weight", "model.language_model.embed_tokens.weight", "model.embed.weight"});
    if (!emb_wt) return Status::not_found("Missing token embedding weight tensor");

    // Helper to release OS page cache for large GPU-uploaded FILE-BACKED mmap regions so cold host experts keep RAM cache!
    // CRITICAL: Never call MADV_DONTNEED on anonymous heap allocations (archive.owned_storage), which zeroes them on Linux!
    auto advise_dontneed = [&archive](const void* ptr, std::size_t nbytes) {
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
        (void)archive; (void)ptr; (void)nbytes;
#endif
    };
    (void)advise_dontneed;

    auto find_or_open_host_mmap = [&](const MmapFile& src_mm) -> const uint8_t* {
        for (const auto& existing : model->host_mmaps_) {
            if (existing.path() == src_mm.path()) return existing.data();
        }
        auto reopened = MmapFile::open(src_mm.path());
        if (!reopened) return nullptr;
        model->host_mmaps_.push_back(std::move(*reopened));
        return model->host_mmaps_.back().data();
    };

    auto retain_mmap_ptr = [&](const WeightTensor& wt) -> const uint8_t* {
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
    };

    auto retain_mmap_view = [&](const WeightTensor& wt, PleTableView& out_view) -> bool {
        if (!wt.data || wt.shape.size() < 2) return false;
        const uint8_t* p_host = retain_mmap_ptr(wt);
        if (!p_host) return false;
        const uint32_t rdim = static_cast<uint32_t>(wt.shape.back());
        uint64_t nrows = 1;
        for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
            nrows *= static_cast<uint64_t>(wt.shape[i]);
        }
        out_view.data = p_host;
        out_view.dtype = wt.dtype;
        out_view.num_rows = nrows;
        out_view.row_dim = rdim;
        out_view.row_bytes = dtype_nbytes(wt.dtype, rdim);
        return true;
    };

    // Compute total archive weight footprint (excluding optional PLE table which has its own RAM/NVMe tiering)
    // so we strictly enforce Regime 1 (All-in-VRAM) -> Regime 2 (Full-RAM + Hot-VRAM) -> Regime 3 (NVMe + RAM/VRAM caches).
    uint64_t total_archive_bytes = 0u;
    for (const auto& [tname, wt] : archive.tensors) {
        if (tname == "per_layer_token_embd.weight" || tname == "model.embed_tokens_per_layer.weight") continue;
        total_archive_bytes += wt.nbytes;
    }
    const bool emb_dev_is_gpu = (plan.embed_device->info().kind != DeviceKind::Cpu);
    uint64_t free_vram_start = 0u;
    uint64_t total_vram_start = 0u;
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
    const uint64_t vram_headroom_start = (total_vram_start >= 4ULL * 1024ULL * 1024ULL * 1024ULL)
                                             ? (512ULL * 1024ULL * 1024ULL)
                                             : (64ULL * 1024ULL * 1024ULL);
    const bool model_exceeds_vram = emb_dev_is_gpu && (total_archive_bytes + vram_headroom_start > free_vram_start);

    const bool keep_emb_on_host =
        cfg.embed_norm || emb_wt->dtype == DType::NVFP4 || emb_wt->dtype == DType::NVFP4_SPLIT || emb_wt->dtype == DType::MXFP8 ||
        (model_exceeds_vram && emb_wt->nbytes >= (256ULL * 1024ULL * 1024ULL));
    model->host_tok_embd_scale_ = emb_wt->tensor_scale;

    if (keep_emb_on_host) {
        const uint64_t avail_ram = query_host_mem_available_bytes();
        const uint64_t ram_headroom = (avail_ram >= 8ULL * 1024ULL * 1024ULL * 1024ULL)
                                          ? (4ULL * 1024ULL * 1024ULL * 1024ULL)
                                          : (512ULL * 1024ULL * 1024ULL);
        const uint32_t rdim = static_cast<uint32_t>(emb_wt->shape.back());
        uint64_t nrows = 1;
        for (std::size_t i = 0; i + 1 < emb_wt->shape.size(); ++i) nrows *= static_cast<uint64_t>(emb_wt->shape[i]);
        if (emb_wt->data && avail_ram >= emb_wt->nbytes + ram_headroom) {
            auto buf = std::make_unique_for_overwrite<uint8_t[]>(emb_wt->nbytes);
            std::memcpy(buf.get(), emb_wt->data, emb_wt->nbytes);
            model->host_tok_embd_.data = buf.get();
            model->host_tok_embd_.dtype = emb_wt->dtype;
            model->host_tok_embd_.num_rows = nrows;
            model->host_tok_embd_.row_dim = rdim;
            model->host_tok_embd_.row_bytes = dtype_nbytes(emb_wt->dtype, rdim);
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
    if (!cfg.is_hy4_flash())
    if (const WeightTensor* ple_wt = find_any(archive, {"per_layer_token_embd.weight", "model.embed_tokens_per_layer.weight"})) {
        const uint64_t avail_ram = query_host_mem_available_bytes();
        bool any_uma_gpu = (emb_dev_is_gpu && plan.embed_device->info().unified_memory);
        for (Device* d : plan.active_devices) {
            if (d && d->info().kind != DeviceKind::Cpu && d->info().unified_memory) any_uma_gpu = true;
        }
        const bool copy_to_ram = should_preload_ple_to_ram(
            ple_wt->nbytes, avail_ram, total_archive_bytes, free_vram_start, any_uma_gpu);

        const uint32_t rdim = static_cast<uint32_t>(ple_wt->shape.back());
        uint64_t nrows = 1;
        for (std::size_t i = 0; i + 1 < ple_wt->shape.size(); ++i) {
            nrows *= static_cast<uint64_t>(ple_wt->shape[i]);
        }

        if (copy_to_ram && ple_wt->data && ple_wt->nbytes > 0) {
            model->ple_ram_buf_.resize(ple_wt->nbytes);
            // Parallel chunked memcpy warms every host RAM page fast across DDR5 channels!
            constexpr std::size_t kChunk = 16ULL * 1024ULL * 1024ULL;
            const std::size_t n_chunks = (ple_wt->nbytes + kChunk - 1) / kChunk;
            if (n_chunks > 1) {
                static ThreadPool copy_pool;
                copy_pool.parallel_for(n_chunks, [&](std::size_t b, std::size_t e) {
                    const auto* src = static_cast<const uint8_t*>(ple_wt->data);
                    for (std::size_t c = b; c < e; ++c) {
                        const std::size_t off = c * kChunk;
                        const std::size_t len = std::min(kChunk, ple_wt->nbytes - off);
                        std::memcpy(model->ple_ram_buf_.data() + off, src + off, len);
                    }
                });
            } else {
                std::memcpy(model->ple_ram_buf_.data(), ple_wt->data, ple_wt->nbytes);
            }
            model->ple_table_.data = model->ple_ram_buf_.data();
            model->ple_table_.dtype = ple_wt->dtype;
            model->ple_table_.num_rows = nrows;
            model->ple_table_.row_dim = rdim;
            model->ple_table_.row_bytes = dtype_nbytes(ple_wt->dtype, rdim);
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

    if (cfg.gemma4_ple_dim > 0u && model->ple_table_.valid()) {
        if (const WeightTensor* mp = find_any(archive, {"per_layer_model_proj.weight", "model.per_layer_model_projection.weight"})) {
            auto mp_or = upload_tensor(*plan.embed_device, *mp, false);
            if (!mp_or) return mp_or.status();
            model->g4_ple_model_proj_ = std::move(*mp_or);
        }
        if (const WeightTensor* pn = find_any(archive, {"per_layer_proj_norm.weight", "model.per_layer_projection_norm.weight"})) {
            const uint32_t pd = cfg.gemma4_ple_dim;
            std::vector<float> pnv(pd, 1.0f);
            dequantize_row(pn->dtype, pn->data, pnv.data(), pd);
            const float inv_sq2 = 1.0f / std::sqrt(2.0f);
            for (float& v : pnv) v *= inv_sq2;
            auto pnb = plan.embed_device->allocate(static_cast<std::size_t>(pd) * sizeof(float), MemDomain::DeviceLocal);
            if (!pnb) return pnb.status();
            if (!(st = plan.embed_device->copy_to_device(**pnb, 0, pnv.data(), static_cast<std::size_t>(pd) * sizeof(float)))) return st;
            model->g4_ple_proj_norm_.device = plan.embed_device;
            model->g4_ple_proj_norm_.buf = std::move(*pnb);
            model->g4_ple_proj_norm_.dtype = DType::F32;
        }
    }

    // Dual-GPU P2P TP=2 for MoE / Qwen4 / NemoChonk / Muse-Glimmer models (handled cleanly in transformer_tp2.cpp)
    if (plan.parallel_mode == "hetero_tp" && !plan.layers.empty() &&
        plan.layers[0].tp_shards.size() == 2 &&
        (cfg.is_moe() || cfg.is_hc() || !cfg.layer_is_gdn.empty() || cfg.arch == "museglimmer" || cfg.arch == "gemma4")) {
        model->tp_full_active_ = true;
        if (const char* pm = std::getenv("SI_PROFILE_MOE"); pm && pm[0] == '1') {
            model->profile_moe_ = true;
        }
        Status tp_st = model->load_tp2_model(archive);
        if (!tp_st) return tp_st;
        return model;
    }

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
        const WeightTensor* norm_wt = find_any(archive, {"output_norm.weight", "model.norm.weight", "model.language_model.norm.weight"});
        if (norm_wt) {
            auto onorm_or = upload_tensor(*plan.lm_head_device, *norm_wt, true);
            if (!onorm_or) return onorm_or.status();
            model->output_norm_ = std::move(*onorm_or);
            if (cfg.use_layernorm) {
                arch_load_host_f32(archive, {"output_norm.weight", "model.norm.weight"}, model->output_norm_w_);
                arch_load_host_f32(archive, {"output_norm.bias", "model.norm.bias"}, model->output_norm_b_);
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
        arch_load_host_f32(archive, {"token_embd_norm.weight", "embeddings.LayerNorm.weight"}, model->embed_ln_w_);
        arch_load_host_f32(archive, {"token_embd_norm.bias", "embeddings.LayerNorm.bias"}, model->embed_ln_b_);
    }

    // Optional Jina Reranker v3 / v3.5 2-layer MLP projector (projector.0.weight -> ReLU -> projector.2.weight)
    if (const WeightTensor* p0 = archive.find_tensor("projector.0.weight")) {
        if (const WeightTensor* p2 = archive.find_tensor("projector.2.weight");
            p2 && p0->shape.size() >= 2 && p2->shape.size() >= 2) {
            if (Status s0 = arch_decode_tensor_f32(*p0, model->jina_proj_.w0); !s0) return s0;
            if (Status s2 = arch_decode_tensor_f32(*p2, model->jina_proj_.w2); !s2) return s2;
            arch_load_host_f32(archive, {"projector.0.bias"}, model->jina_proj_.b0);
            arch_load_host_f32(archive, {"projector.2.bias"}, model->jina_proj_.b2);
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
        arch_load_host_f32(archive, {"dense_head.bias"}, model->dense_head_.b);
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
            arch_load_host_f32(archive, {"classifier.dense.bias"}, model->cls_head_.dense_b);
            model->cls_head_.hid_dim = static_cast<uint32_t>(cd->shape[0]);
            model->cls_head_.in_dim  = static_cast<uint32_t>(cd->shape[1]);
        }
        if (Status os = arch_decode_tensor_f32(*co, model->cls_head_.out_w); !os) return os;
        arch_load_host_f32(archive, {"classifier.out_proj.bias"}, model->cls_head_.out_b);
        model->cls_head_.out_dim = static_cast<uint32_t>(co->shape[0]);
        if (model->cls_head_.in_dim == 0u) model->cls_head_.in_dim = static_cast<uint32_t>(co->shape[1]);
        model->cls_head_.active = (model->cls_head_.out_dim > 0u);
    } else if (const WeightTensor* cw = find_any(archive, {"classifier.weight", "score.weight", "cls.output.weight", "cls.weight"});
               cw && cw->shape.size() >= 2) {
        if (const WeightTensor* pw = archive.find_tensor("pooler.dense.weight"); pw && pw->shape.size() >= 2) {
            if (Status ps = arch_decode_tensor_f32(*pw, model->cls_head_.pool_w); !ps) return ps;
            arch_load_host_f32(archive, {"pooler.dense.bias"}, model->cls_head_.pool_b);
        }
        if (Status os = arch_decode_tensor_f32(*cw, model->cls_head_.out_w); !os) return os;
        arch_load_host_f32(archive, {"classifier.bias", "score.bias", "cls.output.bias", "cls.bias"}, model->cls_head_.out_b);
        model->cls_head_.out_dim = static_cast<uint32_t>(cw->shape[0]);
        model->cls_head_.in_dim  = static_cast<uint32_t>(cw->shape[1]);
        model->cls_head_.active = (model->cls_head_.out_dim > 0u && model->cls_head_.in_dim > 0u);
    }

    const bool single_q8_dense = (cfg.arch == "nemochonk" || (cfg.arch == "gemma4" && cfg.is_moe())) &&
                                 !std::getenv("SI_NO_Q8_DENSE") &&
                                 plan.embed_device && plan.embed_device->info().backend_name == "hip";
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

    if (cfg.is_inkling2()) {
        if (Status ik_st = model->load_inkling2_model(archive); !ik_st) return ik_st;
        model->single_gpu_graph_eligible_ = false;
        return model;
    }
    if (cfg.is_hy4_flash()) {
        model->ram_shared_bufs_.insert(model->ram_shared_bufs_.end(),
                                       archive.owned_buffers.begin(), archive.owned_buffers.end());
        if (Status hy_st = model->load_hy4_flash_model(archive); !hy_st) return hy_st;
        model->single_gpu_graph_eligible_ = false;
        return model;
    }

    // 3. Pass 1: Upload all dense trunk weights, norms, routers & shared experts FIRST so GPU VRAM
    //    is guaranteed for the full trunk before budgeting remaining VRAM for stacked MXFP4 MoE experts!
    if (cfg.embed_norm && plan.embed_device) {
        std::vector<float> ones(cfg.hidden_size, 1.0f);
        auto b_or = plan.embed_device->allocate(ones.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        if (!(st = plan.embed_device->copy_to_device(**b_or, 0, ones.data(), ones.size() * sizeof(float)))) return st;
        model->weightless_emb_norm_buf_ = std::move(*b_or);
    }
    std::unordered_map<Device*, std::pair<BufferPtr, BufferPtr>> weightless_qk_bufs;
    const bool use_lang_model_prefix =
        (archive.find_tensor("model.language_model.layers.0.input_layernorm.weight") != nullptr);
    model->layers_.resize(cfg.num_layers);
    struct DeferredMoeLayer {
        uint32_t layer_idx = 0;
        const WeightTensor* stacked_gate = nullptr;
        const WeightTensor* stacked_up = nullptr;
        const WeightTensor* stacked_down = nullptr;
        const WeightTensor* stacked_gate_up = nullptr;
    };
    std::vector<DeferredMoeLayer> deferred_moe_layers;

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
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

        auto load_req = [&](Device& dev, std::initializer_list<std::string> names,
                            bool force_f32, WeightBuf& dst, bool allow_q8 = false) -> Status {
            const WeightTensor* wt = find_any(archive, names);
            if (!wt) {
                return Status::not_found("Missing tensor for layer " + std::to_string(l) +
                                         " (e.g. " + *names.begin() + ")");
            }
            auto up = upload_tensor(dev, *wt, force_f32, MemDomain::DeviceLocal, allow_q8 && single_q8_dense);
            if (!up) return up.status();
            dst = std::move(*up);
            return Status::ok();
        };

        auto load_opt = [&](Device& dev, std::initializer_list<std::string> names,
                            bool force_f32, WeightBuf& dst) -> Status {
            const WeightTensor* wt = find_any(archive, names);
            if (!wt) return Status::ok();
            auto up = upload_tensor(dev, *wt, force_f32);
            if (!up) return up.status();
            dst = std::move(*up);
            return Status::ok();
        };

        // Weighted Heterogeneous Tensor Parallelism shard upload path
        if (!lp.tp_shards.empty()) {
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
            continue;
        }

        auto load_linear = [&](Device& dev, Device* npu_dev,
                               std::initializer_list<std::string> names,
                               WeightBuf& dst) -> Status {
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
                                                    model->stats_.npu_dmabuf_shared_weights,
                                                    false);
            if (!up) return up.status();
            dst = std::move(*up);
            // Keep 100% of GPU weights in full-speed DeviceLocal (~79.4 GB/s) and store only a compact
            // WB-cached host tail copy of ffn_up[rows-tail..rows) for concurrent NPU/CPU N-split (~225-285 MB on 8B).
            if ((lp.co_prefill_device != nullptr || npu_dev != nullptr) && !dst.npu_buf && wt->shape.size() >= 2 && wt->data) {
                const bool is_up  = (wt->name.find("ffn_up") != std::string::npos || wt->name.find("up_proj") != std::string::npos);
                const bool ldc_ok = (wt->dtype == DType::Q8_0 || wt->dtype == DType::Q4_K || wt->dtype == DType::Q5_K || wt->dtype == DType::Q6_K || wt->dtype == DType::NVFP4 || wt->dtype == DType::NVFP4_SPLIT);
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
            dst.lora_target = LoraAdapter::canonical_target_name(wt->name);
            if (wt->name.size() > 7 && wt->name.ends_with(".weight")) {
                const std::string stem = wt->name.substr(0, wt->name.size() - 7);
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
            return Status::ok();
        };

        auto load_host_f32 = [&](std::initializer_list<std::string> names,
                                 std::vector<float>& dst) -> bool {
            return arch_load_host_f32(archive, names, dst);
        };

        // Optional Qwen4-Exp Per-Layer Embedding (PLE) projections & norms
        if (cfg.is_ple_layer(l) && archive.find_tensor(g_pre + "ple_key.weight") != nullptr) {
            lw.ple.active = true;
            if (!(st = load_req(*lw.attn_dev, {g_pre + "ple_key.weight"}, false, lw.ple.key_proj))) return st;
            if (!(st = load_req(*lw.attn_dev, {g_pre + "ple_value.weight"}, false, lw.ple.value_proj))) return st;
            load_host_f32({g_pre + "ple_norm_key.weight"}, lw.ple.norm_key);
            load_host_f32({g_pre + "ple_norm_query.weight"}, lw.ple.norm_query);
            load_host_f32({g_pre + "ple_norm_conv.weight"}, lw.ple.norm_conv);
            load_host_f32({g_pre + "ple_conv1d.weight"}, lw.ple.conv1d);

            auto up_ple_f32 = [&](const std::vector<float>& v, BufferPtr& dst) {
                if (v.empty()) return;
                auto b = lw.attn_dev->allocate(v.size() * sizeof(float), MemDomain::DeviceLocal);
                if (b && lw.attn_dev->copy_to_device(**b, 0, v.data(), v.size() * sizeof(float)).is_ok()) {
                    dst = std::move(*b);
                }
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
            if (!cfg.is_mhc()) return;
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

        // Pre-attention norm OR Hyper-Connection (Qwen4-Exp dynamic OR NemoChonk static)
        if (cfg.is_hc() && cfg.hc_static) {
            if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_norm.weight"}, true, lw.attn_norm))) return st;
            if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_read.weight"}, true, lw.shc_attn.read))) return st;
            if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_write.weight"}, true, lw.shc_attn.write))) return st;
            if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_mix.weight"}, true, lw.shc_attn.mix))) return st;
            if (archive.find_tensor(g_pre + "hc_moe_read.weight")) {
                if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_moe_read.weight"}, true, lw.shc_moe_read))) return st;
                if (!(st = load_req(*lw.attn_dev, {g_pre + "ffn_pre_exp_norm.weight"}, true, lw.ffn_pre_exp_norm))) return st;
            }
        } else if (cfg.is_hc()) {
            if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_norm.weight"}, true, lw.hc_attn.norm))) return st;
            if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_up.weight"}, false, lw.hc_attn.up))) return st;
            if (archive.find_tensor(g_pre + "hc_attn_down_inject.weight")) {
                if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_down_inject.weight"}, false, lw.hc_attn.down_inject))) return st;
            } else {
                if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_down.weight"}, false, lw.hc_attn.down))) return st;
                if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_inject.weight"}, false, lw.hc_attn.inject))) return st;
            }
        } else if (cfg.post_norm_only || cfg.post_layernorm || cfg.arch == "modernbert") {
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, true, lw.attn_norm))) return st;
            if (cfg.use_layernorm) {
                load_host_f32({g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, lw.attn_norm_w);
                load_host_f32({g_pre + "attn_norm.bias", h_pre + "input_layernorm.bias"}, lw.attn_norm_b);
            }
        } else {
            if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, true, lw.attn_norm))) return st;
            if (cfg.use_layernorm) {
                load_host_f32({g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, lw.attn_norm_w);
                load_host_f32({g_pre + "attn_norm.bias", h_pre + "input_layernorm.bias"}, lw.attn_norm_b);
            }
        }

        const bool has_kda_weights = (find_any(archive, {
            h_pre + "linear_attn.f_a_proj.weight", h_pre + "self_attn.f_a_proj.weight", g_pre + "ssm_f_a.weight"}) != nullptr);
        if (cfg.is_gdn_layer(l) || has_kda_weights ||
            find_any(archive, {g_pre + "attn_qkv_gate.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"}) != nullptr) {
            lw.is_gdn = true;
            lw.gdn_is_kda = cfg.gdn_channel_wise_decay || has_kda_weights;
            if (archive.find_tensor(g_pre + "attn_qkv_gate.weight")) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_qkv_gate.weight"}, lw.gdn_in_qkvz))) return st;
            } else if (find_any(archive, {g_pre + "attn_qkv.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"})) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev,
                                       {g_pre + "attn_qkv.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"}, lw.gdn_in_qkv))) return st;
                if (find_any(archive, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight"})) {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight"}, lw.gdn_in_z))) return st;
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
                    const std::size_t tot_b = tq->nbytes + tk->nbytes + tv->nbytes + tz->nbytes;
                    auto buf_or = lw.attn_dev->allocate(tot_b, MemDomain::DeviceLocal);
                    if (!buf_or) return buf_or.status();
                    if (!(st = lw.attn_dev->copy_to_device(**buf_or, 0, tq->data, tq->nbytes))) return st;
                    if (!(st = lw.attn_dev->copy_to_device(**buf_or, tq->nbytes, tk->data, tk->nbytes))) return st;
                    if (!(st = lw.attn_dev->copy_to_device(**buf_or, tq->nbytes + tk->nbytes, tv->data, tv->nbytes))) return st;
                    if (!(st = lw.attn_dev->copy_to_device(**buf_or, tq->nbytes + tk->nbytes + tv->nbytes, tz->data, tz->nbytes))) return st;
                    lw.gdn_in_qkvz.buf = std::move(*buf_or);
                    lw.gdn_in_qkvz.dtype = tq->dtype;
                    if (lw.attn_dev->info().kind != DeviceKind::Cpu) {
                        advise_dontneed(tq->data, tq->nbytes);
                        advise_dontneed(tk->data, tk->nbytes);
                        advise_dontneed(tv->data, tv->nbytes);
                        advise_dontneed(tz->data, tz->nbytes);
                    }
                } else if (can_fuse_qkv) {
                    const std::size_t tot_b = tq->nbytes + tk->nbytes + tv->nbytes;
                    auto buf_or = lw.attn_dev->allocate(tot_b, MemDomain::DeviceLocal);
                    if (!buf_or) return buf_or.status();
                    if (!(st = lw.attn_dev->copy_to_device(**buf_or, 0, tq->data, tq->nbytes))) return st;
                    if (!(st = lw.attn_dev->copy_to_device(**buf_or, tq->nbytes, tk->data, tk->nbytes))) return st;
                    if (!(st = lw.attn_dev->copy_to_device(**buf_or, tq->nbytes + tk->nbytes, tv->data, tv->nbytes))) return st;
                    lw.gdn_in_qkv.buf = std::move(*buf_or);
                    lw.gdn_in_qkv.dtype = tq->dtype;
                    if (lw.attn_dev->info().kind != DeviceKind::Cpu) {
                        advise_dontneed(tq->data, tq->nbytes);
                        advise_dontneed(tk->data, tk->nbytes);
                        advise_dontneed(tv->data, tv->nbytes);
                    }
                    if (tz) {
                        if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_gate.weight"}, lw.gdn_in_z))) return st;
                    }
                } else {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "linear_attn.q_proj.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_k.weight", h_pre + "linear_attn.k_proj.weight", h_pre + "self_attn.k_proj.weight"}, lw.wk))) return st;
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_v.weight", h_pre + "linear_attn.v_proj.weight", h_pre + "self_attn.v_proj.weight"}, lw.wv))) return st;
                    if (tz) {
                        if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight", h_pre + "self_attn.in_proj_z.weight"}, lw.gdn_in_z))) return st;
                    }
                }
            }
            if (archive.find_tensor(g_pre + "ssm_beta_alpha.weight")) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_beta_alpha.weight"}, lw.gdn_in_ba))) return st;
            } else {
                if (const WeightTensor* fa_wt = find_any(archive, {h_pre + "linear_attn.f_a_proj.weight", h_pre + "self_attn.f_a_proj.weight", g_pre + "ssm_f_a.weight"})) {
                    lw.gdn_is_kda = true;
                    lw.gdn_f_rank = (!fa_wt->shape.empty()) ? static_cast<uint32_t>(fa_wt->shape[0]) : 0u;
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.f_a_proj.weight", h_pre + "self_attn.f_a_proj.weight", g_pre + "ssm_f_a.weight"}, lw.gdn_f_a))) return st;
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.f_b_proj.weight", h_pre + "self_attn.f_b_proj.weight", g_pre + "ssm_f_b.weight"}, lw.gdn_f_b))) return st;
                } else if (find_any(archive, {g_pre + "ssm_alpha.weight", h_pre + "linear_attn.in_proj_a.weight", h_pre + "self_attn.in_proj_a.weight"})) {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_alpha.weight", h_pre + "linear_attn.in_proj_a.weight", h_pre + "self_attn.in_proj_a.weight"}, lw.gdn_in_a))) return st;
                }
                if (const WeightTensor* ga_wt = find_any(archive, {h_pre + "linear_attn.g_a_proj.weight", h_pre + "self_attn.g_a_proj.weight", g_pre + "ssm_g_a.weight"})) {
                    lw.gdn_g_rank = (!ga_wt->shape.empty()) ? static_cast<uint32_t>(ga_wt->shape[0]) : 0u;
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.g_a_proj.weight", h_pre + "self_attn.g_a_proj.weight", g_pre + "ssm_g_a.weight"}, lw.gdn_g_a))) return st;
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {h_pre + "linear_attn.g_b_proj.weight", h_pre + "self_attn.g_b_proj.weight", g_pre + "ssm_g_b.weight"}, lw.gdn_g_b))) return st;
                }
                if (find_any(archive, {g_pre + "ssm_beta.weight", h_pre + "linear_attn.in_proj_b.weight", h_pre + "linear_attn.b_proj.weight", h_pre + "self_attn.b_proj.weight"})) {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_beta.weight", h_pre + "linear_attn.in_proj_b.weight", h_pre + "linear_attn.b_proj.weight", h_pre + "self_attn.b_proj.weight"}, lw.gdn_in_b))) return st;
                }
            }
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev,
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
                if (v.empty()) return Status::ok();
                auto b = lw.attn_dev->allocate(v.size() * sizeof(float), MemDomain::DeviceLocal);
                if (!b) return b.status();
                Status r = lw.attn_dev->copy_to_device(**b, 0, v.data(), v.size() * sizeof(float));
                if (!r) return r;
                dst = std::move(*b);
                return Status::ok();
            };
            if (!(st = upload_f32_vec(lw.gdn_conv_w, lw.gdn_conv_w_dev))) return st;
            if (!(st = upload_f32_vec(lw.gdn_a_log, lw.gdn_a_log_dev))) return st;
            if (!(st = upload_f32_vec(lw.gdn_dt_bias, lw.gdn_dt_bias_dev))) return st;
            if (!(st = upload_f32_vec(lw.gdn_norm_w, lw.gdn_norm_w_dev))) return st;
            if (!(st = upload_f32_vec(lw.gdn_state.conv_state, lw.gdn_conv_state_dev))) return st;
            if (!(st = upload_f32_vec(lw.gdn_state.ssm_state, lw.gdn_ssm_state_dev))) return st;
        } else if (cfg.is_mla() &&
            (!cfg.layer_has_kv(l) || find_any(archive, {g_pre + "attn_kv_a_mqa.weight", h_pre + "self_attn.kv_a_proj_with_mqa.weight"}))) {
            if (cfg.q_lora_rank > 0 &&
                find_any(archive, {g_pre + "attn_q_a.weight", h_pre + "self_attn.q_a_proj.weight"})) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q_a.weight", h_pre + "self_attn.q_a_proj.weight"}, lw.wq_a))) return st;
                if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q_a_norm.weight", h_pre + "self_attn.q_a_layernorm.weight"}, true, lw.q_a_norm))) return st;
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q_b.weight", h_pre + "self_attn.q_b_proj.weight"}, lw.wq_b))) return st;
            } else {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
            }
            lw.has_own_kv = cfg.layer_has_kv(l);
            if (lw.has_own_kv) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_kv_a_mqa.weight", h_pre + "self_attn.kv_a_proj_with_mqa.weight"}, lw.wkv_a))) return st;
                if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_kv_a_norm.weight", h_pre + "self_attn.kv_a_layernorm.weight"}, true, lw.kv_a_norm))) return st;
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_kv_b.weight", h_pre + "self_attn.kv_b_proj.weight"}, lw.wkv_b))) return st;
            }
            if (find_any(archive, {g_pre + "attn_gate.weight", h_pre + "self_attn.o_gate.weight", h_pre + "self_attn.gate_proj.weight"})) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev,
                                       {g_pre + "attn_gate.weight", h_pre + "self_attn.o_gate.weight", h_pre + "self_attn.gate_proj.weight"}, lw.attn_gate))) return st;
            }
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"}, lw.wo))) return st;
            if (cfg.indexer_head_count > 0u && cfg.indexer_head_dim > 0u && cfg.indexer_top_k > 0u &&
                find_any(archive, {h_pre + "self_attn.indexer.wq_b.weight", g_pre + "attn_idx_q_b.weight"}) &&
                find_any(archive, {h_pre + "self_attn.indexer.wk.weight", g_pre + "attn_idx_k.weight"}) &&
                find_any(archive, {h_pre + "self_attn.indexer.weights_proj.weight", g_pre + "attn_idx_weights_proj.weight"})) {
                if (!(st = load_linear(*lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.wq_b.weight", g_pre + "attn_idx_q_b.weight"}, lw.dsa_idx.wq_b))) return st;
                if (!(st = load_linear(*lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.wk.weight", g_pre + "attn_idx_k.weight"}, lw.dsa_idx.wk))) return st;
                if (!(st = load_linear(*lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.weights_proj.weight", g_pre + "attn_idx_weights_proj.weight"}, lw.dsa_idx.weights_proj))) return st;
                load_host_f32({h_pre + "self_attn.indexer.k_norm.weight", g_pre + "attn_idx_k_norm.weight"}, lw.dsa_idx.k_norm_w);
                load_host_f32({h_pre + "self_attn.indexer.k_norm.bias", g_pre + "attn_idx_k_norm.bias"}, lw.dsa_idx.k_norm_b);
                lw.dsa_idx.k_cache.assign(static_cast<std::size_t>(max_seq_len) * cfg.indexer_head_dim, 0.0f);
                lw.dsa_idx.active = true;
            }
        } else {
            lw.layer_head_dim = cfg.layer_hd(l);
            if (const WeightTensor* wq_wt = find_any(archive, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"})) {
                const uint64_t q_dim = static_cast<uint64_t>(cfg.num_heads) * lw.layer_head_dim;
                if (!wq_wt->shape.empty() && static_cast<uint64_t>(wq_wt->shape[0]) == 2u * q_dim) {
                    lw.attn_has_output_gate = true;
                }
            }
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
            if (find_any(archive, {h_pre + "self_attn.gate_proj.weight"})) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {h_pre + "self_attn.gate_proj.weight"}, lw.attn_gate))) return st;
            }
            lw.has_own_kv = cfg.layer_has_kv(l);
            if (lw.has_own_kv) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_k.weight", h_pre + "self_attn.k_proj.weight"}, lw.wk))) return st;
                const WeightTensor* wv_wt = find_any(archive, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"});
                if (wv_wt) {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"}, lw.wv))) return st;
                } else if (cfg.attn_k_eq_v) {
                    lw.attn_k_eq_v = true;
                } else {
                    return Status::not_found("Missing attn_v weight for layer " + std::to_string(l));
                }
            }
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"}, lw.wo))) return st;
            if (cfg.layer_has_msa(l) &&
                find_any(archive, {h_pre + "self_attn.indexer.q_proj.weight", g_pre + "attn_idx_q.weight"}) &&
                find_any(archive, {h_pre + "self_attn.indexer.k_proj.weight", g_pre + "attn_idx_k.weight"})) {
                if (!(st = load_linear(*lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.q_proj.weight", g_pre + "attn_idx_q.weight"}, lw.msa_idx.q_proj))) return st;
                if (!(st = load_linear(*lw.attn_dev, nullptr, {h_pre + "self_attn.indexer.k_proj.weight", g_pre + "attn_idx_k.weight"}, lw.msa_idx.k_proj))) return st;
                const uint32_t inh = (cfg.indexer_head_count > 0u) ? cfg.indexer_head_count : cfg.num_kv_heads;
                const uint32_t ihd = (cfg.indexer_head_dim > 0u) ? cfg.indexer_head_dim : lw.layer_head_dim;
                lw.msa_idx.k_cache.assign(static_cast<std::size_t>(max_seq_len) * inh * ihd, 0.0f);
                lw.msa_idx.active = true;
            }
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
                auto qb = lw.attn_dev->allocate(qv.size() * sizeof(float), MemDomain::DeviceLocal);
                if (!qb) return qb.status();
                auto kb = lw.attn_dev->allocate(kv.size() * sizeof(float), MemDomain::DeviceLocal);
                if (!kb) return kb.status();
                if (!(st = lw.attn_dev->copy_to_device(**qb, 0, qv.data(), qv.size() * sizeof(float)))) return st;
                if (!(st = lw.attn_dev->copy_to_device(**kb, 0, kv.data(), kv.size() * sizeof(float)))) return st;
                pair = {std::move(*qb), std::move(*kb)};
            }
            if (!lw.q_norm.buf) { lw.q_norm.device = lw.attn_dev; lw.q_norm.buf = pair.first;  lw.q_norm.dtype = DType::F32; }
            if (!lw.k_norm.buf) { lw.k_norm.device = lw.attn_dev; lw.k_norm.buf = pair.second; lw.k_norm.dtype = DType::F32; }
        }

        if (!lw.has_ffn) {
            continue;
        }

        // Pre-FFN norm OR Hyper-Connection (Qwen4-Exp dynamic OR NemoChonk static)
        if (cfg.is_hc() && cfg.hc_static) {
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_norm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_read.weight"}, true, lw.shc_ffn.read))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_write.weight"}, true, lw.shc_ffn.write))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_mix.weight"}, true, lw.shc_ffn.mix))) return st;
        } else if (cfg.is_hc()) {
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_norm.weight"}, true, lw.hc_ffn.norm))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_up.weight"}, false, lw.hc_ffn.up))) return st;
            if (archive.find_tensor(g_pre + "hc_ffn_down_inject.weight")) {
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_down_inject.weight"}, false, lw.hc_ffn.down_inject))) return st;
            } else {
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_down.weight"}, false, lw.hc_ffn.down))) return st;
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_inject.weight"}, false, lw.hc_ffn.inject))) return st;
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
            if (!(st = load_req(*lw.ffn_dev, {h_pre + "pre_feedforward_layernorm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm.weight"}, true, lw.post_ffn_norm))) return st;
        } else {
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "post_attention_norm.weight", g_pre + "attn_post_norm.weight"}, true, lw.post_attn_norm))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "post_ffw_norm.weight", g_pre + "ffn_post_norm.weight"}, true, lw.post_ffn_norm))) return st;
            if (cfg.use_layernorm) {
                load_host_f32({g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"}, lw.ffn_norm_w);
                load_host_f32({g_pre + "ffn_norm.bias", h_pre + "post_attention_layernorm.bias"}, lw.ffn_norm_b);
            }
        }

        if (!lw.is_moe_layer) {
            if (find_any(archive, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"})) {
                if (!(st = load_linear(*lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"}, lw.ffn_gate))) return st;
            }
            if (!(st = load_linear(*lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_up.weight", h_pre + "mlp.up_proj.weight"}, lw.ffn_up))) return st;
            if (!(st = load_linear(*lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_down.weight", h_pre + "mlp.down_proj.weight"}, lw.ffn_down))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_gate.bias", h_pre + "mlp.gate_proj.bias"}, true, lw.b_ffn_gate))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_up.bias", h_pre + "mlp.up_proj.bias"}, true, lw.b_ffn_up))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_down.bias", h_pre + "mlp.down_proj.bias"}, true, lw.b_ffn_down))) return st;
            {
                std::vector<float> ls_v;
                load_host_f32({h_pre + "layer_scalar", h_pre + "layer_scalar.weight", g_pre + "layer_scalar", g_pre + "layer_output_scale.weight"}, ls_v);
                if (!ls_v.empty()) lw.layer_scalar = ls_v[0];
            }
            if (model->g4_ple_active_ || cfg.gemma4_ple_dim > 0u) {
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "inp_gate.weight", h_pre + "per_layer_input_gate.weight"}, false, lw.g4_ple_inp_gate))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "proj.weight", h_pre + "per_layer_projection.weight"}, false, lw.g4_ple_proj))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "post_norm.weight", h_pre + "post_per_layer_input_norm.weight"}, true, lw.g4_ple_post_norm))) return st;
            }
        } else {
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm_1.weight", g_pre + "post_ffw_norm_1.weight"}, true, lw.post_ffn_norm_1))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "pre_feedforward_layernorm_2.weight", g_pre + "pre_ffw_norm_2.weight", g_pre + "ffn_norm_2.weight"}, true, lw.pre_ffn_norm_2))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm_2.weight", g_pre + "post_ffw_norm_2.weight"}, true, lw.post_ffn_norm_2))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_gate_inp.weight", h_pre + "mlp.gate.weight",
                                              h_pre + "router.proj.weight", h_pre + "mlp.router.proj.weight"}, false, lw.moe_router))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_gate_inp.bias", h_pre + "mlp.gate.bias"}, true, lw.moe_router_bias))) return st;
            if (cfg.gemma4_router) {
                std::vector<float> rscale_h;
                load_host_f32({h_pre + "router.scale", h_pre + "router.scale.weight",
                               h_pre + "mlp.router.scale", g_pre + "ffn_gate_inp.scale", g_pre + "ffn_gate_inp_scale.weight"}, rscale_h);
                if (rscale_h.size() < cfg.hidden_size) rscale_h.assign(cfg.hidden_size, 1.0f);
                const float inv_sq_h = 1.0f / std::sqrt(static_cast<float>(cfg.hidden_size));
                for (float& v : rscale_h) v *= inv_sq_h;
                auto rsb = lw.ffn_dev->allocate(static_cast<std::size_t>(cfg.hidden_size) * sizeof(float), MemDomain::DeviceLocal);
                if (!rsb) return rsb.status();
                if (!(st = lw.ffn_dev->copy_to_device(**rsb, 0, rscale_h.data(),
                                                      static_cast<std::size_t>(cfg.hidden_size) * sizeof(float)))) return st;
                lw.moe_router_scale.buf = std::move(*rsb);
                lw.moe_router_scale.dtype = DType::F32;
            } else {
                if (!(st = load_opt(*lw.ffn_dev, {h_pre + "router.scale", h_pre + "router.scale.weight",
                                                  h_pre + "mlp.router.scale", g_pre + "ffn_gate_inp_scale.weight"}, true, lw.moe_router_scale))) return st;
            }
            load_host_f32({h_pre + "router.per_expert_scale", h_pre + "router.per_expert_scale.weight",
                           h_pre + "mlp.router.per_expert_scale", g_pre + "ffn_down_exps.scale", g_pre + "ffn_exp_scale.weight"}, lw.moe_per_expert_scale);
            if (!lw.moe_per_expert_scale.empty()) {
                auto pesb = lw.ffn_dev->allocate(lw.moe_per_expert_scale.size() * sizeof(float), MemDomain::DeviceLocal);
                if (!pesb) return pesb.status();
                if (!(st = lw.ffn_dev->copy_to_device(**pesb, 0, lw.moe_per_expert_scale.data(),
                                                      lw.moe_per_expert_scale.size() * sizeof(float)))) return st;
                lw.moe_per_expert_scale_dev.buf = std::move(*pesb);
                lw.moe_per_expert_scale_dev.dtype = DType::F32;
            }
            {
                std::vector<float> ls_v;
                load_host_f32({h_pre + "layer_scalar", h_pre + "layer_scalar.weight", g_pre + "layer_scalar", g_pre + "layer_output_scale.weight"}, ls_v);
                if (!ls_v.empty()) lw.layer_scalar = ls_v[0];
            }
            if (archive.find_tensor(g_pre + "exp_probs_b.bias")) {
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "exp_probs_b.bias"}, true, lw.moe_exp_probs_b))) return st;
                load_host_f32({g_pre + "exp_probs_b.bias"}, lw.moe_exp_probs_b_host);
            }
            if (archive.find_tensor(g_pre + "ffn_latent_down.weight")) {
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_latent_down.weight"}, false, lw.moe_latent_down, true))) return st;
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_latent_up.weight"}, false, lw.moe_latent_up, true))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_routed_norm.weight"}, true, lw.moe_routed_norm))) return st;
            }

            // Optional gated or non-gated shared expert (Qwen3-Next / Qwen4-Exp / NemoChonk / Gemma 4 parallel dense MLP)
            if (archive.find_tensor(g_pre + "ffn_up_shexp.weight")) {
                if (archive.find_tensor(g_pre + "ffn_gate_shexp.weight")) {
                    if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_gate_shexp.weight"}, false, lw.shexp_gate, true))) return st;
                }
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_up_shexp.weight"}, false, lw.shexp_up, true))) return st;
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_down_shexp.weight"}, false, lw.shexp_down, true))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_gate_inp_shexp.weight"}, false, lw.shexp_gate_inp))) return st;
            } else if (cfg.parallel_dense_and_moe &&
                       find_any(archive, {h_pre + "mlp.up_proj.weight", g_pre + "ffn_up.weight"})) {
                if (find_any(archive, {h_pre + "mlp.gate_proj.weight", g_pre + "ffn_gate.weight"})) {
                    if (!(st = load_req(*lw.ffn_dev, {h_pre + "mlp.gate_proj.weight", g_pre + "ffn_gate.weight"}, false, lw.shexp_gate, true))) return st;
                }
                if (!(st = load_req(*lw.ffn_dev, {h_pre + "mlp.up_proj.weight", g_pre + "ffn_up.weight"}, false, lw.shexp_up, true))) return st;
                if (!(st = load_req(*lw.ffn_dev, {h_pre + "mlp.down_proj.weight", g_pre + "ffn_down.weight"}, false, lw.shexp_down, true))) return st;
            }

            const WeightTensor* stacked_gate = archive.find_tensor(g_pre + "ffn_gate_exps.weight");
            const WeightTensor* stacked_up   = archive.find_tensor(g_pre + "ffn_up_exps.weight");
            const WeightTensor* stacked_down = archive.find_tensor(g_pre + "ffn_down_exps.weight");
            const WeightTensor* stacked_gu   = (!stacked_gate && !stacked_up) ? archive.find_tensor(g_pre + "ffn_gate_up_exps.weight") : nullptr;
            deferred_moe_layers.push_back(DeferredMoeLayer{l, stacked_gate, stacked_up, stacked_down, stacked_gu});
        }
    }

    // 3b. Pass 2: Universal 3-Regime MoE Placement (ALL models & dtypes, gated & non-gated!):
    //     Regime 1 (All-in-VRAM):      all MoE layers fit in VRAM -> 100% resident in VRAM (0 host I/O)
    //     Regime 2 (Full-RAM+VRAM):    exceeds VRAM, fits in RAM  -> 100% preloaded in RAM + hot VRAM cache (0 NVMe I/O)
    //     Regime 3 (VRAM->RAM->NVMe):  exceeds VRAM & RAM         -> immutable NVMe mmap + async RAM cache + hot VRAM cache
    uint32_t moe_gpu_layers = 0u;
    uint32_t moe_host_layers = 0u;
    uint64_t moe_gpu_bytes = 0u;
    uint64_t moe_host_bytes = 0u;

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

    // Retain archive.owned_buffers (e.g. Safetensors-packed MXFP4 experts) with zero-copy shared_ptr!
    auto retain_owned_ram_ptr = [&](const WeightTensor& wt) -> const uint8_t* {
        if (!wt.data || wt.nbytes == 0) return nullptr;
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
    };

    // Group deferred MoE layers by their target GPU device so multi-GPU (e.g. dual 7900 XTX)
    // allocates an independent GpuExpertCache on EVERY GPU using its full free VRAM!
    bool uniform_gpu_moe = !deferred_moe_layers.empty();
    Device* cache_dev = nullptr;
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
        const DType g_dt = dm.stacked_gate ? dm.stacked_gate->dtype : (dm.stacked_gate_up ? dm.stacked_gate_up->dtype : (dm.stacked_up ? dm.stacked_up->dtype : DType::F32));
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

    bool use_unified_gpu_cache = false;
    bool use_full_ram_regime = false;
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
                    const uint64_t ram_headroom = (avail_ram >= 8ULL * 1024ULL * 1024ULL * 1024ULL)
                                                      ? (4ULL * 1024ULL * 1024ULL * 1024ULL)
                                                      : (512ULL * 1024ULL * 1024ULL);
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
        const uint64_t ram_headroom = (avail_ram >= 8ULL * 1024ULL * 1024ULL * 1024ULL)
                                          ? (4ULL * 1024ULL * 1024ULL * 1024ULL)
                                          : (512ULL * 1024ULL * 1024ULL);
        if (!force_nvme_regime && all_moe_bytes > 0u && avail_ram >= all_moe_bytes + ram_headroom) {
            use_full_ram_regime = true;
        }
    }

    auto preload_tensor_to_ram = [&](const WeightTensor& wt) -> const uint8_t* {
        if (!wt.data || wt.nbytes == 0) return nullptr;
        auto buf = std::make_unique_for_overwrite<uint8_t[]>(wt.nbytes);
        constexpr std::size_t kChunk = 16ULL * 1024ULL * 1024ULL;
        const std::size_t n_chunks = (wt.nbytes + kChunk - 1u) / kChunk;
        if (n_chunks > 1u) {
            static ThreadPool preload_pool;
            preload_pool.parallel_for(n_chunks, [&](std::size_t b, std::size_t e) {
                const auto* src = static_cast<const uint8_t*>(wt.data);
                for (std::size_t c = b; c < e; ++c) {
                    const std::size_t off = c * kChunk;
                    const std::size_t len = std::min(kChunk, wt.nbytes - off);
                    std::memcpy(buf.get() + off, src + off, len);
                }
            });
        } else {
            std::memcpy(buf.get(), wt.data, wt.nbytes);
        }
        const uint8_t* p = buf.get();
        if (cache_dev && cache_dev->info().kind != DeviceKind::Cpu) {
            if (cache_dev->register_host_memory(buf.get(), wt.nbytes)) {
                model->pinned_ram_regs_.emplace_back(cache_dev, buf.get());
            } else {
                model->ram_full_pinned_ = false;
            }
        }
        model->ram_full_bufs_.push_back(std::move(buf));
        return p;
    };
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
            const auto* src = static_cast<const uint8_t*>(gu_wt.data);
            for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                std::memcpy(gb.get() + static_cast<std::size_t>(e) * half_eb, src + static_cast<std::size_t>(e) * 2u * half_eb, half_eb);
                std::memcpy(ub.get() + static_cast<std::size_t>(e) * half_eb, src + (static_cast<std::size_t>(e) * 2u + 1u) * half_eb, half_eb);
            }
            if (pin_reg && cache_dev && cache_dev->info().kind != DeviceKind::Cpu) {
                if (cache_dev->register_host_memory(gb.get(), total_half)) model->pinned_ram_regs_.emplace_back(cache_dev, gb.get());
                else model->ram_full_pinned_ = false;
                if (cache_dev->register_host_memory(ub.get(), total_half)) model->pinned_ram_regs_.emplace_back(cache_dev, ub.get());
                else model->ram_full_pinned_ = false;
            }
            out_g = gb.get();
            out_u = ub.get();
            model->ram_full_bufs_.push_back(std::move(gb));
            model->ram_full_bufs_.push_back(std::move(ub));
        };

        if (all_on_ffn_dev) {
            const uint64_t needed_bytes = (fused_gu_stacked ? dm.stacked_gate_up->nbytes : ((dm.stacked_gate ? dm.stacked_gate->nbytes : 0u) + dm.stacked_up->nbytes)) +
                                          dm.stacked_down->nbytes;
            const bool is_gpu = (lw.ffn_dev->info().kind != DeviceKind::Cpu);
            const uint64_t vram_reserve = 256ULL * 1024ULL * 1024ULL;
            const uint64_t free_vram = is_gpu ? lw.ffn_dev->query_free_mem_bytes() : 0u;
            const bool can_host_backed = ((dm.stacked_up || fused_gu_stacked) && dm.stacked_down);

            const bool dev_uses_cache = use_unified_gpu_cache;
            if (is_gpu && can_host_backed && (dev_uses_cache || free_vram < needed_bytes + vram_reserve)) {
                const uint8_t* p_gt = nullptr;
                const uint8_t* p_up = nullptr;
                const uint8_t* p_dn = nullptr;
                bool ram_res = false;
                if (use_full_ram_regime || fused_gu_stacked) {
                    auto retain_or_preload = [&](const WeightTensor& wt) -> const uint8_t* {
                        if (const uint8_t* owned = retain_owned_ram_ptr(wt)) {
                            if (cache_dev && cache_dev->info().kind != DeviceKind::Cpu) {
                                if (cache_dev->register_host_memory(const_cast<uint8_t*>(owned), wt.nbytes)) {
                                    model->pinned_ram_regs_.emplace_back(cache_dev, const_cast<uint8_t*>(owned));
                                } else {
                                    model->ram_full_pinned_ = false;
                                }
                            }
                            return owned;
                        }
                        return preload_tensor_to_ram(wt);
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
            bool split_moe_done = false;
            if (pack_nvfp4_split_moe) {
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
                    WeightBuf wb{}; wb.device = lw.ffn_dev; wb.buf = std::move(*bo); wb.dtype = DType::NVFP4_SPLIT;
                    return wb;
                };
                auto g_or = pack_split(*dm.stacked_gate, ff, exp_in_dim);
                auto u_or = g_or ? pack_split(*dm.stacked_up, ff, exp_in_dim) : StatusOr<WeightBuf>(g_or.status());
                auto d_or = u_or ? pack_split(*dm.stacked_down, exp_in_dim, ff) : StatusOr<WeightBuf>(u_or.status());
                if (g_or && u_or && d_or) {
                    lw.moe_gate_exps = std::move(*g_or);
                    lw.moe_up_exps   = std::move(*u_or);
                    lw.moe_down_exps = std::move(*d_or);
                    advise_dontneed(dm.stacked_gate->data, dm.stacked_gate->nbytes);
                    advise_dontneed(dm.stacked_up->data, dm.stacked_up->nbytes);
                    advise_dontneed(dm.stacked_down->data, dm.stacked_down->nbytes);
                    split_moe_done = true;
                }
            }
            if (!split_moe_done) {
            if (fused_gu_stacked) {
                const DType gu_dt = dm.stacked_gate_up->dtype;
                const std::size_t rb = dtype_nbytes(gu_dt, exp_in_dim);
                const std::size_t half_eb = static_cast<std::size_t>(ff) * rb;
                const std::size_t total_half = static_cast<std::size_t>(cfg.num_experts) * half_eb;
                std::vector<uint8_t> g_tmp(total_half), u_tmp(total_half);
                const auto* src = static_cast<const uint8_t*>(dm.stacked_gate_up->data);
                for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                    std::memcpy(g_tmp.data() + static_cast<std::size_t>(e) * half_eb, src + static_cast<std::size_t>(e) * 2u * half_eb, half_eb);
                    std::memcpy(u_tmp.data() + static_cast<std::size_t>(e) * half_eb, src + (static_cast<std::size_t>(e) * 2u + 1u) * half_eb, half_eb);
                }
                WeightTensor gwt{g_pre + "ffn_gate_exps.weight", gu_dt, {static_cast<int64_t>(cfg.num_experts), static_cast<int64_t>(ff), static_cast<int64_t>(exp_in_dim)}, g_tmp.data(), g_tmp.size(), dm.stacked_gate_up->tensor_scale};
                WeightTensor uwt{g_pre + "ffn_up_exps.weight",   gu_dt, {static_cast<int64_t>(cfg.num_experts), static_cast<int64_t>(ff), static_cast<int64_t>(exp_in_dim)}, u_tmp.data(), u_tmp.size(), dm.stacked_gate_up->tensor_scale};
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
                auto uu = upload_tensor(*lw.ffn_dev, *dm.stacked_up, false);   if (!uu) return uu.status();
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
                    if (find_any(archive, {g_pre + "ffn_gate." + es + ".weight", h_pre + "mlp.experts." + es + ".gate_proj.weight"})) {
                        if (!(st = load_exp({g_pre + "ffn_gate." + es + ".weight", h_pre + "mlp.experts." + es + ".gate_proj.weight"}, ew.gate))) return st;
                    }
                    if (!(st = load_exp({g_pre + "ffn_up." + es + ".weight", h_pre + "mlp.experts." + es + ".up_proj.weight"}, ew.up))) return st;
                    if (!(st = load_exp({g_pre + "ffn_down." + es + ".weight", h_pre + "mlp.experts." + es + ".down_proj.weight"}, ew.down))) return st;
                }
            }
        }
    }
    if (model->gpu_exp_cache_.active()) {
        auto& gc = model->gpu_exp_cache_;
        const double vram_gib = static_cast<double>(gc.capacity) * static_cast<double>(gc.gate_exp_bytes + gc.up_exp_bytes + gc.dn_exp_bytes) / (1024.0 * 1024.0 * 1024.0);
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

    if (cfg.attn_res_block_size > 0u) {
        arch_load_host_f32(archive, {"model.output_attn_res.proj.weight", "output_attn_res_query.weight", "output_attn_res_q.weight"}, model->output_attn_res_q_);
        arch_load_host_f32(archive, {"model.output_attn_res.norm.weight", "output_attn_res_norm.weight"}, model->output_attn_res_norm_);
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
                            if (stream_gpu->register_host_memory(lw.ffn_gate.buf->host_ptr(), lw.ffn_gate.buf->size_bytes())) {
                                model->pinned_ram_regs_.emplace_back(stream_gpu, lw.ffn_gate.buf->host_ptr());
                            } else { pin_ok = false; }
                            if (stream_gpu->register_host_memory(lw.ffn_up.buf->host_ptr(), lw.ffn_up.buf->size_bytes())) {
                                model->pinned_ram_regs_.emplace_back(stream_gpu, lw.ffn_up.buf->host_ptr());
                            } else { pin_ok = false; }
                            if (stream_gpu->register_host_memory(lw.ffn_down.buf->host_ptr(), lw.ffn_down.buf->size_bytes())) {
                                model->pinned_ram_regs_.emplace_back(stream_gpu, lw.ffn_down.buf->host_ptr());
                            } else { pin_ok = false; }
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

    return model;
}

TransformerModel::~TransformerModel() {
    // Stop GPU-driven CPU tail, peer graph launcher, Tier 1 GPU promo & Tier 2 RAM background workers FIRST while host_mmaps_ are still valid!
    tp_launch_stop_worker();
    cputail_stop_worker();
    gpu_exp_cache_.stop();
    ram_exp_cache_.stop();
    for (auto& [dev, ptr] : pinned_ram_regs_) {
        if (dev && ptr) dev->unregister_host_memory(ptr);
    }
    pinned_ram_regs_.clear();
    if (profile_moe_) {
        std::fprintf(stderr,
                     "[moe_profile] d2h=%.1fms gpu_launch=%.1fms cpu_moe=%.1fms combine=%.1fms "
                     "vram_promo=%.1fms ram_cache=%.1fms (vram_evict=%llu ram_used=%u/%u ram_evict=%llu)\n",
                     prof_d2h_ms_, prof_gpu_ms_, prof_cpu_ms_, prof_comb_ms_,
                     prof_vpromo_ms_, prof_rcache_ms_,
                     static_cast<unsigned long long>([&]{ uint64_t ev = gpu_exp_cache_.total_evictions; for (const auto& [_, gc] : gpu_exp_caches_) ev += gc.total_evictions; return ev; }()),
                     ram_exp_cache_.used, ram_exp_cache_.capacity,
                     static_cast<unsigned long long>(ram_exp_cache_.total_evictions));
    }
    invalidate_decode_graph();
}

void TransformerModel::invalidate_decode_graph() noexcept {
    if (decode_graph_dev_) {
        decode_graph_dev_->invalidate_decode_graph();
        decode_graph_dev_ = nullptr;
    } else if (plan_.embed_device && plan_.embed_device->supports_decode_graph()) {
        plan_.embed_device->invalidate_decode_graph();
    }
    if (tp_full_active_) {
        if (plan_.embed_device) plan_.embed_device->invalidate_decode_graph();
        if (tp_peer_dev_) tp_peer_dev_->invalidate_decode_graph();
        if (tp2_graph_state_ != DecodeGraphState::Disabled) {
            tp2_graph_state_ = DecodeGraphState::Cold;
        }
    }
    if (decode_graph_state_ != DecodeGraphState::Disabled) {
        decode_graph_state_ = DecodeGraphState::Cold;
    }
    qwen4_mtp_.verify_graph_state = 0;
    qwen4_mtp_.verify_graph_m = 0u;
    qwen4_mtp_.verify1_graph_state = 0;
    qwen4_mtp_.verify1_graph_m = 0u;
    qwen4_mtp_.suf_graph_state = 0;
    qwen4_mtp_.suf_graph_m = 0u;
    qwen4_mtp_.draft_graph_state = 0;
    qwen4_mtp_.kvref_graph_state[0] = 0;
    qwen4_mtp_.kvref_graph_state[1] = 0;
    qwen4_mtp_.rb_graph_state[0] = 0;
    qwen4_mtp_.rb_graph_state[1] = 0;
    qwen4_mtp_.rb_graph_state[2] = 0;
}

void TransformerModel::reset_recurrent_state() noexcept {
    if (!g4_ple_active_ && ple_table_.valid()) {
        ple_state_.reset();
        for (auto& lw : layers_) {
            if (lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
                (void)lw.attn_dev->fill_zero(lw.attn_dev->default_stream(),
                                             *lw.ple.conv_hist_dev, 0,
                                             ple_state_.conv_hist.size() * sizeof(float));
            }
        }
    }
    auto reset_layer_vec = [&](std::vector<LayerWeights>& vec) {
        for (auto& lw : vec) {
            if (ple_table_.valid() && lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
                (void)lw.attn_dev->fill_zero(lw.attn_dev->default_stream(),
                                             *lw.ple.conv_hist_dev, 0,
                                             ple_state_.conv_hist.size() * sizeof(float));
            }
            if (lw.is_gdn) {
                lw.gdn_state.reset();
                if (lw.attn_dev && lw.gdn_conv_state_dev) {
                    (void)lw.attn_dev->fill_zero(lw.attn_dev->default_stream(),
                                                 *lw.gdn_conv_state_dev, 0,
                                                 lw.gdn_state.conv_state.size() * sizeof(float));
                }
                if (lw.attn_dev && lw.gdn_ssm_state_dev) {
                    (void)lw.attn_dev->fill_zero(lw.attn_dev->default_stream(),
                                                 *lw.gdn_ssm_state_dev, 0,
                                                 lw.gdn_state.ssm_state.size() * sizeof(float));
                }
            }
        }
    };
    reset_layer_vec(layers_);
    reset_layer_vec(tp_peer_layers_);
    if (hy4_.active) {
        reset_hy4_flash_state();
    }
    if (inkling2_.active) {
        for (auto& as : inkling2_.app_states) {
            if (!as.dev) continue;
            Stream& strm = as.dev->default_stream();
            if (as.k_sconv_state)    (void)as.dev->fill_zero(strm, *as.k_sconv_state,    0, as.kv_elems * sizeof(float));
            if (as.v_sconv_state)    (void)as.dev->fill_zero(strm, *as.v_sconv_state,    0, as.kv_elems * sizeof(float));
            if (as.attn_sconv_state) (void)as.dev->fill_zero(strm, *as.attn_sconv_state, 0, as.h_elems * sizeof(float));
            if (as.mlp_sconv_state)  (void)as.dev->fill_zero(strm, *as.mlp_sconv_state,  0, as.h_elems * sizeof(float));
        }
    }
    // Exponential LFU aging across turns/requests so new prompt domains smoothly claim hot VRAM slots!
    if (gpu_exp_cache_.active()) {
        std::unique_lock<std::shared_mutex> wlock(gpu_exp_cache_.mu);
        for (auto& h : gpu_exp_cache_.hit_counts) h >>= 2u;
    }
}

bool TransformerModel::has_recurrent_state() const noexcept {
    if (inkling2_.active || hy4_.active) return true;
    if (!g4_ple_active_ && ple_table_.valid()) return true;
    for (const auto& lw : layers_) {
        if (lw.is_gdn) return true;
    }
    return false;
}

StatusOr<RecurrentStateSnapshot> TransformerModel::snapshot_recurrent_state() const {
    RecurrentStateSnapshot snap;
    if (!g4_ple_active_ && ple_table_.valid()) {
        snap.has_ple = true;
        snap.ple_state = ple_state_;
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            const auto& lw = layers_[l];
            if (lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
                std::vector<float> buf(ple_state_.conv_hist.size());
                Status st = lw.attn_dev->copy_from_device(buf.data(), *lw.ple.conv_hist_dev, 0,
                                                          buf.size() * sizeof(float));
                if (!st) return st;
                snap.ple_conv_hists.emplace_back(l, std::move(buf));
            }
        }
    }
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (!lw.is_gdn) continue;
        RecurrentStateSnapshot::GdnLayerSnap gs;
        gs.layer_idx = l;
        if (lw.attn_dev && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev) {
            gs.conv_state.resize(lw.gdn_state.conv_state.size());
            gs.ssm_state.resize(lw.gdn_state.ssm_state.size());
            if (!gs.conv_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.conv_state.data(), *lw.gdn_conv_state_dev,
                                                          0, gs.conv_state.size() * sizeof(float));
                if (!st) return st;
            }
            if (!gs.ssm_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.ssm_state.data(), *lw.gdn_ssm_state_dev,
                                                          0, gs.ssm_state.size() * sizeof(float));
                if (!st) return st;
            }
        } else {
            gs.conv_state = lw.gdn_state.conv_state;
            gs.ssm_state = lw.gdn_state.ssm_state;
        }
        snap.gdn_layers.push_back(std::move(gs));
    }
    for (uint32_t l = 0; l < tp_peer_layers_.size(); ++l) {
        const auto& lw = tp_peer_layers_[l];
        if (ple_table_.valid() && lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
            std::vector<float> buf(ple_state_.conv_hist.size());
            Status st = lw.attn_dev->copy_from_device(buf.data(), *lw.ple.conv_hist_dev, 0, buf.size() * sizeof(float));
            if (!st) return st;
            snap.tp_peer_ple_conv_hists.emplace_back(l, std::move(buf));
        }
        if (!lw.is_gdn) continue;
        RecurrentStateSnapshot::GdnLayerSnap gs;
        gs.layer_idx = l;
        if (lw.attn_dev && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev) {
            gs.conv_state.resize(lw.gdn_state.conv_state.size());
            gs.ssm_state.resize(lw.gdn_state.ssm_state.size());
            if (!gs.conv_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.conv_state.data(), *lw.gdn_conv_state_dev, 0, gs.conv_state.size() * sizeof(float));
                if (!st) return st;
            }
            if (!gs.ssm_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.ssm_state.data(), *lw.gdn_ssm_state_dev, 0, gs.ssm_state.size() * sizeof(float));
                if (!st) return st;
            }
        }
        snap.tp_peer_gdn_layers.push_back(std::move(gs));
    }
    return snap;
}

Status TransformerModel::restore_recurrent_state(const RecurrentStateSnapshot& snap) {
    if (snap.empty()) {
        reset_recurrent_state();
        return Status::ok();
    }
    if (snap.has_ple && ple_table_.valid()) {
        ple_state_ = snap.ple_state;
        for (const auto& [l, buf] : snap.ple_conv_hists) {
            if (l < layers_.size() && layers_[l].ple.active && layers_[l].attn_dev &&
                layers_[l].ple.conv_hist_dev && !buf.empty()) {
                Status st = layers_[l].attn_dev->copy_to_device(*layers_[l].ple.conv_hist_dev, 0,
                                                                buf.data(), buf.size() * sizeof(float));
                if (!st) return st;
            }
        }
    }
    for (const auto& gs : snap.gdn_layers) {
        if (gs.layer_idx >= layers_.size()) continue;
        auto& lw = layers_[gs.layer_idx];
        if (!lw.is_gdn) continue;
        lw.gdn_state.conv_state = gs.conv_state;
        lw.gdn_state.ssm_state = gs.ssm_state;
        if (lw.attn_dev && lw.gdn_conv_state_dev && !gs.conv_state.empty()) {
            Status st = lw.attn_dev->copy_to_device(*lw.gdn_conv_state_dev, 0,
                                                    gs.conv_state.data(), gs.conv_state.size() * sizeof(float));
            if (!st) return st;
        }
        if (lw.attn_dev && lw.gdn_ssm_state_dev && !gs.ssm_state.empty()) {
            Status st = lw.attn_dev->copy_to_device(*lw.gdn_ssm_state_dev, 0,
                                                    gs.ssm_state.data(), gs.ssm_state.size() * sizeof(float));
            if (!st) return st;
        }
    }
    for (const auto& [l, buf] : snap.tp_peer_ple_conv_hists) {
        if (l < tp_peer_layers_.size() && tp_peer_layers_[l].ple.active && tp_peer_layers_[l].attn_dev &&
            tp_peer_layers_[l].ple.conv_hist_dev && !buf.empty()) {
            Status st = tp_peer_layers_[l].attn_dev->copy_to_device(*tp_peer_layers_[l].ple.conv_hist_dev, 0,
                                                                    buf.data(), buf.size() * sizeof(float));
            if (!st) return st;
        }
    }
    for (const auto& gs : snap.tp_peer_gdn_layers) {
        if (gs.layer_idx >= tp_peer_layers_.size()) continue;
        auto& lw = tp_peer_layers_[gs.layer_idx];
        if (!lw.is_gdn) continue;
        lw.gdn_state.conv_state = gs.conv_state;
        lw.gdn_state.ssm_state = gs.ssm_state;
        if (lw.attn_dev && lw.gdn_conv_state_dev && !gs.conv_state.empty()) {
            Status st = lw.attn_dev->copy_to_device(*lw.gdn_conv_state_dev, 0,
                                                    gs.conv_state.data(), gs.conv_state.size() * sizeof(float));
            if (!st) return st;
        }
        if (lw.attn_dev && lw.gdn_ssm_state_dev && !gs.ssm_state.empty()) {
            Status st = lw.attn_dev->copy_to_device(*lw.gdn_ssm_state_dev, 0,
                                                    gs.ssm_state.data(), gs.ssm_state.size() * sizeof(float));
            if (!st) return st;
        }
    }
    return Status::ok();
}

Status TransformerModel::run_gated_act(Device& dev, Stream& s, const Buffer& gate, const Buffer& up,
                                       Buffer& out, std::size_t count) const {
    if (count == 0u) return Status::ok();
    const auto act = cfg_.effective_ffn_act();
    if (act == ModelConfig::FfnActKind::SiTU) {
        Status st = dev.op_inkling2_situ_mul(s, gate, up, out, count, cfg_.situ_beta1, cfg_.situ_beta2);
        if (st.is_ok()) return st;
        if (st.code() != StatusCode::Unimplemented) return st;
        std::vector<float> gh(count), uh(count), oh(count);
        if (!(st = dev.copy_from_device(gh.data(), gate, 0, count * sizeof(float)))) return st;
        if (!(st = dev.copy_from_device(uh.data(), up, 0, count * sizeof(float)))) return st;
        const float b1 = cfg_.situ_beta1, b2 = cfg_.situ_beta2;
        for (std::size_t i = 0; i < count; ++i) {
            const float gc = (b1 > 0.0f) ? (b1 * std::tanh(gh[i] / b1)) : gh[i];
            const float uc = (b2 > 0.0f) ? (b2 * std::tanh(uh[i] / b2)) : uh[i];
            oh[i] = gc * arch_sigmoid_f32(gh[i]) * uc;
        }
        return dev.copy_to_device(out, 0, oh.data(), count * sizeof(float));
    }
    if (act == ModelConfig::FfnActKind::SwiGLUOAI) {
        if (dev.info().kind == DeviceKind::Cpu && gate.host_ptr() && up.host_ptr() && out.host_ptr()) {
            arch_swigluoai_mul_f32(static_cast<const float*>(gate.host_ptr()),
                                   static_cast<const float*>(up.host_ptr()),
                                   static_cast<float*>(out.host_ptr()),
                                   count, cfg_.swiglu_alpha, cfg_.swiglu_oai_limit);
            return Status::ok();
        }
        std::vector<float> gh(count), uh(count), oh(count);
        Status st;
        if (!(st = dev.copy_from_device(gh.data(), gate, 0, count * sizeof(float)))) return st;
        if (!(st = dev.copy_from_device(uh.data(), up, 0, count * sizeof(float)))) return st;
        arch_swigluoai_mul_f32(gh.data(), uh.data(), oh.data(), count, cfg_.swiglu_alpha, cfg_.swiglu_oai_limit);
        return dev.copy_to_device(out, 0, oh.data(), count * sizeof(float));
    }
    if (act == ModelConfig::FfnActKind::GeGLU && cfg_.ffn_gelu_exact) {
        if (dev.info().kind == DeviceKind::Cpu && gate.host_ptr() && up.host_ptr() && out.host_ptr()) {
            const auto* gp = static_cast<const float*>(gate.host_ptr());
            const auto* up_p = static_cast<const float*>(up.host_ptr());
            auto* op = static_cast<float*>(out.host_ptr());
            for (std::size_t i = 0; i < count; ++i) op[i] = arch_gelu_f32(gp[i], true) * up_p[i];
            return Status::ok();
        }
        std::vector<float> gh(count), uh(count), oh(count);
        Status st;
        if (!(st = dev.copy_from_device(gh.data(), gate, 0, count * sizeof(float)))) return st;
        if (!(st = dev.copy_from_device(uh.data(), up, 0, count * sizeof(float)))) return st;
        for (std::size_t i = 0; i < count; ++i) oh[i] = arch_gelu_f32(gh[i], true) * uh[i];
        return dev.copy_to_device(out, 0, oh.data(), count * sizeof(float));
    }
    return dev.op_silu_mul(s, gate, up, out, {.count = static_cast<uint32_t>(count), .gelu = (act == ModelConfig::FfnActKind::GeGLU)});
}

Status TransformerModel::run_layernorm_buf(Device& dev, const Buffer& in,
                                           const std::vector<float>& w, const std::vector<float>& b,
                                           Buffer& out, uint32_t rows, uint32_t cols, float eps) const {
    const std::size_t bytes = static_cast<std::size_t>(rows) * cols * sizeof(float);
    const float* wp = w.empty() ? nullptr : w.data();
    const float* bp = b.empty() ? nullptr : b.data();
    if (dev.info().kind == DeviceKind::Cpu && in.host_ptr() && out.host_ptr()) {
        arch_layernorm_f32_rows(static_cast<const float*>(in.host_ptr()), wp, bp,
                                static_cast<float*>(out.host_ptr()), rows, cols, eps);
        return Status::ok();
    }
    std::vector<float> xh(static_cast<std::size_t>(rows) * cols);
    Status st = dev.copy_from_device(xh.data(), in, 0, bytes);
    if (!st) return st;
    arch_layernorm_f32_rows(xh.data(), wp, bp, xh.data(), rows, cols, eps);
    return dev.copy_to_device(out, 0, xh.data(), bytes);
}

void TransformerModel::reset_kv() noexcept {
    invalidate_decode_graph();
    kv_cache_.reset();
    reset_recurrent_state();
    for (auto& lw : layers_) {
        if (!lw.dsa_idx.k_cache.empty()) std::fill(lw.dsa_idx.k_cache.begin(), lw.dsa_idx.k_cache.end(), 0.0f);
        if (!lw.msa_idx.k_cache.empty()) std::fill(lw.msa_idx.k_cache.begin(), lw.msa_idx.k_cache.end(), 0.0f);
    }
    for (auto& kc : dsa_app_k_caches_) {
        if (!kc.empty()) std::fill(kc.begin(), kc.end(), 0.0f);
    }
    mtp_.kv_len = 0u;
    cached_prefix_tokens_.clear();
    // Gently age Tier-1 VRAM expert heat counts across turns so warm experts stay resident while
    // new topics in multi-turn --serve sessions smoothly promote instead of being locked out!
    if (gpu_exp_cache_.active()) {
        std::unique_lock<std::shared_mutex> wlock(gpu_exp_cache_.mu);
        for (uint32_t& h : gpu_exp_cache_.hit_counts) h >>= 1u;
    }
    const uint64_t shared_w = stats_.npu_dmabuf_shared_weights;
    stats_ = {};
    stats_.npu_dmabuf_shared_weights = shared_w;
}

StatusOr<PagedKVCache> TransformerModel::allocate_kv_cache(uint32_t max_seq_len) const {
    const uint32_t cap = (max_seq_len > 0) ? max_seq_len : kv_cache_.max_seq_len();
    PagedKVCache kv;
    Status st = kv.init(cfg_, plan_, cap, kv_cache_.kv_dtype());
    if (!st) return st;
    return kv;
}

void TransformerModel::swap_kv_cache(PagedKVCache& other) noexcept {
    invalidate_decode_graph();
    std::swap(kv_cache_, other);
    cached_prefix_tokens_.clear();
}

void TransformerModel::attach_lora(const std::string& name, std::shared_ptr<LoraAdapter> adapter) {
    invalidate_decode_graph();
    loras_[name] = std::move(adapter);
}

void TransformerModel::attach_control_vector(std::shared_ptr<ControlVector> cvec) {
    invalidate_decode_graph();
    if (cvec) cvecs_.push_back(std::move(cvec));
}

Status TransformerModel::merge_lora(const LoraAdapter& adapter) {
    invalidate_decode_graph();
    if (!merged_lora_backups_.empty()) {
        Status st = unmerge_lora();
        if (!st) return st;
    }

    const uint32_t H = cfg_.hidden_size;
    const uint32_t FF = cfg_.intermediate_size;

    auto merge_one = [&](WeightBuf& wb, uint32_t N, uint32_t K) -> Status {
        if (!wb.buf || !wb.device || wb.lora_target.empty()) return Status::ok();
        const LoraAdapter::HostPair* hp = adapter.find_host_pair(wb.lora_target);
        if (!hp) return Status::ok();
        if (hp->out_dim != N || hp->in_dim != K) {
            return Status::invalid_argument("LoRA merge shape mismatch for " + wb.lora_target);
        }

        // Download & dequantize base weight W[N, K] into F32 (folding tensor_scale into W)
        const std::size_t row_bytes = dtype_nbytes(wb.dtype, K);
        std::vector<uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
        Status st = wb.device->copy_from_device(raw.data(), *wb.buf, 0, raw.size());
        if (!st) return st;

        std::vector<float> w_f32(static_cast<std::size_t>(N) * K);
        for (uint32_t r = 0; r < N; ++r) {
            dequantize_row(wb.dtype, raw.data() + static_cast<std::size_t>(r) * row_bytes,
                           w_f32.data() + static_cast<std::size_t>(r) * K, K);
        }
        if (wb.tensor_scale != 1.0f) {
            for (float& v : w_f32) v *= wb.tensor_scale;
        }

        // Fold W'[n, k] += scale * sum_{r=0..rank-1} B[n, r] * A[r, k]
        const uint32_t R = hp->rank;
        const float sc = hp->scale;
        for (uint32_t n = 0; n < N; ++n) {
            float* wrow = w_f32.data() + static_cast<std::size_t>(n) * K;
            const float* brow = hp->b_f32.data() + static_cast<std::size_t>(n) * R;
            for (uint32_t r = 0; r < R; ++r) {
                const float br = sc * brow[r];
                const float* arow = hp->a_f32.data() + static_cast<std::size_t>(r) * K;
                for (uint32_t k = 0; k < K; ++k) {
                    wrow[k] += br * arow[k];
                }
            }
        }

        auto merged_buf = wb.device->allocate(w_f32.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!merged_buf) return merged_buf.status();
        st = wb.device->copy_to_device(**merged_buf, 0, w_f32.data(), (*merged_buf)->size_bytes());
        if (!st) return st;

        merged_lora_backups_.push_back(MergedWeightBackup{
            .target = &wb,
            .orig_buf = std::move(wb.buf),
            .orig_dtype = wb.dtype,
            .orig_tensor_scale = wb.tensor_scale,
        });
        wb.buf = std::move(*merged_buf);
        wb.dtype = DType::F32;
        wb.tensor_scale = 1.0f;
        return Status::ok();
    };

    for (uint32_t l = 0; l < layers_.size(); ++l) {
        auto& lw = layers_[l];
        const uint32_t lhd = (l < cfg_.layer_head_dim.size() && cfg_.layer_head_dim[l] > 0u) ? cfg_.layer_head_dim[l] : cfg_.head_dim;
        const uint32_t Q_dim = cfg_.num_heads * lhd;
        const uint32_t KV_dim = cfg_.layer_num_kv_heads(l) * lhd;
        Status st;
        if (!(st = merge_one(lw.wq, Q_dim, H))) return st;
        if (!(st = merge_one(lw.wk, KV_dim, H))) return st;
        if (!(st = merge_one(lw.wv, KV_dim, H))) return st;
        if (!(st = merge_one(lw.wo, H, Q_dim))) return st;
        if (lw.ffn_gate.buf || lw.ffn_up.buf || lw.ffn_down.buf) {
            if (!(st = merge_one(lw.ffn_gate, FF, H))) return st;
            if (!(st = merge_one(lw.ffn_up, FF, H))) return st;
            if (!(st = merge_one(lw.ffn_down, H, FF))) return st;
        }
    }

    active_lora_.reset();
    SI_LOG_INFO("Permanently merged LoRA '%s' into %zu weight tensors (0 runtime overhead)",
                adapter.name().c_str(), merged_lora_backups_.size());
    return Status::ok();
}

Status TransformerModel::unmerge_lora() {
    for (auto& bk : merged_lora_backups_) {
        if (bk.target) {
            bk.target->buf = std::move(bk.orig_buf);
            bk.target->dtype = bk.orig_dtype;
            bk.target->tensor_scale = bk.orig_tensor_scale;
        }
    }
    merged_lora_backups_.clear();
    return Status::ok();
}

Status TransformerModel::set_active_lora(const std::string& name) {
    if (name.empty()) {
        active_lora_.reset();
        return Status::ok();
    }
    auto it = loras_.find(name);
    if (it == loras_.end()) {
        return Status::not_found("LoRA adapter not attached: " + name);
    }
    active_lora_ = it->second;
    return Status::ok();
}

void TransformerModel::truncate_kv(uint32_t new_len) noexcept {
    kv_cache_.truncate(new_len);
    if (new_len < cached_prefix_tokens_.size()) {
        cached_prefix_tokens_.resize(new_len);
    }
}

Status TransformerModel::swap_moe_experts(uint32_t layer, uint32_t promote_expert,
                                          uint32_t demote_expert) {
    if (layer >= layers_.size()) return Status::invalid_argument("layer out of range");
    auto& lw = layers_[layer];
    if (promote_expert >= lw.experts.size() || demote_expert >= lw.experts.size() ||
        promote_expert == demote_expert) {
        return Status::invalid_argument("invalid expert indices for swap");
    }
    auto& ep = lw.experts[promote_expert];
    auto& ed = lw.experts[demote_expert];
    Device* fast_dev = ed.device;
    Device* slow_dev = ep.device;
    if (!fast_dev || !slow_dev || fast_dev == slow_dev) return Status::ok();

    auto move_weight = [&](WeightBuf& wb, Device& dst_dev) -> Status {
        if (!wb.buf || wb.device == &dst_dev) return Status::ok();
        auto nb_or = dst_dev.allocate(wb.buf->size_bytes(), MemDomain::DeviceLocal);
        if (!nb_or) return nb_or.status();
        Status st = transfer_buffer(*wb.device, *wb.buf, 0, dst_dev, **nb_or, 0, wb.buf->size_bytes());
        if (!st) return st;
        wb.device = &dst_dev;
        wb.buf = std::move(*nb_or);
        return Status::ok();
    };

    Status st;
    if (!(st = move_weight(ep.gate, *fast_dev))) return st;
    if (!(st = move_weight(ep.up,   *fast_dev))) return st;
    if (!(st = move_weight(ep.down, *fast_dev))) return st;
    ep.device = fast_dev;

    if (!(st = move_weight(ed.gate, *slow_dev))) return st;
    if (!(st = move_weight(ed.up,   *slow_dev))) return st;
    if (!(st = move_weight(ed.down, *slow_dev))) return st;
    ed.device = slow_dev;

    if (layer < plan_.layers.size() && promote_expert < plan_.layers[layer].expert_devices.size()) {
        plan_.layers[layer].expert_devices[promote_expert] = fast_dev;
        plan_.layers[layer].expert_devices[demote_expert] = slow_dev;
    }
    ++stats_.moe_expert_promotions;
    return Status::ok();
}

StatusOr<uint32_t> TransformerModel::promote_hot_experts(Device* fast_device, float hysteresis) {
    if (!cfg_.is_moe() || !fast_device) return 0u;
    uint32_t swaps = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        auto rec = moe_heat_.recommend_swap(l, plan_.layers[l].expert_devices, fast_device, hysteresis);
        if (rec) {
            Status st = swap_moe_experts(l, rec->promote_expert, rec->demote_expert);
            if (!st) return st;
            ++swaps;
        }
    }
    return swaps;
}

StatusOr<BufferPtr> TransformerModel::ensure_scratch(Device& dev, BufferPtr& slot, std::size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (!slot || slot->size_bytes() < bytes) {
        // Reallocating an existing scratch buffer frees the old device address; invalidate any
        // captured CUDA graphs first so replaying another slot can never dereference a freed pointer.
        if (slot && (decode_graph_dev_ == &dev ||
                     qwen4_mtp_.verify_graph_state == 2 || qwen4_mtp_.verify1_graph_state == 2 ||
                     qwen4_mtp_.suf_graph_state == 2 || qwen4_mtp_.draft_graph_state == 2 ||
                     qwen4_mtp_.kvref_graph_state[0] == 2 || qwen4_mtp_.kvref_graph_state[1] == 2 ||
                     qwen4_mtp_.rb_graph_state[0] == 2 || qwen4_mtp_.rb_graph_state[1] == 2 || qwen4_mtp_.rb_graph_state[2] == 2)) {
            invalidate_decode_graph();
        }
        // Keep GPU-only scratch in full-speed DeviceLocal (~79.4 GB/s) when using selective hybrid N-split
        // (hip:0 or --apu-hybrid); preserve full UnifiedShared only for pure Vulkan small-M --npu-hybrid.
        const bool pure_vk_npu = (has_npu_prefill_ && co_prefill_dev_ == nullptr &&
                                  dev.info().id.rfind("vulkan:", 0) == 0 && dev.info().unified_memory);
        auto b_or = dev.allocate(bytes, pure_vk_npu ? MemDomain::UnifiedShared : MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        slot = std::move(*b_or);
    }
    return slot;
}

StatusOr<BufferPtr> TransformerModel::ensure_scratch_shared(Device& dev, BufferPtr& slot, std::size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (!slot || slot->size_bytes() < bytes) {
        if (slot && (decode_graph_dev_ == &dev ||
                     qwen4_mtp_.verify_graph_state == 2 || qwen4_mtp_.verify1_graph_state == 2 ||
                     qwen4_mtp_.suf_graph_state == 2 || qwen4_mtp_.draft_graph_state == 2 ||
                     qwen4_mtp_.kvref_graph_state[0] == 2 || qwen4_mtp_.kvref_graph_state[1] == 2 ||
                     qwen4_mtp_.rb_graph_state[0] == 2 || qwen4_mtp_.rb_graph_state[1] == 2 || qwen4_mtp_.rb_graph_state[2] == 2)) {
            invalidate_decode_graph();
        }
        const bool use_shared =
            (co_prefill_dev_ != nullptr || has_npu_prefill_) &&
            dev.info().unified_memory && dev.info().kind == DeviceKind::IntegratedGpu;
        auto b_or = dev.allocate(bytes, use_shared ? MemDomain::UnifiedShared : MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        slot = std::move(*b_or);
    }
    return slot;
}

Status TransformerModel::run_hc_read(Device& dev, Buffer& h_wide, const HcWeights& hc,
                                     Buffer& x_out, Buffer* inj_out, uint32_t seq_q,
                                     const Buffer* prev_y, const Buffer* prev_inj) {
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const uint32_t HN = HC * H;
    const uint32_t LR = cfg_.hc_low_rank;
    auto& sc = scratch_for(dev);
    Stream& s = dev.default_stream();

    // Ultra-fast fused HC path (optional prev hc_write + norm + down_inject + split + up + mix!).
    if (hc.down_inject.buf && hc.up.buf && inj_out) {
        const HcParams hp_fused{
            .tokens = seq_q, .hidden_dim = H, .hc_count = HC, .low_rank = LR,
            .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one,
            .down_inj_dtype = hc.down_inject.dtype, .up_dtype = hc.up.dtype,
        };
        if (dev.op_hc_read_fused(s, h_wide, prev_y, prev_inj, *hc.norm.buf,
                                 *hc.down_inject.buf, *hc.up.buf, x_out, *inj_out, hp_fused).is_ok()) {
            return Status::ok();
        }
    }

    // If a deferred hc_write wasn't consumed by the fused kernel, apply it now before reading h_wide!
    if (prev_y && prev_inj) {
        Status wst = run_hc_write(dev, *prev_y, *prev_inj, h_wide, seq_q);
        if (!wst) return wst;
    }

    auto n_or = ensure_scratch(dev, sc.hc_n, static_cast<std::size_t>(seq_q) * HN * sizeof(float));
    auto lo_or = ensure_scratch(dev, sc.hc_lo, static_cast<std::size_t>(seq_q) * LR * sizeof(float));
    auto gate_or = ensure_scratch(dev, sc.hc_gate, static_cast<std::size_t>(seq_q) * HN * sizeof(float));
    if (!n_or || !lo_or || !gate_or) return Status::out_of_memory("HC read scratch allocation failed");

    const HcParams hp{
        .tokens = seq_q, .hidden_dim = H, .hc_count = HC, .low_rank = LR,
        .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one,
    };

    // Fast 100% on-device GPU path (zero host syncs!)
    Status st = dev.op_hc_norm(s, h_wide, *hc.norm.buf, **n_or, hp);
    if (st.is_ok()) {
        if (hc.down_inject.buf) {
            const uint32_t out_cols = LR + HC;
            auto li_or = ensure_scratch(dev, sc.hc_lo_inj, static_cast<std::size_t>(seq_q) * out_cols * sizeof(float));
            if (!li_or) return li_or.status();
            if (!(st = dev.op_gemm(s, **n_or, *hc.down_inject.buf, **li_or,
                                   {.M = seq_q, .N = out_cols, .K = HN, .trans_b = true, .b_dtype = hc.down_inject.dtype}))) return st;
            if (!(st = dev.op_hc_split_gate(s, **li_or, **lo_or, inj_out, hp))) return st;
        } else {
            auto li_or = ensure_scratch(dev, sc.hc_lo_inj, static_cast<std::size_t>(seq_q) * LR * sizeof(float));
            if (!li_or) return li_or.status();
            if (!(st = dev.op_gemm(s, **n_or, *hc.down.buf, **li_or,
                                   {.M = seq_q, .N = LR, .K = HN, .trans_b = true, .b_dtype = hc.down.dtype}))) return st;
            if (!(st = dev.op_hc_split_gate(s, **li_or, **lo_or, nullptr, hp))) return st;
            if (inj_out && hc.inject.buf) {
                auto ij_raw = ensure_scratch(dev, sc.hc_lo_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
                if (!ij_raw) return ij_raw.status();
                if (!(st = dev.op_gemm(s, **n_or, *hc.inject.buf, **ij_raw,
                                       {.M = seq_q, .N = HC, .K = HN, .trans_b = true, .b_dtype = hc.inject.dtype}))) return st;
                HcParams hp_inj = hp;
                hp_inj.low_rank = 0;
                if (!(st = dev.op_hc_split_gate(s, **ij_raw, **lo_or, inj_out, hp_inj))) return st;
            }
        }
        if (!(st = dev.op_gemm(s, **lo_or, *hc.up.buf, **gate_or,
                               {.M = seq_q, .N = HN, .K = LR, .trans_b = true, .b_dtype = hc.up.dtype}))) return st;
        return dev.op_hc_mix(s, **n_or, **gate_or, x_out, hp);
    }

    // Portable host fallback for backends without native op_hc_* (CPU/Vulkan/HIP/XPU)
    std::vector<float> h_host(static_cast<std::size_t>(seq_q) * HN);
    std::vector<float> w_host(HN);
    if (!(st = dev.copy_from_device(h_host.data(), h_wide, 0, h_host.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(w_host.data(), *hc.norm.buf, 0, HN * sizeof(float)))) return st;

    std::vector<float> n_host(static_cast<std::size_t>(seq_q) * HN);
    const float wadd = cfg_.rms_norm_add_one ? 1.0f : 0.0f;
    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t c = 0; c < HC; ++c) {
            const std::size_t base = static_cast<std::size_t>(t) * HN + static_cast<std::size_t>(c) * H;
            double ss = 0.0;
            for (uint32_t d = 0; d < H; ++d) {
                const double v = h_host[base + d];
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + cfg_.rms_norm_eps);
            for (uint32_t d = 0; d < H; ++d) {
                n_host[base + d] = h_host[base + d] * inv * (w_host[static_cast<std::size_t>(c) * H + d] + wadd);
            }
        }
    }
    if (!(st = dev.copy_to_device(**n_or, 0, n_host.data(), n_host.size() * sizeof(float)))) return st;

    const float inv_hc = 1.0f / static_cast<float>(HC);
    std::vector<float> lo_host(static_cast<std::size_t>(seq_q) * LR);
    std::vector<float> inj_host;
    if (inj_out) inj_host.resize(static_cast<std::size_t>(seq_q) * HC, 1.0f);

    if (hc.down_inject.buf) {
        const uint32_t out_cols = LR + HC;
        auto li_or = ensure_scratch(dev, sc.hc_lo_inj, static_cast<std::size_t>(seq_q) * out_cols * sizeof(float));
        if (!li_or) return li_or.status();
        if (!(st = dev.op_gemm(s, **n_or, *hc.down_inject.buf, **li_or,
                               {.M = seq_q, .N = out_cols, .K = HN, .trans_b = true, .b_dtype = hc.down_inject.dtype}))) return st;
        std::vector<float> li_host(static_cast<std::size_t>(seq_q) * out_cols);
        if (!(st = dev.copy_from_device(li_host.data(), **li_or, 0, li_host.size() * sizeof(float)))) return st;
        for (uint32_t t = 0; t < seq_q; ++t) {
            const float* src = li_host.data() + static_cast<std::size_t>(t) * out_cols;
            for (uint32_t i = 0; i < LR; ++i) {
                const float v = src[i] * inv_hc;
                lo_host[static_cast<std::size_t>(t) * LR + i] = v / (1.0f + std::exp(-v));
            }
            if (inj_out) {
                for (uint32_t c = 0; c < HC; ++c) {
                    const float v = src[LR + c] * inv_hc;
                    inj_host[static_cast<std::size_t>(t) * HC + c] = 2.0f / (1.0f + std::exp(-v));
                }
            }
        }
    } else {
        auto li_or = ensure_scratch(dev, sc.hc_lo_inj, static_cast<std::size_t>(seq_q) * LR * sizeof(float));
        if (!li_or) return li_or.status();
        if (!(st = dev.op_gemm(s, **n_or, *hc.down.buf, **li_or,
                               {.M = seq_q, .N = LR, .K = HN, .trans_b = true, .b_dtype = hc.down.dtype}))) return st;
        std::vector<float> raw_lo(static_cast<std::size_t>(seq_q) * LR);
        if (!(st = dev.copy_from_device(raw_lo.data(), **li_or, 0, raw_lo.size() * sizeof(float)))) return st;
        for (std::size_t i = 0; i < raw_lo.size(); ++i) {
            const float v = raw_lo[i] * inv_hc;
            lo_host[i] = v / (1.0f + std::exp(-v));
        }
        if (inj_out && hc.inject.buf) {
            auto ij_or = ensure_scratch(dev, sc.hc_lo_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
            if (!ij_or) return ij_or.status();
            if (!(st = dev.op_gemm(s, **n_or, *hc.inject.buf, **ij_or,
                                   {.M = seq_q, .N = HC, .K = HN, .trans_b = true, .b_dtype = hc.inject.dtype}))) return st;
            if (!(st = dev.copy_from_device(inj_host.data(), **ij_or, 0, inj_host.size() * sizeof(float)))) return st;
            for (float& v : inj_host) {
                const float x = v * inv_hc;
                v = 2.0f / (1.0f + std::exp(-x));
            }
        }
    }
    if (inj_out) {
        if (!(st = dev.copy_to_device(*inj_out, 0, inj_host.data(), inj_host.size() * sizeof(float)))) return st;
    }
    if (!(st = dev.copy_to_device(**lo_or, 0, lo_host.data(), lo_host.size() * sizeof(float)))) return st;
    if (!(st = dev.op_gemm(s, **lo_or, *hc.up.buf, **gate_or,
                           {.M = seq_q, .N = HN, .K = LR, .trans_b = true, .b_dtype = hc.up.dtype}))) return st;

    std::vector<float> gate_host(static_cast<std::size_t>(seq_q) * HN);
    if (!(st = dev.copy_from_device(gate_host.data(), **gate_or, 0, gate_host.size() * sizeof(float)))) return st;

    std::vector<float> x_host(static_cast<std::size_t>(seq_q) * H, 0.0f);
    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < HC; ++c) {
                const std::size_t idx = static_cast<std::size_t>(t) * HN + static_cast<std::size_t>(c) * H + d;
                const float g = 1.0f / (1.0f + std::exp(-gate_host[idx]));
                acc += g * n_host[idx];
            }
            x_host[static_cast<std::size_t>(t) * H + d] = acc * inv_hc;
        }
    }
    return dev.copy_to_device(x_out, 0, x_host.data(), x_host.size() * sizeof(float));
}

Status TransformerModel::run_hc_write(Device& dev, const Buffer& y, const Buffer& inj,
                                      Buffer& h_wide, uint32_t seq_q) {
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const uint32_t HN = HC * H;
    const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
    Status st = dev.op_hc_write(dev.default_stream(), y, inj, h_wide, hp);
    if (st.is_ok()) return Status::ok();

    std::vector<float> y_host(static_cast<std::size_t>(seq_q) * H);
    std::vector<float> inj_host(static_cast<std::size_t>(seq_q) * HC);
    std::vector<float> h_host(static_cast<std::size_t>(seq_q) * HN);
    if (!(st = dev.copy_from_device(y_host.data(), y, 0, y_host.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(inj_host.data(), inj, 0, inj_host.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(h_host.data(), h_wide, 0, h_host.size() * sizeof(float)))) return st;
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* yt = y_host.data() + static_cast<std::size_t>(t) * H;
        for (uint32_t c = 0; c < HC; ++c) {
            const float gain = inj_host[static_cast<std::size_t>(t) * HC + c];
            float* ht = h_host.data() + static_cast<std::size_t>(t) * HN + static_cast<std::size_t>(c) * H;
            for (uint32_t d = 0; d < H; ++d) ht[d] += gain * yt[d];
        }
    }
    return dev.copy_to_device(h_wide, 0, h_host.data(), h_host.size() * sizeof(float));
}

Status TransformerModel::run_static_hc_read(Device& dev, const Buffer& h_streams,
                                            const Buffer& w_read, const Buffer& norm_w,
                                            Buffer& x_out, uint32_t seq_q) {
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC, .eps = cfg_.rms_norm_eps};
    if (dev.op_hc_static_read(dev.default_stream(), h_streams, w_read, norm_w, x_out, hp).is_ok()) {
        return Status::ok();
    }
    const uint32_t HN = HC * H;
    std::vector<float> h_host(static_cast<std::size_t>(seq_q) * HN);
    std::vector<float> wr(HC), nw(H);
    Status st;
    if (!(st = dev.copy_from_device(h_host.data(), h_streams, 0, h_host.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(wr.data(), w_read, 0, HC * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(nw.data(), norm_w, 0, H * sizeof(float)))) return st;

    std::vector<float> out_h(static_cast<std::size_t>(seq_q) * H, 0.0f);
    for (uint32_t t = 0; t < seq_q; ++t) {
        float* dst = out_h.data() + static_cast<std::size_t>(t) * H;
        const float* src = h_host.data() + static_cast<std::size_t>(t) * HN;
        double ss = 0.0;
        for (uint32_t d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < HC; ++c) acc += wr[c] * src[static_cast<std::size_t>(c) * H + d];
            dst[d] = acc;
            ss += static_cast<double>(acc) * acc;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + cfg_.rms_norm_eps);
        for (uint32_t d = 0; d < H; ++d) dst[d] = dst[d] * inv * nw[d];
    }
    return dev.copy_to_device(x_out, 0, out_h.data(), out_h.size() * sizeof(float));
}

Status TransformerModel::run_static_hc_write(Device& dev, Buffer& h_streams,
                                             const Buffer& mix_w, const Buffer& w_write,
                                             const Buffer& y, uint32_t seq_q) {
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
    if (dev.op_hc_static_write(dev.default_stream(), h_streams, mix_w, w_write, y, hp).is_ok()) {
        return Status::ok();
    }
    const uint32_t HN = HC * H;
    std::vector<float> h_host(static_cast<std::size_t>(seq_q) * HN);
    std::vector<float> y_host(static_cast<std::size_t>(seq_q) * H);
    std::vector<float> mix(static_cast<std::size_t>(HC) * HC);
    std::vector<float> ww(HC);
    Status st;
    if (!(st = dev.copy_from_device(h_host.data(), h_streams, 0, h_host.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(y_host.data(), y, 0, y_host.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(mix.data(), mix_w, 0, mix.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(ww.data(), w_write, 0, HC * sizeof(float)))) return st;

    std::vector<float> s_old(HC);
    for (uint32_t t = 0; t < seq_q; ++t) {
        float* ht = h_host.data() + static_cast<std::size_t>(t) * HN;
        const float* yt = y_host.data() + static_cast<std::size_t>(t) * H;
        for (uint32_t d = 0; d < H; ++d) {
            for (uint32_t c = 0; c < HC; ++c) s_old[c] = ht[static_cast<std::size_t>(c) * H + d];
            for (uint32_t co = 0; co < HC; ++co) {
                float acc = ww[co] * yt[d];
                for (uint32_t ci = 0; ci < HC; ++ci) acc += mix[static_cast<std::size_t>(co) * HC + ci] * s_old[ci];
                ht[static_cast<std::size_t>(co) * H + d] = acc;
            }
        }
    }
    return dev.copy_to_device(h_streams, 0, h_host.data(), h_host.size() * sizeof(float));
}

Status TransformerModel::run_relu_clamp_sqr(Device& dev, const Buffer& x, Buffer& y, uint32_t count) {
    if (count == 0) return Status::ok();
    const float cap = cfg_.relu_clamp;
    if (dev.op_relu_clamp_sqr(dev.default_stream(), x, y, count, cap).is_ok()) {
        return Status::ok();
    }
    std::vector<float> v(count);
    Status st = dev.copy_from_device(v.data(), x, 0, static_cast<std::size_t>(count) * sizeof(float));
    if (!st) return st;
    for (float& e : v) {
        const float a = (cap > 0.0f) ? (cap * std::tanh(e / cap)) : e;
        const float r = (a > 0.0f) ? a : 0.0f;
        e = r * r;
    }
    return dev.copy_to_device(y, 0, v.data(), static_cast<std::size_t>(count) * sizeof(float));
}

bool TransformerModel::RamExpertCache::ensure_slab(uint32_t slot) {
    const std::size_t slab = slot / kSlotsPerSlab;
    if (slab >= up_slabs.size()) {
        if (is_gated) gate_slabs.resize(slab + 1u);
        up_slabs.resize(slab + 1u);
        dn_slabs.resize(slab + 1u);
    }
    if (!up_slabs[slab]) {
        const uint32_t rem = capacity - static_cast<uint32_t>(slab * kSlotsPerSlab);
        const uint32_t n = std::min<uint32_t>(kSlotsPerSlab, rem);
        const std::size_t ub = static_cast<std::size_t>(n) * up_exp_bytes;
        const std::size_t db = static_cast<std::size_t>(n) * dn_exp_bytes;
        // Allocate uninitialized 4 KiB slabs (no MADV_HUGEPAGE to avoid Linux 2 MiB direct compaction stalls!).
        if (is_gated) {
            gate_slabs[slab] = std::make_unique_for_overwrite<uint8_t[]>(static_cast<std::size_t>(n) * gate_exp_bytes);
        }
        up_slabs[slab] = std::make_unique_for_overwrite<uint8_t[]>(ub);
        dn_slabs[slab] = std::make_unique_for_overwrite<uint8_t[]>(db);
    }
    return true;
}

int32_t TransformerModel::alloc_ram_slot_locked(uint32_t protected_layer) {
    auto& rc = ram_exp_cache_;
    if (!rc.active()) return -1;
    if (rc.used < rc.capacity) {
        const uint32_t s = rc.used++;
        rc.ensure_slab(s);
        return static_cast<int32_t>(s);
    }
    // Independent read-only Clock eviction in Tier 2 RAM (weights remain immutable on NVMe!).
    const uint32_t max_probes = std::min<uint32_t>(rc.capacity, 128u);
    for (uint32_t p = 0; p < max_probes; ++p) {
        const uint32_t cand = rc.clock_hand;
        rc.clock_hand = (rc.clock_hand + 1u == rc.capacity) ? 0u : (rc.clock_hand + 1u);
        auto& m = rc.slots[cand];
        if (!m.valid) {
            rc.ensure_slab(cand);
            return static_cast<int32_t>(cand);
        }
        if (m.layer == protected_layer) continue;
        if (m.clock_ref == 0u) {
            rc.slot_map[static_cast<std::size_t>(m.layer) * rc.num_experts + m.eid] = -1;
            m.valid = false;
            ++rc.total_evictions;
            return static_cast<int32_t>(cand);
        }
        --m.clock_ref;
    }
    return -1;
}

void TransformerModel::enqueue_ram_expert(uint32_t layer_idx, uint32_t eid,
                                          const uint8_t* src_gate,
                                          const uint8_t* src_up,
                                          const uint8_t* src_dn) {
    auto& rc = ram_exp_cache_;
    if (!rc.active()) return;
    {
        std::lock_guard<std::mutex> qlock(rc.q_mu);
        if (rc.stop_worker || rc.copy_queue.size() >= 64u) return;
        rc.copy_queue.push_back({layer_idx, eid, src_gate, src_up, src_dn});
    }
    rc.q_cv.notify_one();
}

void TransformerModel::ram_cache_worker_loop() {
    auto& rc = ram_exp_cache_;
    while (true) {
        RamExpertCache::PendingCopy item{};
        {
            std::unique_lock<std::mutex> qlock(rc.q_mu);
            rc.q_cv.wait(qlock, [&] { return rc.stop_worker || !rc.copy_queue.empty(); });
            if (rc.stop_worker) return;
            item = rc.copy_queue.front();
            rc.copy_queue.pop_front();
        }
        const std::size_t key = static_cast<std::size_t>(item.layer) * rc.num_experts + item.eid;

        // Reserve & unmap destination slot briefly under unique_lock, then run memcpy completely unlocked!
        int32_t rslot = -1;
        uint8_t* dst_gate = nullptr;
        uint8_t* dst_up = nullptr;
        uint8_t* dst_dn = nullptr;
        {
            std::unique_lock<std::shared_mutex> wlock(rc.mu);
            if (rc.slot_map[key] >= 0) continue;
            rslot = alloc_ram_slot_locked(item.layer);
            if (rslot < 0) continue;
            const uint32_t us = static_cast<uint32_t>(rslot);
            dst_gate = rc.gate_ptr(us);
            dst_up = rc.up_ptr(us);
            dst_dn = rc.dn_ptr(us);
        }

        if (rc.is_gated && dst_gate && item.src_gate) {
            std::memcpy(dst_gate, item.src_gate, rc.gate_exp_bytes);
        }
        std::memcpy(dst_up, item.src_up, rc.up_exp_bytes);
        std::memcpy(dst_dn, item.src_dn, rc.dn_exp_bytes);

        {
            std::unique_lock<std::shared_mutex> wlock(rc.mu);
            const uint32_t us = static_cast<uint32_t>(rslot);
            rc.slots[us] = {item.layer, item.eid, 2u, true};
            rc.slot_map[key] = rslot;
        }
    }
}

void TransformerModel::enqueue_gpu_expert(uint32_t layer_idx, uint32_t eid,
                                          const uint8_t* src_gate,
                                          const uint8_t* src_up,
                                          const uint8_t* src_dn) {
    static const bool disable_promo = []() {
        const char* v = std::getenv("SI_DISABLE_VRAM_PROMO");
        return v && v[0] == '1';
    }();
    if (disable_promo) return;
    auto& gc = gpu_exp_cache_;
    if (!gc.active() || !src_up || !src_dn) return;
    {
        std::lock_guard<std::mutex> lk(gc.q_mu);
        if (gc.promo_queue.size() >= 2048u) return;
        for (const auto& item : gc.promo_queue) {
            if (item.layer == layer_idx && item.eid == eid) return;
        }
        gc.promo_queue.push_back({layer_idx, eid, src_gate, src_up, src_dn});
    }
    gc.q_cv.notify_one();
}

void TransformerModel::gpu_promo_worker_loop() {
    auto& gc = gpu_exp_cache_;
    auto& rc = ram_exp_cache_;
    while (true) {
        GpuExpertCache::PendingPromo item{};
        {
            std::unique_lock<std::mutex> qlock(gc.q_mu);
            gc.q_cv.wait(qlock, [&] { return gc.stop_worker || !gc.promo_queue.empty(); });
            if (gc.stop_worker) return;
            // Heat-prioritized dequeue: always promote the hottest queued expert first!
            auto best_it = gc.promo_queue.begin();
            uint32_t best_heat = gc.hit_counts[static_cast<std::size_t>(best_it->layer) * gc.num_experts + best_it->eid];
            for (auto it = std::next(best_it); it != gc.promo_queue.end(); ++it) {
                const uint32_t h = gc.hit_counts[static_cast<std::size_t>(it->layer) * gc.num_experts + it->eid];
                if (h > best_heat) {
                    best_heat = h;
                    best_it = it;
                }
            }
            item = *best_it;
            gc.promo_queue.erase(best_it);
        }
        const std::size_t key = static_cast<std::size_t>(item.layer) * gc.num_experts + item.eid;
        const uint64_t cur_epoch = gc.epoch.load(std::memory_order_acquire);

        int32_t vslot = -1;
        {
            std::unique_lock<std::shared_mutex> wlock(gc.mu);
            if (gc.slot_map[key] >= 0) continue;
            const uint32_t heat = gc.hit_counts[key];
            if (gc.used < gc.capacity) {
                vslot = static_cast<int32_t>(gc.used++);
            } else {
                // Full-table Global Min-LFU victim selection (~2us for 2,800 slots!):
                // Immediately replaces cold vh==0 pre-warmed slots with real active experts,
                // then enforces strict 2*min_vheat+4 hysteresis so the hot working set NEVER thrashes!
                int32_t best_cand = -1;
                uint32_t min_vheat = UINT32_MAX;
                for (uint32_t p = 0u; p < gc.capacity; ++p) {
                    const uint32_t cand = (gc.clock_hand + p) % gc.capacity;
                    auto& m = gc.slots[cand];
                    if (!m.valid) { best_cand = static_cast<int32_t>(cand); min_vheat = 0u; break; }
                    const uint32_t vh = gc.hit_counts[static_cast<std::size_t>(m.layer) * gc.num_experts + m.eid];
                    if (m.last_used_epoch > 0u) {
                        if (m.layer == item.layer) continue;
                        if (m.last_used_epoch + 8u >= cur_epoch) continue;
                    }
                    if (vh < min_vheat) {
                        min_vheat = vh;
                        best_cand = static_cast<int32_t>(cand);
                        if (vh == 0u) break;
                    }
                }
                gc.clock_hand = (gc.clock_hand + 1u) % gc.capacity;
                const uint32_t min_promote_heat =
                    min_vheat + std::max<uint32_t>(2u, min_vheat / 2u);
                const bool allow_replace =
                    (best_cand >= 0) &&
                    ((min_vheat == 0u && heat >= 1u) ||
                     (min_vheat > 0u && heat >= 3u && heat >= min_promote_heat));
                if (allow_replace) {
                    vslot = best_cand;
                    auto& vm = gc.slots[static_cast<std::size_t>(best_cand)];
                    if (vm.valid) {
                        gc.slot_map[static_cast<std::size_t>(vm.layer) * gc.num_experts + vm.eid] = -1;
                        vm.valid = false;
                        ++gc.total_evictions;
                    }
                }
            }
        }
        if (vslot < 0) continue;

        const uint32_t uv = static_cast<uint32_t>(vslot);
        // Prefer Tier 2 RAM copy if resident so background H2D DMA runs at ~50 GB/s PCIe 5.0 with zero NVMe I/O!
        std::shared_lock<std::shared_mutex> rlock(rc.mu, std::defer_lock);
        const uint8_t* sg = item.src_gate;
        const uint8_t* su = item.src_up;
        const uint8_t* sd = item.src_dn;
        bool is_pin = ram_full_pinned_;
        if (rc.active()) {
            rlock.lock();
            const int32_t rslot = rc.slot_map[key];
            if (rslot >= 0) {
                const uint32_t ur = static_cast<uint32_t>(rslot);
                if (gc.is_gated) sg = rc.gate_ptr(ur);
                su = rc.up_ptr(ur);
                sd = rc.dn_ptr(ur);
                is_pin = false;
            } else {
                rlock.unlock();
            }
        }

        bool ok = true;
        if (gc.is_gated && sg) {
            ok = is_pin
                     ? gc.dev->copy_to_device_bg_async(*gc.gate_buf, static_cast<std::size_t>(uv) * gc.gate_exp_bytes,
                                                       sg, gc.gate_exp_bytes, 3u, true).is_ok()
                     : gc.dev->copy_to_device_bg(*gc.gate_buf, static_cast<std::size_t>(uv) * gc.gate_exp_bytes,
                                                 sg, gc.gate_exp_bytes, false).is_ok();
        }
        if (ok) {
            ok = is_pin
                     ? gc.dev->copy_to_device_bg_async(*gc.up_buf, static_cast<std::size_t>(uv) * gc.up_exp_bytes,
                                                       su, gc.up_exp_bytes, 3u, true).is_ok()
                     : gc.dev->copy_to_device_bg(*gc.up_buf, static_cast<std::size_t>(uv) * gc.up_exp_bytes,
                                                 su, gc.up_exp_bytes, false).is_ok();
        }
        if (ok) {
            ok = gc.dev->copy_to_device_bg(*gc.down_buf, static_cast<std::size_t>(uv) * gc.dn_exp_bytes,
                                           sd, gc.dn_exp_bytes, is_pin).is_ok();
        }
        if (rlock.owns_lock()) rlock.unlock();

        if (ok) {
            // Wait on the background DMA stream BEFORE publishing slot_map so the compute stream never reads half-written weights!
            ok = gc.dev->wait_bg_copies_host().is_ok();
        }
        if (ok) {
            std::unique_lock<std::shared_mutex> wlock(gc.mu);
            gc.slots[uv] = {item.layer, item.eid, 2u, true, cur_epoch};
            gc.slot_map[key] = vslot;
            ++stats_.moe_expert_promotions;
        }
    }
}

bool TransformerModel::promote_gpu_expert(uint32_t layer_idx, uint32_t eid,
                                          const HostStackedExps& host_gate,
                                          const HostStackedExps& host_up,
                                          const HostStackedExps& host_dn) {
    auto& gc = gpu_exp_cache_;
    auto& rc = ram_exp_cache_;
    if (!gc.active()) return false;
    const std::size_t key = static_cast<std::size_t>(layer_idx) * gc.num_experts + eid;
    if (gc.slot_map[key] >= 0) return false;

    const uint32_t heat = gc.hit_counts[key];
    int32_t vslot = -1;
    bool evicting = false;
    if (gc.used < gc.capacity) {
        vslot = static_cast<int32_t>(gc.used++);
    } else {
        if (heat < 3u) return false;  // Require proven heat before ever evicting from full VRAM
        const uint32_t max_probes = std::min<uint32_t>(gc.capacity, 64u);
        for (uint32_t p = 0; p < max_probes; ++p) {
            const uint32_t cand = gc.clock_hand;
            gc.clock_hand = (gc.clock_hand + 1u == gc.capacity) ? 0u : (gc.clock_hand + 1u);
            auto& m = gc.slots[cand];
            if (!m.valid) { vslot = static_cast<int32_t>(cand); break; }
            if (m.layer == layer_idx) continue;  // Never overwrite a slot active in this layer!
            const uint32_t victim_heat = gc.hit_counts[static_cast<std::size_t>(m.layer) * gc.num_experts + m.eid];
            // Strict Clock-LFU hysteresis: never evict a hot VRAM expert for a colder or equal candidate!
            if (m.clock_ref == 0u && heat >= victim_heat + 2u) {
                vslot = static_cast<int32_t>(cand);
                evicting = true;
                break;
            }
            if (m.clock_ref > 0u) --m.clock_ref;
        }
        if (vslot < 0) return false;
    }

    const uint32_t uv = static_cast<uint32_t>(vslot);
    if (evicting) {
        // Pure read-only eviction: just drop the VRAM slot (no D2H writeback or coherency coupling!).
        const auto old = gc.slots[uv];
        gc.slot_map[static_cast<std::size_t>(old.layer) * gc.num_experts + old.eid] = -1;
        gc.slots[uv].valid = false;
        ++gc.total_evictions;
    }

    // Hold shared_lock if reading from Tier 2 RAM while copy_to_device_async stages into pinned H2D ring!
    std::shared_lock<std::shared_mutex> rlock(rc.mu, std::defer_lock);
    const uint8_t* src_gate = (gc.is_gated && host_gate.valid())
                                  ? (host_gate.data + static_cast<std::size_t>(eid) * host_gate.exp_bytes)
                                  : nullptr;
    const uint8_t* src_up = host_up.data + static_cast<std::size_t>(eid) * host_up.exp_bytes;
    const uint8_t* src_dn = host_dn.data + static_cast<std::size_t>(eid) * host_dn.exp_bytes;
    if (rc.active()) {
        rlock.lock();
        const int32_t src_rslot = rc.slot_map[key];
        if (src_rslot >= 0) {
            const uint32_t us = static_cast<uint32_t>(src_rslot);
            if (gc.is_gated) src_gate = rc.gate_ptr(us);
            src_up = rc.up_ptr(us);
            src_dn = rc.dn_ptr(us);
        } else {
            rlock.unlock();
        }
    }

    // Non-blocking event-ring H2D DMA: zero GPU compute stream stalls!
    Stream& s = gc.dev->default_stream();
    if (gc.is_gated && src_gate) {
        if (!gc.dev->copy_to_device_async(s, *gc.gate_buf, static_cast<std::size_t>(uv) * gc.gate_exp_bytes,
                                          src_gate, gc.gate_exp_bytes).is_ok()) {
            return false;
        }
    }
    if (!gc.dev->copy_to_device_async(s, *gc.up_buf, static_cast<std::size_t>(uv) * gc.up_exp_bytes,
                                      src_up, gc.up_exp_bytes).is_ok() ||
        !gc.dev->copy_to_device_async(s, *gc.down_buf, static_cast<std::size_t>(uv) * gc.dn_exp_bytes,
                                      src_dn, gc.dn_exp_bytes).is_ok()) {
        return false;
    }

    gc.slots[uv] = {layer_idx, eid, 2u, true};
    gc.slot_map[key] = vslot;
    ++stats_.moe_expert_promotions;
    return true;
}

Status TransformerModel::run_hybrid_moe(Device& fdev, Stream& fs, DeviceScratch& fsc,
                                        const LayerWeights& lw, uint32_t layer_idx,
                                        const Buffer& exp_in_buf, Buffer& exp_out_buf,
                                        const float* latent_host, const float* router_logits_host,
                                        float* host_out_ptr, uint32_t seq_q,
                                        uint32_t lat_dim, uint32_t ff_dim) {
    const bool host_is_full_ram = lw.host_moe_up_exps.is_ram_resident;
    // Regime 2 (Full-RAM, 0 mmap): saturate DDR5 bandwidth across physical P+E cores (e.g. 16 threads on i7-14700K)!
    // Regime 3 (NVMe mmap): cap at 4 threads to avoid Linux filemap_fault lock contention!
    static ThreadPool moe_pool_ram([]() -> std::size_t {
        if (const char* env_t = std::getenv("SI_MOE_THREADS")) {
            const long v = std::strtol(env_t, nullptr, 10);
            if (v > 0) return static_cast<std::size_t>(v);
        }
        std::size_t hw = std::thread::hardware_concurrency();
#if defined(__linux__)
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
            const int cnt = CPU_COUNT(&cpuset);
            if (cnt > 0 && static_cast<std::size_t>(cnt) > hw) hw = static_cast<std::size_t>(cnt);
        }
#endif
        const std::size_t phys = std::min(ThreadPool::physical_core_count(), hw);
        // Saturate multi-channel DDR4/DDR5 across all available physical cores (up to 32 on 32C Threadripper 3970X,
        // 20 on bare-metal i7-14700K), while leaving headroom on 8-16 vCPU containers/hosts to avoid CFS thrash.
        if (phys >= 20u) return std::min<std::size_t>(phys, 32u);
        if (hw >= 24u && phys >= 16u) return 20u;
        if (hw >= 10u && hw <= 14u) return 8u;
        if (hw >= 8u && hw <= 16u) return hw - 2u;
        return std::max<std::size_t>(4u, std::min<std::size_t>(hw > 0 ? hw : 16u, 20u));
    }());
    static ThreadPool moe_pool_nvme([]() -> std::size_t {
        if (const char* env_t = std::getenv("SI_MOE_THREADS")) {
            const long v = std::strtol(env_t, nullptr, 10);
            if (v > 0) return static_cast<std::size_t>(v);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        return std::max<std::size_t>(1u, std::min<std::size_t>(hw > 0 ? hw : 4u, 4u));
    }());
    ThreadPool& moe_pool = host_is_full_ram ? moe_pool_ram : moe_pool_nvme;
    const uint32_t E = cfg_.num_experts;
    const uint32_t K_top = cfg_.num_experts_per_tok;
    const float cap = cfg_.relu_clamp;
    const bool is_gated = lw.host_moe_gate_exps.valid();
    const bool mxfp4_fast_path = (!is_gated &&
                                  lw.host_moe_up_exps.dtype == DType::MXFP4 &&
                                  lw.host_moe_down_exps.dtype == DType::MXFP4 &&
                                  (lat_dim & 31u) == 0u && (ff_dim & 31u) == 0u);
    const uint32_t nb_lat = lat_dim >> 5u;
    const uint32_t nb_ff  = ff_dim >> 5u;
    const float* bias_p = lw.moe_exp_probs_b_host.empty() ? nullptr : lw.moe_exp_probs_b_host.data();
    const std::size_t exp_bytes_tok = static_cast<std::size_t>(seq_q) * lat_dim * sizeof(float);

    // Persistent thread-local scratch buffers eliminate per-layer heap allocs on decode!
    static thread_local std::vector<BlockQ8_1> lat_q8;
    static thread_local std::vector<BlockQ8_1> act_q8;
    static thread_local std::vector<uint32_t> top_ids;
    static thread_local std::vector<float> top_w;

    auto quantize_32_to_q8_1 = [](const float* x, BlockQ8_1& dst) noexcept {
        quantize_row_q8_1(x, &dst, 32u);
    };

    auto apply_act = [cap](float v) noexcept -> float {
        if (v <= 0.0f) return 0.0f;
        const float a = (cap > 0.0f) ? (cap * fast_tanh_pos(v / cap)) : v;
        return a * a;
    };

    // 1. Exact top-K routing selection on CPU (supports softmax, sigmoid, bias & DeepSeek Noaux-TC groups)
    top_ids.resize(static_cast<std::size_t>(seq_q) * K_top);
    top_w.resize(static_cast<std::size_t>(seq_q) * K_top);
    arch_select_moe_topk(router_logits_host, seq_q, E, K_top, cfg_, bias_p,
                         lw.moe_per_expert_scale.empty() ? nullptr : lw.moe_per_expert_scale.data(),
                         static_cast<uint32_t>(lw.moe_per_expert_scale.size()),
                         top_ids.data(), top_w.data());
    for (std::size_t i = 0; i < top_ids.size(); ++i) {
        moe_heat_.record_hit(layer_idx, top_ids[i], top_w[i]);
    }
    stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;

    // 2. Strict 3-tier lookup: Tier 1 (VRAM) -> Tier 2 (RAM / Regime 2 Full RAM) -> Tier 3 (NVMe mmap)!
    GpuExpertCache* gc_ptr = gpu_exp_cache_.active() ? &gpu_exp_cache_ : gpu_cache_for(&fdev);
    const bool use_gpu_cache = (gc_ptr != nullptr) &&
                               lat_dim == gc_ptr->lat_dim && ff_dim == gc_ptr->ff_dim &&
                               is_gated == gc_ptr->is_gated;
    const bool use_ram_cache = !host_is_full_ram && ram_exp_cache_.active();

    struct HostDispatchItem {
        uint32_t tok;
        uint32_t eid;
        float w;
        const uint8_t* gate_ptr;
        const uint8_t* up_ptr;
        const uint8_t* dn_ptr;
        bool from_nvme;
    };
    static thread_local std::vector<int32_t> gpu_slots_flat;
    static thread_local std::vector<float> gpu_w_flat;
    static thread_local std::vector<uint32_t> tok_gpu_cnt;
    static thread_local std::vector<HostDispatchItem> host_items;
    host_items.clear();
    tok_gpu_cnt.assign(seq_q, 0u);

    uint32_t max_gpu_k = 0u;
    if (use_gpu_cache) {
        gpu_slots_flat.assign(static_cast<std::size_t>(seq_q) * K_top, -1);
        gpu_w_flat.assign(static_cast<std::size_t>(seq_q) * K_top, 0.0f);
    }

    // Hold shared_lock across Tier 1 GPU lookup and Tier 2 RAM lookup/reads so background workers never race!
    std::shared_lock<std::shared_mutex> gpu_read_lock(gpu_exp_cache_.mu, std::defer_lock);
    if (use_gpu_cache) gpu_read_lock.lock();
    std::shared_lock<std::shared_mutex> ram_read_lock(ram_exp_cache_.mu, std::defer_lock);
    if (use_ram_cache) ram_read_lock.lock();

    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t k = 0; k < K_top; ++k) {
            const uint32_t eid = top_ids[static_cast<std::size_t>(t) * K_top + k];
            const float w = top_w[static_cast<std::size_t>(t) * K_top + k];
            if (use_gpu_cache) {
                const int32_t vslot = gc_ptr->lookup(layer_idx, eid);
                if (vslot >= 0) {
                    const uint32_t gi = tok_gpu_cnt[t]++;
                    gpu_slots_flat[static_cast<std::size_t>(t) * K_top + gi] = vslot;
                    gpu_w_flat[static_cast<std::size_t>(t) * K_top + gi] = w;
                    ++stats_.moe_gpu_cache_hits;
                    continue;
                }
            }
            if (host_is_full_ram) {
                // Regime 2: 100% of host experts are preloaded in RAM (0 NVMe I/O!).
                ++stats_.moe_ram_cache_hits;
                host_items.push_back({
                    t, eid, w,
                    is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                    lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                    lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes,
                    false});
                continue;
            }
            const int32_t rslot = use_ram_cache ? ram_exp_cache_.lookup_locked(layer_idx, eid) : -1;
            if (rslot >= 0) {
                const uint32_t us = static_cast<uint32_t>(rslot);
                ++stats_.moe_ram_cache_hits;
                host_items.push_back({t, eid, w,
                                      is_gated ? ram_exp_cache_.gate_ptr(us) : nullptr,
                                      ram_exp_cache_.up_ptr(us),
                                      ram_exp_cache_.dn_ptr(us),
                                      false});
            } else {
                ++stats_.moe_nvme_cache_hits;
                host_items.push_back({
                    t, eid, w,
                    is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                    lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                    lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes,
                    true});
            }
        }
        if (tok_gpu_cnt[t] > max_gpu_k) max_gpu_k = tok_gpu_cnt[t];
    }

    if (gpu_read_lock.owns_lock()) gpu_read_lock.unlock();

    // 2b. Schedule Tier 2 RAM hits ahead of Tier 3 NVMe misses on decode.
    if (!host_is_full_ram && seq_q == 1u && host_items.size() > 1u) {
        std::stable_partition(host_items.begin(), host_items.end(),
                              [](const HostDispatchItem& x) { return !x.from_nvme; });
    }

    // 3. Asynchronously launch Tier 1 (VRAM) cached experts on GPU FIRST (runs IN PARALLEL with NVMe readahead & CPU!).
    Timer prof_t;
    bool gpu_launched = false;
    Status st = Status::ok();
    if (use_gpu_cache && max_gpu_k > 0u) {
        static thread_local std::vector<int32_t> packed_ids;
        static thread_local std::vector<float> packed_w;
        uint32_t k_slice = max_gpu_k;
        if (seq_q >= 64u) {
            const std::size_t per_k_bytes = static_cast<std::size_t>(seq_q) * ff_dim * sizeof(float);
            constexpr std::size_t kMaxActBytes = 64ull * 1024ull * 1024ull;
            k_slice = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxActBytes / std::max<std::size_t>(per_k_bytes, 1u)));
            k_slice = std::min<uint32_t>(k_slice, max_gpu_k);
        }
        bool all_k_ok = true;
        const Buffer& gbuf = gpu_exp_cache_.is_gated ? *gpu_exp_cache_.gate_buf : *gpu_exp_cache_.up_buf;
        for (uint32_t k_off = 0u; k_off < max_gpu_k; k_off += k_slice) {
            const uint32_t k_take = std::min<uint32_t>(k_slice, max_gpu_k - k_off);
            packed_ids.assign(static_cast<std::size_t>(seq_q) * k_take, -1);
            packed_w.assign(static_cast<std::size_t>(seq_q) * k_take, 0.0f);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const uint32_t cnt = tok_gpu_cnt[t];
                for (uint32_t j = 0; j < k_take && (k_off + j) < cnt; ++j) {
                    packed_ids[static_cast<std::size_t>(t) * k_take + j] =
                        gpu_slots_flat[static_cast<std::size_t>(t) * K_top + k_off + j];
                    packed_w[static_cast<std::size_t>(t) * k_take + j] =
                        gpu_w_flat[static_cast<std::size_t>(t) * K_top + k_off + j];
                }
            }
            const std::size_t id_bytes = packed_ids.size() * sizeof(int32_t);
            const std::size_t w_bytes = packed_w.size() * sizeof(float);
            const std::size_t id_aligned = (id_bytes + 63u) & ~std::size_t{63u};
            const std::size_t meta_need = id_aligned + w_bytes;
            if (!fsc.moe_gpu_meta_pin || fsc.moe_gpu_meta_pin->size_bytes() < meta_need) {
                auto pm = fdev.allocate(std::max<std::size_t>(meta_need, 65536u), MemDomain::HostPinned);
                if (pm && (*pm)->host_ptr()) fsc.moe_gpu_meta_pin = std::move(*pm);
            }
            const void* ids_src = packed_ids.data();
            const void* w_src   = packed_w.data();
            if (fsc.moe_gpu_meta_pin && fsc.moe_gpu_meta_pin->size_bytes() >= meta_need && fsc.moe_gpu_meta_pin->host_ptr()) {
                auto* pm_base = static_cast<uint8_t*>(fsc.moe_gpu_meta_pin->host_ptr());
                std::memcpy(pm_base, packed_ids.data(), id_bytes);
                std::memcpy(pm_base + id_aligned, packed_w.data(), w_bytes);
                ids_src = pm_base;
                w_src   = pm_base + id_aligned;
            }
            auto ids_or = ensure_scratch(fdev, fsc.moe_gpu_ids, id_bytes);
            auto w_or   = ensure_scratch(fdev, fsc.moe_gpu_w, w_bytes);
            if (!ids_or || !w_or ||
                !fdev.copy_to_device_async(fs, **ids_or, 0, ids_src, id_bytes).is_ok() ||
                !fdev.copy_to_device_async(fs, **w_or, 0, w_src, w_bytes).is_ok()) {
                all_k_ok = false;
                break;
            }
            const MoeFusedParams mp_gpu{
                .M = seq_q, .H = lat_dim, .FF = ff_dim,
                .num_experts = gpu_exp_cache_.capacity, .top_k = k_take,
                .norm_topk_prob = false, .gelu = cfg_.use_gelu,
                .gate_dtype = gc_ptr->gate_dtype,
                .up_dtype = gc_ptr->up_dtype,
                .down_dtype = gc_ptr->down_dtype,
                .non_gated = !gc_ptr->is_gated, .relu_clamp = cap,
                .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                .preselected_topk = true,
                .accumulate_out = (k_off > 0u),
            };
            if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                       gbuf, *gpu_exp_cache_.up_buf,
                                       *gpu_exp_cache_.down_buf, exp_out_buf, mp_gpu,
                                       nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                all_k_ok = false;
                break;
            }
        }
        gpu_launched = all_k_ok;
        // Fallback safety: if GPU backend refused preselected_topk, fold all experts back onto host!
        if (!gpu_launched) {
            host_items.clear();
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t k = 0; k < K_top; ++k) {
                    const uint32_t eid = top_ids[static_cast<std::size_t>(t) * K_top + k];
                    const float w = top_w[static_cast<std::size_t>(t) * K_top + k];
                    if (host_is_full_ram) {
                        host_items.push_back({
                            t, eid, w,
                            is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                            lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                            lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes, false});
                        continue;
                    }
                    const int32_t rslot = use_ram_cache ? ram_exp_cache_.lookup_locked(layer_idx, eid) : -1;
                    if (rslot >= 0) {
                        const uint32_t us = static_cast<uint32_t>(rslot);
                        host_items.push_back({t, eid, w,
                                              is_gated ? ram_exp_cache_.gate_ptr(us) : nullptr,
                                              ram_exp_cache_.up_ptr(us), ram_exp_cache_.dn_ptr(us), false});
                    } else {
                        host_items.push_back({
                            t, eid, w,
                            is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                            lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                            lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes, true});
                    }
                }
            }
        }
    }

    if (profile_moe_) { prof_gpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 3b. In Regime 3 (NVMe), fire deduplicated async NVMe readahead AFTER GPU Tier 1 launch so GPU overlaps!
    if (!host_is_full_ram && !host_items.empty()) {
        static const bool disable_willneed = []() {
            const char* v = std::getenv("SI_DISABLE_WILLNEED");
            return v && v[0] == '1';
        }();
        if (!disable_willneed) {
            static thread_local std::vector<uint8_t> seen_willneed;
            if (seq_q > 1u) seen_willneed.assign(E, 0u);
            for (const auto& hi : host_items) {
                if (!hi.from_nvme) continue;
                if (seq_q > 1u) {
                    if (seen_willneed[hi.eid]) continue;
                    seen_willneed[hi.eid] = 1u;
                }
                if (is_gated && hi.gate_ptr) advise_willneed_pages(hi.gate_ptr, lw.host_moe_gate_exps.exp_bytes);
                advise_willneed_pages(hi.up_ptr, lw.host_moe_up_exps.exp_bytes);
                advise_willneed_pages(hi.dn_ptr, lw.host_moe_down_exps.exp_bytes);
            }
        }
    }

    // 4. Execute Tier 2 (RAM) & Tier 3 (NVMe) missed experts:
    //    4a. For large prefill (seq_q >= 64) on non-gated MXFP4 (NemoChonk), stream missed experts in
    //        double-buffered 16-expert tiles over PCIe 5.0 x16 directly onto Blackwell MXFP4 Tensor Cores!
    const uint32_t n_host = static_cast<uint32_t>(host_items.size());
    bool host_ran_on_gpu = false;
    static const bool disable_stream_prefill = []() {
        const char* v = std::getenv("SI_DISABLE_STREAM_MOE_PREFILL");
        return v && v[0] == '1';
    }();
    const bool stream_mxfp4 = mxfp4_fast_path && !is_gated &&
                              (lat_dim & 255u) == 0u && (ff_dim & 127u) == 0u;
    const bool stream_nvfp4 = is_gated &&
                              lw.host_moe_gate_exps.dtype == DType::NVFP4 &&
                              lw.host_moe_up_exps.dtype == DType::NVFP4 &&
                              lw.host_moe_down_exps.dtype == DType::NVFP4 &&
                              (lat_dim & 63u) == 0u && (ff_dim & 63u) == 0u;
    // 4a-UMA. Zero-copy Unified-Memory Regime 2 MoE on coherent APUs (e.g. Radeon 780M hip:0):
    //         host_moe_*_exps are hipHostRegisterMapped (dev == host), so the iGPU executes ALL missed
    //         experts directly from unified RAM in 1 fused RDNA3 WMMA/fdot2 launch with ZERO RAM->RAM copies!
    if (n_host > 0u && seq_q >= 4u && seq_q < 32u && (stream_mxfp4 || stream_nvfp4) && !disable_stream_prefill &&
        fdev.info().kind != DeviceKind::Cpu && fdev.info().unified_memory &&
        host_is_full_ram && ram_full_pinned_ && E <= 512u) {
        const DType uma_dt = stream_nvfp4 ? DType::NVFP4 : DType::MXFP4;
        static thread_local std::vector<uint32_t> uma_tok_cnt;
        uma_tok_cnt.assign(seq_q, 0u);
        uint32_t uma_max_k = 0u;
        for (const auto& hi : host_items) {
            const uint32_t c = ++uma_tok_cnt[hi.tok];
            if (c > uma_max_k) uma_max_k = c;
        }
        if (uma_max_k > 0u) {
            uint32_t k_slice = uma_max_k;
            if (seq_q >= 64u) {
                const std::size_t per_k_b = static_cast<std::size_t>(seq_q) * ff_dim * sizeof(float);
                constexpr std::size_t kMaxActBytes = 64ULL * 1024ULL * 1024ULL;
                k_slice = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxActBytes / std::max<std::size_t>(per_k_b, 1u)));
                k_slice = std::min<uint32_t>(k_slice, uma_max_k);
            }
            static thread_local std::vector<int32_t> uma_ids_all;
            static thread_local std::vector<float> uma_w_all;
            uma_ids_all.assign(static_cast<std::size_t>(seq_q) * uma_max_k, -1);
            uma_w_all.assign(static_cast<std::size_t>(seq_q) * uma_max_k, 0.0f);
            uma_tok_cnt.assign(seq_q, 0u);
            for (const auto& hi : host_items) {
                const uint32_t slot = uma_tok_cnt[hi.tok]++;
                uma_ids_all[static_cast<std::size_t>(hi.tok) * uma_max_k + slot] = static_cast<int32_t>(hi.eid);
                uma_w_all[static_cast<std::size_t>(hi.tok) * uma_max_k + slot] = hi.w;
            }
            HostViewBuffer h_up_v(fdev, const_cast<uint8_t*>(lw.host_moe_up_exps.data),
                                  static_cast<std::size_t>(E) * lw.host_moe_up_exps.exp_bytes);
            HostViewBuffer h_dn_v(fdev, const_cast<uint8_t*>(lw.host_moe_down_exps.data),
                                  static_cast<std::size_t>(E) * lw.host_moe_down_exps.exp_bytes);
            HostViewBuffer h_gt_v(fdev,
                                  const_cast<uint8_t*>(stream_nvfp4 ? lw.host_moe_gate_exps.data : lw.host_moe_up_exps.data),
                                  static_cast<std::size_t>(E) * (stream_nvfp4 ? lw.host_moe_gate_exps.exp_bytes : lw.host_moe_up_exps.exp_bytes));

            static thread_local std::vector<int32_t> sl_ids;
            static thread_local std::vector<float> sl_w;
            bool uma_ok = true;
            for (uint32_t k_off = 0u; k_off < uma_max_k; k_off += k_slice) {
                const uint32_t k_take = std::min<uint32_t>(k_slice, uma_max_k - k_off);
                const int32_t* ids_src = uma_ids_all.data();
                const float* w_src = uma_w_all.data();
                if (k_take != uma_max_k) {
                    sl_ids.assign(static_cast<std::size_t>(seq_q) * k_take, -1);
                    sl_w.assign(static_cast<std::size_t>(seq_q) * k_take, 0.0f);
                    for (uint32_t t = 0u; t < seq_q; ++t) {
                        for (uint32_t j = 0u; j < k_take; ++j) {
                            sl_ids[static_cast<std::size_t>(t) * k_take + j] =
                                uma_ids_all[static_cast<std::size_t>(t) * uma_max_k + k_off + j];
                            sl_w[static_cast<std::size_t>(t) * k_take + j] =
                                uma_w_all[static_cast<std::size_t>(t) * uma_max_k + k_off + j];
                        }
                    }
                    ids_src = sl_ids.data();
                    w_src = sl_w.data();
                }
                const std::size_t id_b = static_cast<std::size_t>(seq_q) * k_take * sizeof(int32_t);
                const std::size_t w_b  = static_cast<std::size_t>(seq_q) * k_take * sizeof(float);
                auto ids_or = ensure_scratch(fdev, fsc.moe_stream_ids[0], id_b);
                auto w_or   = ensure_scratch(fdev, fsc.moe_stream_w[0], w_b);
                if (!ids_or || !w_or ||
                    !fdev.copy_to_device_async(fs, **ids_or, 0, ids_src, id_b).is_ok() ||
                    !fdev.copy_to_device_async(fs, **w_or, 0, w_src, w_b).is_ok()) {
                    uma_ok = false;
                    break;
                }
                const MoeFusedParams mp_uma{
                    .M = seq_q, .H = lat_dim, .FF = ff_dim,
                    .num_experts = E, .top_k = k_take,
                    .norm_topk_prob = false, .gelu = stream_nvfp4 ? cfg_.use_gelu : false,
                    .gate_dtype = uma_dt, .up_dtype = uma_dt, .down_dtype = uma_dt,
                    .non_gated = !stream_nvfp4, .relu_clamp = stream_nvfp4 ? 0.0f : cap,
                    .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                    .preselected_topk = true,
                    .accumulate_out = (gpu_launched || k_off > 0u),
                };
                if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                           stream_nvfp4 ? h_gt_v : h_up_v, h_up_v, h_dn_v,
                                           exp_out_buf, mp_uma,
                                           nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                    uma_ok = false;
                    break;
                }
            }
            if (uma_ok) {
                gpu_launched = true;
                host_ran_on_gpu = true;
            }
        }
    }

    const uint32_t min_tile_seq = fdev.info().unified_memory ? 32u : 64u;
    if (!host_ran_on_gpu && n_host > 0u && seq_q >= min_tile_seq && (stream_mxfp4 || stream_nvfp4) && !disable_stream_prefill &&
        fdev.info().kind != DeviceKind::Cpu) {
        constexpr uint32_t kTileExps = 12u;
        const std::size_t gt_eb = stream_nvfp4 ? lw.host_moe_gate_exps.exp_bytes : 0u;
        const std::size_t up_eb = lw.host_moe_up_exps.exp_bytes;
        const std::size_t dn_eb = lw.host_moe_down_exps.exp_bytes;
        const std::size_t tile_gt_bytes = static_cast<std::size_t>(kTileExps) * gt_eb;
        const std::size_t tile_up_bytes = static_cast<std::size_t>(kTileExps) * up_eb;
        const std::size_t tile_dn_bytes = static_cast<std::size_t>(kTileExps) * dn_eb;
        bool alloc_ok = true;
        for (int b = 0; b < 2; ++b) {
            if ((stream_nvfp4 && !ensure_scratch(fdev, fsc.moe_stream_gate[b], tile_gt_bytes)) ||
                !ensure_scratch(fdev, fsc.moe_stream_up[b], tile_up_bytes) ||
                !ensure_scratch(fdev, fsc.moe_stream_dn[b], tile_dn_bytes)) {
                alloc_ok = false;
                break;
            }
            if (!(host_is_full_ram && ram_full_pinned_)) {
                if (stream_nvfp4 &&
                    (!fsc.moe_stream_pin_gate[b] || fsc.moe_stream_pin_gate[b]->size_bytes() < tile_gt_bytes)) {
                    auto pg = fdev.allocate(tile_gt_bytes, MemDomain::HostPinned);
                    if (!pg || !(*pg)->host_ptr()) { alloc_ok = false; break; }
                    fsc.moe_stream_pin_gate[b] = std::move(*pg);
                }
                if (!fsc.moe_stream_pin_up[b] || fsc.moe_stream_pin_up[b]->size_bytes() < tile_up_bytes) {
                    auto pu = fdev.allocate(tile_up_bytes, MemDomain::HostPinned);
                    if (!pu || !(*pu)->host_ptr()) { alloc_ok = false; break; }
                    fsc.moe_stream_pin_up[b] = std::move(*pu);
                }
                if (!fsc.moe_stream_pin_dn[b] || fsc.moe_stream_pin_dn[b]->size_bytes() < tile_dn_bytes) {
                    auto pd = fdev.allocate(tile_dn_bytes, MemDomain::HostPinned);
                    if (!pd || !(*pd)->host_ptr()) { alloc_ok = false; break; }
                    fsc.moe_stream_pin_dn[b] = std::move(*pd);
                }
            }
        }
        const DType tile_dt = stream_nvfp4 ? DType::NVFP4 : DType::MXFP4;
        if (alloc_ok && host_is_full_ram && ram_full_pinned_) {
            // Ultra-fast Zero-Copy Missed-Only PCIe Streaming + CPU/GPU Hybrid Co-Execution (Regime 2 pinned RAM!):
            // Streams densest missed experts over PCIe to RTX 5080 MXFP4/NVFP4 Tensor Cores while the host CPU (AVX-VNNI)
            // computes the sparsest ~35% of missed experts concurrently using the unused DDR5 bandwidth!
            struct TokW { uint32_t tok; float w; };
            std::vector<std::vector<TokW>> by_exp(E);
            std::vector<uint32_t> active_eids;
            active_eids.reserve(std::min<uint32_t>(E, n_host));
            for (const auto& hi : host_items) {
                if (by_exp[hi.eid].empty()) active_eids.push_back(hi.eid);
                by_exp[hi.eid].push_back({hi.tok, hi.w});
            }

            static const int cpu_prefill_pct = []() {
                if (const char* d = std::getenv("SI_DISABLE_HYBRID_PREFILL"); d && d[0] == '1') return 0;
                if (const char* v = std::getenv("SI_CPU_PREFILL_PCT")) {
                    const int p = std::atoi(v);
                    return std::max(0, std::min(60, p));
                }
                return (std::thread::hardware_concurrency() >= 10u) ? 35 : 25;
            }();
            std::vector<uint32_t> cpu_eids;
            std::vector<uint32_t> gpu_eids;
            const uint32_t min_hybrid_exps = stream_nvfp4 ? 16u : 32u;
            const uint32_t min_hybrid_seq  = stream_nvfp4 ? 128u : 512u;
            const bool explicit_pct = (std::getenv("SI_CPU_PREFILL_PCT") != nullptr);
            if (cpu_prefill_pct > 0 && seq_q >= min_hybrid_seq && active_eids.size() >= min_hybrid_exps && moe_pool.num_threads() >= 4u) {
                std::sort(active_eids.begin(), active_eids.end(), [&](uint32_t a, uint32_t b) {
                    return by_exp[a].size() < by_exp[b].size();
                });
                std::size_t n_cpu = (active_eids.size() * static_cast<std::size_t>(stream_nvfp4 && !explicit_pct ? std::min(cpu_prefill_pct, 20) : cpu_prefill_pct)) / 100u;
                if (stream_nvfp4 && !explicit_pct) {
                    // Dense gated GeGLU/SiLU has 3 full matrices (no ReLU^2 sparsity): only offload truly sparse
                    // tail experts (<= 12 tokens) to CPU AVX-VNNI so CPU never stalls GPU PCIe streaming!
                    std::size_t cap_cpu = 0u;
                    while (cap_cpu < n_cpu && by_exp[active_eids[cap_cpu]].size() <= 12u) ++cap_cpu;
                    n_cpu = cap_cpu;
                } else if (stream_mxfp4 && !explicit_pct) {
                    // Balance CPU AVX-VNNI work against GPU PCIe streaming on large diverse chunks (M=3600..6144)
                    // so cpu_thr.join() never stalls behind the GPU PCIe stream, while preserving full 35% on
                    // sparser/skewed prompts.
                    std::size_t cap_cpu = 0u;
                    std::size_t cum_pairs = 0u;
                    const std::size_t n_act = active_eids.size();
                    while (cap_cpu < n_cpu) {
                        const std::size_t tok_cnt_e = by_exp[active_eids[cap_cpu]].size();
                        const std::size_t rem_gpu_exps = n_act - (cap_cpu + 1u);
                        if (tok_cnt_e > 24u || (cum_pairs + tok_cnt_e) > rem_gpu_exps * 3u) break;
                        cum_pairs += tok_cnt_e;
                        ++cap_cpu;
                    }
                    n_cpu = cap_cpu;
                }
                cpu_eids.assign(active_eids.begin(), active_eids.begin() + static_cast<std::ptrdiff_t>(n_cpu));
                gpu_eids.assign(active_eids.begin() + static_cast<std::ptrdiff_t>(n_cpu), active_eids.end());
                std::sort(gpu_eids.begin(), gpu_eids.end()); // Coalesce contiguous PCIe DMA runs!
            } else {
                gpu_eids = std::move(active_eids);
                std::sort(gpu_eids.begin(), gpu_eids.end());
            }

            // Launch CPU sparse-expert Q8_1 quantization + AVX-VNNI execution concurrently BEFORE GPU tile prep/submission
            // so host P-cores overlap tile metadata prep, PCIe DMA, AND Blackwell Tensor Core MMA from t=0!
            std::vector<float> cpu_out_h;
            std::thread cpu_thr;
            if (!cpu_eids.empty()) {
                cpu_out_h.assign(static_cast<std::size_t>(seq_q) * lat_dim, 0.0f);
                cpu_thr = std::thread([&]() {
                    const std::size_t x_q8_blocks = static_cast<std::size_t>(nb_lat);
                    std::vector<BlockQ8_1> x_q8_all(static_cast<std::size_t>(seq_q) * x_q8_blocks);
                    moe_pool.parallel_for(seq_q, [&](std::size_t b, std::size_t e) {
                        for (std::size_t t_i = b; t_i < e; ++t_i) {
                            const float* xrow = latent_host + t_i * lat_dim;
                            BlockQ8_1* qrow = x_q8_all.data() + t_i * x_q8_blocks;
                            for (uint32_t u = 0u; u < nb_lat; ++u) quantize_32_to_q8_1(xrow + u * 32u, qrow[u]);
                        }
                    });
                    const std::size_t gt_rb = stream_nvfp4 ? lw.host_moe_gate_exps.row_bytes : 0u;
                    const std::size_t up_rb = lw.host_moe_up_exps.row_bytes;
                    const std::size_t dn_rb = lw.host_moe_down_exps.row_bytes;
                    const std::size_t ff_q8_blocks = static_cast<std::size_t>(ff_dim >> 5u);
                    const bool use_gelu = cfg_.use_gelu;
                    std::mutex out_merge_mu;
                    moe_pool.parallel_for(cpu_eids.size(), [&](std::size_t eb, std::size_t ee) {
                        std::vector<float> act_f32;
                        std::vector<BlockQ8_1> act_q8;
                        std::vector<float> local_o;
                        for (std::size_t ci = eb; ci < ee; ++ci) {
                            const uint32_t eid = cpu_eids[ci];
                            const auto& toks = by_exp[eid];
                            const std::size_t nt = toks.size();
                            if (nt == 0u) continue;
                            const uint8_t* up_base = lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * up_eb;
                            const uint8_t* dn_base = lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * dn_eb;
                            act_f32.resize(nt * ff_dim);
                            act_q8.resize(nt * ff_q8_blocks);
                            local_o.resize(nt * lat_dim);

                            if (stream_nvfp4) {
                                const uint8_t* gt_base = lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * gt_eb;
                                for (uint32_t n = 0u; n < ff_dim; n += 4u) {
                                    const uint8_t* g0 = gt_base + static_cast<std::size_t>(n) * gt_rb;
                                    const uint8_t* u0 = up_base + static_cast<std::size_t>(n) * up_rb;
                                    for (std::size_t ti0 = 0u; ti0 < nt; ti0 += 4u) {
                                        const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(4u, nt - ti0));
                                        const BlockQ8_1* x_ptrs[4];
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            x_ptrs[m] = x_q8_all.data() + static_cast<std::size_t>(toks[ti0 + m].tok) * x_q8_blocks;
                                        }
                                        float g44[4][4], u44[4][4];
                                        vec_dot_nvfp4_q8_1_4x4(x_ptrs, mc, g0, g0 + gt_rb, g0 + 2u * gt_rb, g0 + 3u * gt_rb, lat_dim, g44);
                                        vec_dot_nvfp4_q8_1_4x4(x_ptrs, mc, u0, u0 + up_rb, u0 + 2u * up_rb, u0 + 3u * up_rb, lat_dim, u44);
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            float* dst = act_f32.data() + (ti0 + m) * ff_dim + n;
                                            for (int j = 0; j < 4; ++j) {
                                                const float gv = g44[m][j];
                                                if (use_gelu) {
                                                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                                                    dst[j] = 0.5f * gv * (1.0f + std::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * u44[m][j];
                                                } else {
                                                    dst[j] = (gv / (1.0f + std::exp(-gv))) * u44[m][j];
                                                }
                                            }
                                        }
                                    }
                                }
                                for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                    const float* arow = act_f32.data() + ti_k * ff_dim;
                                    BlockQ8_1* aqrow = act_q8.data() + ti_k * ff_q8_blocks;
                                    for (uint32_t u = 0u; u < nb_ff; ++u) quantize_32_to_q8_1(arow + u * 32u, aqrow[u]);
                                }
                                for (uint32_t d = 0u; d < lat_dim; d += 4u) {
                                    const uint8_t* d0 = dn_base + static_cast<std::size_t>(d) * dn_rb;
                                    for (std::size_t ti0 = 0u; ti0 < nt; ti0 += 4u) {
                                        const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(4u, nt - ti0));
                                        const BlockQ8_1* a_ptrs[4];
                                        for (uint32_t m = 0u; m < mc; ++m) a_ptrs[m] = act_q8.data() + (ti0 + m) * ff_q8_blocks;
                                        float o44[4][4];
                                        vec_dot_nvfp4_q8_1_4x4(a_ptrs, mc, d0, d0 + dn_rb, d0 + 2u * dn_rb, d0 + 3u * dn_rb, ff_dim, o44);
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            const float w = toks[ti0 + m].w;
                                            float* dst = local_o.data() + (ti0 + m) * lat_dim + d;
                                            dst[0] = o44[m][0] * w; dst[1] = o44[m][1] * w;
                                            dst[2] = o44[m][2] * w; dst[3] = o44[m][3] * w;
                                        }
                                    }
                                }
                            } else {
                                for (uint32_t n = 0u; n < ff_dim; n += 4u) {
                                    const uint8_t* r0 = up_base + static_cast<std::size_t>(n + 0u) * up_rb;
                                    const uint8_t* r1 = up_base + static_cast<std::size_t>(n + 1u) * up_rb;
                                    const uint8_t* r2 = up_base + static_cast<std::size_t>(n + 2u) * up_rb;
                                    const uint8_t* r3 = up_base + static_cast<std::size_t>(n + 3u) * up_rb;
                                    for (std::size_t ti0 = 0u; ti0 < nt; ti0 += 4u) {
                                        const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(4u, nt - ti0));
                                        const BlockQ8_1* x_ptrs[4];
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            x_ptrs[m] = x_q8_all.data() + static_cast<std::size_t>(toks[ti0 + m].tok) * x_q8_blocks;
                                        }
                                        float o44[4][4];
                                        vec_dot_mxfp4_q8_1_4x4(x_ptrs, mc, r0, r1, r2, r3, lat_dim, o44);
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            float* dst = act_f32.data() + (ti0 + m) * ff_dim + n;
                                            for (int j = 0; j < 4; ++j) {
                                                dst[j] = apply_act(o44[m][j]);
                                            }
                                        }
                                    }
                                }
                                // Keep sparse_x4 on relu^2 down_proj (~80% zero blocks/token!) while using 4x4 on dense up_proj.
                                thread_local std::vector<uint16_t> act_nz_blks;
                                thread_local std::vector<uint32_t> act_nz_cnt;
                                if (act_nz_blks.size() < nt * nb_ff) act_nz_blks.resize(nt * nb_ff);
                                if (act_nz_cnt.size() < nt) act_nz_cnt.resize(nt);
                                for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                    const float* arow = act_f32.data() + ti_k * ff_dim;
                                    BlockQ8_1* aqrow = act_q8.data() + ti_k * ff_q8_blocks;
                                    uint16_t* nzb = act_nz_blks.data() + ti_k * nb_ff;
                                    uint32_t cnt = 0u;
                                    for (uint32_t u = 0u; u < nb_ff; ++u) {
                                        quantize_32_to_q8_1(arow + u * 32u, aqrow[u]);
                                        if (aqrow[u].d != 0.0f) nzb[cnt++] = static_cast<uint16_t>(u);
                                    }
                                    act_nz_cnt[ti_k] = cnt;
                                }
                                for (uint32_t d = 0u; d < lat_dim; d += 4u) {
                                    const uint8_t* r0 = dn_base + static_cast<std::size_t>(d + 0u) * dn_rb;
                                    const uint8_t* r1 = dn_base + static_cast<std::size_t>(d + 1u) * dn_rb;
                                    const uint8_t* r2 = dn_base + static_cast<std::size_t>(d + 2u) * dn_rb;
                                    const uint8_t* r3 = dn_base + static_cast<std::size_t>(d + 3u) * dn_rb;
                                    for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                        const uint32_t n_act = act_nz_cnt[ti_k];
                                        float* dst = local_o.data() + ti_k * lat_dim + d;
                                        if (n_act == 0u) {
                                            dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
                                            continue;
                                        }
                                        float o4[4];
                                        vec_dot_mxfp4_q8_1_sparse_x4(act_q8.data() + ti_k * ff_q8_blocks,
                                                                     act_nz_blks.data() + ti_k * nb_ff,
                                                                     n_act, r0, r1, r2, r3, o4);
                                        const float w = toks[ti_k].w;
                                        dst[0] = o4[0] * w; dst[1] = o4[1] * w;
                                        dst[2] = o4[2] * w; dst[3] = o4[3] * w;
                                    }
                                }
                            }
                            std::lock_guard<std::mutex> lk(out_merge_mu);
                            for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                float* gdst = cpu_out_h.data() + static_cast<std::size_t>(toks[ti_k].tok) * lat_dim;
                                const float* lsrc = local_o.data() + ti_k * lat_dim;
                                for (uint32_t d = 0u; d < lat_dim; ++d) gdst[d] += lsrc[d];
                            }
                        }
                    });
                });
            }

            // Precompute tile_max_k per tile & stage ALL tile_ids/tile_w in ONE HostPinned buffer!
            const std::size_t n_tiles = (gpu_eids.size() + kTileExps - 1u) / kTileExps;
            std::vector<uint32_t> tile_k(n_tiles, 0u);
            std::vector<uint32_t> tok_cnt(seq_q, 0u);
            std::size_t total_meta_bytes = 0u;
            for (std::size_t ti = 0u; ti < n_tiles; ++ti) {
                const std::size_t e_beg = ti * kTileExps;
                const uint32_t cnt = static_cast<uint32_t>(std::min<std::size_t>(kTileExps, gpu_eids.size() - e_beg));
                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                uint32_t mk = 0u;
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[gpu_eids[e_beg + li]]) {
                        const uint32_t c = ++tok_cnt[tw.tok];
                        if (c > mk) mk = c;
                    }
                }
                tile_k[ti] = mk;
                const std::size_t nb = static_cast<std::size_t>(seq_q) * mk * sizeof(int32_t);
                total_meta_bytes += ((nb + 63u) & ~std::size_t{63u}) * 2u;
            }
            if (total_meta_bytes > 0u &&
                (!fsc.moe_stream_pin_meta || fsc.moe_stream_pin_meta->size_bytes() < total_meta_bytes)) {
                auto pm = fdev.allocate(total_meta_bytes, MemDomain::HostPinned);
                if (pm && (*pm)->host_ptr()) fsc.moe_stream_pin_meta = std::move(*pm);
            }
            uint8_t* pin_meta_base = (fsc.moe_stream_pin_meta && fsc.moe_stream_pin_meta->size_bytes() >= total_meta_bytes)
                                         ? static_cast<uint8_t*>(fsc.moe_stream_pin_meta->host_ptr())
                                         : nullptr;
            std::vector<uint8_t> fallback_meta;
            if (!pin_meta_base && total_meta_bytes > 0u) {
                fallback_meta.resize(total_meta_bytes);
                pin_meta_base = fallback_meta.data();
            }
            std::size_t meta_off = 0u;
            bool all_tiles_ok = true;
            for (std::size_t ti = 0u; ti < n_tiles; ++ti) {
                const uint32_t tile_max_k = tile_k[ti];
                if (tile_max_k == 0u) continue;
                const int bank = static_cast<int>(ti & 1u);
                const std::size_t e_beg = ti * kTileExps;
                const uint32_t cnt = static_cast<uint32_t>(std::min<std::size_t>(kTileExps, gpu_eids.size() - e_beg));

                const std::size_t n_elems = static_cast<std::size_t>(seq_q) * tile_max_k;
                const std::size_t id_b = n_elems * sizeof(int32_t);
                const std::size_t w_b  = n_elems * sizeof(float);
                const std::size_t stride_b = (id_b + 63u) & ~std::size_t{63u};
                auto* tile_ids = reinterpret_cast<int32_t*>(pin_meta_base + meta_off);
                meta_off += stride_b;
                auto* tile_w   = reinterpret_cast<float*>(pin_meta_base + meta_off);
                meta_off += stride_b;
                std::memset(tile_ids, 0xFF, id_b);
                std::memset(tile_w,   0x00, w_b);
                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[gpu_eids[e_beg + li]]) {
                        const uint32_t slot = tok_cnt[tw.tok]++;
                        tile_ids[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = static_cast<int32_t>(li);
                        tile_w[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = tw.w;
                    }
                }
                if (ti >= 2u) {
                    if (!fdev.wait_compute_event_on_bg(static_cast<uint32_t>(bank)).is_ok()) {
                        all_tiles_ok = false;
                        break;
                    }
                }
                for (uint32_t li = 0u; li < cnt; ) {
                    uint32_t run = 1u;
                    while (li + run < cnt && gpu_eids[e_beg + li + run] == gpu_eids[e_beg + li] + run) {
                        ++run;
                    }
                    const uint32_t eid0 = gpu_eids[e_beg + li];
                    if ((stream_nvfp4 &&
                         !fdev.copy_to_device_bg_async(*fsc.moe_stream_gate[bank], static_cast<std::size_t>(li) * gt_eb,
                                                       lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid0) * gt_eb,
                                                       static_cast<std::size_t>(run) * gt_eb, static_cast<uint32_t>(bank), true).is_ok()) ||
                        !fdev.copy_to_device_bg_async(*fsc.moe_stream_up[bank], static_cast<std::size_t>(li) * up_eb,
                                                      lw.host_moe_up_exps.data + static_cast<std::size_t>(eid0) * up_eb,
                                                      static_cast<std::size_t>(run) * up_eb, static_cast<uint32_t>(bank), true).is_ok() ||
                        !fdev.copy_to_device_bg_async(*fsc.moe_stream_dn[bank], static_cast<std::size_t>(li) * dn_eb,
                                                      lw.host_moe_down_exps.data + static_cast<std::size_t>(eid0) * dn_eb,
                                                      static_cast<std::size_t>(run) * dn_eb, static_cast<uint32_t>(bank), true).is_ok()) {
                        all_tiles_ok = false;
                        break;
                    }
                    li += run;
                }
                auto ids_or = ensure_scratch(fdev, fsc.moe_stream_ids[bank], id_b);
                auto w_or   = ensure_scratch(fdev, fsc.moe_stream_w[bank], w_b);
                if (!all_tiles_ok || !ids_or || !w_or ||
                    !fdev.copy_to_device_async(fs, **ids_or, 0, tile_ids, id_b).is_ok() ||
                    !fdev.copy_to_device_async(fs, **w_or, 0, tile_w, w_b).is_ok() ||
                    !fdev.wait_bg_copy_on_stream(fs, static_cast<uint32_t>(bank)).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }
                const MoeFusedParams mp_tile{
                    .M = seq_q, .H = lat_dim, .FF = ff_dim,
                    .num_experts = cnt, .top_k = tile_max_k,
                    .norm_topk_prob = false, .gelu = stream_nvfp4 ? cfg_.use_gelu : false,
                    .gate_dtype = tile_dt, .up_dtype = tile_dt, .down_dtype = tile_dt,
                    .non_gated = !stream_nvfp4, .relu_clamp = stream_nvfp4 ? 0.0f : cap,
                    .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                    .preselected_topk = true,
                    .accumulate_out = (gpu_launched || ti > 0u),
                };
                if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                           *(stream_nvfp4 ? fsc.moe_stream_gate[bank] : fsc.moe_stream_up[bank]),
                                           *fsc.moe_stream_up[bank],
                                           *fsc.moe_stream_dn[bank], exp_out_buf, mp_tile,
                                           nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok() ||
                    !fdev.record_compute_event(fs, static_cast<uint32_t>(bank)).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }
            }
            if (cpu_thr.joinable()) cpu_thr.join();
            if (all_tiles_ok) {
                if (!(st = fs.synchronize())) return st;
                if (!cpu_eids.empty()) {
                    auto add_tmp_or = ensure_scratch(fdev, fsc.moe_stream_w[0], cpu_out_h.size() * sizeof(float));
                    if (!add_tmp_or) return add_tmp_or.status();
                    if (!(st = fdev.copy_to_device(**add_tmp_or, 0, cpu_out_h.data(), cpu_out_h.size() * sizeof(float)))) return st;
                    if (gpu_launched || n_tiles > 0u) {
                        if (!(st = fdev.op_add(fs, exp_out_buf, **add_tmp_or, exp_out_buf,
                                               {.count = seq_q * lat_dim}))) return st;
                    } else {
                        if (!(st = fdev.copy_buffer(fs, **add_tmp_or, 0, exp_out_buf, 0, cpu_out_h.size() * sizeof(float)))) return st;
                    }
                }
                gpu_launched = true;
                host_ran_on_gpu = true;
            }
        } else if (alloc_ok) {
            struct TokW { uint32_t tok; float w; };
            std::vector<std::vector<TokW>> by_exp(E);
            std::vector<const uint8_t*> exp_gt_p(E, nullptr);
            std::vector<const uint8_t*> exp_up_p(E, nullptr);
            std::vector<const uint8_t*> exp_dn_p(E, nullptr);
            std::vector<uint32_t> active_eids;
            active_eids.reserve(std::min<uint32_t>(E, n_host));
            for (const auto& hi : host_items) {
                if (by_exp[hi.eid].empty()) {
                    active_eids.push_back(hi.eid);
                    exp_gt_p[hi.eid] = hi.gate_ptr;
                    exp_up_p[hi.eid] = hi.up_ptr;
                    exp_dn_p[hi.eid] = hi.dn_ptr;
                }
                by_exp[hi.eid].push_back({hi.tok, hi.w});
            }

            std::vector<uint32_t> tok_cnt(seq_q, 0u);
            std::vector<int32_t> tile_ids;
            std::vector<float> tile_w;
            bool all_tiles_ok = true;
            const std::size_t n_tiles = (active_eids.size() + kTileExps - 1u) / kTileExps;
            for (std::size_t ti = 0u; ti < n_tiles; ++ti) {
                const int bank = static_cast<int>(ti & 1u);
                const std::size_t e_beg = ti * kTileExps;
                const uint32_t cnt = static_cast<uint32_t>(std::min<std::size_t>(kTileExps, active_eids.size() - e_beg));

                auto* pin_gt = stream_nvfp4 ? static_cast<uint8_t*>(fsc.moe_stream_pin_gate[bank]->host_ptr()) : nullptr;
                auto* pin_up = static_cast<uint8_t*>(fsc.moe_stream_pin_up[bank]->host_ptr());
                auto* pin_dn = static_cast<uint8_t*>(fsc.moe_stream_pin_dn[bank]->host_ptr());
                const std::size_t mats_per_e = stream_nvfp4 ? 3u : 2u;
                moe_pool.parallel_for(cnt * mats_per_e, [&](std::size_t b, std::size_t e) {
                    for (std::size_t idx = b; idx < e; ++idx) {
                        const uint32_t li = static_cast<uint32_t>(idx / mats_per_e);
                        const uint32_t which = static_cast<uint32_t>(idx % mats_per_e);
                        const uint32_t eid = active_eids[e_beg + li];
                        if (which == 0u) {
                            std::memcpy(pin_up + static_cast<std::size_t>(li) * up_eb, exp_up_p[eid], up_eb);
                        } else if (which == 1u) {
                            std::memcpy(pin_dn + static_cast<std::size_t>(li) * dn_eb, exp_dn_p[eid], dn_eb);
                        } else {
                            std::memcpy(pin_gt + static_cast<std::size_t>(li) * gt_eb, exp_gt_p[eid], gt_eb);
                        }
                    }
                });

                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                uint32_t tile_max_k = 0u;
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[active_eids[e_beg + li]]) {
                        const uint32_t c = ++tok_cnt[tw.tok];
                        if (c > tile_max_k) tile_max_k = c;
                    }
                }
                if (tile_max_k == 0u) continue;
                tile_ids.assign(static_cast<std::size_t>(seq_q) * tile_max_k, -1);
                tile_w.assign(static_cast<std::size_t>(seq_q) * tile_max_k, 0.0f);
                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[active_eids[e_beg + li]]) {
                        const uint32_t slot = tok_cnt[tw.tok]++;
                        tile_ids[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = static_cast<int32_t>(li);
                        tile_w[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = tw.w;
                    }
                }

                if (ti >= 2u) {
                    if (!(st = fs.synchronize())) { all_tiles_ok = false; break; }
                }
                if ((stream_nvfp4 &&
                     !fdev.copy_to_device_bg(*fsc.moe_stream_gate[bank], 0, pin_gt, static_cast<std::size_t>(cnt) * gt_eb, true).is_ok()) ||
                    !fdev.copy_to_device_bg(*fsc.moe_stream_up[bank], 0, pin_up, static_cast<std::size_t>(cnt) * up_eb, true).is_ok() ||
                    !fdev.copy_to_device_bg(*fsc.moe_stream_dn[bank], 0, pin_dn, static_cast<std::size_t>(cnt) * dn_eb, true).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }

                const std::size_t id_b = tile_ids.size() * sizeof(int32_t);
                const std::size_t w_b  = tile_w.size() * sizeof(float);
                auto ids_or = ensure_scratch(fdev, fsc.moe_stream_ids[bank], id_b);
                auto w_or   = ensure_scratch(fdev, fsc.moe_stream_w[bank], w_b);
                if (!ids_or || !w_or ||
                    !fdev.copy_to_device(**ids_or, 0, tile_ids.data(), id_b).is_ok() ||
                    !fdev.copy_to_device(**w_or, 0, tile_w.data(), w_b).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }

                const MoeFusedParams mp_tile{
                    .M = seq_q, .H = lat_dim, .FF = ff_dim,
                    .num_experts = cnt, .top_k = tile_max_k,
                    .norm_topk_prob = false, .gelu = stream_nvfp4 ? cfg_.use_gelu : false,
                    .gate_dtype = tile_dt, .up_dtype = tile_dt, .down_dtype = tile_dt,
                    .non_gated = !stream_nvfp4, .relu_clamp = stream_nvfp4 ? 0.0f : cap,
                    .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                    .preselected_topk = true,
                    .accumulate_out = (gpu_launched || ti > 0u),
                };
                if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                           *(stream_nvfp4 ? fsc.moe_stream_gate[bank] : fsc.moe_stream_up[bank]),
                                           *fsc.moe_stream_up[bank],
                                           *fsc.moe_stream_dn[bank], exp_out_buf, mp_tile,
                                           nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }
            }
            if (all_tiles_ok) {
                if (!(st = fs.synchronize())) return st;
                gpu_launched = true;
                host_ran_on_gpu = true;
            }
        }
    }

    if (n_host > 0u && !host_ran_on_gpu && !mxfp4_fast_path) {
        // High-bandwidth 4-row blocked SIMD path for ALL gated & non-gated MoE dtypes (Q8_0, Q4_K, Q6_K, Q4_0, NVFP4, MXFP8, BF16, F16)!
        const DType gt_dt = lw.host_moe_gate_exps.dtype;
        const DType up_dt = lw.host_moe_up_exps.dtype;
        const DType dn_dt = lw.host_moe_down_exps.dtype;
        const std::size_t gt_rb = lw.host_moe_gate_exps.row_bytes;
        const std::size_t up_rb = lw.host_moe_up_exps.row_bytes;
        const std::size_t dn_rb = lw.host_moe_down_exps.row_bytes;
        const bool use_gelu = cfg_.use_gelu;
        const HostDispatchItem* h_ptr = host_items.data();

        auto is_q8_dt = [](DType dt) noexcept {
            return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q6_K;
        };
        auto is_f32x4_dt = [](DType dt) noexcept {
            return dt == DType::MXFP8 || dt == DType::NVFP4_SPLIT || dt == DType::NVFP4 ||
                   dt == DType::BF16 || dt == DType::F16;
        };
        const bool s1_q8 = is_q8_dt(up_dt) && (!is_gated || is_q8_dt(gt_dt)) &&
                           (lat_dim % dtype_block_elements(up_dt) == 0u) &&
                           (!is_gated || (lat_dim % dtype_block_elements(gt_dt) == 0u)) &&
                           ((lat_dim & 31u) == 0u) && ((ff_dim & 3u) == 0u);
        const bool s2_q8 = is_q8_dt(dn_dt) && (ff_dim % dtype_block_elements(dn_dt) == 0u) &&
                           ((ff_dim & 31u) == 0u) && ((lat_dim & 3u) == 0u);
        const bool s1_f32x4 = !s1_q8 && is_f32x4_dt(up_dt) && (!is_gated || is_f32x4_dt(gt_dt)) && ((ff_dim & 3u) == 0u);
        const bool s2_f32x4 = !s2_q8 && is_f32x4_dt(dn_dt) && ((lat_dim & 3u) == 0u);

        struct SpinGuard {
            ThreadPool& p;
            bool on;
            SpinGuard(ThreadPool& tp, bool enable) : p(tp), on(enable) { if (on) p.set_active_spin(true); }
            ~SpinGuard() { if (on) p.set_active_spin(false); }
        } moe_spin(moe_pool, host_is_full_ram);

        if (s1_q8) {
            lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
            for (uint32_t t = 0; t < seq_q; ++t) {
                quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                                  lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
            }
        }
        const BlockQ8_1* lat_q8_ptr = lat_q8.data();

        static thread_local std::vector<float> act_f32;
        act_f32.resize(static_cast<std::size_t>(n_host) * ff_dim);
        float* act_ptr = act_f32.data();
        BlockQ8_1* act_q8_ptr = nullptr;
        if (s2_q8) {
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            act_q8_ptr = act_q8.data();
        }

        const bool nvfp4_q8_fast = is_gated && gt_dt == DType::NVFP4 && up_dt == DType::NVFP4 &&
                                   dn_dt == DType::NVFP4 && (lat_dim & 63u) == 0u && (ff_dim & 63u) == 0u;
        if (nvfp4_q8_fast) {
            lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
            for (uint32_t t = 0; t < seq_q; ++t) {
                quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                                  lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
            }
            const BlockQ8_1* nv_lat_q8 = lat_q8.data();
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            BlockQ8_1* nv_act_q8 = act_q8.data();
            const std::size_t total_blocks = static_cast<std::size_t>(n_host) * nb_ff;
            moe_pool.parallel_for(total_blocks, [&](std::size_t b, std::size_t e) {
                float tmp32[32];
                for (std::size_t bi = b; bi < e; ++bi) {
                    const uint32_t k = static_cast<uint32_t>(bi / nb_ff);
                    const uint32_t blk = static_cast<uint32_t>(bi % nb_ff);
                    const auto& hi = h_ptr[k];
                    const BlockQ8_1* xq = nv_lat_q8 + static_cast<std::size_t>(hi.tok) * nb_lat;
                    const uint8_t* g_base = hi.gate_ptr + static_cast<std::size_t>(blk * 32u) * gt_rb;
                    const uint8_t* u_base = hi.up_ptr   + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* g0 = g_base + static_cast<std::size_t>(j) * gt_rb;
                        const uint8_t* u0 = u_base + static_cast<std::size_t>(j) * up_rb;
                        float g4[4], u4[4];
                        vec_dot_nvfp4_q8_1_x4(xq, g0, g0 + gt_rb, g0 + 2u * gt_rb, g0 + 3u * gt_rb, lat_dim, g4);
                        vec_dot_nvfp4_q8_1_x4(xq, u0, u0 + up_rb, u0 + 2u * up_rb, u0 + 3u * up_rb, lat_dim, u4);
                        for (uint32_t q = 0; q < 4u; ++q) {
                            const float gv = g4[q];
                            if (use_gelu) {
                                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                                tmp32[j + q] = 0.5f * gv * (1.0f + std::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * u4[q];
                            } else {
                                tmp32[j + q] = (gv / (1.0f + std::exp(-gv))) * u4[q];
                            }
                        }
                    }
                    quantize_32_to_q8_1(tmp32, nv_act_q8[bi]);
                }
            });
            std::memset(host_out_ptr, 0, exp_bytes_tok);
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (uint32_t k = 0; k < n_host; ++k) {
                    const auto& hi = h_ptr[k];
                    const float w = hi.w;
                    const BlockQ8_1* aq = nv_act_q8 + static_cast<std::size_t>(k) * nb_ff;
                    float* dst_tok = host_out_ptr + static_cast<std::size_t>(hi.tok) * lat_dim;
                    for (std::size_t g = bg; g < eg; ++g) {
                        const std::size_t r = g << 2u;
                        const uint8_t* d0 = hi.dn_ptr + r * dn_rb;
                        float d4[4];
                        vec_dot_nvfp4_q8_1_x4(aq, d0, d0 + dn_rb, d0 + 2u * dn_rb, d0 + 3u * dn_rb, ff_dim, d4);
                        dst_tok[r + 0u] += w * d4[0];
                        dst_tok[r + 1u] += w * d4[1];
                        dst_tok[r + 2u] += w * d4[2];
                        dst_tok[r + 3u] += w * d4[3];
                    }
                }
            });
        } else {
        // Stage 1: 4-row blocked gate + up + activation (fused Q8_1 quantization when s2_q8!)
        if (s1_q8 || s1_f32x4) {
            const uint32_t ff_grp = ff_dim >> 2u;
            moe_pool.parallel_for(static_cast<std::size_t>(n_host) * ff_grp, [&](std::size_t b, std::size_t e) {
                for (std::size_t gi = b; gi < e; ++gi) {
                    const uint32_t k = static_cast<uint32_t>(gi / ff_grp);
                    const uint32_t r = static_cast<uint32_t>(gi % ff_grp) << 2u;
                    const auto& hi = h_ptr[k];
                    const uint8_t* u0 = hi.up_ptr + static_cast<std::size_t>(r) * up_rb;
                    float uv[4], gv[4];
                    if (s1_q8) {
                        const BlockQ8_1* xq = lat_q8_ptr + static_cast<std::size_t>(hi.tok) * nb_lat;
                        (void)vec_dot_q8_1_quant_x4_simd(up_dt, xq, u0, u0 + up_rb, u0 + 2 * up_rb, u0 + 3 * up_rb, lat_dim, uv);
                        if (is_gated) {
                            const uint8_t* g0 = hi.gate_ptr + static_cast<std::size_t>(r) * gt_rb;
                            (void)vec_dot_q8_1_quant_x4_simd(gt_dt, xq, g0, g0 + gt_rb, g0 + 2 * gt_rb, g0 + 3 * gt_rb, lat_dim, gv);
                        }
                    } else {
                        const float* xin = latent_host + static_cast<std::size_t>(hi.tok) * lat_dim;
                        (void)vec_dot_quant_f32_x4(up_dt, xin, u0, u0 + up_rb, u0 + 2 * up_rb, u0 + 3 * up_rb, lat_dim, uv);
                        if (is_gated) {
                            const uint8_t* g0 = hi.gate_ptr + static_cast<std::size_t>(r) * gt_rb;
                            (void)vec_dot_quant_f32_x4(gt_dt, xin, g0, g0 + gt_rb, g0 + 2 * gt_rb, g0 + 3 * gt_rb, lat_dim, gv);
                        }
                    }
                    float* dst = act_ptr + static_cast<std::size_t>(k) * ff_dim + r;
                    if (is_gated) {
                        for (int j = 0; j < 4; ++j) {
                            const float g = gv[j];
                            const float a_v = use_gelu
                                ? (0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))))
                                : (g / (1.0f + std::exp(-g)));
                            dst[j] = a_v * uv[j];
                        }
                    } else {
                        for (int j = 0; j < 4; ++j) dst[j] = apply_act(uv[j]);
                    }
                }
            });
        } else {
            moe_pool.parallel_for(static_cast<std::size_t>(n_host) * ff_dim, [&](std::size_t b, std::size_t e) {
                for (std::size_t idx = b; idx < e; ++idx) {
                    const uint32_t k = static_cast<uint32_t>(idx / ff_dim);
                    const uint32_t r = static_cast<uint32_t>(idx % ff_dim);
                    const auto& hi = h_ptr[k];
                    const float* xin = latent_host + static_cast<std::size_t>(hi.tok) * lat_dim;
                    const float u = vec_dot_quant_f32(up_dt, xin, hi.up_ptr + static_cast<std::size_t>(r) * up_rb, lat_dim);
                    if (is_gated) {
                        const float g = vec_dot_quant_f32(gt_dt, xin, hi.gate_ptr + static_cast<std::size_t>(r) * gt_rb, lat_dim);
                        float act_v;
                        if (use_gelu) {
                            constexpr float kSqrt2OverPi = 0.7978845608028654f;
                            act_v = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
                        } else {
                            act_v = (g / (1.0f + std::exp(-g))) * u;
                        }
                        act_ptr[idx] = act_v;
                    } else {
                        act_ptr[idx] = apply_act(u);
                    }
                }
            });
        }

        if (s2_q8) {
            for (uint32_t k = 0; k < n_host; ++k) {
                quantize_row_q8_1(act_ptr + static_cast<std::size_t>(k) * ff_dim,
                                  act_q8_ptr + static_cast<std::size_t>(k) * nb_ff, ff_dim);
            }
        }

        // Stage 2: 4-row blocked weighted down projection across disjoint output rows (zero atomics!)
        std::memset(host_out_ptr, 0, exp_bytes_tok);
        if (s2_q8 || s2_f32x4) {
            const uint32_t lat_grp = lat_dim >> 2u;
            moe_pool.parallel_for(lat_grp, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t g = bg; g < eg; ++g) {
                    const std::size_t r = g << 2u;
                    for (uint32_t k = 0; k < n_host; ++k) {
                        const auto& hi = h_ptr[k];
                        const uint8_t* d0 = hi.dn_ptr + r * dn_rb;
                        float dv[4];
                        if (s2_q8) {
                            (void)vec_dot_q8_1_quant_x4_simd(dn_dt, act_q8_ptr + static_cast<std::size_t>(k) * nb_ff,
                                                             d0, d0 + dn_rb, d0 + 2 * dn_rb, d0 + 3 * dn_rb, ff_dim, dv);
                        } else {
                            (void)vec_dot_quant_f32_x4(dn_dt, act_ptr + static_cast<std::size_t>(k) * ff_dim,
                                                       d0, d0 + dn_rb, d0 + 2 * dn_rb, d0 + 3 * dn_rb, ff_dim, dv);
                        }
                        float* dst = host_out_ptr + static_cast<std::size_t>(hi.tok) * lat_dim + r;
                        dst[0] += hi.w * dv[0];
                        dst[1] += hi.w * dv[1];
                        dst[2] += hi.w * dv[2];
                        dst[3] += hi.w * dv[3];
                    }
                }
            });
        } else {
            moe_pool.parallel_for(lat_dim, [&](std::size_t br, std::size_t er) {
                for (std::size_t r = br; r < er; ++r) {
                    for (uint32_t k = 0; k < n_host; ++k) {
                        const auto& hi = h_ptr[k];
                        const float dot = vec_dot_quant_f32(dn_dt, act_ptr + static_cast<std::size_t>(k) * ff_dim,
                                                            hi.dn_ptr + r * dn_rb, ff_dim);
                        host_out_ptr[static_cast<std::size_t>(hi.tok) * lat_dim + r] += hi.w * dot;
                    }
                }
            });
        }
        }
    } else if (n_host > 0u && !host_ran_on_gpu) {
        struct SpinGuardMx {
            ThreadPool& p;
            bool on;
            SpinGuardMx(ThreadPool& tp, bool enable) : p(tp), on(enable) { if (on) p.set_active_spin(true); }
            ~SpinGuardMx() { if (on) p.set_active_spin(false); }
        } moe_spin_mx(moe_pool, host_is_full_ram);
        lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
        for (uint32_t t = 0; t < seq_q; ++t) {
            quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                              lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
        }
        const BlockQ8_1* lat_q8_ptr = lat_q8.data();
        const std::size_t up_rb = lw.host_moe_up_exps.row_bytes;
        const std::size_t dn_rb = lw.host_moe_down_exps.row_bytes;

        if (seq_q == 1u) {
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const HostDispatchItem* h_ptr = host_items.data();
            const std::size_t total_blocks = static_cast<std::size_t>(n_host) * nb_ff;

            moe_pool.parallel_for(total_blocks, [&](std::size_t b, std::size_t e) {
                float tmp32[32];
                for (std::size_t bi = b; bi < e; ++bi) {
                    const uint32_t k = static_cast<uint32_t>(bi / nb_ff);
                    const uint32_t blk = static_cast<uint32_t>(bi % nb_ff);
                    const uint8_t* exp_base = h_ptr[k].up_ptr + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* r0 = exp_base + static_cast<std::size_t>(j) * up_rb;
                        const uint8_t* r1 = r0 + up_rb;
                        const uint8_t* r2 = r1 + up_rb;
                        const uint8_t* r3 = r2 + up_rb;
                        if (j + 4u < 32u) {
                            __builtin_prefetch(r0 + 4u * up_rb, 0, 1);
                            __builtin_prefetch(r2 + 4u * up_rb, 0, 1);
                        }
                        float v4[4];
                        vec_dot_mxfp4_q8_1_x4(lat_q8_ptr, r0, r1, r2, r3, lat_dim, v4);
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
            const uint32_t* active_cnt_ptr = active_cnt.data();

            const uint32_t lat_groups = lat_dim >> 2u;
            moe_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                std::memset(host_out_ptr + (bg << 2u), 0, ((eg - bg) << 2u) * sizeof(float));
                for (uint32_t k = 0; k < n_host; ++k) {
                    const uint32_t n_act = active_cnt_ptr[k];
                    if (n_act == 0u) continue;
                    const float w = h_ptr[k].w;
                    const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                    const uint16_t* ab = active_blks_ptr + static_cast<std::size_t>(k) * nb_ff;
                    const uint8_t* dn_base = h_ptr[k].dn_ptr;
                    for (std::size_t g = bg; g < eg; ++g) {
                        const std::size_t r = g << 2u;
                        const uint8_t* r0 = dn_base + r * dn_rb;
                        const uint8_t* r1 = r0 + dn_rb;
                        const uint8_t* r2 = r1 + dn_rb;
                        const uint8_t* r3 = r2 + dn_rb;
                        if (g + 1u < eg) {
                            const uint8_t* nr0 = r0 + 4u * dn_rb;
                            __builtin_prefetch(nr0, 0, 1);
                            __builtin_prefetch(nr0 + 2u * dn_rb, 0, 1);
                        }
                        float d4[4];
                        vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act, r0, r1, r2, r3, d4);
                        host_out_ptr[r + 0u] += w * d4[0];
                        host_out_ptr[r + 1u] += w * d4[1];
                        host_out_ptr[r + 2u] += w * d4[2];
                        host_out_ptr[r + 3u] += w * d4[3];
                    }
                }
            });
            for (uint32_t r = lat_groups << 2u; r < lat_dim; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < n_host; ++k) {
                    const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                    acc += h_ptr[k].w * vec_dot_mxfp4_q8_1(aq, h_ptr[k].dn_ptr + static_cast<std::size_t>(r) * dn_rb, ff_dim);
                }
                host_out_ptr[r] = acc;
            }
        } else {
            // Batched MTP verify & small prefill (seq_q > 1): zero-alloc CSR buckets + 4x4 AVX-VNNI + linear expert down_proj streaming!
            std::memset(host_out_ptr, 0, exp_bytes_tok);
            struct TokSlot { uint32_t tok; float w; uint32_t act_slot; };
            static thread_local std::vector<uint32_t> exp_cnt;
            static thread_local std::vector<uint32_t> exp_off;
            static thread_local std::vector<uint32_t> exp_cur;
            static thread_local std::vector<const uint8_t*> exp_up_ptr;
            static thread_local std::vector<const uint8_t*> exp_dn_ptr;
            static thread_local std::vector<uint32_t> active_eids;
            static thread_local std::vector<TokSlot> csr_items;
            exp_cnt.assign(E, 0u);
            exp_up_ptr.resize(E);
            exp_dn_ptr.resize(E);
            active_eids.clear();
            for (const auto& hi : host_items) {
                if (exp_cnt[hi.eid] == 0u) {
                    active_eids.push_back(hi.eid);
                    exp_up_ptr[hi.eid] = hi.up_ptr;
                    exp_dn_ptr[hi.eid] = hi.dn_ptr;
                }
                ++exp_cnt[hi.eid];
            }
            const std::size_t n_active_eids = active_eids.size();
            exp_off.resize(n_active_eids + 1u);
            exp_cur.resize(n_active_eids);
            static thread_local std::vector<uint32_t> eid_to_idx;
            eid_to_idx.resize(E);
            uint32_t total_pairs = 0u;
            for (std::size_t ai = 0u; ai < n_active_eids; ++ai) {
                const uint32_t eid = active_eids[ai];
                eid_to_idx[eid] = static_cast<uint32_t>(ai);
                exp_off[ai] = total_pairs;
                exp_cur[ai] = total_pairs;
                total_pairs += exp_cnt[eid];
            }
            exp_off[n_active_eids] = total_pairs;
            csr_items.resize(total_pairs);
            uint32_t slot_seq = 0u;
            for (const auto& hi : host_items) {
                const uint32_t ai = eid_to_idx[hi.eid];
                csr_items[exp_cur[ai]++] = {hi.tok, hi.w, slot_seq++};
            }

            act_q8.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const TokSlot* csr_ptr = csr_items.data();
            const uint32_t* active_eids_ptr = active_eids.data();
            const uint32_t* exp_off_ptr = exp_off.data();
            const uint8_t* const* exp_up_p = exp_up_ptr.data();
            const uint8_t* const* exp_dn_p = exp_dn_ptr.data();

            moe_pool.parallel_for(n_active_eids * nb_ff, [&](std::size_t b, std::size_t e) {
                thread_local std::vector<float> tmp32;
                for (std::size_t task = b; task < e; ++task) {
                    const uint32_t ai  = static_cast<uint32_t>(task / nb_ff);
                    const uint32_t eid = active_eids_ptr[ai];
                    const uint32_t blk = static_cast<uint32_t>(task % nb_ff);
                    const uint32_t beg = exp_off_ptr[ai];
                    const uint32_t B   = exp_off_ptr[ai + 1u] - beg;
                    const TokSlot* batch = csr_ptr + beg;
                    tmp32.resize(static_cast<std::size_t>(B) * 32u);
                    const uint8_t* blk_base = exp_up_p[eid] + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0u; j < 32u; j += 4u) {
                        const uint8_t* r0 = blk_base + static_cast<std::size_t>(j) * up_rb;
                        const uint8_t* r1 = r0 + up_rb;
                        const uint8_t* r2 = r1 + up_rb;
                        const uint8_t* r3 = r2 + up_rb;
                        if (j + 4u < 32u) {
                            __builtin_prefetch(r0 + 4u * up_rb, 0, 1);
                            __builtin_prefetch(r2 + 4u * up_rb, 0, 1);
                        }
                        if (B == 1u) {
                            float v4[4];
                            vec_dot_mxfp4_q8_1_x4(
                                lat_q8_ptr + static_cast<std::size_t>(batch[0].tok) * nb_lat,
                                r0, r1, r2, r3, lat_dim, v4);
                            float* dst = tmp32.data() + j;
                            dst[0] = apply_act(v4[0]); dst[1] = apply_act(v4[1]);
                            dst[2] = apply_act(v4[2]); dst[3] = apply_act(v4[3]);
                        } else {
                            for (uint32_t bi0 = 0u; bi0 < B; bi0 += 4u) {
                                const uint32_t mc = std::min<uint32_t>(4u, B - bi0);
                                const BlockQ8_1* x_ptrs[4];
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    x_ptrs[m] = lat_q8_ptr + static_cast<std::size_t>(batch[bi0 + m].tok) * nb_lat;
                                }
                                float v44[4][4];
                                vec_dot_mxfp4_q8_1_4x4(x_ptrs, mc, r0, r1, r2, r3, lat_dim, v44);
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    float* dst = tmp32.data() + static_cast<std::size_t>(bi0 + m) * 32u + j;
                                    dst[0] = apply_act(v44[m][0]); dst[1] = apply_act(v44[m][1]);
                                    dst[2] = apply_act(v44[m][2]); dst[3] = apply_act(v44[m][3]);
                                }
                            }
                        }
                    }
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        quantize_32_to_q8_1(tmp32.data() + static_cast<std::size_t>(bi) * 32u,
                                            act_q8_ptr[static_cast<std::size_t>(batch[bi].act_slot) * nb_ff + blk]);
                    }
                }
            });

            static thread_local std::vector<uint16_t> active_blks;
            static thread_local std::vector<uint32_t> active_cnt;
            active_blks.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            active_cnt.resize(total_pairs);
            for (uint32_t p = 0u; p < total_pairs; ++p) {
                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(p) * nb_ff;
                uint16_t* dst = active_blks.data() + static_cast<std::size_t>(p) * nb_ff;
                uint32_t cnt = 0u;
                for (uint32_t blk = 0u; blk < nb_ff; ++blk) {
                    if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                }
                active_cnt[p] = cnt;
            }
            const uint16_t* active_blks_ptr = active_blks.data();
            const uint32_t* active_cnt_ptr = active_cnt.data();

            // Outer loop over expert eid inside each thread's disjoint [bg, eg) slice streams linearly
            // through each expert's down_proj matrix (zero atomics + full HW prefetch + 4x4 weight reuse!).
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t ai = 0u; ai < n_active_eids; ++ai) {
                    const uint32_t eid = active_eids_ptr[ai];
                    const uint32_t beg = exp_off_ptr[ai];
                    const uint32_t B   = exp_off_ptr[ai + 1u] - beg;
                    const TokSlot* batch = csr_ptr + beg;
                    const uint8_t* dn_base = exp_dn_p[eid];
                    if (B == 1u) {
                        const uint32_t n_act = active_cnt_ptr[batch[0].act_slot];
                        if (n_act == 0u) continue;
                        const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(batch[0].act_slot) * nb_ff;
                        const uint16_t* ab = active_blks_ptr + static_cast<std::size_t>(batch[0].act_slot) * nb_ff;
                        const float w = batch[0].w;
                        float* tok_out = host_out_ptr + static_cast<std::size_t>(batch[0].tok) * lat_dim;
                        for (std::size_t g = bg; g < eg; ++g) {
                            const std::size_t r = g << 2u;
                            const uint8_t* r0 = dn_base + r * dn_rb;
                            if (g + 1u < eg) {
                                __builtin_prefetch(r0 + 4u * dn_rb, 0, 1);
                                __builtin_prefetch(r0 + 6u * dn_rb, 0, 1);
                            }
                            float d4[4];
                            vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act, r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                            tok_out[r + 0u] += w * d4[0];
                            tok_out[r + 1u] += w * d4[1];
                            tok_out[r + 2u] += w * d4[2];
                            tok_out[r + 3u] += w * d4[3];
                        }
                    } else {
                        for (std::size_t g = bg; g < eg; ++g) {
                            const std::size_t r = g << 2u;
                            const uint8_t* r0 = dn_base + r * dn_rb;
                            const uint8_t* r1 = r0 + dn_rb;
                            const uint8_t* r2 = r1 + dn_rb;
                            const uint8_t* r3 = r2 + dn_rb;
                            if (g + 1u < eg) {
                                __builtin_prefetch(r0 + 4u * dn_rb, 0, 1);
                                __builtin_prefetch(r2 + 4u * dn_rb, 0, 1);
                            }
                            for (uint32_t bi0 = 0u; bi0 < B; bi0 += 4u) {
                                const uint32_t mc = std::min<uint32_t>(4u, B - bi0);
                                const BlockQ8_1* a_ptrs[4];
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    a_ptrs[m] = act_q8_ptr + static_cast<std::size_t>(batch[bi0 + m].act_slot) * nb_ff;
                                }
                                float d44[4][4];
                                vec_dot_mxfp4_q8_1_4x4(a_ptrs, mc, r0, r1, r2, r3, ff_dim, d44);
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    const float w = batch[bi0 + m].w;
                                    float* dst = host_out_ptr + static_cast<std::size_t>(batch[bi0 + m].tok) * lat_dim + r;
                                    dst[0] += w * d44[m][0];
                                    dst[1] += w * d44[m][1];
                                    dst[2] += w * d44[m][2];
                                    dst[3] += w * d44[m][3];
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    if (ram_read_lock.owns_lock()) ram_read_lock.unlock();
    if (profile_moe_) { prof_cpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 5. Combine Tier 1 (GPU) + Tier 2/3 (Host) partial outputs (zero upload & zero add on 100% VRAM hit or GPU-streamed prefill!).
    if (!host_ran_on_gpu) {
        if (!gpu_launched) {
            if (!(st = fdev.copy_to_device(exp_out_buf, 0, host_out_ptr, exp_bytes_tok))) return st;
        } else if (n_host > 0u) {
            auto hp_or = ensure_scratch(fdev, fsc.moe_host_part, exp_bytes_tok);
            if (!hp_or) return hp_or.status();
            if (!(st = fdev.copy_to_device(**hp_or, 0, host_out_ptr, exp_bytes_tok))) return st;
            if (!(st = fdev.op_add(fs, exp_out_buf, **hp_or, exp_out_buf, {.count = seq_q * lat_dim}))) return st;
        }
    }
    if (profile_moe_) { prof_comb_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 6. Strict 3-tier promotion pass: always record LFU heat (even during GPU-streamed prefill!),
    //    and enqueue background promotions on decode (skipping bg DMA contention during large streamed prefill!).
    if (n_host > 0u && (use_gpu_cache || use_ram_cache)) {
        struct MissRank {
            uint32_t eid;
            uint32_t count;
            float sum_w;
            bool from_nvme;
            const uint8_t* gate_ptr;
            const uint8_t* up_ptr;
            const uint8_t* dn_ptr;
        };
        static thread_local std::vector<MissRank> ranked;
        ranked.clear();
        for (const auto& hi : host_items) {
            bool found = false;
            for (auto& mr : ranked) {
                if (mr.eid == hi.eid) {
                    ++mr.count;
                    mr.sum_w += hi.w;
                    found = true;
                    break;
                }
            }
            if (!found) {
                ranked.push_back({hi.eid, 1u, hi.w, hi.from_nvme, hi.gate_ptr, hi.up_ptr, hi.dn_ptr});
            }
        }
        if (use_gpu_cache) {
            for (const auto& mr : ranked) {
                gc_ptr->hit_counts[static_cast<std::size_t>(layer_idx) * E + mr.eid] += mr.count;
            }
        }
        if (!host_ran_on_gpu) {
            std::sort(ranked.begin(), ranked.end(), [](const MissRank& a, const MissRank& b) {
                if (a.count != b.count) return a.count > b.count;
                return a.sum_w > b.sum_w;
            });

            const uint32_t max_vram_promos = use_gpu_cache
                ? ((gpu_exp_cache_.used < gpu_exp_cache_.capacity)
                       ? (seq_q > 1u ? 12u : 4u)
                       : (seq_q > 1u ? 8u : 4u))
                : 0u;
            const uint32_t max_ram_caches = (seq_q > 1u) ? 16u : 4u;
            uint32_t vram_promos = 0u;
            uint32_t ram_caches = 0u;
            for (const auto& mr : ranked) {
                bool queued_vram = false;
                if (vram_promos < max_vram_promos && (seq_q == 1u || mr.count >= 4u)) {
                    Timer pt;
                    enqueue_gpu_expert(layer_idx, mr.eid,
                                       is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(mr.eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                                       lw.host_moe_up_exps.data + static_cast<std::size_t>(mr.eid) * lw.host_moe_up_exps.exp_bytes,
                                       lw.host_moe_down_exps.data + static_cast<std::size_t>(mr.eid) * lw.host_moe_down_exps.exp_bytes);
                    if (profile_moe_) prof_vpromo_ms_ += pt.elapsed_ms();
                    queued_vram = true;
                    ++vram_promos;
                }
                if (!queued_vram && mr.from_nvme && use_ram_cache && ram_caches < max_ram_caches) {
                    const uint32_t heat = use_gpu_cache
                                              ? gpu_exp_cache_.hit_counts[static_cast<std::size_t>(layer_idx) * E + mr.eid]
                                              : mr.count;
                    if (heat >= 2u) {
                        Timer rt;
                        enqueue_ram_expert(layer_idx, mr.eid, mr.gate_ptr, mr.up_ptr, mr.dn_ptr);
                        ++ram_caches;
                        if (profile_moe_) prof_rcache_ms_ += rt.elapsed_ms();
                    }
                }
            }
        }
    }

    return Status::ok();
}

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk(
    std::span<const int32_t> tokens, uint32_t pos_offset,
    bool prune_shared_kv_to_last, bool skip_shared_kv_layers) {
    if (tokens.empty()) {
        return Status::invalid_argument("forward() called with empty token span");
    }
    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const std::size_t h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    // 1. Token embedding on embed_device (or zero-copy host mmap lookup when VRAM is tight!).
    Device* cur_dev = plan_.embed_device;
    auto& esc = scratch_for(*cur_dev);
    auto h_or = ensure_scratch(*cur_dev, esc.h_a, h_bytes);
    if (!h_or) return h_or.status();
    BufferPtr h_buf = *h_or;
    Status st = Status::ok();

    if (host_tok_embd_.valid()) {
        if (!pre_uploaded_decode_) {
            std::vector<float> emb_host(static_cast<std::size_t>(seq_q) * H, 0.0f);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const int32_t tid = tokens[t];
                float* dst = emb_host.data() + static_cast<std::size_t>(t) * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                    if (escale != 1.0f) {
                        for (uint32_t d = 0; d < H; ++d) dst[d] *= escale;
                    }
                    if (cfg_.embed_norm) {
                        float ss = 0.0f;
                        for (uint32_t d = 0; d < H; ++d) ss += dst[d] * dst[d];
                        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                        for (uint32_t d = 0; d < H; ++d) dst[d] *= inv_rms;
                    }
                }
            }
            if (!(st = cur_dev->copy_to_device(*h_buf, 0, emb_host.data(), h_bytes))) return st;
        }
    } else {
        auto ids_or = ensure_scratch(*cur_dev, esc.ids, tokens.size() * sizeof(int32_t));
        if (!ids_or) return ids_or.status();
        if (!pre_uploaded_decode_) {
            st = cur_dev->copy_to_device(**ids_or, 0, tokens.data(), tokens.size() * sizeof(int32_t));
            if (!st) return st;
        }

        st = cur_dev->op_embedding(cur_dev->default_stream(), *token_embd_.buf, **ids_or, *h_buf,
                                   EmbeddingParams{
                                       .tokens = seq_q,
                                       .hidden_dim = H,
                                       .vocab_size = cfg_.vocab_size,
                                       .weight_dtype = token_embd_.dtype,
                                       .scale = token_embd_.tensor_scale * cfg_.embedding_scale,
                                   });
        if (!st) return st;
    }

    return forward_trunk_from_embeddings(cur_dev, std::move(h_buf), seq_q, pos_offset, tokens,
                                         prune_shared_kv_to_last, skip_shared_kv_layers);
}

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk_from_embeddings(
    Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset,
    std::span<const int32_t> tokens,
    bool prune_shared_kv_to_last, bool skip_shared_kv_layers) {
    if (seq_q == 0 || !cur_dev || !h_buf) {
        return Status::invalid_argument("forward_trunk_from_embeddings() requires non-empty hidden state");
    }

    // Gemma 3 / Gemma 4 Unified bidirectional attention over contiguous image/audio/video spans
    // (matches HF modeling_gemma4_unified.py use_bidirectional_attention="vision" covering both
    // mm_token_type_ids == 1 [vision] and == 2 [audio]).
    std::vector<std::pair<uint32_t, uint32_t>> mm_bidir_spans;
    if (seq_q > 1u && cfg_.is_causal_attn() && tokens.size() == seq_q &&
        (has_vision() || has_audio()) &&
        (cfg_.arch == "gemma4" || cfg_.arch == "gemma3" || cfg_.arch == "gemma4_unified")) {
        auto resolve_mm = [&](int32_t a, int32_t b, std::initializer_list<std::string_view> names) -> int32_t {
            if (a >= 0) return a;
            if (b >= 0) return b;
            if (tokenizer_.valid()) {
                for (std::string_view nm : names) {
                    const int32_t id = tokenizer_.token_to_id(nm);
                    if (id >= 0) return id;
                }
            }
            return -1;
        };
        const int32_t img_id = resolve_mm(vision_encoder_ ? vision_encoder_->config().image_token_id : -1,
                                          cfg_.vision.image_token_id, {"<|image|>", "<image_soft_token>"});
        const int32_t aud_id = resolve_mm(audio_encoder_ ? audio_encoder_->config().audio_token_id : -1,
                                          cfg_.audio.audio_token_id, {"<|audio|>", "<audio_soft_token>"});
        const int32_t vid_id = resolve_mm(-1, -1, {"<|video|>"});
        auto is_mm_tok = [&](int32_t t) noexcept -> bool {
            return (img_id >= 0 && t == img_id) || (aud_id >= 0 && t == aud_id) || (vid_id >= 0 && t == vid_id);
        };
        uint32_t i = 0;
        while (i < seq_q) {
            if (is_mm_tok(tokens[i])) {
                const uint32_t start = i;
                while (i < seq_q && is_mm_tok(tokens[i])) ++i;
                if (i - start > 1u) mm_bidir_spans.emplace_back(start, i);
            } else {
                ++i;
            }
        }
    }
    if (cfg_.is_inkling2()) {
        return forward_inkling2_trunk(cur_dev, std::move(h_buf), seq_q, pos_offset);
    }
    if (cfg_.is_hy4_flash()) {
        return forward_hy4_flash_trunk(cur_dev, std::move(h_buf), seq_q, pos_offset, tokens);
    }
    const uint32_t kv_advance_tokens = seq_q;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = (cfg_.is_hc() || cfg_.is_mhc()) ? cfg_.hc_count : 1u;
    const uint32_t stream_dim = HC * H;
    const uint32_t Q_dim = cfg_.num_heads * cfg_.head_dim;
    std::size_t h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
    std::size_t stream_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    Status st = Status::ok();

    if (tp_full_active_) {
        return forward_trunk_tp2(std::move(h_buf), seq_q, pos_offset, tokens, prune_shared_kv_to_last, skip_shared_kv_layers);
    }

    // Optional Gemma 4 E2B/E4B Per-Layer Embeddings: project initial embeddings + add scaled token PLE table!
    BufferPtr g4_ple_all_buf;
    Device* g4_ple_dev = cur_dev;
    if (cfg_.gemma4_ple_dim > 0u && ple_table_.valid() && g4_ple_model_proj_.buf && g4_ple_proj_norm_.buf) {
        const uint32_t pd = cfg_.gemma4_ple_dim;
        const uint32_t L = cfg_.num_layers;
        const uint32_t total_pd = L * pd;
        const std::size_t ple_all_bytes = static_cast<std::size_t>(seq_q) * total_pd * sizeof(float);
        auto& psc = scratch_for(*cur_dev);
        auto ptok_or = ensure_scratch(*cur_dev, psc.g4_ple_tok, ple_all_bytes);
        auto pall_or = ensure_scratch(*cur_dev, psc.g4_ple_all, ple_all_bytes);
        if (!ptok_or || !pall_or) return Status::out_of_memory("Gemma 4 PLE scratch alloc failed");
        if (!(pre_uploaded_decode_ && seq_q == 1u)) {
            std::vector<float> ptok_h(static_cast<std::size_t>(seq_q) * total_pd, 0.0f);
            const float tok_scale = std::sqrt(static_cast<float>(pd)) / std::sqrt(2.0f);
            const auto* tb = static_cast<const uint8_t*>(ple_table_.data);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const int32_t tid = (t < tokens.size()) ? tokens[t] : 0;
                if (tid >= 0 && static_cast<uint64_t>(tid) < ple_table_.num_rows) {
                    float* dst = ptok_h.data() + static_cast<std::size_t>(t) * total_pd;
                    dequantize_row(ple_table_.dtype, tb + static_cast<uint64_t>(tid) * ple_table_.row_bytes, dst, total_pd);
                    for (uint32_t i = 0; i < total_pd; ++i) dst[i] *= tok_scale;
                }
            }
            if (!(st = cur_dev->copy_to_device(**ptok_or, 0, ptok_h.data(), ple_all_bytes))) return st;
        }
        Stream& ps = cur_dev->default_stream();
        if (!(st = cur_dev->op_gemm(ps, *h_buf, *g4_ple_model_proj_.buf, **pall_or,
                                    {.M = seq_q, .N = total_pd, .K = H, .trans_b = true,
                                     .alpha = g4_ple_model_proj_.tensor_scale, .b_dtype = g4_ple_model_proj_.dtype}))) return st;
        if (!(st = cur_dev->op_rmsnorm(ps, **pall_or, *g4_ple_proj_norm_.buf, **pall_or,
                                       {.rows = seq_q * L, .cols = pd,
                                        .eps = cfg_.rms_norm_eps * static_cast<float>(H),
                                        .add_one = false}))) return st;
        if (!(st = cur_dev->op_add(ps, **pall_or, **ptok_or, **pall_or, {.count = seq_q * total_pd}))) return st;
        g4_ple_all_buf = *pall_or;
        g4_ple_dev = cur_dev;
    }

    // Optional encoder position_embeddings + token_type_embeddings + embeddings.LayerNorm (BERT/RoBERTa/XLM-R/Jina-v3/ModernBERT)
    if (!pos_embd_host_.empty() || !token_type_embd_host_.empty() || !embed_ln_w_.empty()) {
        std::vector<float> eh(static_cast<std::size_t>(seq_q) * H);
        if (cur_dev->info().kind == DeviceKind::Cpu && h_buf->host_ptr()) {
            std::memcpy(eh.data(), h_buf->host_ptr(), h_bytes);
        } else {
            if (!(st = cur_dev->copy_from_device(eh.data(), *h_buf, 0, h_bytes))) return st;
        }
        if (!pos_embd_host_.empty() && pos_embd_rows_ > 0u) {
            for (uint32_t t = 0u; t < seq_q; ++t) {
                const uint32_t pid = std::min<uint32_t>(pos_offset + t + cfg_.pos_emb_offset, pos_embd_rows_ - 1u);
                const float* prow = pos_embd_host_.data() + static_cast<std::size_t>(pid) * H;
                float* dst = eh.data() + static_cast<std::size_t>(t) * H;
                for (uint32_t d = 0u; d < H; ++d) dst[d] += prow[d];
            }
        }
        if (!token_type_embd_host_.empty() && token_type_embd_rows_ > 0u) {
            for (uint32_t t = 0u; t < seq_q; ++t) {
                const uint32_t tid = (t < active_token_type_ids_.size() && active_token_type_ids_[t] >= 0)
                    ? std::min<uint32_t>(static_cast<uint32_t>(active_token_type_ids_[t]), token_type_embd_rows_ - 1u)
                    : 0u;
                const float* trow = token_type_embd_host_.data() + static_cast<std::size_t>(tid) * H;
                float* dst = eh.data() + static_cast<std::size_t>(t) * H;
                for (uint32_t d = 0u; d < H; ++d) dst[d] += trow[d];
            }
        }
        if (!embed_ln_w_.empty()) {
            arch_layernorm_f32_rows(eh.data(), embed_ln_w_.data(),
                                    embed_ln_b_.empty() ? nullptr : embed_ln_b_.data(),
                                    eh.data(), seq_q, H, cfg_.effective_layer_norm_eps());
        }
        if (cur_dev->info().kind == DeviceKind::Cpu && h_buf->host_ptr()) {
            std::memcpy(h_buf->host_ptr(), eh.data(), h_bytes);
        } else {
            if (!(st = cur_dev->copy_to_device(*h_buf, 0, eh.data(), h_bytes))) return st;
        }
    }

    // Optional weightless embedding RMSNorm on GPU (when token_embd is GPU-resident; host_tok_embd_ normalizes on host).
    if (cfg_.embed_norm && !host_tok_embd_.valid() && weightless_emb_norm_buf_) {
        if (!(st = cur_dev->op_rmsnorm(cur_dev->default_stream(), *h_buf, *weightless_emb_norm_buf_, *h_buf,
                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) {
            return st;
        }
    }

    // Expand narrow embedding [seq_q, H] -> wide HC/mHC residual stream [seq_q, hc * H].
    if (cfg_.is_hc() || cfg_.is_mhc()) {
        auto& esc = scratch_for(*cur_dev);
        auto hw_or = ensure_scratch(*cur_dev, esc.h_b, stream_bytes);
        if (!hw_or) return hw_or.status();
        const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
        if (!cur_dev->op_hc_enter(cur_dev->default_stream(), *h_buf, **hw_or, hp).is_ok()) {
            std::vector<float> x_h(static_cast<std::size_t>(seq_q) * H);
            if (!(st = cur_dev->copy_from_device(x_h.data(), *h_buf, 0, h_bytes))) return st;
            std::vector<float> hw_h(static_cast<std::size_t>(seq_q) * stream_dim);
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t c = 0; c < HC; ++c) {
                    std::memcpy(hw_h.data() + (static_cast<std::size_t>(t) * HC + c) * H,
                                x_h.data() + static_cast<std::size_t>(t) * H, H * sizeof(float));
                }
            }
            if (!(st = cur_dev->copy_to_device(**hw_or, 0, hw_h.data(), stream_bytes))) return st;
        }
        h_buf = *hw_or;
    }

    auto apply_layer_cvecs = [&](uint32_t layer_idx) -> Status {
        if (cvecs_.empty()) return Status::ok();
        bool any = false;
        for (const auto& cv : cvecs_) {
            if (cv && cv->has_layer(layer_idx)) { any = true; break; }
        }
        if (!any) return Status::ok();
        std::vector<float> h_host(static_cast<std::size_t>(seq_q) * H);
        Status r = cur_dev->copy_from_device(h_host.data(), *h_buf, 0, h_bytes);
        if (!r) return r;
        for (const auto& cv : cvecs_) {
            if (cv) cv->apply_inplace(layer_idx, h_host.data(), seq_q);
        }
        return cur_dev->copy_to_device(*h_buf, 0, h_host.data(), h_bytes);
    };

    auto layer_sliding_window = [&](uint32_t layer_idx) -> uint32_t {
        return cfg_.layer_window(layer_idx);
    };

    if (gpu_exp_cache_.active()) {
        const uint64_t ep = gpu_exp_cache_.epoch.fetch_add(1u, std::memory_order_release) + 1u;
        if ((ep & 255u) == 0u) {
            std::unique_lock<std::shared_mutex> wlock(gpu_exp_cache_.mu);
            for (auto& h : gpu_exp_cache_.hit_counts) h >>= 1u;
        }
    }

    // Deferred HC write state: folded into the next sublayer's fused op_hc_read_fused when on same device!
    BufferPtr pending_hc_y;
    BufferPtr pending_hc_inj;
    auto flush_pending_hc = [&]() -> Status {
        if (!pending_hc_y || !pending_hc_inj) return Status::ok();
        Status r = run_hc_write(*cur_dev, *pending_hc_y, *pending_hc_inj, *h_buf, seq_q);
        pending_hc_y.reset();
        pending_hc_inj.reset();
        return r;
    };

    static const bool prof_prefill_env = []() {
        const char* v = std::getenv("SI_PROFILE_PREFILL");
        return v && v[0] == '1';
    }();
    static const bool prof_decode_env = []() {
        const char* v = std::getenv("SI_PROFILE_DECODE");
        return v && v[0] == '1';
    }();
    const bool prof_p = (prof_prefill_env && (seq_q > 1u)) || (prof_decode_env && (seq_q == 1u));
    double tp_ple_ms = 0.0, tp_hc_ms = 0.0, tp_gdn_proj_ms = 0.0, tp_gdn_step_ms = 0.0;
    double tp_gdn_out_ms = 0.0, tp_attn_proj_ms = 0.0, tp_attn_sdpa_ms = 0.0;
    double tp_moe_rtr_ms = 0.0, tp_moe_ffn_ms = 0.0, tp_shexp_ms = 0.0, tp_dense_ms = 0.0;
    Timer tp_total, tp_stage;
    auto tp_mark = [&](Device& d, double& acc) {
        if (!prof_p) return;
        (void)d.synchronize();
        acc += tp_stage.elapsed_ms();
        tp_stage.reset();
    };
    if (prof_p) {
        (void)cur_dev->synchronize();
        tp_total.reset();
        tp_stage.reset();
        static bool printed_dtypes = false;
        if (!printed_dtypes && !layers_.empty()) {
            printed_dtypes = true;
            const auto& l0 = layers_[0];
            uint32_t attn_l = 0;
            for (uint32_t i = 0; i < layers_.size(); ++i) {
                if (!layers_[i].is_gdn) { attn_l = i; break; }
            }
            const auto& la = layers_[attn_l];
            SI_LOG_INFO("PrefillProfile dtypes: H=%u FF=%u moe_FF=%u E=%u topk=%u layers=%u HC=%u "
                        "l0(gdn=%d): qkvz=%s qkv=%s ba=%s out=%s hc_dn=%s hc_up=%s "
                        "moe(g=%s u=%s d=%s host=%d) shexp(g=%s u=%s d=%s) "
                        "l%u(attn): wq=%s wk=%s wv=%s wo=%s",
                        H, cfg_.intermediate_size, cfg_.moe_intermediate_size,
                        cfg_.num_experts, cfg_.num_experts_per_tok, cfg_.num_layers, HC,
                        l0.is_gdn ? 1 : 0,
                        l0.gdn_in_qkvz.buf ? dtype_name(l0.gdn_in_qkvz.dtype) : "-",
                        l0.gdn_in_qkv.buf ? dtype_name(l0.gdn_in_qkv.dtype) : "-",
                        l0.gdn_in_ba.buf ? dtype_name(l0.gdn_in_ba.dtype) : "-",
                        l0.gdn_out.buf ? dtype_name(l0.gdn_out.dtype) : "-",
                        l0.hc_attn.down_inject.buf ? dtype_name(l0.hc_attn.down_inject.dtype) : "-",
                        l0.hc_attn.up.buf ? dtype_name(l0.hc_attn.up.dtype) : "-",
                        l0.moe_gate_exps.buf ? dtype_name(l0.moe_gate_exps.dtype) : "-",
                        l0.moe_up_exps.buf ? dtype_name(l0.moe_up_exps.dtype) : "-",
                        l0.moe_down_exps.buf ? dtype_name(l0.moe_down_exps.dtype) : "-",
                        l0.host_moe_up_exps.valid() ? 1 : 0,
                        l0.shexp_gate.buf ? dtype_name(l0.shexp_gate.dtype) : "-",
                        l0.shexp_up.buf ? dtype_name(l0.shexp_up.dtype) : "-",
                        l0.shexp_down.buf ? dtype_name(l0.shexp_down.dtype) : "-",
                        attn_l,
                        la.wq.buf ? dtype_name(la.wq.dtype) : "-",
                        la.wk.buf ? dtype_name(la.wk.dtype) : "-",
                        la.wv.buf ? dtype_name(la.wv.dtype) : "-",
                        la.wo.buf ? dtype_name(la.wo.dtype) : "-");
        }
    }

    if (seq_q == 1u && (dense_stream_stage_[0] || dense_stream_a_)) {
        release_dense_stream_scratch();
    }

    // 2. Transformer layers across heterogeneous pipeline stages, Hetero-TP shards & MoE expert pools.
    uint32_t streamed_ffn_cursor = 0u;

    if (!streamed_ffn_layers_.empty() && ffn_stream_dev_ && ffn_stream_stage_[0] && ffn_stream_stage_[1]) {
        const auto& sf0 = layers_[streamed_ffn_layers_[0]].streamed_ffn;
        (void)ffn_stream_dev_->wait_compute_event_on_bg(0u);
        (void)ffn_stream_dev_->copy_to_device_bg_async(*ffn_stream_stage_[0], 0u, sf0.gate_host.data(),
                                                       sf0.gate_host.size(), 0u, sf0.pinned);
        (void)ffn_stream_dev_->wait_compute_event_on_bg(1u);
        (void)ffn_stream_dev_->copy_to_device_bg_async(*ffn_stream_stage_[1], 0u, sf0.up_host.data(),
                                                       sf0.up_host.size(), 1u, sf0.pinned);
    }
    BufferPtr precomputed_attn_norm;
    const uint32_t first_shared_kv_layer = (cfg_.num_kv_shared_layers > 0u && cfg_.num_kv_shared_layers < cfg_.num_layers)
                                               ? (cfg_.num_layers - cfg_.num_kv_shared_layers)
                                               : cfg_.num_layers;
    // Optional Kimi-K3 Block Attention Residuals (AttnRes) depth-history blocks
    const uint32_t ar_blk = cfg_.attn_res_block_size;
    std::vector<std::vector<float>> ar_blocks;
    std::vector<float> ar_partial;
    bool ar_has_partial = false;
    uint32_t ar_sublayer_in_blk = 0u;
    if (ar_blk > 0u) {
        std::vector<float> v0(static_cast<std::size_t>(seq_q) * H);
        if (!(st = cur_dev->copy_from_device(v0.data(), *h_buf, 0, h_bytes))) return st;
        ar_blocks.push_back(std::move(v0));
        ar_partial.assign(static_cast<std::size_t>(seq_q) * H, 0.0f);
    }
    auto run_block_attn_res = [&](Device& dev, const std::vector<float>& q, const std::vector<float>& nw, BufferPtr& out_h) -> Status {
        if (ar_blk == 0u || q.empty()) return Status::ok();
        std::vector<const float*> ptrs;
        ptrs.reserve(ar_blocks.size() + (ar_has_partial ? 1u : 0u));
        for (const auto& b : ar_blocks) ptrs.push_back(b.data());
        if (ar_has_partial) ptrs.push_back(ar_partial.data());
        std::vector<float> mixed(static_cast<std::size_t>(seq_q) * H);
        arch_block_attn_res_mix_f32(ptrs.data(), static_cast<uint32_t>(ptrs.size()),
                                    q.data(), nw.empty() ? nullptr : nw.data(),
                                    mixed.data(), seq_q, H, cfg_.rms_norm_eps);
        auto& bsc = scratch_for(dev);
        BufferPtr& alt = (out_h.get() == bsc.h_a.get()) ? bsc.h_b : bsc.h_a;
        auto h_or = ensure_scratch(dev, alt, h_bytes);
        if (!h_or) return h_or.status();
        Status cst = dev.copy_to_device(**h_or, 0, mixed.data(), h_bytes);
        if (!cst) return cst;
        out_h = *h_or;
        return Status::ok();
    };
    auto update_block_attn_res = [&](Device& dev, const Buffer& sub_out) -> Status {
        if (ar_blk == 0u) return Status::ok();
        std::vector<float> y_h(static_cast<std::size_t>(seq_q) * H);
        Status cst = dev.copy_from_device(y_h.data(), sub_out, 0, h_bytes);
        if (!cst) return cst;
        if (!ar_has_partial) {
            ar_partial = std::move(y_h);
            ar_has_partial = true;
        } else {
            for (std::size_t i = 0; i < y_h.size(); ++i) ar_partial[i] += y_h[i];
        }
        ++ar_sublayer_in_blk;
        if (ar_sublayer_in_blk >= ar_blk) {
            ar_blocks.push_back(ar_partial);
            ar_has_partial = false;
            ar_sublayer_in_blk = 0u;
        }
        return Status::ok();
    };

    const uint32_t n_apps = cfg_.num_layer_apps();
    std::vector<std::vector<std::vector<uint32_t>>> dsa_app_sel(n_apps);
    std::vector<uint32_t> phys_first_app(cfg_.num_layers, UINT32_MAX);

    for (uint32_t app = 0; app < n_apps; ++app) {
        const uint32_t l = cfg_.app_to_phys_layer(app);
        if (phys_first_app[l] == UINT32_MAX) phys_first_app[l] = app;
        const uint32_t kv_slot = cfg_.has_loop() ? app : cfg_.layer_kv_src(l);
        if (!cfg_.has_loop() && l == first_shared_kv_layer && seq_q > 1u && !dflash2_tap_active_) {
            if (skip_shared_kv_layers) {
                break;
            }
            if (prune_shared_kv_to_last) {
                if (!(st = flush_pending_hc())) return st;
                auto& psc = scratch_for(*cur_dev);
                const std::size_t one_sbytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
                const std::size_t last_off = static_cast<std::size_t>(seq_q - 1u) * one_sbytes;
                BufferPtr& alt_slot = (h_buf.get() == psc.h_a.get()) ? psc.h_b : psc.h_a;
                auto h1_or = ensure_scratch(*cur_dev, alt_slot, one_sbytes);
                if (!h1_or) return h1_or.status();
                if (!(st = transfer_buffer(*cur_dev, *h_buf, last_off, *cur_dev, **h1_or, 0, one_sbytes))) return st;
                h_buf = *h1_or;
                if (g4_ple_all_buf && g4_ple_dev) {
                    const std::size_t one_ple_b = static_cast<std::size_t>(cfg_.num_layers) * cfg_.gemma4_ple_dim * sizeof(float);
                    const std::size_t ple_last_off = static_cast<std::size_t>(seq_q - 1u) * one_ple_b;
                    auto& gsc = scratch_for(*g4_ple_dev);
                    auto p1_or = ensure_scratch(*g4_ple_dev, gsc.g4_ple_tok, one_ple_b);
                    if (!p1_or) return p1_or.status();
                    if (!(st = transfer_buffer(*g4_ple_dev, *g4_ple_all_buf, ple_last_off, *g4_ple_dev, **p1_or, 0, one_ple_b))) return st;
                    g4_ple_all_buf = *p1_or;
                }
                pos_offset += (seq_q - 1u);
                seq_q = 1u;
                h_bytes = static_cast<std::size_t>(H) * sizeof(float);
                stream_bytes = one_sbytes;
                precomputed_attn_norm.reset();
            }
        }
        auto& lw = layers_[l];

        // ---- Weighted Heterogeneous Tensor Parallelism (Hetero-TP) path ----
        if (!lw.tp_shards.empty()) {
            const std::size_t W = lw.tp_shards.size();
            std::vector<DeviceScratch*> shard_sc(W, nullptr);
            std::vector<BufferPtr> h_shards(W);
            std::vector<BufferPtr> proj_shards(W);
            std::vector<Buffer*> proj_ptrs(W);

            // Pre-populate persistent per-device scratch entries on the main thread (zero alloc/token!).
            for (std::size_t s = 0; s < W; ++s) {
                Device& sdev = *lw.tp_shards[s].spec.device;
                shard_sc[s] = &scratch_for(sdev);
                if (&sdev == cur_dev) {
                    h_shards[s] = h_buf;
                } else {
                    auto dst = ensure_scratch(sdev, shard_sc[s]->h_a, h_bytes);
                    if (!dst) return dst.status();
                    st = transfer_buffer(*cur_dev, *h_buf, 0, sdev, **dst, 0, h_bytes);
                    if (!st) return st;
                    h_shards[s] = *dst;
                }
                auto po = ensure_scratch(sdev, shard_sc[s]->proj_out, h_bytes);
                if (!po) return po.status();
                proj_shards[s] = *po;
                proj_ptrs[s] = proj_shards[s].get();
            }

            // Concurrent Attention shard execution across heterogeneous devices!
            const uint32_t seq_kv = pos_offset + seq_q;
            auto run_attn_shard = [&](std::size_t s) -> Status {
                const auto& sw = lw.tp_shards[s];
                Device& sdev = *sw.spec.device;
                Stream& ss = sdev.default_stream();
                DeviceScratch& sc = *shard_sc[s];
                const uint32_t sq_dim = sw.spec.q_head_count * cfg_.head_dim;
                const uint32_t skv_dim = sw.spec.kv_head_count * cfg_.head_dim;
                const std::size_t sq_bytes = static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float);
                const std::size_t skv_bytes = static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float);

                auto norm_b = ensure_scratch(sdev, sc.norm, h_bytes);
                auto q_b = ensure_scratch(sdev, sc.q, sq_bytes);
                auto k_b = ensure_scratch(sdev, sc.k, skv_bytes);
                auto v_b = ensure_scratch(sdev, sc.v, skv_bytes);
                auto a_o = ensure_scratch(sdev, sc.attn_out, sq_bytes);
                if (!norm_b || !q_b || !k_b || !v_b || !a_o) {
                    return Status::out_of_memory("Hetero-TP attention scratch allocation failed");
                }

                Status r;
                if (!(r = sdev.op_rmsnorm(ss, *h_shards[s], *sw.attn_norm.buf, **norm_b,
                                          {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.rms_norm_add_one}))) return r;
                bool fused_qkv_ok = false;
                if (seq_q == 1u && !sw.bq.buf && !sw.bk.buf && !sw.bv.buf &&
                    sw.wq.tensor_scale == 1.0f && sw.wk.tensor_scale == 1.0f && sw.wv.tensor_scale == 1.0f) {
                    Status fr = sdev.op_fused_qkv(ss, **norm_b, *sw.wq.buf, *sw.wk.buf, *sw.wv.buf,
                                                  **q_b, **k_b, **v_b, seq_q, sq_dim, skv_dim, H,
                                                  sw.wq.dtype, sw.wk.dtype, sw.wv.dtype);
                    if (fr.is_ok()) {
                        fused_qkv_ok = true;
                    } else if (fr.code() != StatusCode::Unimplemented) {
                        return fr;
                    }
                }
                if (!fused_qkv_ok) {
                    if (!(r = sdev.op_gemm(ss, **norm_b, *sw.wq.buf, **q_b,
                                           {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .b_dtype = sw.wq.dtype}))) return r;
                    if (!(r = sdev.op_gemm(ss, **norm_b, *sw.wk.buf, **k_b,
                                           {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = sw.wk.dtype}))) return r;
                    if (!(r = sdev.op_gemm(ss, **norm_b, *sw.wv.buf, **v_b,
                                           {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = sw.wv.dtype}))) return r;
                }
                if (sw.bq.buf && !(r = sdev.op_bias_add(ss, *sw.bq.buf, **q_b, {.rows = seq_q, .cols = sq_dim}))) return r;
                if (sw.bk.buf && !(r = sdev.op_bias_add(ss, *sw.bk.buf, **k_b, {.rows = seq_q, .cols = skv_dim}))) return r;
                if (sw.bv.buf && !(r = sdev.op_bias_add(ss, *sw.bv.buf, **v_b, {.rows = seq_q, .cols = skv_dim}))) return r;
                if (!(r = sdev.op_qk_norm_rope(ss, **q_b, **k_b, sw.q_norm.buf.get(), sw.k_norm.buf.get(),
                                               {.tokens = seq_q, .n_q_heads = sw.spec.q_head_count,
                                                .n_kv_heads = sw.spec.kv_head_count, .head_dim = cfg_.head_dim,
                                                .pos_offset = pos_offset, .theta = cfg_.rope_theta,
                                                .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                .add_one = cfg_.rms_norm_add_one}))) return r;
                if (!(r = kv_cache_.append(l, pos_offset, seq_q, **k_b, **v_b, static_cast<uint32_t>(s)))) return r;
                if (!(r = sdev.op_attention(ss, **q_b, kv_cache_.k_buffer(l, static_cast<uint32_t>(s)),
                                            kv_cache_.v_buffer(l, static_cast<uint32_t>(s)), **a_o,
                                            {.seq_q = seq_q, .seq_kv = seq_kv,
                                             .n_heads = sw.spec.q_head_count, .n_kv_heads = sw.spec.kv_head_count,
                                             .head_dim = cfg_.head_dim, .pos_offset = pos_offset,
                                             .scale = 0.0f, .causal = true,
                                             .sliding_window = layer_sliding_window(l),
                                             .logit_softcap = cfg_.attn_logit_softcapping,
                                             .kv_dtype = kv_cache_.kv_dtype()}))) return r;
                return sdev.op_gemm(ss, **a_o, *sw.wo.buf, *proj_shards[s],
                                    {.M = seq_q, .N = H, .K = sq_dim, .trans_b = true, .b_dtype = sw.wo.dtype});
            };

            // Pre-size block_table safely before concurrent shard append.
            std::vector<std::future<Status>> futs;
            for (std::size_t s = 1; s < W; ++s) {
                futs.push_back(std::async(std::launch::async, run_attn_shard, s));
            }
            if (!(st = run_attn_shard(0))) return st;
            for (auto& f : futs) {
                if (!(st = f.get())) return st;
            }

            // Cross-vendor All-Reduce Sum across attention projections!
            if (!(st = lw.tp_comm->all_reduce_sum(proj_ptrs, seq_q * H))) return st;
            ++stats_.all_reduce_collectives;
            stats_.cross_device_bytes += h_bytes * W;

            // Residual add + concurrent FFN shards across heterogeneous devices!
            std::vector<BufferPtr> down_shards(W);
            std::vector<Buffer*> down_ptrs(W);
            for (std::size_t s = 0; s < W; ++s) {
                Device& sdev = *lw.tp_shards[s].spec.device;
                auto dn = ensure_scratch(sdev, shard_sc[s]->down, h_bytes);
                if (!dn) return dn.status();
                down_shards[s] = *dn;
                down_ptrs[s] = down_shards[s].get();
            }

            auto run_ffn_shard = [&](std::size_t s) -> Status {
                const auto& sw = lw.tp_shards[s];
                Device& sdev = *sw.spec.device;
                Stream& ss = sdev.default_stream();
                DeviceScratch& sc = *shard_sc[s];
                const uint32_t sff = sw.spec.ffn_count;
                const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);

                BufferPtr& h_mid_slot = (h_shards[s].get() == sc.h_a.get()) ? sc.h_b : sc.h_a;
                auto h_mid = ensure_scratch(sdev, h_mid_slot, h_bytes);
                auto fn_b = ensure_scratch(sdev, sc.post_norm, h_bytes);
                auto act_b = ensure_scratch(sdev, sc.act, sff_bytes);
                if (!h_mid || !fn_b || !act_b) {
                    return Status::out_of_memory("Hetero-TP FFN scratch allocation failed");
                }
                Status r;
                if (!(r = sdev.op_add_rmsnorm(ss, *h_shards[s], *proj_shards[s], *sw.ffn_norm.buf,
                                              **h_mid, **fn_b,
                                              {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                               .add_one = cfg_.rms_norm_add_one}))) return r;
                h_shards[s] = *h_mid;
                bool fused_ffn_ok = false;
                if (seq_q == 1u && sw.ffn_gate.tensor_scale == 1.0f && sw.ffn_up.tensor_scale == 1.0f) {
                    Status fr = sdev.op_fused_gate_up_silu(ss, **fn_b, *sw.ffn_gate.buf, *sw.ffn_up.buf,
                                                           **act_b, seq_q, sff, H,
                                                           sw.ffn_gate.dtype, sw.ffn_up.dtype, cfg_.use_gelu);
                    if (fr.is_ok()) {
                        fused_ffn_ok = true;
                    } else if (fr.code() != StatusCode::Unimplemented) {
                        return fr;
                    }
                }
                if (!fused_ffn_ok) {
                    auto g_b = ensure_scratch(sdev, sc.gate, sff_bytes);
                    auto u_b = ensure_scratch(sdev, sc.up, sff_bytes);
                    if (!g_b || !u_b) return Status::out_of_memory("Hetero-TP FFN gate/up scratch failed");
                    if (!(r = sdev.op_gemm(ss, **fn_b, *sw.ffn_gate.buf, **g_b,
                                           {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = sw.ffn_gate.dtype}))) return r;
                    if (!(r = sdev.op_gemm(ss, **fn_b, *sw.ffn_up.buf, **u_b,
                                           {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = sw.ffn_up.dtype}))) return r;
                    if (!(r = sdev.op_silu_mul(ss, **g_b, **u_b, **act_b, {.count = seq_q * sff, .gelu = cfg_.use_gelu}))) return r;
                }
                return sdev.op_gemm(ss, **act_b, *sw.ffn_down.buf, *down_shards[s],
                                    {.M = seq_q, .N = H, .K = sff, .trans_b = true, .b_dtype = sw.ffn_down.dtype});
            };

            futs.clear();
            for (std::size_t s = 1; s < W; ++s) {
                futs.push_back(std::async(std::launch::async, run_ffn_shard, s));
            }
            if (!(st = run_ffn_shard(0))) return st;
            for (auto& f : futs) {
                if (!(st = f.get())) return st;
            }

            if (!(st = lw.tp_comm->all_reduce_sum(down_ptrs, seq_q * H))) return st;
            ++stats_.all_reduce_collectives;
            stats_.cross_device_bytes += h_bytes * W;

            // Update rank-0 hidden state with final FFN residual (ping-pong scratch slot!).
            Device& dev0 = *lw.tp_shards[0].spec.device;
            DeviceScratch& sc0 = *shard_sc[0];
            BufferPtr& h_next_slot = (h_shards[0].get() == sc0.h_a.get()) ? sc0.h_b : sc0.h_a;
            auto h_next = ensure_scratch(dev0, h_next_slot, h_bytes);
            if (!h_next) return h_next.status();
            if (!(st = dev0.op_add(dev0.default_stream(), *h_shards[0], *down_shards[0], **h_next, {.count = seq_q * H}))) return st;
            h_buf = *h_next;
            cur_dev = &dev0;
            if (lw.layer_scalar != 1.0f) {
                if (!(st = cur_dev->op_scale_add(cur_dev->default_stream(), *h_buf, *h_buf,
                                                 {.count = seq_q * H, .scale = lw.layer_scalar - 1.0f}))) return st;
                precomputed_attn_norm.reset();
            }
        if (!(st = apply_layer_cvecs(l))) return st;
            continue;
        }

        // Cross-device pipeline handoff if layer's attention device differs from current resident device.
        if (cur_dev != lw.attn_dev) {
            if (!(st = flush_pending_hc())) return st;
            auto& nsc = scratch_for(*lw.attn_dev);
            auto next_h = ensure_scratch(*lw.attn_dev, nsc.h_a, stream_bytes);
            if (!next_h) return next_h.status();
            st = transfer_buffer(*cur_dev, *h_buf, 0, *lw.attn_dev, **next_h, 0, stream_bytes);
            if (!st) return st;
            h_buf = *next_h;
            cur_dev = lw.attn_dev;
        }

        Device& adev = *lw.attn_dev;
        Stream& as = adev.default_stream();
        auto& asc = scratch_for(adev);

        // Optional Qwen4-Exp Per-Layer Embedding (PLE): zero-copy host n-gram lookup + GPU projections + dilated conv1d!
        if (lw.ple.active && ple_table_.valid() && !tokens.empty()) {
            if (!(st = flush_pending_hc())) return st;
            const uint32_t ple_ed = ple_state_.embed_dim();
            const std::size_t ple_bytes = static_cast<std::size_t>(seq_q) * ple_ed * sizeof(float);
            auto pe_dev = ensure_scratch(adev, asc.ple_emb, ple_bytes);
            auto pk_dev = ensure_scratch(adev, asc.gdn_qkvz, stream_bytes);
            auto pv_dev = ensure_scratch(adev, asc.gdn_out, h_bytes);
            if (!pe_dev || !pk_dev || !pv_dev) return Status::out_of_memory("PLE scratch allocation failed");
            if (!pre_uploaded_decode_) {
                std::vector<float> ple_emb_h(static_cast<std::size_t>(seq_q) * ple_ed, 0.0f);
                ple_hash_and_gather_f32(ple_state_, ple_table_, tokens,
                                        cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                        cfg_.ple_head_offsets, ple_emb_h.data());
                if (!(st = adev.copy_to_device(**pe_dev, 0, ple_emb_h.data(), ple_bytes))) return st;
            }
            if (!(st = adev.op_gemm(as, **pe_dev, *lw.ple.key_proj.buf, **pk_dev,
                                    {.M = seq_q, .N = stream_dim, .K = ple_ed, .trans_b = true, .b_dtype = lw.ple.key_proj.dtype}))) return st;
            if (!(st = adev.op_gemm(as, **pe_dev, *lw.ple.value_proj.buf, **pv_dev,
                                    {.M = seq_q, .N = H, .K = ple_ed, .trans_b = true, .b_dtype = lw.ple.value_proj.dtype}))) return st;

            // Try 100% on-device GPU PLE gate + dilated causal conv1d + add (ZERO D2H syncs!).
            bool ple_on_dev = false;
            if (lw.ple.norm_key_dev && lw.ple.norm_query_dev && lw.ple.norm_conv_dev &&
                lw.ple.conv1d_dev && lw.ple.conv_hist_dev) {
                if (mtp_saving_gdn_inputs_ && qwen4_mtp_.ple_save_pk && qwen4_mtp_.ple_save_pv && qwen4_mtp_.ple_save_h_in) {
                    (void)adev.copy_buffer(as, **pk_dev, 0, *qwen4_mtp_.ple_save_pk, 0, stream_bytes);
                    (void)adev.copy_buffer(as, **pv_dev, 0, *qwen4_mtp_.ple_save_pv, 0, h_bytes);
                    (void)adev.copy_buffer(as, *h_buf,   0, *qwen4_mtp_.ple_save_h_in, 0, stream_bytes);
                }
                const PleGpuParams pp{
                    .seq_len = seq_q, .hidden_dim = H, .hc_count = HC,
                    .conv_width = ple_state_.conv_width, .dilation = ple_state_.dilation,
                    .rms_eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one,
                };
                if (adev.op_ple_gate_conv_add(as, **pk_dev, **pv_dev,
                                              *lw.ple.norm_key_dev, *lw.ple.norm_query_dev,
                                              *lw.ple.norm_conv_dev, *lw.ple.conv1d_dev,
                                              *lw.ple.conv_hist_dev, *h_buf, pp).is_ok()) {
                    ple_on_dev = true;
                }
            }
            if (!ple_on_dev) {
                std::vector<float> pk_h(static_cast<std::size_t>(seq_q) * stream_dim);
                std::vector<float> pv_h(static_cast<std::size_t>(seq_q) * H);
                std::vector<float> h_h(static_cast<std::size_t>(seq_q) * stream_dim);
                if (!(st = adev.copy_from_device(pk_h.data(), **pk_dev, 0, stream_bytes))) return st;
                if (!(st = adev.copy_from_device(pv_h.data(), **pv_dev, 0, h_bytes))) return st;
                if (!(st = adev.copy_from_device(h_h.data(), *h_buf, 0, stream_bytes))) return st;

                ple_gate_conv_add_f32(ple_state_, seq_q, pk_h.data(), pv_h.data(),
                                      lw.ple.norm_key.data(), lw.ple.norm_query.data(),
                                      lw.ple.norm_conv.data(), lw.ple.conv1d.data(),
                                      cfg_.rms_norm_eps, cfg_.rms_norm_add_one, h_h.data());
                if (!(st = adev.copy_to_device(*h_buf, 0, h_h.data(), stream_bytes))) return st;
            }
            tp_mark(adev, tp_ple_ms);
        }

        auto norm_buf_or = ensure_scratch(adev, asc.norm, h_bytes);
        if (!norm_buf_or) return norm_buf_or.status();
        BufferPtr norm_buf = *norm_buf_or;
        auto proj_out_or = ensure_scratch(adev, asc.proj_out, h_bytes);
        if (!proj_out_or) return proj_out_or.status();
        BufferPtr proj_out = *proj_out_or;
        BufferPtr attn_hc_inj;
        std::vector<float> mhc_attn_post, mhc_attn_res;
        std::vector<float> mhc_ffn_post, mhc_ffn_res;
        BufferPtr shortcut_buf;
        bool moe_hoisted = false;
        BufferPtr hoisted_r_logits, hoisted_lat_in;
        float* hoisted_rl_ptr = nullptr;
        float* hoisted_lat_ptr = nullptr;
        const uint32_t moe_pin_slot = l & 1u;

        if (cfg_.is_hc() && cfg_.hc_static) {
            if (lw.shc_moe_read.buf && lw.ffn_pre_exp_norm.buf) {
                auto sc_or = ensure_scratch(adev, asc.moe_shortcut, h_bytes);
                if (!sc_or) return sc_or.status();
                shortcut_buf = *sc_or;
                if (!(st = run_static_hc_read(adev, *h_buf, *lw.shc_moe_read.buf, *lw.ffn_pre_exp_norm.buf, *shortcut_buf, seq_q))) return st;

                static const bool disable_moe_hoist = []() {
                    const char* v = std::getenv("SI_DISABLE_MOE_HOIST");
                    return v && v[0] == '1';
                }();
                if (!disable_moe_hoist && !prof_p &&
                    lw.has_ffn && lw.attn_dev == lw.ffn_dev &&
                    lw.moe_router.buf && lw.host_moe_up_exps.valid() && lw.host_moe_down_exps.valid()) {
                    const uint32_t E = cfg_.num_experts;
                    const bool is_lat = (cfg_.moe_latent_size > 0 && lw.moe_latent_down.buf && lw.moe_latent_up.buf);
                    const uint32_t exp_d = is_lat ? cfg_.moe_latent_size : H;
                    const std::size_t rl_b = static_cast<std::size_t>(seq_q) * E * sizeof(float);
                    const std::size_t exp_b = static_cast<std::size_t>(seq_q) * exp_d * sizeof(float);
                    auto rl_or = ensure_scratch(adev, asc.moe_logits, rl_b);
                    auto ensure_pin_hoist = [&](BufferPtr& slot, std::size_t bytes) -> float* {
                        if (!slot || slot->size_bytes() < bytes) {
                            auto p_or = adev.allocate(bytes, MemDomain::HostPinned);
                            if (p_or && (*p_or)->host_ptr()) slot = std::move(*p_or);
                        }
                        return (slot && slot->host_ptr()) ? static_cast<float*>(slot->host_ptr()) : nullptr;
                    };
                    float* rlp = ensure_pin_hoist(asc.moe_rl_pin[moe_pin_slot], rl_b);
                    float* ltp = ensure_pin_hoist(asc.moe_lat_pin[moe_pin_slot], exp_b);
                    BufferPtr li_ptr;
                    bool lat_ok = true;
                    if (is_lat) {
                        auto li_or = ensure_scratch(adev, asc.moe_latent, exp_b);
                        if (li_or) li_ptr = *li_or;
                        else lat_ok = false;
                    }
                    if (rl_or && rlp && ltp && lat_ok) {
                        hoisted_r_logits = *rl_or;
                        hoisted_lat_in = li_ptr;
                        if (!(st = adev.op_gemm(as, *shortcut_buf, *lw.moe_router.buf, *hoisted_r_logits,
                                                {.M = seq_q, .N = E, .K = H, .trans_b = true, .b_dtype = lw.moe_router.dtype}))) return st;
                        const Buffer& exp_src = is_lat ? *hoisted_lat_in : *shortcut_buf;
                        if (is_lat) {
                            if (!(st = adev.op_gemm(as, *shortcut_buf, *lw.moe_latent_down.buf, *hoisted_lat_in,
                                                    {.M = seq_q, .N = exp_d, .K = H, .trans_b = true, .b_dtype = lw.moe_latent_down.dtype}))) return st;
                        }
                        if (adev.copy_from_device_async(as, rlp, *hoisted_r_logits, 0, rl_b).is_ok() &&
                            adev.copy_from_device_async(as, ltp, exp_src, 0, exp_b).is_ok() &&
                            adev.record_compute_event(as, 2u).is_ok()) {
                            hoisted_rl_ptr = rlp;
                            hoisted_lat_ptr = ltp;
                            moe_hoisted = true;
                        }
                    }
                }
            }
            if (!(st = run_static_hc_read(adev, *h_buf, *lw.shc_attn.read.buf, *lw.attn_norm.buf, *norm_buf, seq_q))) return st;
        } else if (cfg_.is_hc()) {
            auto inj_or = ensure_scratch(adev, asc.hc_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
            if (!inj_or) return inj_or.status();
            attn_hc_inj = *inj_or;
            if (!(st = run_hc_read(adev, *h_buf, lw.hc_attn, *norm_buf, attn_hc_inj.get(), seq_q,
                                   pending_hc_y.get(), pending_hc_inj.get()))) return st;
            pending_hc_y.reset();
            pending_hc_inj.reset();
        } else if (cfg_.is_mhc() && lw.mhc_attn.active) {
            std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
            if (!(st = adev.copy_from_device(xs.data(), *h_buf, 0, stream_bytes))) return st;
            std::vector<float> xin(static_cast<std::size_t>(seq_q) * H);
            mhc_attn_post.resize(static_cast<std::size_t>(seq_q) * HC);
            mhc_attn_res.resize(static_cast<std::size_t>(seq_q) * HC * HC);
            arch_mhc_pre_f32(xs.data(), seq_q, HC, H,
                             lw.mhc_attn.rms_w.empty() ? nullptr : lw.mhc_attn.rms_w.data(), cfg_.rms_norm_eps,
                             lw.mhc_attn.phi_pre.empty() ? nullptr : lw.mhc_attn.phi_pre.data(),
                             lw.mhc_attn.phi_post.empty() ? nullptr : lw.mhc_attn.phi_post.data(),
                             lw.mhc_attn.phi_res.empty() ? nullptr : lw.mhc_attn.phi_res.data(),
                             lw.mhc_attn.alpha_pre, lw.mhc_attn.alpha_post, lw.mhc_attn.alpha_res,
                             lw.mhc_attn.b_pre.empty() ? nullptr : lw.mhc_attn.b_pre.data(),
                             lw.mhc_attn.b_post.empty() ? nullptr : lw.mhc_attn.b_post.data(),
                             lw.mhc_attn.b_res.empty() ? nullptr : lw.mhc_attn.b_res.data(),
                             xin.data(), mhc_attn_post.data(), mhc_attn_res.data());
            if (!(st = adev.copy_to_device(*norm_buf, 0, xin.data(), h_bytes))) return st;
            if (lw.attn_norm.buf) {
                if (!(st = adev.op_rmsnorm(as, *norm_buf, *lw.attn_norm.buf, *norm_buf,
                                           {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                            .add_one = cfg_.rms_norm_add_one}))) return st;
            }
        } else if (ar_blk > 0u && !lw.attn_res_q.empty()) {
            if (!(st = run_block_attn_res(adev, lw.attn_res_q, lw.attn_res_norm, h_buf))) return st;
            if (lw.attn_norm.buf) {
                if (!(st = adev.op_rmsnorm(as, *h_buf, *lw.attn_norm.buf, *norm_buf,
                                           {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                            .add_one = cfg_.rms_norm_add_one}))) return st;
            } else {
                norm_buf = h_buf;
            }
        } else if (precomputed_attn_norm) {
            norm_buf = std::move(precomputed_attn_norm);
        } else if (!lw.attn_norm.buf && lw.attn_norm_w.empty()) {
            norm_buf = h_buf;
        } else if (cfg_.use_layernorm && !lw.attn_norm_w.empty()) {
            if (!(st = run_layernorm_buf(adev, *h_buf, lw.attn_norm_w, lw.attn_norm_b, *norm_buf,
                                         seq_q, H, cfg_.effective_layer_norm_eps()))) return st;
        } else {
            if (!(st = adev.op_rmsnorm(as, *h_buf, *lw.attn_norm.buf, *norm_buf,
                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                        .add_one = cfg_.rms_norm_add_one}))) return st;
        }
        tp_mark(adev, tp_hc_ms);

        if (lw.is_gdn) {
            // Hybrid Gated DeltaNet (GDN) / NemoChonk Gated DeltaProduct (GDP) linear-attention layer
            const uint32_t R = std::max<uint32_t>(1u, cfg_.gdn_householder_count);
            const uint32_t conv_d = lw.gdn_state.conv_dim;
            const uint32_t nk = lw.gdn_state.n_k_heads;
            const uint32_t nv = lw.gdn_state.n_v_heads;
            const uint32_t hk = lw.gdn_state.head_k_dim;
            const uint32_t hv = lw.gdn_state.head_v_dim;
            const uint32_t v_dim = nv * hv;

            const bool has_merged_qkvz = (lw.gdn_in_qkvz.buf != nullptr);
            const bool has_merged_qkv  = (lw.gdn_in_qkv.buf != nullptr);
            const bool has_merged_ba   = (lw.gdn_in_ba.buf != nullptr);
            const uint32_t qkvz_cols   = has_merged_qkvz ? (conv_d + v_dim) : conv_d;
            const uint32_t ba_cols     = has_merged_ba ? (2u * nv) : (R * nv);

            auto qkvz_or = ensure_scratch(adev, asc.gdn_qkvz, static_cast<std::size_t>(seq_q) * qkvz_cols * sizeof(float));
            auto gdn_o_or = ensure_scratch(adev, asc.gdn_out, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
            if (!qkvz_or || !gdn_o_or) return Status::out_of_memory("GDN scratch allocation failed");

            BufferPtr z_sep_buf, ba_buf, a_sep_buf;
            bool gdp_multi_done = false;
            static const bool disable_multi_gemm = []() {
                const char* v = std::getenv("SI_DISABLE_MULTI_GEMM");
                return v && v[0] == '1';
            }();
            if (!disable_multi_gemm && has_merged_qkvz && !has_merged_ba &&
                seq_q >= 1u && seq_q <= 12u && !lw.prefill_npu_dev &&
                lw.gdn_in_qkvz.dtype == DType::Q8_0 &&
                lw.gdn_in_b.buf && lw.gdn_in_b.dtype == DType::Q8_0 &&
                lw.gdn_in_a.buf && lw.gdn_in_a.dtype == DType::Q8_0) {
                auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                if (!bb || !ab) return Status::out_of_memory("GDP ba scratch failed");
                const Device::GemmMultiOut mouts[3] = {
                    {lw.gdn_in_qkvz.buf.get(), qkvz_or->get(), qkvz_cols, 0u, qkvz_cols, lw.gdn_in_qkvz.dtype, 1.0f, 0.0f},
                    {lw.gdn_in_b.buf.get(), bb->get(), R * nv, 0u, R * nv, lw.gdn_in_b.dtype, 1.0f, 0.0f},
                    {lw.gdn_in_a.buf.get(), ab->get(), nv, 0u, nv, lw.gdn_in_a.dtype, 1.0f, 0.0f},
                };
                if (adev.op_gemm_multi(as, *norm_buf, mouts, 3u, seq_q, H).is_ok()) {
                    ba_buf = *bb;
                    a_sep_buf = *ab;
                    gdp_multi_done = true;
                }
            }
            if (!gdp_multi_done && !disable_multi_gemm && !has_merged_qkvz && !has_merged_qkv &&
                seq_q >= 1u && seq_q <= 12u && !lw.prefill_npu_dev &&
                lw.wq.buf && lw.wk.buf && lw.wv.buf &&
                lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                const uint32_t d_q = nk * hk;
                const uint32_t d_k = R * nk * hk;
                const uint32_t d_v = R * nv * hv;
                Device::GemmMultiOut mouts[6];
                uint32_t mcnt = 0u;
                mouts[mcnt++] = {lw.wq.buf.get(), qkvz_or->get(), d_q, 0u, conv_d, lw.wq.dtype, 1.0f, 0.0f};
                mouts[mcnt++] = {lw.wk.buf.get(), qkvz_or->get(), d_k, d_q, conv_d, lw.wk.dtype, 1.0f, 0.0f};
                mouts[mcnt++] = {lw.wv.buf.get(), qkvz_or->get(), d_v, d_q + d_k, conv_d, lw.wv.dtype, 1.0f, 0.0f};
                bool z_fused = false, ba_fused = false, a_fused = false;
                if (lw.gdn_in_z.buf && lw.gdn_in_z.dtype == DType::Q8_0) {
                    auto zb = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                    if (!zb) return zb.status();
                    z_sep_buf = *zb;
                    mouts[mcnt++] = {lw.gdn_in_z.buf.get(), z_sep_buf.get(), v_dim, 0u, v_dim, lw.gdn_in_z.dtype, 1.0f, 0.0f};
                    z_fused = true;
                }
                if (has_merged_ba && lw.gdn_in_ba.buf && lw.gdn_in_ba.dtype == DType::Q8_0 && mcnt < 6u) {
                    auto bab = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                    if (!bab) return bab.status();
                    ba_buf = *bab;
                    mouts[mcnt++] = {lw.gdn_in_ba.buf.get(), ba_buf.get(), ba_cols, 0u, ba_cols, lw.gdn_in_ba.dtype, 1.0f, 0.0f};
                    ba_fused = true;
                } else if (!has_merged_ba) {
                    if (lw.gdn_in_b.buf && lw.gdn_in_b.dtype == DType::Q8_0 && mcnt < 6u) {
                        auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                        if (!bb) return bb.status();
                        ba_buf = *bb;
                        mouts[mcnt++] = {lw.gdn_in_b.buf.get(), ba_buf.get(), R * nv, 0u, R * nv, lw.gdn_in_b.dtype, 1.0f, 0.0f};
                        ba_fused = true;
                    }
                    if (lw.gdn_in_a.buf && lw.gdn_in_a.dtype == DType::Q8_0 && mcnt < 6u) {
                        auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                        if (!ab) return ab.status();
                        a_sep_buf = *ab;
                        mouts[mcnt++] = {lw.gdn_in_a.buf.get(), a_sep_buf.get(), nv, 0u, nv, lw.gdn_in_a.dtype, 1.0f, 0.0f};
                        a_fused = true;
                    }
                }
                if (adev.op_gemm_multi(as, *norm_buf, mouts, mcnt, seq_q, H).is_ok()) {
                    gdp_multi_done = true;
                    if (!z_fused && lw.gdn_in_z.buf) {
                        auto zb = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                        if (!zb) return zb.status();
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_z, **zb, seq_q, v_dim, H))) return st;
                        z_sep_buf = *zb;
                    }
                    if (!ba_fused) {
                        if (has_merged_ba) {
                            auto bab = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                            if (!bab) return bab.status();
                            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_ba, **bab, seq_q, ba_cols, H))) return st;
                            ba_buf = *bab;
                        } else if (lw.gdn_in_b.buf) {
                            auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                            if (!bb) return bb.status();
                            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_b, **bb, seq_q, R * nv, H))) return st;
                            ba_buf = *bb;
                        }
                    }
                    if (!has_merged_ba && !a_fused && lw.gdn_in_a.buf) {
                        auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                        if (!ab) return ab.status();
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_a, **ab, seq_q, nv, H))) return st;
                        a_sep_buf = *ab;
                    }
                } else {
                    z_sep_buf.reset(); ba_buf.reset(); a_sep_buf.reset();
                }
            }

            if (!gdp_multi_done) {
                if (has_merged_qkvz) {
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_qkvz, **qkvz_or,
                                          seq_q, qkvz_cols, H))) return st;
                } else if (has_merged_qkv) {
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_qkv, **qkvz_or,
                                          seq_q, conv_d, H))) return st;
                } else {
                    // NemoChonk GDP: separate attn_q [nk*hk], attn_k [R*nk*hk], attn_v [R*nv*hv] -> pack into qkvz_or[seq_q, conv_d]
                    const uint32_t d_q = nk * hk;
                    const uint32_t d_k = R * nk * hk;
                    const uint32_t d_v = R * nv * hv;
                    auto qb = ensure_scratch(adev, asc.q, static_cast<std::size_t>(seq_q) * d_q * sizeof(float));
                    auto kb = ensure_scratch(adev, asc.k, static_cast<std::size_t>(seq_q) * d_k * sizeof(float));
                    auto vb = ensure_scratch(adev, asc.v, static_cast<std::size_t>(seq_q) * d_v * sizeof(float));
                    if (!qb || !kb || !vb) return Status::out_of_memory("GDP QKV scratch failed");
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, **qb, seq_q, d_q, H))) return st;
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wk, **kb, seq_q, d_k, H))) return st;
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wv, **vb, seq_q, d_v, H))) return st;

                    bool packed_on_dev = true;
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const std::size_t row_off = static_cast<std::size_t>(t) * conv_d * sizeof(float);
                        if (!adev.copy_buffer(as, **qb, static_cast<std::size_t>(t) * d_q * sizeof(float), **qkvz_or, row_off, d_q * sizeof(float)).is_ok() ||
                            !adev.copy_buffer(as, **kb, static_cast<std::size_t>(t) * d_k * sizeof(float), **qkvz_or, row_off + d_q * sizeof(float), d_k * sizeof(float)).is_ok() ||
                            !adev.copy_buffer(as, **vb, static_cast<std::size_t>(t) * d_v * sizeof(float), **qkvz_or, row_off + (d_q + d_k) * sizeof(float), d_v * sizeof(float)).is_ok()) {
                            packed_on_dev = false;
                            break;
                        }
                    }
                    if (!packed_on_dev) {
                        std::vector<float> qh(static_cast<std::size_t>(seq_q) * d_q);
                        std::vector<float> kh(static_cast<std::size_t>(seq_q) * d_k);
                        std::vector<float> vh(static_cast<std::size_t>(seq_q) * d_v);
                        if (!(st = adev.copy_from_device(qh.data(), **qb, 0, qh.size() * sizeof(float)))) return st;
                        if (!(st = adev.copy_from_device(kh.data(), **kb, 0, kh.size() * sizeof(float)))) return st;
                        if (!(st = adev.copy_from_device(vh.data(), **vb, 0, vh.size() * sizeof(float)))) return st;
                        std::vector<float> packed(static_cast<std::size_t>(seq_q) * conv_d);
                        for (uint32_t t = 0; t < seq_q; ++t) {
                            float* dst = packed.data() + static_cast<std::size_t>(t) * conv_d;
                            std::memcpy(dst, qh.data() + static_cast<std::size_t>(t) * d_q, d_q * sizeof(float));
                            std::memcpy(dst + d_q, kh.data() + static_cast<std::size_t>(t) * d_k, d_k * sizeof(float));
                            std::memcpy(dst + d_q + d_k, vh.data() + static_cast<std::size_t>(t) * d_v, d_v * sizeof(float));
                        }
                        if (!(st = adev.copy_to_device(**qkvz_or, 0, packed.data(), packed.size() * sizeof(float)))) return st;
                    }
                }

                if (!has_merged_qkvz && lw.gdn_in_z.buf) {
                    auto zb = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                    if (!zb) return zb.status();
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_z, **zb, seq_q, v_dim, H))) return st;
                    z_sep_buf = *zb;
                }
                if (has_merged_ba) {
                    auto bab = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                    if (!bab) return bab.status();
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_ba, **bab, seq_q, ba_cols, H))) return st;
                    ba_buf = *bab;
                } else {
                    if (lw.gdn_in_b.buf) {
                        auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                        if (!bb) return bb.status();
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_b, **bb, seq_q, R * nv, H))) return st;
                        ba_buf = *bb;
                    }
                    if (lw.gdn_f_a.buf && lw.gdn_f_b.buf && lw.gdn_f_rank > 0u) {
                        auto fa_b = ensure_scratch(adev, asc.gate, static_cast<std::size_t>(seq_q) * lw.gdn_f_rank * sizeof(float));
                        auto fb_b = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * hk * sizeof(float));
                        if (!fa_b || !fb_b) return Status::out_of_memory("KDA f_proj scratch failed");
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_f_a, **fa_b, seq_q, lw.gdn_f_rank, H))) return st;
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **fa_b, lw.gdn_f_b, **fb_b, seq_q, nv * hk, lw.gdn_f_rank))) return st;
                        a_sep_buf = *fb_b;
                    } else if (lw.gdn_in_a.buf) {
                        const uint32_t a_cols = lw.gdn_is_kda ? (nv * hk) : nv;
                        auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * a_cols * sizeof(float));
                        if (!ab) return ab.status();
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_a, **ab, seq_q, a_cols, H))) return st;
                        a_sep_buf = *ab;
                    }
                    if (!z_sep_buf && lw.gdn_g_a.buf && lw.gdn_g_b.buf && lw.gdn_g_rank > 0u) {
                        auto ga_b = ensure_scratch(adev, asc.up, static_cast<std::size_t>(seq_q) * lw.gdn_g_rank * sizeof(float));
                        auto gb_b = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                        if (!ga_b || !gb_b) return Status::out_of_memory("KDA g_proj scratch failed");
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_g_a, **ga_b, seq_q, lw.gdn_g_rank, H))) return st;
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **ga_b, lw.gdn_g_b, **gb_b, seq_q, v_dim, lw.gdn_g_rank))) return st;
                        z_sep_buf = *gb_b;
                    }
                }
            }

            tp_mark(adev, tp_gdn_proj_ms);
            // Try 100% on-device GPU GDN/GDP kernel first (ZERO host syncs!).
            bool ran_on_device = false;
            if (!lw.gdn_is_kda && lw.gdn_conv_w_dev && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev && lw.gdn_conv_b.empty() && ba_buf) {
                if (mtp_saving_gdn_inputs_ && l < qwen4_mtp_.gdn_save_qkvz.size() &&
                    qwen4_mtp_.gdn_save_qkvz[l] && qwen4_mtp_.gdn_save_ba[l]) {
                    (void)adev.copy_buffer(as, **qkvz_or, 0, *qwen4_mtp_.gdn_save_qkvz[l], 0,
                                           static_cast<std::size_t>(seq_q) * qkvz_cols * sizeof(float));
                    (void)adev.copy_buffer(as, *ba_buf, 0, *qwen4_mtp_.gdn_save_ba[l], 0,
                                           static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                    if (a_sep_buf && l < qwen4_mtp_.gdn_save_a.size() && qwen4_mtp_.gdn_save_a[l]) {
                        (void)adev.copy_buffer(as, *a_sep_buf, 0, *qwen4_mtp_.gdn_save_a[l], 0,
                                               static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                    }
                }
                const GdnGpuParams gp{
                    .seq_len = seq_q, .conv_dim = conv_d, .conv_kernel = lw.gdn_state.conv_kernel,
                    .n_k_heads = nk, .n_v_heads = nv, .head_k_dim = hk, .head_v_dim = hv,
                    .qkvz_stride = qkvz_cols, .ba_stride = ba_cols,
                    .norm_eps = cfg_.rms_norm_eps,
                    .a_is_neg_exp = lw.gdn_a_is_neg_exp,
                    .sigmoid_gate = cfg_.gdn_sigmoid_gate,
                    .tiled_v_heads = cfg_.gdn_tiled_v_heads,
                    .householder_count = R,
                    .decay_min = cfg_.gdn_decay_min,
                    .gate_before_norm = cfg_.gdn_gate_before_norm,
                };
                Status gdn_st = adev.op_gdn_step(
                    as, **qkvz_or, z_sep_buf.get(), *ba_buf, a_sep_buf.get(),
                    *lw.gdn_conv_w_dev, lw.gdn_a_log_dev.get(), lw.gdn_dt_bias_dev.get(),
                    lw.gdn_norm_w_dev.get(), *lw.gdn_conv_state_dev, *lw.gdn_ssm_state_dev,
                    **gdn_o_or, gp);
                if (gdn_st.is_ok()) ran_on_device = true;
            }

            if (!ran_on_device) {
                std::vector<float> qkv_h(static_cast<std::size_t>(seq_q) * conv_d);
                std::vector<float> z_h;
                if (has_merged_qkvz) {
                    std::vector<float> merged(static_cast<std::size_t>(seq_q) * qkvz_cols);
                    if (!(st = adev.copy_from_device(merged.data(), **qkvz_or, 0, merged.size() * sizeof(float)))) return st;
                    z_h.resize(static_cast<std::size_t>(seq_q) * v_dim);
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const float* row = merged.data() + static_cast<std::size_t>(t) * qkvz_cols;
                        std::memcpy(qkv_h.data() + static_cast<std::size_t>(t) * conv_d, row, conv_d * sizeof(float));
                        std::memcpy(z_h.data() + static_cast<std::size_t>(t) * v_dim, row + conv_d, v_dim * sizeof(float));
                    }
                } else {
                    if (!(st = adev.copy_from_device(qkv_h.data(), **qkvz_or, 0, qkv_h.size() * sizeof(float)))) return st;
                    if (z_sep_buf) {
                        z_h.resize(static_cast<std::size_t>(seq_q) * v_dim);
                        if (!(st = adev.copy_from_device(z_h.data(), *z_sep_buf, 0, z_h.size() * sizeof(float)))) return st;
                    }
                }

                std::vector<float> a_h, b_h;
                if (has_merged_ba) {
                    std::vector<float> ba_h(static_cast<std::size_t>(seq_q) * ba_cols);
                    if (!(st = adev.copy_from_device(ba_h.data(), *ba_buf, 0, ba_h.size() * sizeof(float)))) return st;
                    b_h.resize(static_cast<std::size_t>(seq_q) * nv);
                    a_h.resize(static_cast<std::size_t>(seq_q) * nv);
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const float* row = ba_h.data() + static_cast<std::size_t>(t) * ba_cols;
                        std::memcpy(b_h.data() + static_cast<std::size_t>(t) * nv, row, nv * sizeof(float));
                        std::memcpy(a_h.data() + static_cast<std::size_t>(t) * nv, row + nv, nv * sizeof(float));
                    }
                } else {
                    if (ba_buf) {
                        b_h.resize(static_cast<std::size_t>(seq_q) * R * nv);
                        if (!(st = adev.copy_from_device(b_h.data(), *ba_buf, 0, b_h.size() * sizeof(float)))) return st;
                    }
                    if (a_sep_buf) {
                        const uint32_t a_cols = lw.gdn_is_kda ? (nv * hk) : nv;
                        a_h.resize(static_cast<std::size_t>(seq_q) * a_cols);
                        if (!(st = adev.copy_from_device(a_h.data(), *a_sep_buf, 0, a_h.size() * sizeof(float)))) return st;
                    }
                }

                std::vector<float> gdn_out_h(static_cast<std::size_t>(seq_q) * v_dim);
                GdnStepInputs gin{};
                gin.seq_len = seq_q;
                gin.qkv = qkv_h.data();
                gin.conv_weight = lw.gdn_conv_w.empty() ? nullptr : lw.gdn_conv_w.data();
                gin.conv_bias   = lw.gdn_conv_b.empty() ? nullptr : lw.gdn_conv_b.data();
                gin.alpha       = a_h.empty() ? nullptr : a_h.data();
                gin.a_log       = lw.gdn_a_log.empty() ? nullptr : lw.gdn_a_log.data();
                gin.dt_bias     = lw.gdn_dt_bias.empty() ? nullptr : lw.gdn_dt_bias.data();
                gin.a_is_neg_exp = lw.gdn_a_is_neg_exp;
                gin.beta_in     = b_h.empty() ? nullptr : b_h.data();
                gin.z_gate      = z_h.empty() ? nullptr : z_h.data();
                gin.norm_weight = lw.gdn_norm_w.empty() ? nullptr : lw.gdn_norm_w.data();
                gin.norm_eps    = cfg_.rms_norm_eps;
                gin.sigmoid_gate = cfg_.gdn_sigmoid_gate;
                gin.tiled_v_heads = cfg_.gdn_tiled_v_heads;
                gin.householder_count = R;
                gin.decay_min = cfg_.gdn_decay_min;
                gin.gate_before_norm = cfg_.gdn_gate_before_norm;
                gin.channel_wise_decay = lw.gdn_is_kda;
                gin.dt_bias_per_channel = lw.gdn_is_kda && (lw.gdn_dt_bias.size() >= static_cast<std::size_t>(nv) * hk);
                gdn_step_f32(lw.gdn_state, gin, gdn_out_h.data());

                if (!(st = adev.copy_to_device(**gdn_o_or, 0, gdn_out_h.data(), gdn_out_h.size() * sizeof(float)))) return st;
            }
            tp_mark(adev, tp_gdn_step_ms);
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **gdn_o_or, lw.gdn_out, *proj_out,
                                  seq_q, H, v_dim))) return st;
            tp_mark(adev, tp_gdn_out_ms);
        } else if (cfg_.is_mla() && (lw.wkv_a.buf || !lw.has_own_kv)) {
            // DeepSeek-V2/V3/R1/V3.1/V3.2/V4.1 / Kimi-K2/K3 / GLM-4.5-Lite/5/5.3/5.4 Multi-Head Latent Attention (MLA):
            // Persistent scratch, YaRN RoPE + mscale_all_dim, CSA2 kv_source/IndexShare, DSA, & Kimi-K3 Gated MLA.
            const uint32_t nope_d = cfg_.qk_nope_head_dim;
            const uint32_t rope_d = cfg_.qk_rope_head_dim;
            const uint32_t v_d = cfg_.v_head_dim;
            const uint32_t qk_d = nope_d + rope_d;  // == cfg_.head_dim
            const std::size_t q_bytes = static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float);

            auto q_buf_or = ensure_scratch(adev, asc.q, q_bytes);
            if (!q_buf_or) return q_buf_or.status();
            BufferPtr q_buf = *q_buf_or;
            BufferPtr q_lat_saved;
            if (lw.wq_a.buf) {
                const std::size_t ql_bytes = static_cast<std::size_t>(seq_q) * cfg_.q_lora_rank * sizeof(float);
                auto q_lat_or = ensure_scratch(adev, asc.gate, ql_bytes);
                if (!q_lat_or) return q_lat_or.status();
                BufferPtr q_lat = *q_lat_or;
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq_a, *q_lat,
                                      seq_q, cfg_.q_lora_rank, H))) return st;
                if (lw.q_a_norm.buf) {
                    auto q_lat_n_or = ensure_scratch(adev, asc.up, ql_bytes);
                    if (!q_lat_n_or) return q_lat_n_or.status();
                    if (!(st = adev.op_rmsnorm(as, *q_lat, *lw.q_a_norm.buf, **q_lat_n_or,
                                               {.rows = seq_q, .cols = cfg_.q_lora_rank, .eps = cfg_.rms_norm_eps}))) return st;
                    q_lat = *q_lat_n_or;
                }
                q_lat_saved = q_lat;
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *q_lat, lw.wq_b, *q_buf,
                                      seq_q, Q_dim, cfg_.q_lora_rank))) return st;
            } else {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, *q_buf,
                                      seq_q, Q_dim, H))) return st;
            }

            std::vector<float> q_host(static_cast<std::size_t>(seq_q) * Q_dim);
            if (!(st = adev.copy_from_device(q_host.data(), *q_buf, 0, q_bytes))) return st;
            std::vector<float> q_pe_host(static_cast<std::size_t>(seq_q) * cfg_.num_heads * rope_d);
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                    const float* qh = q_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * qk_d;
                    std::memcpy(q_pe_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * rope_d,
                                qh + nope_d, rope_d * sizeof(float));
                }
            }
            arch_apply_rope_yarn_f32(q_pe_host.data(), seq_q, cfg_.num_heads, rope_d, rope_d, pos_offset,
                                     cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                                     cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                     cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                    const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
                    std::memcpy(q_host.data() + h_idx * qk_d + nope_d,
                                q_pe_host.data() + h_idx * rope_d, rope_d * sizeof(float));
                }
            }
            auto attn_out_or = ensure_scratch(adev, asc.attn_out, q_bytes);
            if (!attn_out_or) return Status::out_of_memory("MLA scratch failed");
            BufferPtr attn_out = *attn_out_or;
            if (!(st = adev.copy_to_device(*q_buf, 0, q_host.data(), q_bytes))) return st;

            if (lw.has_own_kv && lw.wkv_a.buf) {
                const uint32_t kv_a_dim = cfg_.kv_lora_rank + rope_d;
                const std::size_t kva_bytes = static_cast<std::size_t>(seq_q) * kv_a_dim * sizeof(float);
                auto kv_a_or = ensure_scratch(adev, asc.k, kva_bytes);
                if (!kv_a_or) return kv_a_or.status();
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wkv_a, **kv_a_or,
                                      seq_q, kv_a_dim, H))) return st;

                std::vector<float> kv_a_host(static_cast<std::size_t>(seq_q) * kv_a_dim);
                if (!(st = adev.copy_from_device(kv_a_host.data(), **kv_a_or, 0, kva_bytes))) return st;

                std::vector<float> c_kv_host(static_cast<std::size_t>(seq_q) * cfg_.kv_lora_rank);
                std::vector<float> k_pe_host(static_cast<std::size_t>(seq_q) * rope_d);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    const float* row = kv_a_host.data() + static_cast<std::size_t>(t) * kv_a_dim;
                    std::memcpy(c_kv_host.data() + static_cast<std::size_t>(t) * cfg_.kv_lora_rank,
                                row, cfg_.kv_lora_rank * sizeof(float));
                    std::memcpy(k_pe_host.data() + static_cast<std::size_t>(t) * rope_d,
                                row + cfg_.kv_lora_rank, rope_d * sizeof(float));
                }

                const std::size_t ckv_bytes = c_kv_host.size() * sizeof(float);
                auto c_kv_or = ensure_scratch(adev, asc.v, ckv_bytes);
                if (!c_kv_or) return c_kv_or.status();
                BufferPtr c_kv_buf = *c_kv_or;
                if (!(st = adev.copy_to_device(*c_kv_buf, 0, c_kv_host.data(), ckv_bytes))) return st;
                if (lw.kv_a_norm.buf) {
                    auto c_kv_n_or = ensure_scratch(adev, asc.act, ckv_bytes);
                    if (!c_kv_n_or) return c_kv_n_or.status();
                    if (!(st = adev.op_rmsnorm(as, *c_kv_buf, *lw.kv_a_norm.buf, **c_kv_n_or,
                                               {.rows = seq_q, .cols = cfg_.kv_lora_rank, .eps = cfg_.rms_norm_eps}))) return st;
                    c_kv_buf = *c_kv_n_or;
                }

                const uint32_t kv_b_dim = cfg_.num_heads * (nope_d + v_d);
                const std::size_t kvb_bytes = static_cast<std::size_t>(seq_q) * kv_b_dim * sizeof(float);
                auto kv_b_or = ensure_scratch(adev, asc.gdn_qkvz, kvb_bytes);
                if (!kv_b_or) return kv_b_or.status();
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *c_kv_buf, lw.wkv_b, **kv_b_or,
                                      seq_q, kv_b_dim, cfg_.kv_lora_rank))) return st;

                std::vector<float> kv_b_host(static_cast<std::size_t>(seq_q) * kv_b_dim);
                if (!(st = adev.copy_from_device(kv_b_host.data(), **kv_b_or, 0, kvb_bytes))) return st;

                arch_apply_rope_yarn_f32(k_pe_host.data(), seq_q, 1u, rope_d, rope_d, pos_offset,
                                         cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                                         cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                         cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);

                std::vector<float> k_full(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
                std::vector<float> v_full(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    const float* kpe = k_pe_host.data() + static_cast<std::size_t>(t) * rope_d;
                    for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                        const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
                        const float* kv_h = kv_b_host.data() + h_idx * (nope_d + v_d);
                        std::memcpy(k_full.data() + h_idx * qk_d, kv_h, nope_d * sizeof(float));
                        std::memcpy(k_full.data() + h_idx * qk_d + nope_d, kpe, rope_d * sizeof(float));
                        std::memcpy(v_full.data() + h_idx * qk_d, kv_h + nope_d,
                                    std::min(v_d, qk_d) * sizeof(float));
                    }
                }
                auto k_ready_or = ensure_scratch(adev, asc.k, q_bytes);
                auto v_ready_or = ensure_scratch(adev, asc.v, q_bytes);
                if (!k_ready_or || !v_ready_or) return Status::out_of_memory("MLA KV scratch failed");
                if (!(st = adev.copy_to_device(**k_ready_or, 0, k_full.data(), q_bytes))) return st;
                if (!(st = adev.copy_to_device(**v_ready_or, 0, v_full.data(), q_bytes))) return st;
                if (!(st = kv_cache_.append(kv_slot, pos_offset, seq_q, **k_ready_or, **v_ready_or))) return st;
            }
            const uint32_t seq_kv = pos_offset + seq_q;
            const float mla_scale = cfg_.mla_attn_scale();

            // Determine IndexShare source (cross-layer DeepSeek-V4.1/GLM-5.3 OR cross-loop GLM-5.4)
            const uint32_t idx_src_phys = cfg_.layer_index_src(l);
            uint32_t idx_share_app = app;
            if (cfg_.index_share_across_loops && app != phys_first_app[l] && !dsa_app_sel[phys_first_app[l]].empty()) {
                idx_share_app = phys_first_app[l];
            } else if (idx_src_phys != l && idx_src_phys < phys_first_app.size() &&
                       phys_first_app[idx_src_phys] < app && !dsa_app_sel[phys_first_app[idx_src_phys]].empty()) {
                idx_share_app = phys_first_app[idx_src_phys];
            }

            bool dsa_sparse_done = false;
            const bool can_run_dsa = (lw.dsa_idx.active && q_lat_saved && idx_share_app == app);
            const bool can_reuse_dsa = (idx_share_app != app && !dsa_app_sel[idx_share_app].empty());
            if (can_run_dsa) {
                const uint32_t inh = cfg_.indexer_head_count;
                const uint32_t ihd = cfg_.indexer_head_dim;
                const uint32_t itk = cfg_.indexer_top_k;
                const std::size_t qi_b = static_cast<std::size_t>(seq_q) * inh * ihd * sizeof(float);
                const std::size_t ki_b = static_cast<std::size_t>(seq_q) * ihd * sizeof(float);
                const std::size_t wi_b = static_cast<std::size_t>(seq_q) * inh * sizeof(float);
                auto qi_or = ensure_scratch(adev, asc.gdn_out, qi_b);
                auto ki_or = ensure_scratch(adev, asc.gdn_ba, ki_b);
                auto wi_or = ensure_scratch(adev, asc.act, wi_b);
                if (!qi_or || !ki_or || !wi_or) return Status::out_of_memory("DSA indexer scratch failed");
                if (!(st = adev.op_gemm(as, *q_lat_saved, *lw.dsa_idx.wq_b.buf, **qi_or,
                                        {.M = seq_q, .N = inh * ihd, .K = cfg_.q_lora_rank, .trans_b = true, .b_dtype = lw.dsa_idx.wq_b.dtype}))) return st;
                if (!(st = adev.op_gemm(as, *norm_buf, *lw.dsa_idx.wk.buf, **ki_or,
                                        {.M = seq_q, .N = ihd, .K = H, .trans_b = true, .b_dtype = lw.dsa_idx.wk.dtype}))) return st;
                if (!(st = adev.op_gemm(as, *norm_buf, *lw.dsa_idx.weights_proj.buf, **wi_or,
                                        {.M = seq_q, .N = inh, .K = H, .trans_b = true, .b_dtype = lw.dsa_idx.weights_proj.dtype}))) return st;
                std::vector<float> qi_h(static_cast<std::size_t>(seq_q) * inh * ihd);
                std::vector<float> ki_h(static_cast<std::size_t>(seq_q) * ihd);
                std::vector<float> wi_h(static_cast<std::size_t>(seq_q) * inh);
                if (!(st = adev.copy_from_device(qi_h.data(), **qi_or, 0, qi_b))) return st;
                if (!(st = adev.copy_from_device(ki_h.data(), **ki_or, 0, ki_b))) return st;
                if (!(st = adev.copy_from_device(wi_h.data(), **wi_or, 0, wi_b))) return st;
                if (!lw.dsa_idx.k_norm_w.empty()) {
                    arch_layernorm_f32_rows(ki_h.data(), lw.dsa_idx.k_norm_w.data(),
                                            lw.dsa_idx.k_norm_b.empty() ? nullptr : lw.dsa_idx.k_norm_b.data(),
                                            ki_h.data(), seq_q, ihd, cfg_.layer_norm_eps);
                }
                const uint32_t idx_rdim = std::min(rope_d, ihd);
                arch_apply_rope_yarn_f32(qi_h.data(), seq_q, inh, ihd, idx_rdim, pos_offset,
                                         cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                                         cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                         cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);
                arch_apply_rope_yarn_f32(ki_h.data(), seq_q, 1u, ihd, idx_rdim, pos_offset,
                                         cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                                         cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                         cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);
                auto& kc_slot = (app < dsa_app_k_caches_.size() && !dsa_app_k_caches_[app].empty())
                                    ? dsa_app_k_caches_[app] : lw.dsa_idx.k_cache;
                if (kc_slot.size() < static_cast<std::size_t>(seq_kv) * ihd) {
                    kc_slot.resize(static_cast<std::size_t>(seq_kv) * ihd, 0.0f);
                }
                std::memcpy(kc_slot.data() + static_cast<std::size_t>(pos_offset) * ihd, ki_h.data(), ki_b);

                dsa_app_sel[app].resize(seq_q);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    arch_dsa_select_tokens_f32(
                        qi_h.data() + static_cast<std::size_t>(t) * inh * ihd,
                        wi_h.data() + static_cast<std::size_t>(t) * inh,
                        kc_slot.data(), pos_offset + t, inh, ihd, itk,
                        cfg_.indexer_local_window, cfg_.indexer_candidate_block_size,
                        cfg_.indexer_candidate_topk_blocks, dsa_app_sel[app][t]);
                }
            }
            if ((can_run_dsa || can_reuse_dsa) && kv_cache_.kv_dtype() == KVDType::F32) {
                const auto& sel_all = dsa_app_sel[idx_share_app];
                bool any_sparse = false;
                for (uint32_t t = 0; t < seq_q && t < sel_all.size(); ++t) {
                    if (sel_all[t].size() < pos_offset + t + 1u) { any_sparse = true; break; }
                }
                if (any_sparse) {
                    const std::size_t kv_tot = static_cast<std::size_t>(seq_kv) * Q_dim;
                    std::vector<float> k_all(kv_tot), v_all(kv_tot);
                    if (!(st = adev.copy_from_device(k_all.data(), kv_cache_.k_buffer(kv_slot), 0, kv_tot * sizeof(float)))) return st;
                    if (!(st = adev.copy_from_device(v_all.data(), kv_cache_.v_buffer(kv_slot), 0, kv_tot * sizeof(float)))) return st;
                    std::vector<float> ao_sparse(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
                    std::vector<float> logits_buf;
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const auto& sel = sel_all[t];
                        const uint32_t ns = static_cast<uint32_t>(sel.size());
                        logits_buf.resize(ns);
                        for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                            const float* qh = q_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * qk_d;
                            float mx = -3.402823466e+38f;
                            for (uint32_t si = 0; si < ns; ++si) {
                                const float* kh = k_all.data() + (static_cast<std::size_t>(sel[si]) * cfg_.num_heads + h) * qk_d;
                                float dp = 0.0f;
                                for (uint32_t d = 0; d < qk_d; ++d) dp += qh[d] * kh[d];
                                dp *= mla_scale;
                                logits_buf[si] = dp;
                                if (dp > mx) mx = dp;
                            }
                            float es = 0.0f;
                            for (uint32_t si = 0; si < ns; ++si) { logits_buf[si] = std::exp(logits_buf[si] - mx); es += logits_buf[si]; }
                            const float inv_e = 1.0f / std::max(es, 1e-12f);
                            float* oh = ao_sparse.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * qk_d;
                            for (uint32_t si = 0; si < ns; ++si) {
                                const float pr = logits_buf[si] * inv_e;
                                const float* vh = v_all.data() + (static_cast<std::size_t>(sel[si]) * cfg_.num_heads + h) * qk_d;
                                for (uint32_t d = 0; d < std::min(v_d, qk_d); ++d) oh[d] += pr * vh[d];
                            }
                        }
                    }
                    if (!(st = adev.copy_to_device(*attn_out, 0, ao_sparse.data(), q_bytes))) return st;
                    dsa_sparse_done = true;
                }
            }

            if (!dsa_sparse_done) {
                if (!(st = adev.op_attention(as, *q_buf, kv_cache_.k_buffer(kv_slot), kv_cache_.v_buffer(kv_slot), *attn_out,
                                             {.seq_q = seq_q, .seq_kv = seq_kv,
                                              .n_heads = cfg_.num_heads, .n_kv_heads = cfg_.num_heads,
                                              .head_dim = qk_d, .pos_offset = pos_offset,
                                              .scale = mla_scale, .causal = true,
                                              .sliding_window = layer_sliding_window(l),
                                              .logit_softcap = cfg_.attn_logit_softcapping,
                                              .kv_dtype = kv_cache_.kv_dtype()}))) return st;
            }

            const uint32_t mla_o_cols = cfg_.num_heads * v_d;
            BufferPtr mla_o_in = attn_out;
            if (v_d != qk_d) {
                std::vector<float> ao_host(static_cast<std::size_t>(seq_q) * Q_dim);
                if (!(st = adev.copy_from_device(ao_host.data(), *attn_out, 0, q_bytes))) return st;
                std::vector<float> ao_packed(static_cast<std::size_t>(seq_q) * mla_o_cols);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                        const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
                        std::memcpy(ao_packed.data() + h_idx * v_d,
                                    ao_host.data() + h_idx * qk_d, v_d * sizeof(float));
                    }
                }
                const std::size_t aov_b = ao_packed.size() * sizeof(float);
                auto ao_v_or = ensure_scratch(adev, asc.q, aov_b);
                if (!ao_v_or) return ao_v_or.status();
                if (!(st = adev.copy_to_device(**ao_v_or, 0, ao_packed.data(), aov_b))) return st;
                mla_o_in = *ao_v_or;
            }
            if (lw.attn_gate.buf) {
                const std::size_t og_b = static_cast<std::size_t>(seq_q) * mla_o_cols * sizeof(float);
                auto og_or = ensure_scratch(adev, asc.q_gate, og_b);
                if (!og_or) return og_or.status();
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.attn_gate, **og_or,
                                      seq_q, mla_o_cols, H))) return st;
                const SigmoidMulParams smp{.rows = seq_q, .cols = mla_o_cols, .scalar_gate = false};
                if (!adev.op_sigmoid_mul(as, **og_or, *mla_o_in, smp).is_ok()) {
                    std::vector<float> ao_h(static_cast<std::size_t>(seq_q) * mla_o_cols);
                    std::vector<float> og_h(static_cast<std::size_t>(seq_q) * mla_o_cols);
                    if (!(st = adev.copy_from_device(ao_h.data(), *mla_o_in, 0, og_b))) return st;
                    if (!(st = adev.copy_from_device(og_h.data(), **og_or, 0, og_b))) return st;
                    for (std::size_t i = 0; i < ao_h.size(); ++i) ao_h[i] *= arch_sigmoid_f32(og_h[i]);
                    if (!(st = adev.copy_to_device(*mla_o_in, 0, ao_h.data(), og_b))) return st;
                }
            }
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *mla_o_in, lw.wo, *proj_out,
                                  seq_q, H, mla_o_cols))) return st;
        } else {
            const uint32_t layer_hd = (lw.layer_head_dim > 0u) ? lw.layer_head_dim : cfg_.head_dim;
            const uint32_t Q_dim = cfg_.num_heads * layer_hd;
            const uint32_t layer_kvh = cfg_.layer_num_kv_heads(l);
            const uint32_t layer_kv_dim = layer_kvh * layer_hd;
            const uint32_t layer_rdim = cfg_.layer_rdim(l);
            const bool has_sep_gate = (lw.attn_gate.buf != nullptr);
            const bool has_any_gate = lw.attn_has_output_gate || has_sep_gate;
            // Alias attention scratch into dead GDN buffers (saves 25-69 MiB VRAM on hybrid GDN/Attn models!):
            // - Non-gated (NemoChonk): q -> asc.gdn_qkvz, attn_out -> asc.gdn_out
            // - Gated (Qwen4 / Muse Glimmer): q -> asc.q, gate -> asc.gdn_out, attn_out -> asc.gdn_qkvz!
            auto& q_slot = has_any_gate ? asc.q : asc.gdn_qkvz;
            auto q_buf_or = ensure_scratch(adev, q_slot, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
            auto k_buf_or = ensure_scratch(adev, asc.k, static_cast<std::size_t>(seq_q) * layer_kv_dim * sizeof(float));
            auto v_buf_or = ensure_scratch(adev, asc.v, static_cast<std::size_t>(seq_q) * layer_kv_dim * sizeof(float));
            auto& ao_slot = has_any_gate ? asc.gdn_qkvz : asc.gdn_out;
            const std::size_t ao_need = lw.attn_has_output_gate
                ? (static_cast<std::size_t>(seq_q) * 2u * Q_dim * sizeof(float))
                : (static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
            auto attn_out_or = ensure_scratch(adev, ao_slot, ao_need);
            if (!q_buf_or || !k_buf_or || !v_buf_or || !attn_out_or) {
                return Status::out_of_memory("attention scratch allocation failed");
            }
            BufferPtr q_buf = *q_buf_or;
            BufferPtr k_buf = *k_buf_or;
            BufferPtr v_buf = *v_buf_or;
            BufferPtr attn_out = *attn_out_or;
            BufferPtr q_gate_buf;

            if (has_sep_gate) {
                auto g_or = ensure_scratch(adev, asc.gdn_out, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
                if (!g_or) return Status::out_of_memory("separate attention gate scratch failed");
                q_gate_buf = *g_or;
                static const bool disable_multi_qgkv = []() {
                    const char* v = std::getenv("SI_DISABLE_MULTI_GEMM");
                    return v && v[0] == '1';
                }();
                bool fused_qgkv = false;
                if (!lw.prefill_npu_dev && seq_q <= 6u &&
                    lw.wq.dtype == lw.attn_gate.dtype && lw.wq.dtype == lw.wk.dtype && lw.wq.dtype == lw.wv.dtype &&
                    (lw.wq.dtype == DType::NVFP4_SPLIT || lw.wq.dtype == DType::MXFP8)) {
                    if (adev.op_fused_qkvg(as, *norm_buf, *lw.wq.buf, lw.attn_gate.buf.get(), *lw.wk.buf, *lw.wv.buf,
                                           *q_buf, q_gate_buf.get(), *k_buf, *v_buf, seq_q,
                                           Q_dim, Q_dim, layer_kv_dim, layer_kv_dim, H,
                                           lw.wq.dtype, lw.wq.tensor_scale, lw.attn_gate.tensor_scale,
                                           lw.wk.tensor_scale, lw.wv.tensor_scale, true).is_ok()) {
                        fused_qgkv = true;
                    }
                }
                if (!fused_qgkv && !disable_multi_qgkv && !lw.prefill_npu_dev &&
                    lw.wq.dtype == lw.attn_gate.dtype && lw.wq.dtype == lw.wk.dtype && lw.wq.dtype == lw.wv.dtype &&
                    ((lw.wq.dtype == DType::NVFP4 && (seq_q <= 12u || seq_q >= 16u)) ||
                     (lw.wq.dtype == DType::Q8_0 && seq_q >= 1u && seq_q <= 12u))) {
                    const Device::GemmMultiOut mouts[4] = {
                        {lw.wq.buf.get(),        q_buf.get(),      Q_dim,        0u, Q_dim,        lw.wq.dtype,        lw.wq.tensor_scale,        0.0f},
                        {lw.attn_gate.buf.get(), q_gate_buf.get(), Q_dim,        0u, Q_dim,        lw.attn_gate.dtype, lw.attn_gate.tensor_scale, 0.0f},
                        {lw.wk.buf.get(),        k_buf.get(),      layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype,        lw.wk.tensor_scale,        0.0f},
                        {lw.wv.buf.get(),        v_buf.get(),      layer_kv_dim, 0u, layer_kv_dim, lw.wv.dtype,        lw.wv.tensor_scale,        0.0f},
                    };
                    if (adev.op_gemm_multi(as, *norm_buf, mouts, 4u, seq_q, H).is_ok()) fused_qgkv = true;
                }
                if (!fused_qgkv) {
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, *q_buf, seq_q, Q_dim, H))) return st;
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.attn_gate, *q_gate_buf, seq_q, Q_dim, H))) return st;
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wk, *k_buf, seq_q, layer_kv_dim, H))) return st;
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wv, *v_buf, seq_q, layer_kv_dim, H))) return st;
                }
            } else if (lw.attn_has_output_gate) {
                auto qg_or = ensure_scratch(adev, asc.gdn_qkvz, static_cast<std::size_t>(seq_q) * 2u * Q_dim * sizeof(float));
                auto g_or  = ensure_scratch(adev, asc.gdn_out, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
                if (!qg_or || !g_or) return Status::out_of_memory("gated attention scratch failed");
                q_gate_buf = *g_or;
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, **qg_or, seq_q, 2u * Q_dim, H))) return st;
                const QGateSplitParams sp{.tokens = seq_q, .n_heads = cfg_.num_heads, .head_dim = cfg_.head_dim};
                if (!adev.op_q_gate_split(as, **qg_or, *q_buf, *q_gate_buf, sp).is_ok()) {
                    std::vector<float> qg_h(static_cast<std::size_t>(seq_q) * 2u * Q_dim);
                    std::vector<float> q_h(static_cast<std::size_t>(seq_q) * Q_dim);
                    std::vector<float> g_h(static_cast<std::size_t>(seq_q) * Q_dim);
                    if (!(st = adev.copy_from_device(qg_h.data(), **qg_or, 0, qg_h.size() * sizeof(float)))) return st;
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                            const std::size_t src = (static_cast<std::size_t>(t) * cfg_.num_heads + h) * (2u * cfg_.head_dim);
                            const std::size_t dst = (static_cast<std::size_t>(t) * cfg_.num_heads + h) * cfg_.head_dim;
                            std::memcpy(q_h.data() + dst, qg_h.data() + src, cfg_.head_dim * sizeof(float));
                            std::memcpy(g_h.data() + dst, qg_h.data() + src + cfg_.head_dim, cfg_.head_dim * sizeof(float));
                        }
                    }
                    if (!(st = adev.copy_to_device(*q_buf, 0, q_h.data(), q_h.size() * sizeof(float)))) return st;
                    if (!(st = adev.copy_to_device(*q_gate_buf, 0, g_h.data(), g_h.size() * sizeof(float)))) return st;
                }
            } else if (!lw.has_own_kv) {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, *q_buf, seq_q, Q_dim, H))) return st;
            } else {
                const bool stream_qkv_gpu =
                    (adev.info().kind == DeviceKind::Cpu && dense_prefill_gpu_ != nullptr &&
                     seq_q >= dense_gpu_stream_min_m() && !active_lora_ &&
                     (H & 63u) == 0u && Q_dim >= 256u &&
                     dtype_supports_dense_gpu_stream(lw.wq.dtype) &&
                     lw.wq.buf && lw.wq.buf->host_ptr() && norm_buf->host_ptr() && q_buf->host_ptr() &&
                     (!lw.has_own_kv || (layer_kv_dim >= 256u && dtype_supports_dense_gpu_stream(lw.wk.dtype) &&
                                         lw.wk.buf && lw.wk.buf->host_ptr() && k_buf->host_ptr() &&
                                         (lw.attn_k_eq_v || (dtype_supports_dense_gpu_stream(lw.wv.dtype) &&
                                                             lw.wv.buf && lw.wv.buf->host_ptr() && v_buf->host_ptr())))));
                const bool use_npu_qkv = stream_qkv_gpu || !lw.has_own_kv || lw.attn_k_eq_v ||
                                         (lw.prefill_npu_dev && (seq_q >= lw.npu_prefill_thresh) &&
                                          (lw.wq.npu_buf || lw.wk.npu_buf || lw.wv.npu_buf));
                bool fused_qkv_done = false;
                if (stream_qkv_gpu) {
                    // Double-buffered PCIe -> GPU Tensor Core QKV prefill streaming (1 norm upload, overlapped H2D+GEMM!)
                    Device& gdev = *dense_prefill_gpu_;
                    Stream& gs = gdev.default_stream();
                    DeviceScratch& gsc = scratch_for(gdev);
                    const std::size_t a_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
                    const std::size_t q_bytes = static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float);
                    const std::size_t kv_bytes = static_cast<std::size_t>(seq_q) * layer_kv_dim * sizeof(float);
                    std::size_t max_w = lw.wq.buf->size_bytes();
                    if (lw.has_own_kv) {
                        max_w = std::max(max_w, lw.wk.buf->size_bytes());
                        if (!lw.attn_k_eq_v) max_w = std::max(max_w, lw.wv.buf->size_bytes());
                    }
                    const std::size_t max_out = std::max(q_bytes, lw.has_own_kv ? kv_bytes : 0u);
                    std::size_t need_new = 0u;
                    if (!gsc.norm || gsc.norm->size_bytes() < a_bytes) need_new += a_bytes;
                    if (!gsc.q    || gsc.q->size_bytes()    < max_out) need_new += max_out;
                    if (!dense_stream_stage_[0] || dense_stream_stage_[0]->size_bytes() < max_w) need_new += max_w;
                    const bool want_db = lw.has_own_kv;
                    const uint64_t free_vram = (need_new > 0u || (want_db && (!dense_stream_stage_[1] || dense_stream_stage_[1]->size_bytes() < max_w)))
                                                   ? gdev.query_free_mem_bytes() : (1ull << 40);
                    constexpr uint64_t kHeadroom = 128ull << 20;
                    if (free_vram >= need_new + kHeadroom) {
                        bool ok = true;
                        if (!gsc.norm || gsc.norm->size_bytes() < a_bytes) {
                            gsc.norm.reset();
                            auto b = gdev.allocate(a_bytes, MemDomain::DeviceLocal);
                            if (b) gsc.norm = std::move(*b); else ok = false;
                        }
                        if (ok && (!gsc.q || gsc.q->size_bytes() < max_out)) {
                            gsc.q.reset();
                            auto b = gdev.allocate(max_out, MemDomain::DeviceLocal);
                            if (b) gsc.q = std::move(*b); else ok = false;
                        }
                        if (ok && (!dense_stream_stage_[0] || dense_stream_stage_[0]->size_bytes() < max_w)) {
                            dense_stream_stage_[0].reset();
                            auto b = gdev.allocate(max_w, MemDomain::DeviceLocal);
                            if (b) dense_stream_stage_[0] = std::move(*b); else ok = false;
                        }
                        bool use_db = false;
                        if (ok && want_db) {
                            if (dense_stream_stage_[1] && dense_stream_stage_[1]->size_bytes() >= max_w) {
                                use_db = true;
                            } else if (gdev.query_free_mem_bytes() >= max_w + kHeadroom) {
                                dense_stream_stage_[1].reset();
                                auto b = gdev.allocate(max_w, MemDomain::DeviceLocal);
                                if (b) { dense_stream_stage_[1] = std::move(*b); use_db = true; }
                            }
                        }
                        if (ok) {
                            const bool p_q = pin_dense_host_once(gdev, lw.wq.buf->host_ptr(), lw.wq.buf->size_bytes());
                            const bool p_k = lw.has_own_kv ? pin_dense_host_once(gdev, lw.wk.buf->host_ptr(), lw.wk.buf->size_bytes()) : false;
                            const bool p_v = (lw.has_own_kv && !lw.attn_k_eq_v) ? pin_dense_host_once(gdev, lw.wv.buf->host_ptr(), lw.wv.buf->size_bytes()) : false;
                            Status gst = gdev.copy_to_device_async(gs, *gsc.norm, 0u, norm_buf->host_ptr(), a_bytes);
                            if (gst) gst = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.wq.buf->host_ptr(), lw.wq.buf->size_bytes(), 0u, p_q);
                            if (gst && lw.has_own_kv && use_db) {
                                gst = gdev.copy_to_device_bg_async(*dense_stream_stage_[1], 0u, lw.wk.buf->host_ptr(), lw.wk.buf->size_bytes(), 1u, p_k);
                            }
                            if (gst) gst = gdev.wait_bg_copy_on_stream(gs, 0u);
                            if (gst) gst = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[0], *gsc.q,
                                                        {.M = seq_q, .N = Q_dim, .K = H, .trans_b = true,
                                                         .alpha = lw.wq.tensor_scale, .b_dtype = lw.wq.dtype,
                                                         .nvfp4_uniform_d = query_dense_nvfp4_uniform_d(lw.wq)});
                            if (gst && lw.has_own_kv && !lw.attn_k_eq_v && use_db) {
                                // Stage V into slot 0 while Q finishes & copies back!
                                gst = gdev.record_compute_event(gs, 0u);
                                if (gst) gst = gdev.wait_compute_event_on_bg(0u);
                                if (gst) gst = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.wv.buf->host_ptr(), lw.wv.buf->size_bytes(), 0u, p_v);
                            }
                            if (gst) gst = gdev.copy_from_device(q_buf->host_ptr(), *gsc.q, 0u, q_bytes);
                            if (gst && lw.has_own_kv) {
                                const uint32_t k_slot = use_db ? 1u : 0u;
                                if (!use_db) {
                                    gst = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.wk.buf->host_ptr(), lw.wk.buf->size_bytes(), 0u, p_k);
                                }
                                if (gst) gst = gdev.wait_bg_copy_on_stream(gs, k_slot);
                                if (gst) gst = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[k_slot], *gsc.q,
                                                            {.M = seq_q, .N = layer_kv_dim, .K = H, .trans_b = true,
                                                             .alpha = lw.wk.tensor_scale, .b_dtype = lw.wk.dtype,
                                                             .nvfp4_uniform_d = query_dense_nvfp4_uniform_d(lw.wk)});
                                if (gst) gst = gdev.copy_from_device(k_buf->host_ptr(), *gsc.q, 0u, kv_bytes);
                                if (gst) {
                                    if (lw.attn_k_eq_v) {
                                        v_buf = k_buf;
                                    } else {
                                        if (!use_db) {
                                            gst = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.wv.buf->host_ptr(), lw.wv.buf->size_bytes(), 0u, p_v);
                                        }
                                        if (gst) gst = gdev.wait_bg_copy_on_stream(gs, 0u);
                                        if (gst) gst = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[0], *gsc.q,
                                                                    {.M = seq_q, .N = layer_kv_dim, .K = H, .trans_b = true,
                                                                     .alpha = lw.wv.tensor_scale, .b_dtype = lw.wv.dtype,
                                                                     .nvfp4_uniform_d = query_dense_nvfp4_uniform_d(lw.wv)});
                                        if (gst) gst = gdev.copy_from_device(v_buf->host_ptr(), *gsc.q, 0u, kv_bytes);
                                    }
                                }
                            }
                            if (gst) fused_qkv_done = true;
                        }
                    }
                }
                static const bool disable_multi_qkv = []() {
                    const char* v = std::getenv("SI_DISABLE_MULTI_GEMM");
                    return v && v[0] == '1';
                }();
                if (!fused_qkv_done && !use_npu_qkv && active_task_id_ < 0) {
                    if (!disable_multi_qkv && seq_q >= 1u && seq_q <= 12u && lw.has_own_kv && lw.attn_k_eq_v &&
                        lw.wq.dtype == lw.wk.dtype && (lw.wq.dtype == DType::Q8_0 || lw.wq.dtype == DType::NVFP4)) {
                        const Device::GemmMultiOut mouts[2] = {
                            {lw.wq.buf.get(), q_buf.get(), Q_dim, 0u, Q_dim, lw.wq.dtype, lw.wq.tensor_scale, 0.0f},
                            {lw.wk.buf.get(), k_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype, lw.wk.tensor_scale, 0.0f},
                        };
                        if (adev.op_gemm_multi(as, *norm_buf, mouts, 2u, seq_q, H).is_ok()) {
                            v_buf = k_buf;
                            fused_qkv_done = true;
                        }
                    }
                    if (!fused_qkv_done && !disable_multi_qkv && seq_q >= 1u && seq_q <= 12u && lw.has_own_kv && !lw.attn_k_eq_v &&
                        lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                        const Device::GemmMultiOut mouts[3] = {
                            {lw.wq.buf.get(), q_buf.get(), Q_dim, 0u, Q_dim, lw.wq.dtype, lw.wq.tensor_scale, 0.0f},
                            {lw.wk.buf.get(), k_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype, lw.wk.tensor_scale, 0.0f},
                            {lw.wv.buf.get(), v_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wv.dtype, lw.wv.tensor_scale, 0.0f},
                        };
                        if (adev.op_gemm_multi(as, *norm_buf, mouts, 3u, seq_q, H).is_ok()) fused_qkv_done = true;
                    }
                    if (!fused_qkv_done && lw.wq.tensor_scale == 1.0f && lw.wk.tensor_scale == 1.0f && lw.wv.tensor_scale == 1.0f) {
                        Status fq = adev.op_fused_qkv(as, *norm_buf, *lw.wq.buf, *lw.wk.buf, *lw.wv.buf,
                                                      *q_buf, *k_buf, *v_buf, seq_q, Q_dim, layer_kv_dim, H,
                                                      lw.wq.dtype, lw.wk.dtype, lw.wv.dtype);
                        if (fq.is_ok()) fused_qkv_done = true;
                    }
                }
                if (!fused_qkv_done) {
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, *q_buf, seq_q, Q_dim, H))) return st;
                    if (lw.has_own_kv) {
                        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wk, *k_buf, seq_q, layer_kv_dim, H))) return st;
                        if (lw.attn_k_eq_v) {
                            v_buf = k_buf;
                        } else {
                            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wv, *v_buf, seq_q, layer_kv_dim, H))) return st;
                        }
                    }
                }
            }
            if (lw.attn_has_output_gate) {
                static const bool disable_multi_kv = []() {
                    const char* v = std::getenv("SI_DISABLE_MULTI_GEMM");
                    return v && v[0] == '1';
                }();
                bool kv_fused = false;
                if (!disable_multi_kv && !lw.prefill_npu_dev && seq_q >= 1u && seq_q <= 12u &&
                    lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                    const Device::GemmMultiOut mouts[2] = {
                        {lw.wk.buf.get(), k_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype, lw.wk.tensor_scale, 0.0f},
                        {lw.wv.buf.get(), v_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wv.dtype, lw.wv.tensor_scale, 0.0f},
                    };
                    if (adev.op_gemm_multi(as, *norm_buf, mouts, 2u, seq_q, H).is_ok()) kv_fused = true;
                }
                if (!kv_fused) {
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wk, *k_buf, seq_q, layer_kv_dim, H))) return st;
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wv, *v_buf, seq_q, layer_kv_dim, H))) return st;
                }
            }
            if (lw.bq.buf) {
                if (!(st = adev.op_bias_add(as, *lw.bq.buf, *q_buf, {.rows = seq_q, .cols = Q_dim}))) return st;
            }
            if (lw.bk.buf) {
                if (!(st = adev.op_bias_add(as, *lw.bk.buf, *k_buf, {.rows = seq_q, .cols = layer_kv_dim}))) return st;
            }
            if (lw.bv.buf) {
                if (!(st = adev.op_bias_add(as, *lw.bv.buf, *v_buf, {.rows = seq_q, .cols = layer_kv_dim}))) return st;
            }

            // Full-vector QK RMSNorm (OLMo 2/3 & MiniMax-M2: q_norm[Q_dim], k_norm[KV_dim])
            if (lw.qk_norm_full) {
                if (lw.q_norm.buf) {
                    if (!(st = adev.op_rmsnorm(as, *q_buf, *lw.q_norm.buf, *q_buf,
                                               {.rows = seq_q, .cols = Q_dim, .eps = cfg_.rms_norm_eps,
                                                .add_one = cfg_.qk_norm_add_one}))) return st;
                }
                if (lw.has_own_kv && lw.k_norm.buf) {
                    if (!(st = adev.op_rmsnorm(as, *k_buf, *lw.k_norm.buf, *k_buf,
                                               {.rows = seq_q, .cols = layer_kv_dim, .eps = cfg_.rms_norm_eps,
                                                .add_one = cfg_.qk_norm_add_one}))) return st;
                }
            }
            const Buffer* qk_qn_buf = lw.qk_norm_full ? nullptr : lw.q_norm.buf.get();
            const Buffer* qk_kn_buf = lw.qk_norm_full ? nullptr : lw.k_norm.buf.get();

            // Fused Q/K RMSNorm + RoPE/NoPE + direct KV-cache quantize/store in ONE dispatch!
            const uint32_t kv_layer = kv_slot;
            const float layer_theta = cfg_.layer_theta(l);
            const bool layer_rope_prop = cfg_.layer_is_rope_proportional(l);
            const bool need_qk_op = (layer_theta > 0.0f) || (qk_qn_buf != nullptr) || (qk_kn_buf != nullptr) || cfg_.has_v_norm;
            if (!lw.has_own_kv) {
                if (need_qk_op) {
                    if (!(st = adev.op_qk_norm_rope(as, *q_buf, *q_buf, qk_qn_buf, nullptr,
                                                    {.tokens = seq_q, .n_q_heads = cfg_.num_heads,
                                                     .n_kv_heads = 0u, .head_dim = layer_hd,
                                                     .pos_offset = pos_offset, .theta = layer_theta,
                                                     .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                     .add_one = cfg_.qk_norm_add_one,
                                                     .rope_dim = layer_rdim,
                                                     .rope_proportional = layer_rope_prop}))) return st;
                }
            } else {
                bool fused_qk_kv = false;
                if (need_qk_op && kv_cache_.shard_device(l) == &adev) {
                    if (!(st = kv_cache_.ensure_blocks_for(pos_offset + seq_q))) return st;
                    Status fk = adev.op_qk_norm_rope_kv_store(
                        as, *q_buf, *k_buf, *v_buf,
                        qk_qn_buf, qk_kn_buf,
                        kv_cache_.k_buffer_mut(l), kv_cache_.v_buffer_mut(l),
                        {.tokens = seq_q, .n_q_heads = cfg_.num_heads,
                         .n_kv_heads = layer_kvh, .head_dim = layer_hd,
                         .pos_offset = pos_offset, .theta = layer_theta,
                         .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                         .add_one = cfg_.qk_norm_add_one,
                         .rope_dim = layer_rdim,
                         .v_norm = cfg_.has_v_norm,
                         .rope_proportional = layer_rope_prop},
                        kv_cache_.kv_dtype());
                    if (fk.is_ok()) fused_qk_kv = true;
                }
                if (!fused_qk_kv) {
                    BufferPtr v_norm_buf = v_buf;
                    if (cfg_.has_v_norm || lw.attn_k_eq_v) {
                        const std::size_t v_elems = static_cast<std::size_t>(seq_q) * layer_kv_dim;
                        auto vb_or = ensure_scratch(adev, asc.v, v_elems * sizeof(float));
                        if (!vb_or) return vb_or.status();
                        v_norm_buf = *vb_or;
                        if (adev.info().kind == DeviceKind::Cpu && v_buf->host_ptr() && v_norm_buf->host_ptr()) {
                            auto* dst_v = static_cast<float*>(v_norm_buf->host_ptr());
                            const auto* src_v = static_cast<const float*>(v_buf->host_ptr());
                            if (cfg_.has_v_norm) {
                                const uint32_t n_vh = seq_q * layer_kvh;
                                for (uint32_t hi = 0; hi < n_vh; ++hi) {
                                    const float* sp = src_v + static_cast<std::size_t>(hi) * layer_hd;
                                    float* dp = dst_v + static_cast<std::size_t>(hi) * layer_hd;
                                    float ss = 0.0f;
                                    for (uint32_t d = 0; d < layer_hd; ++d) ss += sp[d] * sp[d];
                                    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(layer_hd) + cfg_.rms_norm_eps);
                                    for (uint32_t d = 0; d < layer_hd; ++d) dp[d] = sp[d] * inv;
                                }
                            } else if (dst_v != src_v) {
                                std::memcpy(dst_v, src_v, v_elems * sizeof(float));
                            }
                        } else {
                            std::vector<float> vh(v_elems);
                            if (!(st = adev.copy_from_device(vh.data(), *v_buf, 0, v_elems * sizeof(float)))) return st;
                            if (cfg_.has_v_norm) {
                                const uint32_t n_vh = seq_q * layer_kvh;
                                for (uint32_t hi = 0; hi < n_vh; ++hi) {
                                    float* hp = vh.data() + static_cast<std::size_t>(hi) * layer_hd;
                                    double ss = 0.0;
                                    for (uint32_t d = 0; d < layer_hd; ++d) ss += static_cast<double>(hp[d]) * hp[d];
                                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / layer_hd) + cfg_.rms_norm_eps);
                                    for (uint32_t d = 0; d < layer_hd; ++d) hp[d] *= inv;
                                }
                            }
                            if (!(st = adev.copy_to_device(*v_norm_buf, 0, vh.data(), v_elems * sizeof(float)))) return st;
                        }
                    }
                    if (need_qk_op) {
                        if (!(st = adev.op_qk_norm_rope(as, *q_buf, *k_buf, qk_qn_buf, qk_kn_buf,
                                                        {.tokens = seq_q, .n_q_heads = cfg_.num_heads,
                                                         .n_kv_heads = layer_kvh, .head_dim = layer_hd,
                                                         .pos_offset = pos_offset, .theta = layer_theta,
                                                         .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                         .add_one = cfg_.qk_norm_add_one,
                                                         .rope_dim = layer_rdim,
                                                         .rope_proportional = layer_rope_prop}))) return st;
                    }
                    if (!(st = kv_cache_.append(kv_layer, pos_offset, seq_q, *k_buf, *v_norm_buf))) return st;
                }
            }
            // Llama 4 NoPE layer position-dependent attention temperature tuning
            if (cfg_.attn_temperature_tuning && layer_theta <= 0.0f &&
                cfg_.llama4_temp_scale(pos_offset + seq_q - 1u) != 1.0f) {
                const std::size_t q_elems = static_cast<std::size_t>(seq_q) * Q_dim;
                if (adev.info().kind == DeviceKind::Cpu && q_buf->host_ptr()) {
                    auto* qp = static_cast<float*>(q_buf->host_ptr());
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const float ts = cfg_.llama4_temp_scale(pos_offset + t);
                        if (ts == 1.0f) continue;
                        float* row = qp + static_cast<std::size_t>(t) * Q_dim;
                        for (uint32_t d = 0; d < Q_dim; ++d) row[d] *= ts;
                    }
                } else {
                    std::vector<float> qh(q_elems);
                    if (!(st = adev.copy_from_device(qh.data(), *q_buf, 0, q_elems * sizeof(float)))) return st;
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const float ts = cfg_.llama4_temp_scale(pos_offset + t);
                        if (ts == 1.0f) continue;
                        float* row = qh.data() + static_cast<std::size_t>(t) * Q_dim;
                        for (uint32_t d = 0; d < Q_dim; ++d) row[d] *= ts;
                    }
                    if (!(st = adev.copy_to_device(*q_buf, 0, qh.data(), q_elems * sizeof(float)))) return st;
                }
            }
            tp_mark(adev, tp_attn_proj_ms);

            const uint32_t seq_kv = pos_offset + seq_q;
            bool gpu_attn_done = false;
            bool gpu_wo_done = false;
            if (adev.info().kind == DeviceKind::Cpu && dense_prefill_gpu_ != nullptr &&
                !(cfg_.attention_chunk_size > 0u && !cfg_.is_full_attn_layer(l) && pos_offset + seq_q > cfg_.attention_chunk_size) &&
                seq_q >= dense_gpu_stream_min_m() &&
                q_buf->host_ptr() && attn_out->host_ptr() &&
                kv_cache_.k_buffer(kv_layer).host_ptr() && kv_cache_.v_buffer(kv_layer).host_ptr()) {
                // Stream CPU-offloaded layer SDPA (+ fused wo!) onto discrete GPU FA2 (~25-40x faster prefill!)
                Device& gdev = *dense_prefill_gpu_;
                Stream& gs = gdev.default_stream();
                DeviceScratch& gsc = scratch_for(gdev);
                const std::size_t q_bytes = static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float);
                const std::size_t kv_bytes = static_cast<std::size_t>(seq_kv) * layer_kvh *
                                             kv_head_stride_bytes(kv_cache_.kv_dtype(), layer_hd);
                const bool can_fuse_wo = !q_gate_buf && !active_lora_ &&
                                         H >= 256u && (Q_dim & 63u) == 0u &&
                                         dtype_supports_dense_gpu_stream(lw.wo.dtype) &&
                                         lw.wo.buf && lw.wo.buf->host_ptr() && proj_out->host_ptr();
                const std::size_t wo_bytes = can_fuse_wo ? lw.wo.buf->size_bytes() : 0u;
                const std::size_t p_bytes  = can_fuse_wo ? (static_cast<std::size_t>(seq_q) * H * sizeof(float)) : 0u;
                std::size_t need_new = 0u;
                if (!gsc.q        || gsc.q->size_bytes()        < q_bytes)  need_new += q_bytes;
                if (!gsc.attn_out || gsc.attn_out->size_bytes() < q_bytes)  need_new += q_bytes;
                if (!dense_attn_k_ || dense_attn_k_->size_bytes() < kv_bytes) need_new += kv_bytes;
                if (!dense_attn_v_ || dense_attn_v_->size_bytes() < kv_bytes) need_new += kv_bytes;
                if (can_fuse_wo) {
                    if (!dense_stream_stage_[0] || dense_stream_stage_[0]->size_bytes() < wo_bytes) need_new += wo_bytes;
                    if (!gsc.proj_out || gsc.proj_out->size_bytes() < p_bytes) need_new += p_bytes;
                }
                const uint64_t free_vram = (need_new > 0u) ? gdev.query_free_mem_bytes() : (1ull << 40);
                constexpr uint64_t kHeadroom = 128ull << 20;
                if (free_vram >= need_new + kHeadroom) {
                    bool ok = true;
                    auto ensure_g = [&](BufferPtr& slot, std::size_t bytes) {
                        if (!ok) return;
                        if (!slot || slot->size_bytes() < bytes) {
                            slot.reset();
                            auto b = gdev.allocate(bytes, MemDomain::DeviceLocal);
                            if (b) slot = std::move(*b); else ok = false;
                        }
                    };
                    ensure_g(gsc.q, q_bytes);
                    ensure_g(gsc.attn_out, q_bytes);
                    ensure_g(dense_attn_k_, kv_bytes);
                    ensure_g(dense_attn_v_, kv_bytes);
                    if (can_fuse_wo) {
                        ensure_g(dense_stream_stage_[0], wo_bytes);
                        ensure_g(gsc.proj_out, p_bytes);
                    }
                    if (ok) {
                        Status gst = gdev.copy_to_device_async(gs, *gsc.q, 0u, q_buf->host_ptr(), q_bytes);
                        if (gst) gst = gdev.copy_to_device_async(gs, *dense_attn_k_, 0u, kv_cache_.k_buffer(kv_layer).host_ptr(), kv_bytes);
                        if (gst) gst = gdev.copy_to_device_async(gs, *dense_attn_v_, 0u, kv_cache_.v_buffer(kv_layer).host_ptr(), kv_bytes);
                        if (gst && can_fuse_wo) {
                            // Overlap wo weight H2D DMA on bg stream with RTX 5080 FA2 attention compute!
                            const bool p_wo = pin_dense_host_once(gdev, lw.wo.buf->host_ptr(), wo_bytes);
                            gst = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.wo.buf->host_ptr(), wo_bytes, 0u, p_wo);
                        }
                        if (gst) gst = gdev.op_attention(gs, *gsc.q, *dense_attn_k_, *dense_attn_v_, *gsc.attn_out,
                                                         {.seq_q = seq_q, .seq_kv = seq_kv,
                                                          .n_heads = cfg_.num_heads, .n_kv_heads = layer_kvh,
                                                          .head_dim = layer_hd, .pos_offset = pos_offset,
                                                          .scale = cfg_.attn_scale, .causal = cfg_.is_causal_attn(),
                                                          .sliding_window = layer_sliding_window(l),
                                                          .logit_softcap = cfg_.attn_logit_softcapping,
                                                          .kv_dtype = kv_cache_.kv_dtype()});
                        if (gst) {
                            gpu_attn_done = true;
                            tp_mark(gdev, tp_attn_sdpa_ms);
                            if (can_fuse_wo) {
                                gst = gdev.wait_bg_copy_on_stream(gs, 0u);
                                if (gst) gst = gdev.op_gemm(gs, *gsc.attn_out, *dense_stream_stage_[0], *gsc.proj_out,
                                                            {.M = seq_q, .N = H, .K = Q_dim, .trans_b = true,
                                                             .alpha = lw.wo.tensor_scale, .b_dtype = lw.wo.dtype,
                                                             .nvfp4_uniform_d = query_dense_nvfp4_uniform_d(lw.wo)});
                                if (gst) gst = gdev.copy_from_device(proj_out->host_ptr(), *gsc.proj_out, 0u, p_bytes);
                                if (gst) gpu_wo_done = true;
                            }
                            if (!gpu_wo_done) {
                                if (!(st = gdev.copy_from_device(attn_out->host_ptr(), *gsc.attn_out, 0u, q_bytes))) return st;
                            }
                        }
                    }
                }
            }
            // MiniMax-M3 / MiniMax-M4 (MSA / MSA2) block-sparse GQA indexer
            if (!gpu_attn_done && lw.msa_idx.active && kv_cache_.kv_dtype() == KVDType::F32) {
                const uint32_t inh = (cfg_.indexer_head_count > 0u) ? cfg_.indexer_head_count : layer_kvh;
                const uint32_t ihd = (cfg_.indexer_head_dim > 0u) ? cfg_.indexer_head_dim : layer_hd;
                const std::size_t idx_b = static_cast<std::size_t>(seq_q) * inh * ihd * sizeof(float);
                auto qi_or = ensure_scratch(adev, asc.gdn_out, idx_b);
                auto ki_or = ensure_scratch(adev, asc.gdn_ba, idx_b);
                if (!qi_or || !ki_or) return Status::out_of_memory("MSA indexer scratch failed");
                if (!(st = run_linear(adev, nullptr, 0u, *norm_buf, lw.msa_idx.q_proj, **qi_or, seq_q, inh * ihd, H))) return st;
                if (!(st = run_linear(adev, nullptr, 0u, *norm_buf, lw.msa_idx.k_proj, **ki_or, seq_q, inh * ihd, H))) return st;
                std::vector<float> qi_h(static_cast<std::size_t>(seq_q) * inh * ihd);
                std::vector<float> ki_h(static_cast<std::size_t>(seq_q) * inh * ihd);
                if (!(st = adev.copy_from_device(qi_h.data(), **qi_or, 0, idx_b))) return st;
                if (!(st = adev.copy_from_device(ki_h.data(), **ki_or, 0, idx_b))) return st;
                if (lw.msa_idx.k_cache.size() < static_cast<std::size_t>(seq_kv) * inh * ihd) {
                    lw.msa_idx.k_cache.resize(static_cast<std::size_t>(seq_kv) * inh * ihd, 0.0f);
                }
                std::memcpy(lw.msa_idx.k_cache.data() + static_cast<std::size_t>(pos_offset) * inh * ihd,
                            ki_h.data(), idx_b);

                const uint32_t bsz = cfg_.msa_block_size;
                const uint32_t n_blks_max = (seq_kv + bsz - 1u) / bsz;
                if (n_blks_max > cfg_.msa_topk_blocks + cfg_.msa_init_blocks + cfg_.msa_local_blocks) {
                    std::vector<float> q_h(static_cast<std::size_t>(seq_q) * Q_dim);
                    std::vector<float> k_all(static_cast<std::size_t>(seq_kv) * layer_kv_dim);
                    std::vector<float> v_all(static_cast<std::size_t>(seq_kv) * layer_kv_dim);
                    const std::size_t q_bytes_msa = q_h.size() * sizeof(float);
                    if (!(st = adev.copy_from_device(q_h.data(), *q_buf, 0, q_bytes_msa))) return st;
                    if (!(st = adev.copy_from_device(k_all.data(), kv_cache_.k_buffer(kv_layer), 0, k_all.size() * sizeof(float)))) return st;
                    if (!(st = adev.copy_from_device(v_all.data(), kv_cache_.v_buffer(kv_layer), 0, v_all.size() * sizeof(float)))) return st;
                    const float eff_scale = (cfg_.attn_scale > 0.0f) ? cfg_.attn_scale : (1.0f / std::sqrt(static_cast<float>(layer_hd)));
                    const uint32_t gqa_rep = std::max<uint32_t>(1u, cfg_.num_heads / std::max<uint32_t>(1u, layer_kvh));
                    std::vector<float> ao_msa(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
                    std::vector<uint32_t> sel;
                    std::vector<float> logits_buf;
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        arch_msa_select_blocks_f32(
                            qi_h.data() + static_cast<std::size_t>(t) * inh * ihd,
                            lw.msa_idx.k_cache.data(), pos_offset + t, inh, ihd,
                            bsz, cfg_.msa_topk_blocks, cfg_.msa_init_blocks, cfg_.msa_local_blocks, sel);
                        const uint32_t ns = static_cast<uint32_t>(sel.size());
                        logits_buf.resize(ns);
                        for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                            const uint32_t kh_idx = h / gqa_rep;
                            const float* qh = q_h.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * layer_hd;
                            float mx = -3.402823466e+38f;
                            for (uint32_t si = 0; si < ns; ++si) {
                                const float* kh = k_all.data() + (static_cast<std::size_t>(sel[si]) * layer_kvh + kh_idx) * layer_hd;
                                float dp = 0.0f;
                                for (uint32_t d = 0; d < layer_hd; ++d) dp += qh[d] * kh[d];
                                dp *= eff_scale;
                                logits_buf[si] = dp;
                                if (dp > mx) mx = dp;
                            }
                            float es = 0.0f;
                            for (uint32_t si = 0; si < ns; ++si) { logits_buf[si] = std::exp(logits_buf[si] - mx); es += logits_buf[si]; }
                            const float inv_e = 1.0f / std::max(es, 1e-12f);
                            float* oh = ao_msa.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * layer_hd;
                            for (uint32_t si = 0; si < ns; ++si) {
                                const float pr = logits_buf[si] * inv_e;
                                const float* vh = v_all.data() + (static_cast<std::size_t>(sel[si]) * layer_kvh + kh_idx) * layer_hd;
                                for (uint32_t d = 0; d < layer_hd; ++d) oh[d] += pr * vh[d];
                            }
                        }
                    }
                    if (!(st = adev.copy_to_device(*attn_out, 0, ao_msa.data(), q_bytes_msa))) return st;
                    gpu_attn_done = true;
                }
            }
            if (!gpu_attn_done) {
                const uint32_t l4_chunk = (cfg_.attention_chunk_size > 0u && !cfg_.is_full_attn_layer(l))
                    ? cfg_.attention_chunk_size : 0u;
                if (l4_chunk > 0u && seq_q > 1u && pos_offset + seq_q > l4_chunk) {
                    const std::size_t q1_b = static_cast<std::size_t>(Q_dim) * sizeof(float);
                    auto q1_or = ensure_scratch(adev, asc.gate, q1_b);
                    auto o1_or = ensure_scratch(adev, asc.up, q1_b);
                    if (!q1_or || !o1_or) return Status::out_of_memory("chunked attn scratch failed");
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const uint32_t p = pos_offset + t;
                        const uint32_t c_win = (p % l4_chunk) + 1u;
                        if (!(st = transfer_buffer(adev, *q_buf, static_cast<std::size_t>(t) * q1_b, adev, **q1_or, 0, q1_b))) return st;
                        if (!(st = adev.op_attention(as, **q1_or, kv_cache_.k_buffer(kv_layer), kv_cache_.v_buffer(kv_layer), **o1_or,
                                                     {.seq_q = 1u, .seq_kv = p + 1u,
                                                      .n_heads = cfg_.num_heads, .n_kv_heads = layer_kvh,
                                                      .head_dim = layer_hd, .pos_offset = p,
                                                      .scale = cfg_.attn_scale, .causal = true,
                                                      .sliding_window = c_win,
                                                      .logit_softcap = cfg_.attn_logit_softcapping,
                                                      .kv_dtype = kv_cache_.kv_dtype()}))) return st;
                        if (!(st = transfer_buffer(adev, **o1_or, 0, adev, *attn_out, static_cast<std::size_t>(t) * q1_b, q1_b))) return st;
                    }
                } else {
                    const uint32_t eff_sw = (l4_chunk > 0u && seq_q == 1u)
                        ? ((pos_offset % l4_chunk) + 1u)
                        : layer_sliding_window(l);
                    if (!cfg_.is_causal_attn() && eff_sw > 0u && seq_kv > eff_sw && kv_cache_.kv_dtype() == KVDType::F32) {
                        // Symmetric bidirectional local sliding-window attention (ModernBERT: |tq - tk| <= eff_sw / 2)
                        const uint32_t half_w = eff_sw / 2u;
                        const float eff_scale = (cfg_.attn_scale > 0.0f) ? cfg_.attn_scale : (1.0f / std::sqrt(static_cast<float>(layer_hd)));
                        const uint32_t gqa_rep = std::max<uint32_t>(1u, cfg_.num_heads / std::max<uint32_t>(1u, layer_kvh));
                        std::vector<float> q_h(static_cast<std::size_t>(seq_q) * Q_dim);
                        std::vector<float> k_h(static_cast<std::size_t>(seq_kv) * layer_kv_dim);
                        std::vector<float> v_h(static_cast<std::size_t>(seq_kv) * layer_kv_dim);
                        std::vector<float> o_h(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
                        if (!(st = adev.copy_from_device(q_h.data(), *q_buf, 0, q_h.size() * sizeof(float)))) return st;
                        if (!(st = adev.copy_from_device(k_h.data(), kv_cache_.k_buffer(kv_layer), 0, k_h.size() * sizeof(float)))) return st;
                        if (!(st = adev.copy_from_device(v_h.data(), kv_cache_.v_buffer(kv_layer), 0, v_h.size() * sizeof(float)))) return st;
                        std::vector<float> sc(seq_kv);
                        for (uint32_t tq = 0u; tq < seq_q; ++tq) {
                            const uint32_t qp = pos_offset + tq;
                            const uint32_t lo = (qp > half_w) ? (qp - half_w) : 0u;
                            const uint32_t hi = std::min<uint32_t>(seq_kv, qp + half_w + 1u);
                            for (uint32_t h = 0u; h < cfg_.num_heads; ++h) {
                                const uint32_t kvh = h / gqa_rep;
                                const float* qv = q_h.data() + (static_cast<std::size_t>(tq) * cfg_.num_heads + h) * layer_hd;
                                float mx = -3.402823466e+38f;
                                for (uint32_t tk = lo; tk < hi; ++tk) {
                                    const float* kv = k_h.data() + (static_cast<std::size_t>(tk) * layer_kvh + kvh) * layer_hd;
                                    float dp = 0.0f;
                                    for (uint32_t d = 0u; d < layer_hd; ++d) dp += qv[d] * kv[d];
                                    dp *= eff_scale;
                                    sc[tk] = dp;
                                    if (dp > mx) mx = dp;
                                }
                                float es = 0.0f;
                                for (uint32_t tk = lo; tk < hi; ++tk) { sc[tk] = std::exp(sc[tk] - mx); es += sc[tk]; }
                                const float inv_e = 1.0f / std::max(es, 1e-12f);
                                float* ov = o_h.data() + (static_cast<std::size_t>(tq) * cfg_.num_heads + h) * layer_hd;
                                for (uint32_t tk = lo; tk < hi; ++tk) {
                                    const float pr = sc[tk] * inv_e;
                                    const float* vv = v_h.data() + (static_cast<std::size_t>(tk) * layer_kvh + kvh) * layer_hd;
                                    for (uint32_t d = 0u; d < layer_hd; ++d) ov[d] += pr * vv[d];
                                }
                            }
                        }
                        if (!(st = adev.copy_to_device(*attn_out, 0, o_h.data(), o_h.size() * sizeof(float)))) return st;
                    } else {
                        if (!(st = adev.op_attention(as, *q_buf, kv_cache_.k_buffer(kv_layer), kv_cache_.v_buffer(kv_layer), *attn_out,
                                                     {.seq_q = seq_q, .seq_kv = seq_kv,
                                                      .n_heads = cfg_.num_heads, .n_kv_heads = layer_kvh,
                                                      .head_dim = layer_hd, .pos_offset = pos_offset,
                                                      .scale = cfg_.attn_scale, .causal = cfg_.is_causal_attn(),
                                                      .sliding_window = cfg_.is_causal_attn() ? eff_sw : 0u,
                                                      .logit_softcap = cfg_.attn_logit_softcapping,
                                                      .kv_dtype = kv_cache_.kv_dtype()}))) return st;
                        if (!mm_bidir_spans.empty()) {
                            const std::size_t row_b = static_cast<std::size_t>(Q_dim) * sizeof(float);
                            for (const auto& [sp_s, sp_e] : mm_bidir_spans) {
                                const uint32_t sp_len = sp_e - sp_s;
                                const std::size_t sp_b = static_cast<std::size_t>(sp_len) * row_b;
                                auto qs_or = ensure_scratch(adev, asc.gate, sp_b);
                                auto os_or = ensure_scratch(adev, asc.up, sp_b);
                                if (!qs_or || !os_or) return Status::out_of_memory("mm bidir attn scratch failed");
                                if (!(st = transfer_buffer(adev, *q_buf, static_cast<std::size_t>(sp_s) * row_b, adev, **qs_or, 0, sp_b))) return st;
                                if (!(st = adev.op_attention(as, **qs_or, kv_cache_.k_buffer(kv_layer), kv_cache_.v_buffer(kv_layer), **os_or,
                                                             {.seq_q = sp_len, .seq_kv = pos_offset + sp_e,
                                                              .n_heads = cfg_.num_heads, .n_kv_heads = layer_kvh,
                                                              .head_dim = layer_hd, .pos_offset = pos_offset + sp_s,
                                                              .scale = cfg_.attn_scale, .causal = false,
                                                              .sliding_window = eff_sw,
                                                              .logit_softcap = cfg_.attn_logit_softcapping,
                                                              .kv_dtype = kv_cache_.kv_dtype()}))) return st;
                                if (!(st = transfer_buffer(adev, **os_or, 0, adev, *attn_out, static_cast<std::size_t>(sp_s) * row_b, sp_b))) return st;
                            }
                        }
                    }
                }
                tp_mark(adev, tp_attn_sdpa_ms);
            }

            if (q_gate_buf) {
                const SigmoidMulParams smp{.rows = seq_q, .cols = Q_dim, .scalar_gate = false};
                if (!adev.op_sigmoid_mul(as, *q_gate_buf, *attn_out, smp).is_ok()) {
                    std::vector<float> ao_h(static_cast<std::size_t>(seq_q) * Q_dim);
                    std::vector<float> g_h(static_cast<std::size_t>(seq_q) * Q_dim);
                    if (!(st = adev.copy_from_device(ao_h.data(), *attn_out, 0, ao_h.size() * sizeof(float)))) return st;
                    if (!(st = adev.copy_from_device(g_h.data(), *q_gate_buf, 0, g_h.size() * sizeof(float)))) return st;
                    for (std::size_t i = 0; i < ao_h.size(); ++i) ao_h[i] *= (1.0f / (1.0f + std::exp(-g_h[i])));
                    if (!(st = adev.copy_to_device(*attn_out, 0, ao_h.data(), ao_h.size() * sizeof(float)))) return st;
                }
            }

            if (!gpu_wo_done) {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *attn_out, lw.wo, *proj_out, seq_q, H, Q_dim))) return st;
            }
            if (lw.bo.buf) {
                if (!(st = adev.op_bias_add(as, *lw.bo.buf, *proj_out, {.rows = seq_q, .cols = H}))) return st;
            }
            tp_mark(adev, tp_attn_proj_ms);
        }

        const bool can_fuse_attn_add_norm =
            (cfg_.residual_multiplier == 1.0f) &&
            !cfg_.is_hc() && !cfg_.is_mhc() && (ar_blk == 0u) &&
            !cfg_.use_layernorm && !cfg_.post_layernorm &&
            lw.has_ffn && (cur_dev == lw.ffn_dev) && (lw.ffn_norm.buf != nullptr);
        const bool fuse_post_attn_triple = can_fuse_attn_add_norm && (lw.post_attn_norm.buf != nullptr);
        // Optional Gemma 2/3 / Muse Glimmer post-attention RMSNorm (deferred into triple-fused op_postnorm_add_rmsnorm when eligible!)
        if (lw.post_attn_norm.buf && !fuse_post_attn_triple) {
            auto pn_or = ensure_scratch(adev, asc.post_norm, h_bytes);
            if (!pn_or) return pn_or.status();
            const float post_eps = (cfg_.post_norm_eps > 0.0f) ? cfg_.post_norm_eps : cfg_.rms_norm_eps;
            if (!(st = adev.op_rmsnorm(as, *proj_out, *lw.post_attn_norm.buf, **pn_or,
                                       {.rows = seq_q, .cols = H, .eps = post_eps,
                                        .add_one = cfg_.rms_norm_add_one}))) return st;
            proj_out = *pn_or;
        }
        const uint32_t layer_ff_dim = lw.layer_ffn_dim > 0 ? lw.layer_ffn_dim : cfg_.intermediate_size;
        const bool want_ffn_coh =
            (co_prefill_dev_ != nullptr || has_npu_prefill_) && !lw.is_moe_layer &&
            lw.ffn_gate.buf != nullptr && lw.ffn_dev != nullptr &&
            lw.ffn_dev->info().unified_memory && lw.ffn_dev->info().kind == DeviceKind::IntegratedGpu &&
            seq_q >= 384u && layer_ff_dim >= 8192u && H >= 1024u &&
            ((H & 255u) == 0u) && ((layer_ff_dim & 63u) == 0u) && !active_lora_;

        BufferPtr ffn_norm_out;
        if (can_fuse_attn_add_norm) {
            BufferPtr& alt_attn_slot = (h_buf.get() == asc.h_a.get()) ? asc.h_b : asc.h_a;
            auto h_after_attn_or = ensure_scratch(adev, alt_attn_slot, h_bytes);
            auto ffn_norm_out_or = want_ffn_coh ? ensure_scratch_shared(adev, asc.co_norm, h_bytes)
                                                : ensure_scratch(adev, asc.norm, h_bytes);
            if (!h_after_attn_or || !ffn_norm_out_or) {
                return Status::out_of_memory("fused add_rmsnorm scratch allocation failed");
            }
            if (fuse_post_attn_triple) {
                const float post_eps = (cfg_.post_norm_eps > 0.0f) ? cfg_.post_norm_eps : cfg_.rms_norm_eps;
                const bool want_f16_preq = (seq_q <= 6u) && (lw.ffn_gate.dtype == DType::NVFP4_SPLIT || lw.ffn_gate.dtype == DType::MXFP8);
                const bool want_q8_preq  = !want_f16_preq && (seq_q <= 6u) && ((H & 31u) == 0u) && (lw.ffn_gate.dtype == DType::Q8_0 || lw.ffn_gate.dtype == DType::Q4_K || lw.ffn_gate.dtype == DType::Q6_K);
                if (!((want_f16_preq || want_q8_preq) && adev.op_postnorm_add_prenorm(as, *proj_out, *h_buf,
                                                                    *lw.post_attn_norm.buf, *lw.ffn_norm.buf,
                                                                    **h_after_attn_or, **ffn_norm_out_or,
                                                                    seq_q, H, post_eps, cfg_.rms_norm_eps,
                                                                    cfg_.rms_norm_add_one, want_f16_preq, 1.0f, want_q8_preq).is_ok())) {
                    if (!(st = adev.op_postnorm_add_rmsnorm(as, *h_buf, *proj_out,
                                                            *lw.post_attn_norm.buf, *lw.ffn_norm.buf,
                                                            **h_after_attn_or, **ffn_norm_out_or,
                                                            seq_q, H, post_eps, cfg_.rms_norm_add_one,
                                                            cfg_.rms_norm_eps, cfg_.rms_norm_add_one))) return st;
                }
            } else {
                if (!(st = adev.op_add_rmsnorm(as, *h_buf, *proj_out, *lw.ffn_norm.buf,
                                               **h_after_attn_or, **ffn_norm_out_or,
                                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                .add_one = cfg_.rms_norm_add_one}))) return st;
            }
            h_buf = *h_after_attn_or;
            ffn_norm_out = *ffn_norm_out_or;
        } else if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(st = run_static_hc_write(adev, *h_buf, *lw.shc_attn.mix.buf, *lw.shc_attn.write.buf, *proj_out, seq_q))) return st;
        } else if (cfg_.is_hc()) {
            if (cur_dev == lw.ffn_dev) {
                pending_hc_y = proj_out;
                pending_hc_inj = attn_hc_inj;
            } else {
                if (!(st = run_hc_write(adev, *proj_out, *attn_hc_inj, *h_buf, seq_q))) return st;
            }
        } else if (cfg_.is_mhc() && lw.mhc_attn.active) {
            std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
            std::vector<float> y_h(static_cast<std::size_t>(seq_q) * H);
            if (!(st = adev.copy_from_device(xs.data(), *h_buf, 0, stream_bytes))) return st;
            if (!(st = adev.copy_from_device(y_h.data(), *proj_out, 0, h_bytes))) return st;
            arch_mhc_post_res_f32(xs.data(), y_h.data(), mhc_attn_post.data(), mhc_attn_res.data(), seq_q, HC, H);
            if (!(st = adev.copy_to_device(*h_buf, 0, xs.data(), stream_bytes))) return st;
        } else if (ar_blk > 0u) {
            if (!(st = update_block_attn_res(adev, *proj_out))) return st;
            if (lw.ffn_res_q.empty()) {
                BufferPtr& alt_attn_slot = (h_buf.get() == asc.h_a.get()) ? asc.h_b : asc.h_a;
                auto h_after_attn_or = ensure_scratch(adev, alt_attn_slot, h_bytes);
                if (!h_after_attn_or) return h_after_attn_or.status();
                if (!(st = adev.op_add(as, *h_buf, *proj_out, **h_after_attn_or, {.count = seq_q * H}))) return st;
                h_buf = *h_after_attn_or;
            }
        } else if (cfg_.residual_multiplier != 1.0f) {
            if (!(st = adev.op_scale_add(as, *proj_out, *h_buf, {.count = seq_q * H, .scale = cfg_.residual_multiplier}))) return st;
        } else {
            BufferPtr& alt_attn_slot = (h_buf.get() == asc.h_a.get()) ? asc.h_b : asc.h_a;
            auto h_after_attn_or = ensure_scratch(adev, alt_attn_slot, h_bytes);
            if (!h_after_attn_or) return h_after_attn_or.status();
            if (!(st = adev.op_add(as, *h_buf, *proj_out, **h_after_attn_or, {.count = seq_q * H}))) return st;
            h_buf = *h_after_attn_or;
            if (cfg_.post_layernorm && !lw.post_attn_norm_w.empty()) {
                if (!(st = run_layernorm_buf(adev, *h_buf, lw.post_attn_norm_w, lw.post_attn_norm_b, *h_buf,
                                             seq_q, H, cfg_.effective_layer_norm_eps()))) return st;
            }
        }

        // Attention-only layer (e.g. NemoChonk layers 2, 6, 11, 16, 21, 26, 31, 35 with no FFN sublayer!)
        if (!lw.has_ffn) {
            if (!(st = apply_layer_cvecs(l))) return st;
            continue;
        }

        // Move to ffn_dev if attention and FFN are split across devices.
        if (cur_dev != lw.ffn_dev) {
            if (!(st = flush_pending_hc())) return st;
            auto& nsc = scratch_for(*lw.ffn_dev);
            auto next_h = ensure_scratch(*lw.ffn_dev, nsc.h_a, stream_bytes);
            if (!next_h) return next_h.status();
            st = transfer_buffer(*cur_dev, *h_buf, 0, *lw.ffn_dev, **next_h, 0, stream_bytes);
            if (!st) return st;
            if (shortcut_buf) {
                auto sc_dst = ensure_scratch(*lw.ffn_dev, nsc.moe_shortcut, h_bytes);
                if (!sc_dst) return sc_dst.status();
                st = transfer_buffer(*cur_dev, *shortcut_buf, 0, *lw.ffn_dev, **sc_dst, 0, h_bytes);
                if (!st) return st;
                shortcut_buf = *sc_dst;
            }
            h_buf = *next_h;
            cur_dev = lw.ffn_dev;
        }

        Device& fdev = *lw.ffn_dev;
        Stream& fs = fdev.default_stream();
        auto& fsc = scratch_for(fdev);
        BufferPtr ffn_hc_inj;
        if (!can_fuse_attn_add_norm) {
            auto ffn_norm_out_or = want_ffn_coh ? ensure_scratch_shared(fdev, fsc.co_norm, h_bytes)
                                                : ensure_scratch(fdev, fsc.norm, h_bytes);
            if (!ffn_norm_out_or) return ffn_norm_out_or.status();
            ffn_norm_out = *ffn_norm_out_or;

            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = run_static_hc_read(fdev, *h_buf, *lw.shc_ffn.read.buf, *lw.ffn_norm.buf, *ffn_norm_out, seq_q))) return st;
            } else if (cfg_.is_hc()) {
                auto inj_or = ensure_scratch(fdev, fsc.hc_inj_b, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
                if (!inj_or) return inj_or.status();
                ffn_hc_inj = *inj_or;
                if (!(st = run_hc_read(fdev, *h_buf, lw.hc_ffn, *ffn_norm_out, ffn_hc_inj.get(), seq_q,
                                       pending_hc_y.get(), pending_hc_inj.get()))) return st;
                pending_hc_y.reset();
                pending_hc_inj.reset();
            } else if (cfg_.is_mhc() && lw.mhc_ffn.active) {
                std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
                if (!(st = fdev.copy_from_device(xs.data(), *h_buf, 0, stream_bytes))) return st;
                std::vector<float> xin(static_cast<std::size_t>(seq_q) * H);
                mhc_ffn_post.resize(static_cast<std::size_t>(seq_q) * HC);
                mhc_ffn_res.resize(static_cast<std::size_t>(seq_q) * HC * HC);
                arch_mhc_pre_f32(xs.data(), seq_q, HC, H,
                                 lw.mhc_ffn.rms_w.empty() ? nullptr : lw.mhc_ffn.rms_w.data(), cfg_.rms_norm_eps,
                                 lw.mhc_ffn.phi_pre.empty() ? nullptr : lw.mhc_ffn.phi_pre.data(),
                                 lw.mhc_ffn.phi_post.empty() ? nullptr : lw.mhc_ffn.phi_post.data(),
                                 lw.mhc_ffn.phi_res.empty() ? nullptr : lw.mhc_ffn.phi_res.data(),
                                 lw.mhc_ffn.alpha_pre, lw.mhc_ffn.alpha_post, lw.mhc_ffn.alpha_res,
                                 lw.mhc_ffn.b_pre.empty() ? nullptr : lw.mhc_ffn.b_pre.data(),
                                 lw.mhc_ffn.b_post.empty() ? nullptr : lw.mhc_ffn.b_post.data(),
                                 lw.mhc_ffn.b_res.empty() ? nullptr : lw.mhc_ffn.b_res.data(),
                                 xin.data(), mhc_ffn_post.data(), mhc_ffn_res.data());
                if (!(st = fdev.copy_to_device(*ffn_norm_out, 0, xin.data(), h_bytes))) return st;
                if (lw.ffn_norm.buf) {
                    if (!(st = fdev.op_rmsnorm(fs, *ffn_norm_out, *lw.ffn_norm.buf, *ffn_norm_out,
                                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                .add_one = cfg_.rms_norm_add_one}))) return st;
                }
            } else if (ar_blk > 0u && !lw.ffn_res_q.empty()) {
                if (!(st = run_block_attn_res(fdev, lw.ffn_res_q, lw.ffn_res_norm, h_buf))) return st;
                if (lw.ffn_norm.buf) {
                    if (!(st = fdev.op_rmsnorm(fs, *h_buf, *lw.ffn_norm.buf, *ffn_norm_out,
                                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                .add_one = cfg_.rms_norm_add_one}))) return st;
                } else {
                    ffn_norm_out = h_buf;
                }
            } else if (!lw.ffn_norm.buf && lw.ffn_norm_w.empty()) {
                ffn_norm_out = h_buf;
            } else if (cfg_.use_layernorm && !lw.ffn_norm_w.empty()) {
                if (!(st = run_layernorm_buf(fdev, *h_buf, lw.ffn_norm_w, lw.ffn_norm_b, *ffn_norm_out,
                                             seq_q, H, cfg_.effective_layer_norm_eps()))) return st;
            } else {
                if (!(st = fdev.op_rmsnorm(fs, *h_buf, *lw.ffn_norm.buf, *ffn_norm_out,
                                           {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                            .add_one = cfg_.rms_norm_add_one}))) return st;
            }
        }
        tp_mark(fdev, tp_hc_ms);

        if (!lw.is_moe_layer) {
            const uint32_t FF = lw.layer_ffn_dim > 0 ? lw.layer_ffn_dim : cfg_.intermediate_size;
            const std::size_t ff_bytes = static_cast<std::size_t>(seq_q) * FF * sizeof(float);
            const bool fdev_is_hip  = (fdev.info().id.rfind("hip:", 0) == 0);
            const bool fdev_is_igpu = fdev_is_hip || (fdev.info().id.rfind("vulkan:", 0) == 0);
            auto row_host_ptr = [](const WeightBuf& wb, uint32_t row_idx, std::size_t rb) -> uint8_t* {
                if (wb.npu_buf && wb.npu_buf->host_ptr()) {
                    return static_cast<uint8_t*>(wb.npu_buf->host_ptr()) + static_cast<std::size_t>(row_idx) * rb;
                }
                if (!wb.co_tail_host.empty() && row_idx >= wb.co_tail_row_start) {
                    return const_cast<uint8_t*>(wb.co_tail_host.data()) + static_cast<std::size_t>(row_idx - wb.co_tail_row_start) * rb;
                }
                if (wb.buf && wb.buf->host_ptr()) {
                    return static_cast<uint8_t*>(wb.buf->host_ptr()) + static_cast<std::size_t>(row_idx) * rb;
                }
                return nullptr;
            };
            auto down_buf_or = ensure_scratch(fdev, fsc.proj_out, h_bytes);
            if (!down_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
            BufferPtr down_buf = *down_buf_or;

            if (lw.streamed_ffn.active && &fdev == ffn_stream_dev_ && ffn_stream_stage_[0] && ffn_stream_stage_[1]) {
                auto gate_buf_or = ensure_scratch(fdev, fsc.gate, ff_bytes);
                auto up_buf_or   = ensure_scratch(fdev, fsc.up, ff_bytes);
                auto act_buf_or  = ensure_scratch(fdev, fsc.act, ff_bytes);
                if (!gate_buf_or || !up_buf_or || !act_buf_or) {
                    return Status::out_of_memory("Streamed FFN scratch allocation failed");
                }
                const auto& sf = lw.streamed_ffn;
                if (!(st = fdev.wait_bg_copy_on_stream(fs, 0u))) return st;
                if (!(st = fdev.set_nvfp4_planar_info(*ffn_stream_stage_[0], sf.gate_meta))) return st;
                if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *ffn_stream_stage_[0], **gate_buf_or,
                                        {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = DType::NVFP4}))) return st;
                if (!(st = fdev.record_compute_event(fs, 0u))) return st;
                if (!(st = fdev.wait_compute_event_on_bg(0u))) return st;
                if (!(st = fdev.copy_to_device_bg_async(*ffn_stream_stage_[0], 0u, sf.down_host.data(),
                                                        sf.down_host.size(), 0u, sf.pinned))) return st;

                if (!(st = fdev.wait_bg_copy_on_stream(fs, 1u))) return st;
                if (!(st = fdev.set_nvfp4_planar_info(*ffn_stream_stage_[1], sf.up_meta))) return st;
                if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *ffn_stream_stage_[1], **up_buf_or,
                                        {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = DType::NVFP4}))) return st;
                if (!(st = fdev.record_compute_event(fs, 1u))) return st;
                if (!(st = fdev.op_silu_mul(fs, **gate_buf_or, **up_buf_or, **act_buf_or,
                                            {.count = seq_q * FF, .gelu = cfg_.use_gelu}))) return st;

                if (!(st = fdev.wait_bg_copy_on_stream(fs, 0u))) return st;
                if (!(st = fdev.set_nvfp4_planar_info(*ffn_stream_stage_[0], sf.down_meta))) return st;
                if (!(st = fdev.op_gemm(fs, **act_buf_or, *ffn_stream_stage_[0], *down_buf,
                                        {.M = seq_q, .N = H, .K = FF, .trans_b = true, .b_dtype = DType::NVFP4}))) return st;
                if (!(st = fdev.record_compute_event(fs, 0u))) return st;

                ++streamed_ffn_cursor;
                if (streamed_ffn_cursor < streamed_ffn_layers_.size()) {
                    const auto& sfn = layers_[streamed_ffn_layers_[streamed_ffn_cursor]].streamed_ffn;
                    if (!(st = fdev.wait_compute_event_on_bg(0u))) return st;
                    if (!(st = fdev.copy_to_device_bg_async(*ffn_stream_stage_[0], 0u, sfn.gate_host.data(),
                                                            sfn.gate_host.size(), 0u, sfn.pinned))) return st;
                    if (!(st = fdev.wait_compute_event_on_bg(1u))) return st;
                    if (!(st = fdev.copy_to_device_bg_async(*ffn_stream_stage_[1], 0u, sfn.up_host.data(),
                                                            sfn.up_host.size(), 1u, sfn.pinned))) return st;
                }
            } else if (fdev.info().kind == DeviceKind::Cpu && dense_prefill_gpu_ != nullptr &&
                       seq_q >= dense_gpu_stream_min_m() && !active_lora_ &&
                       lw.ffn_gate.buf && lw.ffn_up.buf && lw.ffn_down.buf &&
                       lw.ffn_gate.buf->host_ptr() && lw.ffn_up.buf->host_ptr() && lw.ffn_down.buf->host_ptr() &&
                       ffn_norm_out->host_ptr() && down_buf->host_ptr() &&
                       FF >= 256u && H >= 256u && (H & 63u) == 0u && (FF & 63u) == 0u &&
                       dtype_supports_dense_gpu_stream(lw.ffn_gate.dtype) &&
                       dtype_supports_dense_gpu_stream(lw.ffn_up.dtype) &&
                       dtype_supports_dense_gpu_stream(lw.ffn_down.dtype)) {
                // Double-buffered pinned-RAM PCIe -> GPU Tensor Core FFN streaming (reuses gsc scratch -> 0 duplicate VRAM!).
                Device& gdev = *dense_prefill_gpu_;
                Stream& gs = gdev.default_stream();
                DeviceScratch& gsc = scratch_for(gdev);
                const std::size_t g_b = lw.ffn_gate.buf->size_bytes();
                const std::size_t u_b = lw.ffn_up.buf->size_bytes();
                const std::size_t d_b = lw.ffn_down.buf->size_bytes();
                const std::size_t max_w_b = std::max({g_b, u_b, d_b});
                std::size_t need_base = 0u;
                if (!gsc.norm     || gsc.norm->size_bytes() < h_bytes) need_base += h_bytes;
                if (!gsc.proj_out || gsc.proj_out->size_bytes() < h_bytes) need_base += h_bytes;
                if (!gsc.gate     || gsc.gate->size_bytes() < ff_bytes) need_base += ff_bytes;
                if (!gsc.up       || gsc.up->size_bytes() < ff_bytes) need_base += ff_bytes;
                if (!gsc.act      || gsc.act->size_bytes() < ff_bytes) need_base += ff_bytes;
                if (!dense_stream_stage_[0] || dense_stream_stage_[0]->size_bytes() < max_w_b) need_base += max_w_b;
                const std::size_t need_db = (!dense_stream_stage_[1] || dense_stream_stage_[1]->size_bytes() < max_w_b) ? max_w_b : 0u;
                const uint64_t free_vram = (need_base + need_db > 0u) ? gdev.query_free_mem_bytes() : (1ull << 40);
                constexpr uint64_t kHeadroom = 128ull << 20;
                const bool can_db = (free_vram >= need_base + need_db + kHeadroom);
                const bool can_sb = !can_db && (free_vram >= need_base + kHeadroom);
                bool gpu_ffn_done = false;
                auto ensure_g = [&](BufferPtr& slot, std::size_t bytes) -> bool {
                    if (slot && slot->size_bytes() >= bytes) return true;
                    slot.reset();
                    auto b_or = gdev.allocate(bytes, MemDomain::DeviceLocal);
                    if (!b_or) return false;
                    slot = std::move(*b_or);
                    return true;
                };
                if (can_db) {
                    if (ensure_g(gsc.norm, h_bytes) && ensure_g(gsc.proj_out, h_bytes) &&
                        ensure_g(gsc.gate, ff_bytes) && ensure_g(gsc.up, ff_bytes) &&
                        ensure_g(gsc.act, ff_bytes) &&
                        ensure_g(dense_stream_stage_[0], max_w_b) && ensure_g(dense_stream_stage_[1], max_w_b)) {
                        const bool pg = pin_dense_host_once(gdev, lw.ffn_gate.buf->host_ptr(), g_b);
                        const bool pu = pin_dense_host_once(gdev, lw.ffn_up.buf->host_ptr(), u_b);
                        const bool pd = pin_dense_host_once(gdev, lw.ffn_down.buf->host_ptr(), d_b);
                        if (!(st = gdev.copy_to_device_async(gs, *gsc.norm, 0u, ffn_norm_out->host_ptr(), h_bytes))) return st;
                        if (!(st = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.ffn_gate.buf->host_ptr(), g_b, 0u, pg))) return st;
                        if (!(st = gdev.copy_to_device_bg_async(*dense_stream_stage_[1], 0u, lw.ffn_up.buf->host_ptr(), u_b, 1u, pu))) return st;

                        const float ud_g = query_dense_nvfp4_uniform_d(lw.ffn_gate);
                        const float ud_u = query_dense_nvfp4_uniform_d(lw.ffn_up);
                        const float ud_d = query_dense_nvfp4_uniform_d(lw.ffn_down);
                        if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                        if (!(st = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[0], *gsc.gate,
                                                {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                                 .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype, .nvfp4_uniform_d = ud_g}))) return st;
                        if (!(st = gdev.record_compute_event(gs, 0u))) return st;
                        if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
                        if (!(st = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.ffn_down.buf->host_ptr(), d_b, 0u, pd))) return st;

                        if (!(st = gdev.wait_bg_copy_on_stream(gs, 1u))) return st;
                        if (!(st = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[1], *gsc.up,
                                                {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                                 .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype, .nvfp4_uniform_d = ud_u}))) return st;
                        if (!(st = gdev.op_silu_mul(gs, *gsc.gate, *gsc.up, *gsc.act,
                                                    {.count = seq_q * FF, .gelu = cfg_.use_gelu}))) return st;

                        if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                        if (!(st = gdev.op_gemm(gs, *gsc.act, *dense_stream_stage_[0], *gsc.proj_out,
                                                {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                                 .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype, .nvfp4_uniform_d = ud_d}))) return st;
                        if (!(st = gdev.copy_from_device(down_buf->host_ptr(), *gsc.proj_out, 0u, h_bytes))) return st;
                        gpu_ffn_done = true;
                    }
                } else if (can_sb) {
                    if (ensure_g(gsc.norm, h_bytes) && ensure_g(gsc.proj_out, h_bytes) &&
                        ensure_g(gsc.gate, ff_bytes) && ensure_g(gsc.up, ff_bytes) &&
                        ensure_g(gsc.act, ff_bytes) && ensure_g(dense_stream_stage_[0], max_w_b)) {
                        const bool pg = pin_dense_host_once(gdev, lw.ffn_gate.buf->host_ptr(), g_b);
                        const bool pu = pin_dense_host_once(gdev, lw.ffn_up.buf->host_ptr(), u_b);
                        const bool pd = pin_dense_host_once(gdev, lw.ffn_down.buf->host_ptr(), d_b);
                        const float ud_g = query_dense_nvfp4_uniform_d(lw.ffn_gate);
                        const float ud_u = query_dense_nvfp4_uniform_d(lw.ffn_up);
                        const float ud_d = query_dense_nvfp4_uniform_d(lw.ffn_down);
                        if (!(st = gdev.copy_to_device_async(gs, *gsc.norm, 0u, ffn_norm_out->host_ptr(), h_bytes))) return st;
                        if (!(st = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.ffn_gate.buf->host_ptr(), g_b, 0u, pg))) return st;
                        if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                        if (!(st = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[0], *gsc.gate,
                                                {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                                 .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype, .nvfp4_uniform_d = ud_g}))) return st;
                        if (!(st = gdev.record_compute_event(gs, 0u))) return st;
                        if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
                        if (!(st = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.ffn_up.buf->host_ptr(), u_b, 0u, pu))) return st;
                        if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                        if (!(st = gdev.op_gemm(gs, *gsc.norm, *dense_stream_stage_[0], *gsc.up,
                                                {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                                 .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype, .nvfp4_uniform_d = ud_u}))) return st;
                        if (!(st = gdev.record_compute_event(gs, 0u))) return st;
                        if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
                        if (!(st = gdev.copy_to_device_bg_async(*dense_stream_stage_[0], 0u, lw.ffn_down.buf->host_ptr(), d_b, 0u, pd))) return st;
                        if (!(st = gdev.op_silu_mul(gs, *gsc.gate, *gsc.up, *gsc.act,
                                                    {.count = seq_q * FF, .gelu = cfg_.use_gelu}))) return st;
                        if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                        if (!(st = gdev.op_gemm(gs, *gsc.act, *dense_stream_stage_[0], *gsc.proj_out,
                                                {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                                 .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype, .nvfp4_uniform_d = ud_d}))) return st;
                        if (!(st = gdev.copy_from_device(down_buf->host_ptr(), *gsc.proj_out, 0u, h_bytes))) return st;
                        gpu_ffn_done = true;
                    }
                }
                if (!gpu_ffn_done) {
                    auto gate_buf_or = ensure_scratch(fdev, fsc.gate, ff_bytes);
                    auto up_buf_or   = ensure_scratch(fdev, fsc.up, ff_bytes);
                    auto act_buf_or  = ensure_scratch(fdev, fsc.act, ff_bytes);
                    if (!gate_buf_or || !up_buf_or || !act_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
                    if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_gate.buf, **gate_buf_or,
                                            {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                             .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype}))) return st;
                    if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_up.buf, **up_buf_or,
                                            {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                             .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype}))) return st;
                    if (!(st = fdev.op_silu_mul(fs, **gate_buf_or, **up_buf_or, **act_buf_or,
                                                {.count = seq_q * FF, .gelu = cfg_.use_gelu}))) return st;
                    if (!(st = fdev.op_gemm(fs, **act_buf_or, *lw.ffn_down.buf, *down_buf,
                                            {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                             .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype}))) return st;
                }
            } else if (lw.cpu_stream_ffn_ready && seq_q >= 16u && !active_lora_ &&
                       ffn_stream_dev_ && &fdev != ffn_stream_dev_ && ffn_stream_stage_[0] && ffn_stream_stage_[1]) {
                Device& gdev = *ffn_stream_dev_;
                Stream& gs = gdev.default_stream();
                DeviceScratch& gsc = scratch_for(gdev);
                auto g_in_or   = ensure_scratch(gdev, gsc.norm, h_bytes);
                auto g_gate_or = ensure_scratch(gdev, gsc.gate, ff_bytes);
                auto g_up_or   = ensure_scratch(gdev, gsc.up, ff_bytes);
                auto g_act_or  = ensure_scratch(gdev, gsc.act, ff_bytes);
                auto g_dn_or   = ensure_scratch(gdev, gsc.proj_out, h_bytes);
                if (!g_in_or || !g_gate_or || !g_up_or || !g_act_or || !g_dn_or) {
                    return Status::out_of_memory("CPU-overflow GPU-streamed FFN scratch allocation failed");
                }
                if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
                if (!(st = gdev.copy_to_device_bg_async(*ffn_stream_stage_[0], 0u, lw.ffn_gate.buf->host_ptr(),
                                                        lw.ffn_gate.buf->size_bytes(), 0u, lw.cpu_stream_ffn_pinned))) return st;
                if (!(st = gdev.wait_compute_event_on_bg(1u))) return st;
                if (!(st = gdev.copy_to_device_bg_async(*ffn_stream_stage_[1], 0u, lw.ffn_up.buf->host_ptr(),
                                                        lw.ffn_up.buf->size_bytes(), 1u, lw.cpu_stream_ffn_pinned))) return st;
                if (!(st = gdev.copy_to_device(**g_in_or, 0u, ffn_norm_out->host_ptr(), h_bytes))) return st;

                if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                if (!(st = gdev.op_gemm(gs, **g_in_or, *ffn_stream_stage_[0], **g_gate_or,
                                        {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                         .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype}))) return st;
                if (!(st = gdev.record_compute_event(gs, 0u))) return st;
                if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
                if (!(st = gdev.copy_to_device_bg_async(*ffn_stream_stage_[0], 0u, lw.ffn_down.buf->host_ptr(),
                                                        lw.ffn_down.buf->size_bytes(), 0u, lw.cpu_stream_ffn_pinned))) return st;

                if (!(st = gdev.wait_bg_copy_on_stream(gs, 1u))) return st;
                if (!(st = gdev.op_gemm(gs, **g_in_or, *ffn_stream_stage_[1], **g_up_or,
                                        {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                         .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype,
                                         .reuse_a_preq = true}))) return st;
                if (!(st = gdev.record_compute_event(gs, 1u))) return st;
                if (!(st = gdev.op_silu_mul(gs, **g_gate_or, **g_up_or, **g_act_or,
                                            {.count = seq_q * FF, .gelu = cfg_.use_gelu}))) return st;

                if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                if (!(st = gdev.op_gemm(gs, **g_act_or, *ffn_stream_stage_[0], **g_dn_or,
                                        {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                         .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype}))) return st;
                if (!(st = gdev.record_compute_event(gs, 0u))) return st;

                if (!(st = gdev.copy_from_device(down_buf->host_ptr(), **g_dn_or, 0u, h_bytes))) return st;
            } else if (lw.ffn_gate.buf) {
                const bool use_npu_ffn = lw.prefill_npu_dev && (seq_q >= lw.npu_prefill_thresh) &&
                                         (lw.ffn_gate.npu_buf || lw.ffn_up.npu_buf);
                bool fused_ffn_done = false;
                bool fused_down_done = false;
                BufferPtr act_buf_ptr;
                const bool is_std_act = (cfg_.effective_ffn_act() == ModelConfig::FfnActKind::SwiGLU ||
                                         cfg_.effective_ffn_act() == ModelConfig::FfnActKind::GeGLU);
                if (is_std_act && !cfg_.ffn_gelu_exact && !lw.b_ffn_gate.buf && !lw.b_ffn_up.buf && active_task_id_ < 0 &&
                    !use_npu_ffn && seq_q <= 8u && lw.ffn_gate.tensor_scale == 1.0f && lw.ffn_up.tensor_scale == 1.0f) {
                    auto act_buf_or = ensure_scratch(fdev, fsc.act, ff_bytes);
                    if (!act_buf_or) {
                        return Status::out_of_memory("FFN scratch allocation failed");
                    }
                    act_buf_ptr = *act_buf_or;
                    if (lw.ffn_gate.dtype == lw.ffn_up.dtype &&
                        (lw.ffn_gate.dtype == DType::NVFP4_SPLIT || lw.ffn_gate.dtype == DType::MXFP8)) {
                        if (fdev.op_fused_gate_up_silu_scaled(fs, *ffn_norm_out, *lw.ffn_gate.buf, *lw.ffn_up.buf,
                                                              *act_buf_ptr, seq_q, FF, H, lw.ffn_gate.dtype,
                                                              lw.ffn_gate.tensor_scale, lw.ffn_up.tensor_scale,
                                                              cfg_.use_gelu, true, true).is_ok()) {
                            fused_ffn_done = true;
                        }
                    }
                    if (!fused_ffn_done) {
                        Status fg = fdev.op_fused_gate_up_silu(fs, *ffn_norm_out, *lw.ffn_gate.buf, *lw.ffn_up.buf,
                                                               *act_buf_ptr, seq_q, FF, H,
                                                               lw.ffn_gate.dtype, lw.ffn_up.dtype, cfg_.use_gelu);
                        if (fg.is_ok()) fused_ffn_done = true;
                    }
                }
                if (!fused_ffn_done) {
                    auto up_buf_or   = want_ffn_coh ? ensure_scratch_shared(fdev, fsc.co_up, ff_bytes)
                                                    : ensure_scratch(fdev, fsc.up, ff_bytes);
                    auto gate_buf_or = ensure_scratch(fdev, fsc.gate, ff_bytes);
                    if (!up_buf_or || !gate_buf_or) {
                        return Status::out_of_memory("FFN scratch allocation failed");
                    }
                    const std::size_t up_rb = dtype_nbytes(lw.ffn_up.dtype, H);
                    const uint32_t up_tail_avail = (!lw.ffn_up.npu_buf && !lw.ffn_up.co_tail_host.empty())
                                                       ? (FF - lw.ffn_up.co_tail_row_start)
                                                       : (FF / 2u);
                    const bool has_up_tail = (up_tail_avail >= 512u) &&
                                             (row_host_ptr(lw.ffn_up, FF - 512u, up_rb) != nullptr);
                    const bool up_ldc_ok = (lw.ffn_up.dtype == DType::Q8_0 ||
                                            lw.ffn_up.dtype == DType::Q4_K ||
                                            lw.ffn_up.dtype == DType::Q5_K ||
                                            lw.ffn_up.dtype == DType::Q6_K ||
                                            lw.ffn_up.dtype == DType::NVFP4 ||
                                            lw.ffn_up.dtype == DType::NVFP4_SPLIT);
                    const bool ffn_coh = fdev_is_igpu && up_ldc_ok &&
                                         seq_q >= 384u && FF >= 4096u && H >= 1024u && ((H & 255u) == 0u) && ((FF & 63u) == 0u) &&
                                         !active_lora_ && ffn_norm_out->host_ptr() && (*up_buf_or)->host_ptr() && has_up_tail;
                    const bool npu_up_ready =
                        lw.prefill_npu_dev != nullptr &&
                        (lw.ffn_up.npu_buf != nullptr || !lw.ffn_up.co_tail_host.empty()) &&
                        ((lw.prefill_npu_dev->info().supported_quants & dtype_to_quant_bit(lw.ffn_up.dtype)) != 0);
                    const bool ffn_npu = ffn_coh && npu_up_ready && seq_q >= lw.npu_prefill_thresh;
                    const bool ffn_cpu = ffn_coh && co_prefill_dev_ && &fdev != co_prefill_dev_;
                    if (ffn_npu || ffn_cpu) {
                        // Single GPU sync before BOTH gate & up! 780M runs gate + up[0..n_gpu) back-to-back
                        // while NPU (~4W, sticky single-CU) and/or capped Zen 4 AVX-512 CPU compute disjoint up columns!
                        uint32_t n_npu = 0u, n_cpu = 0u;
                        const uint32_t max_offload = std::min<uint32_t>((FF / 2u) & ~127u, up_tail_avail & ~127u);
                        if (ffn_npu && ffn_cpu) {
                            // Silicon-calibrated 128-col-aligned 3-way split: n_gpu stays an exact 128-col WMMA multiple!
                            n_npu = std::min<uint32_t>(1024u, max_offload & ~511u);
                            if (n_npu == 0u) n_npu = 512u;
                            const double cfrac = std::min<double>(co_prefill_cpu_frac_ * 0.25, 0.055);
                            uint32_t rc = static_cast<uint32_t>(std::lround(static_cast<double>(2u * FF) * cfrac));
                            n_cpu = std::clamp<uint32_t>(((rc + 64u) / 128u) * 128u, 512u,
                                                         (max_offload > n_npu) ? (max_offload - n_npu) : 512u);
                        } else if (ffn_cpu) {
                            // Silicon-calibrated 128-col-aligned 2-way GPU+CPU (4 Zen 4 AVX-512 threads:
                            // 1536 cols at FF=12288, beating pure hip:0 under 45W STAPM).
                            const double cfrac = std::min<double>(co_prefill_cpu_frac_ * 0.285, 0.0625);
                            uint32_t rc = static_cast<uint32_t>(std::lround(static_cast<double>(2u * FF) * cfrac));
                            n_cpu = std::clamp<uint32_t>(((rc + 64u) / 128u) * 128u, 512u, max_offload);
                        } else {
                            // Pure GPU+NPU (~4W NPU, 2 feed threads, sticky single-CU -> 0 PDI reloads across layers!):
                            // 8B (FF=12288): 1024 cols (~9.5ms on NPU, finishes well inside 24ms gate+up -> low CPU duty cycle!).
                            const uint32_t want_npu = (FF >= 12288u && seq_q >= 512u) ? 1024u : 512u;
                            n_npu = std::min<uint32_t>(want_npu, max_offload & ~511u);
                            if (n_npu == 0u) n_npu = std::min<uint32_t>(512u, max_offload);
                        }
                        const uint32_t n_gpu = FF - n_npu - n_cpu;

                        Status gst = Status::ok();
                        if (fdev_is_hip) {
                            // Zero-bubble pipeline: mark ffn_norm_out ready with Event 3, immediately queue
                            // GPU gate + up[0..n_gpu) with ZERO GPU idle drain, then host waits ONLY on Event 3!
                            if (!(st = fdev.record_compute_event(fs, 3u))) return st;
                            gst = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_gate.buf, **gate_buf_or,
                                               {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.ffn_gate.dtype});
                            if (gst && n_gpu > 0u) {
                                gst = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_up.buf, **up_buf_or,
                                                   {.M = seq_q, .N = n_gpu, .K = H, .trans_b = true,
                                                    .b_dtype = lw.ffn_up.dtype, .reuse_a_preq = true, .ldc = FF});
                            }
                            if (!(st = fdev.wait_compute_event_host(3u))) return st;
                        } else {
                            if (!(st = fdev.synchronize())) return st;
                            if (!co_gpu_slot_.thr.joinable()) co_gpu_slot_.ensure_started();
                            co_gpu_slot_.submit([&]() -> Status {
                                Status s0 = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_gate.buf, **gate_buf_or,
                                                         {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.ffn_gate.dtype});
                                if (s0 && n_gpu > 0u) {
                                    s0 = fdev.op_gemm(fs, *ffn_norm_out, *lw.ffn_up.buf, **up_buf_or,
                                                      {.M = seq_q, .N = n_gpu, .K = H, .trans_b = true,
                                                       .b_dtype = lw.ffn_up.dtype, .reuse_a_preq = true, .ldc = FF});
                                }
                                if (s0) s0 = fdev.synchronize();
                                return s0;
                            });
                        }
                        if (n_npu > 0u && n_cpu > 0u && !co_npu_slot_.thr.joinable()) co_npu_slot_.ensure_started();
                        Status nst = Status::ok();
                        Status cst = Status::ok();
                        if (n_npu > 0u && n_cpu > 0u) {
                            co_npu_slot_.submit([&]() -> Status {
                                HostViewBuffer av(*lw.prefill_npu_dev, ffn_norm_out->host_ptr(), static_cast<std::size_t>(seq_q) * H * sizeof(float));
                                HostViewBuffer bv(*lw.prefill_npu_dev, row_host_ptr(lw.ffn_up, n_gpu, up_rb),
                                                  static_cast<std::size_t>(n_npu) * up_rb);
                                HostViewBuffer cv(*lw.prefill_npu_dev, (*up_buf_or)->host_ptr(), static_cast<std::size_t>(seq_q) * FF * sizeof(float));
                                return lw.prefill_npu_dev->op_gemm(lw.prefill_npu_dev->default_stream(), av, bv, cv,
                                                                   {.M = seq_q, .N = n_npu, .K = H, .trans_b = true, .b_dtype = lw.ffn_up.dtype,
                                                                    .ldc = FF, .c_col_offset = n_gpu, .max_threads = 2u});
                            });
                            HostViewBuffer av_c(*co_prefill_dev_, ffn_norm_out->host_ptr(), static_cast<std::size_t>(seq_q) * H * sizeof(float));
                            HostViewBuffer bv_c(*co_prefill_dev_, row_host_ptr(lw.ffn_up, n_gpu + n_npu, up_rb),
                                                static_cast<std::size_t>(n_cpu) * up_rb);
                            HostViewBuffer cv_c(*co_prefill_dev_, (*up_buf_or)->host_ptr(), static_cast<std::size_t>(seq_q) * FF * sizeof(float));
                            cst = co_prefill_dev_->op_gemm(co_prefill_dev_->default_stream(), av_c, bv_c, cv_c,
                                                           {.M = seq_q, .N = n_cpu, .K = H, .trans_b = true, .b_dtype = lw.ffn_up.dtype,
                                                            .ldc = FF, .c_col_offset = n_gpu + n_npu, .max_threads = 4u});
                            nst = co_npu_slot_.wait();
                            if (nst) ++stats_.npu_gemm_dispatches;
                        } else if (n_cpu > 0u) {
                            HostViewBuffer av_c(*co_prefill_dev_, ffn_norm_out->host_ptr(), static_cast<std::size_t>(seq_q) * H * sizeof(float));
                            HostViewBuffer bv_c(*co_prefill_dev_, row_host_ptr(lw.ffn_up, n_gpu, up_rb),
                                                static_cast<std::size_t>(n_cpu) * up_rb);
                            HostViewBuffer cv_c(*co_prefill_dev_, (*up_buf_or)->host_ptr(), static_cast<std::size_t>(seq_q) * FF * sizeof(float));
                            cst = co_prefill_dev_->op_gemm(co_prefill_dev_->default_stream(), av_c, bv_c, cv_c,
                                                           {.M = seq_q, .N = n_cpu, .K = H, .trans_b = true, .b_dtype = lw.ffn_up.dtype,
                                                            .ldc = FF, .c_col_offset = n_gpu, .max_threads = 4u});
                        } else {
                            HostViewBuffer av(*lw.prefill_npu_dev, ffn_norm_out->host_ptr(), static_cast<std::size_t>(seq_q) * H * sizeof(float));
                            HostViewBuffer bv(*lw.prefill_npu_dev, row_host_ptr(lw.ffn_up, n_gpu, up_rb),
                                              static_cast<std::size_t>(n_npu) * up_rb);
                            HostViewBuffer cv(*lw.prefill_npu_dev, (*up_buf_or)->host_ptr(), static_cast<std::size_t>(seq_q) * FF * sizeof(float));
                            nst = lw.prefill_npu_dev->op_gemm(lw.prefill_npu_dev->default_stream(), av, bv, cv,
                                                              {.M = seq_q, .N = n_npu, .K = H, .trans_b = true, .b_dtype = lw.ffn_up.dtype,
                                                               .ldc = FF, .c_col_offset = n_gpu, .max_threads = 2u});
                            if (nst) ++stats_.npu_gemm_dispatches;
                        }
                        if (fdev_is_hip) {
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                        } else {
                            gst = co_gpu_slot_.wait();
                        }

                        if (!(st = (!gst ? gst : (!nst ? nst : cst)))) return st;
                    } else {
                        bool multi_gu = false;
                        if (!use_npu_ffn && !active_lora_ && seq_q >= 16u &&
                            lw.ffn_gate.dtype == DType::NVFP4 && lw.ffn_up.dtype == DType::NVFP4) {
                            const Device::GemmMultiOut mouts[2] = {
                                {lw.ffn_gate.buf.get(), gate_buf_or->get(), FF, 0u, FF, lw.ffn_gate.dtype, 1.0f, 0.0f},
                                {lw.ffn_up.buf.get(),   up_buf_or->get(),   FF, 0u, FF, lw.ffn_up.dtype,   1.0f, 0.0f},
                            };
                            if (fdev.op_gemm_multi(fs, *ffn_norm_out, mouts, 2u, seq_q, H).is_ok()) multi_gu = true;
                        }
                        if (!multi_gu) {
                            if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *ffn_norm_out, lw.ffn_gate, **gate_buf_or, seq_q, FF, H))) return st;
                            if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *ffn_norm_out, lw.ffn_up, **up_buf_or, seq_q, FF, H))) return st;
                        }
                        if (lw.b_ffn_gate.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_gate.buf, **gate_buf_or, {.rows = seq_q, .cols = FF}))) return st;
                        if (lw.b_ffn_up.buf   && !(st = fdev.op_bias_add(fs, *lw.b_ffn_up.buf,   **up_buf_or,   {.rows = seq_q, .cols = FF}))) return st;
                    }
                    if (!use_npu_ffn && !active_lora_ && active_task_id_ < 0 && !cfg_.ffn_gelu_exact && !lw.b_ffn_down.buf &&
                        lw.ffn_down.dtype == DType::NVFP4 && seq_q >= 13u) {
                        Status fd = fdev.op_silu_mul_gemm(fs, **gate_buf_or, **up_buf_or, *lw.ffn_down.buf, *down_buf,
                                                          seq_q, H, FF, lw.ffn_down.dtype,
                                                          lw.ffn_down.tensor_scale, cfg_.use_gelu);
                        if (fd.is_ok()) fused_down_done = true;
                    }
                    if (!fused_down_done) {
                        if (!act_buf_ptr) {
                            auto act_buf_or = ensure_scratch(fdev, fsc.act, ff_bytes);
                            if (!act_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
                            act_buf_ptr = *act_buf_or;
                        }
                        if (!(st = run_gated_act(fdev, fs, **gate_buf_or, **up_buf_or, *act_buf_ptr, seq_q * FF))) return st;
                    }
                }
                if (!fused_down_done) {
                    const bool down_can_reuse_preq =
                        (lw.ffn_gate.dtype == DType::Q8_0 || lw.ffn_gate.dtype == DType::Q4_K) &&
                        (lw.ffn_down.dtype == DType::Q8_0 || lw.ffn_down.dtype == DType::Q4_K ||
                         lw.ffn_down.dtype == DType::Q6_K || lw.ffn_down.dtype == DType::Q5_K);
                    if (fused_ffn_done && seq_q == 1u && down_can_reuse_preq &&
                        !use_npu_ffn && !active_lora_) {
                        if (!(st = fdev.op_gemm(fs, *act_buf_ptr, *lw.ffn_down.buf, *down_buf,
                                                {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                                 .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype,
                                                 .reuse_a_preq = true}))) return st;
                    } else {
                        if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *act_buf_ptr, lw.ffn_down, *down_buf, seq_q, H, FF))) return st;
                    }
                }
                if (lw.b_ffn_down.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_down.buf, *down_buf, {.rows = seq_q, .cols = H}))) return st;
            } else {
                // Non-gated dense FFN: BERT/RoBERTa GELU FFN OR NemoChonk ReLU^2 FFN
                auto up_buf_or = ensure_scratch(fdev, fsc.gdn_qkvz, ff_bytes);
                if (!up_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
                if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *ffn_norm_out, lw.ffn_up, **up_buf_or, seq_q, FF, H))) return st;
                if (lw.b_ffn_up.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_up.buf, **up_buf_or, {.rows = seq_q, .cols = FF}))) return st;
                if (cfg_.non_gated_gelu_ffn) {
                    const std::size_t n_ff = static_cast<std::size_t>(seq_q) * FF;
                    if (fdev.info().kind == DeviceKind::Cpu && (*up_buf_or)->host_ptr()) {
                        arch_gelu_f32_inplace(static_cast<float*>((*up_buf_or)->host_ptr()), n_ff, cfg_.ffn_gelu_exact);
                    } else {
                        std::vector<float> uh(n_ff);
                        if (!(st = fdev.copy_from_device(uh.data(), **up_buf_or, 0, ff_bytes))) return st;
                        arch_gelu_f32_inplace(uh.data(), n_ff, cfg_.ffn_gelu_exact);
                        if (!(st = fdev.copy_to_device(**up_buf_or, 0, uh.data(), ff_bytes))) return st;
                    }
                } else {
                    if (!(st = run_relu_clamp_sqr(fdev, **up_buf_or, **up_buf_or, seq_q * FF))) return st;
                }
                if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **up_buf_or, lw.ffn_down, *down_buf, seq_q, H, FF))) return st;
                if (lw.b_ffn_down.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_down.buf, *down_buf, {.rows = seq_q, .cols = H}))) return st;
            }
            tp_mark(fdev, tp_dense_ms);

            const bool can_fuse_next_attn_norm =
                (cfg_.residual_multiplier == 1.0f) &&
                (lw.layer_scalar == 1.0f) && !lw.g4_ple_inp_gate.buf &&
                !(l + 1u == first_shared_kv_layer && seq_q > 1u) &&
                !cfg_.is_hc() && !cfg_.is_mhc() && !cfg_.has_loop() && (ar_blk == 0u) &&
                !cfg_.use_layernorm && !cfg_.post_layernorm &&
                cvecs_.empty() && (l + 1u < cfg_.num_layers) &&
                layers_[l + 1u].tp_shards.empty() &&
                (layers_[l + 1u].attn_dev == &fdev) &&
                !layers_[l + 1u].ple.active &&
                (layers_[l + 1u].attn_norm.buf != nullptr);
            const bool fuse_post_ffn_triple = can_fuse_next_attn_norm && (lw.post_ffn_norm.buf != nullptr);

            bool ffn_post_add_fused = false;
            if (lw.post_ffn_norm.buf && !fuse_post_ffn_triple && !cfg_.is_hc() &&
                cfg_.residual_multiplier == 1.0f && !can_fuse_next_attn_norm) {
                BufferPtr& alt_ffn_slot = (h_buf.get() == fsc.h_a.get()) ? fsc.h_b : fsc.h_a;
                auto h_next_or = ensure_scratch(fdev, alt_ffn_slot, h_bytes);
                if (!h_next_or) return h_next_or.status();
                const float post_eps = (cfg_.post_norm_eps > 0.0f) ? cfg_.post_norm_eps : cfg_.rms_norm_eps;
                Status fs_p = fdev.op_postnorm_add_prenorm(fs, *down_buf, *h_buf,
                                                           *lw.post_ffn_norm.buf, *lw.post_ffn_norm.buf,
                                                           **h_next_or, **h_next_or,
                                                           seq_q, H, post_eps, cfg_.rms_norm_eps,
                                                           cfg_.rms_norm_add_one, false, 1.0f, false,
                                                           /*skip_prenorm=*/true);
                if (fs_p.is_ok()) {
                    h_buf = *h_next_or;
                    ffn_post_add_fused = true;
                } else if (fs_p.code() != StatusCode::Unimplemented) {
                    return fs_p;
                }
            }
            if (!ffn_post_add_fused && lw.post_ffn_norm.buf && !fuse_post_ffn_triple) {
                auto pfn_or = ensure_scratch(fdev, fsc.post_norm, h_bytes);
                if (!pfn_or) return pfn_or.status();
                const float post_eps = (cfg_.post_norm_eps > 0.0f) ? cfg_.post_norm_eps : cfg_.rms_norm_eps;
                if (!(st = fdev.op_rmsnorm(fs, *down_buf, *lw.post_ffn_norm.buf, **pfn_or,
                                           {.rows = seq_q, .cols = H, .eps = post_eps,
                                            .add_one = cfg_.rms_norm_add_one}))) return st;
                down_buf = *pfn_or;
            }

            if (ffn_post_add_fused) {
                // post_ffn_norm + residual add already completed into h_buf
            } else if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = run_static_hc_write(fdev, *h_buf, *lw.shc_ffn.mix.buf, *lw.shc_ffn.write.buf, *down_buf, seq_q))) return st;
            } else if (cfg_.is_hc()) {
                if (seq_q == 1u && l + 1u < cfg_.num_layers && cvecs_.empty()) {
                    pending_hc_y = down_buf;
                    pending_hc_inj = ffn_hc_inj;
                } else {
                    if (!(st = run_hc_write(fdev, *down_buf, *ffn_hc_inj, *h_buf, seq_q))) return st;
                }
            } else if (cfg_.is_mhc() && lw.mhc_ffn.active) {
                std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
                std::vector<float> y_h(static_cast<std::size_t>(seq_q) * H);
                if (!(st = fdev.copy_from_device(xs.data(), *h_buf, 0, stream_bytes))) return st;
                if (!(st = fdev.copy_from_device(y_h.data(), *down_buf, 0, h_bytes))) return st;
                arch_mhc_post_res_f32(xs.data(), y_h.data(), mhc_ffn_post.data(), mhc_ffn_res.data(), seq_q, HC, H);
                if (!(st = fdev.copy_to_device(*h_buf, 0, xs.data(), stream_bytes))) return st;
            } else if (ar_blk > 0u) {
                if (!(st = update_block_attn_res(fdev, *down_buf))) return st;
                if (app + 1u >= n_apps && output_attn_res_q_.empty()) {
                    BufferPtr& alt_ffn_slot = (h_buf.get() == fsc.h_a.get()) ? fsc.h_b : fsc.h_a;
                    auto h_next_or = ensure_scratch(fdev, alt_ffn_slot, h_bytes);
                    if (!h_next_or) return h_next_or.status();
                    if (!(st = fdev.op_add(fs, *h_buf, *down_buf, **h_next_or, {.count = seq_q * H}))) return st;
                    h_buf = *h_next_or;
                }
            } else {
                BufferPtr& alt_ffn_slot = (h_buf.get() == fsc.h_a.get()) ? fsc.h_b : fsc.h_a;
                auto h_next_or = ensure_scratch(fdev, alt_ffn_slot, h_bytes);
                if (!h_next_or) return h_next_or.status();
                if (can_fuse_next_attn_norm) {
                    auto next_norm_or = ensure_scratch(fdev, fsc.norm, h_bytes);
                    if (!next_norm_or) return next_norm_or.status();
                    if (fuse_post_ffn_triple) {
                        const float post_eps = (cfg_.post_norm_eps > 0.0f) ? cfg_.post_norm_eps : cfg_.rms_norm_eps;
                        const bool want_f16_preq = (seq_q <= 6u) &&
                            (layers_[l + 1u].wq.dtype == DType::NVFP4_SPLIT || layers_[l + 1u].wq.dtype == DType::MXFP8);
                        const bool want_q8_preq  = !want_f16_preq && (seq_q <= 6u) && ((H & 31u) == 0u) &&
                            (layers_[l + 1u].wq.dtype == DType::Q8_0 || layers_[l + 1u].wq.dtype == DType::Q4_K || layers_[l + 1u].wq.dtype == DType::Q6_K);
                        if (!((want_f16_preq || want_q8_preq) && fdev.op_postnorm_add_prenorm(fs, *down_buf, *h_buf,
                                                                            *lw.post_ffn_norm.buf, *layers_[l + 1u].attn_norm.buf,
                                                                            **h_next_or, **next_norm_or,
                                                                            seq_q, H, post_eps, cfg_.rms_norm_eps,
                                                                            cfg_.rms_norm_add_one, want_f16_preq, 1.0f, want_q8_preq).is_ok())) {
                            if (!(st = fdev.op_postnorm_add_rmsnorm(fs, *h_buf, *down_buf,
                                                                    *lw.post_ffn_norm.buf, *layers_[l + 1u].attn_norm.buf,
                                                                    **h_next_or, **next_norm_or,
                                                                    seq_q, H, post_eps, cfg_.rms_norm_add_one,
                                                                    cfg_.rms_norm_eps, cfg_.rms_norm_add_one))) return st;
                        }
                    } else {
                        if (!(st = fdev.op_add_rmsnorm(fs, *h_buf, *down_buf, *layers_[l + 1u].attn_norm.buf,
                                                       **h_next_or, **next_norm_or,
                                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                        .add_one = cfg_.rms_norm_add_one}))) return st;
                    }
                    h_buf = *h_next_or;
                    precomputed_attn_norm = *next_norm_or;
                } else if (cfg_.residual_multiplier != 1.0f) {
                    if (!(st = fdev.op_scale_add(fs, *down_buf, *h_buf, {.count = seq_q * H, .scale = cfg_.residual_multiplier}))) return st;
                } else {
                    if (!(st = fdev.op_add(fs, *h_buf, *down_buf, **h_next_or, {.count = seq_q * H}))) return st;
                    h_buf = *h_next_or;
                    if (cfg_.post_layernorm && !lw.post_ffn_norm_w.empty()) {
                        if (!(st = run_layernorm_buf(fdev, *h_buf, lw.post_ffn_norm_w, lw.post_ffn_norm_b, *h_buf,
                                                     seq_q, H, cfg_.effective_layer_norm_eps()))) return st;
                    }
                }
            }
        } else {
            // MoE Execution: zero-sync GPU fused stacked-expert OR zero-copy host-mmap MXFP4 OR multi-device pool!
            const uint32_t E = cfg_.num_experts;
            const uint32_t K_top = cfg_.num_experts_per_tok;
            const uint32_t FF = lw.layer_moe_ffn_dim > 0 ? lw.layer_moe_ffn_dim
                                                         : (cfg_.moe_intermediate_size > 0 ? cfg_.moe_intermediate_size : cfg_.intermediate_size);
            const bool is_latent_moe = (cfg_.moe_latent_size > 0 && lw.moe_latent_down.buf && lw.moe_latent_up.buf);
            const uint32_t exp_dim = is_latent_moe ? cfg_.moe_latent_size : H;
            const std::size_t exp_bytes_tok = static_cast<std::size_t>(seq_q) * exp_dim * sizeof(float);
            Buffer& routed_in = shortcut_buf ? *shortcut_buf : *ffn_norm_out;

            auto moe_out_or = ensure_scratch(fdev, fsc.proj_out, h_bytes);
            if (!moe_out_or) return Status::out_of_memory("MoE scratch allocation failed");
            BufferPtr moe_out_buf = *moe_out_or;
            BufferPtr r_logits_buf;
            Buffer* exp_in_buf = &routed_in;
            Buffer* exp_out_buf = moe_out_buf.get();
            BufferPtr lat_in_ptr, lat_out_ptr;
            bool g4_fused_rtr_ok_outer = false;
            BufferPtr g4_rtr_ids_outer, g4_rtr_w_outer, g4_rtr_in_buf_outer;

            if (moe_hoisted) {
                r_logits_buf = hoisted_r_logits;
                if (is_latent_moe) {
                    auto lo = ensure_scratch(fdev, fsc.moe_latent_out, exp_bytes_tok);
                    if (!lo) return Status::out_of_memory("Latent MoE scratch failed");
                    lat_in_ptr = hoisted_lat_in;
                    lat_out_ptr = *lo;
                    exp_in_buf = lat_in_ptr.get();
                    exp_out_buf = lat_out_ptr.get();
                }
            } else {
                auto r_logits_or = ensure_scratch(fdev, fsc.moe_logits, static_cast<std::size_t>(seq_q) * E * sizeof(float));
                if (!r_logits_or) return Status::out_of_memory("MoE scratch allocation failed");
                r_logits_buf = *r_logits_or;

                Buffer* router_in_ptr = &routed_in;
                BufferPtr g4_rtr_in_buf;
                BufferPtr g4_exp_in_buf;
                if (cfg_.gemma4_router) {
                    // Gemma 4 router takes un-normed residual h_buf -> RMSNorm(weight = router_scale / sqrt(H)) -> router_proj
                    // Pre-scaled moe_router_scale at load time eliminates 100% of host syncs!
                    auto rb_or = ensure_scratch(fdev, fsc.post_norm, h_bytes);
                    if (!rb_or) return rb_or.status();
                    g4_rtr_in_buf = *rb_or;
                    g4_rtr_in_buf_outer = *rb_or;
                    if (!(st = fdev.op_rmsnorm(fs, *h_buf, *lw.moe_router_scale.buf, *g4_rtr_in_buf,
                                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                .add_one = false}))) return st;
                    router_in_ptr = g4_rtr_in_buf.get();
                    if (lw.pre_ffn_norm_2.buf) {
                        // Use fsc.moe_out (disjoint from fsc.shexp_out) so async launch_async_shexp() never clobbers exp_in_buf!
                        auto en2_or = ensure_scratch(fdev, fsc.moe_out, h_bytes);
                        if (!en2_or) return en2_or.status();
                        g4_exp_in_buf = *en2_or;
                        if (!(st = fdev.op_rmsnorm(fs, *h_buf, *lw.pre_ffn_norm_2.buf, *g4_exp_in_buf,
                                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                    .add_one = cfg_.rms_norm_add_one}))) return st;
                        exp_in_buf = g4_exp_in_buf.get();
                    }
                }
                bool g4_fused_rtr_ok = false;
                BufferPtr g4_rtr_ids, g4_rtr_w;
                const bool has_pes_dev = !lw.moe_per_expert_scale.empty() && lw.moe_per_expert_scale_dev.buf;
                const bool can_fused_rtr =
                    !lw.host_moe_up_exps.valid() && lw.moe_gate_exps.buf && lw.moe_up_exps.buf && lw.moe_down_exps.buf &&
                    lw.moe_gate_exps.tensor_scale == 1.0f && lw.moe_up_exps.tensor_scale == 1.0f && lw.moe_down_exps.tensor_scale == 1.0f &&
                    (lw.moe_per_expert_scale.empty() || has_pes_dev) &&
                    !cfg_.expert_gating_sigmoid && (cfg_.expert_weights_scale == 1.0f) &&
                    !lw.moe_router_bias.buf && !lw.moe_exp_probs_b.buf && !is_latent_moe &&
                    seq_q <= 6u && E <= 256u;
                if (can_fused_rtr) {
                    const std::size_t tb = static_cast<std::size_t>(seq_q) * K_top * sizeof(int32_t);
                    auto tid_or = ensure_scratch(fdev, fsc.moe_gpu_ids, tb);
                    auto tw_or  = ensure_scratch(fdev, fsc.moe_gpu_w, tb);
                    if (tid_or && tw_or) {
                        Status rs = fdev.op_moe_router_topk(
                            fs, *router_in_ptr, *lw.moe_router.buf, **tid_or, **tw_or,
                            seq_q, H, E, K_top, lw.moe_router.dtype, lw.moe_router.tensor_scale,
                            cfg_.norm_topk_prob, has_pes_dev ? lw.moe_per_expert_scale_dev.buf.get() : nullptr, 0u, 0u);
                        if (rs.is_ok()) {
                            g4_rtr_ids_outer = *tid_or;
                            g4_rtr_w_outer = *tw_or;
                            g4_fused_rtr_ok = true;
                            g4_fused_rtr_ok_outer = true;
                        } else if (rs.code() != StatusCode::Unimplemented) return rs;
                    }
                }
                if (!g4_fused_rtr_ok) {
                    if (!(st = fdev.op_gemm(fs, *router_in_ptr, *lw.moe_router.buf, *r_logits_buf,
                                            {.M = seq_q, .N = E, .K = H, .trans_b = true, .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return st;
                    if (lw.moe_router_bias.buf) {
                        if (!(st = fdev.op_bias_add(fs, *lw.moe_router_bias.buf, *r_logits_buf, {.rows = seq_q, .cols = E}))) return st;
                    }
                }

                if (is_latent_moe) {
                    auto li = ensure_scratch(fdev, fsc.moe_latent, exp_bytes_tok);
                    auto lo = ensure_scratch(fdev, fsc.moe_latent_out, exp_bytes_tok);
                    if (!li || !lo) return Status::out_of_memory("Latent MoE scratch failed");
                    lat_in_ptr = *li;
                    lat_out_ptr = *lo;
                    if (!(st = fdev.op_gemm(fs, routed_in, *lw.moe_latent_down.buf, *lat_in_ptr,
                                            {.M = seq_q, .N = exp_dim, .K = H, .trans_b = true, .alpha = lw.moe_latent_down.tensor_scale, .b_dtype = lw.moe_latent_down.dtype}))) return st;
                    exp_in_buf = lat_in_ptr.get();
                    exp_out_buf = lat_out_ptr.get();
                }
            }
            tp_mark(fdev, tp_moe_rtr_ms);

            bool moe_ran_fused = false;
            bool shexp_ran_fused = false;
            bool shexp_launched_async = false;
            const bool has_shexp = (lw.shexp_up.buf && lw.shexp_down.buf);
            const bool shexp_gated = (lw.shexp_gate.buf != nullptr);
            const uint32_t sff = cfg_.parallel_dense_and_moe
                ? (lw.layer_ffn_dim > 0 ? lw.layer_ffn_dim : cfg_.intermediate_size)
                : (cfg_.shared_expert_intermediate_size > 0 ? cfg_.shared_expert_intermediate_size : FF);
            BufferPtr async_shexp_out;

            const bool is_non_gated_exps = (!lw.moe_gate_exps.buf && lw.moe_up_exps.buf && lw.moe_down_exps.buf);
            if (lw.host_moe_up_exps.valid() && lw.host_moe_down_exps.valid()) {
                // Heterogeneous Zero-Copy Host-Mmap MXFP4 MoE with persistent double-buffered HostPinned staging!
                const std::size_t rl_bytes = static_cast<std::size_t>(seq_q) * E * sizeof(float);
                auto ensure_pinned = [&](BufferPtr& slot, std::size_t bytes) -> float* {
                    if (!slot || slot->size_bytes() < bytes) {
                        auto p_or = fdev.allocate(bytes, MemDomain::HostPinned);
                        if (p_or && (*p_or)->host_ptr()) slot = std::move(*p_or);
                    }
                    return (slot && slot->host_ptr()) ? static_cast<float*>(slot->host_ptr()) : nullptr;
                };
                auto launch_async_shexp = [&]() {
                    if (!has_shexp) return;
                    const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                    if (!shexp_gated) {
                        BufferPtr& su_slot = (seq_q > 1u) ? fsc.gdn_qkvz : fsc.shexp_up;
                        auto su_or = ensure_scratch(fdev, su_slot, sff_bytes);
                        auto so_or = ensure_scratch(fdev, fsc.shexp_out, h_bytes);
                        if (su_or && so_or) {
                            if (fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                             {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype}).is_ok() &&
                                fdev.op_relu_clamp_sqr(fs, **su_or, **su_or, seq_q * sff, cfg_.relu_clamp).is_ok() &&
                                fdev.op_gemm(fs, **su_or, *lw.shexp_down.buf, **so_or,
                                             {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype}).is_ok()) {
                                async_shexp_out = *so_or;
                                shexp_launched_async = true;
                            }
                        }
                    } else if (lw.shexp_gate.buf && !lw.shexp_gate_inp.buf) {
                        // Gated parallel dense MLP (e.g. Gemma 4 26B-A4B GeGLU + post_ffn_norm_1):
                        // overlap 100% of GPU dense MLP with host/CPU MoE execution!
                        auto su_or = ensure_scratch(fdev, fsc.gdn_out, sff_bytes);
                        auto sa_or = ensure_scratch(fdev, fsc.k, sff_bytes);
                        auto so_or = ensure_scratch(fdev, fsc.shexp_out, h_bytes);
                        if (su_or && sa_or && so_or) {
                            bool act_ok = false;
                            const bool sh_std_act = (cfg_.effective_ffn_act() == ModelConfig::FfnActKind::SwiGLU ||
                                                 cfg_.effective_ffn_act() == ModelConfig::FfnActKind::GeGLU);
                        if (sh_std_act && seq_q == 1u && lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f) {
                                act_ok = fdev.op_fused_gate_up_silu(fs, *ffn_norm_out,
                                                                    *lw.shexp_gate.buf, *lw.shexp_up.buf, **sa_or,
                                                                    seq_q, sff, H,
                                                                    lw.shexp_gate.dtype, lw.shexp_up.dtype,
                                                                    cfg_.use_gelu).is_ok();
                            }
                            if (!act_ok) {
                                auto sg_or = ensure_scratch(fdev, fsc.q, sff_bytes);
                                if (sg_or) {
                                    act_ok = fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_gate.buf, **sg_or,
                                                          {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype}).is_ok() &&
                                             fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                                          {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype}).is_ok() &&
                                             fdev.op_silu_mul(fs, **sg_or, **su_or, **sa_or, {.count = seq_q * sff, .gelu = cfg_.use_gelu}).is_ok();
                                }
                            }
                            BufferPtr down_dst = *so_or;
                            bool down_ready = true;
                            if (lw.post_ffn_norm_1.buf) {
                                auto sd_or = ensure_scratch(fdev, fsc.gdn_qkvz, h_bytes);
                                if (sd_or) down_dst = *sd_or;
                                else down_ready = false;
                            }
                            if (act_ok && down_ready &&
                                fdev.op_gemm(fs, **sa_or, *lw.shexp_down.buf, *down_dst,
                                             {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype}).is_ok()) {
                                bool norm_ok = true;
                                if (lw.post_ffn_norm_1.buf) {
                                    norm_ok = fdev.op_rmsnorm(fs, *down_dst, *lw.post_ffn_norm_1.buf, **so_or,
                                                              {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                               .add_one = cfg_.rms_norm_add_one}).is_ok();
                                }
                                if (norm_ok) {
                                    async_shexp_out = *so_or;
                                    shexp_launched_async = true;
                                }
                            }
                        }
                    }
                };

                float* out_ptr = ensure_pinned(fsc.moe_out_pin[moe_pin_slot], exp_bytes_tok);
                std::vector<float> rl_fb, lat_fb, out_fb;
                if (!out_ptr) { out_fb.resize(static_cast<std::size_t>(seq_q) * exp_dim, 0.0f); out_ptr = out_fb.data(); }
                float* rl_ptr = nullptr;
                float* lat_ptr = nullptr;

                if (moe_hoisted) {
                    // Enqueue shared expert onto GPU BEFORE waiting on hoisted router+latent D2H event (slot 2),
                    // so the GPU continuously executes GDP/Attn + shexp while CPU runs top-k & cpu_moe!
                    launch_async_shexp();
                    Timer d2h_t;
                    if (!(st = fdev.wait_compute_event_host(2u))) return st;
                    if (profile_moe_) prof_d2h_ms_ += d2h_t.elapsed_ms();
                    rl_ptr = hoisted_rl_ptr;
                    lat_ptr = hoisted_lat_ptr;
                } else {
                    rl_ptr = ensure_pinned(fsc.moe_rl_pin[moe_pin_slot], rl_bytes);
                    lat_ptr = ensure_pinned(fsc.moe_lat_pin[moe_pin_slot], exp_bytes_tok);
                    if (!rl_ptr)  { rl_fb.resize(static_cast<std::size_t>(seq_q) * E); rl_ptr = rl_fb.data(); }
                    if (!lat_ptr) { lat_fb.resize(static_cast<std::size_t>(seq_q) * exp_dim); lat_ptr = lat_fb.data(); }
                    Timer d2h_t;
                    if (fsc.moe_rl_pin[moe_pin_slot] && fsc.moe_lat_pin[moe_pin_slot]) {
                        if (!(st = fdev.copy_from_device_async(fs, rl_ptr, *r_logits_buf, 0, rl_bytes))) return st;
                        if (!(st = fdev.copy_from_device_async(fs, lat_ptr, *exp_in_buf, 0, exp_bytes_tok))) return st;
                        if (!(st = fs.synchronize())) return st;
                    } else {
                        if (!(st = fdev.copy_from_device(rl_ptr, *r_logits_buf, 0, rl_bytes))) return st;
                        if (!(st = fdev.copy_from_device(lat_ptr, *exp_in_buf, 0, exp_bytes_tok))) return st;
                    }
                    if (profile_moe_) prof_d2h_ms_ += d2h_t.elapsed_ms();
                    launch_async_shexp();
                }

                // 3. Execute universal 3-Regime (VRAM -> RAM -> NVMe) hybrid MoE (async GPU hits + parallel CPU misses)!
                if (!(st = run_hybrid_moe(fdev, fs, fsc, lw, l, *exp_in_buf, *exp_out_buf,
                                          lat_ptr, rl_ptr, out_ptr, seq_q, exp_dim, FF))) return st;
                moe_ran_fused = true;
            } else if (is_non_gated_exps && lw.moe_up_exps.tensor_scale == 1.0f && lw.moe_down_exps.tensor_scale == 1.0f) {
                const MoeFusedParams mp{
                    .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
                    .norm_topk_prob = cfg_.norm_topk_prob, .gelu = false,
                    .gate_dtype = lw.moe_up_exps.dtype,
                    .up_dtype   = lw.moe_up_exps.dtype,
                    .down_dtype = lw.moe_down_exps.dtype,
                    .non_gated = true, .relu_clamp = cfg_.relu_clamp,
                    .sigmoid_gating = cfg_.expert_gating_sigmoid,
                    .router_bias_on_logits = cfg_.router_bias_on_logits,
                    .weights_scale = cfg_.expert_weights_scale,
                };
                if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, *r_logits_buf,
                                          *lw.moe_up_exps.buf, *lw.moe_up_exps.buf,
                                          *lw.moe_down_exps.buf, *exp_out_buf, mp,
                                          nullptr, nullptr, nullptr, nullptr,
                                          lw.moe_exp_probs_b.buf.get()).is_ok()) {
                    stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                    moe_ran_fused = true;
                }
            } else if ((cfg_.effective_ffn_act() == ModelConfig::FfnActKind::SwiGLU ||
                        cfg_.effective_ffn_act() == ModelConfig::FfnActKind::GeGLU) &&
                       cfg_.effective_moe_gating() != ModelConfig::MoEGatingFunc::SqrtSoftplus &&
                       lw.moe_gate_exps.buf && lw.moe_up_exps.buf && lw.moe_down_exps.buf &&
                       lw.moe_gate_exps.tensor_scale == 1.0f && lw.moe_up_exps.tensor_scale == 1.0f &&
                       lw.moe_down_exps.tensor_scale == 1.0f) {
                const bool can_fuse_shexp = has_shexp && shexp_gated && seq_q >= 1u && seq_q <= 12u && !is_latent_moe &&
                    !cfg_.parallel_dense_and_moe && lw.moe_per_expert_scale.empty() &&
                    !lw.post_ffn_norm_1.buf && !lw.post_ffn_norm_2.buf &&
                    !cfg_.expert_gating_sigmoid && (cfg_.expert_weights_scale == 1.0f) && !lw.moe_exp_probs_b.buf && (cfg_.moe_n_group <= 1u) &&
                    lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 &&
                    lw.shexp_down.dtype == DType::Q8_0 &&
                    (!lw.shexp_gate_inp.buf || lw.shexp_gate_inp.dtype == DType::F32);
                if (can_fuse_shexp) {
                    const MoeFusedParams mp_sh{
                        .M = seq_q, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
                        .norm_topk_prob = g4_fused_rtr_ok_outer ? false : cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                        .gate_dtype = lw.moe_gate_exps.dtype,
                        .up_dtype   = lw.moe_up_exps.dtype,
                        .down_dtype = lw.moe_down_exps.dtype,
                        .shexp_ff = sff, .shexp_dtype = lw.shexp_gate.dtype,
                        .preselected_topk = g4_fused_rtr_ok_outer,
                    };
                    Status mf_st = fdev.op_moe_fused_ffn(fs, *exp_in_buf, g4_fused_rtr_ok_outer ? *g4_rtr_ids_outer : *r_logits_buf,
                                                         *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                         *lw.moe_down_exps.buf, *exp_out_buf, mp_sh,
                                                         lw.shexp_gate.buf.get(), lw.shexp_up.buf.get(),
                                                         lw.shexp_down.buf.get(), lw.shexp_gate_inp.buf.get(),
                                                         g4_fused_rtr_ok_outer ? g4_rtr_w_outer.get() : nullptr);
                    if (mf_st.is_ok()) {
                        stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                        moe_ran_fused = true;
                        shexp_ran_fused = true;
                    } else {
                        SI_LOG_DEBUG("Layer %u fused MoE+shexp (M=%u) fallback: %s", l, seq_q, mf_st.message().c_str());
                    }
                }
                if (!moe_ran_fused) {
                    if (!lw.moe_per_expert_scale.empty() && lw.moe_per_expert_scale_dev.buf) {
                        // Zero-sync on-device Gemma 4 router: softmax -> top-K -> renorm -> multiply by per_expert_scale[eid]!
                        const MoeFusedParams mp{
                            .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
                            .norm_topk_prob = g4_fused_rtr_ok_outer ? false : cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                            .gate_dtype = lw.moe_gate_exps.dtype,
                            .up_dtype   = lw.moe_up_exps.dtype,
                            .down_dtype = lw.moe_down_exps.dtype,
                            .preselected_topk = g4_fused_rtr_ok_outer,
                            .post_topk_expert_scale = !g4_fused_rtr_ok_outer,
                        };
                        if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, g4_fused_rtr_ok_outer ? *g4_rtr_ids_outer : *r_logits_buf,
                                                  *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                  *lw.moe_down_exps.buf, *exp_out_buf, mp,
                                                  nullptr, nullptr, nullptr, nullptr,
                                                  g4_fused_rtr_ok_outer ? g4_rtr_w_outer.get() : lw.moe_per_expert_scale_dev.buf.get()).is_ok()) {
                            stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                            moe_ran_fused = true;
                        }
                    } else if (cfg_.moe_n_group > 1u && cfg_.moe_topk_group > 0u && !g4_fused_rtr_ok_outer) {
                        std::vector<float> rl_grp(static_cast<std::size_t>(seq_q) * E);
                        if (!(st = fdev.copy_from_device(rl_grp.data(), *r_logits_buf, 0, rl_grp.size() * sizeof(float)))) return st;
                        std::vector<uint32_t> grp_ids(static_cast<std::size_t>(seq_q) * K_top);
                        std::vector<float> grp_w(static_cast<std::size_t>(seq_q) * K_top);
                        arch_select_moe_topk(rl_grp.data(), seq_q, E, K_top, cfg_,
                                             lw.moe_exp_probs_b_host.empty() ? nullptr : lw.moe_exp_probs_b_host.data(),
                                             lw.moe_per_expert_scale.empty() ? nullptr : lw.moe_per_expert_scale.data(),
                                             static_cast<uint32_t>(lw.moe_per_expert_scale.size()),
                                             grp_ids.data(), grp_w.data());
                        const std::size_t ids_b = grp_ids.size() * sizeof(uint32_t);
                        const std::size_t w_b   = grp_w.size() * sizeof(float);
                        auto ids_or = ensure_scratch(fdev, fsc.moe_gpu_ids, ids_b);
                        auto w_or   = ensure_scratch(fdev, fsc.moe_gpu_w, w_b);
                        if (ids_or && w_or &&
                            fdev.copy_to_device(**ids_or, 0, grp_ids.data(), ids_b).is_ok() &&
                            fdev.copy_to_device(**w_or, 0, grp_w.data(), w_b).is_ok()) {
                            const MoeFusedParams mp_grp{
                                .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
                                .norm_topk_prob = false, .gelu = cfg_.use_gelu,
                                .gate_dtype = lw.moe_gate_exps.dtype,
                                .up_dtype   = lw.moe_up_exps.dtype,
                                .down_dtype = lw.moe_down_exps.dtype,
                                .preselected_topk = true,
                            };
                            if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, **ids_or,
                                                      *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                      *lw.moe_down_exps.buf, *exp_out_buf, mp_grp,
                                                      nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                                stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                                moe_ran_fused = true;
                            }
                        }
                    } else {
                        const MoeFusedParams mp{
                            .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
                            .norm_topk_prob = g4_fused_rtr_ok_outer ? false : cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                            .gate_dtype = lw.moe_gate_exps.dtype,
                            .up_dtype   = lw.moe_up_exps.dtype,
                            .down_dtype = lw.moe_down_exps.dtype,
                            .sigmoid_gating = cfg_.expert_gating_sigmoid,
                            .router_bias_on_logits = cfg_.router_bias_on_logits,
                            .weights_scale = cfg_.expert_weights_scale,
                            .preselected_topk = g4_fused_rtr_ok_outer,
                        };
                        if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, g4_fused_rtr_ok_outer ? *g4_rtr_ids_outer : *r_logits_buf,
                                                  *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                  *lw.moe_down_exps.buf, *exp_out_buf, mp,
                                                  nullptr, nullptr, nullptr, nullptr,
                                                  g4_fused_rtr_ok_outer ? g4_rtr_w_outer.get() : lw.moe_exp_probs_b.buf.get()).is_ok()) {
                            stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                            moe_ran_fused = true;
                        }
                    }
                }
            }

            if (!moe_ran_fused) {
                if (g4_fused_rtr_ok_outer) {
                    const Buffer& rtr_in_fb = g4_rtr_in_buf_outer ? *g4_rtr_in_buf_outer : routed_in;
                    if (!(st = fdev.op_gemm(fs, rtr_in_fb, *lw.moe_router.buf, *r_logits_buf,
                                            {.M = seq_q, .N = E, .K = H, .trans_b = true,
                                             .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return st;
                }
                std::vector<float> router_logits_h(static_cast<std::size_t>(seq_q) * E);
                if (!(st = fdev.copy_from_device(router_logits_h.data(), *r_logits_buf, 0,
                                                 router_logits_h.size() * sizeof(float)))) return st;
                std::vector<uint32_t> fb_top_ids(static_cast<std::size_t>(seq_q) * K_top);
                std::vector<float> fb_top_w(static_cast<std::size_t>(seq_q) * K_top);
                arch_select_moe_topk(router_logits_h.data(), seq_q, E, K_top, cfg_,
                                     lw.moe_exp_probs_b_host.empty() ? nullptr : lw.moe_exp_probs_b_host.data(),
                                     lw.moe_per_expert_scale.empty() ? nullptr : lw.moe_per_expert_scale.data(),
                                     static_cast<uint32_t>(lw.moe_per_expert_scale.size()),
                                     fb_top_ids.data(), fb_top_w.data());

                std::vector<float> moe_accum_host(static_cast<std::size_t>(seq_q) * exp_dim, 0.0f);
                const std::size_t tok_in_bytes = static_cast<std::size_t>(exp_dim) * sizeof(float);
                const std::size_t tok_ff_bytes = static_cast<std::size_t>(FF) * sizeof(float);
                std::vector<float> exp_out_host(exp_dim);

                // Stacked host fallback if experts were stored in moe_*_exps on a backend without op_moe_fused_ffn
                const bool use_stacked_fallback = lw.experts.empty() && lw.moe_up_exps.buf != nullptr;
                const std::size_t g_eb = lw.moe_gate_exps.buf ? (static_cast<std::size_t>(FF) * dtype_nbytes(lw.moe_gate_exps.dtype, exp_dim)) : 0u;
                const std::size_t u_eb = lw.moe_up_exps.buf   ? (static_cast<std::size_t>(FF) * dtype_nbytes(lw.moe_up_exps.dtype, exp_dim)) : 0u;
                const std::size_t d_eb = lw.moe_down_exps.buf ? (static_cast<std::size_t>(exp_dim) * dtype_nbytes(lw.moe_down_exps.dtype, FF)) : 0u;
                // Reuse per-call expert scratch buffers across all tokens & experts (zero per-expert allocate churn!).
                BufferPtr fb_in, fb_g, fb_u, fb_d, fb_egate, fb_eup, fb_eact, fb_eout;
                if (use_stacked_fallback) {
                    auto r_in  = fdev.allocate(tok_in_bytes);
                    auto r_u   = fdev.allocate(u_eb);
                    auto r_d   = fdev.allocate(d_eb);
                    auto r_eup = fdev.allocate(tok_ff_bytes);
                    auto r_act = fdev.allocate(tok_ff_bytes);
                    auto r_out = fdev.allocate(tok_in_bytes);
                    if (!r_in || !r_u || !r_d || !r_eup || !r_act || !r_out) {
                        return Status::out_of_memory("MoE fallback scratch allocation failed");
                    }
                    fb_in = std::move(*r_in); fb_u = std::move(*r_u); fb_d = std::move(*r_d);
                    fb_eup = std::move(*r_eup); fb_eact = std::move(*r_act); fb_eout = std::move(*r_out);
                    if (lw.moe_gate_exps.buf) {
                        auto r_g = fdev.allocate(g_eb);
                        auto r_eg = fdev.allocate(tok_ff_bytes);
                        if (!r_g || !r_eg) return Status::out_of_memory("MoE fallback gate allocation failed");
                        fb_g = std::move(*r_g); fb_egate = std::move(*r_eg);
                    }
                }

                for (uint32_t t = 0; t < seq_q; ++t) {
                    for (uint32_t k = 0; k < K_top; ++k) {
                        const uint32_t eid = fb_top_ids[static_cast<std::size_t>(t) * K_top + k];
                        const float eweight = fb_top_w[static_cast<std::size_t>(t) * K_top + k];
                        moe_heat_.record_hit(l, eid, eweight);
                        ++stats_.moe_expert_dispatches;

                        if (use_stacked_fallback) {
                            if (!(st = transfer_buffer(fdev, *exp_in_buf, t * tok_in_bytes, fdev, *fb_in, 0, tok_in_bytes))) return st;
                            if (!(st = transfer_buffer(fdev, *lw.moe_up_exps.buf,   eid * u_eb, fdev, *fb_u, 0, u_eb))) return st;
                            if (!(st = transfer_buffer(fdev, *lw.moe_down_exps.buf, eid * d_eb, fdev, *fb_d, 0, d_eb))) return st;
                            if (lw.moe_gate_exps.buf) {
                                if (!(st = transfer_buffer(fdev, *lw.moe_gate_exps.buf, eid * g_eb, fdev, *fb_g, 0, g_eb))) return st;
                                if (!(st = fdev.op_gemm(fs, *fb_in, *fb_g, *fb_egate, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = lw.moe_gate_exps.tensor_scale, .b_dtype = lw.moe_gate_exps.dtype}))) return st;
                                if (!(st = fdev.op_gemm(fs, *fb_in, *fb_u, *fb_eup,   {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = lw.moe_up_exps.tensor_scale,   .b_dtype = lw.moe_up_exps.dtype}))) return st;
                                if (!(st = run_gated_act(fdev, fs, *fb_egate, *fb_eup, *fb_eact, FF))) return st;
                            } else {
                                if (!(st = fdev.op_gemm(fs, *fb_in, *fb_u, *fb_eup, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = lw.moe_up_exps.tensor_scale, .b_dtype = lw.moe_up_exps.dtype}))) return st;
                                if (!(st = run_relu_clamp_sqr(fdev, *fb_eup, *fb_eact, FF))) return st;
                            }
                            if (!(st = fdev.op_gemm(fs, *fb_eact, *fb_d, *fb_eout, {.M = 1, .N = exp_dim, .K = FF, .trans_b = true, .alpha = lw.moe_down_exps.tensor_scale, .b_dtype = lw.moe_down_exps.dtype}))) return st;
                            if (!(st = fdev.copy_from_device(exp_out_host.data(), *fb_eout, 0, tok_in_bytes))) return st;
                        } else {
                            const auto& ew = lw.experts[eid];
                            Device& edev = *ew.device;
                            Stream& es = edev.default_stream();
                            auto e_in = *edev.allocate(tok_in_bytes);
                            if (!(st = transfer_buffer(fdev, *exp_in_buf, t * tok_in_bytes, edev, *e_in, 0, tok_in_bytes))) return st;
                            auto e_up   = *edev.allocate(tok_ff_bytes);
                            auto e_act  = *edev.allocate(tok_ff_bytes);
                            auto e_out  = *edev.allocate(tok_in_bytes);
                            if (ew.gate.buf) {
                                auto e_gate = *edev.allocate(tok_ff_bytes);
                                if (!(st = edev.op_gemm(es, *e_in, *ew.gate.buf, *e_gate, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = ew.gate.tensor_scale, .b_dtype = ew.gate.dtype}))) return st;
                                if (!(st = edev.op_gemm(es, *e_in, *ew.up.buf,   *e_up,   {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = ew.up.tensor_scale,   .b_dtype = ew.up.dtype}))) return st;
                                if (!(st = run_gated_act(edev, es, *e_gate, *e_up, *e_act, FF))) return st;
                            } else {
                                if (!(st = edev.op_gemm(es, *e_in, *ew.up.buf, *e_up, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = ew.up.tensor_scale, .b_dtype = ew.up.dtype}))) return st;
                                if (!(st = run_relu_clamp_sqr(edev, *e_up, *e_act, FF))) return st;
                            }
                            if (!(st = edev.op_gemm(es, *e_act, *ew.down.buf, *e_out, {.M = 1, .N = exp_dim, .K = FF, .trans_b = true, .alpha = ew.down.tensor_scale, .b_dtype = ew.down.dtype}))) return st;
                            if (!(st = edev.copy_from_device(exp_out_host.data(), *e_out, 0, tok_in_bytes))) return st;
                        }
                        float* dst_tok = moe_accum_host.data() + static_cast<std::size_t>(t) * exp_dim;
                        for (uint32_t d = 0; d < exp_dim; ++d) dst_tok[d] += eweight * exp_out_host[d];
                    }
                }
                if (!(st = fdev.copy_to_device(*exp_out_buf, 0, moe_accum_host.data(), exp_bytes_tok))) return st;
            }

            // Latent MoE up-projection: ffn_latent_up @ RMSNorm(latent_out, ffn_routed_norm) -> moe_out_buf
            tp_mark(fdev, tp_moe_ffn_ms);
            if (is_latent_moe) {
                auto ln_or = ensure_scratch(fdev, fsc.moe_latent_norm, exp_bytes_tok);
                if (!ln_or) return ln_or.status();
                if (lw.moe_routed_norm.buf) {
                    if (!(st = fdev.op_rmsnorm(fs, *exp_out_buf, *lw.moe_routed_norm.buf, **ln_or,
                                               {.rows = seq_q, .cols = exp_dim, .eps = cfg_.rms_norm_eps,
                                                .add_one = cfg_.rms_norm_add_one}))) return st;
                    if (!(st = fdev.op_gemm(fs, **ln_or, *lw.moe_latent_up.buf, *moe_out_buf,
                                            {.M = seq_q, .N = H, .K = exp_dim, .trans_b = true, .b_dtype = lw.moe_latent_up.dtype}))) return st;
                } else {
                    if (!(st = fdev.op_gemm(fs, *exp_out_buf, *lw.moe_latent_up.buf, *moe_out_buf,
                                            {.M = seq_q, .N = H, .K = exp_dim, .trans_b = true, .b_dtype = lw.moe_latent_up.dtype}))) return st;
                }
            }

            // Optional Gemma 4 post_feedforward_layernorm_2 on MoE output before combining with dense MLP
            if (lw.post_ffn_norm_2.buf) {
                auto p2_or = ensure_scratch(fdev, fsc.post_norm, h_bytes);
                if (!p2_or) return p2_or.status();
                if (!(st = fdev.op_rmsnorm(fs, *moe_out_buf, *lw.post_ffn_norm_2.buf, **p2_or,
                                           {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                            .add_one = cfg_.rms_norm_add_one}))) return st;
                moe_out_buf = *p2_or;
            }

            // Optional shared expert (gated Qwen4 OR non-gated NemoChonk ReLU^2 OR Gemma 4 parallel dense MLP!)
            if (has_shexp && !shexp_ran_fused) {
                if (shexp_launched_async && async_shexp_out) {
                    if (!(st = fdev.op_add(fs, *moe_out_buf, *async_shexp_out, *moe_out_buf, {.count = seq_q * H}))) return st;
                } else {
                    const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                    auto su_or = ensure_scratch(fdev, fsc.gdn_out, sff_bytes);
                    auto sa_or = ensure_scratch(fdev, fsc.k, sff_bytes);
                    auto so_or = ensure_scratch(fdev, fsc.gdn_qkvz, h_bytes);
                    if (!su_or || !sa_or || !so_or) return Status::out_of_memory("shared expert scratch failed");
                    bool fused_sh_gu = false;
                    if (shexp_gated) {
                        if (seq_q == 1u && lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f) {
                            fused_sh_gu = fdev.op_fused_gate_up_silu(fs, *ffn_norm_out,
                                                                     *lw.shexp_gate.buf, *lw.shexp_up.buf, **sa_or,
                                                                     seq_q, sff, H,
                                                                     lw.shexp_gate.dtype, lw.shexp_up.dtype,
                                                                     cfg_.use_gelu).is_ok();
                        }
                        if (!fused_sh_gu) {
                            auto sg_or = ensure_scratch(fdev, fsc.q, sff_bytes);
                            if (!sg_or) return sg_or.status();
                            if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_gate.buf, **sg_or,
                                                    {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype}))) return st;
                            if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                                    {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype}))) return st;
                            if (!(st = run_gated_act(fdev, fs, **sg_or, **su_or, **sa_or, seq_q * sff))) return st;
                        }
                    } else {
                        if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                                {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype}))) return st;
                        if (!(st = run_relu_clamp_sqr(fdev, **su_or, **sa_or, seq_q * sff))) return st;
                    }
                    if (!(st = fdev.op_gemm(fs, **sa_or, *lw.shexp_down.buf, **so_or,
                                            {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype, .reuse_a_preq = fused_sh_gu}))) return st;
                    if (lw.shexp_gate_inp.buf) {
                        auto sc_or = ensure_scratch(fdev, fsc.shexp_sg, static_cast<std::size_t>(seq_q) * sizeof(float));
                        if (!sc_or) return sc_or.status();
                        if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_gate_inp.buf, **sc_or,
                                                {.M = seq_q, .N = 1, .K = H, .trans_b = true, .b_dtype = lw.shexp_gate_inp.dtype}))) return st;
                        const SigmoidMulParams smp{.rows = seq_q, .cols = H, .scalar_gate = true};
                        if (!fdev.op_sigmoid_mul(fs, **sc_or, **so_or, smp).is_ok()) {
                            std::vector<float> gv(seq_q), so_h(static_cast<std::size_t>(seq_q) * H);
                            if (!(st = fdev.copy_from_device(gv.data(), **sc_or, 0, seq_q * sizeof(float)))) return st;
                            if (!(st = fdev.copy_from_device(so_h.data(), **so_or, 0, h_bytes))) return st;
                            for (uint32_t t = 0; t < seq_q; ++t) {
                                const float scv = 1.0f / (1.0f + std::exp(-gv[t]));
                                for (uint32_t d = 0; d < H; ++d) so_h[static_cast<std::size_t>(t) * H + d] *= scv;
                            }
                            if (!(st = fdev.copy_to_device(**so_or, 0, so_h.data(), h_bytes))) return st;
                        }
                    }
                    BufferPtr shexp_final = *so_or;
                    if (lw.post_ffn_norm_1.buf) {
                        auto p1_or = ensure_scratch(fdev, fsc.shexp_out, h_bytes);
                        if (!p1_or) return p1_or.status();
                        if (!(st = fdev.op_rmsnorm(fs, *shexp_final, *lw.post_ffn_norm_1.buf, **p1_or,
                                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                    .add_one = cfg_.rms_norm_add_one}))) return st;
                        shexp_final = *p1_or;
                    }
                    if (!(st = fdev.op_add(fs, *moe_out_buf, *shexp_final, *moe_out_buf, {.count = seq_q * H}))) return st;
                }
                tp_mark(fdev, tp_shexp_ms);
            }

            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = run_static_hc_write(fdev, *h_buf, *lw.shc_ffn.mix.buf, *lw.shc_ffn.write.buf, *moe_out_buf, seq_q))) return st;
            } else if (cfg_.is_hc()) {
                if (l + 1u < cfg_.num_layers && cvecs_.empty()) {
                    pending_hc_y = moe_out_buf;
                    pending_hc_inj = ffn_hc_inj;
                } else {
                    if (!(st = run_hc_write(fdev, *moe_out_buf, *ffn_hc_inj, *h_buf, seq_q))) return st;
                }
            } else if (cfg_.is_mhc() && lw.mhc_ffn.active) {
                std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
                std::vector<float> y_h(static_cast<std::size_t>(seq_q) * H);
                if (!(st = fdev.copy_from_device(xs.data(), *h_buf, 0, stream_bytes))) return st;
                if (!(st = fdev.copy_from_device(y_h.data(), *moe_out_buf, 0, h_bytes))) return st;
                arch_mhc_post_res_f32(xs.data(), y_h.data(), mhc_ffn_post.data(), mhc_ffn_res.data(), seq_q, HC, H);
                if (!(st = fdev.copy_to_device(*h_buf, 0, xs.data(), stream_bytes))) return st;
            } else if (ar_blk > 0u) {
                if (!(st = update_block_attn_res(fdev, *moe_out_buf))) return st;
                if (app + 1u >= n_apps && output_attn_res_q_.empty()) {
                    BufferPtr& alt_ffn_slot = (h_buf.get() == fsc.h_a.get()) ? fsc.h_b : fsc.h_a;
                    auto h_next_or = ensure_scratch(fdev, alt_ffn_slot, h_bytes);
                    if (!h_next_or) return h_next_or.status();
                    if (!(st = fdev.op_add(fs, *h_buf, *moe_out_buf, **h_next_or, {.count = seq_q * H}))) return st;
                    h_buf = *h_next_or;
                }
            } else {
                if (lw.post_ffn_norm.buf) {
                    auto pfn_or = ensure_scratch(fdev, fsc.shexp_out, h_bytes);
                    if (!pfn_or) return pfn_or.status();
                    const float post_eps = (cfg_.post_norm_eps > 0.0f) ? cfg_.post_norm_eps : cfg_.rms_norm_eps;
                    if (!(st = fdev.op_rmsnorm(fs, *moe_out_buf, *lw.post_ffn_norm.buf, **pfn_or,
                                               {.rows = seq_q, .cols = H, .eps = post_eps,
                                                .add_one = cfg_.rms_norm_add_one}))) return st;
                    moe_out_buf = *pfn_or;
                }
                const bool can_fuse_next_attn_norm =
                    (cfg_.residual_multiplier == 1.0f) &&
                    (lw.layer_scalar == 1.0f) && !lw.g4_ple_inp_gate.buf &&
                    !(l + 1u == first_shared_kv_layer && seq_q > 1u) &&
                    !cfg_.has_loop() && !cfg_.is_mhc() && (ar_blk == 0u) &&
                    cvecs_.empty() && (l + 1u < cfg_.num_layers) &&
                    layers_[l + 1u].tp_shards.empty() &&
                    (layers_[l + 1u].attn_dev == &fdev) &&
                    !layers_[l + 1u].ple.active &&
                    (layers_[l + 1u].attn_norm.buf != nullptr);
                BufferPtr& alt_ffn_slot = (h_buf.get() == fsc.h_a.get()) ? fsc.h_b : fsc.h_a;
                auto h_next_or = ensure_scratch(fdev, alt_ffn_slot, h_bytes);
                if (!h_next_or) return h_next_or.status();
                if (can_fuse_next_attn_norm) {
                    auto next_norm_or = ensure_scratch(fdev, fsc.norm, h_bytes);
                    if (!next_norm_or) return next_norm_or.status();
                    if (!(st = fdev.op_add_rmsnorm(fs, *h_buf, *moe_out_buf, *layers_[l + 1u].attn_norm.buf,
                                                   **h_next_or, **next_norm_or,
                                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                                    .add_one = cfg_.rms_norm_add_one}))) return st;
                    h_buf = *h_next_or;
                    precomputed_attn_norm = *next_norm_or;
                } else if (cfg_.residual_multiplier != 1.0f) {
                    if (!(st = fdev.op_scale_add(fs, *moe_out_buf, *h_buf, {.count = seq_q * H, .scale = cfg_.residual_multiplier}))) return st;
                } else {
                    if (!(st = fdev.op_add(fs, *h_buf, *moe_out_buf, **h_next_or, {.count = seq_q * H}))) return st;
                    h_buf = *h_next_or;
                }
            }
        }

        bool g4_layer_scalar_done = false;
        if (lw.g4_ple_inp_gate.buf && lw.g4_ple_proj.buf && lw.g4_ple_post_norm.buf && g4_ple_all_buf) {
            const uint32_t pd = cfg_.gemma4_ple_dim;
            const uint32_t L = cfg_.num_layers;
            const std::size_t pd_bytes = static_cast<std::size_t>(seq_q) * pd * sizeof(float);
            auto& lsc = scratch_for(*cur_dev);
            Stream& ls = cur_dev->default_stream();
            auto pa_or  = ensure_scratch(*cur_dev, lsc.act, pd_bytes);
            auto po_or  = ensure_scratch(*cur_dev, lsc.proj_out, h_bytes);
            if (!pa_or || !po_or) return Status::out_of_memory("Gemma 4 per-layer PLE scratch failed");
            bool gate_fused = false;
            if (g4_ple_dev == cur_dev && lw.g4_ple_inp_gate.dtype == DType::F32 &&
                lw.g4_ple_inp_gate.tensor_scale == 1.0f && seq_q <= 8u) {
                Status gs = cur_dev->op_gemv_f32_gelu_mul(
                    ls, *h_buf, *lw.g4_ple_inp_gate.buf, *g4_ple_all_buf,
                    l * pd, L * pd, **pa_or, seq_q, pd, H);
                if (gs.is_ok()) {
                    gate_fused = true;
                } else if (gs.code() != StatusCode::Unimplemented) {
                    return gs;
                }
            }
            if (!gate_fused) {
                auto pg_or  = ensure_scratch(*cur_dev, lsc.gate, pd_bytes);
                auto pl_or  = ensure_scratch(*cur_dev, lsc.g4_ple_layer, pd_bytes);
                if (!pg_or || !pl_or) return Status::out_of_memory("Gemma 4 per-layer PLE fallback scratch failed");
                if (!(st = cur_dev->op_gemm(ls, *h_buf, *lw.g4_ple_inp_gate.buf, **pg_or,
                                            {.M = seq_q, .N = pd, .K = H, .trans_b = true,
                                             .alpha = lw.g4_ple_inp_gate.tensor_scale, .b_dtype = lw.g4_ple_inp_gate.dtype}))) return st;
                const std::size_t row_b = static_cast<std::size_t>(pd) * sizeof(float);
                if (seq_q == 1u) {
                    if (!(st = transfer_buffer(*g4_ple_dev, *g4_ple_all_buf, static_cast<std::size_t>(l) * row_b,
                                               *cur_dev, **pl_or, 0, row_b))) return st;
                } else if (g4_ple_dev == cur_dev &&
                           cur_dev->copy_buffer_2d(ls, *g4_ple_all_buf, static_cast<std::size_t>(l) * row_b,
                                                   static_cast<std::size_t>(L) * row_b,
                                                   **pl_or, 0u, row_b, row_b, seq_q).is_ok()) {
                    // Single 2D strided DMA (replaces seq_q separate launches per layer!).
                } else {
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const std::size_t src_off = (static_cast<std::size_t>(t) * L + l) * row_b;
                        if (!(st = transfer_buffer(*g4_ple_dev, *g4_ple_all_buf, src_off,
                                                   *cur_dev, **pl_or, static_cast<std::size_t>(t) * row_b, row_b))) return st;
                    }
                }
                if (!(st = cur_dev->op_silu_mul(ls, **pg_or, **pl_or, **pa_or, {.count = seq_q * pd, .gelu = true}))) return st;
            }
            if (!(st = cur_dev->op_gemm(ls, **pa_or, *lw.g4_ple_proj.buf, **po_or,
                                        {.M = seq_q, .N = H, .K = pd, .trans_b = true,
                                         .alpha = lw.g4_ple_proj.tensor_scale, .b_dtype = lw.g4_ple_proj.dtype}))) return st;
            const bool can_fuse_ple_next =
                !(l + 1u == first_shared_kv_layer && seq_q > 1u) &&
                !cfg_.is_hc() && cvecs_.empty() && !dflash2_tap_active_ &&
                (l + 1u < cfg_.num_layers) && layers_[l + 1u].tp_shards.empty() &&
                (layers_[l + 1u].attn_dev == cur_dev) && !layers_[l + 1u].ple.active &&
                (layers_[l + 1u].attn_norm.buf != nullptr);
            BufferPtr& alt_slot = (h_buf.get() == lsc.h_a.get()) ? lsc.h_b : lsc.h_a;
            auto h_next_or = ensure_scratch(*cur_dev, alt_slot, h_bytes);
            if (!h_next_or) return h_next_or.status();
            BufferPtr next_norm_ptr;
            if (can_fuse_ple_next) {
                auto nn_or = ensure_scratch(*cur_dev, lsc.norm, h_bytes);
                if (!nn_or) return nn_or.status();
                next_norm_ptr = *nn_or;
            }
            const bool next_f16 = (can_fuse_ple_next && seq_q <= 6u &&
                                   (layers_[l + 1u].wq.dtype == DType::NVFP4_SPLIT || layers_[l + 1u].wq.dtype == DType::MXFP8));
            const bool next_q8  = (can_fuse_ple_next && !next_f16 && seq_q <= 6u && ((H & 31u) == 0u) &&
                                   (layers_[l + 1u].wq.dtype == DType::Q8_0 || layers_[l + 1u].wq.dtype == DType::Q4_K || layers_[l + 1u].wq.dtype == DType::Q6_K));
            Status ps = cur_dev->op_postnorm_add_prenorm(
                ls, **po_or, *h_buf, *lw.g4_ple_post_norm.buf,
                can_fuse_ple_next ? *layers_[l + 1u].attn_norm.buf : *lw.g4_ple_post_norm.buf,
                **h_next_or, can_fuse_ple_next ? *next_norm_ptr : **h_next_or,
                seq_q, H, cfg_.rms_norm_eps, cfg_.rms_norm_eps,
                cfg_.rms_norm_add_one, next_f16, lw.layer_scalar, next_q8,
                /*skip_prenorm=*/!can_fuse_ple_next, /*post_add_one_override=*/0);
            if (ps.is_ok()) {
                h_buf = *h_next_or;
                g4_layer_scalar_done = true;
                if (can_fuse_ple_next) precomputed_attn_norm = next_norm_ptr;
                else precomputed_attn_norm.reset();
            } else {
                if (ps.code() != StatusCode::Unimplemented) return ps;
                auto pn_or = ensure_scratch(*cur_dev, lsc.post_norm, h_bytes);
                if (!pn_or) return pn_or.status();
                if (!(st = cur_dev->op_rmsnorm(ls, **po_or, *lw.g4_ple_post_norm.buf, **pn_or,
                                               {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
                if (!(st = cur_dev->op_add(ls, *h_buf, **pn_or, *h_buf, {.count = seq_q * H}))) return st;
                precomputed_attn_norm.reset();
            }
        }
        if (!g4_layer_scalar_done && lw.layer_scalar != 1.0f) {
            if (!(st = cur_dev->op_scale_add(cur_dev->default_stream(), *h_buf, *h_buf,
                                             {.count = seq_q * H, .scale = lw.layer_scalar - 1.0f}))) return st;
            precomputed_attn_norm.reset();
        }
        if (!(st = apply_layer_cvecs(l))) return st;
        if (dflash2_tap_active_ && dflash2_) {
            const int ti = dflash2_->tap_index_for_layer(l);
            if (ti >= 0 && seq_q > dflash2_tap_row_start_) {
                const uint32_t tap_rows = seq_q - dflash2_tap_row_start_;
                if (!(st = cur_dev->op_dflash_tap_copy(
                          cur_dev->default_stream(), *h_buf, *dflash2_->tap_buffer(),
                          dflash2_tap_row_start_, tap_rows, H, static_cast<uint32_t>(ti),
                          static_cast<uint32_t>(dflash2_->config().target_layer_ids.size())))) {
                    return st;
                }
            }
        }
        tp_mark(*cur_dev, tp_hc_ms);
    }

    if (!(st = flush_pending_hc())) return st;
    if (cfg_.is_mhc() && HC > 1u) {
        std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
        if (!(st = cur_dev->copy_from_device(xs.data(), *h_buf, 0, stream_bytes))) return st;
        std::vector<float> x_out(static_cast<std::size_t>(seq_q) * H, 0.0f);
        const float inv_hc = 1.0f / static_cast<float>(HC);
        for (uint32_t t = 0; t < seq_q; ++t) {
            float* dst = x_out.data() + static_cast<std::size_t>(t) * H;
            for (uint32_t c = 0; c < HC; ++c) {
                const float* src = xs.data() + (static_cast<std::size_t>(t) * HC + c) * H;
                for (uint32_t d = 0; d < H; ++d) dst[d] += src[d] * inv_hc;
            }
        }
        auto& esc = scratch_for(*cur_dev);
        BufferPtr& alt = (h_buf.get() == esc.h_a.get()) ? esc.h_b : esc.h_a;
        auto h_col_or = ensure_scratch(*cur_dev, alt, h_bytes);
        if (!h_col_or) return h_col_or.status();
        if (!(st = cur_dev->copy_to_device(**h_col_or, 0, x_out.data(), h_bytes))) return st;
        h_buf = *h_col_or;
    }
    if (ar_blk > 0u && !output_attn_res_q_.empty()) {
        if (!(st = run_block_attn_res(*cur_dev, output_attn_res_q_, output_attn_res_norm_, h_buf))) return st;
    }
    if (prof_p) {
        (void)cur_dev->synchronize();
        const double tot = tp_total.elapsed_ms();
        const double tps = tot > 0.0 ? (1000.0 * static_cast<double>(seq_q) / tot) : 0.0;
        SI_LOG_INFO("PrefillProfile M=%u total=%.1fms (%.1f tok/s) | "
                    "ple=%.1f hc=%.1f gdn_proj=%.1f gdn_step=%.1f gdn_out=%.1f "
                    "attn_proj=%.1f attn_sdpa=%.1f moe_rtr=%.1f moe_ffn=%.1f shexp=%.1f dense=%.1f",
                    seq_q, tot, tps,
                    tp_ple_ms, tp_hc_ms, tp_gdn_proj_ms, tp_gdn_step_ms, tp_gdn_out_ms,
                    tp_attn_proj_ms, tp_attn_sdpa_ms, tp_moe_rtr_ms, tp_moe_ffn_ms, tp_shexp_ms, tp_dense_ms);
    }
    kv_cache_.advance(kv_advance_tokens);
    return std::make_pair(cur_dev, std::move(h_buf));
}

Status TransformerModel::run_lm_head_last_device(
    Device* cur_dev, Buffer& h_buf, uint32_t seq_q,
    Device*& out_ldev, BufferPtr& out_logits_buf) {
    if (!lm_head_.buf) {
        return Status::invalid_argument("Model has no lm_head (encoder-only / embedder / reranker)");
    }
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;

    Device& ldev = *plan_.lm_head_device;
    Stream& ls = ldev.default_stream();
    auto& lsc = scratch_for(ldev);
    const std::size_t last_in_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
    const std::size_t last_tok_bytes = static_cast<std::size_t>(H) * sizeof(float);
    const std::size_t last_tok_off = static_cast<std::size_t>(seq_q - 1) * last_in_bytes;

    Buffer* norm_in = &h_buf;
    Status st = Status::ok();
    if (cur_dev != &ldev || seq_q > 1) {
        auto last_h_or = ensure_scratch(ldev, lsc.lm_h, last_in_bytes);
        if (!last_h_or) return last_h_or.status();
        st = transfer_buffer(*cur_dev, h_buf, last_tok_off, ldev, **last_h_or, 0, last_in_bytes);
        if (!st) return st;
        norm_in = last_h_or->get();
    }

    auto final_norm_or = ensure_scratch(ldev, lsc.lm_norm, last_tok_bytes);
    if (!final_norm_or) return final_norm_or.status();
    if (cfg_.is_hc() && cfg_.hc_static) {
        if (!(st = run_static_hc_read(ldev, *norm_in, *hc_head_read_.buf, *output_norm_.buf, **final_norm_or, 1))) return st;
    } else if (cfg_.is_hc()) {
        if (!(st = run_hc_read(ldev, *norm_in, output_hc_, **final_norm_or, nullptr, 1))) return st;
    } else {
        if (!(st = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **final_norm_or,
                                   {.rows = 1, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) return st;
    }

    const uint32_t out_vocab = effective_vocab_size();
    const std::size_t logits_bytes = static_cast<std::size_t>(out_vocab) * sizeof(float);
    auto logits_buf_or = ensure_scratch(ldev, lsc.logits, logits_bytes);
    if (!logits_buf_or) return logits_buf_or.status();
    static const bool prof_decode_env = []() {
        const char* v = std::getenv("SI_PROFILE_DECODE");
        return v && v[0] == '1';
    }();
    if (prof_decode_env && seq_q == 1u) {
        (void)ldev.synchronize();
        Timer lm_t;
        if (!(st = ldev.op_gemm(ls, **final_norm_or, *lm_head_.buf, **logits_buf_or,
                                {.M = 1, .N = out_vocab, .K = H, .trans_b = true, .alpha = lm_head_.tensor_scale * cfg_.output_multiplier, .b_dtype = lm_head_.dtype}))) return st;
        (void)ldev.synchronize();
        SI_LOG_INFO("DecodeProfile lm_head(%s N=%u K=%u): %.2fms",
                    dtype_name(lm_head_.dtype), out_vocab, H, lm_t.elapsed_ms());
    } else {
        if (!(st = ldev.op_gemm(ls, **final_norm_or, *lm_head_.buf, **logits_buf_or,
                                {.M = 1, .N = out_vocab, .K = H, .trans_b = true, .alpha = lm_head_.tensor_scale * cfg_.output_multiplier, .b_dtype = lm_head_.dtype}))) return st;
    }

    out_ldev = &ldev;
    out_logits_buf = *logits_buf_or;
    return Status::ok();
}

StatusOr<std::vector<float>> TransformerModel::finalize_logits_from_device(
    Device& ldev, const Buffer& logits_buf) {
    const uint32_t out_vocab = effective_vocab_size();
    const std::size_t logits_bytes = static_cast<std::size_t>(out_vocab) * sizeof(float);
    std::vector<float> logits(out_vocab);
    Status st = ldev.copy_from_device(logits.data(), logits_buf, 0, logits_bytes);
    if (!st) return st;
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        for (float& v : logits) v = cap * std::tanh(v / cap);
    }
    return logits;
}

StatusOr<std::vector<float>> TransformerModel::run_lm_head_last(
    Device* cur_dev, Buffer& h_buf, uint32_t seq_q) {
    if (tp_full_active_ && tp_last_h1_) {
        return run_lm_head_last_tp2(h_buf, *tp_last_h1_, seq_q);
    }
    Device* ldev = nullptr;
    BufferPtr logits_buf;
    Status st = run_lm_head_last_device(cur_dev, h_buf, seq_q, ldev, logits_buf);
    if (!st) return st;
    return finalize_logits_from_device(*ldev, *logits_buf);
}

StatusOr<std::vector<float>> TransformerModel::forward(std::span<const int32_t> tokens,
                                                       uint32_t pos_offset) {
    struct CpuSpinGuard {
        std::vector<Device*> cpus;
        explicit CpuSpinGuard(const std::vector<Device*>& devs) {
            for (Device* d : devs) {
                if (d && d->info().kind == DeviceKind::Cpu) {
                    d->set_active_spin(true);
                    cpus.push_back(d);
                }
            }
        }
        ~CpuSpinGuard() {
            for (Device* d : cpus) d->set_active_spin(false);
        }
    } cpu_spin_guard(plan_.active_devices);
    if (tokens.size() > 1u) {
        // Prefill may grow scratch buffers -> invalidate any previously captured decode graph.
        if (decode_graph_state_ == DecodeGraphState::Captured ||
            decode_graph_state_ == DecodeGraphState::Warmed ||
            tp2_graph_state_ == DecodeGraphState::Captured ||
            tp2_graph_state_ == DecodeGraphState::Warmed) {
            invalidate_decode_graph();
        }
    }

    const bool can_use_graph = (tokens.size() == 1u) && single_gpu_graph_eligible_ &&
                               cvecs_.empty() && active_lora_ == nullptr &&
                               decode_graph_state_ != DecodeGraphState::Disabled;

    if (can_use_graph) {
        Device& dev = *plan_.embed_device;
        auto& esc = scratch_for(dev);
        const uint32_t H = cfg_.hidden_size;
        const std::size_t h_bytes = static_cast<std::size_t>(H) * sizeof(float);
        Status st = Status::ok();

        // 1. Pre-graph host prep: upload token embedding (or token id) + optional PLE n-gram rows.
        if (host_tok_embd_.valid()) {
            auto h_or = ensure_scratch(dev, esc.h_a, h_bytes);
            if (!h_or) return h_or.status();
            std::vector<float> emb_host(H, 0.0f);
            const int32_t tid = tokens[0];
            if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
                dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, emb_host.data(), H);
                const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                if (escale != 1.0f) {
                    for (uint32_t d = 0; d < H; ++d) emb_host[d] *= escale;
                }
                if (cfg_.embed_norm) {
                    float ss = 0.0f;
                    for (uint32_t d = 0; d < H; ++d) ss += emb_host[d] * emb_host[d];
                    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                    for (uint32_t d = 0; d < H; ++d) emb_host[d] *= inv_rms;
                }
            }
            if (!(st = dev.copy_to_device(**h_or, 0, emb_host.data(), h_bytes))) return st;
        } else {
            if (!esc.ids || esc.ids->size_bytes() < sizeof(int32_t) || !esc.ids->host_ptr()) {
                auto pb = dev.allocate(64u, MemDomain::HostPinned);
                if (pb && (*pb)->host_ptr()) esc.ids = std::move(*pb);
            }
            if (esc.ids && esc.ids->host_ptr()) {
                *static_cast<int32_t*>(esc.ids->host_ptr()) = tokens[0];
                std::atomic_thread_fence(std::memory_order_release);
            } else {
                auto ids_or = ensure_scratch(dev, esc.ids, sizeof(int32_t));
                if (!ids_or) return ids_or.status();
                if (!(st = dev.copy_to_device(**ids_or, 0, tokens.data(), sizeof(int32_t)))) return st;
            }
        }

        if (ple_layer_count_ == 1u && ple_table_.valid()) {
            const uint32_t ple_ed = ple_state_.embed_dim();
            const std::size_t ple_bytes = static_cast<std::size_t>(ple_ed) * sizeof(float);
            auto pe_or = ensure_scratch(dev, esc.ple_emb, ple_bytes);
            if (!pe_or) return pe_or.status();
            std::vector<float> ple_emb_h(ple_ed, 0.0f);
            ple_hash_and_gather_f32(ple_state_, ple_table_, tokens,
                                    cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                    cfg_.ple_head_offsets, ple_emb_h.data());
            if (!(st = dev.copy_to_device(**pe_or, 0, ple_emb_h.data(), ple_bytes))) return st;
        }
        if (cfg_.gemma4_ple_dim > 0u && ple_table_.valid() && g4_ple_model_proj_.buf && g4_ple_proj_norm_.buf) {
            const uint32_t total_pd = cfg_.num_layers * cfg_.gemma4_ple_dim;
            const std::size_t ple_bytes = static_cast<std::size_t>(total_pd) * sizeof(float);
            auto pt_or = ensure_scratch(dev, esc.g4_ple_tok, ple_bytes);
            if (!pt_or) return pt_or.status();
            std::vector<float> ptok_h(total_pd, 0.0f);
            const int32_t tid = tokens[0];
            if (tid >= 0 && static_cast<uint64_t>(tid) < ple_table_.num_rows) {
                const auto* tb = static_cast<const uint8_t*>(ple_table_.data);
                dequantize_row(ple_table_.dtype, tb + static_cast<uint64_t>(tid) * ple_table_.row_bytes, ptok_h.data(), total_pd);
                const float tok_scale = std::sqrt(static_cast<float>(cfg_.gemma4_ple_dim)) / std::sqrt(2.0f);
                for (uint32_t i = 0; i < total_pd; ++i) ptok_h[i] *= tok_scale;
            }
            if (!(st = dev.copy_to_device(**pt_or, 0, ptok_h.data(), ple_bytes))) return st;
        }

        // 2a. Fast replay path: ONE cudaGraphLaunch executes the entire trunk + LM head!
        if (decode_graph_state_ == DecodeGraphState::Captured && esc.logits) {
            if (!(st = kv_cache_.ensure_blocks_for(pos_offset + 1u))) return st;
            if (!(st = dev.launch_decode_graph(pos_offset))) return st;
            kv_cache_.advance(1u);
            if (cfg_.is_moe()) {
                stats_.moe_expert_dispatches += static_cast<uint64_t>(cfg_.num_layers) * cfg_.num_experts_per_tok;
            }
            return finalize_logits_from_device(dev, *esc.logits);
        }

        // 2b. Capture path (second decode step, after step 0 warmed every persistent buffer!)
        if (decode_graph_state_ == DecodeGraphState::Warmed) {
            if (!(st = kv_cache_.ensure_blocks_for(kv_cache_.max_seq_len()))) return st;
            if (dev.begin_decode_graph_capture(pos_offset).is_ok()) {
                pre_uploaded_decode_ = true;
                auto trunk_or = forward_trunk(tokens, pos_offset);
                Device* ldev = nullptr;
                BufferPtr logits_buf;
                Status cap_st = trunk_or.status();
                bool argmax_in_graph = false;
                if (cap_st.is_ok()) {
                    cap_st = run_lm_head_last_device(trunk_or->first, *trunk_or->second, 1u, ldev, logits_buf);
                    if (cap_st.is_ok() && ldev == &dev && logits_buf) {
                        argmax_in_graph = dev.op_argmax_batch_launch(dev.default_stream(), *logits_buf, 1u, effective_vocab_size()).is_ok();
                    }
                }
                pre_uploaded_decode_ = false;
                Status end_st = dev.end_decode_graph_capture();
                single_gpu_argmax_batched_ = (cap_st.is_ok() && end_st.is_ok() && argmax_in_graph);
                if (cap_st.is_ok() && end_st.is_ok()) {
                    decode_graph_state_ = DecodeGraphState::Captured;
                    decode_graph_dev_ = &dev;
                    SI_LOG_INFO("Decode CUDA graph captured (pos=%u, free_vram=%.2f GiB)",
                                pos_offset, static_cast<double>(dev.query_free_mem_bytes()) / (1024.0 * 1024.0 * 1024.0));
                    if (!(st = dev.launch_decode_graph(pos_offset))) return st;
                    return finalize_logits_from_device(*ldev, *logits_buf);
                }
                // Capture failed cleanly (e.g. unexpected fallback op) -> disable graph & run eagerly.
                dev.invalidate_decode_graph();
                decode_graph_state_ = DecodeGraphState::Disabled;
                SI_LOG_DEBUG("Decode CUDA graph capture disabled: %s / %s",
                             cap_st.to_string().c_str(), end_st.to_string().c_str());
                // Note: forward_trunk already advanced kv_cache if cap_st succeeded; rewind or run clean!
                if (!cap_st.is_ok()) {
                    pre_uploaded_decode_ = true;
                    auto t2 = forward_trunk(tokens, pos_offset);
                    pre_uploaded_decode_ = false;
                    if (!t2) return t2.status();
                    return run_lm_head_last(t2->first, *t2->second, 1u);
                }
                // If cap_st succeeded but end_st failed, kernels never ran; re-run eagerly without double-advancing KV.
                pre_uploaded_decode_ = true;
                auto t2 = forward_trunk(tokens, pos_offset);
                pre_uploaded_decode_ = false;
                if (!t2) return t2.status();
                return run_lm_head_last(t2->first, *t2->second, 1u);
            }
            decode_graph_state_ = DecodeGraphState::Disabled;
        }

        // 2c. Warmup path (first decode step: allocates every persistent scratch & backend buffer!)
        pre_uploaded_decode_ = true;
        auto trunk_or = forward_trunk(tokens, pos_offset);
        pre_uploaded_decode_ = false;
        if (!trunk_or) return trunk_or.status();
        auto logits_or = run_lm_head_last(trunk_or->first, *trunk_or->second, 1u);
        if (logits_or.is_ok() && decode_graph_state_ == DecodeGraphState::Cold) {
            decode_graph_state_ = DecodeGraphState::Warmed;
        }
        return logits_or;
    }

    // Auto-chunk large prefill prompts: cap Regime 2 TP2 CPU-tail to 128 tokens to protect VRAM headroom;
    // otherwise use single-GPU balanced chunk ladder (amortizing MoE/dense weight reads).
    uint32_t max_prefill_chunk = tp_cputail_active_ ? 128u : 512u;
    if (!tp_cputail_active_ && plan_.embed_device) {
        const uint64_t fv = plan_.embed_device->query_free_mem_bytes();
        if (dense_prefill_gpu_ != nullptr) {
            // Amortize PCIe weight sweeps across larger chunks while keeping >= 128 MiB staging headroom!
            if (fv >= (800ULL * 1024ULL * 1024ULL))       max_prefill_chunk = 1024u;
            else if (fv >= (450ULL * 1024ULL * 1024ULL))  max_prefill_chunk = 512u;
            else if (fv >= (256ULL * 1024ULL * 1024ULL))  max_prefill_chunk = 256u;
            else                                          max_prefill_chunk = 128u;
        } else if (ram_full_pinned_ && fv >= (1200ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 6144u;
        } else if (fv >= (1536ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 2048u;
        } else if (fv >= (420ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 1536u;
        } else if (fv >= (310ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 1344u;
        } else if (fv >= (256ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 1024u;
        } else if (fv >= (140ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 256u;
        } else {
            max_prefill_chunk = 128u;
        }
    }
    if (const char* env_chunk = std::getenv("SI_PREFILL_CHUNK")) {
        const int v = std::atoi(env_chunk);
        if (v >= 64 && v <= 12288) max_prefill_chunk = static_cast<uint32_t>(v);
    }
    // After large prefill on host-backed MoE (e.g. NemoChonk), synchronously pipeline the hottest
    // missed experts into the coldest VRAM slots (single DMA sync at end, ~15-25ms) so decode starts
    // warm immediately with ZERO background PCIe/GDDR7 contention during tokens 1..32!
    auto preseed_hot_vram = [&]() {
        static const bool disable_promo = []() {
            const char* v = std::getenv("SI_DISABLE_VRAM_PROMO");
            return v && v[0] == '1';
        }();
        auto& gc = gpu_exp_cache_;
        if (disable_promo || !gc.active() || tokens.size() < 256u) return;
        const uint32_t E = gc.num_experts;
        struct Cand { uint32_t heat; uint32_t l; uint32_t e; };
        struct Victim { uint32_t heat; uint32_t slot; };
        std::vector<Cand> cands;
        std::vector<Victim> victims;
        {
            std::shared_lock<std::shared_mutex> rlock(gc.mu);
            cands.reserve(2048u);
            victims.reserve(gc.capacity);
            for (uint32_t l = 0u; l < layers_.size(); ++l) {
                const auto& lw = layers_[l];
                if (!lw.host_moe_up_exps.valid()) continue;
                for (uint32_t e = 0u; e < E; ++e) {
                    const std::size_t key = static_cast<std::size_t>(l) * E + e;
                    const uint32_t h = gc.hit_counts[key];
                    if (h >= 4u && gc.slot_map[key] < 0) cands.push_back({h, l, e});
                }
            }
            for (uint32_t s = 0u; s < gc.used; ++s) {
                const auto& m = gc.slots[s];
                const uint32_t vh = m.valid ? gc.hit_counts[static_cast<std::size_t>(m.layer) * E + m.eid] : 0u;
                victims.push_back({vh, s});
            }
        }
        const std::size_t max_swaps = std::min<std::size_t>({cands.size(), victims.size(), 256u});
        if (max_swaps == 0u) return;
        std::partial_sort(cands.begin(), cands.begin() + max_swaps, cands.end(),
                          [](const Cand& a, const Cand& b) { return a.heat > b.heat; });
        std::partial_sort(victims.begin(), victims.begin() + max_swaps, victims.end(),
                          [](const Victim& a, const Victim& b) { return a.heat < b.heat; });
        std::size_t n_swap = 0u;
        while (n_swap < max_swaps) {
            const uint32_t vh = victims[n_swap].heat;
            const uint32_t ch = cands[n_swap].heat;
            if (vh > 0u && ch < vh + std::max<uint32_t>(2u, vh / 2u)) break;
            ++n_swap;
        }
        if (n_swap == 0u) return;
        if (!ram_full_pinned_) {
            for (std::size_t i = 0u; i < n_swap; ++i) {
                const auto& c = cands[i];
                const auto& lw = layers_[c.l];
                enqueue_gpu_expert(c.l, c.e,
                                   gc.is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(c.e) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                                   lw.host_moe_up_exps.data + static_cast<std::size_t>(c.e) * lw.host_moe_up_exps.exp_bytes,
                                   lw.host_moe_down_exps.data + static_cast<std::size_t>(c.e) * lw.host_moe_down_exps.exp_bytes);
            }
            return;
        }
        std::unique_lock<std::shared_mutex> wlock(gc.mu);
        struct SwapOp { uint32_t l; uint32_t e; uint32_t uv; };
        std::vector<SwapOp> ops;
        ops.reserve(n_swap);
        for (std::size_t i = 0u; i < n_swap; ++i) {
            const auto& c = cands[i];
            const std::size_t ckey = static_cast<std::size_t>(c.l) * E + c.e;
            if (gc.slot_map[ckey] >= 0) continue;
            ops.push_back({c.l, c.e, victims[i].slot});
        }
        const uint64_t cur_epoch = gc.epoch.load(std::memory_order_acquire);
        bool ok = true;
        for (std::size_t i = 0u; i < ops.size() && ok; ++i) {
            const auto& op = ops[i];
            const std::size_t ckey = static_cast<std::size_t>(op.l) * E + op.e;
            auto& vm = gc.slots[op.uv];
            if (vm.valid) {
                gc.slot_map[static_cast<std::size_t>(vm.layer) * E + vm.eid] = -1;
                vm.valid = false;
                ++gc.total_evictions;
            }
            const auto& lw = layers_[op.l];
            const bool last = (i + 1u == ops.size());
            if (gc.is_gated && lw.host_moe_gate_exps.valid()) {
                ok = gc.dev->copy_to_device_bg_async(
                    *gc.gate_buf, static_cast<std::size_t>(op.uv) * gc.gate_exp_bytes,
                    lw.host_moe_gate_exps.data + static_cast<std::size_t>(op.e) * lw.host_moe_gate_exps.exp_bytes,
                    gc.gate_exp_bytes, 3u, true).is_ok();
            }
            if (ok) {
                ok = gc.dev->copy_to_device_bg_async(
                    *gc.up_buf, static_cast<std::size_t>(op.uv) * gc.up_exp_bytes,
                    lw.host_moe_up_exps.data + static_cast<std::size_t>(op.e) * lw.host_moe_up_exps.exp_bytes,
                    gc.up_exp_bytes, 3u, true).is_ok();
            }
            if (ok) {
                if (last) {
                    ok = gc.dev->copy_to_device_bg(
                        *gc.down_buf, static_cast<std::size_t>(op.uv) * gc.dn_exp_bytes,
                        lw.host_moe_down_exps.data + static_cast<std::size_t>(op.e) * lw.host_moe_down_exps.exp_bytes,
                        gc.dn_exp_bytes, true).is_ok();
                } else {
                    ok = gc.dev->copy_to_device_bg_async(
                        *gc.down_buf, static_cast<std::size_t>(op.uv) * gc.dn_exp_bytes,
                        lw.host_moe_down_exps.data + static_cast<std::size_t>(op.e) * lw.host_moe_down_exps.exp_bytes,
                        gc.dn_exp_bytes, 3u, true).is_ok();
                }
            }
            if (ok) {
                gc.slots[op.uv] = {op.l, op.e, 2u, true, cur_epoch};
                gc.slot_map[ckey] = static_cast<int32_t>(op.uv);
                ++stats_.moe_expert_promotions;
            }
        }
    };

    if (tokens.size() > max_prefill_chunk) {
        // Balanced chunking (rounded up to multiple of 16): eliminates slow tiny tail chunks & cuts MoE sweeps!
        const std::size_t n_chunks = (tokens.size() + max_prefill_chunk - 1u) / max_prefill_chunk;
        std::size_t balanced_chunk = (tokens.size() + n_chunks - 1u) / n_chunks;
        balanced_chunk = (balanced_chunk + 15u) & ~std::size_t{15u};
        const uint32_t step_chunk = static_cast<uint32_t>(std::min<std::size_t>(max_prefill_chunk, balanced_chunk));
        Device* last_dev = nullptr;
        BufferPtr last_h;
        uint32_t last_len = 0u;
        std::size_t off = 0u;
        const bool can_prune_g4 = (cfg_.num_kv_shared_layers > 0u && !dflash2_tap_active_);
        while (off < tokens.size()) {
            const uint32_t chunk = static_cast<uint32_t>(
                std::min<std::size_t>(step_chunk, tokens.size() - off));
            const bool is_last_chunk = (off + chunk >= tokens.size());
            const bool do_skip = (!is_last_chunk && can_prune_g4);
            const bool do_prune = (is_last_chunk && chunk > 1u && can_prune_g4);
            auto trunk_or = forward_trunk(tokens.subspan(off, chunk),
                                          pos_offset + static_cast<uint32_t>(off),
                                          do_prune, do_skip);
            if (!trunk_or) return trunk_or.status();
            last_dev = trunk_or->first;
            last_h = std::move(trunk_or->second);
            last_len = do_prune ? 1u : chunk;
            off += chunk;
        }
        preseed_hot_vram();
        return run_lm_head_last(last_dev, *last_h, last_len);
    }

    const bool do_prune_single = (tokens.size() > 1u && cfg_.num_kv_shared_layers > 0u);
    auto trunk_or = forward_trunk(tokens, pos_offset, do_prune_single, false);
    if (!trunk_or) return trunk_or.status();
    preseed_hot_vram();
    return run_lm_head_last(trunk_or->first, *trunk_or->second,
                            do_prune_single ? 1u : static_cast<uint32_t>(tokens.size()));
}

StatusOr<int32_t> TransformerModel::forward_decode_greedy_fast(int32_t token, uint32_t pos_offset) {
    if (decode_graph_state_ != DecodeGraphState::Captured || !single_gpu_graph_eligible_ ||
        !cvecs_.empty() || active_lora_ != nullptr) {
        return Status::unimplemented("greedy fast path not ready");
    }
    Device& dev = *plan_.embed_device;
    auto& esc = scratch_for(dev);
    if (!esc.logits) return Status::unimplemented("logits scratch missing");

    const uint32_t H = cfg_.hidden_size;
    const std::size_t h_bytes = static_cast<std::size_t>(H) * sizeof(float);
    Status st = Status::ok();
    int32_t one[1] = {token};

    if (host_tok_embd_.valid()) {
        std::vector<float> emb_host(H, 0.0f);
        if (token >= 0 && static_cast<uint64_t>(token) < host_tok_embd_.num_rows) {
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(token) * host_tok_embd_.row_bytes, emb_host.data(), H);
            const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
            if (escale != 1.0f) {
                for (uint32_t d = 0; d < H; ++d) emb_host[d] *= escale;
            }
            if (cfg_.embed_norm) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < H; ++d) ss += emb_host[d] * emb_host[d];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                for (uint32_t d = 0; d < H; ++d) emb_host[d] *= inv_rms;
            }
        }
        if (!(st = dev.copy_to_device_async(dev.default_stream(), *esc.h_a, 0, emb_host.data(), h_bytes))) return st;
    } else if (esc.ids && esc.ids->host_ptr()) {
        *static_cast<int32_t*>(esc.ids->host_ptr()) = token;
        std::atomic_thread_fence(std::memory_order_release);
    } else {
        if (!(st = dev.copy_to_device_async(dev.default_stream(), *esc.ids, 0, one, sizeof(int32_t)))) return st;
    }

    if (ple_layer_count_ == 1u && ple_table_.valid()) {
        const uint32_t ple_ed = ple_state_.embed_dim();
        const std::size_t ple_bytes = static_cast<std::size_t>(ple_ed) * sizeof(float);
        std::vector<float> ple_emb_h(ple_ed, 0.0f);
        ple_hash_and_gather_f32(ple_state_, ple_table_, std::span<const int32_t>(one, 1),
                                cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                cfg_.ple_head_offsets, ple_emb_h.data());
        if (!(st = dev.copy_to_device_async(dev.default_stream(), *esc.ple_emb, 0, ple_emb_h.data(), ple_bytes))) return st;
    }
    if (cfg_.gemma4_ple_dim > 0u && ple_table_.valid() && g4_ple_model_proj_.buf && g4_ple_proj_norm_.buf) {
        const uint32_t total_pd = cfg_.num_layers * cfg_.gemma4_ple_dim;
        const std::size_t ple_bytes = static_cast<std::size_t>(total_pd) * sizeof(float);
        std::vector<float> ptok_h(total_pd, 0.0f);
        if (token >= 0 && static_cast<uint64_t>(token) < ple_table_.num_rows) {
            const auto* tb = static_cast<const uint8_t*>(ple_table_.data);
            dequantize_row(ple_table_.dtype, tb + static_cast<uint64_t>(token) * ple_table_.row_bytes, ptok_h.data(), total_pd);
            const float tok_scale = std::sqrt(static_cast<float>(cfg_.gemma4_ple_dim)) / std::sqrt(2.0f);
            for (uint32_t i = 0; i < total_pd; ++i) ptok_h[i] *= tok_scale;
        }
        if (!(st = dev.copy_to_device(*esc.g4_ple_tok, 0, ptok_h.data(), ple_bytes))) return st;
    }

    if (!(st = kv_cache_.ensure_blocks_for(pos_offset + 1u))) return st;
    if (!(st = dev.launch_decode_graph(pos_offset))) return st;
    kv_cache_.advance(1u);
    if (cached_prefix_tokens_.size() == pos_offset) {
        cached_prefix_tokens_.push_back(token);
    }
    if (cfg_.is_moe()) {
        stats_.moe_expert_dispatches += static_cast<uint64_t>(cfg_.num_layers) * cfg_.num_experts_per_tok;
    }
    if (single_gpu_argmax_batched_) {
        int32_t tok = 0;
        float val = 0.0f;
        st = dev.op_argmax_batch_read(dev.default_stream(), 1u, &tok, &val);
        if (st.is_ok()) return tok;
        if (st.code() != StatusCode::Unimplemented) return st;
        // Graph already executed & mutated KV/recurrent state: fall back to op_argmax on esc.logits rather than re-running forward()!
        single_gpu_argmax_batched_ = false;
    }
    return dev.op_argmax(dev.default_stream(), *esc.logits, effective_vocab_size());
}

StatusOr<std::vector<float>> TransformerModel::lookup_embeddings(std::span<const int32_t> tokens) {
    if (tokens.empty()) return std::vector<float>{};
    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    if (host_tok_embd_.valid()) {
        std::vector<float> out(static_cast<std::size_t>(seq_q) * H, 0.0f);
        const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
        for (uint32_t t = 0u; t < seq_q; ++t) {
            const int32_t tid = tokens[t];
            float* dst = out.data() + static_cast<std::size_t>(t) * H;
            if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                if (escale != 1.0f) {
                    for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                }
            }
        }
        return out;
    }
    Device* dev = plan_.embed_device;
    auto ids_or = dev->allocate(tokens.size() * sizeof(int32_t), MemDomain::DeviceLocal);
    if (!ids_or) return ids_or.status();
    Status st = dev->copy_to_device(**ids_or, 0, tokens.data(), tokens.size() * sizeof(int32_t));
    if (!st) return st;

    auto h_or = dev->allocate(static_cast<std::size_t>(seq_q) * H * sizeof(float), MemDomain::DeviceLocal);
    if (!h_or) return h_or.status();
    st = dev->op_embedding(dev->default_stream(), *token_embd_.buf, **ids_or, **h_or,
                           EmbeddingParams{
                               .tokens = seq_q, .hidden_dim = H, .vocab_size = cfg_.vocab_size,
                               .weight_dtype = token_embd_.dtype, .scale = token_embd_.tensor_scale * cfg_.embedding_scale,
                           });
    if (!st) return st;
    std::vector<float> out(static_cast<std::size_t>(seq_q) * H);
    st = dev->copy_from_device(out.data(), **h_or, 0, out.size() * sizeof(float));
    if (!st) return st;
    return out;
}

StatusOr<std::vector<float>> TransformerModel::forward_embeddings_with_tokens(
    std::span<const float> embeddings,
    std::span<const int32_t> tokens,
    uint32_t pos_offset) {
    const uint32_t H = cfg_.hidden_size;
    if (embeddings.empty() || H == 0 || (embeddings.size() % H) != 0) {
        return Status::invalid_argument("forward_embeddings_with_tokens() requires non-empty multiple of hidden_size");
    }
    const uint32_t seq_q = static_cast<uint32_t>(embeddings.size() / H);
    Device* cur_dev = plan_.embed_device;
    auto h_or = cur_dev->allocate(embeddings.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!h_or) return h_or.status();
    Status st = cur_dev->copy_to_device(**h_or, 0, embeddings.data(), (*h_or)->size_bytes());
    if (!st) return st;

    auto trunk_or = forward_trunk_from_embeddings(cur_dev, std::move(*h_or), seq_q, pos_offset, tokens);
    if (!trunk_or) return trunk_or.status();
    return run_lm_head_last(trunk_or->first, *trunk_or->second, seq_q);
}

StatusOr<std::vector<float>> TransformerModel::forward_embeddings(
    std::span<const float> embeddings, uint32_t pos_offset) {
    return forward_embeddings_with_tokens(embeddings, {}, pos_offset);
}

StatusOr<TransformerModel::MultimodalPrompt> TransformerModel::prepare_multimodal_prompt(
    std::string_view prompt_text,
    const std::vector<RgbImage>& images,
    bool add_bos,
    const std::vector<AudioClip>& audios,
    const std::vector<std::vector<RgbImage>>& videos) {
    const uint32_t H = cfg_.hidden_size;
    const bool need_vision = !images.empty() || !videos.empty();
    const bool need_audio = !audios.empty();
    if (need_vision && !vision_encoder_) {
        return Status::invalid_argument("Model has no VisionEncoder attached");
    }
    if (need_audio && !audio_encoder_) {
        return Status::invalid_argument("Model has no AudioEncoder attached");
    }
    if (need_vision) {
        const auto& vcfg = vision_encoder_->config();
        if (vcfg.projection_dim > 0u && vcfg.projection_dim != H) {
            return Status::invalid_argument("VisionEncoder projection_dim (" + std::to_string(vcfg.projection_dim) +
                                            ") does not match LLM hidden_size (" + std::to_string(H) + ")");
        }
    }
    if (need_audio) {
        const auto& acfg = audio_encoder_->config();
        if (acfg.projection_dim > 0u && acfg.projection_dim != H) {
            return Status::invalid_argument("AudioEncoder projection_dim (" + std::to_string(acfg.projection_dim) +
                                            ") does not match LLM hidden_size (" + std::to_string(H) + ")");
        }
    }

    auto resolve_tok = [&](int32_t c_id, int32_t cfg_id, std::initializer_list<std::string_view> names) -> int32_t {
        if (c_id >= 0 && static_cast<uint32_t>(c_id) < cfg_.vocab_size) return c_id;
        if (cfg_id >= 0 && static_cast<uint32_t>(cfg_id) < cfg_.vocab_size) return cfg_id;
        if (tokenizer_.valid()) {
            for (std::string_view nm : names) {
                const int32_t id = tokenizer_.token_to_id(nm);
                if (id >= 0 && static_cast<uint32_t>(id) < cfg_.vocab_size) return id;
            }
        }
        return -1;
    };

    const VisionConfig empty_vcfg{};
    const AudioConfig empty_acfg{};
    const VisionConfig& vcfg = vision_encoder_ ? vision_encoder_->config() : empty_vcfg;
    const AudioConfig& acfg = audio_encoder_ ? audio_encoder_->config() : empty_acfg;

    const int32_t img_tok = resolve_tok(vcfg.image_token_id, cfg_.vision.image_token_id,
                                        {"[IMG]", "<|image_pad|>", "<|image|>", "<image_soft_token>", "<|vision_pad|>"});
    const int32_t vid_tok = resolve_tok(-1, -1, {"<|video_pad|>", "<|video|>"});
    const int32_t brk_tok = resolve_tok(vcfg.image_break_token_id, cfg_.vision.image_break_token_id, {"[IMG_BREAK]"});
    const int32_t end_tok = resolve_tok(vcfg.image_end_token_id, cfg_.vision.image_end_token_id, {"[IMG_END]"});
    const int32_t vs_tok  = resolve_tok(vcfg.vision_start_token_id, cfg_.vision.vision_start_token_id,
                                        {"<|vision_start|>", "<|image>", "<start_of_image>"});
    const int32_t ve_tok  = resolve_tok(vcfg.vision_end_token_id, cfg_.vision.vision_end_token_id,
                                        {"<|vision_end|>", "<image|>", "<end_of_image>"});
    const int32_t boa_tok = resolve_tok(acfg.boa_token_id, cfg_.audio.boa_token_id,
                                        {"<|audio>", "<start_of_audio>", "<|audio_start|>"});
    const int32_t aud_tok = resolve_tok(acfg.audio_token_id, cfg_.audio.audio_token_id,
                                        {"<|audio|>", "<audio_soft_token>", "<|AUDIO|>"});
    const int32_t eoa_tok = resolve_tok(acfg.eoa_token_id, cfg_.audio.eoa_token_id,
                                        {"<audio|>", "<end_of_audio>", "<|audio_end|>"});

    MultimodalPrompt out;
    auto append_token_ids = [&](std::span<const int32_t> tids) -> Status {
        if (tids.empty()) return Status::ok();
        auto emb_or = lookup_embeddings(tids);
        if (!emb_or) return emb_or.status();
        out.embeddings.insert(out.embeddings.end(), emb_or->begin(), emb_or->end());
        out.tokens.insert(out.tokens.end(), tids.begin(), tids.end());
        return Status::ok();
    };
    auto append_single_tok = [&](int32_t tid) -> Status {
        if (tid < 0) return Status::ok();
        return append_token_ids(std::span<const int32_t>(&tid, 1));
    };
    auto append_text = [&](std::string_view sv, bool bos) -> Status {
        if (sv.empty() && !bos) return Status::ok();
        std::vector<int32_t> ids;
        if (tokenizer_.valid()) {
            ids = tokenizer_.encode(sv, bos);
        } else if (bos && cfg_.vocab_size > 0u) {
            ids.push_back(std::clamp<int32_t>(cfg_.bos_token_id, 0, static_cast<int32_t>(cfg_.vocab_size - 1u)));
        }
        return append_token_ids(ids);
    };
    auto splice_encoded_visual = [&](const EncodedImage& enc, bool is_video) -> Status {
        const int32_t fill_tok = is_video
            ? ((vid_tok >= 0) ? vid_tok : ((img_tok >= 0) ? img_tok : 0))
            : ((img_tok >= 0) ? img_tok : 0);
        uint32_t& counter = is_video ? out.video_tokens : out.vision_tokens;

        if (vcfg.family == ModelConfig::VisionFamily::Pixtral) {
            const uint32_t gh = (enc.grid_h > 0u) ? enc.grid_h : 1u;
            const uint32_t gw = (enc.grid_w > 0u) ? enc.grid_w : enc.num_tokens;
            for (uint32_t r = 0u; r < gh; ++r) {
                const std::size_t row_off = static_cast<std::size_t>(r) * gw * H;
                const std::size_t row_cnt = std::min<std::size_t>(gw, enc.num_tokens - std::min(enc.num_tokens, r * gw));
                out.embeddings.insert(out.embeddings.end(),
                                      enc.embeddings.begin() + row_off,
                                      enc.embeddings.begin() + row_off + row_cnt * H);
                out.tokens.insert(out.tokens.end(), row_cnt, fill_tok);
                counter += static_cast<uint32_t>(row_cnt);
                if (r + 1u < gh) {
                    Status st = append_single_tok(brk_tok);
                    if (!st) return st;
                } else {
                    Status st = append_single_tok(end_tok);
                    if (!st) return st;
                }
            }
        } else if (vcfg.family == ModelConfig::VisionFamily::Clip ||
                   vcfg.family == ModelConfig::VisionFamily::DeepSeek4V) {
            out.embeddings.insert(out.embeddings.end(), enc.embeddings.begin(), enc.embeddings.end());
            out.tokens.insert(out.tokens.end(), enc.num_tokens, fill_tok);
            counter += enc.num_tokens;
        } else {
            Status st = append_single_tok(vs_tok);
            if (!st) return st;
            out.embeddings.insert(out.embeddings.end(), enc.embeddings.begin(), enc.embeddings.end());
            out.tokens.insert(out.tokens.end(), enc.num_tokens, fill_tok);
            counter += enc.num_tokens;
            if (!(st = append_single_tok(ve_tok))) return st;
        }
        return Status::ok();
    };
    auto append_image = [&](const RgbImage& img) -> Status {
        auto enc_or = vision_encoder_->encode_image(img);
        if (!enc_or) return enc_or.status();
        return splice_encoded_visual(*enc_or, false);
    };
    auto append_video = [&](const std::vector<RgbImage>& frames) -> Status {
        if (frames.empty()) return Status::invalid_argument("Empty video frame sequence");
        if (vcfg.temporal_patch_size < 2u) {
            // Image-native encoders (Gemma4Unified, Pixtral, MuseGlimmer, Llama4, DeepSeek4V, InternVL, SigLIP, CLIP):
            // wrap each frame with its own vision delimiter so the LLM distinguishes individual frames.
            for (const auto& f : frames) {
                auto enc_or = vision_encoder_->encode_image(f);
                if (!enc_or) return enc_or.status();
                Status st = splice_encoded_visual(*enc_or, true);
                if (!st) return st;
            }
            return Status::ok();
        }
        auto enc_or = vision_encoder_->encode_video(frames);
        if (!enc_or) return enc_or.status();
        return splice_encoded_visual(*enc_or, true);
    };
    auto append_audio = [&](const AudioClip& clip) -> Status {
        auto enc_or = audio_encoder_->encode_audio(clip);
        if (!enc_or) return enc_or.status();
        const auto& enc = *enc_or;
        const int32_t fill_tok = (aud_tok >= 0) ? aud_tok : 0;
        Status st = append_single_tok(boa_tok);
        if (!st) return st;
        out.embeddings.insert(out.embeddings.end(), enc.embeddings.begin(), enc.embeddings.end());
        out.tokens.insert(out.tokens.end(), enc.num_tokens, fill_tok);
        out.audio_tokens += enc.num_tokens;
        return append_single_tok(eoa_tok);
    };

    // Scan prompt_text for "<image>", "<audio>", and "<video>" markers in order
    enum class MarkerKind { None, Image, Audio, Video };
    static constexpr std::string_view kImgM = "<image>";
    static constexpr std::string_view kAudM = "<audio>";
    static constexpr std::string_view kVidM = "<video>";

    struct Chunk { std::string_view text; MarkerKind after = MarkerKind::None; };
    std::vector<Chunk> chunks;
    std::size_t pos = 0;
    bool has_markers = false;
    while (pos <= prompt_text.size()) {
        const std::size_t hi = prompt_text.find(kImgM, pos);
        const std::size_t ha = prompt_text.find(kAudM, pos);
        const std::size_t hv = prompt_text.find(kVidM, pos);
        std::size_t best = std::string_view::npos;
        MarkerKind kind = MarkerKind::None;
        std::size_t mlen = 0;
        if (hi < best) { best = hi; kind = MarkerKind::Image; mlen = kImgM.size(); }
        if (ha < best) { best = ha; kind = MarkerKind::Audio; mlen = kAudM.size(); }
        if (hv < best) { best = hv; kind = MarkerKind::Video; mlen = kVidM.size(); }
        if (best == std::string_view::npos) {
            chunks.push_back({prompt_text.substr(pos), MarkerKind::None});
            break;
        }
        has_markers = true;
        chunks.push_back({prompt_text.substr(pos, best - pos), kind});
        pos = best + mlen;
    }

    if (!has_markers) {
        if (add_bos && cfg_.bos_token_id >= 0 && tokenizer_.valid()) {
            Status st = append_single_tok(cfg_.bos_token_id);
            if (!st) return st;
        }
        for (const auto& img : images) { Status st = append_image(img); if (!st) return st; }
        for (const auto& vid : videos) { Status st = append_video(vid); if (!st) return st; }
        for (const auto& aud : audios) { Status st = append_audio(aud); if (!st) return st; }
        Status st = append_text(prompt_text, false);
        if (!st) return st;
    } else {
        std::size_t img_i = 0, aud_i = 0, vid_i = 0;
        for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
            Status st = append_text(chunks[ci].text, (ci == 0u) && add_bos);
            if (!st) return st;
            if (chunks[ci].after == MarkerKind::Image && img_i < images.size()) {
                if (!(st = append_image(images[img_i++]))) return st;
            } else if (chunks[ci].after == MarkerKind::Audio && aud_i < audios.size()) {
                if (!(st = append_audio(audios[aud_i++]))) return st;
            } else if (chunks[ci].after == MarkerKind::Video && vid_i < videos.size()) {
                if (!(st = append_video(videos[vid_i++]))) return st;
            }
        }
        while (img_i < images.size()) { Status st = append_image(images[img_i++]); if (!st) return st; }
        while (vid_i < videos.size()) { Status st = append_video(videos[vid_i++]); if (!st) return st; }
        while (aud_i < audios.size()) { Status st = append_audio(audios[aud_i++]); if (!st) return st; }
    }

    out.total_tokens = static_cast<uint32_t>(out.tokens.size());
    if (out.total_tokens == 0u) {
        return Status::invalid_argument("prepare_multimodal_prompt() produced zero tokens");
    }
    return out;
}

StatusOr<std::vector<int32_t>> TransformerModel::forward_greedy_batch(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    auto trunk_or = forward_trunk(tokens, pos_offset);
    if (!trunk_or) return trunk_or.status();
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t all_in_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    const std::size_t all_h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Device& ldev = *plan_.lm_head_device;
    Stream& ls = ldev.default_stream();
    auto& lsc = scratch_for(ldev);

    Buffer* norm_in = h_buf.get();
    Status st = Status::ok();
    if (cur_dev != &ldev) {
        auto all_h_or = ensure_scratch(ldev, lsc.lm_h, all_in_bytes);
        if (!all_h_or) return all_h_or.status();
        st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, all_in_bytes);
        if (!st) return st;
        norm_in = all_h_or->get();
    }

    auto final_norm_or = ensure_scratch(ldev, lsc.lm_norm, all_h_bytes);
    if (!final_norm_or) return final_norm_or.status();
    if (cfg_.is_hc() && cfg_.hc_static) {
        if (!(st = run_static_hc_read(ldev, *norm_in, *hc_head_read_.buf, *output_norm_.buf, **final_norm_or, seq_q))) return st;
    } else if (cfg_.is_hc()) {
        if (!(st = run_hc_read(ldev, *norm_in, output_hc_, **final_norm_or, nullptr, seq_q))) return st;
    } else {
        if (!(st = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **final_norm_or,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) return st;
    }

    const std::size_t total_logits = static_cast<std::size_t>(seq_q) * cfg_.vocab_size;
    auto logits_buf_or = ensure_scratch(ldev, lsc.logits, total_logits * sizeof(float));
    if (!logits_buf_or) return logits_buf_or.status();
    if (!(st = ldev.op_gemm(ls, **final_norm_or, *lm_head_.buf, **logits_buf_or,
                            {.M = seq_q, .N = cfg_.vocab_size, .K = H, .trans_b = true, .alpha = lm_head_.tensor_scale * cfg_.output_multiplier, .b_dtype = lm_head_.dtype}))) return st;

    // Fast path: on-device batched argmax (returns 4 bytes/row instead of MBs of logits!).
    // Note: tanh softcapping is strictly monotonic, so argmax is invariant under softcapping.
    auto fast_ids = ldev.op_argmax_rows(ls, **logits_buf_or, seq_q, cfg_.vocab_size);
    if (fast_ids) return fast_ids;

    // Fallback for backends without op_argmax_rows (e.g. CPU -> already zero-copy host_ptr!).
    const float* lptr = static_cast<const float*>((*logits_buf_or)->host_ptr());
    std::vector<float> flat;
    if (!lptr) {
        flat.resize(total_logits);
        if (!(st = ldev.copy_from_device(flat.data(), **logits_buf_or, 0, total_logits * sizeof(float)))) return st;
        lptr = flat.data();
    } else {
        if (!(st = ldev.synchronize())) return st;
    }
    std::vector<int32_t> ids(seq_q, 0);
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* row = lptr + static_cast<std::size_t>(t) * cfg_.vocab_size;
        int32_t best_i = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < cfg_.vocab_size; ++v) {
            if (row[v] > best_v) { best_v = row[v]; best_i = static_cast<int32_t>(v); }
        }
        ids[t] = best_i;
    }
    return ids;
}

StatusOr<std::vector<std::vector<float>>> TransformerModel::forward_logits_batch(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    if (tp_full_active_) {
        return forward_logits_batch_tp2(tokens, pos_offset);
    }
    auto trunk_or = forward_trunk(tokens, pos_offset);
    if (!trunk_or) return trunk_or.status();
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t all_in_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    const std::size_t all_h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Device& ldev = *plan_.lm_head_device;
    Stream& ls = ldev.default_stream();
    auto& lsc = scratch_for(ldev);
    Status st = Status::ok();
    Buffer* norm_in = h_buf.get();
    if (cur_dev != &ldev) {
        auto all_h_or = ensure_scratch(ldev, lsc.lm_h, all_in_bytes);
        if (!all_h_or) return all_h_or.status();
        st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, all_in_bytes);
        if (!st) return st;
        norm_in = all_h_or->get();
    }

    auto final_norm_or = ensure_scratch(ldev, lsc.lm_norm, all_h_bytes);
    if (!final_norm_or) return final_norm_or.status();
    if (cfg_.is_hc() && cfg_.hc_static) {
        if (!(st = run_static_hc_read(ldev, *norm_in, *hc_head_read_.buf, *output_norm_.buf, **final_norm_or, seq_q))) return st;
    } else if (cfg_.is_hc()) {
        if (!(st = run_hc_read(ldev, *norm_in, output_hc_, **final_norm_or, nullptr, seq_q))) return st;
    } else {
        if (!(st = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **final_norm_or,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) return st;
    }

    const std::size_t total_logits = static_cast<std::size_t>(seq_q) * cfg_.vocab_size;
    auto logits_buf_or = ensure_scratch(ldev, lsc.logits, total_logits * sizeof(float));
    if (!logits_buf_or) return logits_buf_or.status();
    if (!(st = ldev.op_gemm(ls, **final_norm_or, *lm_head_.buf, **logits_buf_or,
                            {.M = seq_q, .N = cfg_.vocab_size, .K = H, .trans_b = true, .alpha = lm_head_.tensor_scale * cfg_.output_multiplier, .b_dtype = lm_head_.dtype}))) return st;

    std::vector<float> flat(total_logits);
    if (!(st = ldev.copy_from_device(flat.data(), **logits_buf_or, 0, total_logits * sizeof(float)))) {
        return st;
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        for (float& v : flat) v = cap * std::tanh(v / cap);
    }

    std::vector<std::vector<float>> out(seq_q, std::vector<float>(cfg_.vocab_size));
    for (uint32_t t = 0; t < seq_q; ++t) {
        std::memcpy(out[t].data(), flat.data() + static_cast<std::size_t>(t) * cfg_.vocab_size,
                    cfg_.vocab_size * sizeof(float));
    }
    return out;
}

StatusOr<std::vector<float>> TransformerModel::forward_prefill_cached(
    std::span<const int32_t> prompt_tokens, uint32_t* out_reused_tokens) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("forward_prefill_cached() requires >= 1 token");
    }

    // Compute longest common prefix with resident KV cache (leave >= 1 token to emit logits).
    uint32_t lcp = 0;
    const std::size_t max_lcp = std::min(cached_prefix_tokens_.size(), prompt_tokens.size() - 1);
    while (lcp < max_lcp && cached_prefix_tokens_[lcp] == prompt_tokens[lcp]) {
        ++lcp;
    }

    // Hybrid recurrent models (GDN/GDP/PLE) cannot rewind recurrent states to an arbitrary
    // midpoint without a saved checkpoint: reuse only on exact append-only match, else reset.
    if (has_recurrent_state() && lcp < cached_prefix_tokens_.size()) {
        lcp = 0;
        reset_recurrent_state();
    }

    kv_cache_.truncate(lcp);
    cached_prefix_tokens_.resize(lcp);

    if (lcp > 0) {
        ++stats_.prefix_cache_hits;
        stats_.prefix_cache_tokens_saved += lcp;
    }
    if (out_reused_tokens) *out_reused_tokens = lcp;

    auto suffix = prompt_tokens.subspan(lcp);
    auto logits_or = forward(suffix, lcp);
    if (!logits_or) return logits_or;

    cached_prefix_tokens_.insert(cached_prefix_tokens_.end(), suffix.begin(), suffix.end());
    return logits_or;
}

StatusOr<std::vector<float>> TransformerModel::forward_decode_step(int32_t token, uint32_t pos) {
    int32_t one[1] = {token};
    auto logits_or = forward(one, pos);
    if (!logits_or) return logits_or;
    if (cached_prefix_tokens_.size() == pos) {
        cached_prefix_tokens_.push_back(token);
    }
    return logits_or;
}

int32_t TransformerModel::resolve_task_id(std::string_view task) const noexcept {
    if (task.empty() || cfg_.lora_task_names.empty()) return -1;
    for (std::size_t i = 0; i < cfg_.lora_task_names.size(); ++i) {
        if (cfg_.lora_task_names[i] == task) return static_cast<int32_t>(i);
    }
    // Friendly aliases (e.g. "query" -> "retrieval.query", "passage" -> "retrieval.passage")
    if (task == "query") return resolve_task_id("retrieval.query");
    if (task == "passage" || task == "document") return resolve_task_id("retrieval.passage");
    return -1;
}

bool TransformerModel::can_batched_packed_rerank() const noexcept {
    if (const char* dis = std::getenv("SI_DISABLE_RERANK_BATCH"); dis && dis[0] == '1') {
        return false;
    }
    if (!plan_.embed_device || plan_.cross_device_cuts != 0u || tp_full_active_) return false;
    if (plan_.lm_head_device && plan_.lm_head_device != plan_.embed_device) return false;
    if (cfg_.num_layers == 0u || layers_.size() != cfg_.num_layers) return false;
    if (cfg_.is_moe() || cfg_.is_mla() || has_recurrent_state() ||
        cfg_.is_hc() || cfg_.is_mhc() || cfg_.is_inkling2() || cfg_.is_hy4_flash() ||
        cfg_.post_norm_only || cfg_.embed_norm || cfg_.residual_multiplier != 1.0f ||
        !cvecs_.empty() || active_lora_) {
        return false;
    }
    Device* dev = plan_.embed_device;
    for (const auto& lw : layers_) {
        if (lw.attn_dev != dev || lw.ffn_dev != dev) return false;
        if (!lw.tp_shards.empty() || lw.is_moe_layer || lw.is_gdn || !lw.has_ffn || !lw.has_own_kv) return false;
        if (lw.attn_has_output_gate || lw.attn_gate.buf || lw.attn_k_eq_v ||
            lw.post_attn_norm.buf || lw.post_ffn_norm.buf || lw.qk_norm_full ||
            lw.layer_scalar != 1.0f || lw.g4_ple_inp_gate.buf || lw.ple.active ||
            lw.dsa_idx.active || lw.msa_idx.active || !lw.attn_res_q.empty()) {
            return false;
        }
        if (!cfg_.post_layernorm && cfg_.arch != "modernbert" &&
            !lw.attn_norm.buf && lw.attn_norm_w.empty()) {
            return false;
        }
        if (!cfg_.post_layernorm && !lw.ffn_norm.buf && lw.ffn_norm_w.empty()) {
            return false;
        }
        if (!lw.wq.buf || !lw.wk.buf || !lw.wv.buf || !lw.wo.buf ||
            !lw.ffn_up.buf || !lw.ffn_down.buf) {
            return false;
        }
        if (!cfg_.non_gated_gelu_ffn && !lw.ffn_gate.buf) {
            return false;
        }
    }
    return true;
}

Status TransformerModel::ensure_yes_no_head_rows(int32_t yes_id, int32_t no_id) {
    if (cached_yes_no_ids_[0] == yes_id && cached_yes_no_ids_[1] == no_id &&
        cached_yes_no_w_[0].size() == cfg_.hidden_size &&
        cached_yes_no_w_[1].size() == cfg_.hidden_size) {
        return Status::ok();
    }
    if (!lm_head_.buf || !plan_.lm_head_device) {
        return Status::invalid_argument("lm_head buffer unavailable");
    }
    const uint32_t H = cfg_.hidden_size;
    const std::size_t row_bytes = dtype_nbytes(lm_head_.dtype, H);
    if (row_bytes == 0u ||
        lm_head_.buf->size_bytes() < static_cast<std::size_t>(cfg_.vocab_size) * row_bytes) {
        return Status::unimplemented("lm_head layout not row-addressable for 2-row scoring");
    }
    // Verify dequantize_row supports this dtype (standard dense & GGML/MXFP4/NVFP4 row formats)
    if (lm_head_.dtype == DType::NVFP4_SPLIT ||
        lm_head_.dtype == DType::FP8_E4M3) {
        return Status::unimplemented("lm_head dtype defers to full GEMM");
    }
    const int32_t ids[2] = {yes_id, no_id};
    std::vector<uint8_t> raw(row_bytes);
    for (int k = 0; k < 2; ++k) {
        if (ids[k] < 0 || static_cast<uint32_t>(ids[k]) >= cfg_.vocab_size) {
            return Status::invalid_argument("yes/no token ID out of vocab range");
        }
        const std::size_t off = static_cast<std::size_t>(ids[k]) * row_bytes;
        Status st = plan_.lm_head_device->copy_from_device(raw.data(), *lm_head_.buf, off, row_bytes);
        if (!st) return st;
        cached_yes_no_w_[k].resize(H);
        dequantize_row(lm_head_.dtype, raw.data(), cached_yes_no_w_[k].data(), H);
        if (lm_head_.tensor_scale != 1.0f) {
            for (float& v : cached_yes_no_w_[k]) v *= lm_head_.tensor_scale;
        }
    }
    cached_yes_no_ids_[0] = yes_id;
    cached_yes_no_ids_[1] = no_id;
    return Status::ok();
}

bool TransformerModel::score_yes_no_cached(const float* normed_h, int32_t yes_id, int32_t no_id,
                                           float& out_yes, float& out_no) const noexcept {
    const uint32_t H = cfg_.hidden_size;
    if (cached_yes_no_ids_[0] != yes_id || cached_yes_no_ids_[1] != no_id ||
        cached_yes_no_w_[0].size() != H || cached_yes_no_w_[1].size() != H) {
        return false;
    }
    double sy = 0.0, sn = 0.0;
    const float* wy = cached_yes_no_w_[0].data();
    const float* wn = cached_yes_no_w_[1].data();
    for (uint32_t d = 0u; d < H; ++d) {
        const double hv = static_cast<double>(normed_h[d]);
        sy += hv * static_cast<double>(wy[d]);
        sn += hv * static_cast<double>(wn[d]);
    }
    float fy = static_cast<float>(sy);
    float fn = static_cast<float>(sn);
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        fy = cap * std::tanh(fy / cap);
        fn = cap * std::tanh(fn / cap);
    }
    out_yes = fy;
    out_no = fn;
    return true;
}

StatusOr<std::vector<float>> TransformerModel::forward_batched_packed(
    std::span<const int32_t> prefix_ids,
    const std::vector<std::vector<int32_t>>& seqs,
    const std::vector<std::vector<int32_t>>* token_type_seqs,
    PackedReadout readout) {
    if (seqs.empty()) return std::vector<float>{};
    if (!can_batched_packed_rerank()) {
        return Status::unimplemented("Model architecture does not support packed batched forward");
    }

    Device& dev = *plan_.embed_device;
    Stream& s = dev.default_stream();
    DeviceScratch& sc = scratch_for(dev);

    const uint32_t H = cfg_.hidden_size;
    const uint32_t P = static_cast<uint32_t>(prefix_ids.size());
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t n_kv_heads = cfg_.num_kv_heads;
    uint32_t max_hd = cfg_.head_dim;
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) max_hd = std::max(max_hd, cfg_.layer_hd(l));
    const uint32_t max_q_dim = n_heads * max_hd;
    const uint32_t max_kv_dim = n_kv_heads * max_hd;
    uint32_t max_ff = cfg_.intermediate_size;
    for (const auto& lw : layers_) {
        if (lw.layer_ffn_dim > max_ff) max_ff = lw.layer_ffn_dim;
    }

    // Bound packed chunk token count by SI_RERANK_BATCH_TOKENS (default 6144) and available VRAM
    // (including already-allocated persistent scratch buffers so budget never self-shrinks across calls).
    uint32_t max_packed_tokens = 6144u;
    if (const char* env_bt = std::getenv("SI_RERANK_BATCH_TOKENS"); env_bt && *env_bt) {
        const unsigned long v = std::strtoul(env_bt, nullptr, 10);
        if (v > 0ul) max_packed_tokens = static_cast<uint32_t>(v);
    }
    if (dev.info().kind != DeviceKind::Cpu) {
        std::size_t existing_sc = 0u;
        auto add_sz = [&](const BufferPtr& bp) { if (bp) existing_sc += bp->size_bytes(); };
        add_sz(sc.h_a); add_sz(sc.norm); add_sz(sc.proj_out);
        add_sz(sc.q); add_sz(sc.k); add_sz(sc.v); add_sz(sc.attn_out);
        add_sz(sc.gate); add_sz(sc.up);
        const std::size_t avail_b = dev.query_free_mem_bytes() + existing_sc;
        const std::size_t bytes_per_tok =
            (static_cast<std::size_t>(3u) * H + 2u * max_q_dim + 2u * max_kv_dim + 2u * max_ff) * sizeof(float);
        const std::size_t budget = (avail_b > (512ull << 20)) ? ((avail_b - (512ull << 20)) * 3u / 4u) : (256ull << 20);
        if (bytes_per_tok > 0u) {
            const uint32_t vram_cap = static_cast<uint32_t>(std::max<std::size_t>(256u, budget / bytes_per_tok));
            max_packed_tokens = std::min(max_packed_tokens, vram_cap);
        }
    }

    uint64_t sum_tail_tokens = 0u;
    uint32_t global_max_tail = 0u;
    for (const auto& t : seqs) {
        if (t.empty()) return Status::invalid_argument("forward_batched_packed() received empty sequence");
        sum_tail_tokens += t.size();
        global_max_tail = std::max<uint32_t>(global_max_tail, static_cast<uint32_t>(t.size()));
    }
    // Multi-chunk prefix caching in KV cache (only for causal/RMSNorm prefix-shared rerankers)
    const bool use_kv_prefix_multi =
        (P > 0u && seqs.size() > 1u && (P + sum_tail_tokens > max_packed_tokens) &&
         kv_cache_.max_seq_len() >= P + global_max_tail && !cfg_.use_layernorm &&
         !cfg_.post_layernorm && pos_embd_host_.empty() && token_type_embd_host_.empty());
    if (use_kv_prefix_multi) {
        kv_cache_.reset();
        cached_prefix_tokens_.clear();
        auto pt_or = forward_trunk(prefix_ids, 0u);
        if (!pt_or) { kv_cache_.reset(); return pt_or.status(); }
    }

    const std::size_t total_out_rows = (readout == PackedReadout::All)
        ? static_cast<std::size_t>(sum_tail_tokens)
        : seqs.size();
    std::vector<float> all_out(total_out_rows * H, 0.0f);
    std::size_t all_tok_cursor = 0u;

    const bool is_causal = cfg_.is_causal_attn();
    const float ln_eps = cfg_.effective_layer_norm_eps();

    std::size_t doc_start = 0u;
    while (doc_start < seqs.size()) {
        const uint32_t inline_P = use_kv_prefix_multi ? 0u : P;
        std::size_t doc_end = doc_start;
        uint32_t chunk_tokens = inline_P;
        uint32_t max_tail_len = 0u;
        while (doc_end < seqs.size()) {
            const uint32_t tl = static_cast<uint32_t>(seqs[doc_end].size());
            if (doc_end > doc_start && chunk_tokens + tl > max_packed_tokens) break;
            chunk_tokens += tl;
            if (tl > max_tail_len) max_tail_len = tl;
            ++doc_end;
        }
        const std::size_t B = doc_end - doc_start;
        const uint32_t total_M = chunk_tokens;

        std::vector<int32_t> packed_ids;
        packed_ids.reserve(total_M);
        if (inline_P > 0u) packed_ids.insert(packed_ids.end(), prefix_ids.begin(), prefix_ids.end());
        std::vector<uint32_t> tail_offs(B);
        std::vector<uint32_t> tail_lens(B);
        for (std::size_t j = 0u; j < B; ++j) {
            tail_offs[j] = static_cast<uint32_t>(packed_ids.size());
            tail_lens[j] = static_cast<uint32_t>(seqs[doc_start + j].size());
            packed_ids.insert(packed_ids.end(), seqs[doc_start + j].begin(), seqs[doc_start + j].end());
        }

        const std::size_t h_bytes    = static_cast<std::size_t>(total_M) * H * sizeof(float);
        const std::size_t q_bytes    = static_cast<std::size_t>(total_M) * max_q_dim * sizeof(float);
        const std::size_t kv_bytes   = static_cast<std::size_t>(total_M) * max_kv_dim * sizeof(float);
        const std::size_t ff_bytes   = static_cast<std::size_t>(total_M) * max_ff * sizeof(float);
        const uint32_t max_seg_q     = std::max(P, max_tail_len);
        const uint32_t max_seg_kv    = P + max_tail_len;
        const std::size_t sq_bytes   = static_cast<std::size_t>(max_seg_q) * max_q_dim * sizeof(float);
        const std::size_t skt_bytes  = static_cast<std::size_t>(max_tail_len) * max_kv_dim * sizeof(float);
        const std::size_t skv_bytes  = static_cast<std::size_t>(max_seg_kv) * max_kv_dim * sizeof(float);
        const std::size_t lm_bytes   = B * H * sizeof(float);

        auto h_or        = ensure_scratch(dev, sc.h_a, h_bytes);
        auto norm_or     = ensure_scratch(dev, sc.norm, h_bytes);
        auto proj_or     = ensure_scratch(dev, sc.proj_out, h_bytes);
        auto q_or        = ensure_scratch(dev, sc.q, q_bytes);
        auto k_or        = ensure_scratch(dev, sc.k, kv_bytes);
        auto v_or        = ensure_scratch(dev, sc.v, kv_bytes);
        auto ao_or       = ensure_scratch(dev, sc.attn_out, q_bytes);
        auto gate_or     = ensure_scratch(dev, sc.gate, ff_bytes);
        auto up_or       = ensure_scratch(dev, sc.up, ff_bytes);
        auto seg_q_or    = ensure_scratch(dev, sc.rr_seg_q, sq_bytes);
        auto seg_kt_or   = ensure_scratch(dev, sc.rr_seg_k_tail, skt_bytes);
        auto seg_k_or    = ensure_scratch(dev, sc.rr_seg_k, skv_bytes);
        auto seg_v_or    = ensure_scratch(dev, sc.rr_seg_v, skv_bytes);
        auto seg_o_or    = ensure_scratch(dev, sc.rr_seg_o, sq_bytes);
        auto lm_h_or     = ensure_scratch(dev, sc.lm_h, lm_bytes);
        auto lm_norm_or  = ensure_scratch(dev, sc.lm_norm, lm_bytes);
        if (!h_or || !norm_or || !proj_or || !q_or || !k_or || !v_or || !ao_or ||
            !gate_or || !up_or || !seg_q_or || !seg_kt_or || !seg_k_or || !seg_v_or ||
            !seg_o_or || !lm_h_or || !lm_norm_or) {
            return Status::out_of_memory("Batched packed trunk scratch allocation failed");
        }

        // 1. Embedding lookup for all packed tokens in one call
        Status st = Status::ok();
        if (host_tok_embd_.valid()) {
            std::vector<float> emb_host(static_cast<std::size_t>(total_M) * H, 0.0f);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
            for (uint32_t t = 0u; t < total_M; ++t) {
                const int32_t tid = packed_ids[t];
                float* dst = emb_host.data() + static_cast<std::size_t>(t) * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    if (escale != 1.0f) {
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                    }
                }
            }
            if (!(st = dev.copy_to_device(**h_or, 0u, emb_host.data(), h_bytes))) return st;
        } else {
            auto ids_or = ensure_scratch(dev, sc.ids, static_cast<std::size_t>(total_M) * sizeof(int32_t));
            if (!ids_or) return ids_or.status();
            if (!(st = dev.copy_to_device(**ids_or, 0u, packed_ids.data(),
                                          static_cast<std::size_t>(total_M) * sizeof(int32_t)))) return st;
            if (!(st = dev.op_embedding(s, *token_embd_.buf, **ids_or, **h_or,
                                        EmbeddingParams{
                                            .tokens = total_M,
                                            .hidden_dim = H,
                                            .vocab_size = cfg_.vocab_size,
                                            .weight_dtype = token_embd_.dtype,
                                            .scale = token_embd_.tensor_scale * cfg_.embedding_scale,
                                        }))) return st;
        }

        // 1b. Optional encoder embeddings (learned position_embd + token_type_embd + embeddings.LayerNorm)
        if (!pos_embd_host_.empty() || !token_type_embd_host_.empty() || !embed_ln_w_.empty()) {
            std::vector<float> eh(static_cast<std::size_t>(total_M) * H);
            if (dev.info().kind == DeviceKind::Cpu && (*h_or)->host_ptr()) {
                std::memcpy(eh.data(), (*h_or)->host_ptr(), h_bytes);
            } else {
                if (!(st = dev.copy_from_device(eh.data(), **h_or, 0u, h_bytes))) return st;
            }
            auto apply_pos_tt = [&](uint32_t base_off, uint32_t len, uint32_t pos0,
                                    const std::vector<int32_t>* tt_vec) {
                if (!pos_embd_host_.empty() && pos_embd_rows_ > 0u) {
                    for (uint32_t t = 0u; t < len; ++t) {
                        const uint32_t pid = std::min<uint32_t>(pos0 + t + cfg_.pos_emb_offset, pos_embd_rows_ - 1u);
                        const float* prow = pos_embd_host_.data() + static_cast<std::size_t>(pid) * H;
                        float* dst = eh.data() + static_cast<std::size_t>(base_off + t) * H;
                        for (uint32_t d = 0u; d < H; ++d) dst[d] += prow[d];
                    }
                }
                if (!token_type_embd_host_.empty() && token_type_embd_rows_ > 0u) {
                    for (uint32_t t = 0u; t < len; ++t) {
                        const uint32_t tid = (tt_vec && t < tt_vec->size() && (*tt_vec)[t] >= 0)
                            ? std::min<uint32_t>(static_cast<uint32_t>((*tt_vec)[t]), token_type_embd_rows_ - 1u)
                            : 0u;
                        const float* trow = token_type_embd_host_.data() + static_cast<std::size_t>(tid) * H;
                        float* dst = eh.data() + static_cast<std::size_t>(base_off + t) * H;
                        for (uint32_t d = 0u; d < H; ++d) dst[d] += trow[d];
                    }
                }
            };
            if (inline_P > 0u) apply_pos_tt(0u, inline_P, 0u, nullptr);
            for (std::size_t j = 0u; j < B; ++j) {
                const std::vector<int32_t>* tt = (token_type_seqs && (doc_start + j) < token_type_seqs->size())
                    ? &(*token_type_seqs)[doc_start + j] : nullptr;
                apply_pos_tt(tail_offs[j], tail_lens[j], P, tt);
            }
            if (!embed_ln_w_.empty()) {
                arch_layernorm_f32_rows(eh.data(), embed_ln_w_.data(),
                                        embed_ln_b_.empty() ? nullptr : embed_ln_b_.data(),
                                        eh.data(), total_M, H, ln_eps);
            }
            if (dev.info().kind == DeviceKind::Cpu && (*h_or)->host_ptr()) {
                std::memcpy((*h_or)->host_ptr(), eh.data(), h_bytes);
            } else {
                if (!(st = dev.copy_to_device(**h_or, 0u, eh.data(), h_bytes))) return st;
            }
        }

        // 2. Single-sweep transformer trunk: every linear GEMM runs ONCE across all packed tokens!
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[l];
            const uint32_t hd = (lw.layer_head_dim > 0u) ? lw.layer_head_dim : cfg_.head_dim;
            const uint32_t Q_dim = n_heads * hd;
            const uint32_t KV_dim = n_kv_heads * hd;
            const uint32_t FF = (lw.layer_ffn_dim > 0u) ? lw.layer_ffn_dim : cfg_.intermediate_size;
            const float l_theta = cfg_.layer_theta(l);
            const uint32_t l_rdim = cfg_.layer_rdim(l);
            const bool l_rprop = cfg_.layer_is_rope_proportional(l);
            const bool l_nope = (l_theta <= 0.0f);
            const uint32_t l_sw = cfg_.layer_window(l);
            const float l_scale = (cfg_.attn_scale > 0.0f) ? cfg_.attn_scale : 0.0f;

            // Attention pre-norm (Pre-LN RMSNorm / Pre-LN LayerNorm / identity for Post-LN & ModernBERT layer 0)
            Buffer* attn_in = h_or->get();
            if (!cfg_.post_layernorm) {
                if (cfg_.use_layernorm && !lw.attn_norm_w.empty()) {
                    if (!(st = run_layernorm_buf(dev, **h_or, lw.attn_norm_w, lw.attn_norm_b,
                                                 **norm_or, total_M, H, ln_eps))) return st;
                    attn_in = norm_or->get();
                } else if (lw.attn_norm.buf) {
                    if (!(st = dev.op_rmsnorm(s, **h_or, *lw.attn_norm.buf, **norm_or,
                                              {.rows = total_M, .cols = H, .eps = cfg_.rms_norm_eps,
                                               .add_one = cfg_.rms_norm_add_one}))) return st;
                    attn_in = norm_or->get();
                }
            }

            if (!(st = run_linear(dev, nullptr, 0u, *attn_in, lw.wq, **q_or, total_M, Q_dim, H, false))) return st;
            if (!(st = run_linear(dev, nullptr, 0u, *attn_in, lw.wk, **k_or, total_M, KV_dim, H, true))) return st;
            if (!(st = run_linear(dev, nullptr, 0u, *attn_in, lw.wv, **v_or, total_M, KV_dim, H, true))) return st;
            if (lw.bq.buf && !(st = dev.op_bias_add(s, *lw.bq.buf, **q_or, {.rows = total_M, .cols = Q_dim}))) return st;
            if (lw.bk.buf && !(st = dev.op_bias_add(s, *lw.bk.buf, **k_or, {.rows = total_M, .cols = KV_dim}))) return st;
            if (lw.bv.buf && !(st = dev.op_bias_add(s, *lw.bv.buf, **v_or, {.rows = total_M, .cols = KV_dim}))) return st;

            const std::size_t q_row_b  = static_cast<std::size_t>(Q_dim) * sizeof(float);
            const std::size_t kv_row_b = static_cast<std::size_t>(KV_dim) * sizeof(float);

            auto run_seg_attn = [&](const Buffer& qb, const Buffer& kb, const Buffer& vb, Buffer& ob,
                                    uint32_t sq, uint32_t skv, uint32_t poff, KVDType kdt) -> Status {
                if (!is_causal && l_sw > 0u && skv > l_sw && kdt == KVDType::F32) {
                    // ModernBERT symmetric bidirectional local sliding-window attention (|tq - tk| <= l_sw / 2)
                    const uint32_t half_w = l_sw / 2u;
                    const float eff_s = (l_scale > 0.0f) ? l_scale : (1.0f / std::sqrt(static_cast<float>(hd)));
                    const uint32_t gqa_rep = std::max<uint32_t>(1u, n_heads / std::max<uint32_t>(1u, n_kv_heads));
                    std::vector<float> qh(static_cast<std::size_t>(sq) * Q_dim);
                    std::vector<float> kh(static_cast<std::size_t>(skv) * KV_dim);
                    std::vector<float> vh(static_cast<std::size_t>(skv) * KV_dim);
                    std::vector<float> oh(static_cast<std::size_t>(sq) * Q_dim, 0.0f);
                    Status r = dev.copy_from_device(qh.data(), qb, 0u, qh.size() * sizeof(float));
                    if (!r) return r;
                    if (!(r = dev.copy_from_device(kh.data(), kb, 0u, kh.size() * sizeof(float)))) return r;
                    if (!(r = dev.copy_from_device(vh.data(), vb, 0u, vh.size() * sizeof(float)))) return r;
                    std::vector<float> sc_row(skv);
                    for (uint32_t tq = 0u; tq < sq; ++tq) {
                        const uint32_t qp = poff + tq;
                        const uint32_t lo = (qp > half_w) ? (qp - half_w) : 0u;
                        const uint32_t hi = std::min<uint32_t>(skv, qp + half_w + 1u);
                        for (uint32_t h = 0u; h < n_heads; ++h) {
                            const uint32_t kvh = h / gqa_rep;
                            const float* qv = qh.data() + (static_cast<std::size_t>(tq) * n_heads + h) * hd;
                            float mx = -3.402823466e+38f;
                            for (uint32_t tk = lo; tk < hi; ++tk) {
                                const float* kv = kh.data() + (static_cast<std::size_t>(tk) * n_kv_heads + kvh) * hd;
                                float dp = 0.0f;
                                for (uint32_t d = 0u; d < hd; ++d) dp += qv[d] * kv[d];
                                dp *= eff_s;
                                sc_row[tk] = dp;
                                if (dp > mx) mx = dp;
                            }
                            float es = 0.0f;
                            for (uint32_t tk = lo; tk < hi; ++tk) { sc_row[tk] = std::exp(sc_row[tk] - mx); es += sc_row[tk]; }
                            const float inv_e = 1.0f / std::max(es, 1e-12f);
                            float* ov = oh.data() + (static_cast<std::size_t>(tq) * n_heads + h) * hd;
                            for (uint32_t tk = lo; tk < hi; ++tk) {
                                const float pr = sc_row[tk] * inv_e;
                                const float* vv = vh.data() + (static_cast<std::size_t>(tk) * n_kv_heads + kvh) * hd;
                                for (uint32_t d = 0u; d < hd; ++d) ov[d] += pr * vv[d];
                            }
                        }
                    }
                    return dev.copy_to_device(ob, 0u, oh.data(), oh.size() * sizeof(float));
                }
                return dev.op_attention(s, qb, kb, vb, ob,
                                        {.seq_q = sq, .seq_kv = skv, .n_heads = n_heads, .n_kv_heads = n_kv_heads,
                                         .head_dim = hd, .pos_offset = poff, .scale = l_scale,
                                         .causal = is_causal, .sliding_window = is_causal ? l_sw : 0u,
                                         .logit_softcap = cfg_.attn_logit_softcapping,
                                         .kv_dtype = kdt});
            };

            // 2a. Inline shared prefix segment [0..P)
            if (inline_P > 0u) {
                if (!(st = dev.copy_buffer(s, **q_or, 0u, **seg_q_or, 0u, inline_P * q_row_b))) return st;
                if (!(st = dev.copy_buffer(s, **k_or, 0u, **seg_k_or, 0u, inline_P * kv_row_b))) return st;
                if (!(st = dev.copy_buffer(s, **v_or, 0u, **seg_v_or, 0u, inline_P * kv_row_b))) return st;
                if (!l_nope || lw.q_norm.buf || lw.k_norm.buf) {
                    if (!(st = dev.op_qk_norm_rope(s, **seg_q_or, **seg_k_or, lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                                                   {.tokens = inline_P, .n_q_heads = n_heads, .n_kv_heads = n_kv_heads,
                                                    .head_dim = hd, .pos_offset = 0u, .theta = l_theta,
                                                    .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                    .add_one = cfg_.qk_norm_add_one, .rope_dim = l_rdim,
                                                    .skip_rope = l_nope, .rope_proportional = l_rprop}))) return st;
                }
                if (!(st = run_seg_attn(**seg_q_or, **seg_k_or, **seg_v_or, **seg_o_or, inline_P, inline_P, 0u, KVDType::F32))) return st;
                if (!(st = dev.copy_buffer(s, **seg_o_or, 0u, **ao_or, 0u, inline_P * q_row_b))) return st;
            }

            // 2b. Per-sequence segments: isolated attention over [prefix (0..P) | seq_j (P..P+L_j)]
            for (std::size_t j = 0u; j < B; ++j) {
                const uint32_t off_t = tail_offs[j];
                const uint32_t len_t = tail_lens[j];
                if (!(st = dev.copy_buffer(s, **q_or, off_t * q_row_b, **seg_q_or, 0u, len_t * q_row_b))) return st;
                if (!(st = dev.copy_buffer(s, **k_or, off_t * kv_row_b, **seg_kt_or, 0u, len_t * kv_row_b))) return st;
                if (!l_nope || lw.q_norm.buf || lw.k_norm.buf) {
                    if (!(st = dev.op_qk_norm_rope(s, **seg_q_or, **seg_kt_or, lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                                                   {.tokens = len_t, .n_q_heads = n_heads, .n_kv_heads = n_kv_heads,
                                                    .head_dim = hd, .pos_offset = P, .theta = l_theta,
                                                    .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                    .add_one = cfg_.qk_norm_add_one, .rope_dim = l_rdim,
                                                    .skip_rope = l_nope, .rope_proportional = l_rprop}))) return st;
                }
                if (use_kv_prefix_multi) {
                    if (!(st = dev.copy_buffer(s, **v_or, off_t * kv_row_b, **seg_v_or, 0u, len_t * kv_row_b))) return st;
                    if (!(st = kv_cache_.append(l, P, len_t, **seg_kt_or, **seg_v_or))) return st;
                    if (!(st = run_seg_attn(**seg_q_or, kv_cache_.k_buffer(l), kv_cache_.v_buffer(l), **seg_o_or,
                                            len_t, P + len_t, P, kv_cache_.kv_dtype()))) return st;
                } else {
                    if (!(st = dev.copy_buffer(s, **seg_kt_or, 0u, **seg_k_or, P * kv_row_b, len_t * kv_row_b))) return st;
                    if (!(st = dev.copy_buffer(s, **v_or, off_t * kv_row_b, **seg_v_or, P * kv_row_b, len_t * kv_row_b))) return st;
                    if (!(st = run_seg_attn(**seg_q_or, **seg_k_or, **seg_v_or, **seg_o_or,
                                            len_t, P + len_t, P, KVDType::F32))) return st;
                }
                if (!(st = dev.copy_buffer(s, **seg_o_or, 0u, **ao_or, off_t * q_row_b, len_t * q_row_b))) return st;
            }

            // O-proj + residual add (+ optional Post-LN) across ALL total_M tokens
            if (!(st = run_linear(dev, nullptr, 0u, **ao_or, lw.wo, **proj_or, total_M, H, Q_dim))) return st;
            if (lw.bo.buf && !(st = dev.op_bias_add(s, *lw.bo.buf, **proj_or, {.rows = total_M, .cols = H}))) return st;
            if (!(st = dev.op_add(s, **h_or, **proj_or, **h_or, {.count = total_M * H}))) return st;
            if (cfg_.post_layernorm && !lw.post_attn_norm_w.empty()) {
                if (!(st = run_layernorm_buf(dev, **h_or, lw.post_attn_norm_w, lw.post_attn_norm_b,
                                             **h_or, total_M, H, ln_eps))) return st;
            }

            // FFN norm + batched FFN (SwiGLU/GeGLU OR non-gated GELU) + residual (+ optional Post-LN)
            Buffer* ffn_in = h_or->get();
            if (!cfg_.post_layernorm) {
                if (cfg_.use_layernorm && !lw.ffn_norm_w.empty()) {
                    if (!(st = run_layernorm_buf(dev, **h_or, lw.ffn_norm_w, lw.ffn_norm_b,
                                                 **norm_or, total_M, H, ln_eps))) return st;
                    ffn_in = norm_or->get();
                } else if (lw.ffn_norm.buf) {
                    if (!(st = dev.op_rmsnorm(s, **h_or, *lw.ffn_norm.buf, **norm_or,
                                              {.rows = total_M, .cols = H, .eps = cfg_.rms_norm_eps,
                                               .add_one = cfg_.rms_norm_add_one}))) return st;
                    ffn_in = norm_or->get();
                }
            }
            if (lw.ffn_gate.buf) {
                if (!(st = run_linear(dev, nullptr, 0u, *ffn_in, lw.ffn_gate, **gate_or, total_M, FF, H, false))) return st;
                if (lw.b_ffn_gate.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_gate.buf, **gate_or, {.rows = total_M, .cols = FF}))) return st;
                if (!(st = run_linear(dev, nullptr, 0u, *ffn_in, lw.ffn_up, **up_or, total_M, FF, H, true))) return st;
                if (lw.b_ffn_up.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_up.buf, **up_or, {.rows = total_M, .cols = FF}))) return st;
                if (!(st = run_gated_act(dev, s, **gate_or, **up_or, **gate_or, static_cast<std::size_t>(total_M) * FF))) return st;
                if (!(st = run_linear(dev, nullptr, 0u, **gate_or, lw.ffn_down, **proj_or, total_M, H, FF))) return st;
            } else {
                // Non-gated 2-linear GELU FFN (BERT / RoBERTa / XLM-R / Jina-v3 / BGE)
                if (!(st = run_linear(dev, nullptr, 0u, *ffn_in, lw.ffn_up, **up_or, total_M, FF, H, false))) return st;
                if (lw.b_ffn_up.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_up.buf, **up_or, {.rows = total_M, .cols = FF}))) return st;
                const std::size_t n_ff = static_cast<std::size_t>(total_M) * FF;
                if (dev.info().kind == DeviceKind::Cpu && (*up_or)->host_ptr()) {
                    arch_gelu_f32_inplace(static_cast<float*>((*up_or)->host_ptr()), n_ff, cfg_.ffn_gelu_exact);
                } else {
                    std::vector<float> uh(n_ff);
                    if (!(st = dev.copy_from_device(uh.data(), **up_or, 0u, n_ff * sizeof(float)))) return st;
                    arch_gelu_f32_inplace(uh.data(), n_ff, cfg_.ffn_gelu_exact);
                    if (!(st = dev.copy_to_device(**up_or, 0u, uh.data(), n_ff * sizeof(float)))) return st;
                }
                if (!(st = run_linear(dev, nullptr, 0u, **up_or, lw.ffn_down, **proj_or, total_M, H, FF))) return st;
            }
            if (lw.b_ffn_down.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_down.buf, **proj_or, {.rows = total_M, .cols = H}))) return st;
            if (!(st = dev.op_add(s, **h_or, **proj_or, **h_or, {.count = total_M * H}))) return st;
            if (cfg_.post_layernorm && !lw.post_ffn_norm_w.empty()) {
                if (!(st = run_layernorm_buf(dev, **h_or, lw.post_ffn_norm_w, lw.post_ffn_norm_b,
                                             **h_or, total_M, H, ln_eps))) return st;
            }
        }

        // 3. Final output norm + readout (Last / Cls / Mean / All)
        const std::size_t h_row_b = static_cast<std::size_t>(H) * sizeof(float);
        if (readout == PackedReadout::Last || readout == PackedReadout::Cls) {
            for (std::size_t j = 0u; j < B; ++j) {
                const uint32_t pick_row = (readout == PackedReadout::Cls)
                    ? tail_offs[j]
                    : (tail_offs[j] + tail_lens[j] - 1u);
                if (!(st = dev.copy_buffer(s, **h_or, pick_row * h_row_b, **lm_h_or, j * h_row_b, h_row_b))) return st;
            }
            Buffer* out_buf = lm_h_or->get();
            if (cfg_.use_layernorm && !output_norm_w_.empty()) {
                if (!(st = run_layernorm_buf(dev, **lm_h_or, output_norm_w_, output_norm_b_,
                                             **lm_norm_or, static_cast<uint32_t>(B), H, ln_eps))) return st;
                out_buf = lm_norm_or->get();
            } else if (output_norm_.buf) {
                if (!(st = dev.op_rmsnorm(s, **lm_h_or, *output_norm_.buf, **lm_norm_or,
                                          {.rows = static_cast<uint32_t>(B), .cols = H, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.final_norm_add_one}))) return st;
                out_buf = lm_norm_or->get();
            }
            if (!(st = dev.copy_from_device(all_out.data() + doc_start * H, *out_buf, 0u, lm_bytes))) return st;
        } else {
            // Mean or All: apply final output norm across all packed rows once, copy to host, then pool/slice
            Buffer* src_buf = h_or->get();
            if (cfg_.use_layernorm && !output_norm_w_.empty()) {
                if (!(st = run_layernorm_buf(dev, **h_or, output_norm_w_, output_norm_b_,
                                             **norm_or, total_M, H, ln_eps))) return st;
                src_buf = norm_or->get();
            } else if (output_norm_.buf) {
                if (!(st = dev.op_rmsnorm(s, **h_or, *output_norm_.buf, **norm_or,
                                          {.rows = total_M, .cols = H, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.final_norm_add_one}))) return st;
                src_buf = norm_or->get();
            }
            std::vector<float> host_chunk(static_cast<std::size_t>(total_M) * H);
            if (!(st = dev.copy_from_device(host_chunk.data(), *src_buf, 0u, h_bytes))) return st;
            if (readout == PackedReadout::Mean) {
                for (std::size_t j = 0u; j < B; ++j) {
                    const uint32_t off_t = tail_offs[j];
                    const uint32_t len_t = tail_lens[j];
                    const float inv = 1.0f / static_cast<float>(len_t);
                    float* dst = all_out.data() + (doc_start + j) * H;
                    for (uint32_t t = 0u; t < len_t; ++t) {
                        const float* row = host_chunk.data() + static_cast<std::size_t>(off_t + t) * H;
                        for (uint32_t d = 0u; d < H; ++d) dst[d] += row[d] * inv;
                    }
                }
            } else {
                for (std::size_t j = 0u; j < B; ++j) {
                    const uint32_t off_t = tail_offs[j];
                    const uint32_t len_t = tail_lens[j];
                    std::memcpy(all_out.data() + all_tok_cursor * H,
                                host_chunk.data() + static_cast<std::size_t>(off_t) * H,
                                static_cast<std::size_t>(len_t) * H * sizeof(float));
                    all_tok_cursor += len_t;
                }
            }
        }
        doc_start = doc_end;
    }

    if (use_kv_prefix_multi) kv_cache_.reset();
    return all_out;
}

StatusOr<std::vector<float>> TransformerModel::forward_batched_prefix_tails(
    std::span<const int32_t> prefix_ids,
    const std::vector<std::vector<int32_t>>& tails) {
    return forward_batched_packed(prefix_ids, tails, nullptr, PackedReadout::Last);
}

StatusOr<std::vector<float>> TransformerModel::forward_trunk_final_norm_host(std::span<const int32_t> tokens) {
    if (tokens.empty()) {
        return Status::invalid_argument("forward_trunk_final_norm_host() called with empty token span");
    }
    kv_cache_.reset();
    cached_prefix_tokens_.clear();

    auto trunk_or = forward_trunk(tokens, 0);
    if (!trunk_or) {
        kv_cache_.reset();
        return trunk_or.status();
    }
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t all_in_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    const std::size_t all_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Device& ldev = *plan_.lm_head_device;
    BufferPtr xfer_h;
    Buffer* src_h = h_buf.get();
    Status st = Status::ok();
    if (cur_dev != &ldev) {
        auto all_h_or = ldev.allocate(all_in_bytes);
        if (!all_h_or) { kv_cache_.reset(); return all_h_or.status(); }
        st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, all_in_bytes);
        if (!st) { kv_cache_.reset(); return st; }
        xfer_h = std::move(*all_h_or);
        src_h = xfer_h.get();
    }

    std::vector<float> host_h(static_cast<std::size_t>(seq_q) * H);
    if (cfg_.is_hc() && cfg_.hc_static) {
        auto normed_or = ldev.allocate(all_bytes);
        if (!normed_or) { kv_cache_.reset(); return normed_or.status(); }
        if (!(st = run_static_hc_read(ldev, *src_h, *hc_head_read_.buf, *output_norm_.buf, **normed_or, seq_q))) { kv_cache_.reset(); return st; }
        if (!(st = ldev.copy_from_device(host_h.data(), **normed_or, 0, all_bytes))) { kv_cache_.reset(); return st; }
    } else if (cfg_.is_hc()) {
        auto normed_or = ldev.allocate(all_bytes);
        if (!normed_or) { kv_cache_.reset(); return normed_or.status(); }
        if (!(st = run_hc_read(ldev, *src_h, output_hc_, **normed_or, nullptr, seq_q))) { kv_cache_.reset(); return st; }
        if (!(st = ldev.copy_from_device(host_h.data(), **normed_or, 0, all_bytes))) { kv_cache_.reset(); return st; }
    } else if (cfg_.use_layernorm && !output_norm_w_.empty()) {
        if (!(st = ldev.copy_from_device(host_h.data(), *src_h, 0, all_bytes))) { kv_cache_.reset(); return st; }
        arch_layernorm_f32_rows(host_h.data(), output_norm_w_.data(),
                                output_norm_b_.empty() ? nullptr : output_norm_b_.data(),
                                host_h.data(), seq_q, H, cfg_.effective_layer_norm_eps());
    } else if (output_norm_.buf) {
        auto normed_or = ldev.allocate(all_bytes);
        if (!normed_or) { kv_cache_.reset(); return normed_or.status(); }
        if (!(st = ldev.op_rmsnorm(ldev.default_stream(), *src_h, *output_norm_.buf, **normed_or,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) { kv_cache_.reset(); return st; }
        if (!(st = ldev.copy_from_device(host_h.data(), **normed_or, 0, all_bytes))) { kv_cache_.reset(); return st; }
    } else {
        if (!(st = ldev.copy_from_device(host_h.data(), *src_h, 0, all_bytes))) { kv_cache_.reset(); return st; }
    }

    kv_cache_.reset();
    return host_h;
}

StatusOr<TransformerModel::EmbedOutput> TransformerModel::embed_ex(
    std::span<const int32_t> tokens, const EmbedOptions& opts) {
    if (tokens.empty()) {
        return Status::invalid_argument("embed_ex() called with empty token span");
    }
    std::vector<int32_t> eff_tokens(tokens.begin(), tokens.end());
    const uint32_t kv_cap = kv_cache_.max_seq_len();
    const bool want_eos = opts.append_eos && cfg_.append_eos_for_embed && cfg_.eos_token_id >= 0 &&
                          eff_tokens.back() != cfg_.eos_token_id;
    if (kv_cap > 0u) {
        const std::size_t max_body = want_eos ? (kv_cap > 1u ? static_cast<std::size_t>(kv_cap - 1u) : 1u)
                                              : static_cast<std::size_t>(kv_cap);
        if (eff_tokens.size() > max_body) {
            const int32_t tail_tok = eff_tokens.back();
            eff_tokens.resize(max_body);
            if (!want_eos && cfg_.use_bidirectional_attn && max_body >= 2u) {
                eff_tokens.back() = tail_tok;  // Preserve trailing [SEP]/</s>
            }
        }
    }
    if (want_eos && (kv_cap == 0u || eff_tokens.size() < kv_cap)) {
        eff_tokens.push_back(cfg_.eos_token_id);
    }

    const int32_t prev_task = active_task_id_;
    active_task_id_ = resolve_task_id(opts.task);
    auto host_h_or = forward_trunk_final_norm_host(eff_tokens);
    active_task_id_ = prev_task;
    if (!host_h_or) return host_h_or.status();

    const auto& host_h = *host_h_or;
    const uint32_t seq_q = static_cast<uint32_t>(eff_tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const auto eff_pool = (opts.pooling != ModelConfig::PoolingType::Auto)
                              ? opts.pooling
                              : cfg_.effective_pooling_type();
    const bool want_norm = (opts.normalize >= 0) ? (opts.normalize != 0) : cfg_.embed_normalize;
    const uint32_t mrl_dim = (opts.dimensions > 0u) ? opts.dimensions : cfg_.default_embed_dim;

    auto postprocess_vec = [&](std::vector<float>& v) {
        if (dense_head_.active && v.size() == dense_head_.in_dim) {
            std::vector<float> proj(dense_head_.out_dim);
            arch_linear_vec_f32(v.data(), dense_head_.w.data(),
                                dense_head_.b.empty() ? nullptr : dense_head_.b.data(),
                                proj.data(), dense_head_.out_dim, dense_head_.in_dim);
            if (dense_head_.use_tanh) {
                for (float& x : proj) x = std::tanh(x);
            }
            v = std::move(proj);
        }
        // Matryoshka (MRL) truncation MUST happen BEFORE L2 normalization!
        if (mrl_dim > 0u && mrl_dim < v.size()) {
            v.resize(mrl_dim);
        }
        if (want_norm) {
            arch_l2_normalize(v);
        }
    };

    EmbedOutput out;
    out.num_tokens = seq_q;
    if (eff_pool == ModelConfig::PoolingType::None) {
        out.token_embeddings.resize(seq_q);
        for (uint32_t t = 0u; t < seq_q; ++t) {
            const float* row = host_h.data() + static_cast<std::size_t>(t) * H;
            std::vector<float> v(row, row + H);
            postprocess_vec(v);
            out.token_embeddings[t] = std::move(v);
        }
        if (!out.token_embeddings.empty()) out.embedding = out.token_embeddings.back();
        return out;
    }

    std::vector<float> emb(H, 0.0f);
    if (eff_pool == ModelConfig::PoolingType::Cls) {
        std::memcpy(emb.data(), host_h.data(), static_cast<std::size_t>(H) * sizeof(float));
    } else if (eff_pool == ModelConfig::PoolingType::Last) {
        const float* row = host_h.data() + static_cast<std::size_t>(seq_q - 1u) * H;
        std::memcpy(emb.data(), row, static_cast<std::size_t>(H) * sizeof(float));
    } else {
        // Mean pooling across sequence tokens
        const float inv_seq = 1.0f / static_cast<float>(seq_q);
        for (uint32_t t = 0u; t < seq_q; ++t) {
            const float* row = host_h.data() + static_cast<std::size_t>(t) * H;
            for (uint32_t d = 0u; d < H; ++d) emb[d] += row[d] * inv_seq;
        }
    }
    postprocess_vec(emb);
    out.embedding = std::move(emb);
    return out;
}

StatusOr<std::vector<TransformerModel::EmbedOutput>> TransformerModel::embed_batch_ex(
    const std::vector<std::vector<int32_t>>& token_seqs, const EmbedOptions& opts) {
    if (token_seqs.empty()) return std::vector<EmbedOutput>{};
    if (token_seqs.size() == 1u || !can_batched_packed_rerank()) {
        std::vector<EmbedOutput> outs;
        outs.reserve(token_seqs.size());
        for (const auto& seq : token_seqs) {
            auto r = embed_ex(seq, opts);
            if (!r) return r.status();
            outs.push_back(std::move(*r));
        }
        return outs;
    }

    const uint32_t kv_cap = kv_cache_.max_seq_len();
    std::vector<std::vector<int32_t>> eff_seqs;
    eff_seqs.reserve(token_seqs.size());
    for (const auto& tokens : token_seqs) {
        if (tokens.empty()) {
            return Status::invalid_argument("embed_batch_ex() received empty token sequence");
        }
        std::vector<int32_t> eff_tokens(tokens.begin(), tokens.end());
        const bool want_eos = opts.append_eos && cfg_.append_eos_for_embed && cfg_.eos_token_id >= 0 &&
                              eff_tokens.back() != cfg_.eos_token_id;
        if (kv_cap > 0u) {
            const std::size_t max_body = want_eos ? (kv_cap > 1u ? static_cast<std::size_t>(kv_cap - 1u) : 1u)
                                                  : static_cast<std::size_t>(kv_cap);
            if (eff_tokens.size() > max_body) {
                const int32_t tail_tok = eff_tokens.back();
                eff_tokens.resize(max_body);
                if (!want_eos && cfg_.use_bidirectional_attn && max_body >= 2u) {
                    eff_tokens.back() = tail_tok;
                }
            }
        }
        if (want_eos && (kv_cap == 0u || eff_tokens.size() < kv_cap)) {
            eff_tokens.push_back(cfg_.eos_token_id);
        }
        eff_seqs.push_back(std::move(eff_tokens));
    }

    const auto eff_pool = (opts.pooling != ModelConfig::PoolingType::Auto)
                              ? opts.pooling
                              : cfg_.effective_pooling_type();
    const bool want_norm = (opts.normalize >= 0) ? (opts.normalize != 0) : cfg_.embed_normalize;
    const uint32_t mrl_dim = (opts.dimensions > 0u) ? opts.dimensions : cfg_.default_embed_dim;
    const uint32_t H = cfg_.hidden_size;

    PackedReadout ro = PackedReadout::Mean;
    if (eff_pool == ModelConfig::PoolingType::Cls) ro = PackedReadout::Cls;
    else if (eff_pool == ModelConfig::PoolingType::Last) ro = PackedReadout::Last;
    else if (eff_pool == ModelConfig::PoolingType::None) ro = PackedReadout::All;

    const int32_t prev_task = active_task_id_;
    active_task_id_ = resolve_task_id(opts.task);
    auto rows_or = forward_batched_packed({}, eff_seqs, nullptr, ro);
    active_task_id_ = prev_task;
    if (!rows_or) return rows_or.status();
    const auto& rows = *rows_or;

    auto postprocess_vec = [&](std::vector<float>& v) {
        if (dense_head_.active && v.size() == dense_head_.in_dim) {
            std::vector<float> proj(dense_head_.out_dim);
            arch_linear_vec_f32(v.data(), dense_head_.w.data(),
                                dense_head_.b.empty() ? nullptr : dense_head_.b.data(),
                                proj.data(), dense_head_.out_dim, dense_head_.in_dim);
            if (dense_head_.use_tanh) {
                for (float& x : proj) x = std::tanh(x);
            }
            v = std::move(proj);
        }
        if (mrl_dim > 0u && mrl_dim < v.size()) {
            v.resize(mrl_dim);
        }
        if (want_norm) {
            arch_l2_normalize(v);
        }
    };

    std::vector<EmbedOutput> outs(eff_seqs.size());
    std::size_t tok_cursor = 0u;
    for (std::size_t i = 0u; i < eff_seqs.size(); ++i) {
        auto& out = outs[i];
        out.num_tokens = static_cast<uint32_t>(eff_seqs[i].size());
        if (eff_pool == ModelConfig::PoolingType::None) {
            out.token_embeddings.resize(out.num_tokens);
            for (uint32_t t = 0u; t < out.num_tokens; ++t) {
                const float* row = rows.data() + (tok_cursor + t) * H;
                std::vector<float> v(row, row + H);
                postprocess_vec(v);
                out.token_embeddings[t] = std::move(v);
            }
            if (!out.token_embeddings.empty()) out.embedding = out.token_embeddings.back();
            tok_cursor += out.num_tokens;
        } else {
            const float* row = rows.data() + i * H;
            std::vector<float> emb(row, row + H);
            postprocess_vec(emb);
            out.embedding = std::move(emb);
        }
    }
    return outs;
}

StatusOr<std::vector<float>> TransformerModel::embed(std::span<const int32_t> tokens) {
    auto out_or = embed_ex(tokens, {});
    if (!out_or) return out_or.status();
    return std::move(out_or->embedding);
}

StatusOr<std::vector<float>> TransformerModel::rerank_jina_lbnl_tokens(
    std::span<const int32_t> tokens,
    std::span<const uint32_t> doc_positions,
    uint32_t query_pos) {
    if (tokens.empty() || query_pos >= tokens.size()) {
        return Status::invalid_argument("rerank_jina_lbnl_tokens() invalid tokens or query_pos");
    }
    for (uint32_t dp : doc_positions) {
        if (dp >= tokens.size()) {
            return Status::invalid_argument("rerank_jina_lbnl_tokens() doc_pos out of range");
        }
    }
    auto host_h_or = forward_trunk_final_norm_host(tokens);
    if (!host_h_or) return host_h_or.status();
    const auto& host_h = *host_h_or;
    const uint32_t H = cfg_.hidden_size;

    auto project = [&](uint32_t pos) -> std::vector<float> {
        const float* row = host_h.data() + static_cast<std::size_t>(pos) * H;
        if (!jina_proj_.active || jina_proj_.in_dim != H) {
            return std::vector<float>(row, row + H);
        }
        std::vector<float> mid(jina_proj_.hid_dim);
        arch_linear_vec_f32(row, jina_proj_.w0.data(),
                            jina_proj_.b0.empty() ? nullptr : jina_proj_.b0.data(),
                            mid.data(), jina_proj_.hid_dim, jina_proj_.in_dim);
        if (cfg_.jina_projector_use_gelu) {
            arch_gelu_f32_inplace(mid.data(), mid.size(), false);
        } else {
            for (float& x : mid) x = std::max(0.0f, x);
        }
        std::vector<float> out(jina_proj_.out_dim);
        arch_linear_vec_f32(mid.data(), jina_proj_.w2.data(),
                            jina_proj_.b2.empty() ? nullptr : jina_proj_.b2.data(),
                            out.data(), jina_proj_.out_dim, jina_proj_.hid_dim);
        return out;
    };

    const std::vector<float> q_emb = project(query_pos);
    std::vector<float> scores;
    scores.reserve(doc_positions.size());
    for (uint32_t dp : doc_positions) {
        const std::vector<float> d_emb = project(dp);
        scores.push_back(arch_cosine_similarity(q_emb.data(), d_emb.data(), q_emb.size()));
    }
    return scores;
}

StatusOr<TransformerModel::RerankOutput> TransformerModel::rerank(
    std::string_view query,
    const std::vector<std::string>& documents,
    const RerankOptions& opts) {
    RerankOutput out;
    if (documents.empty()) return out;

    auto eff_mode = (opts.mode != ModelConfig::RerankMode::Auto) ? opts.mode : cfg_.rerank_mode;
    if (eff_mode == ModelConfig::RerankMode::Auto) {
        if (jina_proj_.active) eff_mode = ModelConfig::RerankMode::JinaLbnl;
        else if (cls_head_.active) eff_mode = ModelConfig::RerankMode::CrossEncoder;
        else if (lm_head_.buf && (cfg_.arch == "qwen3" || cfg_.arch == "qwen2")) eff_mode = ModelConfig::RerankMode::QwenYesNo;
        else eff_mode = ModelConfig::RerankMode::BiEncoder;
    }

    auto encode_str = [&](std::string_view text, bool add_bos) -> std::vector<int32_t> {
        std::vector<int32_t> ids;
        if (tokenizer_.valid()) ids = tokenizer_.encode(text, add_bos);
        if (ids.empty()) {
            ids.push_back(std::clamp<int32_t>(cfg_.bos_token_id, 0, static_cast<int32_t>(cfg_.vocab_size - 1u)));
        }
        return ids;
    };

    std::vector<float> scores(documents.size(), 0.0f);
    std::vector<float> raw_scores(documents.size(), 0.0f);
    const uint32_t kv_max = kv_cache_.max_seq_len();
    const uint32_t eff_max_len = (opts.max_length > 0u && kv_max > 0u)
        ? std::min(opts.max_length, kv_max)
        : (opts.max_length > 0u ? opts.max_length : kv_max);

    if (eff_mode == ModelConfig::RerankMode::JinaLbnl) {
        // Jina Reranker v3 / v3.5 "Last-but-Not-Late" listwise single-pass ranking
        // Matches jinaai/jina-reranker-v3.5 modeling.py (format_docs_prompts_func + JinaForRanking)
        int32_t doc_tok = cfg_.jina_doc_emb_token_id;
        int32_t qry_tok = cfg_.jina_query_emb_token_id;
        if (doc_tok < 0 && tokenizer_.valid()) {
            doc_tok = tokenizer_.token_to_id("<|embed_token|>");
            if (doc_tok < 0) doc_tok = tokenizer_.token_to_id("<|doc_emb|>");
            if (doc_tok < 0) doc_tok = tokenizer_.token_to_id("<|embed|>");
        }
        if (qry_tok < 0 && tokenizer_.valid()) {
            qry_tok = tokenizer_.token_to_id("<|rerank_token|>");
            if (qry_tok < 0) qry_tok = tokenizer_.token_to_id("<|query_emb|>");
            if (qry_tok < 0) qry_tok = doc_tok;
        }
        if (doc_tok < 0) doc_tok = std::clamp<int32_t>(cfg_.eos_token_id, 0, static_cast<int32_t>(cfg_.vocab_size - 1u));
        if (qry_tok < 0) qry_tok = doc_tok;

        auto sanitize_jina = [](std::string_view sv) -> std::string {
            std::string s(sv);
            static constexpr std::string_view kBad[] = {
                "<|embed_token|>", "<|rerank_token|>", "<|doc_emb|>", "<|query_emb|>"
            };
            for (const auto bad : kBad) {
                std::size_t pos = 0;
                while ((pos = s.find(bad, pos)) != std::string::npos) {
                    s.erase(pos, bad.size());
                }
            }
            return s;
        };

        auto project_jina = [&](const float* row) -> std::vector<float> {
            const uint32_t H = cfg_.hidden_size;
            if (!jina_proj_.active || jina_proj_.in_dim != H) {
                return std::vector<float>(row, row + H);
            }
            std::vector<float> mid(jina_proj_.hid_dim);
            arch_linear_vec_f32(row, jina_proj_.w0.data(),
                                jina_proj_.b0.empty() ? nullptr : jina_proj_.b0.data(),
                                mid.data(), jina_proj_.hid_dim, jina_proj_.in_dim);
            if (cfg_.jina_projector_use_gelu) {
                arch_gelu_f32_inplace(mid.data(), mid.size(), false);
            } else {
                for (float& x : mid) x = std::max(0.0f, x);
            }
            std::vector<float> proj(jina_proj_.out_dim);
            arch_linear_vec_f32(mid.data(), jina_proj_.w2.data(),
                                jina_proj_.b2.empty() ? nullptr : jina_proj_.b2.data(),
                                proj.data(), jina_proj_.out_dim, jina_proj_.hid_dim);
            return proj;
        };

        const std::string clean_q = sanitize_jina(query);
        const std::string clean_inst = sanitize_jina(opts.instruction);
        std::vector<int32_t> q_toks = encode_str(clean_q, false);
        const std::size_t max_q_toks = (eff_max_len > 256u)
            ? std::min<std::size_t>(1024u, eff_max_len / 4u)
            : std::max<std::size_t>(16u, eff_max_len > 64u ? eff_max_len / 4u : 32u);
        if (q_toks.size() > max_q_toks) q_toks.resize(max_q_toks);

        const std::string sys_prefix =
            "<|im_start|>system\n"
            "You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. "
            "If the query is a question, how relevant a passage is depends on how well it answers the question. "
            "If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. "
            "If an instruction is provided, you should follow the instruction when determining the ranking."
            "<|im_end|>\n<|im_start|>user\n";
        const std::string inst_block = clean_inst.empty()
            ? std::string{}
            : ("<instruct>\n" + clean_inst + "\n</instruct>\n");
        const auto sys_ids = encode_str(sys_prefix, false);
        const auto inst_ids = inst_block.empty() ? std::vector<int32_t>{} : encode_str(inst_block, false);
        const auto q_open_ids = encode_str("\n<query>\n", false);
        const auto q_close_ids = encode_str("\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", false);
        const auto p_close_ids = encode_str("\n</passage>", false);
        const auto nl_ids = encode_str("\n", false);

        const std::size_t fixed_overhead = sys_ids.size() + inst_ids.size() + 32u + 2u * q_toks.size() +
                                           q_open_ids.size() + q_close_ids.size() + 2u;
        const std::size_t max_seq_budget = (eff_max_len > 0u) ? static_cast<std::size_t>(eff_max_len) : 131072u;
        const std::size_t max_doc_toks = (max_seq_budget > fixed_overhead + 32u)
            ? std::min<std::size_t>(8192u, max_seq_budget - fixed_overhead - 16u)
            : 64u;

        std::vector<std::vector<int32_t>> doc_toks_all(documents.size());
        for (std::size_t i = 0u; i < documents.size(); ++i) {
            doc_toks_all[i] = encode_str(sanitize_jina(documents[i]), false);
            if (doc_toks_all[i].size() > max_doc_toks) doc_toks_all[i].resize(max_doc_toks);
        }

        constexpr std::size_t kMaxBlockDocs = 125u;
        std::vector<std::vector<float>> all_doc_embs(documents.size());
        std::vector<std::vector<float>> block_q_embs;
        std::vector<float> block_weights;

        std::size_t base = 0u;
        while (base < documents.size()) {
            std::size_t cnt = 0u;
            std::size_t est_toks = fixed_overhead;
            while (base + cnt < documents.size() && cnt < kMaxBlockDocs) {
                const std::size_t d_est = doc_toks_all[base + cnt].size() + p_close_ids.size() + 12u;
                if (cnt > 0u && est_toks + d_est > max_seq_budget) break;
                est_toks += d_est;
                ++cnt;
            }
            if (cnt == 0u) cnt = 1u;

            std::vector<int32_t> seq;
            std::vector<uint32_t> doc_pos;
            uint32_t q_pos = 0u;

            // Encode full prompt in one shot when the tokenizer recognizes the special token strings
            // so BPE merges across boundaries ("query: What", "</passage>\n<passage") match HF 100%.
            const std::string doc_tok_str = tokenizer_.valid() ? tokenizer_.decode_token(doc_tok) : std::string{};
            const std::string qry_tok_str = tokenizer_.valid() ? tokenizer_.decode_token(qry_tok) : std::string{};
            bool one_shot_ok = false;
            if (tokenizer_.valid() && !doc_tok_str.empty() && !qry_tok_str.empty() &&
                doc_tok_str != qry_tok_str &&
                tokenizer_.token_to_id(doc_tok_str) == doc_tok &&
                tokenizer_.token_to_id(qry_tok_str) == qry_tok) {
                const std::string eff_q = (q_toks.size() < encode_str(clean_q, false).size())
                    ? tokenizer_.decode(q_toks) : clean_q;
                std::string full_prompt = sys_prefix;
                full_prompt += "I will provide you with " + std::to_string(cnt) +
                               " passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: " +
                               eff_q + "\n";
                if (!inst_block.empty()) full_prompt += inst_block;
                for (std::size_t j = 0u; j < cnt; ++j) {
                    if (j > 0u) full_prompt += "\n";
                    const std::string raw_d = sanitize_jina(documents[base + j]);
                    const std::string eff_d = (doc_toks_all[base + j].size() < encode_str(raw_d, false).size())
                        ? tokenizer_.decode(doc_toks_all[base + j]) : raw_d;
                    full_prompt += "<passage id=\"" + std::to_string(j) + "\">\n" + eff_d + doc_tok_str + "\n</passage>";
                }
                full_prompt += "\n<query>\n" + eff_q + qry_tok_str +
                               "\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                std::vector<int32_t> cand = encode_str(full_prompt, false);
                std::vector<uint32_t> dpos_c;
                int64_t qpos_c = -1;
                for (std::size_t k = 0u; k < cand.size(); ++k) {
                    if (cand[k] == doc_tok) dpos_c.push_back(static_cast<uint32_t>(k));
                    else if (cand[k] == qry_tok) qpos_c = static_cast<int64_t>(k);
                }
                if (dpos_c.size() == cnt && qpos_c >= 0 && cand.size() <= max_seq_budget) {
                    seq = std::move(cand);
                    doc_pos = std::move(dpos_c);
                    q_pos = static_cast<uint32_t>(qpos_c);
                    one_shot_ok = true;
                }
            }
            if (!one_shot_ok) {
                seq.reserve(est_toks + 32u);
                doc_pos.reserve(cnt);
                seq.insert(seq.end(), sys_ids.begin(), sys_ids.end());
                const std::string intro =
                    "I will provide you with " + std::to_string(cnt) +
                    " passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: ";
                const auto intro_ids = encode_str(intro, false);
                seq.insert(seq.end(), intro_ids.begin(), intro_ids.end());
                seq.insert(seq.end(), q_toks.begin(), q_toks.end());
                seq.insert(seq.end(), nl_ids.begin(), nl_ids.end());
                if (!inst_ids.empty()) seq.insert(seq.end(), inst_ids.begin(), inst_ids.end());

                for (std::size_t j = 0u; j < cnt; ++j) {
                    const std::string p_open = (j > 0u ? "\n" : "") + std::string("<passage id=\"") +
                                               std::to_string(j) + "\">\n";
                    const auto p_open_ids = encode_str(p_open, false);
                    seq.insert(seq.end(), p_open_ids.begin(), p_open_ids.end());
                    const auto& dt = doc_toks_all[base + j];
                    seq.insert(seq.end(), dt.begin(), dt.end());
                    doc_pos.push_back(static_cast<uint32_t>(seq.size()));
                    seq.push_back(doc_tok);
                    seq.insert(seq.end(), p_close_ids.begin(), p_close_ids.end());
                }
                seq.insert(seq.end(), q_open_ids.begin(), q_open_ids.end());
                seq.insert(seq.end(), q_toks.begin(), q_toks.end());
                q_pos = static_cast<uint32_t>(seq.size());
                seq.push_back(qry_tok);
                if (seq.size() + q_close_ids.size() <= max_seq_budget) {
                    seq.insert(seq.end(), q_close_ids.begin(), q_close_ids.end());
                }
            }

            out.total_tokens += static_cast<uint32_t>(seq.size());
            auto host_h_or = forward_trunk_final_norm_host(seq);
            if (!host_h_or) return host_h_or.status();
            const auto& host_h = *host_h_or;
            const uint32_t H = cfg_.hidden_size;

            std::vector<float> q_emb = project_jina(host_h.data() + static_cast<std::size_t>(q_pos) * H);
            float max_w = 0.0f;
            for (std::size_t j = 0u; j < cnt; ++j) {
                std::vector<float> d_emb = project_jina(host_h.data() + static_cast<std::size_t>(doc_pos[j]) * H);
                const float cs = arch_cosine_similarity(q_emb.data(), d_emb.data(), q_emb.size());
                scores[base + j] = cs;
                raw_scores[base + j] = cs;
                max_w = std::max(max_w, 0.5f * (1.0f + cs));
                all_doc_embs[base + j] = std::move(d_emb);
            }
            block_q_embs.push_back(std::move(q_emb));
            block_weights.push_back(std::max(max_w, 1e-6f));
            base += cnt;
        }

        // Multi-block weighted query embedding aggregation (matches JinaForRanking.rerank)
        if (block_q_embs.size() > 1u && !block_q_embs[0].empty()) {
            const std::size_t D = block_q_embs[0].size();
            std::vector<float> avg_q(D, 0.0f);
            float w_sum = 0.0f;
            for (std::size_t b = 0u; b < block_q_embs.size(); ++b) {
                const float w = block_weights[b];
                w_sum += w;
                for (std::size_t d = 0u; d < D; ++d) avg_q[d] += w * block_q_embs[b][d];
            }
            if (w_sum > 0.0f) {
                for (float& v : avg_q) v /= w_sum;
            }
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                const float cs = arch_cosine_similarity(avg_q.data(), all_doc_embs[i].data(), D);
                scores[i] = cs;
                raw_scores[i] = cs;
            }
        }
    } else if (eff_mode == ModelConfig::RerankMode::QwenYesNo) {
        if (!lm_head_.buf) {
            return Status::invalid_argument("QwenYesNo reranker requires lm_head weight");
        }
        int32_t yes_id = tokenizer_.valid() ? tokenizer_.token_to_id("yes") : -1;
        int32_t no_id  = tokenizer_.valid() ? tokenizer_.token_to_id("no") : -1;
        if (yes_id < 0 && tokenizer_.valid()) {
            auto v = tokenizer_.encode("yes", false);
            if (!v.empty()) yes_id = v.back();
        }
        if (no_id < 0 && tokenizer_.valid()) {
            auto v = tokenizer_.encode("no", false);
            if (!v.empty()) no_id = v.back();
        }
        if (yes_id < 0 || no_id < 0 || static_cast<uint32_t>(yes_id) >= cfg_.vocab_size ||
            static_cast<uint32_t>(no_id) >= cfg_.vocab_size) {
            return Status::invalid_argument("QwenYesNo reranker could not resolve 'yes'/'no' token IDs in tokenizer");
        }
        const std::string inst = !opts.instruction.empty() ? opts.instruction
            : (!cfg_.default_rerank_instruction.empty() ? cfg_.default_rerank_instruction
               : "Given a web search query, retrieve relevant passages that answer the query");
        const std::string shared_prefix =
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
            "<|im_start|>user\n<Instruct>: " + inst +
            "\n<Query>: " + std::string(query) +
            "\n<Document>:";
        const std::string suffix_str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

        std::vector<int32_t> prefix_ids = encode_str(shared_prefix, false);
        const std::vector<int32_t> suffix_ids = encode_str(suffix_str, false);
        if (eff_max_len > 0u && prefix_ids.size() + suffix_ids.size() + 16u > eff_max_len) {
            const std::size_t keep_p = (eff_max_len > suffix_ids.size() + 16u)
                ? (eff_max_len - suffix_ids.size() - 16u) : 1u;
            if (prefix_ids.size() > keep_p) prefix_ids.resize(keep_p);
        }

        std::vector<std::vector<int32_t>> tails(documents.size());
        for (std::size_t i = 0u; i < documents.size(); ++i) {
            const std::string doc_with_sp = " " + documents[i];
            std::vector<int32_t> doc_ids = tokenizer_.valid()
                ? tokenizer_.encode(doc_with_sp, false)
                : encode_str(doc_with_sp, false);
            if (eff_max_len > 0u) {
                const std::size_t doc_budget = (eff_max_len > prefix_ids.size() + suffix_ids.size())
                    ? (eff_max_len - prefix_ids.size() - suffix_ids.size()) : 0u;
                if (doc_ids.size() > doc_budget) doc_ids.resize(doc_budget);
            }
            tails[i].reserve(doc_ids.size() + suffix_ids.size());
            tails[i].insert(tails[i].end(), doc_ids.begin(), doc_ids.end());
            tails[i].insert(tails[i].end(), suffix_ids.begin(), suffix_ids.end());
        }

        // Fast path: Single-sweep prefix-shared packed batched prefill + 2-row yes/no LM-head dot product!
        // Reads trunk weights ONCE across all documents (instead of D+1 times) and skips reading the 151k-row lm_head.
        const bool fast_2row_ok = ensure_yes_no_head_rows(yes_id, no_id).is_ok();
        if (can_batched_packed_rerank() && fast_2row_ok && !prefix_ids.empty() && !cfg_.use_bidirectional_attn) {
            kv_cache_.reset();
            cached_prefix_tokens_.clear();
            auto rows_or = forward_batched_prefix_tails(prefix_ids, tails);
            if (!rows_or) return rows_or.status();
            out.total_tokens += static_cast<uint32_t>(prefix_ids.size());
            const uint32_t H = cfg_.hidden_size;
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                out.total_tokens += static_cast<uint32_t>(tails[i].size());
                float y_lg = 0.0f, n_lg = 0.0f;
                score_yes_no_cached(rows_or->data() + i * H, yes_id, no_id, y_lg, n_lg);
                const float raw = y_lg - n_lg;
                raw_scores[i] = raw;
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(raw) : raw;
            }
        } else {
            // General fallback (multi-GPU PP/TP, MoE, LoRA, non-row-addressable lm_head): reuse shared prefix KV cache
            const bool can_reuse_prefix = (documents.size() > 1u && !has_recurrent_state() &&
                                           !prefix_ids.empty() && !cfg_.use_bidirectional_attn &&
                                           (eff_max_len == 0u || prefix_ids.size() + suffix_ids.size() + 1u <= eff_max_len));
            kv_cache_.reset();
            cached_prefix_tokens_.clear();
            if (can_reuse_prefix) {
                auto p_or = forward(prefix_ids, 0);
                if (!p_or) { kv_cache_.reset(); return p_or.status(); }
                out.total_tokens += static_cast<uint32_t>(prefix_ids.size());
            }

            const uint32_t prefix_len = static_cast<uint32_t>(prefix_ids.size());
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                std::vector<float> lg;
                if (can_reuse_prefix) {
                    out.total_tokens += static_cast<uint32_t>(tails[i].size());
                    kv_cache_.truncate(prefix_len);
                    auto logits_or = forward(tails[i], prefix_len);
                    if (!logits_or) { kv_cache_.reset(); return logits_or.status(); }
                    lg = std::move(*logits_or);
                } else {
                    std::vector<int32_t> ids;
                    ids.reserve(prefix_ids.size() + tails[i].size());
                    ids.insert(ids.end(), prefix_ids.begin(), prefix_ids.end());
                    ids.insert(ids.end(), tails[i].begin(), tails[i].end());
                    out.total_tokens += static_cast<uint32_t>(ids.size());
                    kv_cache_.reset();
                    cached_prefix_tokens_.clear();
                    auto logits_or = forward(ids, 0);
                    if (!logits_or) { kv_cache_.reset(); return logits_or.status(); }
                    lg = std::move(*logits_or);
                }
                const float raw = lg[static_cast<std::size_t>(yes_id)] - lg[static_cast<std::size_t>(no_id)];
                raw_scores[i] = raw;
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(raw) : raw;
            }
            kv_cache_.reset();
            cached_prefix_tokens_.clear();
        }
    } else if (eff_mode == ModelConfig::RerankMode::CrossEncoder) {
        if (!cls_head_.active) {
            return Status::invalid_argument("CrossEncoder reranker requires classifier/score/cls.output head");
        }
        const int32_t cls_tok = tokenizer_.valid()
            ? (tokenizer_.token_to_id("[CLS]") >= 0 ? tokenizer_.token_to_id("[CLS]") : tokenizer_.token_to_id("<s>"))
            : -1;
        const int32_t sep_tok = tokenizer_.valid()
            ? (tokenizer_.token_to_id("[SEP]") >= 0 ? tokenizer_.token_to_id("[SEP]") : tokenizer_.token_to_id("</s>"))
            : -1;
        const bool roberta_double_sep = (cfg_.arch == "roberta" || cfg_.arch == "xlm-roberta" || cfg_.arch == "jina_v3") &&
                                        tokenizer_.valid() && tokenizer_.token_to_id("[SEP]") < 0 && sep_tok >= 0;
        const uint32_t H = cfg_.hidden_size;
        std::vector<std::vector<int32_t>> pair_ids(documents.size());
        std::vector<std::vector<int32_t>> pair_segs(documents.size());
        const auto qids_shared = cfg_.use_bidirectional_attn ? encode_str(query, false) : std::vector<int32_t>{};
        for (std::size_t i = 0u; i < documents.size(); ++i) {
            auto& ids = pair_ids[i];
            auto& segs = pair_segs[i];
            if (cfg_.use_bidirectional_attn) {
                auto dids = encode_str(documents[i], false);
                if (cls_tok >= 0) { ids.push_back(cls_tok); segs.push_back(0); }
                for (int32_t id : qids_shared) { ids.push_back(id); segs.push_back(0); }
                if (sep_tok >= 0) {
                    ids.push_back(sep_tok); segs.push_back(0);
                    if (roberta_double_sep) { ids.push_back(sep_tok); segs.push_back(0); }
                }
                for (int32_t id : dids) { ids.push_back(id); segs.push_back(1); }
                if (sep_tok >= 0) { ids.push_back(sep_tok); segs.push_back(1); }
            } else {
                // Causal ranker (e.g. Qwen3-Reranker GGUF with cls.output.weight)
                std::string pair = std::string(query) + "\n" + documents[i];
                ids = encode_str(pair, false);
                if (cfg_.eos_token_id >= 0 && (ids.empty() || ids.back() != cfg_.eos_token_id)) {
                    ids.push_back(cfg_.eos_token_id);
                }
            }
            if (eff_max_len > 0u && ids.size() > eff_max_len) {
                const int32_t end_tok = ids.back();
                ids.resize(eff_max_len);
                if (eff_max_len >= 2u) ids.back() = end_tok;
                if (segs.size() > eff_max_len) segs.resize(eff_max_len);
            }
            out.total_tokens += static_cast<uint32_t>(ids.size());
        }

        auto score_cls_feat = [&](std::size_t i, std::vector<float> feat) {
            if (cls_head_.roberta_style) {
                if (!cls_head_.dense_w.empty()) {
                    std::vector<float> mid(cls_head_.hid_dim);
                    arch_linear_vec_f32(feat.data(), cls_head_.dense_w.data(),
                                        cls_head_.dense_b.empty() ? nullptr : cls_head_.dense_b.data(),
                                        mid.data(), cls_head_.hid_dim, cls_head_.in_dim);
                    for (float& x : mid) x = std::tanh(x);
                    feat = std::move(mid);
                }
            } else if (!cls_head_.pool_w.empty()) {
                std::vector<float> mid(H);
                arch_linear_vec_f32(feat.data(), cls_head_.pool_w.data(),
                                    cls_head_.pool_b.empty() ? nullptr : cls_head_.pool_b.data(),
                                    mid.data(), H, H);
                for (float& x : mid) x = std::tanh(x);
                feat = std::move(mid);
            }
            std::vector<float> logits(cls_head_.out_dim);
            const uint32_t out_in = static_cast<uint32_t>(feat.size());
            arch_linear_vec_f32(feat.data(), cls_head_.out_w.data(),
                                cls_head_.out_b.empty() ? nullptr : cls_head_.out_b.data(),
                                logits.data(), cls_head_.out_dim, out_in);
            if (logits.size() >= 2u) {
                const float raw = logits[1] - logits[0];
                raw_scores[i] = raw;
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(raw) : raw;
            } else if (!logits.empty()) {
                raw_scores[i] = logits[0];
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(logits[0]) : logits[0];
            }
        };

        if (documents.size() > 1u && can_batched_packed_rerank()) {
            const PackedReadout ro = cfg_.use_bidirectional_attn ? PackedReadout::Cls : PackedReadout::Last;
            auto rows_or = forward_batched_packed({}, pair_ids, cfg_.has_token_type_emb ? &pair_segs : nullptr, ro);
            if (!rows_or) return rows_or.status();
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                score_cls_feat(i, std::vector<float>(rows_or->data() + i * H, rows_or->data() + (i + 1u) * H));
            }
        } else {
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                active_token_type_ids_ = cfg_.has_token_type_emb ? pair_segs[i] : std::vector<int32_t>{};
                auto host_h_or = forward_trunk_final_norm_host(pair_ids[i]);
                active_token_type_ids_.clear();
                if (!host_h_or) return host_h_or.status();
                const auto& hh = *host_h_or;
                const std::size_t pool_idx = cfg_.use_bidirectional_attn ? 0u : (pair_ids[i].size() - 1u);
                score_cls_feat(i, std::vector<float>(hh.data() + pool_idx * H, hh.data() + (pool_idx + 1u) * H));
            }
        }
    } else {
        // BiEncoder fallback: embed query and batch-embed all documents (works for ALL pooling modes,
        // architectures, 2_Dense heads, MRL dims, and Jina-v3 task LoRAs!)
        std::string q_text = std::string(query);
        if (!opts.instruction.empty()) {
            q_text = "Instruct: " + opts.instruction + "\nQuery: " + q_text;
        }
        EmbedOptions q_opts;
        q_opts.task = !opts.task.empty() ? opts.task
            : (!cfg_.lora_task_names.empty() ? "retrieval.query" : "");
        EmbedOptions d_opts;
        d_opts.task = !cfg_.lora_task_names.empty() ? "retrieval.passage" : "";

        const bool add_bos_bi = !cfg_.use_bidirectional_attn;
        auto q_ids = encode_str(q_text, add_bos_bi);
        if (eff_max_len > 0u && q_ids.size() > eff_max_len) q_ids.resize(eff_max_len);
        std::vector<std::vector<int32_t>> d_seqs;
        d_seqs.reserve(documents.size());
        for (const auto& doc : documents) {
            auto d_ids = encode_str(doc, add_bos_bi);
            if (eff_max_len > 0u && d_ids.size() > eff_max_len) d_ids.resize(eff_max_len);
            d_seqs.push_back(std::move(d_ids));
        }

        if (q_opts.task == d_opts.task) {
            // Same task (or no task LoRA): pack query + all documents into ONE batched sweep!
            std::vector<std::vector<int32_t>> all_seqs;
            all_seqs.reserve(documents.size() + 1u);
            all_seqs.push_back(std::move(q_ids));
            for (auto& ds : d_seqs) all_seqs.push_back(std::move(ds));
            auto embs_or = embed_batch_ex(all_seqs, q_opts);
            if (!embs_or) return embs_or.status();
            for (const auto& e : *embs_or) out.total_tokens += e.num_tokens;
            const auto& q_vec = (*embs_or)[0].embedding;
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                const auto& d_vec = (*embs_or)[i + 1u].embedding;
                const float cs = arch_cosine_similarity(q_vec.data(), d_vec.data(),
                                                        std::min(q_vec.size(), d_vec.size()));
                scores[i] = cs;
                raw_scores[i] = cs;
            }
        } else {
            // Distinct query/passage task LoRAs (e.g. Jina-v3): 1 call for query + 1 packed batch for all docs!
            auto q_emb = embed_ex(q_ids, q_opts);
            if (!q_emb) return q_emb.status();
            out.total_tokens += q_emb->num_tokens;
            auto d_embs = embed_batch_ex(d_seqs, d_opts);
            if (!d_embs) return d_embs.status();
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                out.total_tokens += (*d_embs)[i].num_tokens;
                const float cs = arch_cosine_similarity(q_emb->embedding.data(), (*d_embs)[i].embedding.data(),
                                                        std::min(q_emb->embedding.size(), (*d_embs)[i].embedding.size()));
                scores[i] = cs;
                raw_scores[i] = cs;
            }
        }
    }

    out.results.reserve(documents.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(documents.size()); ++i) {
        out.results.push_back(RerankItem{i, scores[i], raw_scores[i]});
    }
    std::stable_sort(out.results.begin(), out.results.end(), [](const RerankItem& a, const RerankItem& b) {
        return a.score > b.score;
    });
    if (opts.top_n > 0u && opts.top_n < out.results.size()) {
        out.results.resize(opts.top_n);
    }
    return out;
}

StatusOr<std::vector<int32_t>> TransformerModel::generate(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("generate() requires at least 1 prompt token");
    }
    const bool use_penalties = sampler_cfg.has_penalties();
    if (!use_penalties && tp_full_active_ && has_mtp() && mtp_depth() > 0u &&
        cvecs_.empty() && active_lora_ == nullptr) {
        return generate_mtp_tp2(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }

    if (!use_penalties && dflash2_ && cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 1u) {
        return generate_dflash2(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }
    if (!use_penalties && g4_asst_ && cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 1u) {
        return generate_gemma4_assistant(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }
    if (!use_penalties && qwen4_mtp_.active && mtp_draft_k_ > 0u && sampler_cfg.temperature <= 0.0f &&
        cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 1u) {
        return generate_qwen4_mtp(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }
    static const bool disable_suf_spec = []() {
        const char* v = std::getenv("SI_DISABLE_SUFFIX_SPEC");
        return v && v[0] == '1';
    }();
    if (!use_penalties && !disable_suf_spec && !qwen4_mtp_.active && sampler_cfg.temperature <= 0.0f &&
        cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 4u &&
        gpu_exp_cache_.active() && plan_.embed_device == plan_.lm_head_device &&
        plan_.embed_device && plan_.embed_device->info().kind != DeviceKind::Cpu) {
        return generate_suffix_spec(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }

    reset_kv();
    Sampler sampler(sampler_cfg);
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_prefill;
    auto logits_or = forward(prompt_tokens, 0);
    if (!logits_or) return logits_or.status();
    stats_.prefill_ms = t_prefill.elapsed_ms();

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    std::vector<int32_t> penalty_hist;
    if (use_penalties) {
        penalty_hist.reserve(prompt_tokens.size() + max_new_tokens);
        penalty_hist.assign(prompt_tokens.begin(), prompt_tokens.end());
        sampler.apply_penalties(*logits_or, penalty_hist);
    }
    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_decode;
    int32_t next_tok = sampler.sample(*logits_or);
    const bool greedy_fast = (sampler_cfg.temperature <= 0.0f) && !use_penalties;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_tok);
        if (use_penalties) penalty_hist.push_back(next_tok);
        ++stats_.generated_tokens;
        if (on_token) on_token(next_tok);
        if (cfg_.is_eos_token(next_tok) || step + 1 == max_new_tokens) {
            break;
        }
        if (greedy_fast && tp_full_active_ && cvecs_.empty() && active_lora_ == nullptr) {
            auto tok_or = forward_decode_greedy_tp2(next_tok, pos);
            if (tok_or.is_ok()) {
                next_tok = *tok_or;
                ++pos;
                continue;
            }
        }
        if (greedy_fast && decode_graph_state_ == DecodeGraphState::Captured) {
            auto tok_or = forward_decode_greedy_fast(next_tok, pos);
            if (tok_or.is_ok()) {
                next_tok = *tok_or;
                ++pos;
                continue;
            }
        }
        int32_t one[1] = {next_tok};
        logits_or = forward(one, pos);
        if (!logits_or) return logits_or.status();
        if (use_penalties) sampler.apply_penalties(*logits_or, penalty_hist);
        next_tok = sampler.sample(*logits_or);
        ++pos;
    }
    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}

Status TransformerModel::lookup_raw_embedding_host(int32_t tok, float* dst) {
    const uint32_t H = cfg_.hidden_size;
    std::memset(dst, 0, static_cast<std::size_t>(H) * sizeof(float));
    if (host_tok_embd_.valid()) {
        if (tok >= 0 && static_cast<uint64_t>(tok) < host_tok_embd_.num_rows) {
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tok) * host_tok_embd_.row_bytes, dst, H);
            if (host_tok_embd_scale_ != 1.0f) {
                for (uint32_t d = 0u; d < H; ++d) dst[d] *= host_tok_embd_scale_;
            }
        }
        return Status::ok();
    }
    int32_t one[1] = {tok};
    auto v_or = lookup_embeddings(one);
    if (!v_or) return v_or.status();
    if (v_or->size() >= H) std::memcpy(dst, v_or->data(), static_cast<std::size_t>(H) * sizeof(float));
    return Status::ok();
}

Status TransformerModel::load_dflash2_model(const std::string& path) {
    if (!plan_.lm_head_device) {
        return Status::invalid_argument("Cannot load DFlash2 drafter without lm_head_device");
    }
    Device& dev = *plan_.lm_head_device;
    auto cfg_or = DFlash2Drafter::parse_config(path);
    if (!cfg_or) return cfg_or.status();
    if (cfg_or->hidden_size != cfg_.hidden_size) {
        return Status::invalid_argument("DFlash2 hidden_size does not match target model");
    }
    if (cfg_or->vocab_size != cfg_.vocab_size) {
        return Status::invalid_argument("DFlash2 vocab_size does not match target model");
    }
    invalidate_decode_graph();
    dev.trim_prefill_scratch();
    const std::size_t free_bytes = dev.query_free_mem_bytes();

    DFlash2WeightMode wmode = DFlash2WeightMode::Nvfp4;
    if (const char* env_wm = std::getenv("SI_DFLASH2_WEIGHT_MODE")) {
        if (std::strcmp(env_wm, "nf2_all") == 0) wmode = DFlash2WeightMode::Nf2All;
        else if (std::strcmp(env_wm, "nf2_mlp_fc") == 0) wmode = DFlash2WeightMode::Nf2MlpFc;
        else if (std::strcmp(env_wm, "nf2_mlp") == 0) wmode = DFlash2WeightMode::Nf2Mlp;
        else wmode = DFlash2WeightMode::Nvfp4;
    } else {
        auto need_nvfp4_or = DFlash2Drafter::estimate_vram_bytes(path, DFlash2WeightMode::Nvfp4);
        if (!need_nvfp4_or) return need_nvfp4_or.status();
        auto need_mlpfc_or = DFlash2Drafter::estimate_vram_bytes(path, DFlash2WeightMode::Nf2MlpFc);
        if (!need_mlpfc_or) return need_mlpfc_or.status();
        if (free_bytes > 0u && free_bytes < *need_nvfp4_or + (260ull << 20)) {
            wmode = (free_bytes >= *need_mlpfc_or + (24ull << 20))
                        ? DFlash2WeightMode::Nf2MlpFc
                        : DFlash2WeightMode::Nf2All;
        }
    }
    auto need_or = DFlash2Drafter::estimate_vram_bytes(path, wmode);
    if (!need_or) return need_or.status();
    const std::size_t need_bytes = *need_or;

    std::vector<uint32_t> eligible_layers;
    std::size_t per_ffn_bytes = 0u;
    std::size_t max_w_bytes = 0u;
    for (uint32_t l = 0u; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (lw.is_moe_layer || !lw.has_ffn || lw.ffn_dev != &dev) continue;
        if (lw.ffn_gate.dtype != DType::NVFP4 || lw.ffn_up.dtype != DType::NVFP4 || lw.ffn_down.dtype != DType::NVFP4) continue;
        if (!lw.ffn_gate.buf || !lw.ffn_up.buf || !lw.ffn_down.buf) continue;
        auto gm = dev.get_nvfp4_planar_info(*lw.ffn_gate.buf);
        auto um = dev.get_nvfp4_planar_info(*lw.ffn_up.buf);
        auto dm = dev.get_nvfp4_planar_info(*lw.ffn_down.buf);
        if (!gm || !um || !dm || !gm->active || !um->active || !dm->active) continue;
        eligible_layers.push_back(l);
        per_ffn_bytes = lw.ffn_gate.buf->size_bytes() + lw.ffn_up.buf->size_bytes() + lw.ffn_down.buf->size_bytes();
        max_w_bytes = std::max({max_w_bytes, lw.ffn_gate.buf->size_bytes(),
                                lw.ffn_up.buf->size_bytes(), lw.ffn_down.buf->size_bytes()});
    }

    const std::size_t kHeadroomBytes = (wmode == DFlash2WeightMode::Nf2All) ? (64ull << 20) : ((wmode == DFlash2WeightMode::Nf2MlpFc) ? (24ull << 20) : (260ull << 20));
    uint32_t n_offload = 0u;
    if (const char* env_off = std::getenv("SI_DFLASH2_OFFLOAD_FFN")) {
        n_offload = static_cast<uint32_t>(std::max(0, std::atoi(env_off)));
    } else if (free_bytes > 0u && free_bytes < need_bytes + kHeadroomBytes && per_ffn_bytes > 0u) {
        const std::size_t staging_bytes = 2ull * max_w_bytes;
        const std::size_t deficit = (need_bytes + kHeadroomBytes + staging_bytes) - free_bytes;
        n_offload = static_cast<uint32_t>((deficit + per_ffn_bytes - 1ull) / per_ffn_bytes);
    }
    n_offload = std::min<uint32_t>(n_offload, static_cast<uint32_t>(eligible_layers.size()));

    streamed_ffn_layers_.clear();
    if (n_offload > 0u) {
        for (uint32_t k = 0u; k < n_offload; ++k) {
            const uint32_t idx = static_cast<uint32_t>(
                ((static_cast<uint64_t>(k) + 1ull) * eligible_layers.size()) / (static_cast<uint64_t>(n_offload) + 1ull));
            const uint32_t l = eligible_layers[std::min<uint32_t>(idx, static_cast<uint32_t>(eligible_layers.size() - 1u))];
            auto& lw = layers_[l];
            if (lw.streamed_ffn.active) continue;
            auto gm = dev.get_nvfp4_planar_info(*lw.ffn_gate.buf);
            auto um = dev.get_nvfp4_planar_info(*lw.ffn_up.buf);
            auto dm = dev.get_nvfp4_planar_info(*lw.ffn_down.buf);
            if (!gm || !um || !dm) return Status::device_error("Failed to read NVFP4 planar info");
            lw.streamed_ffn.gate_meta = *gm;
            lw.streamed_ffn.up_meta = *um;
            lw.streamed_ffn.down_meta = *dm;
            lw.streamed_ffn.gate_host.resize(lw.ffn_gate.buf->size_bytes());
            lw.streamed_ffn.up_host.resize(lw.ffn_up.buf->size_bytes());
            lw.streamed_ffn.down_host.resize(lw.ffn_down.buf->size_bytes());
            Status st = dev.copy_from_device(lw.streamed_ffn.gate_host.data(), *lw.ffn_gate.buf, 0u, lw.streamed_ffn.gate_host.size());
            if (!st) return st;
            st = dev.copy_from_device(lw.streamed_ffn.up_host.data(), *lw.ffn_up.buf, 0u, lw.streamed_ffn.up_host.size());
            if (!st) return st;
            st = dev.copy_from_device(lw.streamed_ffn.down_host.data(), *lw.ffn_down.buf, 0u, lw.streamed_ffn.down_host.size());
            if (!st) return st;
            bool pin_ok = true;
            if (dev.register_host_memory(lw.streamed_ffn.gate_host.data(), lw.streamed_ffn.gate_host.size())) {
                pinned_ram_regs_.emplace_back(&dev, lw.streamed_ffn.gate_host.data());
            } else { pin_ok = false; }
            if (dev.register_host_memory(lw.streamed_ffn.up_host.data(), lw.streamed_ffn.up_host.size())) {
                pinned_ram_regs_.emplace_back(&dev, lw.streamed_ffn.up_host.data());
            } else { pin_ok = false; }
            if (dev.register_host_memory(lw.streamed_ffn.down_host.data(), lw.streamed_ffn.down_host.size())) {
                pinned_ram_regs_.emplace_back(&dev, lw.streamed_ffn.down_host.data());
            } else { pin_ok = false; }
            lw.streamed_ffn.pinned = pin_ok;
            lw.streamed_ffn.active = true;
            lw.ffn_gate.buf.reset();
            lw.ffn_up.buf.reset();
            lw.ffn_down.buf.reset();
            streamed_ffn_layers_.push_back(l);
        }
        std::sort(streamed_ffn_layers_.begin(), streamed_ffn_layers_.end());
        dev.trim_prefill_scratch();
        auto s0 = dev.allocate(max_w_bytes, MemDomain::DeviceLocal);
        if (!s0) return s0.status();
        auto s1 = dev.allocate(max_w_bytes, MemDomain::DeviceLocal);
        if (!s1) return s1.status();
        ffn_stream_stage_[0] = std::move(*s0);
        ffn_stream_stage_[1] = std::move(*s1);
        ffn_stream_dev_ = &dev;
        decode_graph_state_ = DecodeGraphState::Disabled;
        single_gpu_graph_eligible_ = false;
        SI_LOG_INFO("DFlash2 VRAM tiering: streamed %zu evenly-spaced trunk FFN layers (freed %.1f MiB, 2x %.1f MiB staging, free=%.1f MiB)",
                    streamed_ffn_layers_.size(),
                    static_cast<double>(streamed_ffn_layers_.size() * per_ffn_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(max_w_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(dev.query_free_mem_bytes()) / (1024.0 * 1024.0));
    }

    auto df_or = DFlash2Drafter::load(path, dev, wmode);
    if (!df_or) return df_or.status();
    dflash2_ = std::move(*df_or);

    dflash2_mask_emb_.assign(cfg_.hidden_size, 0.0f);
    Status mst = lookup_raw_embedding_host(dflash2_->config().mask_token_id, dflash2_mask_emb_.data());
    if (!mst) return mst;
    if (dflash2_->config().input_embedding_scale != 1.0f) {
        const float sc = dflash2_->config().input_embedding_scale;
        for (float& v : dflash2_mask_emb_) v *= sc;
    }
    const bool df_emb_norm = []() {
        const char* v = std::getenv("SI_DFLASH2_EMBED_NORM");
        return v && v[0] == '1';
    }();
    if (df_emb_norm) {
        float ss = 0.0f;
        for (float v : dflash2_mask_emb_) ss += v * v;
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(cfg_.hidden_size) + cfg_.rms_norm_eps);
        for (float& v : dflash2_mask_emb_) v *= inv_rms;
    }
    SI_LOG_INFO("DFlash2 ready (free_vram=%.2f GiB)", static_cast<double>(dev.query_free_mem_bytes()) / (1024.0 * 1024.0 * 1024.0));
    return Status::ok();
}

Status TransformerModel::load_gemma4_assistant_model(const std::string& path, uint32_t draft_k, Device* cpu_fallback) {
    Device* prefer_dev = plan_.lm_head_device ? plan_.lm_head_device : plan_.embed_device;
    if (!prefer_dev) return Status::invalid_argument("Model has no active device for Gemma4 assistant");
    Device* cpu_dev = cpu_fallback;
    if (!cpu_dev) {
        if (plan_.embed_device && plan_.embed_device->info().kind == DeviceKind::Cpu) cpu_dev = plan_.embed_device;
        else if (plan_.lm_head_device && plan_.lm_head_device->info().kind == DeviceKind::Cpu) cpu_dev = plan_.lm_head_device;
        else {
            for (const auto& lw : layers_) {
                if (lw.attn_dev && lw.attn_dev->info().kind == DeviceKind::Cpu) { cpu_dev = lw.attn_dev; break; }
                if (lw.ffn_dev && lw.ffn_dev->info().kind == DeviceKind::Cpu) { cpu_dev = lw.ffn_dev; break; }
            }
        }
    }
    if (!cpu_dev) cpu_dev = prefer_dev;
    auto dr_or = Gemma4AssistantDrafter::load(path, cfg_, *prefer_dev, *cpu_dev);
    if (!dr_or) return dr_or.status();
    g4_asst_ = std::move(*dr_or);
    g4_asst_k_ = std::max<uint32_t>(1u, std::min<uint32_t>(8u, draft_k));
    return Status::ok();
}

StatusOr<std::vector<int32_t>> TransformerModel::generate_gemma4_assistant(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    if (!g4_asst_) return Status::invalid_argument("Gemma4 assistant drafter not loaded");
    if (prompt_tokens.empty()) return Status::invalid_argument("generate_gemma4_assistant requires prompt tokens");

    g4_asst_->reset_stats();
    auto& gstats = g4_asst_->mutable_stats();
    Sampler sampler(sampler_cfg);
    std::mt19937 rng(sampler_cfg.seed != 0 ? sampler_cfg.seed : 42u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);

    const uint32_t H = cfg_.hidden_size;
    const uint32_t V = cfg_.vocab_size;
    const bool greedy = (sampler_cfg.temperature <= 0.0f);
    Device& ldev = *plan_.lm_head_device;
    auto& lsc = scratch_for(ldev);

    auto run_norm_and_lm = [&](Device* cur_dev, BufferPtr& h_buf, uint32_t rows,
                               BufferPtr& out_norm_buf, BufferPtr& out_logits_buf) -> Status {
        const std::size_t h_bytes = static_cast<std::size_t>(rows) * H * sizeof(float);
        Stream& ls = ldev.default_stream();
        Buffer* norm_in = h_buf.get();
        Status r = Status::ok();
        if (cur_dev != &ldev) {
            auto all_h_or = ensure_scratch(ldev, lsc.lm_h, h_bytes);
            if (!all_h_or) return all_h_or.status();
            if (!(r = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, h_bytes))) return r;
            norm_in = all_h_or->get();
        }
        auto fn_or = ensure_scratch(ldev, lsc.lm_norm, h_bytes);
        if (!fn_or) return fn_or.status();
        if (!(r = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **fn_or,
                                  {.rows = rows, .cols = H, .eps = cfg_.rms_norm_eps,
                                   .add_one = cfg_.final_norm_add_one}))) return r;
        auto lb_or = ensure_scratch(ldev, lsc.logits, static_cast<std::size_t>(rows) * V * sizeof(float));
        if (!lb_or) return lb_or.status();
        if (!(r = ldev.op_gemm(ls, **fn_or, *lm_head_.buf, **lb_or,
                               {.M = rows, .N = V, .K = H, .trans_b = true,
                                .alpha = lm_head_.tensor_scale * cfg_.output_multiplier,
                                .b_dtype = lm_head_.dtype}))) return r;
        out_norm_buf = fn_or.value();
        out_logits_buf = lb_or.value();
        return Status::ok();
    };

    // 1. Chunked prefill (keeps full GPU-streamed dense offload throughput on long prompts)
    const auto tp0 = std::chrono::steady_clock::now();
    uint32_t max_chunk = 512u;
    if (plan_.embed_device) {
        const uint64_t fv = plan_.embed_device->query_free_mem_bytes();
        if (dense_prefill_gpu_ != nullptr) {
            if (fv >= (800ULL * 1024ULL * 1024ULL))      max_chunk = 1024u;
            else if (fv >= (450ULL * 1024ULL * 1024ULL)) max_chunk = 512u;
            else if (fv >= (256ULL * 1024ULL * 1024ULL)) max_chunk = 256u;
            else                                         max_chunk = 128u;
        } else if (fv >= (1536ULL * 1024ULL * 1024ULL)) {
            max_chunk = 2048u;
        }
    }
    Device* prefill_dev = nullptr;
    BufferPtr prefill_h;
    uint32_t last_chunk_len = 0u;
    std::size_t off = 0u;
    while (off < prompt_tokens.size()) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<std::size_t>(max_chunk, prompt_tokens.size() - off));
        const bool is_last = (off + chunk >= prompt_tokens.size());
        const bool do_skip = (!is_last && cfg_.num_kv_shared_layers > 0u);
        const bool do_prune = (is_last && chunk > 1u && cfg_.num_kv_shared_layers > 0u);
        auto tr_or = forward_trunk(prompt_tokens.subspan(off, chunk), static_cast<uint32_t>(off), do_prune, do_skip);
        if (!tr_or) return tr_or.status();
        prefill_dev = tr_or->first;
        prefill_h = std::move(tr_or->second);
        last_chunk_len = do_prune ? 1u : chunk;
        off += chunk;
    }

    // Extract last token's pre-norm hidden state, compute post-norm hidden state + first anchor logits.
    std::vector<float> last_h_norm(H, 0.0f);
    int32_t anchor = 0;
    {
        const std::size_t row_bytes = static_cast<std::size_t>(H) * sizeof(float);
        const std::size_t last_off = static_cast<std::size_t>(last_chunk_len - 1u) * row_bytes;
        auto last_in_or = ensure_scratch(ldev, lsc.lm_h, row_bytes);
        if (!last_in_or) return last_in_or.status();
        Status st = Status::ok();
        if (prefill_dev != &ldev) {
            if (!(st = transfer_buffer(*prefill_dev, *prefill_h, last_off, ldev, **last_in_or, 0, row_bytes))) return st;
        } else {
            if (!(st = ldev.copy_buffer(ldev.default_stream(), *prefill_h, last_off, **last_in_or, 0, row_bytes))) return st;
        }
        auto fn_or = ensure_scratch(ldev, lsc.lm_norm, row_bytes);
        if (!fn_or) return fn_or.status();
        Stream& ls = ldev.default_stream();
        if (!(st = ldev.op_rmsnorm(ls, **last_in_or, *output_norm_.buf, **fn_or,
                                   {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) return st;
        if (!(st = ldev.copy_from_device(last_h_norm.data(), **fn_or, 0, row_bytes))) return st;

        auto lb_or = ensure_scratch(ldev, lsc.logits, static_cast<std::size_t>(V) * sizeof(float));
        if (!lb_or) return lb_or.status();
        if (!(st = ldev.op_gemm(ls, **fn_or, *lm_head_.buf, **lb_or,
                                {.M = 1u, .N = V, .K = H, .trans_b = true,
                                 .alpha = lm_head_.tensor_scale * cfg_.output_multiplier,
                                 .b_dtype = lm_head_.dtype}))) return st;
        std::vector<float> first_logits(V);
        if (!(st = ldev.copy_from_device(first_logits.data(), **lb_or, 0, static_cast<std::size_t>(V) * sizeof(float)))) return st;
        if (cfg_.final_logit_softcapping > 0.0f) {
            const float cap = cfg_.final_logit_softcapping;
            const float inv = 1.0f / cap;
            for (float& x : first_logits) x = cap * std::tanh(x * inv);
        }
        anchor = sampler.sample(first_logits);
    }

    stats_.prompt_tokens += static_cast<uint64_t>(prompt_tokens.size());
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    generated.push_back(anchor);
    ++stats_.generated_tokens;
    if (on_token) on_token(anchor);
    if (cfg_.is_eos_token(anchor) || generated.size() >= max_new_tokens) {
        return generated;
    }

    const uint32_t s_phys = kv_cache_.phys_layer(g4_asst_->last_sliding_trunk_layer());
    const uint32_t f_phys = kv_cache_.phys_layer(g4_asst_->last_full_trunk_layer());
    Device* s_kv_dev = (s_phys < layers_.size()) ? layers_[s_phys].attn_dev : nullptr;
    Device* f_kv_dev = (f_phys < layers_.size()) ? layers_[f_phys].attn_dev : nullptr;

    auto lookup_scaled_emb = [&](int32_t tok, float* dst) -> Status {
        Status r = lookup_raw_embedding_host(tok, dst);
        if (!r) return r;
        if (cfg_.embedding_scale != 1.0f) {
            const float sc = cfg_.embedding_scale;
            for (uint32_t d = 0u; d < H; ++d) dst[d] *= sc;
        }
        return Status::ok();
    };

    auto softmax_temp = [](const float* logits, uint32_t n, float temp, float softcap, std::vector<float>& probs) {
        probs.resize(n);
        const float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
        float mx = -std::numeric_limits<float>::infinity();
        if (softcap > 0.0f) {
            const float inv_c = 1.0f / softcap;
            for (uint32_t i = 0u; i < n; ++i) {
                const float v = softcap * std::tanh(logits[i] * inv_c) * inv_t;
                probs[i] = v;
                if (v > mx) mx = v;
            }
        } else {
            for (uint32_t i = 0u; i < n; ++i) {
                const float v = logits[i] * inv_t;
                probs[i] = v;
                if (v > mx) mx = v;
            }
        }
        double sum = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            const float e = std::exp(probs[i] - mx);
            probs[i] = e;
            sum += e;
        }
        const float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        for (uint32_t i = 0u; i < n; ++i) probs[i] *= inv_s;
    };

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    const auto td0 = std::chrono::steady_clock::now();
    std::vector<int32_t> verify_tokens;
    std::vector<std::vector<float>> draft_logits;
    std::vector<float> p_target, p_draft;

    while (generated.size() < max_new_tokens) {
        if (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed)) break;
        const uint32_t rem_gen = static_cast<uint32_t>(max_new_tokens - generated.size());
        const uint32_t rem_kv = (pos < kv_cache_.max_seq_len()) ? (kv_cache_.max_seq_len() - pos) : 0u;
        if (rem_kv == 0u) break;

        const uint32_t K = std::min<uint32_t>(g4_asst_k_, std::min<uint32_t>(rem_gen > 1u ? (rem_gen - 1u) : 0u, rem_kv > 1u ? (rem_kv - 1u) : 0u));
        if (K == 0u) {
            int32_t one[1] = {anchor};
            auto l_or = forward(one, pos);
            if (!l_or) return l_or.status();
            anchor = sampler.sample(*l_or);
            ++pos;
            generated.push_back(anchor);
            ++stats_.generated_tokens;
            if (on_token) on_token(anchor);
            if (cfg_.is_eos_token(anchor)) break;
            continue;
        }

        auto draft_or = g4_asst_->draft_tokens(
            anchor, last_h_norm.data(), pos - 1u, pos, K, lookup_scaled_emb,
            kv_cache_, s_kv_dev, f_kv_dev,
            greedy ? nullptr : &draft_logits,
            greedy ? std::function<int32_t(const std::vector<float>&)>{}
                   : std::function<int32_t(const std::vector<float>&)>([&](const std::vector<float>& dl) {
                         return sampler.sample(dl);
                     }));
        if (!draft_or) return draft_or.status();
        const auto& draft = *draft_or;

        const uint32_t B = K + 1u;
        verify_tokens.resize(B);
        verify_tokens[0] = anchor;
        for (uint32_t i = 0u; i < K; ++i) verify_tokens[i + 1u] = draft[i];

        const auto tv0 = std::chrono::steady_clock::now();
        auto tr_or = forward_trunk(verify_tokens, pos);
        if (!tr_or) return tr_or.status();
        BufferPtr fn_buf;
        BufferPtr lg_buf;
        Status st = run_norm_and_lm(tr_or->first, tr_or->second, B, fn_buf, lg_buf);
        if (!st) return st;

        uint32_t accepted = 0u;
        int32_t next_anchor = 0;

        if (greedy) {
            Stream& ls = ldev.default_stream();
            auto pred_or = ldev.op_argmax_rows(ls, *lg_buf, B, V);
            std::vector<int32_t> pred;
            if (pred_or) {
                pred = std::move(*pred_or);
            } else {
                std::vector<float> flat(static_cast<std::size_t>(B) * V);
                if (!(st = ldev.copy_from_device(flat.data(), *lg_buf, 0, flat.size() * sizeof(float)))) return st;
                pred.resize(B, 0);
                for (uint32_t t = 0u; t < B; ++t) {
                    const float* row = flat.data() + static_cast<std::size_t>(t) * V;
                    int32_t bi = 0;
                    float bv = -std::numeric_limits<float>::infinity();
                    for (uint32_t v = 0u; v < V; ++v) {
                        if (row[v] > bv) { bv = row[v]; bi = static_cast<int32_t>(v); }
                    }
                    pred[t] = bi;
                }
            }
            while (accepted < K && pred[accepted] == draft[accepted]) ++accepted;
            next_anchor = pred[accepted];
        } else {
            std::vector<float> flat(static_cast<std::size_t>(B) * V);
            if (!(st = ldev.copy_from_device(flat.data(), *lg_buf, 0, flat.size() * sizeof(float)))) return st;
            bool rejected = false;
            for (uint32_t i = 0u; i < K; ++i) {
                const float* row = flat.data() + static_cast<std::size_t>(i) * V;
                softmax_temp(row, V, sampler_cfg.temperature, cfg_.final_logit_softcapping, p_target);
                softmax_temp(draft_logits[i].data(), V, sampler_cfg.temperature, 0.0f, p_draft);
                const int32_t dt = draft[i];
                const float pt = (dt >= 0 && static_cast<uint32_t>(dt) < V) ? p_target[dt] : 0.0f;
                const float pd = (dt >= 0 && static_cast<uint32_t>(dt) < V) ? p_draft[dt] : 0.0f;
                if (pd > 0.0f && u01(rng) <= std::min(1.0f, pt / pd)) {
                    ++accepted;
                } else {
                    double rsum = 0.0;
                    for (uint32_t v = 0u; v < V; ++v) {
                        const float diff = std::max(0.0f, p_target[v] - p_draft[v]);
                        p_target[v] = diff;
                        rsum += diff;
                    }
                    if (rsum > 1e-12) {
                        double r = static_cast<double>(u01(rng)) * rsum;
                        int32_t pick = 0;
                        for (uint32_t v = 0u; v < V; ++v) {
                            r -= p_target[v];
                            if (r <= 0.0) { pick = static_cast<int32_t>(v); break; }
                        }
                        next_anchor = pick;
                    } else {
                        std::vector<float> row_v(row, row + V);
                        next_anchor = sampler.sample(row_v);
                    }
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const float* row = flat.data() + static_cast<std::size_t>(K) * V;
                std::vector<float> row_v(row, row + V);
                if (cfg_.final_logit_softcapping > 0.0f) {
                    const float cap = cfg_.final_logit_softcapping;
                    const float inv = 1.0f / cap;
                    for (float& x : row_v) x = cap * std::tanh(x * inv);
                }
                next_anchor = sampler.sample(row_v);
            }
        }

        // Save post-final-norm hidden state for row `accepted` (position pos + accepted) for next draft round!
        const std::size_t row_bytes = static_cast<std::size_t>(H) * sizeof(float);
        if (!(st = ldev.copy_from_device(last_h_norm.data(), *fn_buf,
                                         static_cast<std::size_t>(accepted) * row_bytes, row_bytes))) {
            return st;
        }
        gstats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        ++gstats.steps;
        gstats.proposed += K;
        gstats.accepted += accepted;

        pos += 1u + accepted;
        kv_cache_.truncate(pos);

        bool hit_eos = false;
        for (uint32_t i = 0u; i < accepted && generated.size() < max_new_tokens; ++i) {
            generated.push_back(draft[i]);
            ++stats_.generated_tokens;
            if (on_token) on_token(draft[i]);
            if (cfg_.is_eos_token(draft[i])) { hit_eos = true; break; }
        }
        if (hit_eos || generated.size() >= max_new_tokens) break;

        anchor = next_anchor;
        generated.push_back(anchor);
        ++stats_.generated_tokens;
        if (on_token) on_token(anchor);
        if (cfg_.is_eos_token(anchor)) break;
    }

    stats_.decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    return generated;
}

StatusOr<std::vector<int32_t>> TransformerModel::generate_dflash2(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    reset_kv();
    dflash2_->reset_kv();
    dflash2_->reset_stats();
    Sampler sampler(sampler_cfg);
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    stats_.generated_tokens = 0u;

    const auto& dfcfg = dflash2_->config();
    const uint32_t B = dfcfg.block_size;
    const uint32_t S = dfcfg.draft_steps();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t W = dfcfg.sliding_window;
    const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());
    const uint32_t tap_global_start = (P > W) ? (P - W) : 0u;

    static const bool df_emb_norm = []() {
        const char* v = std::getenv("SI_DFLASH2_EMBED_NORM");
        return v && v[0] == '1';
    }();
    static const bool prof_df = []() {
        const char* v = std::getenv("SI_PROFILE_DFLASH");
        return v && v[0] == '1';
    }();

    Timer t_prefill;
    Status st = Status::ok();
    std::vector<float> first_logits;
    const uint64_t free_vram_pre = plan_.lm_head_device ? plan_.lm_head_device->query_free_mem_bytes() : 0u;
    const uint32_t max_nontap_chunk = (free_vram_pre > 0u && free_vram_pre < (256ULL << 20)) ? 128u
                                    : (free_vram_pre > 0u && free_vram_pre < (512ULL << 20)) ? 256u
                                    : (free_vram_pre > 0u && free_vram_pre < (1024ULL << 20)) ? 512u
                                    : 1024u;
    const uint32_t max_tap_chunk = (free_vram_pre > 0u && free_vram_pre < (256ULL << 20)) ? 64u : 256u;
    auto trim_lsc_above = [&](uint32_t keep_rows) {
        if (!plan_.lm_head_device) return;
        auto& lsc_pre = scratch_for(*plan_.lm_head_device);
        const std::size_t keep_h  = static_cast<std::size_t>(keep_rows) * H * sizeof(float);
        const std::size_t keep_ff = static_cast<std::size_t>(keep_rows) * cfg_.intermediate_size * sizeof(float);
        auto trim_buf = [](BufferPtr& bp, std::size_t lim) {
            if (bp && bp->size_bytes() > lim) bp.reset();
        };
        trim_buf(lsc_pre.h_a, keep_h); trim_buf(lsc_pre.h_b, keep_h);
        trim_buf(lsc_pre.norm, keep_h); trim_buf(lsc_pre.proj_out, keep_h); trim_buf(lsc_pre.post_norm, keep_h);
        trim_buf(lsc_pre.qg, keep_h); trim_buf(lsc_pre.q, keep_h); trim_buf(lsc_pre.q_gate, keep_h);
        trim_buf(lsc_pre.k, keep_h); trim_buf(lsc_pre.v, keep_h); trim_buf(lsc_pre.attn_out, keep_h);
        trim_buf(lsc_pre.gate, keep_ff); trim_buf(lsc_pre.up, keep_ff);
        trim_buf(lsc_pre.act, keep_ff); trim_buf(lsc_pre.down, keep_h);
    };
    bool trimmed_for_tap = false;
    uint32_t off = 0u;
    while (off < P) {
        const bool in_tap_tail = (off >= tap_global_start);
        uint32_t chunk = 0u;
        if (!in_tap_tail) {
            chunk = std::min<uint32_t>(max_nontap_chunk, tap_global_start - off);
            dflash2_tap_active_ = false;
        } else {
            if (!trimmed_for_tap && max_tap_chunk < max_nontap_chunk) {
                trim_lsc_above(max_tap_chunk);
                if (plan_.lm_head_device) plan_.lm_head_device->trim_prefill_scratch();
                trimmed_for_tap = true;
            }
            chunk = std::min<uint32_t>(max_tap_chunk, P - off);
            if (!(st = dflash2_->ensure_tap_buffer(chunk))) return st;
            dflash2_tap_active_ = true;
            dflash2_tap_row_start_ = 0u;
        }
        const bool is_last = (off + chunk == P);
        if (is_last) {
            auto logits_or = forward(prompt_tokens.subspan(off, chunk), off);
            dflash2_tap_active_ = false;
            if (!logits_or) return logits_or.status();
            first_logits = std::move(*logits_or);
        } else {
            auto tr_or = forward_trunk(prompt_tokens.subspan(off, chunk), off);
            dflash2_tap_active_ = false;
            if (!tr_or) return tr_or.status();
        }
        if (in_tap_tail) {
            if (!(st = dflash2_->run_context_pass(chunk, off))) return st;
        }
        off += chunk;
    }
    trim_lsc_above(B * 2u);
    dflash2_->trim_prefill_scratch();
    if (plan_.lm_head_device) plan_.lm_head_device->trim_prefill_scratch();
    stats_.prefill_ms = t_prefill.elapsed_ms();

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    uint32_t pos = P;

    Timer t_decode;
    int32_t anchor = sampler.sample(first_logits);
    generated.push_back(anchor);
    ++stats_.generated_tokens;
    if (on_token) on_token(anchor);
    if (cfg_.is_eos_token(anchor) || generated.size() >= max_new_tokens ||
        (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed))) {
        stats_.decode_ms = t_decode.elapsed_ms();
        return generated;
    }

    std::vector<float> block_emb(static_cast<std::size_t>(B) * H, 0.0f);
    for (uint32_t r = 1u; r < B; ++r) {
        std::memcpy(block_emb.data() + static_cast<std::size_t>(r) * H,
                    dflash2_mask_emb_.data(), static_cast<std::size_t>(H) * sizeof(float));
    }

    Device& ldev = *plan_.lm_head_device;
    auto& lsc = scratch_for(ldev);
    auto logits_buf_or = ensure_scratch(ldev, lsc.logits, static_cast<std::size_t>(B) * cfg_.vocab_size * sizeof(float));
    if (!logits_buf_or) return logits_buf_or.status();
    if (!(st = dflash2_->ensure_tap_buffer(B))) return st;

    const bool greedy = (sampler_cfg.temperature <= 0.0f);
    std::vector<int32_t> verify_tokens(B, 0);
    std::vector<Device::LogitFilterRow> lf_rows(B);
    std::vector<std::pair<int32_t, float>> row_cands;
    row_cands.reserve(Device::LogitFilterRow::kCap);
    std::vector<float> fallback_row_logits;

    auto run_verify_trunk_and_lm = [&](std::span<const int32_t> vtoks, uint32_t vpos) -> Status {
        auto trunk_or = forward_trunk(vtoks, vpos);
        if (!trunk_or) return trunk_or.status();
        Device* cur_dev = trunk_or->first;
        BufferPtr h_buf = std::move(trunk_or->second);
        const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
        const std::size_t all_in_bytes = static_cast<std::size_t>(B) * stream_dim * sizeof(float);
        const std::size_t all_h_bytes = static_cast<std::size_t>(B) * H * sizeof(float);
        Stream& ls = ldev.default_stream();
        Buffer* norm_in = h_buf.get();
        Status r = Status::ok();
        if (cur_dev != &ldev) {
            auto all_h_or = ensure_scratch(ldev, lsc.lm_h, all_in_bytes);
            if (!all_h_or) return all_h_or.status();
            if (!(r = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, all_in_bytes))) return r;
            norm_in = all_h_or->get();
        }
        auto fn_or = ensure_scratch(ldev, lsc.lm_norm, all_h_bytes);
        if (!fn_or) return fn_or.status();
        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(r = run_static_hc_read(ldev, *norm_in, *hc_head_read_.buf, *output_norm_.buf, **fn_or, B))) return r;
        } else if (cfg_.is_hc()) {
            if (!(r = run_hc_read(ldev, *norm_in, output_hc_, **fn_or, nullptr, B))) return r;
        } else {
            if (!(r = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **fn_or,
                                      {.rows = B, .cols = H, .eps = cfg_.rms_norm_eps,
                                       .add_one = cfg_.final_norm_add_one}))) return r;
        }
        const std::size_t total_logits = static_cast<std::size_t>(B) * cfg_.vocab_size;
        auto lb_or = ensure_scratch(ldev, lsc.logits, total_logits * sizeof(float));
        if (!lb_or) return lb_or.status();
        return ldev.op_gemm(ls, **fn_or, *lm_head_.buf, **lb_or,
                            {.M = B, .N = cfg_.vocab_size, .K = H, .trans_b = true,
                             .alpha = lm_head_.tensor_scale * cfg_.output_multiplier,
                             .b_dtype = lm_head_.dtype});
    };

    auto run_verify_logits = [&](std::span<const int32_t> vtoks, uint32_t vpos) -> Status {
        dflash2_tap_active_ = true;
        dflash2_tap_row_start_ = 0u;
        Status est = run_verify_trunk_and_lm(vtoks, vpos);
        dflash2_tap_active_ = false;
        return est;
    };

    // Single-GPU CUDA Graph capture/replay (slot 1) for DFlash2 M=B verify (eliminates ~420 kernel launches/step!).
    constexpr uint32_t kDFlashVerifyGraphSlot = 1u;
    static const bool disable_df_graph = []() {
        const char* g = std::getenv("SI_NO_GRAPH");
        const char* d = std::getenv("SI_NO_DFLASH_GRAPH");
        return (g && g[0] == '1') || (d && d[0] == '1');
    }();
    const bool can_graph_verify =
        single_gpu_graph_eligible_ && !disable_df_graph &&
        (plan_.lm_head_device == plan_.embed_device) &&
        !cfg_.is_hc() && cfg_.ple_embed_dim == 0u;
    int vg_state = 0; // 0=cold, 1=warmed, 2=captured, 3=disabled
    bool vg_has_batched_argmax = false;
    BufferPtr vg_ids_pin;
    BufferPtr vg_emb_pin;
    if (can_graph_verify) {
        ldev.invalidate_decode_graph(kDFlashVerifyGraphSlot);
        if (host_tok_embd_.valid()) {
            auto pm = ldev.allocate(static_cast<std::size_t>(B) * H * sizeof(float), MemDomain::HostPinned);
            if (pm && (*pm)->host_ptr()) vg_emb_pin = std::move(*pm);
        } else {
            auto pm = ldev.allocate(static_cast<std::size_t>(B) * sizeof(int32_t), MemDomain::HostPinned);
            if (pm && (*pm)->host_ptr()) vg_ids_pin = std::move(*pm);
        }
    }
    auto pre_upload_df_ids = [&](std::span<const int32_t> vtoks) -> Status {
        auto& esc = scratch_for(ldev);
        if (host_tok_embd_.valid()) {
            const std::size_t hb = vtoks.size() * H * sizeof(float);
            auto h_or = ensure_scratch(ldev, esc.h_a, hb);
            if (!h_or) return h_or.status();
            const bool use_pin = vg_emb_pin && vg_emb_pin->host_ptr() && vg_emb_pin->size_bytes() >= hb;
            std::vector<float> tmp_emb;
            float* dst_base = use_pin ? static_cast<float*>(vg_emb_pin->host_ptr())
                                      : (tmp_emb.assign(vtoks.size() * H, 0.0f), tmp_emb.data());
            if (use_pin) std::memset(dst_base, 0, hb);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
            for (std::size_t t = 0; t < vtoks.size(); ++t) {
                const int32_t tid = vtoks[t];
                float* dst = dst_base + t * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    if (escale != 1.0f) {
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                    }
                    if (cfg_.embed_norm) {
                        float ss = 0.0f;
                        for (uint32_t d = 0u; d < H; ++d) ss += dst[d] * dst[d];
                        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= inv_rms;
                    }
                }
            }
            if (use_pin) {
                return ldev.copy_to_device_async(ldev.default_stream(), **h_or, 0, dst_base, hb);
            }
            return ldev.copy_to_device(**h_or, 0, dst_base, hb);
        }
        auto ids_or = ensure_scratch(ldev, esc.ids, vtoks.size() * sizeof(int32_t));
        if (!ids_or) return ids_or.status();
        const std::size_t nb = vtoks.size() * sizeof(int32_t);
        if (vg_ids_pin && vg_ids_pin->host_ptr() && vg_ids_pin->size_bytes() >= nb) {
            std::memcpy(vg_ids_pin->host_ptr(), vtoks.data(), nb);
            return ldev.copy_to_device_async(ldev.default_stream(), **ids_or, 0, vg_ids_pin->host_ptr(), nb);
        }
        return ldev.copy_to_device(**ids_or, 0, vtoks.data(), nb);
    };

    while (generated.size() < max_new_tokens) {
        if (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed)) break;

        if (pos + B > kv_cache_.max_seq_len()) {
            int32_t one[1] = {anchor};
            auto l_or = forward(one, pos);
            if (!l_or) return l_or.status();
            anchor = sampler.sample(*l_or);
            ++pos;
            generated.push_back(anchor);
            ++stats_.generated_tokens;
            if (on_token) on_token(anchor);
            if (cfg_.is_eos_token(anchor)) break;
            continue;
        }

        if (!(st = lookup_raw_embedding_host(anchor, block_emb.data()))) return st;
        if (dfcfg.input_embedding_scale != 1.0f) {
            const float sc = dfcfg.input_embedding_scale;
            for (uint32_t d = 0u; d < H; ++d) block_emb[d] *= sc;
        }
        if (df_emb_norm) {
            float ss = 0.0f;
            for (uint32_t d = 0u; d < H; ++d) ss += block_emb[d] * block_emb[d];
            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
            for (uint32_t d = 0u; d < H; ++d) block_emb[d] *= inv_rms;
        }

        auto draft_or = dflash2_->draft_block(anchor, pos, block_emb.data(),
                                              *lm_head_.buf, lm_head_.dtype,
                                              **logits_buf_or, lm_head_.tensor_scale * cfg_.output_multiplier);
        if (!draft_or) return draft_or.status();
        const auto& draft = *draft_or;

        verify_tokens[0] = anchor;
        for (uint32_t i = 0u; i < S; ++i) verify_tokens[i + 1u] = draft[i];

        const auto tv0 = std::chrono::steady_clock::now();
        bool ran_verify_graph = false;
        if (can_graph_verify && vg_state == 2) {
            if (!(st = kv_cache_.ensure_blocks_for(pos + B))) return st;
            if (!(st = pre_upload_df_ids(verify_tokens))) return st;
            if (ldev.launch_decode_graph(pos, kDFlashVerifyGraphSlot).is_ok()) {
                kv_cache_.advance(B);
                ran_verify_graph = true;
            } else {
                vg_state = 1;
                vg_has_batched_argmax = false;
            }
        }
        if (!ran_verify_graph && can_graph_verify && vg_state == 1) {
            if (!(st = kv_cache_.ensure_blocks_for(kv_cache_.max_seq_len()))) return st;
            if (!(st = pre_upload_df_ids(verify_tokens))) return st;
            if (ldev.begin_decode_graph_capture(pos, kDFlashVerifyGraphSlot).is_ok()) {
                pre_uploaded_decode_ = true;
                Status cap_st = run_verify_logits(verify_tokens, pos);
                bool argmax_ok = false;
                if (cap_st.is_ok() && greedy) {
                    argmax_ok = ldev.op_argmax_batch_launch(ldev.default_stream(), *lsc.logits, B, cfg_.vocab_size).is_ok();
                }
                pre_uploaded_decode_ = false;
                Status end_st = ldev.end_decode_graph_capture(kDFlashVerifyGraphSlot);
                if (cap_st.is_ok() && end_st.is_ok()) {
                    vg_state = 2;
                    vg_has_batched_argmax = argmax_ok;
                    SI_LOG_INFO("DFlash2 Verify CUDA graph captured (slot=%u, B=%u, pos=%u, argmax=%d)",
                                kDFlashVerifyGraphSlot, B, pos, argmax_ok ? 1 : 0);
                    if (!(st = ldev.launch_decode_graph(pos, kDFlashVerifyGraphSlot))) return st;
                    ran_verify_graph = true;
                } else {
                    vg_state = 3;
                    vg_has_batched_argmax = false;
                    ldev.invalidate_decode_graph(kDFlashVerifyGraphSlot);
                    SI_LOG_DEBUG("DFlash2 Verify CUDA graph capture skipped: %s / %s",
                                 cap_st.to_string().c_str(), end_st.to_string().c_str());
                    if (cap_st.is_ok()) kv_cache_.truncate(pos);
                }
            } else {
                vg_state = 3;
            }
        }
        if (!ran_verify_graph) {
            if (can_graph_verify && vg_state == 0) {
                if (!(st = pre_upload_df_ids(verify_tokens))) return st;
                pre_uploaded_decode_ = true;
                st = run_verify_logits(verify_tokens, pos);
                pre_uploaded_decode_ = false;
                if (!st) return st;
                vg_state = 1;
            } else {
                if (!(st = run_verify_logits(verify_tokens, pos))) return st;
            }
        }
        uint32_t accepted = 0u;
        int32_t next_anchor = 0;

        if (greedy) {
            Stream& ls = ldev.default_stream();
            std::vector<int32_t> pred;
            if (ran_verify_graph && vg_has_batched_argmax) {
                pred.resize(B, 0);
                if (!ldev.read_argmax_results(ls, pred.data(), B).is_ok()) {
                    pred.clear();
                }
            }
            if (pred.empty()) {
                auto pred_or = ldev.op_argmax_rows(ls, *lsc.logits, B, cfg_.vocab_size);
                if (pred_or) pred = std::move(*pred_or);
            }
            if (!pred.empty()) {
            } else {
                const std::size_t total_logits = static_cast<std::size_t>(B) * cfg_.vocab_size;
                std::vector<float> flat(total_logits);
                if (!(st = ldev.copy_from_device(flat.data(), *lsc.logits, 0, total_logits * sizeof(float)))) return st;
                pred.resize(B, 0);
                for (uint32_t t = 0u; t < B; ++t) {
                    const float* row = flat.data() + static_cast<std::size_t>(t) * cfg_.vocab_size;
                    int32_t bi = 0;
                    float bv = -std::numeric_limits<float>::infinity();
                    for (uint32_t v = 0u; v < cfg_.vocab_size; ++v) {
                        if (row[v] > bv) { bv = row[v]; bi = static_cast<int32_t>(v); }
                    }
                    pred[t] = bi;
                }
            }
            while (accepted < S && pred[accepted] == draft[accepted]) ++accepted;
            next_anchor = pred[accepted];
        } else {
            Stream& ls = ldev.default_stream();
            const float softcap = cfg_.final_logit_softcapping;
            const auto& scfg = sampler.config();
            const float temp = scfg.temperature;
            const float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
            const float tail_delta = 16.5f * temp;
            float keep_delta = tail_delta;
            if (scfg.min_p > 0.0f) {
                keep_delta = std::min(tail_delta, -temp * std::log(scfg.min_p) + 1e-3f);
            } else if (scfg.top_k > 0u) {
                keep_delta = std::min(tail_delta, 8.0f * temp);
            }

            bool gpu_filtered = false;
            if (B <= 16u && temp > 1e-6f) {
                Status fl = ldev.op_logit_filter_batch_launch(
                    ls, *lsc.logits, B, cfg_.vocab_size, inv_t, keep_delta, tail_delta, softcap);
                if (fl && ldev.op_logit_filter_batch_read(ls, B, lf_rows.data()).is_ok()) {
                    gpu_filtered = true;
                }
            }

            bool rejected = false;
            for (uint32_t i = 0u; i <= S; ++i) {
                bool row_ok = false;
                if (gpu_filtered) {
                    const auto& f = lf_rows[i];
                    if (f.count > 0u && f.count <= Device::LogitFilterRow::kCap &&
                        std::isfinite(f.max_val) && f.max_val > -3.0e+38f && f.sum_exp > 0.0f) {
                        const bool enough = (scfg.min_p > 0.0f) || (scfg.top_k == 0u) || (f.count >= scfg.top_k);
                        if (enough) {
                            row_cands.clear();
                            for (uint32_t k = 0u; k < f.count; ++k) {
                                row_cands.emplace_back(f.ids[k], f.vals[k]);
                            }
                            row_ok = true;
                            if (i < S) {
                                auto [ok, tok] = sampler.verify_speculative_from_candidates(
                                    row_cands, f.max_val, f.sum_exp, draft[i]);
                                if (ok) {
                                    ++accepted;
                                } else {
                                    next_anchor = tok;
                                    rejected = true;
                                    break;
                                }
                            } else {
                                next_anchor = sampler.sample_from_candidates(row_cands, f.max_val, f.sum_exp);
                            }
                        }
                    }
                }
                if (!row_ok) {
                    if (fallback_row_logits.size() != cfg_.vocab_size) {
                        fallback_row_logits.resize(cfg_.vocab_size);
                    }
                    const std::size_t row_off = static_cast<std::size_t>(i) * cfg_.vocab_size * sizeof(float);
                    if (!(st = ldev.copy_from_device(fallback_row_logits.data(), *lsc.logits,
                                                     row_off, static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float)))) {
                        return st;
                    }
                    if (softcap > 0.0f) {
                        for (float& v : fallback_row_logits) v = softcap * std::tanh(v / softcap);
                    }
                    if (i < S) {
                        auto [ok, tok] = sampler.verify_speculative_token(fallback_row_logits, draft[i]);
                        if (ok) {
                            ++accepted;
                        } else {
                            next_anchor = tok;
                            rejected = true;
                            break;
                        }
                    } else {
                        next_anchor = sampler.sample(fallback_row_logits);
                    }
                }
            }
            (void)rejected;
        }
        if (prof_df) {
            dflash2_->stats().verify_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        }

        auto& ds = dflash2_->stats();
        ++ds.steps;
        ds.proposed += S;
        ds.accepted += accepted;
        ++ds.bonus;

        const uint32_t n_commit = accepted + 1u;
        truncate_kv(pos + n_commit);

        bool done = false;
        for (uint32_t i = 0u; i < accepted && generated.size() < max_new_tokens; ++i) {
            const int32_t tok = draft[i];
            generated.push_back(tok);
            ++stats_.generated_tokens;
            if (on_token) on_token(tok);
            if (cfg_.is_eos_token(tok)) { done = true; break; }
            if (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed)) { done = true; break; }
        }
        if (!done && generated.size() < max_new_tokens) {
            generated.push_back(next_anchor);
            ++stats_.generated_tokens;
            if (on_token) on_token(next_anchor);
            if (cfg_.is_eos_token(next_anchor)) done = true;
        }
        if (done || generated.size() >= max_new_tokens) break;

        if (!(st = dflash2_->run_context_pass(n_commit, pos))) return st;
        pos += n_commit;
        anchor = next_anchor;
    }

    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}

} // namespace si
