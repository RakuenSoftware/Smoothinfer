#include "arch/transformer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "comm/transfer.h"
#include "core/log.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "model/mmap_file.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

uint64_t dtype_to_quant_bit(DType dt) noexcept {
    switch (dt) {
        case DType::F32:      return QuantBit::F32;
        case DType::F16:      return QuantBit::F16;
        case DType::BF16:     return QuantBit::BF16;
        case DType::FP8_E4M3: return QuantBit::FP8_E4M3;
        case DType::I8:       return QuantBit::I8;
        case DType::Q4_0:     return QuantBit::Q4_0;
        case DType::Q4_1:     return QuantBit::Q4_1;
        case DType::Q5_0:     return QuantBit::Q5_0;
        case DType::Q5_1:     return QuantBit::Q5_1;
        case DType::Q8_0:     return QuantBit::Q8_0;
        case DType::Q2_K:     return QuantBit::Q2_K;
        case DType::Q3_K:     return QuantBit::Q3_K;
        case DType::Q4_K:     return QuantBit::Q4_K;
        case DType::Q5_K:     return QuantBit::Q5_K;
        case DType::Q6_K:     return QuantBit::Q6_K;
        case DType::IQ4_NL:   return QuantBit::IQ4_NL;
        case DType::IQ4_XS:   return QuantBit::IQ4_XS;
        case DType::IQ2_XXS:  return QuantBit::IQ2_XXS;
        case DType::IQ2_XS:   return QuantBit::IQ2_XS;
        case DType::IQ2_S:    return QuantBit::IQ2_S;
        case DType::IQ3_XXS:  return QuantBit::IQ3_XXS;
        case DType::IQ3_S:    return QuantBit::IQ3_S;
        case DType::IQ1_S:    return QuantBit::IQ1_S;
        case DType::IQ1_M:    return QuantBit::IQ1_M;
        case DType::MXFP4:    return QuantBit::MXFP4;
        default:              return QuantBit::None;
    }
}

const WeightTensor* find_any(const ModelArchive& ar, std::initializer_list<std::string> names) {
    for (const auto& n : names) {
        if (const auto* t = ar.find_tensor(n)) return t;
    }
    return nullptr;
}

StatusOr<WeightBuf> upload_raw_slice(Device& dev, DType src_dt, const void* src_data,
                                     uint64_t rows, uint64_t cols, bool force_f32) {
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
        const std::size_t nbytes = static_cast<std::size_t>(rows) *
                                   dtype_nbytes(src_dt, static_cast<std::size_t>(cols));
        auto buf_or = dev.allocate(nbytes, MemDomain::DeviceLocal);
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

StatusOr<WeightBuf> upload_tensor(Device& dev, const WeightTensor& wt, bool force_f32) {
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
    return upload_raw_slice(dev, wt.dtype, wt.data, rows, cols, force_f32);
}

// Slices rows [row_start .. row_start + row_count) from a 2D [total_rows, cols] tensor.
StatusOr<WeightBuf> upload_row_slice(Device& dev, const WeightTensor& wt,
                                     uint64_t row_start, uint64_t row_count, bool force_f32) {
    const uint64_t cols = (wt.shape.size() >= 2) ? static_cast<uint64_t>(wt.shape.back()) : 1;
    const std::size_t row_bytes = dtype_nbytes(wt.dtype, static_cast<std::size_t>(cols));
    const auto* base = static_cast<const uint8_t*>(wt.data) + row_start * row_bytes;
    return upload_raw_slice(dev, wt.dtype, base, row_count, cols, force_f32);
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
        const std::size_t col_byte_off = (col_start / blk_el) * blk_sz;
        std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * dst_row_bytes);
        const auto* src_bytes = static_cast<const uint8_t*>(wt.data);
        for (uint64_t r = 0; r < rows; ++r) {
            std::memcpy(packed.data() + r * dst_row_bytes,
                        src_bytes + r * src_row_bytes + col_byte_off, dst_row_bytes);
        }
        return upload_raw_slice(dev, wt.dtype, packed.data(), rows, col_count, false);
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
    return upload_raw_slice(dev, DType::F32, sliced.data(), rows, col_count, false);
}

StatusOr<WeightBuf> upload_tensor_with_npu_dmabuf(Device& gpu_dev, Device* npu_dev,
                                                  const WeightTensor& wt,
                                                  uint64_t& shared_counter) {
    if (!npu_dev || npu_dev == &gpu_dev) {
        return upload_tensor(gpu_dev, wt, false);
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
                        .npu_device = npu_dev,
                        .npu_buf = std::move(*npu_bo_or),
                        .lora_target = {},
                    };
                }
            }
        }
    }

    // Fallback if DMA-BUF import is unavailable on this driver: upload separate handles.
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

Status TransformerModel::run_linear(Device& gpu_dev, Device* npu_dev, uint32_t npu_thresh,
                                    const Buffer& a, const WeightBuf& w, Buffer& c,
                                    uint32_t M, uint32_t N, uint32_t K) {
    Status st;
    if (npu_dev && w.npu_buf && M >= npu_thresh) {
        // Hybrid NPU-Prefill path: stage activation into NPU SHMEM/DMA-BUF (zero-copy memcpy on UMA),
        // execute tiled GEMM on NPU, and hand result back to GPU!
        const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
        const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
        auto npu_a = npu_dev->allocate(a_bytes, MemDomain::DmaBuf);
        auto npu_c = npu_dev->allocate(c_bytes, MemDomain::DmaBuf);
        if (npu_a && npu_c) {
            st = transfer_buffer(gpu_dev, a, 0, *npu_dev, **npu_a, 0, a_bytes);
            if (!st) return st;
            st = npu_dev->op_gemm(npu_dev->default_stream(), **npu_a, *w.npu_buf, **npu_c,
                                  {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = w.dtype});
            if (!st) return st;
            ++stats_.npu_gemm_dispatches;
            st = transfer_buffer(*npu_dev, **npu_c, 0, gpu_dev, c, 0, c_bytes);
        } else {
            st = gpu_dev.op_gemm(gpu_dev.default_stream(), a, *w.buf, c,
                                 {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = w.dtype});
        }
    } else {
        st = gpu_dev.op_gemm(gpu_dev.default_stream(), a, *w.buf, c,
                             {.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = w.dtype});
    }
    if (!st) return st;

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
    const WeightTensor* emb_wt = find_any(archive, {"token_embd.weight", "model.embed_tokens.weight"});
    if (!emb_wt) return Status::not_found("Missing token embedding weight tensor");

    auto retain_mmap_view = [&](const WeightTensor& wt, PleTableView& out_view) -> bool {
        if (!wt.data || wt.shape.size() < 2) return false;
        const auto* ptr = static_cast<const uint8_t*>(wt.data);
        for (const auto& mm : archive.mapped_files) {
            const uint8_t* base = mm.data();
            if (ptr >= base && ptr < base + mm.size()) {
                const std::size_t rel = static_cast<std::size_t>(ptr - base);
                auto reopened = MmapFile::open(mm.path());
                if (!reopened) return false;
                model->host_mmaps_.push_back(std::move(*reopened));
                const uint32_t rdim = static_cast<uint32_t>(wt.shape.back());
                uint64_t nrows = 1;
                for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
                    nrows *= static_cast<uint64_t>(wt.shape[i]);
                }
                out_view.data = model->host_mmaps_.back().data() + rel;
                out_view.dtype = wt.dtype;
                out_view.num_rows = nrows;
                out_view.row_dim = rdim;
                out_view.row_bytes = dtype_nbytes(wt.dtype, rdim);
                return true;
            }
        }
        return false;
    };

    const bool keep_emb_on_host =
        cfg.is_hc() &&
        plan.embed_device->info().kind != DeviceKind::Cpu &&
        emb_wt->nbytes >= (256ULL * 1024ULL * 1024ULL) &&
        plan.embed_device->info().mem_total_bytes > 0 &&
        plan.embed_device->info().mem_total_bytes <= (20ULL * 1024ULL * 1024ULL * 1024ULL);

    if (keep_emb_on_host && retain_mmap_view(*emb_wt, model->host_tok_embd_)) {
        SI_LOG_INFO("Keeping token_embd.weight (%.1f MiB) zero-copy host-mmap'd to maximize GPU VRAM",
                    static_cast<double>(emb_wt->nbytes) / (1024.0 * 1024.0));
    } else {
        auto emb_or = upload_tensor(*plan.embed_device, *emb_wt, false);
        if (!emb_or) return emb_or.status();
        model->token_embd_ = std::move(*emb_or);
    }

    // 1b. Optional Qwen4-Exp Per-Layer Embedding (PLE) n-gram table:
    //     Offload directly into Host RAM (0 MiB VRAM, 0 NVMe page-faults during inference!),
    //     falling back to zero-copy host mmap only when free host RAM is insufficient.
    if (const WeightTensor* ple_wt = archive.find_tensor("per_layer_token_embd.weight")) {
        auto query_host_avail_bytes = []() -> uint64_t {
            std::ifstream f("/proc/meminfo");
            std::string key;
            uint64_t val_kb = 0;
            std::string unit;
            while (f >> key >> val_kb >> unit) {
                if (key == "MemAvailable:") return val_kb * 1024ULL;
            }
            return 0;
        };
        const uint64_t avail_ram = query_host_avail_bytes();
        const uint64_t headroom = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        const bool copy_to_ram = (ple_wt->nbytes <= 64ULL * 1024ULL * 1024ULL) ||
                                 (avail_ram >= ple_wt->nbytes + headroom);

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
            model->ple_state_.init(cfg);
            SI_LOG_INFO("Offloaded Qwen4 PLE n-gram table to host RAM (%.2f GiB, %llu rows x %u, dtype=%s, 0 MiB VRAM)",
                        static_cast<double>(ple_wt->nbytes) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<unsigned long long>(model->ple_table_.num_rows),
                        model->ple_table_.row_dim, dtype_name(model->ple_table_.dtype));
        } else if (retain_mmap_view(*ple_wt, model->ple_table_)) {
            model->ple_state_.init(cfg);
            SI_LOG_INFO("Mapped Qwen4 PLE n-gram table via host mmap (%.2f GiB, %llu rows x %u, dtype=%s, 0 MiB VRAM)",
                        static_cast<double>(ple_wt->nbytes) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<unsigned long long>(model->ple_table_.num_rows),
                        model->ple_table_.row_dim, dtype_name(model->ple_table_.dtype));
        }
    }

    // 2. Final RMSNorm (or Qwen4-Exp final Hyper-Connection collapse) & LM head
    if (cfg.is_hc()) {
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
        const WeightTensor* norm_wt = find_any(archive, {"output_norm.weight", "model.norm.weight"});
        if (!norm_wt) return Status::not_found("Missing final output norm weight");
        auto onorm_or = upload_tensor(*plan.lm_head_device, *norm_wt, true);
        if (!onorm_or) return onorm_or.status();
        model->output_norm_ = std::move(*onorm_or);
    }

    const WeightTensor* head_wt = find_any(archive, {"output.weight", "lm_head.weight"});
    if (head_wt) {
        auto h_or = upload_tensor(*plan.lm_head_device, *head_wt, false);
        if (!h_or) return h_or.status();
        model->lm_head_ = std::move(*h_or);
    } else if (cfg.tie_word_embeddings) {
        if (plan.lm_head_device == plan.embed_device) {
            model->lm_head_ = model->token_embd_;
        } else {
            auto h_or = upload_tensor(*plan.lm_head_device, *emb_wt, false);
            if (!h_or) return h_or.status();
            model->lm_head_ = std::move(*h_or);
        }
    } else {
        return Status::not_found("Missing lm_head/output weight and tie_word_embeddings=false");
    }

    // 3. Per-layer weights uploaded directly onto each layer's (and each MoE expert's!) assigned Device.
    model->layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lp = plan.layers[l];
        auto& lw = model->layers_[l];
        lw.attn_dev = lp.attn_device;
        lw.ffn_dev = lp.ffn_device;
        lw.prefill_npu_dev = lp.prefill_gemm_device;
        lw.npu_prefill_thresh = lp.npu_prefill_thresh;

        const std::string g_pre = "blk." + std::to_string(l) + ".";
        const std::string h_pre = "model.layers." + std::to_string(l) + ".";

        auto load_req = [&](Device& dev, std::initializer_list<std::string> names,
                            bool force_f32, WeightBuf& dst) -> Status {
            const WeightTensor* wt = find_any(archive, names);
            if (!wt) {
                return Status::not_found("Missing tensor for layer " + std::to_string(l) +
                                         " (e.g. " + *names.begin() + ")");
            }
            auto up = upload_tensor(dev, *wt, force_f32);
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
            auto up = upload_tensor_with_npu_dmabuf(dev, npu_dev, *wt,
                                                    model->stats_.npu_dmabuf_shared_weights);
            if (!up) return up.status();
            dst = std::move(*up);
            dst.lora_target = LoraAdapter::canonical_target_name(wt->name);
            return Status::ok();
        };

        auto load_host_f32 = [&](std::initializer_list<std::string> names,
                                 std::vector<float>& dst) -> bool {
            const WeightTensor* wt = find_any(archive, names);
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
            return true;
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

        // Pre-attention norm OR Hyper-Connection (Qwen4-Exp)
        if (cfg.is_hc()) {
            if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_norm.weight"}, true, lw.hc_attn.norm))) return st;
            if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_up.weight"}, false, lw.hc_attn.up))) return st;
            if (archive.find_tensor(g_pre + "hc_attn_down_inject.weight")) {
                if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_down_inject.weight"}, false, lw.hc_attn.down_inject))) return st;
            } else {
                if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_down.weight"}, false, lw.hc_attn.down))) return st;
                if (!(st = load_req(*lw.attn_dev, {g_pre + "hc_attn_inject.weight"}, false, lw.hc_attn.inject))) return st;
            }
        } else {
            if (!(st = load_req(*lw.attn_dev, {g_pre + "attn_norm.weight", h_pre + "input_layernorm.weight"}, true, lw.attn_norm))) return st;
        }

        if (cfg.is_gdn_layer(l) ||
            find_any(archive, {g_pre + "attn_qkv_gate.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"}) != nullptr) {
            lw.is_gdn = true;
            if (archive.find_tensor(g_pre + "attn_qkv_gate.weight")) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_qkv_gate.weight"}, lw.gdn_in_qkvz))) return st;
            } else {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev,
                                       {g_pre + "attn_qkv.weight", h_pre + "linear_attn.in_proj_qkv.weight", g_pre + "ssm_in.weight"}, lw.gdn_in_qkv))) return st;
                if (find_any(archive, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight"})) {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_gate.weight", h_pre + "linear_attn.in_proj_z.weight"}, lw.gdn_in_z))) return st;
                }
            }
            if (archive.find_tensor(g_pre + "ssm_beta_alpha.weight")) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_beta_alpha.weight"}, lw.gdn_in_ba))) return st;
            } else {
                if (find_any(archive, {g_pre + "ssm_alpha.weight", h_pre + "linear_attn.in_proj_a.weight"})) {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_alpha.weight", h_pre + "linear_attn.in_proj_a.weight"}, lw.gdn_in_a))) return st;
                }
                if (find_any(archive, {g_pre + "ssm_beta.weight", h_pre + "linear_attn.in_proj_b.weight"})) {
                    if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "ssm_beta.weight", h_pre + "linear_attn.in_proj_b.weight"}, lw.gdn_in_b))) return st;
                }
            }
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev,
                                   {h_pre + "linear_attn.out_proj.weight", g_pre + "ssm_out.weight"}, lw.gdn_out))) return st;

            load_host_f32({h_pre + "linear_attn.conv1d.weight", g_pre + "ssm_conv1d.weight"}, lw.gdn_conv_w);
            load_host_f32({h_pre + "linear_attn.conv1d.bias", g_pre + "ssm_conv1d.bias"}, lw.gdn_conv_b);
            lw.gdn_a_is_neg_exp = (archive.find_tensor(g_pre + "ssm_a") != nullptr);
            load_host_f32({h_pre + "linear_attn.A_log", g_pre + "ssm_a"}, lw.gdn_a_log);
            load_host_f32({h_pre + "linear_attn.dt_bias", g_pre + "ssm_dt.bias"}, lw.gdn_dt_bias);
            load_host_f32({h_pre + "linear_attn.norm.weight", g_pre + "ssm_norm.weight"}, lw.gdn_norm_w);

            const uint32_t nk = cfg.gdn_num_k_heads > 0 ? cfg.gdn_num_k_heads : cfg.num_kv_heads;
            const uint32_t nv = cfg.gdn_num_v_heads > 0 ? cfg.gdn_num_v_heads : cfg.num_heads;
            const uint32_t hk = cfg.gdn_head_k_dim > 0 ? cfg.gdn_head_k_dim : cfg.head_dim;
            const uint32_t hv = cfg.gdn_head_v_dim > 0 ? cfg.gdn_head_v_dim : cfg.head_dim;
            const uint32_t conv_d = 2u * nk * hk + nv * hv;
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
            find_any(archive, {g_pre + "attn_kv_a_mqa.weight", h_pre + "self_attn.kv_a_proj_with_mqa.weight"})) {
            if (cfg.q_lora_rank > 0 &&
                find_any(archive, {g_pre + "attn_q_a.weight", h_pre + "self_attn.q_a_proj.weight"})) {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q_a.weight", h_pre + "self_attn.q_a_proj.weight"}, lw.wq_a))) return st;
                if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q_a_norm.weight", h_pre + "self_attn.q_a_layernorm.weight"}, true, lw.q_a_norm))) return st;
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q_b.weight", h_pre + "self_attn.q_b_proj.weight"}, lw.wq_b))) return st;
            } else {
                if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
            }
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_kv_a_mqa.weight", h_pre + "self_attn.kv_a_proj_with_mqa.weight"}, lw.wkv_a))) return st;
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_kv_a_norm.weight", h_pre + "self_attn.kv_a_layernorm.weight"}, true, lw.kv_a_norm))) return st;
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_kv_b.weight", h_pre + "self_attn.kv_b_proj.weight"}, lw.wkv_b))) return st;
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"}, lw.wo))) return st;
        } else {
            if (const WeightTensor* wq_wt = find_any(archive, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"})) {
                const uint64_t q_dim = static_cast<uint64_t>(cfg.num_heads) * cfg.head_dim;
                if (!wq_wt->shape.empty() && static_cast<uint64_t>(wq_wt->shape[0]) == 2u * q_dim) {
                    lw.attn_has_output_gate = true;
                }
            }
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_q.weight", h_pre + "self_attn.q_proj.weight"}, lw.wq))) return st;
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_k.weight", h_pre + "self_attn.k_proj.weight"}, lw.wk))) return st;
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_v.weight", h_pre + "self_attn.v_proj.weight"}, lw.wv))) return st;
            if (!(st = load_linear(*lw.attn_dev, lw.prefill_npu_dev, {g_pre + "attn_output.weight", h_pre + "self_attn.o_proj.weight"}, lw.wo))) return st;
        }

        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q.bias", h_pre + "self_attn.q_proj.bias"}, true, lw.bq))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_k.bias", h_pre + "self_attn.k_proj.bias"}, true, lw.bk))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_v.bias", h_pre + "self_attn.v_proj.bias"}, true, lw.bv))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_q_norm.weight", h_pre + "self_attn.q_norm.weight"}, true, lw.q_norm))) return st;
        if (!(st = load_opt(*lw.attn_dev, {g_pre + "attn_k_norm.weight", h_pre + "self_attn.k_norm.weight"}, true, lw.k_norm))) return st;

        // Pre-FFN norm OR Hyper-Connection (Qwen4-Exp)
        if (cfg.is_hc()) {
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_norm.weight"}, true, lw.hc_ffn.norm))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_up.weight"}, false, lw.hc_ffn.up))) return st;
            if (archive.find_tensor(g_pre + "hc_ffn_down_inject.weight")) {
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_down_inject.weight"}, false, lw.hc_ffn.down_inject))) return st;
            } else {
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_down.weight"}, false, lw.hc_ffn.down))) return st;
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "hc_ffn_inject.weight"}, false, lw.hc_ffn.inject))) return st;
            }
        } else if (find_any(archive, {h_pre + "pre_feedforward_layernorm.weight"})) {
            if (!(st = load_opt(*lw.attn_dev, {h_pre + "post_attention_layernorm.weight"}, true, lw.post_attn_norm))) return st;
            if (!(st = load_req(*lw.ffn_dev, {h_pre + "pre_feedforward_layernorm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {h_pre + "post_feedforward_layernorm.weight"}, true, lw.post_ffn_norm))) return st;
        } else {
            if (!(st = load_opt(*lw.attn_dev, {g_pre + "post_attention_norm.weight"}, true, lw.post_attn_norm))) return st;
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_norm.weight", h_pre + "post_attention_layernorm.weight"}, true, lw.ffn_norm))) return st;
            if (!(st = load_opt(*lw.ffn_dev, {g_pre + "post_ffw_norm.weight"}, true, lw.post_ffn_norm))) return st;
        }

        if (!cfg.is_moe()) {
            if (!(st = load_linear(*lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_gate.weight", h_pre + "mlp.gate_proj.weight"}, lw.ffn_gate))) return st;
            if (!(st = load_linear(*lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_up.weight", h_pre + "mlp.up_proj.weight"}, lw.ffn_up))) return st;
            if (!(st = load_linear(*lw.ffn_dev, lw.prefill_npu_dev, {g_pre + "ffn_down.weight", h_pre + "mlp.down_proj.weight"}, lw.ffn_down))) return st;
        } else {
            if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_gate_inp.weight", h_pre + "mlp.gate.weight"}, false, lw.moe_router))) return st;

            // Optional gated shared expert (Qwen3-Next / Qwen4-Exp)
            if (archive.find_tensor(g_pre + "ffn_gate_shexp.weight")) {
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_gate_shexp.weight"}, false, lw.shexp_gate))) return st;
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_up_shexp.weight"}, false, lw.shexp_up))) return st;
                if (!(st = load_req(*lw.ffn_dev, {g_pre + "ffn_down_shexp.weight"}, false, lw.shexp_down))) return st;
                if (!(st = load_opt(*lw.ffn_dev, {g_pre + "ffn_gate_inp_shexp.weight"}, false, lw.shexp_gate_inp))) return st;
            }

            const WeightTensor* stacked_gate = archive.find_tensor(g_pre + "ffn_gate_exps.weight");
            const WeightTensor* stacked_up   = archive.find_tensor(g_pre + "ffn_up_exps.weight");
            const WeightTensor* stacked_down = archive.find_tensor(g_pre + "ffn_down_exps.weight");

            // Check if all experts of this layer co-locate on ffn_dev -> upload 3 contiguous stacked buffers
            // (eliminates 30,720 separate device mallocs and enables zero-sync GPU op_moe_fused_ffn!).
            bool all_on_ffn_dev = (stacked_gate && stacked_up && stacked_down);
            if (all_on_ffn_dev) {
                for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                    Device* edev = (e < lp.expert_devices.size() && lp.expert_devices[e])
                                       ? lp.expert_devices[e]
                                       : lw.ffn_dev;
                    if (edev != lw.ffn_dev) { all_on_ffn_dev = false; break; }
                }
            }

            const uint32_t ff = cfg.moe_intermediate_size > 0 ? cfg.moe_intermediate_size : cfg.intermediate_size;
            if (all_on_ffn_dev) {
                auto ug = upload_tensor(*lw.ffn_dev, *stacked_gate, false); if (!ug) return ug.status();
                auto uu = upload_tensor(*lw.ffn_dev, *stacked_up, false);   if (!uu) return uu.status();
                auto ud = upload_tensor(*lw.ffn_dev, *stacked_down, false); if (!ud) return ud.status();
                lw.moe_gate_exps = std::move(*ug);
                lw.moe_up_exps   = std::move(*uu);
                lw.moe_down_exps = std::move(*ud);
            } else {
                lw.experts.resize(cfg.num_experts);
                for (uint32_t e = 0; e < cfg.num_experts; ++e) {
                    Device* edev = (e < lp.expert_devices.size() && lp.expert_devices[e])
                                       ? lp.expert_devices[e]
                                       : lw.ffn_dev;
                    auto& ew = lw.experts[e];
                    ew.device = edev;

                    if (stacked_gate && stacked_up && stacked_down) {
                        const std::size_t gate_exp_bytes = static_cast<std::size_t>(ff) * dtype_nbytes(stacked_gate->dtype, cfg.hidden_size);
                        const std::size_t up_exp_bytes   = static_cast<std::size_t>(ff) * dtype_nbytes(stacked_up->dtype, cfg.hidden_size);
                        const std::size_t down_exp_bytes = static_cast<std::size_t>(cfg.hidden_size) * dtype_nbytes(stacked_down->dtype, ff);

                        auto g_or = upload_raw_slice(*edev, stacked_gate->dtype,
                            static_cast<const uint8_t*>(stacked_gate->data) + e * gate_exp_bytes, ff, cfg.hidden_size, false);
                        if (!g_or) return g_or.status();
                        auto u_or = upload_raw_slice(*edev, stacked_up->dtype,
                            static_cast<const uint8_t*>(stacked_up->data) + e * up_exp_bytes, ff, cfg.hidden_size, false);
                        if (!u_or) return u_or.status();
                        auto d_or = upload_raw_slice(*edev, stacked_down->dtype,
                            static_cast<const uint8_t*>(stacked_down->data) + e * down_exp_bytes, cfg.hidden_size, ff, false);
                        if (!d_or) return d_or.status();
                        ew.gate = std::move(*g_or);
                        ew.up   = std::move(*u_or);
                        ew.down = std::move(*d_or);
                    } else {
                        const std::string es = std::to_string(e);
                        if (!(st = load_req(*edev, {g_pre + "ffn_gate." + es + ".weight",
                                                    h_pre + "mlp.experts." + es + ".gate_proj.weight"}, false, ew.gate))) return st;
                        if (!(st = load_req(*edev, {g_pre + "ffn_up." + es + ".weight",
                                                    h_pre + "mlp.experts." + es + ".up_proj.weight"}, false, ew.up))) return st;
                        if (!(st = load_req(*edev, {g_pre + "ffn_down." + es + ".weight",
                                                    h_pre + "mlp.experts." + es + ".down_proj.weight"}, false, ew.down))) return st;
                    }
                }
            }
        }
    }

    // Determine whether single-GPU M==1 decode CUDA Graph capture is eligible.
    model->ple_layer_count_ = 0u;
    bool single_ok = (plan.embed_device != nullptr && plan.embed_device == plan.lm_head_device &&
                      plan.embed_device->supports_decode_graph());
    for (const auto& lw : model->layers_) {
        if (lw.ple.active) ++model->ple_layer_count_;
        if (lw.attn_dev != plan.embed_device || lw.ffn_dev != plan.embed_device ||
            !lw.tp_shards.empty() || lw.prefill_npu_dev != nullptr) {
            single_ok = false;
        }
    }
    if (model->ple_layer_count_ > 1u) single_ok = false;
    model->single_gpu_graph_eligible_ = single_ok;

    return model;
}

TransformerModel::~TransformerModel() {
    invalidate_decode_graph();
}

void TransformerModel::invalidate_decode_graph() noexcept {
    if (decode_graph_dev_) {
        decode_graph_dev_->invalidate_decode_graph();
        decode_graph_dev_ = nullptr;
    } else if (plan_.embed_device && plan_.embed_device->supports_decode_graph()) {
        plan_.embed_device->invalidate_decode_graph();
    }
    if (decode_graph_state_ != DecodeGraphState::Disabled) {
        decode_graph_state_ = DecodeGraphState::Cold;
    }
}

void TransformerModel::reset_kv() noexcept {
    invalidate_decode_graph();
    kv_cache_.reset();
    if (ple_table_.valid()) {
        ple_state_.reset();
        for (auto& lw : layers_) {
            if (lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
                (void)lw.attn_dev->copy_to_device(*lw.ple.conv_hist_dev, 0,
                                                  ple_state_.conv_hist.data(),
                                                  ple_state_.conv_hist.size() * sizeof(float));
            }
        }
    }
    for (auto& lw : layers_) {
        if (lw.is_gdn) {
            lw.gdn_state.reset();
            if (lw.attn_dev && lw.gdn_conv_state_dev) {
                (void)lw.attn_dev->copy_to_device(*lw.gdn_conv_state_dev, 0,
                                                  lw.gdn_state.conv_state.data(),
                                                  lw.gdn_state.conv_state.size() * sizeof(float));
            }
            if (lw.attn_dev && lw.gdn_ssm_state_dev) {
                (void)lw.attn_dev->copy_to_device(*lw.gdn_ssm_state_dev, 0,
                                                  lw.gdn_state.ssm_state.data(),
                                                  lw.gdn_state.ssm_state.size() * sizeof(float));
            }
        }
    }
    cached_prefix_tokens_.clear();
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
    const uint32_t Q_dim = cfg_.num_heads * cfg_.head_dim;
    const uint32_t KV_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const uint32_t FF = cfg_.intermediate_size;

    auto merge_one = [&](WeightBuf& wb, uint32_t N, uint32_t K) -> Status {
        if (!wb.buf || !wb.device || wb.lora_target.empty()) return Status::ok();
        const LoraAdapter::HostPair* hp = adapter.find_host_pair(wb.lora_target);
        if (!hp) return Status::ok();
        if (hp->out_dim != N || hp->in_dim != K) {
            return Status::invalid_argument("LoRA merge shape mismatch for " + wb.lora_target);
        }

        // Download & dequantize base weight W[N, K] into F32
        const std::size_t row_bytes = dtype_nbytes(wb.dtype, K);
        std::vector<uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
        Status st = wb.device->copy_from_device(raw.data(), *wb.buf, 0, raw.size());
        if (!st) return st;

        std::vector<float> w_f32(static_cast<std::size_t>(N) * K);
        for (uint32_t r = 0; r < N; ++r) {
            dequantize_row(wb.dtype, raw.data() + static_cast<std::size_t>(r) * row_bytes,
                           w_f32.data() + static_cast<std::size_t>(r) * K, K);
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
        });
        wb.buf = std::move(*merged_buf);
        wb.dtype = DType::F32;
        return Status::ok();
    };

    for (auto& lw : layers_) {
        Status st;
        if (!(st = merge_one(lw.wq, Q_dim, H))) return st;
        if (!(st = merge_one(lw.wk, KV_dim, H))) return st;
        if (!(st = merge_one(lw.wv, KV_dim, H))) return st;
        if (!(st = merge_one(lw.wo, H, Q_dim))) return st;
        if (!cfg_.is_moe()) {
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
        auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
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

    // Ultra-fast fused M==1 HC path (optional prev hc_write + norm + down_inject + split + up + mix in 3 launches!).
    if (seq_q == 1u && hc.down_inject.buf && hc.up.buf && inj_out) {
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

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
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
                    if (cfg_.embedding_scale != 1.0f) {
                        for (uint32_t d = 0; d < H; ++d) dst[d] *= cfg_.embedding_scale;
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
                                       .scale = cfg_.embedding_scale,
                                   });
        if (!st) return st;
    }

    return forward_trunk_from_embeddings(cur_dev, std::move(h_buf), seq_q, pos_offset, tokens);
}

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk_from_embeddings(
    Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset,
    std::span<const int32_t> tokens) {
    if (seq_q == 0 || !cur_dev || !h_buf) {
        return Status::invalid_argument("forward_trunk_from_embeddings() requires non-empty hidden state");
    }
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.is_hc() ? cfg_.hc_count : 1u;
    const uint32_t stream_dim = HC * H;
    const uint32_t Q_dim = cfg_.num_heads * cfg_.head_dim;
    const uint32_t KV_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const std::size_t h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
    const std::size_t stream_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    Status st = Status::ok();

    // Expand narrow embedding [seq_q, H] -> wide HC residual stream [seq_q, hc * H].
    if (cfg_.is_hc()) {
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
        if (cfg_.sliding_window == 0) return 0;
        if (cfg_.sliding_window_pattern == 0) return cfg_.sliding_window;
        return ((layer_idx + 1u) % cfg_.sliding_window_pattern == 0u) ? 0u : cfg_.sliding_window;
    };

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

    // 2. Transformer layers across heterogeneous pipeline stages, Hetero-TP shards & MoE expert pools.
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];

        // ---- Weighted Heterogeneous Tensor Parallelism (Hetero-TP) path ----
        if (!lw.tp_shards.empty()) {
            const std::size_t W = lw.tp_shards.size();
            std::vector<BufferPtr> h_shards(W);
            std::vector<BufferPtr> proj_shards(W);
            std::vector<Buffer*> proj_ptrs(W);

            // Replicate current hidden state onto each TP shard device.
            for (std::size_t s = 0; s < W; ++s) {
                Device& sdev = *lw.tp_shards[s].spec.device;
                if (&sdev == cur_dev) {
                    h_shards[s] = h_buf;
                } else {
                    auto dst = sdev.allocate(h_bytes, MemDomain::DeviceLocal);
                    if (!dst) return dst.status();
                    st = transfer_buffer(*cur_dev, *h_buf, 0, sdev, **dst, 0, h_bytes);
                    if (!st) return st;
                    h_shards[s] = std::move(*dst);
                }
                auto po = sdev.allocate(h_bytes, MemDomain::DeviceLocal);
                if (!po) return po.status();
                proj_shards[s] = std::move(*po);
                proj_ptrs[s] = proj_shards[s].get();
            }

            // Concurrent Attention shard execution across heterogeneous devices!
            const uint32_t seq_kv = pos_offset + seq_q;
            auto run_attn_shard = [&](std::size_t s) -> Status {
                const auto& sw = lw.tp_shards[s];
                Device& sdev = *sw.spec.device;
                Stream& ss = sdev.default_stream();
                const uint32_t sq_dim = sw.spec.q_head_count * cfg_.head_dim;
                const uint32_t skv_dim = sw.spec.kv_head_count * cfg_.head_dim;

                auto norm_b = *sdev.allocate(h_bytes);
                auto q_b = *sdev.allocate(static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                auto k_b = *sdev.allocate(static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
                auto v_b = *sdev.allocate(static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
                auto a_o = *sdev.allocate(q_b->size_bytes());

                Status r;
                if (!(r = sdev.op_rmsnorm(ss, *h_shards[s], *sw.attn_norm.buf, *norm_b,
                                          {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.rms_norm_add_one}))) return r;
                if (!(r = sdev.op_gemm(ss, *norm_b, *sw.wq.buf, *q_b,
                                       {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .b_dtype = sw.wq.dtype}))) return r;
                if (!(r = sdev.op_gemm(ss, *norm_b, *sw.wk.buf, *k_b,
                                       {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = sw.wk.dtype}))) return r;
                if (!(r = sdev.op_gemm(ss, *norm_b, *sw.wv.buf, *v_b,
                                       {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = sw.wv.dtype}))) return r;
                if (sw.bq.buf && !(r = sdev.op_bias_add(ss, *sw.bq.buf, *q_b, {.rows = seq_q, .cols = sq_dim}))) return r;
                if (sw.bk.buf && !(r = sdev.op_bias_add(ss, *sw.bk.buf, *k_b, {.rows = seq_q, .cols = skv_dim}))) return r;
                if (sw.bv.buf && !(r = sdev.op_bias_add(ss, *sw.bv.buf, *v_b, {.rows = seq_q, .cols = skv_dim}))) return r;
                if (!(r = sdev.op_qk_norm_rope(ss, *q_b, *k_b, sw.q_norm.buf.get(), sw.k_norm.buf.get(),
                                               {.tokens = seq_q, .n_q_heads = sw.spec.q_head_count,
                                                .n_kv_heads = sw.spec.kv_head_count, .head_dim = cfg_.head_dim,
                                                .pos_offset = pos_offset, .theta = cfg_.rope_theta,
                                                .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                .add_one = cfg_.rms_norm_add_one}))) return r;
                if (!(r = kv_cache_.append(l, pos_offset, seq_q, *k_b, *v_b, static_cast<uint32_t>(s)))) return r;
                if (!(r = sdev.op_attention(ss, *q_b, kv_cache_.k_buffer(l, static_cast<uint32_t>(s)),
                                            kv_cache_.v_buffer(l, static_cast<uint32_t>(s)), *a_o,
                                            {.seq_q = seq_q, .seq_kv = seq_kv,
                                             .n_heads = sw.spec.q_head_count, .n_kv_heads = sw.spec.kv_head_count,
                                             .head_dim = cfg_.head_dim, .pos_offset = pos_offset,
                                             .scale = 0.0f, .causal = true,
                                             .sliding_window = layer_sliding_window(l),
                                             .logit_softcap = cfg_.attn_logit_softcapping,
                                             .kv_dtype = kv_cache_.kv_dtype()}))) return r;
                return sdev.op_gemm(ss, *a_o, *sw.wo.buf, *proj_shards[s],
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
                auto dn = sdev.allocate(h_bytes, MemDomain::DeviceLocal);
                if (!dn) return dn.status();
                down_shards[s] = std::move(*dn);
                down_ptrs[s] = down_shards[s].get();
            }

            auto run_ffn_shard = [&](std::size_t s) -> Status {
                const auto& sw = lw.tp_shards[s];
                Device& sdev = *sw.spec.device;
                Stream& ss = sdev.default_stream();
                const uint32_t sff = sw.spec.ffn_count;
                const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);

                auto h_mid = *sdev.allocate(h_bytes);
                Status r;
                if (!(r = sdev.op_add(ss, *h_shards[s], *proj_shards[s], *h_mid, {.count = seq_q * H}))) return r;
                h_shards[s] = std::move(h_mid);

                auto fn_b = *sdev.allocate(h_bytes);
                auto g_b  = *sdev.allocate(sff_bytes);
                auto u_b  = *sdev.allocate(sff_bytes);
                auto act_b = *sdev.allocate(sff_bytes);
                if (!(r = sdev.op_rmsnorm(ss, *h_shards[s], *sw.ffn_norm.buf, *fn_b,
                                          {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.rms_norm_add_one}))) return r;
                if (!(r = sdev.op_gemm(ss, *fn_b, *sw.ffn_gate.buf, *g_b,
                                       {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = sw.ffn_gate.dtype}))) return r;
                if (!(r = sdev.op_gemm(ss, *fn_b, *sw.ffn_up.buf, *u_b,
                                       {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = sw.ffn_up.dtype}))) return r;
                if (!(r = sdev.op_silu_mul(ss, *g_b, *u_b, *act_b, {.count = seq_q * sff, .gelu = cfg_.use_gelu}))) return r;
                return sdev.op_gemm(ss, *act_b, *sw.ffn_down.buf, *down_shards[s],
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

            // Update rank-0 hidden state with final FFN residual.
            Device& dev0 = *lw.tp_shards[0].spec.device;
            auto h_next = *dev0.allocate(h_bytes);
            if (!(st = dev0.op_add(dev0.default_stream(), *h_shards[0], *down_shards[0], *h_next, {.count = seq_q * H}))) return st;
            h_buf = std::move(h_next);
            cur_dev = &dev0;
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
            auto pk_dev = ensure_scratch(adev, asc.hc_gate, stream_bytes);
            auto pv_dev = ensure_scratch(adev, asc.post_norm, h_bytes);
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
        }

        auto norm_buf_or = ensure_scratch(adev, asc.norm, h_bytes);
        if (!norm_buf_or) return norm_buf_or.status();
        BufferPtr norm_buf = *norm_buf_or;
        auto proj_out_or = ensure_scratch(adev, asc.proj_out, h_bytes);
        if (!proj_out_or) return proj_out_or.status();
        BufferPtr proj_out = *proj_out_or;
        BufferPtr attn_hc_inj;

        if (cfg_.is_hc()) {
            auto inj_or = ensure_scratch(adev, asc.hc_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
            if (!inj_or) return inj_or.status();
            attn_hc_inj = *inj_or;
            if (!(st = run_hc_read(adev, *h_buf, lw.hc_attn, *norm_buf, attn_hc_inj.get(), seq_q,
                                   pending_hc_y.get(), pending_hc_inj.get()))) return st;
            pending_hc_y.reset();
            pending_hc_inj.reset();
        } else {
            if (!(st = adev.op_rmsnorm(as, *h_buf, *lw.attn_norm.buf, *norm_buf,
                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                        .add_one = cfg_.rms_norm_add_one}))) return st;
        }

        if (lw.is_gdn) {
            // Hybrid Gated DeltaNet (GDN / Qwen3.5 / Qwen3-Next / Qwen4-Exp) linear-attention layer
            const uint32_t conv_d = lw.gdn_state.conv_dim;
            const uint32_t nk = lw.gdn_state.n_k_heads;
            const uint32_t nv = lw.gdn_state.n_v_heads;
            const uint32_t hk = lw.gdn_state.head_k_dim;
            const uint32_t hv = lw.gdn_state.head_v_dim;
            const uint32_t v_dim = nv * hv;

            const bool has_merged_qkvz = (lw.gdn_in_qkvz.buf != nullptr);
            const bool has_merged_ba   = (lw.gdn_in_ba.buf != nullptr);
            const uint32_t qkvz_cols   = has_merged_qkvz ? (conv_d + v_dim) : conv_d;
            const uint32_t ba_cols     = has_merged_ba ? (2u * nv) : nv;

            auto qkvz_or = ensure_scratch(adev, asc.gdn_qkvz, static_cast<std::size_t>(seq_q) * qkvz_cols * sizeof(float));
            auto gdn_o_or = ensure_scratch(adev, asc.gdn_out, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
            if (!qkvz_or || !gdn_o_or) return Status::out_of_memory("GDN scratch allocation failed");

            if (has_merged_qkvz) {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_qkvz, **qkvz_or,
                                      seq_q, qkvz_cols, H))) return st;
            } else {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_qkv, **qkvz_or,
                                      seq_q, conv_d, H))) return st;
            }

            BufferPtr z_sep_buf, ba_buf, a_sep_buf;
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
                    auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                    if (!bb) return bb.status();
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_b, **bb, seq_q, nv, H))) return st;
                    ba_buf = *bb;
                }
                if (lw.gdn_in_a.buf) {
                    auto ab = ensure_scratch(adev, asc.k, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                    if (!ab) return ab.status();
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.gdn_in_a, **ab, seq_q, nv, H))) return st;
                    a_sep_buf = *ab;
                }
            }

            // Try 100% on-device GPU GDN kernel first (ZERO host syncs across all 30 GDN layers!).
            bool ran_on_device = false;
            if (lw.gdn_conv_w_dev && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev && lw.gdn_conv_b.empty() && ba_buf) {
                const GdnGpuParams gp{
                    .seq_len = seq_q, .conv_dim = conv_d, .conv_kernel = lw.gdn_state.conv_kernel,
                    .n_k_heads = nk, .n_v_heads = nv, .head_k_dim = hk, .head_v_dim = hv,
                    .qkvz_stride = qkvz_cols, .ba_stride = ba_cols,
                    .norm_eps = cfg_.rms_norm_eps,
                    .a_is_neg_exp = lw.gdn_a_is_neg_exp,
                    .sigmoid_gate = cfg_.gdn_sigmoid_gate,
                    .tiled_v_heads = cfg_.gdn_tiled_v_heads,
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
                        b_h.resize(static_cast<std::size_t>(seq_q) * nv);
                        if (!(st = adev.copy_from_device(b_h.data(), *ba_buf, 0, b_h.size() * sizeof(float)))) return st;
                    }
                    if (a_sep_buf) {
                        a_h.resize(static_cast<std::size_t>(seq_q) * nv);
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
                gdn_step_f32(lw.gdn_state, gin, gdn_out_h.data());

                if (!(st = adev.copy_to_device(**gdn_o_or, 0, gdn_out_h.data(), gdn_out_h.size() * sizeof(float)))) return st;
            }
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **gdn_o_or, lw.gdn_out, *proj_out,
                                  seq_q, H, v_dim))) return st;
        } else if (lw.wkv_a.buf) {
            // DeepSeek Multi-Head Latent Attention (MLA):
            // Compressed KV latent -> kv_a_layernorm -> kv_b_proj expansion + decoupled RoPE.
            const uint32_t nope_d = cfg_.qk_nope_head_dim;
            const uint32_t rope_d = cfg_.qk_rope_head_dim;
            const uint32_t v_d = cfg_.v_head_dim;
            const uint32_t qk_d = nope_d + rope_d;  // == cfg_.head_dim

            auto q_buf = *adev.allocate(static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
            if (lw.wq_a.buf) {
                auto q_lat = *adev.allocate(static_cast<std::size_t>(seq_q) * cfg_.q_lora_rank * sizeof(float));
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq_a, *q_lat,
                                      seq_q, cfg_.q_lora_rank, H))) return st;
                if (lw.q_a_norm.buf) {
                    auto q_lat_n = *adev.allocate(q_lat->size_bytes());
                    if (!(st = adev.op_rmsnorm(as, *q_lat, *lw.q_a_norm.buf, *q_lat_n,
                                               {.rows = seq_q, .cols = cfg_.q_lora_rank, .eps = cfg_.rms_norm_eps}))) return st;
                    q_lat = std::move(q_lat_n);
                }
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *q_lat, lw.wq_b, *q_buf,
                                      seq_q, Q_dim, cfg_.q_lora_rank))) return st;
            } else {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, *q_buf,
                                      seq_q, Q_dim, H))) return st;
            }

            const uint32_t kv_a_dim = cfg_.kv_lora_rank + rope_d;
            auto kv_a_buf = *adev.allocate(static_cast<std::size_t>(seq_q) * kv_a_dim * sizeof(float));
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wkv_a, *kv_a_buf,
                                  seq_q, kv_a_dim, H))) return st;

            // Split kv_a into c_kv [seq_q, kv_lora_rank] and shared k_pe [seq_q, rope_d].
            std::vector<float> kv_a_host(static_cast<std::size_t>(seq_q) * kv_a_dim);
            if (!(st = adev.copy_from_device(kv_a_host.data(), *kv_a_buf, 0, kv_a_buf->size_bytes()))) return st;

            std::vector<float> c_kv_host(static_cast<std::size_t>(seq_q) * cfg_.kv_lora_rank);
            std::vector<float> k_pe_host(static_cast<std::size_t>(seq_q) * rope_d);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const float* row = kv_a_host.data() + static_cast<std::size_t>(t) * kv_a_dim;
                std::memcpy(c_kv_host.data() + static_cast<std::size_t>(t) * cfg_.kv_lora_rank,
                            row, cfg_.kv_lora_rank * sizeof(float));
                std::memcpy(k_pe_host.data() + static_cast<std::size_t>(t) * rope_d,
                            row + cfg_.kv_lora_rank, rope_d * sizeof(float));
            }

            auto c_kv_buf = *adev.allocate(c_kv_host.size() * sizeof(float));
            if (!(st = adev.copy_to_device(*c_kv_buf, 0, c_kv_host.data(), c_kv_buf->size_bytes()))) return st;
            if (lw.kv_a_norm.buf) {
                auto c_kv_n = *adev.allocate(c_kv_buf->size_bytes());
                if (!(st = adev.op_rmsnorm(as, *c_kv_buf, *lw.kv_a_norm.buf, *c_kv_n,
                                           {.rows = seq_q, .cols = cfg_.kv_lora_rank, .eps = cfg_.rms_norm_eps}))) return st;
                c_kv_buf = std::move(c_kv_n);
            }

            const uint32_t kv_b_dim = cfg_.num_heads * (nope_d + v_d);
            auto kv_b_buf = *adev.allocate(static_cast<std::size_t>(seq_q) * kv_b_dim * sizeof(float));
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *c_kv_buf, lw.wkv_b, *kv_b_buf,
                                  seq_q, kv_b_dim, cfg_.kv_lora_rank))) return st;

            // Apply RoPE to shared k_pe [seq_q, 1, rope_d].
            auto k_pe_in = *adev.allocate(k_pe_host.size() * sizeof(float));
            auto k_pe_rot = *adev.allocate(k_pe_host.size() * sizeof(float));
            if (!(st = adev.copy_to_device(*k_pe_in, 0, k_pe_host.data(), k_pe_in->size_bytes()))) return st;
            if (!(st = adev.op_rope(as, *k_pe_in, *k_pe_rot,
                                    {.tokens = seq_q, .n_heads = 1, .head_dim = rope_d,
                                     .pos_offset = pos_offset, .theta = cfg_.rope_theta, .neox_style = cfg_.rope_neox}))) return st;

            // Apply RoPE to the rope_d slice of each Q head and assemble full K & V tensors.
            std::vector<float> q_host(static_cast<std::size_t>(seq_q) * Q_dim);
            std::vector<float> kv_b_host(static_cast<std::size_t>(seq_q) * kv_b_dim);
            std::vector<float> k_pe_rot_host(static_cast<std::size_t>(seq_q) * rope_d);
            if (!(st = adev.copy_from_device(q_host.data(), *q_buf, 0, q_buf->size_bytes()))) return st;
            if (!(st = adev.copy_from_device(kv_b_host.data(), *kv_b_buf, 0, kv_b_buf->size_bytes()))) return st;
            if (!(st = adev.copy_from_device(k_pe_rot_host.data(), *k_pe_rot, 0, k_pe_rot->size_bytes()))) return st;

            // Extract q_pe [seq_q, n_heads, rope_d], run device op_rope, write back.
            std::vector<float> q_pe_host(static_cast<std::size_t>(seq_q) * cfg_.num_heads * rope_d);
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                    const float* qh = q_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * qk_d;
                    std::memcpy(q_pe_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * rope_d,
                                qh + nope_d, rope_d * sizeof(float));
                }
            }
            auto q_pe_in = *adev.allocate(q_pe_host.size() * sizeof(float));
            auto q_pe_rot = *adev.allocate(q_pe_host.size() * sizeof(float));
            if (!(st = adev.copy_to_device(*q_pe_in, 0, q_pe_host.data(), q_pe_in->size_bytes()))) return st;
            if (!(st = adev.op_rope(as, *q_pe_in, *q_pe_rot,
                                    {.tokens = seq_q, .n_heads = cfg_.num_heads, .head_dim = rope_d,
                                     .pos_offset = pos_offset, .theta = cfg_.rope_theta, .neox_style = cfg_.rope_neox}))) return st;
            if (!(st = adev.copy_from_device(q_pe_host.data(), *q_pe_rot, 0, q_pe_rot->size_bytes()))) return st;

            std::vector<float> k_full(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
            std::vector<float> v_full(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const float* kpe = k_pe_rot_host.data() + static_cast<std::size_t>(t) * rope_d;
                for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                    const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
                    // Write rotated q_pe back into q_host
                    std::memcpy(q_host.data() + h_idx * qk_d + nope_d,
                                q_pe_host.data() + h_idx * rope_d, rope_d * sizeof(float));
                    // Assemble k = [k_nope, shared k_pe] and v = [v_head, zero-pad]
                    const float* kv_h = kv_b_host.data() + h_idx * (nope_d + v_d);
                    std::memcpy(k_full.data() + h_idx * qk_d, kv_h, nope_d * sizeof(float));
                    std::memcpy(k_full.data() + h_idx * qk_d + nope_d, kpe, rope_d * sizeof(float));
                    std::memcpy(v_full.data() + h_idx * qk_d, kv_h + nope_d,
                                std::min(v_d, qk_d) * sizeof(float));
                }
            }

            auto q_ready = *adev.allocate(q_host.size() * sizeof(float));
            auto k_ready = *adev.allocate(k_full.size() * sizeof(float));
            auto v_ready = *adev.allocate(v_full.size() * sizeof(float));
            auto attn_out = *adev.allocate(q_host.size() * sizeof(float));
            if (!(st = adev.copy_to_device(*q_ready, 0, q_host.data(), q_ready->size_bytes()))) return st;
            if (!(st = adev.copy_to_device(*k_ready, 0, k_full.data(), k_ready->size_bytes()))) return st;
            if (!(st = adev.copy_to_device(*v_ready, 0, v_full.data(), v_ready->size_bytes()))) return st;

            if (!(st = kv_cache_.append(l, pos_offset, seq_q, *k_ready, *v_ready))) return st;
            const uint32_t seq_kv = pos_offset + seq_q;
            if (!(st = adev.op_attention(as, *q_ready, kv_cache_.k_buffer(l), kv_cache_.v_buffer(l), *attn_out,
                                         {.seq_q = seq_q, .seq_kv = seq_kv,
                                          .n_heads = cfg_.num_heads, .n_kv_heads = cfg_.num_heads,
                                          .head_dim = qk_d, .pos_offset = pos_offset,
                                          .scale = 0.0f, .causal = true,
                                          .sliding_window = layer_sliding_window(l),
                                          .logit_softcap = cfg_.attn_logit_softcapping,
                                          .kv_dtype = kv_cache_.kv_dtype()}))) return st;

            if (v_d == qk_d) {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *attn_out, lw.wo, *proj_out,
                                      seq_q, H, cfg_.num_heads * v_d))) return st;
            } else {
                std::vector<float> ao_host(static_cast<std::size_t>(seq_q) * Q_dim);
                if (!(st = adev.copy_from_device(ao_host.data(), *attn_out, 0, attn_out->size_bytes()))) return st;
                std::vector<float> ao_packed(static_cast<std::size_t>(seq_q) * cfg_.num_heads * v_d);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                        const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
                        std::memcpy(ao_packed.data() + h_idx * v_d,
                                    ao_host.data() + h_idx * qk_d, v_d * sizeof(float));
                    }
                }
                auto ao_v = *adev.allocate(ao_packed.size() * sizeof(float));
                if (!(st = adev.copy_to_device(*ao_v, 0, ao_packed.data(), ao_v->size_bytes()))) return st;
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *ao_v, lw.wo, *proj_out,
                                      seq_q, H, cfg_.num_heads * v_d))) return st;
            }
        } else {
            auto q_buf_or = ensure_scratch(adev, asc.q, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
            auto k_buf_or = ensure_scratch(adev, asc.k, static_cast<std::size_t>(seq_q) * KV_dim * sizeof(float));
            auto v_buf_or = ensure_scratch(adev, asc.v, static_cast<std::size_t>(seq_q) * KV_dim * sizeof(float));
            auto attn_out_or = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
            if (!q_buf_or || !k_buf_or || !v_buf_or || !attn_out_or) {
                return Status::out_of_memory("attention scratch allocation failed");
            }
            BufferPtr q_buf = *q_buf_or;
            BufferPtr k_buf = *k_buf_or;
            BufferPtr v_buf = *v_buf_or;
            BufferPtr attn_out = *attn_out_or;
            BufferPtr q_gate_buf;

            if (lw.attn_has_output_gate) {
                auto qg_or = ensure_scratch(adev, asc.qg, static_cast<std::size_t>(seq_q) * 2u * Q_dim * sizeof(float));
                auto g_or  = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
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
            } else {
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wq, *q_buf, seq_q, Q_dim, H))) return st;
            }
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wk, *k_buf, seq_q, KV_dim, H))) return st;
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *norm_buf, lw.wv, *v_buf, seq_q, KV_dim, H))) return st;

            if (lw.bq.buf) {
                if (!(st = adev.op_bias_add(as, *lw.bq.buf, *q_buf, {.rows = seq_q, .cols = Q_dim}))) return st;
            }
            if (lw.bk.buf) {
                if (!(st = adev.op_bias_add(as, *lw.bk.buf, *k_buf, {.rows = seq_q, .cols = KV_dim}))) return st;
            }
            if (lw.bv.buf) {
                if (!(st = adev.op_bias_add(as, *lw.bv.buf, *v_buf, {.rows = seq_q, .cols = KV_dim}))) return st;
            }

            // Fused in-place optional Q/K RMSNorm + partial/full RoPE.
            if (!(st = adev.op_qk_norm_rope(as, *q_buf, *k_buf, lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                                            {.tokens = seq_q, .n_q_heads = cfg_.num_heads,
                                             .n_kv_heads = cfg_.num_kv_heads, .head_dim = cfg_.head_dim,
                                             .pos_offset = pos_offset, .theta = cfg_.rope_theta,
                                             .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                             .add_one = cfg_.rms_norm_add_one,
                                             .rope_dim = cfg_.rope_dim}))) return st;

            if (!(st = kv_cache_.append(l, pos_offset, seq_q, *k_buf, *v_buf))) return st;

            const uint32_t seq_kv = pos_offset + seq_q;
            if (!(st = adev.op_attention(as, *q_buf, kv_cache_.k_buffer(l), kv_cache_.v_buffer(l), *attn_out,
                                         {.seq_q = seq_q, .seq_kv = seq_kv,
                                          .n_heads = cfg_.num_heads, .n_kv_heads = cfg_.num_kv_heads,
                                          .head_dim = cfg_.head_dim, .pos_offset = pos_offset,
                                          .scale = 0.0f, .causal = true,
                                          .sliding_window = layer_sliding_window(l),
                                          .logit_softcap = cfg_.attn_logit_softcapping,
                                          .kv_dtype = kv_cache_.kv_dtype()}))) return st;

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

            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *attn_out, lw.wo, *proj_out, seq_q, H, Q_dim))) return st;
        }

        // Optional Gemma 2/3 post-attention RMSNorm before residual add
        if (lw.post_attn_norm.buf) {
            auto pn_or = ensure_scratch(adev, asc.post_norm, h_bytes);
            if (!pn_or) return pn_or.status();
            if (!(st = adev.op_rmsnorm(as, *proj_out, *lw.post_attn_norm.buf, **pn_or,
                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                        .add_one = cfg_.rms_norm_add_one}))) return st;
            proj_out = *pn_or;
        }

        // Residual update: defer HC write into FFN's fused HC read when on same device!
        if (cfg_.is_hc()) {
            if (cur_dev == lw.ffn_dev && seq_q == 1u) {
                pending_hc_y = proj_out;
                pending_hc_inj = attn_hc_inj;
            } else {
                if (!(st = run_hc_write(adev, *proj_out, *attn_hc_inj, *h_buf, seq_q))) return st;
            }
        } else {
            BufferPtr& alt_attn_slot = (h_buf.get() == asc.h_a.get()) ? asc.h_b : asc.h_a;
            auto h_after_attn_or = ensure_scratch(adev, alt_attn_slot, h_bytes);
            if (!h_after_attn_or) return h_after_attn_or.status();
            if (!(st = adev.op_add(as, *h_buf, *proj_out, **h_after_attn_or, {.count = seq_q * H}))) return st;
            h_buf = *h_after_attn_or;
        }

        // Move to ffn_dev if attention and FFN are split across devices.
        if (cur_dev != lw.ffn_dev) {
            if (!(st = flush_pending_hc())) return st;
            auto& nsc = scratch_for(*lw.ffn_dev);
            auto next_h = ensure_scratch(*lw.ffn_dev, nsc.h_a, stream_bytes);
            if (!next_h) return next_h.status();
            st = transfer_buffer(*cur_dev, *h_buf, 0, *lw.ffn_dev, **next_h, 0, stream_bytes);
            if (!st) return st;
            h_buf = *next_h;
            cur_dev = lw.ffn_dev;
        }

        Device& fdev = *lw.ffn_dev;
        Stream& fs = fdev.default_stream();
        auto& fsc = scratch_for(fdev);
        auto ffn_norm_out_or = ensure_scratch(fdev, fsc.norm, h_bytes);
        if (!ffn_norm_out_or) return ffn_norm_out_or.status();
        BufferPtr ffn_norm_out = *ffn_norm_out_or;
        BufferPtr ffn_hc_inj;

        if (cfg_.is_hc()) {
            auto inj_or = ensure_scratch(fdev, fsc.hc_inj_b, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
            if (!inj_or) return inj_or.status();
            ffn_hc_inj = *inj_or;
            if (!(st = run_hc_read(fdev, *h_buf, lw.hc_ffn, *ffn_norm_out, ffn_hc_inj.get(), seq_q,
                                   pending_hc_y.get(), pending_hc_inj.get()))) return st;
            pending_hc_y.reset();
            pending_hc_inj.reset();
        } else {
            if (!(st = fdev.op_rmsnorm(fs, *h_buf, *lw.ffn_norm.buf, *ffn_norm_out,
                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                        .add_one = cfg_.rms_norm_add_one}))) return st;
        }

        if (!cfg_.is_moe()) {
            const uint32_t FF = cfg_.intermediate_size;
            const std::size_t ff_bytes = static_cast<std::size_t>(seq_q) * FF * sizeof(float);
            auto gate_buf_or = ensure_scratch(fdev, fsc.gate, ff_bytes);
            auto up_buf_or   = ensure_scratch(fdev, fsc.up, ff_bytes);
            auto act_buf_or  = ensure_scratch(fdev, fsc.act, ff_bytes);
            auto down_buf_or = ensure_scratch(fdev, fsc.down, h_bytes);
            if (!gate_buf_or || !up_buf_or || !act_buf_or || !down_buf_or) {
                return Status::out_of_memory("FFN scratch allocation failed");
            }
            BufferPtr gate_buf = *gate_buf_or;
            BufferPtr up_buf   = *up_buf_or;
            BufferPtr act_buf  = *act_buf_or;
            BufferPtr down_buf = *down_buf_or;

            if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *ffn_norm_out, lw.ffn_gate, *gate_buf, seq_q, FF, H))) return st;
            if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *ffn_norm_out, lw.ffn_up, *up_buf, seq_q, FF, H))) return st;
            if (!(st = fdev.op_silu_mul(fs, *gate_buf, *up_buf, *act_buf, {.count = seq_q * FF, .gelu = cfg_.use_gelu}))) return st;
            if (!(st = run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *act_buf, lw.ffn_down, *down_buf, seq_q, H, FF))) return st;

            if (lw.post_ffn_norm.buf) {
                auto pfn_or = ensure_scratch(fdev, fsc.post_norm, h_bytes);
                if (!pfn_or) return pfn_or.status();
                if (!(st = fdev.op_rmsnorm(fs, *down_buf, *lw.post_ffn_norm.buf, **pfn_or,
                                           {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                            .add_one = cfg_.rms_norm_add_one}))) return st;
                down_buf = *pfn_or;
            }

            if (cfg_.is_hc()) {
                if (seq_q == 1u && l + 1u < cfg_.num_layers && cvecs_.empty()) {
                    pending_hc_y = down_buf;
                    pending_hc_inj = ffn_hc_inj;
                } else {
                    if (!(st = run_hc_write(fdev, *down_buf, *ffn_hc_inj, *h_buf, seq_q))) return st;
                }
            } else {
                BufferPtr& alt_ffn_slot = (h_buf.get() == fsc.h_a.get()) ? fsc.h_b : fsc.h_a;
                auto h_next_or = ensure_scratch(fdev, alt_ffn_slot, h_bytes);
                if (!h_next_or) return h_next_or.status();
                if (!(st = fdev.op_add(fs, *h_buf, *down_buf, **h_next_or, {.count = seq_q * H}))) return st;
                h_buf = *h_next_or;
            }
        } else {
            // MoE Execution: zero-sync on-device fused stacked-expert path OR heterogeneous multi-device pool!
            const uint32_t E = cfg_.num_experts;
            const uint32_t K_top = cfg_.num_experts_per_tok;
            const uint32_t FF = cfg_.moe_intermediate_size > 0 ? cfg_.moe_intermediate_size : cfg_.intermediate_size;

            auto r_logits_or = ensure_scratch(fdev, fsc.moe_logits, static_cast<std::size_t>(seq_q) * E * sizeof(float));
            auto moe_out_or  = ensure_scratch(fdev, fsc.moe_out, h_bytes);
            if (!r_logits_or || !moe_out_or) return Status::out_of_memory("MoE scratch allocation failed");
            BufferPtr r_logits_buf = *r_logits_or;
            BufferPtr moe_out_buf  = *moe_out_or;

            if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.moe_router.buf, *r_logits_buf,
                                    {.M = seq_q, .N = E, .K = H, .trans_b = true, .b_dtype = lw.moe_router.dtype}))) return st;

            bool moe_ran_fused = false;
            bool shexp_ran_fused = false;
            const bool has_shexp = (lw.shexp_gate.buf && lw.shexp_up.buf && lw.shexp_down.buf);
            const uint32_t sff = cfg_.shared_expert_intermediate_size > 0 ? cfg_.shared_expert_intermediate_size : FF;
            if (lw.moe_gate_exps.buf && lw.moe_up_exps.buf && lw.moe_down_exps.buf) {
                const bool can_fuse_shexp = has_shexp && seq_q == 1u &&
                    lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 &&
                    lw.shexp_down.dtype == DType::Q8_0 &&
                    (!lw.shexp_gate_inp.buf || lw.shexp_gate_inp.dtype == DType::F32);
                if (can_fuse_shexp) {
                    const MoeFusedParams mp_sh{
                        .M = seq_q, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
                        .norm_topk_prob = cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                        .gate_dtype = lw.moe_gate_exps.dtype,
                        .up_dtype   = lw.moe_up_exps.dtype,
                        .down_dtype = lw.moe_down_exps.dtype,
                        .shexp_ff = sff, .shexp_dtype = lw.shexp_gate.dtype,
                    };
                    if (fdev.op_moe_fused_ffn(fs, *ffn_norm_out, *r_logits_buf,
                                              *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                              *lw.moe_down_exps.buf, *moe_out_buf, mp_sh,
                                              lw.shexp_gate.buf.get(), lw.shexp_up.buf.get(),
                                              lw.shexp_down.buf.get(), lw.shexp_gate_inp.buf.get()).is_ok()) {
                        stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                        moe_ran_fused = true;
                        shexp_ran_fused = true;
                    }
                }
                if (!moe_ran_fused) {
                    const MoeFusedParams mp{
                        .M = seq_q, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
                        .norm_topk_prob = cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                        .gate_dtype = lw.moe_gate_exps.dtype,
                        .up_dtype   = lw.moe_up_exps.dtype,
                        .down_dtype = lw.moe_down_exps.dtype,
                    };
                    if (fdev.op_moe_fused_ffn(fs, *ffn_norm_out, *r_logits_buf,
                                              *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                              *lw.moe_down_exps.buf, *moe_out_buf, mp).is_ok()) {
                        stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                        moe_ran_fused = true;
                    }
                }
            }

            if (!moe_ran_fused) {
                auto r_probs_buf = *fdev.allocate(static_cast<std::size_t>(seq_q) * E * sizeof(float));
                if (!(st = fdev.op_softmax(fs, *r_logits_buf, *r_probs_buf, {.rows = seq_q, .cols = E}))) return st;

                std::vector<float> router_probs(static_cast<std::size_t>(seq_q) * E);
                if (!(st = fdev.copy_from_device(router_probs.data(), *r_probs_buf, 0,
                                                 router_probs.size() * sizeof(float)))) return st;

                std::vector<float> moe_accum_host(static_cast<std::size_t>(seq_q) * H, 0.0f);
                const std::size_t tok_h_bytes = static_cast<std::size_t>(H) * sizeof(float);
                const std::size_t tok_ff_bytes = static_cast<std::size_t>(FF) * sizeof(float);
                std::vector<float> exp_out_host(H);

                // Stacked host fallback if experts were stored in moe_*_exps on a backend without op_moe_fused_ffn
                const bool use_stacked_fallback = lw.experts.empty() && lw.moe_gate_exps.buf != nullptr;
                const std::size_t g_eb = static_cast<std::size_t>(FF) * dtype_nbytes(lw.moe_gate_exps.dtype, H);
                const std::size_t u_eb = static_cast<std::size_t>(FF) * dtype_nbytes(lw.moe_up_exps.dtype, H);
                const std::size_t d_eb = static_cast<std::size_t>(H) * dtype_nbytes(lw.moe_down_exps.dtype, FF);

                for (uint32_t t = 0; t < seq_q; ++t) {
                    std::vector<std::pair<float, uint32_t>> scored;
                    scored.reserve(E);
                    for (uint32_t e = 0; e < E; ++e) scored.emplace_back(router_probs[t * E + e], e);
                    std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                                      [](const auto& a, const auto& b) {
                                          if (a.first != b.first) return a.first > b.first;
                                          return a.second < b.second;
                                      });

                    float w_sum = 0.0f;
                    for (uint32_t k = 0; k < K_top; ++k) w_sum += scored[k].first;
                    const float w_norm = (cfg_.norm_topk_prob && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;

                    for (uint32_t k = 0; k < K_top; ++k) {
                        const uint32_t eid = scored[k].second;
                        const float eweight = scored[k].first * w_norm;
                        moe_heat_.record_hit(l, eid, eweight);
                        ++stats_.moe_expert_dispatches;

                        if (use_stacked_fallback) {
                            auto e_in = *fdev.allocate(tok_h_bytes);
                            if (!(st = transfer_buffer(fdev, *ffn_norm_out, t * tok_h_bytes, fdev, *e_in, 0, tok_h_bytes))) return st;
                            auto g_b = *fdev.allocate(g_eb);
                            auto u_b = *fdev.allocate(u_eb);
                            auto d_b = *fdev.allocate(d_eb);
                            if (!(st = transfer_buffer(fdev, *lw.moe_gate_exps.buf, eid * g_eb, fdev, *g_b, 0, g_eb))) return st;
                            if (!(st = transfer_buffer(fdev, *lw.moe_up_exps.buf,   eid * u_eb, fdev, *u_b, 0, u_eb))) return st;
                            if (!(st = transfer_buffer(fdev, *lw.moe_down_exps.buf, eid * d_eb, fdev, *d_b, 0, d_eb))) return st;
                            auto e_gate = *fdev.allocate(tok_ff_bytes);
                            auto e_up   = *fdev.allocate(tok_ff_bytes);
                            auto e_act  = *fdev.allocate(tok_ff_bytes);
                            auto e_out  = *fdev.allocate(tok_h_bytes);
                            if (!(st = fdev.op_gemm(fs, *e_in, *g_b, *e_gate, {.M = 1, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.moe_gate_exps.dtype}))) return st;
                            if (!(st = fdev.op_gemm(fs, *e_in, *u_b, *e_up,   {.M = 1, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.moe_up_exps.dtype}))) return st;
                            if (!(st = fdev.op_silu_mul(fs, *e_gate, *e_up, *e_act, {.count = FF, .gelu = cfg_.use_gelu}))) return st;
                            if (!(st = fdev.op_gemm(fs, *e_act, *d_b, *e_out, {.M = 1, .N = H, .K = FF, .trans_b = true, .b_dtype = lw.moe_down_exps.dtype}))) return st;
                            if (!(st = fdev.copy_from_device(exp_out_host.data(), *e_out, 0, tok_h_bytes))) return st;
                        } else {
                            const auto& ew = lw.experts[eid];
                            Device& edev = *ew.device;
                            Stream& es = edev.default_stream();
                            auto e_in = *edev.allocate(tok_h_bytes);
                            if (!(st = transfer_buffer(fdev, *ffn_norm_out, t * tok_h_bytes, edev, *e_in, 0, tok_h_bytes))) return st;
                            auto e_gate = *edev.allocate(tok_ff_bytes);
                            auto e_up   = *edev.allocate(tok_ff_bytes);
                            auto e_act  = *edev.allocate(tok_ff_bytes);
                            auto e_out  = *edev.allocate(tok_h_bytes);
                            if (!(st = edev.op_gemm(es, *e_in, *ew.gate.buf, *e_gate, {.M = 1, .N = FF, .K = H, .trans_b = true, .b_dtype = ew.gate.dtype}))) return st;
                            if (!(st = edev.op_gemm(es, *e_in, *ew.up.buf,   *e_up,   {.M = 1, .N = FF, .K = H, .trans_b = true, .b_dtype = ew.up.dtype}))) return st;
                            if (!(st = edev.op_silu_mul(es, *e_gate, *e_up, *e_act, {.count = FF, .gelu = cfg_.use_gelu}))) return st;
                            if (!(st = edev.op_gemm(es, *e_act, *ew.down.buf, *e_out, {.M = 1, .N = H, .K = FF, .trans_b = true, .b_dtype = ew.down.dtype}))) return st;
                            if (!(st = edev.copy_from_device(exp_out_host.data(), *e_out, 0, tok_h_bytes))) return st;
                        }
                        float* dst_tok = moe_accum_host.data() + static_cast<std::size_t>(t) * H;
                        for (uint32_t d = 0; d < H; ++d) dst_tok[d] += eweight * exp_out_host[d];
                    }
                }
                if (!(st = fdev.copy_to_device(*moe_out_buf, 0, moe_accum_host.data(), h_bytes))) return st;
            }

            // Optional gated shared expert (Qwen3-Next / Qwen4-Exp): moe_out += sigmoid(gate_inp @ x) * shared_ffn(x)
            if (has_shexp && !shexp_ran_fused) {
                const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                auto sg_or = ensure_scratch(fdev, fsc.shexp_gate, sff_bytes);
                auto su_or = ensure_scratch(fdev, fsc.shexp_up, sff_bytes);
                auto sa_or = ensure_scratch(fdev, fsc.shexp_act, sff_bytes);
                auto so_or = ensure_scratch(fdev, fsc.shexp_out, h_bytes);
                if (!sg_or || !su_or || !sa_or || !so_or) return Status::out_of_memory("shared expert scratch failed");
                if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_gate.buf, **sg_or,
                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = lw.shexp_gate.dtype}))) return st;
                if (!(st = fdev.op_gemm(fs, *ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = lw.shexp_up.dtype}))) return st;
                if (!(st = fdev.op_silu_mul(fs, **sg_or, **su_or, **sa_or, {.count = seq_q * sff, .gelu = cfg_.use_gelu}))) return st;
                if (!(st = fdev.op_gemm(fs, **sa_or, *lw.shexp_down.buf, **so_or,
                                        {.M = seq_q, .N = H, .K = sff, .trans_b = true, .b_dtype = lw.shexp_down.dtype}))) return st;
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
                if (!(st = fdev.op_add(fs, *moe_out_buf, **so_or, *moe_out_buf, {.count = seq_q * H}))) return st;
            }

            if (cfg_.is_hc()) {
                if (seq_q == 1u && l + 1u < cfg_.num_layers && cvecs_.empty()) {
                    pending_hc_y = moe_out_buf;
                    pending_hc_inj = ffn_hc_inj;
                } else {
                    if (!(st = run_hc_write(fdev, *moe_out_buf, *ffn_hc_inj, *h_buf, seq_q))) return st;
                }
            } else {
                BufferPtr& alt_ffn_slot = (h_buf.get() == fsc.h_a.get()) ? fsc.h_b : fsc.h_a;
                auto h_next_or = ensure_scratch(fdev, alt_ffn_slot, h_bytes);
                if (!h_next_or) return h_next_or.status();
                if (!(st = fdev.op_add(fs, *h_buf, *moe_out_buf, **h_next_or, {.count = seq_q * H}))) return st;
                h_buf = *h_next_or;
            }
        }

        if (!(st = apply_layer_cvecs(l))) return st;
    }

    if (!(st = flush_pending_hc())) return st;
    kv_cache_.advance(seq_q);
    return std::make_pair(cur_dev, std::move(h_buf));
}

Status TransformerModel::run_lm_head_last_device(
    Device* cur_dev, Buffer& h_buf, uint32_t seq_q,
    Device*& out_ldev, BufferPtr& out_logits_buf) {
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
    if (cfg_.is_hc()) {
        if (!(st = run_hc_read(ldev, *norm_in, output_hc_, **final_norm_or, nullptr, 1))) return st;
    } else {
        if (!(st = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **final_norm_or,
                                   {.rows = 1, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.rms_norm_add_one}))) return st;
    }

    const std::size_t logits_bytes = static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float);
    auto logits_buf_or = ensure_scratch(ldev, lsc.logits, logits_bytes);
    if (!logits_buf_or) return logits_buf_or.status();
    if (!(st = ldev.op_gemm(ls, **final_norm_or, *lm_head_.buf, **logits_buf_or,
                            {.M = 1, .N = cfg_.vocab_size, .K = H, .trans_b = true, .b_dtype = lm_head_.dtype}))) return st;

    out_ldev = &ldev;
    out_logits_buf = *logits_buf_or;
    return Status::ok();
}

StatusOr<std::vector<float>> TransformerModel::finalize_logits_from_device(
    Device& ldev, const Buffer& logits_buf) {
    const std::size_t logits_bytes = static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float);
    std::vector<float> logits(cfg_.vocab_size);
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
    Device* ldev = nullptr;
    BufferPtr logits_buf;
    Status st = run_lm_head_last_device(cur_dev, h_buf, seq_q, ldev, logits_buf);
    if (!st) return st;
    return finalize_logits_from_device(*ldev, *logits_buf);
}

StatusOr<std::vector<float>> TransformerModel::forward(std::span<const int32_t> tokens,
                                                       uint32_t pos_offset) {
    if (tokens.size() > 1u) {
        // Prefill may grow scratch buffers -> invalidate any previously captured decode graph.
        if (decode_graph_state_ == DecodeGraphState::Captured ||
            decode_graph_state_ == DecodeGraphState::Warmed) {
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
                if (cfg_.embedding_scale != 1.0f) {
                    for (uint32_t d = 0; d < H; ++d) emb_host[d] *= cfg_.embedding_scale;
                }
            }
            if (!(st = dev.copy_to_device(**h_or, 0, emb_host.data(), h_bytes))) return st;
        } else {
            auto ids_or = ensure_scratch(dev, esc.ids, sizeof(int32_t));
            if (!ids_or) return ids_or.status();
            if (!(st = dev.copy_to_device(**ids_or, 0, tokens.data(), sizeof(int32_t)))) return st;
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
                if (cap_st.is_ok()) {
                    cap_st = run_lm_head_last_device(trunk_or->first, *trunk_or->second, 1u, ldev, logits_buf);
                }
                pre_uploaded_decode_ = false;
                Status end_st = dev.end_decode_graph_capture();
                if (cap_st.is_ok() && end_st.is_ok()) {
                    decode_graph_state_ = DecodeGraphState::Captured;
                    decode_graph_dev_ = &dev;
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

    auto trunk_or = forward_trunk(tokens, pos_offset);
    if (!trunk_or) return trunk_or.status();
    return run_lm_head_last(trunk_or->first, *trunk_or->second, static_cast<uint32_t>(tokens.size()));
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
            if (cfg_.embedding_scale != 1.0f) {
                for (uint32_t d = 0; d < H; ++d) emb_host[d] *= cfg_.embedding_scale;
            }
        }
        if (!(st = dev.copy_to_device(*esc.h_a, 0, emb_host.data(), h_bytes))) return st;
    } else {
        if (!(st = dev.copy_to_device(*esc.ids, 0, one, sizeof(int32_t)))) return st;
    }

    if (ple_layer_count_ == 1u && ple_table_.valid()) {
        const uint32_t ple_ed = ple_state_.embed_dim();
        const std::size_t ple_bytes = static_cast<std::size_t>(ple_ed) * sizeof(float);
        std::vector<float> ple_emb_h(ple_ed, 0.0f);
        ple_hash_and_gather_f32(ple_state_, ple_table_, std::span<const int32_t>(one, 1),
                                cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                cfg_.ple_head_offsets, ple_emb_h.data());
        if (!(st = dev.copy_to_device(*esc.ple_emb, 0, ple_emb_h.data(), ple_bytes))) return st;
    }

    if (!(st = kv_cache_.ensure_blocks_for(pos_offset + 1u))) return st;
    if (!(st = dev.launch_decode_graph(pos_offset))) return st;
    kv_cache_.advance(1u);
    if (cfg_.is_moe()) {
        stats_.moe_expert_dispatches += static_cast<uint64_t>(cfg_.num_layers) * cfg_.num_experts_per_tok;
    }
    return dev.op_argmax(dev.default_stream(), *esc.logits, cfg_.vocab_size);
}

StatusOr<std::vector<float>> TransformerModel::lookup_embeddings(std::span<const int32_t> tokens) {
    if (tokens.empty()) return std::vector<float>{};
    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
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
                               .weight_dtype = token_embd_.dtype, .scale = cfg_.embedding_scale,
                           });
    if (!st) return st;
    std::vector<float> out(static_cast<std::size_t>(seq_q) * H);
    st = dev->copy_from_device(out.data(), **h_or, 0, out.size() * sizeof(float));
    if (!st) return st;
    return out;
}

StatusOr<std::vector<float>> TransformerModel::forward_embeddings(
    std::span<const float> embeddings, uint32_t pos_offset) {
    const uint32_t H = cfg_.hidden_size;
    if (embeddings.empty() || H == 0 || (embeddings.size() % H) != 0) {
        return Status::invalid_argument("forward_embeddings() requires non-empty multiple of hidden_size");
    }
    const uint32_t seq_q = static_cast<uint32_t>(embeddings.size() / H);
    Device* cur_dev = plan_.embed_device;
    auto h_or = cur_dev->allocate(embeddings.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!h_or) return h_or.status();
    Status st = cur_dev->copy_to_device(**h_or, 0, embeddings.data(), (*h_or)->size_bytes());
    if (!st) return st;

    auto trunk_or = forward_trunk_from_embeddings(cur_dev, std::move(*h_or), seq_q, pos_offset);
    if (!trunk_or) return trunk_or.status();
    return run_lm_head_last(trunk_or->first, *trunk_or->second, seq_q);
}

StatusOr<std::vector<std::vector<float>>> TransformerModel::forward_logits_batch(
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
    auto all_h = *ldev.allocate(all_in_bytes);
    Status st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, *all_h, 0, all_in_bytes);
    if (!st) return st;

    auto final_norm = *ldev.allocate(all_h_bytes);
    if (cfg_.is_hc()) {
        if (!(st = run_hc_read(ldev, *all_h, output_hc_, *final_norm, nullptr, seq_q))) return st;
    } else {
        if (!(st = ldev.op_rmsnorm(ls, *all_h, *output_norm_.buf, *final_norm,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.rms_norm_add_one}))) return st;
    }

    const std::size_t total_logits = static_cast<std::size_t>(seq_q) * cfg_.vocab_size;
    auto logits_buf = *ldev.allocate(total_logits * sizeof(float));
    if (!(st = ldev.op_gemm(ls, *final_norm, *lm_head_.buf, *logits_buf,
                            {.M = seq_q, .N = cfg_.vocab_size, .K = H, .trans_b = true, .b_dtype = lm_head_.dtype}))) return st;

    std::vector<float> flat(total_logits);
    if (!(st = ldev.copy_from_device(flat.data(), *logits_buf, 0, total_logits * sizeof(float)))) {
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

StatusOr<std::vector<float>> TransformerModel::embed(std::span<const int32_t> tokens) {
    if (tokens.empty()) {
        return Status::invalid_argument("embed() called with empty token span");
    }
    // Embeddings run an independent full-sequence pass without mutating conversation prefix state.
    kv_cache_.reset();
    cached_prefix_tokens_.clear();

    auto trunk_or = forward_trunk(tokens, 0);
    if (!trunk_or) return trunk_or.status();
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t all_in_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    const std::size_t all_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Device& ldev = *plan_.lm_head_device;
    auto all_h = *ldev.allocate(all_in_bytes);
    Status st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, *all_h, 0, all_in_bytes);
    if (!st) return st;

    auto normed = *ldev.allocate(all_bytes);
    if (cfg_.is_hc()) {
        if (!(st = run_hc_read(ldev, *all_h, output_hc_, *normed, nullptr, seq_q))) return st;
    } else {
        if (!(st = ldev.op_rmsnorm(ldev.default_stream(), *all_h, *output_norm_.buf, *normed,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.rms_norm_add_one}))) return st;
    }

    std::vector<float> host_h(static_cast<std::size_t>(seq_q) * H);
    if (!(st = ldev.copy_from_device(host_h.data(), *normed, 0, all_bytes))) return st;

    // Mean-pool across sequence length + L2-normalize.
    std::vector<float> emb(H, 0.0f);
    const float inv_seq = 1.0f / static_cast<float>(seq_q);
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* row = host_h.data() + static_cast<std::size_t>(t) * H;
        for (uint32_t d = 0; d < H; ++d) emb[d] += row[d] * inv_seq;
    }
    double norm_sq = 0.0;
    for (float v : emb) norm_sq += static_cast<double>(v) * v;
    const float inv_norm = norm_sq > 1e-12 ? static_cast<float>(1.0 / std::sqrt(norm_sq)) : 1.0f;
    for (float& v : emb) v *= inv_norm;

    kv_cache_.reset();
    return emb;
}

StatusOr<std::vector<int32_t>> TransformerModel::generate(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("generate() requires at least 1 prompt token");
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
    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_decode;
    int32_t next_tok = sampler.sample(*logits_or);
    const bool greedy_fast = (sampler_cfg.temperature <= 0.0f);
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_tok);
        ++stats_.generated_tokens;
        if (on_token) on_token(next_tok);
        if (next_tok == cfg_.eos_token_id || step + 1 == max_new_tokens) {
            break;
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
        next_tok = sampler.sample(*logits_or);
        ++pos;
    }
    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}

} // namespace si
