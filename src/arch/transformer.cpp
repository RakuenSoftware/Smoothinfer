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

Status TransformerModel::transfer_buffer(Device& src_dev, const Buffer& src, std::size_t src_off,
                                         Device& dst_dev, Buffer& dst, std::size_t dst_off,
                                         std::size_t bytes) {
    if (&src_dev != &dst_dev) {
        ++stats_.cross_device_transfers;
        stats_.cross_device_bytes += bytes;
    }
    return TransferEngine::copy(src_dev, src, src_off, dst_dev, dst, dst_off, bytes);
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

void TransformerModel::apply_qs_policy_to_devices() noexcept {
    auto sync_dev = [&](Device* d) noexcept {
        if (!d) return;
        const QsPolicy cur = d->qs_policy();
        if (cur.policy_id != qs_policy_.policy_id ||
            cur.act_levels != qs_policy_.act_levels ||
            cur.tier != qs_policy_.tier) {
            d->set_qs_policy(qs_policy_);
        }
    };
    sync_dev(plan_.embed_device);
    sync_dev(plan_.lm_head_device);
    for (Device* d : plan_.active_devices) sync_dev(d);
}

Status TransformerModel::run_linear(Device& gpu_dev, Device* npu_dev, uint32_t npu_thresh,
                                    const Buffer& a, const WeightBuf& w, Buffer& c,
                                    uint32_t M, uint32_t N, uint32_t K, bool reuse_a_preq,
                                    QsGemmRole qs_role) {
    Status st;
    // Pinned-RAM PCIe -> discrete GPU Tensor Core prefill streaming for CPU-offloaded dense layers (e.g. Gemma 4 31B!):
    // Decode (M < 32) stays on CPU DDR5 AVX-VNNI (50.9 GB/s > 24 GB/s PCIe); prefill (M >= 32) streams to GPU Tensor Cores!
    if (gpu_dev.info().kind == DeviceKind::Cpu && dense_prefill_gpu_ != nullptr &&
        w.w8a8_act_mode == W8A8ActMode::None &&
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
                                   .alpha = w.tensor_scale, .b_dtype = w.dtype, .nvfp4_uniform_d = ud,
                                   .qs_role = qs_role});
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
    const bool has_npu_w = (npu_dev != nullptr && w.npu_buf != nullptr && w.w8a8_act_mode == W8A8ActMode::None);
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
                                     make_gemm_params(w, M, N, K, reuse_a_preq, 0.0f, 0u, 0u, 0u, 1.0f, qs_role));
                if (st) record_gemm_telemetry(gpu_dev, w, M);
            }
        }
    } else if (gpu_dev.info().kind == DeviceKind::Cpu && M >= 16u && !active_lora_ &&
               w.w8a8_act_mode == W8A8ActMode::None &&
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
                                       .alpha = w.tensor_scale, .b_dtype = w.dtype, .qs_role = qs_role});
            if (st) st = gdev.copy_from_device(c.host_ptr(), **gc_or, 0u, c_bytes);
        } else {
            st = gpu_dev.op_gemm(gpu_dev.default_stream(), a, *w.buf, c,
                                 make_gemm_params(w, M, N, K, reuse_a_preq, 0.0f, 0u, 0u, 0u, 1.0f, qs_role));
            if (st) record_gemm_telemetry(gpu_dev, w, M);
        }
    } else {
        st = gpu_dev.op_gemm(gpu_dev.default_stream(), a, *w.buf, c,
                             make_gemm_params(w, M, N, K, reuse_a_preq, 0.0f, 0u, 0u, 0u, 1.0f, qs_role));
        if (st) record_gemm_telemetry(gpu_dev, w, M);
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
            float* emb_ptr = nullptr;
            std::vector<float> emb_fallback;
            bool is_pinned = false;
            if (!esc.emb_pin || esc.emb_pin->size_bytes() < h_bytes) {
                auto pb = cur_dev->allocate(h_bytes, MemDomain::HostPinned);
                if (pb && (*pb)->host_ptr()) esc.emb_pin = std::move(*pb);
            }
            if (esc.emb_pin && esc.emb_pin->size_bytes() >= h_bytes && esc.emb_pin->host_ptr()) {
                emb_ptr = static_cast<float*>(esc.emb_pin->host_ptr());
                is_pinned = true;
            } else {
                emb_fallback.resize(static_cast<std::size_t>(seq_q) * H);
                emb_ptr = emb_fallback.data();
            }
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
            auto gather_range = [&](uint32_t t0, uint32_t t1) {
                for (uint32_t t = t0; t < t1; ++t) {
                    const int32_t tid = tokens[t];
                    float* dst = emb_ptr + static_cast<std::size_t>(t) * H;
                    if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                        dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                        if (escale != 1.0f) {
                            for (uint32_t d = 0; d < H; ++d) dst[d] *= escale;
                        }
                        if (cfg_.embed_norm) {
                            float ss = 0.0f;
                            for (uint32_t d = 0; d < H; ++d) ss += dst[d] * dst[d];
                            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                            for (uint32_t d = 0; d < H; ++d) dst[d] *= inv_rms;
                        }
                    } else {
                        std::memset(dst, 0, static_cast<std::size_t>(H) * sizeof(float));
                    }
                }
            };
            if (seq_q >= 32u) {
                const uint32_t nt = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
                std::vector<std::thread> ths;
                ths.reserve(nt);
                const uint32_t chunk = (seq_q + nt - 1u) / nt;
                for (uint32_t i = 0u; i < nt; ++i) {
                    const uint32_t a = i * chunk;
                    const uint32_t b = std::min<uint32_t>(seq_q, a + chunk);
                    if (a < b) ths.emplace_back(gather_range, a, b);
                }
                for (auto& th : ths) th.join();
            } else {
                gather_range(0u, seq_q);
            }
            if (is_pinned) {
                if (!(st = cur_dev->copy_to_device_async(cur_dev->default_stream(), *h_buf, 0, emb_ptr, h_bytes))) {
                    if (!(st = cur_dev->copy_to_device(*h_buf, 0, emb_ptr, h_bytes))) return st;
                }
            } else {
                if (!(st = cur_dev->copy_to_device(*h_buf, 0, emb_ptr, h_bytes))) return st;
            }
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

Status TransformerModel::run_symmetric_swa_attn(Device& dev,
                                     const Buffer& qb, const Buffer& kb, const Buffer& vb, Buffer& ob,
                                     uint32_t sq, uint32_t skv, uint32_t poff,
                                     uint32_t n_heads, uint32_t n_kv_heads, uint32_t hd,
                                     float scale, uint32_t sliding_window) {
    const uint32_t half_w = sliding_window / 2u;
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(hd)));
    const uint32_t gqa_rep = std::max<uint32_t>(1u, n_heads / std::max<uint32_t>(1u, n_kv_heads));
    const std::size_t q_dim = static_cast<std::size_t>(n_heads) * hd;
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv_heads) * hd;
    std::vector<float> qh(static_cast<std::size_t>(sq) * q_dim);
    std::vector<float> kh(static_cast<std::size_t>(skv) * kv_dim);
    std::vector<float> vh(static_cast<std::size_t>(skv) * kv_dim);
    std::vector<float> oh(static_cast<std::size_t>(sq) * q_dim, 0.0f);
    Status st = dev.copy_from_device(qh.data(), qb, 0u, qh.size() * sizeof(float));
    if (!st) return st;
    if (!(st = dev.copy_from_device(kh.data(), kb, 0u, kh.size() * sizeof(float)))) return st;
    if (!(st = dev.copy_from_device(vh.data(), vb, 0u, vh.size() * sizeof(float)))) return st;
    std::vector<float> sc(skv);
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
                dp *= eff_scale;
                sc[tk] = dp;
                if (dp > mx) mx = dp;
            }
            float es = 0.0f;
            for (uint32_t tk = lo; tk < hi; ++tk) { sc[tk] = std::exp(sc[tk] - mx); es += sc[tk]; }
            const float inv_e = 1.0f / std::max(es, 1e-12f);
            float* ov = oh.data() + (static_cast<std::size_t>(tq) * n_heads + h) * hd;
            for (uint32_t tk = lo; tk < hi; ++tk) {
                const float pr = sc[tk] * inv_e;
                const float* vv = vh.data() + (static_cast<std::size_t>(tk) * n_kv_heads + kvh) * hd;
                for (uint32_t d = 0u; d < hd; ++d) ov[d] += pr * vv[d];
            }
        }
    }
    return dev.copy_to_device(ob, 0u, oh.data(), oh.size() * sizeof(float));
}

struct TrunkRunner {
    using LayerWeights  = TransformerModel::LayerWeights;
    using DeviceScratch = TransformerModel::DeviceScratch;
    using MhcWeights    = TransformerModel::MhcWeights;
    using TrunkProfile  = TransformerModel::TrunkProfile;
    using HoistedMoeState = TransformerModel::HoistedMoeState;

    TransformerModel& self;
    const ModelConfig& cfg;
    Device* cur_dev;
    BufferPtr h_buf;
    uint32_t seq_q;
    uint32_t pos_offset;
    std::span<const int32_t> tokens;
    bool prune_shared_kv_to_last;
    bool skip_shared_kv_layers;

    const uint32_t kv_advance_tokens;
    const uint32_t H;
    const uint32_t HC;
    const uint32_t stream_dim;
    const uint32_t first_shared_kv_layer;
    const uint32_t ar_blk;
    std::size_t h_bytes;
    std::size_t stream_bytes;

    std::vector<std::pair<uint32_t, uint32_t>> mm_bidir_spans;
    BufferPtr g4_ple_all_buf;
    Device* g4_ple_dev = nullptr;
    BufferPtr pending_hc_y;
    BufferPtr pending_hc_inj;
    BufferPtr precomputed_attn_norm;
    uint32_t streamed_ffn_cursor = 0u;
    TrunkProfile prof;

    std::vector<std::vector<float>> ar_blocks;
    std::vector<float> ar_partial;
    bool ar_has_partial = false;
    uint32_t ar_sublayer_in_blk = 0u;

    TrunkRunner(TransformerModel& m, Device* dev, BufferPtr h, uint32_t sq, uint32_t po,
                std::span<const int32_t> toks, bool prune_kv, bool skip_kv)
        : self(m),
          cfg(m.cfg_),
          cur_dev(dev),
          h_buf(std::move(h)),
          seq_q(sq),
          pos_offset(po),
          tokens(toks),
          prune_shared_kv_to_last(prune_kv),
          skip_shared_kv_layers(skip_kv),
          kv_advance_tokens(sq),
          H(m.cfg_.hidden_size),
          HC((m.cfg_.is_hc() || m.cfg_.is_mhc()) ? m.cfg_.hc_count : 1u),
          stream_dim(HC * m.cfg_.hidden_size),
          first_shared_kv_layer((m.cfg_.num_kv_shared_layers > 0u && m.cfg_.num_kv_shared_layers < m.cfg_.num_layers)
                                    ? (m.cfg_.num_layers - m.cfg_.num_kv_shared_layers)
                                    : m.cfg_.num_layers),
          ar_blk(m.cfg_.attn_res_block_size),
          h_bytes(static_cast<std::size_t>(sq) * m.cfg_.hidden_size * sizeof(float)),
          stream_bytes(static_cast<std::size_t>(sq) * stream_dim * sizeof(float)),
          g4_ple_dev(dev) {}

    StatusOr<BufferPtr> ensure_alt_h_buf(Device& dev, DeviceScratch& sc, std::size_t bytes) {
        BufferPtr& alt = (h_buf.get() == sc.h_a.get()) ? sc.h_b : sc.h_a;
        return self.ensure_scratch(dev, alt, bytes);
    }

    std::pair<bool, bool> preq_flags_for(DType next_proj_dt) const noexcept {
        const bool want_f16 = (seq_q <= 6u) &&
            (next_proj_dt == DType::NVFP4_SPLIT || next_proj_dt == DType::MXFP8);
        const bool want_q8 = !want_f16 && (seq_q <= 6u) && ((H & 31u) == 0u) &&
            (next_proj_dt == DType::Q8_0 || next_proj_dt == DType::Q4_K || next_proj_dt == DType::Q6_K);
        return {want_f16, want_q8};
    }

    Status flush_pending_hc() {
        if (!pending_hc_y || !pending_hc_inj) return Status::ok();
        Status r = self.run_hc_write(*cur_dev, *pending_hc_y, *pending_hc_inj, *h_buf, seq_q);
        pending_hc_y.reset();
        pending_hc_inj.reset();
        return r;
    }

    Status handoff_hidden_to(Device* target_dev, BufferPtr* shortcut_buf = nullptr) {
        if (cur_dev == target_dev) return Status::ok();
        if (Status st = flush_pending_hc(); !st) return st;
        auto& nsc = self.scratch_for(*target_dev);
        auto next_h = self.ensure_scratch(*target_dev, nsc.h_a, stream_bytes);
        if (!next_h) return next_h.status();
        if (Status st = self.transfer_buffer(*cur_dev, *h_buf, 0, *target_dev, **next_h, 0, stream_bytes); !st) {
            return st;
        }
        if (shortcut_buf && *shortcut_buf) {
            auto sc_dst = self.ensure_scratch(*target_dev, nsc.moe_shortcut, h_bytes);
            if (!sc_dst) return sc_dst.status();
            if (Status st = self.transfer_buffer(*cur_dev, **shortcut_buf, 0, *target_dev, **sc_dst, 0, h_bytes); !st) {
                return st;
            }
            *shortcut_buf = *sc_dst;
        }
        h_buf = *next_h;
        cur_dev = target_dev;
        return Status::ok();
    }

    Status apply_layer_cvecs(uint32_t layer_idx) {
        if (self.cvecs_.empty()) return Status::ok();
        bool any = false;
        for (const auto& cv : self.cvecs_) {
            if (cv && cv->has_layer(layer_idx)) { any = true; break; }
        }
        if (!any) return Status::ok();
        std::vector<float> h_host(static_cast<std::size_t>(seq_q) * H);
        if (Status r = cur_dev->copy_from_device(h_host.data(), *h_buf, 0, h_bytes); !r) return r;
        for (const auto& cv : self.cvecs_) {
            if (cv) cv->apply_inplace(layer_idx, h_host.data(), seq_q);
        }
        return cur_dev->copy_to_device(*h_buf, 0, h_host.data(), h_bytes);
    }

    Status run_block_attn_res(Device& dev, const std::vector<float>& q, const std::vector<float>& nw) {
        if (ar_blk == 0u || q.empty()) return Status::ok();
        std::vector<const float*> ptrs;
        ptrs.reserve(ar_blocks.size() + (ar_has_partial ? 1u : 0u));
        for (const auto& b : ar_blocks) ptrs.push_back(b.data());
        if (ar_has_partial) ptrs.push_back(ar_partial.data());
        std::vector<float> mixed(static_cast<std::size_t>(seq_q) * H);
        arch_block_attn_res_mix_f32(ptrs.data(), static_cast<uint32_t>(ptrs.size()),
                                    q.data(), nw.empty() ? nullptr : nw.data(),
                                    mixed.data(), seq_q, H, cfg.rms_norm_eps);
        auto h_or = ensure_alt_h_buf(dev, self.scratch_for(dev), h_bytes);
        if (!h_or) return h_or.status();
        if (Status cst = dev.copy_to_device(**h_or, 0, mixed.data(), h_bytes); !cst) return cst;
        h_buf = *h_or;
        return Status::ok();
    }

    Status update_block_attn_res(Device& dev, const Buffer& sub_out) {
        if (ar_blk == 0u) return Status::ok();
        std::vector<float> y_h(static_cast<std::size_t>(seq_q) * H);
        if (Status cst = dev.copy_from_device(y_h.data(), sub_out, 0, h_bytes); !cst) return cst;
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
    }

    Status run_mhc_pre(Device& dev, Stream& s, const MhcWeights& mhc,
                       const Buffer* norm_w, Buffer& out_buf,
                       std::vector<float>& post_v, std::vector<float>& res_v) {
        std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
        if (Status r = dev.copy_from_device(xs.data(), *h_buf, 0, stream_bytes); !r) return r;
        std::vector<float> xin(static_cast<std::size_t>(seq_q) * H);
        post_v.resize(static_cast<std::size_t>(seq_q) * HC);
        res_v.resize(static_cast<std::size_t>(seq_q) * HC * HC);
        arch_mhc_pre_f32(xs.data(), seq_q, HC, H,
                         mhc.rms_w.empty() ? nullptr : mhc.rms_w.data(), cfg.rms_norm_eps,
                         mhc.phi_pre.empty() ? nullptr : mhc.phi_pre.data(),
                         mhc.phi_post.empty() ? nullptr : mhc.phi_post.data(),
                         mhc.phi_res.empty() ? nullptr : mhc.phi_res.data(),
                         mhc.alpha_pre, mhc.alpha_post, mhc.alpha_res,
                         mhc.b_pre.empty() ? nullptr : mhc.b_pre.data(),
                         mhc.b_post.empty() ? nullptr : mhc.b_post.data(),
                         mhc.b_res.empty() ? nullptr : mhc.b_res.data(),
                         xin.data(), post_v.data(), res_v.data());
        if (Status r = dev.copy_to_device(out_buf, 0, xin.data(), h_bytes); !r) return r;
        if (norm_w) {
            return dev.op_rmsnorm(s, out_buf, *norm_w, out_buf,
                                  {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                   .add_one = cfg.rms_norm_add_one});
        }
        return Status::ok();
    }

    Status run_mhc_post(Device& dev, const Buffer& sub_out,
                        const std::vector<float>& post_v, const std::vector<float>& res_v) {
        std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
        std::vector<float> y_h(static_cast<std::size_t>(seq_q) * H);
        if (Status r = dev.copy_from_device(xs.data(), *h_buf, 0, stream_bytes); !r) return r;
        if (Status r = dev.copy_from_device(y_h.data(), sub_out, 0, h_bytes); !r) return r;
        arch_mhc_post_res_f32(xs.data(), y_h.data(), post_v.data(), res_v.data(), seq_q, HC, H);
        return dev.copy_to_device(*h_buf, 0, xs.data(), stream_bytes);
    }

    Status run_fused_add_next_norm(Device& dev, Stream& s, const Buffer& sub_out,
                                   const Buffer* post_norm_w, const Buffer& next_norm_w,
                                   DType next_proj_dt, Buffer& h_next, Buffer& norm_next) {
        if (post_norm_w) {
            const float post_eps = (cfg.post_norm_eps > 0.0f) ? cfg.post_norm_eps : cfg.rms_norm_eps;
            const auto [want_f16_preq, want_q8_preq] = preq_flags_for(next_proj_dt);
            if ((want_f16_preq || want_q8_preq) &&
                dev.op_postnorm_add_prenorm(s, sub_out, *h_buf, *post_norm_w, next_norm_w,
                                            h_next, norm_next, seq_q, H, post_eps, cfg.rms_norm_eps,
                                            cfg.rms_norm_add_one, want_f16_preq, 1.0f, want_q8_preq).is_ok()) {
                return Status::ok();
            }
            return dev.op_postnorm_add_rmsnorm(s, *h_buf, sub_out, *post_norm_w, next_norm_w,
                                               h_next, norm_next, seq_q, H, post_eps,
                                               cfg.rms_norm_add_one, cfg.rms_norm_eps, cfg.rms_norm_add_one);
        }
        return dev.op_add_rmsnorm(s, *h_buf, sub_out, next_norm_w, h_next, norm_next,
                                  {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                   .add_one = cfg.rms_norm_add_one});
    }

    // Gemma 3 / Gemma 4 Unified bidirectional attention over contiguous image/audio/video spans
    // (matches HF modeling_gemma4_unified.py use_bidirectional_attention="vision" covering both
    // mm_token_type_ids == 1 [vision] and == 2 [audio]).
    void build_mm_bidir_spans() {
        if (!(seq_q > 1u && cfg.is_causal_attn() && tokens.size() == seq_q &&
              (self.has_vision() || self.has_audio()) &&
              (cfg.arch == "gemma4" || cfg.arch == "gemma3" || cfg.arch == "gemma4_unified"))) {
            return;
        }
        auto resolve_mm = [&](int32_t a, int32_t b, std::initializer_list<std::string_view> names) -> int32_t {
            if (a >= 0) return a;
            if (b >= 0) return b;
            if (self.tokenizer_.valid()) {
                for (std::string_view nm : names) {
                    const int32_t id = self.tokenizer_.token_to_id(nm);
                    if (id >= 0) return id;
                }
            }
            return -1;
        };
        const int32_t img_id = resolve_mm(self.vision_encoder_ ? self.vision_encoder_->config().image_token_id : -1,
                                          cfg.vision.image_token_id, {"<|image|>", "<image_soft_token>"});
        const int32_t aud_id = resolve_mm(self.audio_encoder_ ? self.audio_encoder_->config().audio_token_id : -1,
                                          cfg.audio.audio_token_id, {"<|audio|>", "<audio_soft_token>"});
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

    // Optional Gemma 4 E2B/E4B Per-Layer Embeddings: project initial embeddings + add scaled token PLE table.
    Status prepare_gemma4_ple() {
        if (!(cfg.gemma4_ple_dim > 0u && self.ple_table_.valid() &&
              self.g4_ple_model_proj_.buf && self.g4_ple_proj_norm_.buf)) {
            return Status::ok();
        }
        const uint32_t pd = cfg.gemma4_ple_dim;
        const uint32_t L = cfg.num_layers;
        const uint32_t total_pd = L * pd;
        const std::size_t ple_all_bytes = static_cast<std::size_t>(seq_q) * total_pd * sizeof(float);
        auto& psc = self.scratch_for(*cur_dev);
        auto ptok_or = self.ensure_scratch(*cur_dev, psc.g4_ple_tok, ple_all_bytes);
        auto pall_or = self.ensure_scratch(*cur_dev, psc.g4_ple_all, ple_all_bytes);
        if (!ptok_or || !pall_or) return Status::out_of_memory("Gemma 4 PLE scratch alloc failed");
        if (!(self.pre_uploaded_decode_ && seq_q == 1u)) {
            std::vector<float> ptok_h(static_cast<std::size_t>(seq_q) * total_pd, 0.0f);
            const float tok_scale = std::sqrt(static_cast<float>(pd)) / std::sqrt(2.0f);
            const auto* tb = static_cast<const uint8_t*>(self.ple_table_.data);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const int32_t tid = (t < tokens.size()) ? tokens[t] : 0;
                if (tid >= 0 && static_cast<uint64_t>(tid) < self.ple_table_.num_rows) {
                    float* dst = ptok_h.data() + static_cast<std::size_t>(t) * total_pd;
                    dequantize_row(self.ple_table_.dtype, tb + static_cast<uint64_t>(tid) * self.ple_table_.row_bytes, dst, total_pd);
                    for (uint32_t i = 0; i < total_pd; ++i) dst[i] *= tok_scale;
                }
            }
            if (Status st = cur_dev->copy_to_device(**ptok_or, 0, ptok_h.data(), ple_all_bytes); !st) return st;
        }
        Stream& ps = cur_dev->default_stream();
        if (Status st = cur_dev->op_gemm(ps, *h_buf, *self.g4_ple_model_proj_.buf, **pall_or,
                                         {.M = seq_q, .N = total_pd, .K = H, .trans_b = true,
                                          .alpha = self.g4_ple_model_proj_.tensor_scale,
                                          .b_dtype = self.g4_ple_model_proj_.dtype}); !st) return st;
        if (Status st = cur_dev->op_rmsnorm(ps, **pall_or, *self.g4_ple_proj_norm_.buf, **pall_or,
                                            {.rows = seq_q * L, .cols = pd,
                                             .eps = cfg.rms_norm_eps * static_cast<float>(H),
                                             .add_one = false}); !st) return st;
        if (Status st = cur_dev->op_add(ps, **pall_or, **ptok_or, **pall_or, {.count = seq_q * total_pd}); !st) return st;
        g4_ple_all_buf = *pall_or;
        g4_ple_dev = cur_dev;
        return Status::ok();
    }

    // Optional encoder position_embeddings + token_type_embeddings + embeddings.LayerNorm (BERT/RoBERTa/XLM-R/Jina-v3/ModernBERT).
    Status apply_encoder_pos_type_ln() {
        if (self.pos_embd_host_.empty() && self.token_type_embd_host_.empty() && self.embed_ln_w_.empty()) {
            return Status::ok();
        }
        std::vector<float> eh(static_cast<std::size_t>(seq_q) * H);
        if (cur_dev->info().kind == DeviceKind::Cpu && h_buf->host_ptr()) {
            std::memcpy(eh.data(), h_buf->host_ptr(), h_bytes);
        } else if (Status st = cur_dev->copy_from_device(eh.data(), *h_buf, 0, h_bytes); !st) {
            return st;
        }
        if (!self.pos_embd_host_.empty() && self.pos_embd_rows_ > 0u) {
            for (uint32_t t = 0u; t < seq_q; ++t) {
                const uint32_t pid = std::min<uint32_t>(pos_offset + t + cfg.pos_emb_offset, self.pos_embd_rows_ - 1u);
                const float* prow = self.pos_embd_host_.data() + static_cast<std::size_t>(pid) * H;
                float* dst = eh.data() + static_cast<std::size_t>(t) * H;
                for (uint32_t d = 0u; d < H; ++d) dst[d] += prow[d];
            }
        }
        if (!self.token_type_embd_host_.empty() && self.token_type_embd_rows_ > 0u) {
            for (uint32_t t = 0u; t < seq_q; ++t) {
                const uint32_t tid = (t < self.active_token_type_ids_.size() && self.active_token_type_ids_[t] >= 0)
                    ? std::min<uint32_t>(static_cast<uint32_t>(self.active_token_type_ids_[t]), self.token_type_embd_rows_ - 1u)
                    : 0u;
                const float* trow = self.token_type_embd_host_.data() + static_cast<std::size_t>(tid) * H;
                float* dst = eh.data() + static_cast<std::size_t>(t) * H;
                for (uint32_t d = 0u; d < H; ++d) dst[d] += trow[d];
            }
        }
        if (!self.embed_ln_w_.empty()) {
            arch_layernorm_f32_rows(eh.data(), self.embed_ln_w_.data(),
                                    self.embed_ln_b_.empty() ? nullptr : self.embed_ln_b_.data(),
                                    eh.data(), seq_q, H, cfg.effective_layer_norm_eps());
        }
        if (cur_dev->info().kind == DeviceKind::Cpu && h_buf->host_ptr()) {
            std::memcpy(h_buf->host_ptr(), eh.data(), h_bytes);
            return Status::ok();
        }
        return cur_dev->copy_to_device(*h_buf, 0, eh.data(), h_bytes);
    }

    // Optional weightless embedding RMSNorm + narrow [seq_q, H] -> wide HC/mHC [seq_q, HC*H] expansion.
    Status enter_wide_stream() {
        if (cfg.embed_norm && !self.host_tok_embd_.valid() && self.weightless_emb_norm_buf_) {
            if (Status st = cur_dev->op_rmsnorm(cur_dev->default_stream(), *h_buf, *self.weightless_emb_norm_buf_, *h_buf,
                                                {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps, .add_one = false}); !st) {
                return st;
            }
        }
        if (cfg.is_hc() || cfg.is_mhc()) {
            auto& esc = self.scratch_for(*cur_dev);
            auto hw_or = self.ensure_scratch(*cur_dev, esc.h_b, stream_bytes);
            if (!hw_or) return hw_or.status();
            const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
            if (!cur_dev->op_hc_enter(cur_dev->default_stream(), *h_buf, **hw_or, hp).is_ok()) {
                std::vector<float> x_h(static_cast<std::size_t>(seq_q) * H);
                if (Status st = cur_dev->copy_from_device(x_h.data(), *h_buf, 0, h_bytes); !st) return st;
                std::vector<float> hw_h(static_cast<std::size_t>(seq_q) * stream_dim);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    for (uint32_t c = 0; c < HC; ++c) {
                        std::memcpy(hw_h.data() + (static_cast<std::size_t>(t) * HC + c) * H,
                                    x_h.data() + static_cast<std::size_t>(t) * H, H * sizeof(float));
                    }
                }
                if (Status st = cur_dev->copy_to_device(**hw_or, 0, hw_h.data(), stream_bytes); !st) return st;
            }
            h_buf = *hw_or;
        }
        return Status::ok();
    }

    void init_profiling() {
        static const bool prof_prefill_env = []() {
            const char* v = std::getenv("SI_PROFILE_PREFILL");
            return v && v[0] == '1';
        }();
        static const bool prof_decode_env = []() {
            const char* v = std::getenv("SI_PROFILE_DECODE");
            return v && v[0] == '1';
        }();
        prof.enabled = (prof_prefill_env && (seq_q > 1u)) || (prof_decode_env && (seq_q == 1u));
        if (!prof.enabled) return;
        (void)cur_dev->synchronize();
        prof.total.reset();
        prof.stage.reset();
        static bool printed_dtypes = false;
        if (!printed_dtypes && !self.layers_.empty()) {
            printed_dtypes = true;
            const auto& l0 = self.layers_[0];
            uint32_t attn_l = 0;
            for (uint32_t i = 0; i < self.layers_.size(); ++i) {
                if (!self.layers_[i].is_gdn) { attn_l = i; break; }
            }
            const auto& la = self.layers_[attn_l];
            SI_LOG_INFO("PrefillProfile dtypes: H=%u FF=%u moe_FF=%u E=%u topk=%u layers=%u HC=%u "
                        "l0(gdn=%d): qkvz=%s qkv=%s ba=%s out=%s hc_dn=%s hc_up=%s "
                        "moe(g=%s u=%s d=%s host=%d) shexp(g=%s u=%s d=%s) "
                        "l%u(attn): wq=%s wk=%s wv=%s wo=%s",
                        H, cfg.intermediate_size, cfg.moe_intermediate_size,
                        cfg.num_experts, cfg.num_experts_per_tok, cfg.num_layers, HC,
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

    Status prune_shared_kv_to_last_token() {
        if (Status st = flush_pending_hc(); !st) return st;
        auto& psc = self.scratch_for(*cur_dev);
        const std::size_t one_sbytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
        const std::size_t last_off = static_cast<std::size_t>(seq_q - 1u) * one_sbytes;
        auto h1_or = ensure_alt_h_buf(*cur_dev, psc, one_sbytes);
        if (!h1_or) return h1_or.status();
        if (Status st = self.transfer_buffer(*cur_dev, *h_buf, last_off, *cur_dev, **h1_or, 0, one_sbytes); !st) return st;
        h_buf = *h1_or;
        if (g4_ple_all_buf && g4_ple_dev) {
            const std::size_t one_ple_b = static_cast<std::size_t>(cfg.num_layers) * cfg.gemma4_ple_dim * sizeof(float);
            const std::size_t ple_last_off = static_cast<std::size_t>(seq_q - 1u) * one_ple_b;
            auto& gsc = self.scratch_for(*g4_ple_dev);
            auto p1_or = self.ensure_scratch(*g4_ple_dev, gsc.g4_ple_tok, one_ple_b);
            if (!p1_or) return p1_or.status();
            if (Status st = self.transfer_buffer(*g4_ple_dev, *g4_ple_all_buf, ple_last_off, *g4_ple_dev, **p1_or, 0, one_ple_b); !st) return st;
            g4_ple_all_buf = *p1_or;
        }
        pos_offset += (seq_q - 1u);
        seq_q = 1u;
        h_bytes = static_cast<std::size_t>(H) * sizeof(float);
        stream_bytes = one_sbytes;
        precomputed_attn_norm.reset();
        return Status::ok();
    }

    Status maybe_hoist_static_hc_moe(LayerWeights& lw, Device& adev, Stream& as, DeviceScratch& asc,
                                     const Buffer& shortcut_buf, HoistedMoeState& hoisted_moe) {
        static const bool disable_moe_hoist = []() {
            const char* v = std::getenv("SI_DISABLE_MOE_HOIST");
            return v && v[0] == '1';
        }();
        if (disable_moe_hoist || prof.enabled ||
            !lw.has_ffn || lw.attn_dev != lw.ffn_dev ||
            !lw.moe_router.buf || !lw.host_moe_up_exps.valid() || !lw.host_moe_down_exps.valid()) {
            return Status::ok();
        }
        const uint32_t E = cfg.num_experts;
        const bool is_lat = (cfg.moe_latent_size > 0 && lw.moe_latent_down.buf && lw.moe_latent_up.buf);
        const uint32_t exp_d = is_lat ? cfg.moe_latent_size : H;
        const std::size_t rl_b = static_cast<std::size_t>(seq_q) * E * sizeof(float);
        const std::size_t exp_b = static_cast<std::size_t>(seq_q) * exp_d * sizeof(float);
        auto rl_or = self.ensure_scratch(adev, asc.moe_logits, rl_b);
        float* rlp = ensure_pinned_f32(adev, asc.moe_rl_pin[hoisted_moe.pin_slot], rl_b);
        float* ltp = ensure_pinned_f32(adev, asc.moe_lat_pin[hoisted_moe.pin_slot], exp_b);
        BufferPtr li_ptr;
        bool lat_ok = true;
        if (is_lat) {
            auto li_or = self.ensure_scratch(adev, asc.moe_latent, exp_b);
            if (li_or) li_ptr = *li_or;
            else lat_ok = false;
        }
        if (!(rl_or && rlp && ltp && lat_ok)) return Status::ok();
        hoisted_moe.router_logits = *rl_or;
        hoisted_moe.latent_in = li_ptr;
        if (Status st = adev.op_gemm(as, shortcut_buf, *lw.moe_router.buf, *hoisted_moe.router_logits,
                                     {.M = seq_q, .N = E, .K = H, .trans_b = true, .b_dtype = lw.moe_router.dtype}); !st) return st;
        const Buffer& exp_src = is_lat ? *hoisted_moe.latent_in : shortcut_buf;
        if (is_lat) {
            if (Status st = adev.op_gemm(as, shortcut_buf, *lw.moe_latent_down.buf, *hoisted_moe.latent_in,
                                         {.M = seq_q, .N = exp_d, .K = H, .trans_b = true, .b_dtype = lw.moe_latent_down.dtype}); !st) return st;
        }
        if (adev.copy_from_device_async(as, rlp, *hoisted_moe.router_logits, 0, rl_b).is_ok() &&
            adev.copy_from_device_async(as, ltp, exp_src, 0, exp_b).is_ok() &&
            adev.record_compute_event(as, 2u).is_ok()) {
            hoisted_moe.rl_ptr = rlp;
            hoisted_moe.lat_ptr = ltp;
            hoisted_moe.active = true;
        }
        return Status::ok();
    }

    Status apply_standard_prenorm(Device& dev, Stream& s, const MhcWeights& mhc,
                                  const std::vector<float>& res_q, const std::vector<float>& res_norm,
                                  const Buffer* rms_w, const std::vector<float>& ln_w,
                                  const std::vector<float>& ln_b, BufferPtr& out_buf,
                                  std::vector<float>& mhc_post, std::vector<float>& mhc_res,
                                  BufferPtr* precomputed_norm = nullptr) {
        if (cfg.is_mhc() && mhc.active) {
            return run_mhc_pre(dev, s, mhc, rms_w, *out_buf, mhc_post, mhc_res);
        }
        if (ar_blk > 0u && !res_q.empty()) {
            if (Status st = run_block_attn_res(dev, res_q, res_norm); !st) return st;
            if (rms_w) {
                return dev.op_rmsnorm(s, *h_buf, *rms_w, *out_buf,
                                      {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                       .add_one = cfg.rms_norm_add_one});
            }
            out_buf = h_buf;
            return Status::ok();
        }
        if (precomputed_norm && *precomputed_norm) {
            out_buf = std::move(*precomputed_norm);
            return Status::ok();
        }
        if (!rms_w && ln_w.empty()) {
            out_buf = h_buf;
            return Status::ok();
        }
        if (cfg.use_layernorm && !ln_w.empty()) {
            return self.run_layernorm_buf(dev, *h_buf, ln_w, ln_b, *out_buf,
                                          seq_q, H, cfg.effective_layer_norm_eps());
        }
        return dev.op_rmsnorm(s, *h_buf, *rms_w, *out_buf,
                              {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                               .add_one = cfg.rms_norm_add_one});
    }

    Status prepare_attn_input(LayerWeights& lw, Device& adev, Stream& as, DeviceScratch& asc,
                              BufferPtr& norm_buf, BufferPtr& attn_hc_inj,
                              std::vector<float>& mhc_attn_post, std::vector<float>& mhc_attn_res,
                              BufferPtr& shortcut_buf, HoistedMoeState& hoisted_moe) {
        if (cfg.is_hc() && cfg.hc_static) {
            if (lw.shc_moe_read.buf && lw.ffn_pre_exp_norm.buf) {
                auto sc_or = self.ensure_scratch(adev, asc.moe_shortcut, h_bytes);
                if (!sc_or) return sc_or.status();
                shortcut_buf = *sc_or;
                if (Status st = self.run_static_hc_read(adev, *h_buf, *lw.shc_moe_read.buf, *lw.ffn_pre_exp_norm.buf, *shortcut_buf, seq_q); !st) {
                    return st;
                }
                if (Status st = maybe_hoist_static_hc_moe(lw, adev, as, asc, *shortcut_buf, hoisted_moe); !st) return st;
            }
            return self.run_static_hc_read(adev, *h_buf, *lw.shc_attn.read.buf, *lw.attn_norm.buf, *norm_buf, seq_q);
        }
        if (cfg.is_hc()) {
            auto inj_or = self.ensure_scratch(adev, asc.hc_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
            if (!inj_or) return inj_or.status();
            attn_hc_inj = *inj_or;
            if (Status st = self.run_hc_read(adev, *h_buf, lw.hc_attn, *norm_buf, attn_hc_inj.get(), seq_q,
                                             pending_hc_y.get(), pending_hc_inj.get()); !st) return st;
            pending_hc_y.reset();
            pending_hc_inj.reset();
            return Status::ok();
        }
        return apply_standard_prenorm(adev, as, lw.mhc_attn, lw.attn_res_q, lw.attn_res_norm,
                                      lw.attn_norm.buf.get(), lw.attn_norm_w, lw.attn_norm_b,
                                      norm_buf, mhc_attn_post, mhc_attn_res, &precomputed_attn_norm);
    }

    Status finish_attn_residual(LayerWeights& lw, Device& adev, Stream& as, DeviceScratch& asc,
                                BufferPtr& proj_out, const BufferPtr& attn_hc_inj,
                                const std::vector<float>& mhc_attn_post, const std::vector<float>& mhc_attn_res,
                                bool can_fuse_attn_add_norm, bool want_ffn_coh, BufferPtr& ffn_norm_out) {
        const bool fuse_post_attn_triple = can_fuse_attn_add_norm && (lw.post_attn_norm.buf != nullptr);
        if (lw.post_attn_norm.buf && !fuse_post_attn_triple) {
            auto pn_or = self.ensure_scratch(adev, asc.post_norm, h_bytes);
            if (!pn_or) return pn_or.status();
            const float post_eps = (cfg.post_norm_eps > 0.0f) ? cfg.post_norm_eps : cfg.rms_norm_eps;
            if (Status st = adev.op_rmsnorm(as, *proj_out, *lw.post_attn_norm.buf, **pn_or,
                                            {.rows = seq_q, .cols = H, .eps = post_eps,
                                             .add_one = cfg.rms_norm_add_one}); !st) return st;
            proj_out = *pn_or;
        }
        if (can_fuse_attn_add_norm) {
            auto h_after_attn_or = ensure_alt_h_buf(adev, asc, h_bytes);
            auto ffn_norm_out_or = want_ffn_coh ? self.ensure_scratch_shared(adev, asc.co_norm, h_bytes)
                                                : self.ensure_scratch(adev, asc.norm, h_bytes);
            if (!h_after_attn_or || !ffn_norm_out_or) {
                return Status::out_of_memory("fused add_rmsnorm scratch allocation failed");
            }
            if (Status st = run_fused_add_next_norm(adev, as, *proj_out,
                                                    fuse_post_attn_triple ? lw.post_attn_norm.buf.get() : nullptr,
                                                    *lw.ffn_norm.buf, lw.ffn_gate.dtype,
                                                    **h_after_attn_or, **ffn_norm_out_or); !st) return st;
            h_buf = *h_after_attn_or;
            ffn_norm_out = *ffn_norm_out_or;
            return Status::ok();
        }
        if (cfg.is_hc() && cfg.hc_static) {
            return self.run_static_hc_write(adev, *h_buf, *lw.shc_attn.mix.buf, *lw.shc_attn.write.buf, *proj_out, seq_q);
        }
        if (cfg.is_hc()) {
            if (cur_dev == lw.ffn_dev) {
                pending_hc_y = proj_out;
                pending_hc_inj = attn_hc_inj;
                return Status::ok();
            }
            return self.run_hc_write(adev, *proj_out, *attn_hc_inj, *h_buf, seq_q);
        }
        if (cfg.is_mhc() && lw.mhc_attn.active) {
            return run_mhc_post(adev, *proj_out, mhc_attn_post, mhc_attn_res);
        }
        if (ar_blk > 0u) {
            if (Status st = update_block_attn_res(adev, *proj_out); !st) return st;
            if (lw.ffn_res_q.empty()) {
                auto h_after_attn_or = ensure_alt_h_buf(adev, asc, h_bytes);
                if (!h_after_attn_or) return h_after_attn_or.status();
                if (Status st = adev.op_add(as, *h_buf, *proj_out, **h_after_attn_or, {.count = seq_q * H}); !st) return st;
                h_buf = *h_after_attn_or;
            }
            return Status::ok();
        }
        if (cfg.residual_multiplier != 1.0f) {
            return adev.op_scale_add(as, *proj_out, *h_buf, {.count = seq_q * H, .scale = cfg.residual_multiplier});
        }
        auto h_after_attn_or = ensure_alt_h_buf(adev, asc, h_bytes);
        if (!h_after_attn_or) return h_after_attn_or.status();
        if (Status st = adev.op_add(as, *h_buf, *proj_out, **h_after_attn_or, {.count = seq_q * H}); !st) return st;
        h_buf = *h_after_attn_or;
        if (cfg.post_layernorm && !lw.post_attn_norm_w.empty()) {
            return self.run_layernorm_buf(adev, *h_buf, lw.post_attn_norm_w, lw.post_attn_norm_b, *h_buf,
                                          seq_q, H, cfg.effective_layer_norm_eps());
        }
        return Status::ok();
    }

    Status prepare_ffn_input(LayerWeights& lw, Device& fdev, Stream& fs, DeviceScratch& fsc,
                             bool want_ffn_coh, BufferPtr& ffn_norm_out, BufferPtr& ffn_hc_inj,
                             std::vector<float>& mhc_ffn_post, std::vector<float>& mhc_ffn_res) {
        auto ffn_norm_out_or = want_ffn_coh ? self.ensure_scratch_shared(fdev, fsc.co_norm, h_bytes)
                                            : self.ensure_scratch(fdev, fsc.norm, h_bytes);
        if (!ffn_norm_out_or) return ffn_norm_out_or.status();
        ffn_norm_out = *ffn_norm_out_or;

        if (cfg.is_hc() && cfg.hc_static) {
            return self.run_static_hc_read(fdev, *h_buf, *lw.shc_ffn.read.buf, *lw.ffn_norm.buf, *ffn_norm_out, seq_q);
        }
        if (cfg.is_hc()) {
            auto inj_or = self.ensure_scratch(fdev, fsc.hc_inj_b, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
            if (!inj_or) return inj_or.status();
            ffn_hc_inj = *inj_or;
            if (Status st = self.run_hc_read(fdev, *h_buf, lw.hc_ffn, *ffn_norm_out, ffn_hc_inj.get(), seq_q,
                                             pending_hc_y.get(), pending_hc_inj.get()); !st) return st;
            pending_hc_y.reset();
            pending_hc_inj.reset();
            return Status::ok();
        }
        return apply_standard_prenorm(fdev, fs, lw.mhc_ffn, lw.ffn_res_q, lw.ffn_res_norm,
                                      lw.ffn_norm.buf.get(), lw.ffn_norm_w, lw.ffn_norm_b,
                                      ffn_norm_out, mhc_ffn_post, mhc_ffn_res);
    }

    Status finish_ffn_residual(uint32_t l, uint32_t app, uint32_t n_apps, LayerWeights& lw,
                               Device& fdev, Stream& fs, DeviceScratch& fsc,
                               BufferPtr& ffn_out, const BufferPtr& ffn_hc_inj,
                               const std::vector<float>& mhc_ffn_post, const std::vector<float>& mhc_ffn_res) {
        const bool can_fuse_next_attn_norm =
            (cfg.residual_multiplier == 1.0f) &&
            (lw.layer_scalar == 1.0f) && !lw.g4_ple_inp_gate.buf &&
            !(l + 1u == first_shared_kv_layer && seq_q > 1u) &&
            !cfg.is_hc() && !cfg.is_mhc() && !cfg.has_loop() && (ar_blk == 0u) &&
            !cfg.use_layernorm && !cfg.post_layernorm &&
            self.cvecs_.empty() && (l + 1u < cfg.num_layers) &&
            self.layers_[l + 1u].tp_shards.empty() &&
            (self.layers_[l + 1u].attn_dev == &fdev) &&
            !self.layers_[l + 1u].ple.active &&
            (self.layers_[l + 1u].attn_norm.buf != nullptr);
        const bool fuse_post_ffn_triple = !lw.is_moe_layer && can_fuse_next_attn_norm && (lw.post_ffn_norm.buf != nullptr);

        bool ffn_post_add_fused = false;
        if (!lw.is_moe_layer && lw.post_ffn_norm.buf && !fuse_post_ffn_triple && !cfg.is_hc() &&
            cfg.residual_multiplier == 1.0f && !can_fuse_next_attn_norm) {
            auto h_next_or = ensure_alt_h_buf(fdev, fsc, h_bytes);
            if (!h_next_or) return h_next_or.status();
            const float post_eps = (cfg.post_norm_eps > 0.0f) ? cfg.post_norm_eps : cfg.rms_norm_eps;
            Status fs_p = fdev.op_postnorm_add_prenorm(fs, *ffn_out, *h_buf,
                                                       *lw.post_ffn_norm.buf, *lw.post_ffn_norm.buf,
                                                       **h_next_or, **h_next_or,
                                                       seq_q, H, post_eps, cfg.rms_norm_eps,
                                                       cfg.rms_norm_add_one, false, 1.0f, false,
                                                       /*skip_prenorm=*/true);
            if (fs_p.is_ok()) {
                h_buf = *h_next_or;
                ffn_post_add_fused = true;
            } else if (fs_p.code() != StatusCode::Unimplemented) {
                return fs_p;
            }
        }
        if (!ffn_post_add_fused && lw.post_ffn_norm.buf && !fuse_post_ffn_triple) {
            BufferPtr& pfn_slot = lw.is_moe_layer ? fsc.shexp_out : fsc.post_norm;
            auto pfn_or = self.ensure_scratch(fdev, pfn_slot, h_bytes);
            if (!pfn_or) return pfn_or.status();
            const float post_eps = (cfg.post_norm_eps > 0.0f) ? cfg.post_norm_eps : cfg.rms_norm_eps;
            if (Status st = fdev.op_rmsnorm(fs, *ffn_out, *lw.post_ffn_norm.buf, **pfn_or,
                                            {.rows = seq_q, .cols = H, .eps = post_eps,
                                             .add_one = cfg.rms_norm_add_one}); !st) return st;
            ffn_out = *pfn_or;
        }

        if (ffn_post_add_fused) return Status::ok();
        if (cfg.is_hc() && cfg.hc_static) {
            return self.run_static_hc_write(fdev, *h_buf, *lw.shc_ffn.mix.buf, *lw.shc_ffn.write.buf, *ffn_out, seq_q);
        }
        if (cfg.is_hc()) {
            if ((lw.is_moe_layer || seq_q == 1u) && l + 1u < cfg.num_layers && self.cvecs_.empty()) {
                pending_hc_y = ffn_out;
                pending_hc_inj = ffn_hc_inj;
                return Status::ok();
            }
            return self.run_hc_write(fdev, *ffn_out, *ffn_hc_inj, *h_buf, seq_q);
        }
        if (cfg.is_mhc() && lw.mhc_ffn.active) {
            return run_mhc_post(fdev, *ffn_out, mhc_ffn_post, mhc_ffn_res);
        }
        if (ar_blk > 0u) {
            if (Status st = update_block_attn_res(fdev, *ffn_out); !st) return st;
            if (app + 1u >= n_apps && self.output_attn_res_q_.empty()) {
                auto h_next_or = ensure_alt_h_buf(fdev, fsc, h_bytes);
                if (!h_next_or) return h_next_or.status();
                if (Status st = fdev.op_add(fs, *h_buf, *ffn_out, **h_next_or, {.count = seq_q * H}); !st) return st;
                h_buf = *h_next_or;
            }
            return Status::ok();
        }
        auto h_next_or = ensure_alt_h_buf(fdev, fsc, h_bytes);
        if (!h_next_or) return h_next_or.status();
        if (can_fuse_next_attn_norm) {
            auto next_norm_or = self.ensure_scratch(fdev, fsc.norm, h_bytes);
            if (!next_norm_or) return next_norm_or.status();
            if (Status st = run_fused_add_next_norm(fdev, fs, *ffn_out,
                                                    fuse_post_ffn_triple ? lw.post_ffn_norm.buf.get() : nullptr,
                                                    *self.layers_[l + 1u].attn_norm.buf, self.layers_[l + 1u].wq.dtype,
                                                    **h_next_or, **next_norm_or); !st) return st;
            h_buf = *h_next_or;
            precomputed_attn_norm = *next_norm_or;
            return Status::ok();
        }
        if (cfg.residual_multiplier != 1.0f) {
            return fdev.op_scale_add(fs, *ffn_out, *h_buf, {.count = seq_q * H, .scale = cfg.residual_multiplier});
        }
        if (Status st = fdev.op_add(fs, *h_buf, *ffn_out, **h_next_or, {.count = seq_q * H}); !st) return st;
        h_buf = *h_next_or;
        if (!lw.is_moe_layer && cfg.post_layernorm && !lw.post_ffn_norm_w.empty()) {
            return self.run_layernorm_buf(fdev, *h_buf, lw.post_ffn_norm_w, lw.post_ffn_norm_b, *h_buf,
                                          seq_q, H, cfg.effective_layer_norm_eps());
        }
        return Status::ok();
    }

    Status apply_gemma4_layer_ple_and_scalar(uint32_t l, LayerWeights& lw) {
        bool g4_layer_scalar_done = false;
        if (lw.g4_ple_inp_gate.buf && lw.g4_ple_proj.buf && lw.g4_ple_post_norm.buf && g4_ple_all_buf) {
            const uint32_t pd = cfg.gemma4_ple_dim;
            const uint32_t L = cfg.num_layers;
            const std::size_t pd_bytes = static_cast<std::size_t>(seq_q) * pd * sizeof(float);
            auto& lsc = self.scratch_for(*cur_dev);
            Stream& ls = cur_dev->default_stream();
            auto pa_or = self.ensure_scratch(*cur_dev, lsc.act, pd_bytes);
            auto po_or = self.ensure_scratch(*cur_dev, lsc.proj_out, h_bytes);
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
                auto pg_or = self.ensure_scratch(*cur_dev, lsc.gate, pd_bytes);
                auto pl_or = self.ensure_scratch(*cur_dev, lsc.g4_ple_layer, pd_bytes);
                if (!pg_or || !pl_or) return Status::out_of_memory("Gemma 4 per-layer PLE fallback scratch failed");
                if (Status st = cur_dev->op_gemm(ls, *h_buf, *lw.g4_ple_inp_gate.buf, **pg_or,
                                                 {.M = seq_q, .N = pd, .K = H, .trans_b = true,
                                                  .alpha = lw.g4_ple_inp_gate.tensor_scale,
                                                  .b_dtype = lw.g4_ple_inp_gate.dtype}); !st) return st;
                const std::size_t row_b = static_cast<std::size_t>(pd) * sizeof(float);
                if (seq_q == 1u) {
                    if (Status st = self.transfer_buffer(*g4_ple_dev, *g4_ple_all_buf, static_cast<std::size_t>(l) * row_b,
                                                         *cur_dev, **pl_or, 0, row_b); !st) return st;
                } else if (g4_ple_dev == cur_dev &&
                           cur_dev->copy_buffer_2d(ls, *g4_ple_all_buf, static_cast<std::size_t>(l) * row_b,
                                                   static_cast<std::size_t>(L) * row_b,
                                                   **pl_or, 0u, row_b, row_b, seq_q).is_ok()) {
                    // Single 2D strided DMA (replaces seq_q separate launches per layer!).
                } else {
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const std::size_t src_off = (static_cast<std::size_t>(t) * L + l) * row_b;
                        if (Status st = self.transfer_buffer(*g4_ple_dev, *g4_ple_all_buf, src_off,
                                                             *cur_dev, **pl_or, static_cast<std::size_t>(t) * row_b, row_b); !st) return st;
                    }
                }
                if (Status st = cur_dev->op_silu_mul(ls, **pg_or, **pl_or, **pa_or, {.count = seq_q * pd, .gelu = true}); !st) return st;
            }
            if (Status st = cur_dev->op_gemm(ls, **pa_or, *lw.g4_ple_proj.buf, **po_or,
                                             {.M = seq_q, .N = H, .K = pd, .trans_b = true,
                                              .alpha = lw.g4_ple_proj.tensor_scale,
                                              .b_dtype = lw.g4_ple_proj.dtype}); !st) return st;
            const bool can_fuse_ple_next =
                !(l + 1u == first_shared_kv_layer && seq_q > 1u) &&
                !cfg.is_hc() && self.cvecs_.empty() && !self.dflash2_tap_active_ &&
                (l + 1u < cfg.num_layers) && self.layers_[l + 1u].tp_shards.empty() &&
                (self.layers_[l + 1u].attn_dev == cur_dev) && !self.layers_[l + 1u].ple.active &&
                (self.layers_[l + 1u].attn_norm.buf != nullptr);
            auto h_next_or = ensure_alt_h_buf(*cur_dev, lsc, h_bytes);
            if (!h_next_or) return h_next_or.status();
            BufferPtr next_norm_ptr;
            if (can_fuse_ple_next) {
                auto nn_or = self.ensure_scratch(*cur_dev, lsc.norm, h_bytes);
                if (!nn_or) return nn_or.status();
                next_norm_ptr = *nn_or;
            }
            const auto [raw_f16, raw_q8] = can_fuse_ple_next
                ? preq_flags_for(self.layers_[l + 1u].wq.dtype)
                : std::pair<bool, bool>{false, false};
            Status ps = cur_dev->op_postnorm_add_prenorm(
                ls, **po_or, *h_buf, *lw.g4_ple_post_norm.buf,
                can_fuse_ple_next ? *self.layers_[l + 1u].attn_norm.buf : *lw.g4_ple_post_norm.buf,
                **h_next_or, can_fuse_ple_next ? *next_norm_ptr : **h_next_or,
                seq_q, H, cfg.rms_norm_eps, cfg.rms_norm_eps,
                cfg.rms_norm_add_one, raw_f16, lw.layer_scalar, raw_q8,
                /*skip_prenorm=*/!can_fuse_ple_next, /*post_add_one_override=*/0);
            if (ps.is_ok()) {
                h_buf = *h_next_or;
                g4_layer_scalar_done = true;
                if (can_fuse_ple_next) precomputed_attn_norm = next_norm_ptr;
                else precomputed_attn_norm.reset();
            } else {
                if (ps.code() != StatusCode::Unimplemented) return ps;
                auto pn_or = self.ensure_scratch(*cur_dev, lsc.post_norm, h_bytes);
                if (!pn_or) return pn_or.status();
                if (Status st = cur_dev->op_rmsnorm(ls, **po_or, *lw.g4_ple_post_norm.buf, **pn_or,
                                                    {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps, .add_one = false}); !st) return st;
                if (Status st = cur_dev->op_add(ls, *h_buf, **pn_or, *h_buf, {.count = seq_q * H}); !st) return st;
                precomputed_attn_norm.reset();
            }
        }
        if (!g4_layer_scalar_done && lw.layer_scalar != 1.0f) {
            if (Status st = cur_dev->op_scale_add(cur_dev->default_stream(), *h_buf, *h_buf,
                                                  {.count = seq_q * H, .scale = lw.layer_scalar - 1.0f}); !st) return st;
            precomputed_attn_norm.reset();
        }
        return Status::ok();
    }

    Status apply_dflash2_tap(uint32_t l) {
        if (!self.dflash2_tap_active_ || !self.dflash2_) return Status::ok();
        const int ti = self.dflash2_->tap_index_for_layer(l);
        if (ti < 0 || seq_q <= self.dflash2_tap_row_start_) return Status::ok();
        const uint32_t tap_rows = seq_q - self.dflash2_tap_row_start_;
        return cur_dev->op_dflash_tap_copy(
            cur_dev->default_stream(), *h_buf, *self.dflash2_->tap_buffer(),
            self.dflash2_tap_row_start_, tap_rows, H, static_cast<uint32_t>(ti),
            static_cast<uint32_t>(self.dflash2_->config().target_layer_ids.size()));
    }

    Status finalize_outputs() {
        if (Status st = flush_pending_hc(); !st) return st;
        if (cfg.is_mhc() && HC > 1u) {
            std::vector<float> xs(static_cast<std::size_t>(seq_q) * stream_dim);
            if (Status st = cur_dev->copy_from_device(xs.data(), *h_buf, 0, stream_bytes); !st) return st;
            std::vector<float> x_out(static_cast<std::size_t>(seq_q) * H, 0.0f);
            const float inv_hc = 1.0f / static_cast<float>(HC);
            for (uint32_t t = 0; t < seq_q; ++t) {
                float* dst = x_out.data() + static_cast<std::size_t>(t) * H;
                for (uint32_t c = 0; c < HC; ++c) {
                    const float* src = xs.data() + (static_cast<std::size_t>(t) * HC + c) * H;
                    for (uint32_t d = 0; d < H; ++d) dst[d] += src[d] * inv_hc;
                }
            }
            auto h_col_or = ensure_alt_h_buf(*cur_dev, self.scratch_for(*cur_dev), h_bytes);
            if (!h_col_or) return h_col_or.status();
            if (Status st = cur_dev->copy_to_device(**h_col_or, 0, x_out.data(), h_bytes); !st) return st;
            h_buf = *h_col_or;
        }
        if (ar_blk > 0u && !self.output_attn_res_q_.empty()) {
            if (Status st = run_block_attn_res(*cur_dev, self.output_attn_res_q_, self.output_attn_res_norm_); !st) return st;
        }
        if (prof.enabled) {
            (void)cur_dev->synchronize();
            const double tot = prof.total.elapsed_ms();
            const double tps = tot > 0.0 ? (1000.0 * static_cast<double>(seq_q) / tot) : 0.0;
            SI_LOG_INFO("PrefillProfile M=%u total=%.1fms (%.1f tok/s) | "
                        "ple=%.1f hc=%.1f gdn_proj=%.1f gdn_step=%.1f gdn_out=%.1f "
                        "attn_proj=%.1f attn_sdpa=%.1f moe_rtr=%.1f moe_ffn=%.1f shexp=%.1f dense=%.1f",
                        seq_q, tot, tps,
                        prof.ple_ms, prof.hc_ms, prof.gdn_proj_ms, prof.gdn_step_ms, prof.gdn_out_ms,
                        prof.attn_proj_ms, prof.attn_sdpa_ms, prof.moe_rtr_ms, prof.moe_ffn_ms, prof.shexp_ms, prof.dense_ms);
        }
        self.kv_cache_.advance(kv_advance_tokens);
        return Status::ok();
    }

    StatusOr<std::pair<Device*, BufferPtr>> run() {
        build_mm_bidir_spans();
        if (Status st = prepare_gemma4_ple(); !st) return st;
        if (Status st = apply_encoder_pos_type_ln(); !st) return st;
        if (Status st = enter_wide_stream(); !st) return st;

        if (self.gpu_exp_cache_.active()) {
            const uint64_t ep = self.gpu_exp_cache_.epoch.fetch_add(1u, std::memory_order_release) + 1u;
            if ((ep & 255u) == 0u) {
                std::unique_lock<std::shared_mutex> wlock(self.gpu_exp_cache_.mu);
                for (auto& h : self.gpu_exp_cache_.hit_counts) h >>= 1u;
            }
        }
        init_profiling();
        if (seq_q == 1u && (self.dense_stream_stage_[0] || self.dense_stream_a_)) {
            self.release_dense_stream_scratch();
        }
        if (!self.streamed_ffn_layers_.empty() && self.ffn_stream_dev_ &&
            self.ffn_stream_stage_[0] && self.ffn_stream_stage_[1]) {
            const auto& sf0 = self.layers_[self.streamed_ffn_layers_[0]].streamed_ffn;
            (void)self.ffn_stream_dev_->wait_compute_event_on_bg(0u);
            (void)self.ffn_stream_dev_->copy_to_device_bg_async(*self.ffn_stream_stage_[0], 0u, sf0.gate_host.data(),
                                                                sf0.gate_host.size(), 0u, sf0.pinned);
            (void)self.ffn_stream_dev_->wait_compute_event_on_bg(1u);
            (void)self.ffn_stream_dev_->copy_to_device_bg_async(*self.ffn_stream_stage_[1], 0u, sf0.up_host.data(),
                                                                sf0.up_host.size(), 1u, sf0.pinned);
        }
        if (ar_blk > 0u) {
            std::vector<float> v0(static_cast<std::size_t>(seq_q) * H);
            if (Status st = cur_dev->copy_from_device(v0.data(), *h_buf, 0, h_bytes); !st) return st;
            ar_blocks.push_back(std::move(v0));
            ar_partial.assign(static_cast<std::size_t>(seq_q) * H, 0.0f);
        }

        const uint32_t n_apps = cfg.num_layer_apps();
        std::vector<std::vector<std::vector<uint32_t>>> dsa_app_sel(n_apps);
        std::vector<uint32_t> phys_first_app(cfg.num_layers, UINT32_MAX);

        for (uint32_t app = 0; app < n_apps; ++app) {
            const uint32_t l = cfg.app_to_phys_layer(app);
            if (phys_first_app[l] == UINT32_MAX) phys_first_app[l] = app;
            const uint32_t kv_slot = cfg.has_loop() ? app : cfg.layer_kv_src(l);
            if (!cfg.has_loop() && l == first_shared_kv_layer && seq_q > 1u && !self.dflash2_tap_active_) {
                if (skip_shared_kv_layers) break;
                if (prune_shared_kv_to_last) {
                    if (Status st = prune_shared_kv_to_last_token(); !st) return st;
                }
            }
            auto& lw = self.layers_[l];

            if (!lw.tp_shards.empty()) {
                if (Status st = self.run_layer_hetero_tp(l, lw, cur_dev, h_buf, precomputed_attn_norm, seq_q, pos_offset, h_bytes); !st) return st;
                if (Status st = apply_layer_cvecs(l); !st) return st;
                continue;
            }
            if (Status st = handoff_hidden_to(lw.attn_dev); !st) return st;

            Device& adev = *lw.attn_dev;
            Stream& as = adev.default_stream();
            auto& asc = self.scratch_for(adev);

            if (lw.ple.active && self.ple_table_.valid() && !tokens.empty()) {
                if (Status st = flush_pending_hc(); !st) return st;
                if (Status st = self.run_layer_qwen4_ple(lw, adev, asc, *h_buf, tokens, seq_q, h_bytes, stream_bytes); !st) return st;
                prof.mark(adev, prof.ple_ms);
            }

            auto norm_buf_or = self.ensure_scratch(adev, asc.norm, h_bytes);
            if (!norm_buf_or) return norm_buf_or.status();
            BufferPtr norm_buf = *norm_buf_or;
            auto proj_out_or = self.ensure_scratch(adev, asc.proj_out, h_bytes);
            if (!proj_out_or) return proj_out_or.status();
            BufferPtr proj_out = *proj_out_or;
            BufferPtr attn_hc_inj, shortcut_buf;
            std::vector<float> mhc_attn_post, mhc_attn_res, mhc_ffn_post, mhc_ffn_res;
            HoistedMoeState hoisted_moe;
            hoisted_moe.pin_slot = l & 1u;

            if (Status st = prepare_attn_input(lw, adev, as, asc, norm_buf, attn_hc_inj,
                                               mhc_attn_post, mhc_attn_res, shortcut_buf, hoisted_moe); !st) return st;
            prof.mark(adev, prof.hc_ms);

            if (lw.is_gdn) {
                if (Status st = self.run_layer_gdn(l, lw, adev, asc, *norm_buf, *proj_out, seq_q, prof); !st) return st;
            } else if (cfg.is_mla() && (lw.wkv_a.buf || !lw.has_own_kv)) {
                if (Status st = self.run_layer_mla(l, app, kv_slot, lw, adev, asc, *norm_buf, *proj_out, seq_q, pos_offset, phys_first_app, dsa_app_sel); !st) return st;
            } else {
                if (Status st = self.run_layer_standard_attn(l, kv_slot, lw, adev, asc, *norm_buf, *proj_out, seq_q, pos_offset, mm_bidir_spans, prof, h_buf.get()); !st) return st;
            }

            const bool can_fuse_attn_add_norm =
                (cfg.residual_multiplier == 1.0f) &&
                !cfg.is_hc() && !cfg.is_mhc() && (ar_blk == 0u) &&
                !cfg.use_layernorm && !cfg.post_layernorm &&
                lw.has_ffn && (cur_dev == lw.ffn_dev) && (lw.ffn_norm.buf != nullptr);
            const uint32_t layer_ff_dim = lw.layer_ffn_dim > 0 ? lw.layer_ffn_dim : cfg.intermediate_size;
            const bool want_ffn_coh =
                (self.co_prefill_dev_ != nullptr || self.has_npu_prefill_) && !lw.is_moe_layer &&
                lw.ffn_gate.buf != nullptr && lw.ffn_dev != nullptr &&
                lw.ffn_dev->info().unified_memory && lw.ffn_dev->info().kind == DeviceKind::IntegratedGpu &&
                seq_q >= 384u && layer_ff_dim >= 8192u && H >= 1024u &&
                ((H & 255u) == 0u) && ((layer_ff_dim & 63u) == 0u) && !self.active_lora_;

            BufferPtr ffn_norm_out;
            if (Status st = finish_attn_residual(lw, adev, as, asc, proj_out, attn_hc_inj,
                                                 mhc_attn_post, mhc_attn_res,
                                                 can_fuse_attn_add_norm, want_ffn_coh, ffn_norm_out); !st) return st;
            if (!lw.has_ffn) {
                if (Status st = apply_layer_cvecs(l); !st) return st;
                continue;
            }
            if (Status st = handoff_hidden_to(lw.ffn_dev, &shortcut_buf); !st) return st;

            Device& fdev = *lw.ffn_dev;
            Stream& fs = fdev.default_stream();
            auto& fsc = self.scratch_for(fdev);
            BufferPtr ffn_hc_inj;
            if (!can_fuse_attn_add_norm) {
                if (Status st = prepare_ffn_input(lw, fdev, fs, fsc, want_ffn_coh,
                                                  ffn_norm_out, ffn_hc_inj, mhc_ffn_post, mhc_ffn_res); !st) return st;
            }
            prof.mark(fdev, prof.hc_ms);

            BufferPtr ffn_out;
            if (!lw.is_moe_layer) {
                if (Status st = self.run_layer_dense_ffn(lw, fdev, fsc, *ffn_norm_out, ffn_out, seq_q, h_bytes,
                                                         want_ffn_coh, streamed_ffn_cursor, prof); !st) return st;
            } else {
                if (Status st = self.run_layer_moe_ffn(l, lw, fdev, fsc, *h_buf, *ffn_norm_out, shortcut_buf.get(),
                                                       ffn_out, seq_q, h_bytes, hoisted_moe, prof); !st) return st;
            }

            if (Status st = finish_ffn_residual(l, app, n_apps, lw, fdev, fs, fsc,
                                                ffn_out, ffn_hc_inj, mhc_ffn_post, mhc_ffn_res); !st) return st;
            if (Status st = apply_gemma4_layer_ple_and_scalar(l, lw); !st) return st;
            if (Status st = apply_layer_cvecs(l); !st) return st;
            if (Status st = apply_dflash2_tap(l); !st) return st;
            prof.mark(*cur_dev, prof.hc_ms);
        }

        if (Status st = finalize_outputs(); !st) return st;
        return std::make_pair(cur_dev, std::move(h_buf));
    }
};

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk_from_embeddings(
    Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset,
    std::span<const int32_t> tokens,
    bool prune_shared_kv_to_last, bool skip_shared_kv_layers) {
    if (seq_q == 0 || !cur_dev || !h_buf) {
        return Status::invalid_argument("forward_trunk_from_embeddings() requires non-empty hidden state");
    }
    apply_qs_policy_to_devices();
    if (cfg_.is_inkling2()) {
        return forward_inkling2_trunk(cur_dev, std::move(h_buf), seq_q, pos_offset);
    }
    if (cfg_.is_hy4_flash()) {
        return forward_hy4_flash_trunk(cur_dev, std::move(h_buf), seq_q, pos_offset, tokens);
    }
    if (tp_full_active_) {
        return forward_trunk_tp2(std::move(h_buf), seq_q, pos_offset, tokens, prune_shared_kv_to_last, skip_shared_kv_layers);
    }
    return TrunkRunner(*this, cur_dev, std::move(h_buf), seq_q, pos_offset, tokens,
                       prune_shared_kv_to_last, skip_shared_kv_layers).run();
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
        const float inv_cap = 1.0f / cap;
        const std::size_t n = logits.size();
        if (n >= 32768u) {
            const uint32_t nt = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
            std::vector<std::thread> ths;
            ths.reserve(nt);
            const std::size_t chunk = (n + nt - 1u) / nt;
            float* lp = logits.data();
            for (uint32_t i = 0u; i < nt; ++i) {
                const std::size_t a = i * chunk;
                const std::size_t b = std::min<std::size_t>(n, a + chunk);
                if (a < b) {
                    ths.emplace_back([lp, a, b, cap, inv_cap]() {
                        for (std::size_t j = a; j < b; ++j) lp[j] = cap * std::tanh(lp[j] * inv_cap);
                    });
                }
            }
            for (auto& th : ths) th.join();
        } else {
            for (float& v : logits) v = cap * std::tanh(v * inv_cap);
        }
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
        // Account for already-allocated reusable prefill scratch on embed_device so a warm
        // second call doesn't shrink max_prefill_chunk just because scratch is already resident!
        uint64_t reuse_scratch_b = 0u;
        if (auto sit = scratch_.find(plan_.embed_device); sit != scratch_.end()) {
            const auto& sc = sit->second;
            auto add_b = [&](const BufferPtr& bp) {
                if (bp && bp->domain() == MemDomain::DeviceLocal) reuse_scratch_b += bp->size_bytes();
            };
            add_b(sc.h_a); add_b(sc.h_b); add_b(sc.norm); add_b(sc.proj_out); add_b(sc.post_norm);
            add_b(sc.qg); add_b(sc.q); add_b(sc.q_gate); add_b(sc.k); add_b(sc.v); add_b(sc.attn_out);
            add_b(sc.gate); add_b(sc.up); add_b(sc.act); add_b(sc.down); add_b(sc.gdn_out);
        }
        reuse_scratch_b += plan_.embed_device->reusable_scratch_bytes();
        const uint64_t fv_raw = plan_.embed_device->query_free_mem_bytes();
        const uint64_t fv = fv_raw + reuse_scratch_b;
        if (dense_prefill_gpu_ != nullptr) {
            if (fv >= (800ULL * 1024ULL * 1024ULL))       max_prefill_chunk = 1024u;
            else if (fv >= (450ULL * 1024ULL * 1024ULL))  max_prefill_chunk = 512u;
            else if (fv >= (256ULL * 1024ULL * 1024ULL))  max_prefill_chunk = 256u;
            else                                          max_prefill_chunk = 128u;
        } else if (ram_full_pinned_ && fv >= (1200ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 6144u;
        } else if (fv >= (1536ULL * 1024ULL * 1024ULL) ||
                   (!cfg_.is_moe() && fv >= (1280ULL * 1024ULL * 1024ULL))) {
            max_prefill_chunk = 2048u;
        } else if (fv >= (960ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 1536u;
        } else if (fv >= (512ULL * 1024ULL * 1024ULL) ||
                   (cfg_.is_moe() && cfg_.hidden_size <= 2048u && cfg_.moe_intermediate_size <= 512u &&
                    fv >= (320ULL * 1024ULL * 1024ULL))) {
            max_prefill_chunk = 1024u;
        } else if (fv >= (320ULL * 1024ULL * 1024ULL)) {
            max_prefill_chunk = 512u;
        } else if (fv >= (180ULL * 1024ULL * 1024ULL)) {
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

} // namespace si
