#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

bool ensure_gpu_buf(Device& gdev, BufferPtr& slot, std::size_t bytes) {
    if (slot && slot->size_bytes() >= bytes) return true;
    slot.reset();
    auto b_or = gdev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return false;
    slot = std::move(*b_or);
    return true;
}

uint8_t* weight_row_host_ptr(const WeightBuf& wb, uint32_t row_idx, std::size_t rb) noexcept {
    if (wb.npu_buf && wb.npu_buf->host_ptr()) {
        return static_cast<uint8_t*>(wb.npu_buf->host_ptr()) + static_cast<std::size_t>(row_idx) * rb;
    }
    if (!wb.co_tail_host.empty() && row_idx >= wb.co_tail_row_start) {
        return const_cast<uint8_t*>(wb.co_tail_host.data()) +
               static_cast<std::size_t>(row_idx - wb.co_tail_row_start) * rb;
    }
    if (wb.buf && wb.buf->host_ptr()) {
        return static_cast<uint8_t*>(wb.buf->host_ptr()) + static_cast<std::size_t>(row_idx) * rb;
    }
    return nullptr;
}

Status run_host_view_up_slice(Device& dev, void* a_host, const WeightBuf& w_up, void* out_host,
                              uint32_t seq_q, uint32_t H, uint32_t FF, std::size_t up_rb,
                              uint32_t col_start, uint32_t col_count, uint32_t max_threads) {
    HostViewBuffer av(dev, a_host, static_cast<std::size_t>(seq_q) * H * sizeof(float));
    HostViewBuffer bv(dev, weight_row_host_ptr(w_up, col_start, up_rb),
                      static_cast<std::size_t>(col_count) * up_rb);
    HostViewBuffer cv(dev, out_host, static_cast<std::size_t>(seq_q) * FF * sizeof(float));
    return dev.op_gemm(dev.default_stream(), av, bv, cv,
                       {.M = seq_q, .N = col_count, .K = H, .trans_b = true,
                        .b_dtype = w_up.dtype, .ldc = FF, .c_col_offset = col_start,
                        .max_threads = max_threads});
}

} // namespace

struct DenseFfnRunner {
    TransformerModel& self;
    const ModelConfig& cfg;
    TransformerModel::LayerWeights& lw;
    Device& fdev;
    Stream& fs;
    TransformerModel::DeviceScratch& fsc;
    Buffer& ffn_norm_out;
    BufferPtr& down_buf;
    uint32_t seq_q;
    std::size_t h_bytes;
    bool want_ffn_coh;
    uint32_t& streamed_ffn_cursor;
    TransformerModel::TrunkProfile& prof;

    uint32_t H = 0u;
    uint32_t FF = 0u;
    std::size_t ff_bytes = 0u;
    bool fdev_is_hip = false;
    bool fdev_is_igpu = false;

    DenseFfnRunner(TransformerModel& s, TransformerModel::LayerWeights& weights,
                   Device& dev, TransformerModel::DeviceScratch& scratch,
                   Buffer& norm_in, BufferPtr& out_buf, uint32_t sq, std::size_t hb,
                   bool coh, uint32_t& sf_cursor, TransformerModel::TrunkProfile& profile)
        : self(s), cfg(s.cfg_), lw(weights), fdev(dev), fs(dev.default_stream()),
          fsc(scratch), ffn_norm_out(norm_in), down_buf(out_buf),
          seq_q(sq), h_bytes(hb), want_ffn_coh(coh),
          streamed_ffn_cursor(sf_cursor), prof(profile),
          H(cfg.hidden_size),
          FF(lw.layer_ffn_dim > 0u ? lw.layer_ffn_dim : cfg.intermediate_size),
          ff_bytes(static_cast<std::size_t>(seq_q) * FF * sizeof(float)),
          fdev_is_hip(fdev.info().id.rfind("hip:", 0) == 0),
          fdev_is_igpu(fdev_is_hip || (fdev.info().id.rfind("vulkan:", 0) == 0)) {}

    Status run_streamed_nvfp4_ffn() {
        Status st;
        auto gate_buf_or = self.ensure_scratch(fdev, fsc.gate, ff_bytes);
        auto up_buf_or   = self.ensure_scratch(fdev, fsc.up, ff_bytes);
        auto act_buf_or  = self.ensure_scratch(fdev, fsc.act, ff_bytes);
        if (!gate_buf_or || !up_buf_or || !act_buf_or) {
            return Status::out_of_memory("Streamed FFN scratch allocation failed");
        }
        const auto& sf = lw.streamed_ffn;
        if (!(st = fdev.wait_bg_copy_on_stream(fs, 0u))) return st;
        if (!(st = fdev.set_nvfp4_planar_info(*self.ffn_stream_stage_[0], sf.gate_meta))) return st;
        if (!(st = fdev.op_gemm(fs, ffn_norm_out, *self.ffn_stream_stage_[0], **gate_buf_or,
                                {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = DType::NVFP4}))) return st;
        if (!(st = fdev.record_compute_event(fs, 0u))) return st;
        if (!(st = fdev.wait_compute_event_on_bg(0u))) return st;
        if (!(st = fdev.copy_to_device_bg_async(*self.ffn_stream_stage_[0], 0u, sf.down_host.data(),
                                                sf.down_host.size(), 0u, sf.pinned))) return st;

        if (!(st = fdev.wait_bg_copy_on_stream(fs, 1u))) return st;
        if (!(st = fdev.set_nvfp4_planar_info(*self.ffn_stream_stage_[1], sf.up_meta))) return st;
        if (!(st = fdev.op_gemm(fs, ffn_norm_out, *self.ffn_stream_stage_[1], **up_buf_or,
                                {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = DType::NVFP4}))) return st;
        if (!(st = fdev.record_compute_event(fs, 1u))) return st;
        if (!(st = fdev.op_silu_mul(fs, **gate_buf_or, **up_buf_or, **act_buf_or,
                                    {.count = seq_q * FF, .gelu = cfg.use_gelu}))) return st;

        if (!(st = fdev.wait_bg_copy_on_stream(fs, 0u))) return st;
        if (!(st = fdev.set_nvfp4_planar_info(*self.ffn_stream_stage_[0], sf.down_meta))) return st;
        if (!(st = fdev.op_gemm(fs, **act_buf_or, *self.ffn_stream_stage_[0], *down_buf,
                                {.M = seq_q, .N = H, .K = FF, .trans_b = true, .b_dtype = DType::NVFP4}))) return st;
        if (!(st = fdev.record_compute_event(fs, 0u))) return st;

        ++streamed_ffn_cursor;
        if (streamed_ffn_cursor < self.streamed_ffn_layers_.size()) {
            const auto& sfn = self.layers_[self.streamed_ffn_layers_[streamed_ffn_cursor]].streamed_ffn;
            if (!(st = fdev.wait_compute_event_on_bg(0u))) return st;
            if (!(st = fdev.copy_to_device_bg_async(*self.ffn_stream_stage_[0], 0u, sfn.gate_host.data(),
                                                    sfn.gate_host.size(), 0u, sfn.pinned))) return st;
            if (!(st = fdev.wait_compute_event_on_bg(1u))) return st;
            if (!(st = fdev.copy_to_device_bg_async(*self.ffn_stream_stage_[1], 0u, sfn.up_host.data(),
                                                    sfn.up_host.size(), 1u, sfn.pinned))) return st;
        }
        return Status::ok();
    }

    bool can_dense_prefill_gpu_stream() const noexcept {
        return fdev.info().kind == DeviceKind::Cpu && self.dense_prefill_gpu_ != nullptr &&
               seq_q >= dense_gpu_stream_min_m() && !self.active_lora_ &&
               lw.ffn_gate.buf && lw.ffn_up.buf && lw.ffn_down.buf &&
               lw.ffn_gate.buf->host_ptr() && lw.ffn_up.buf->host_ptr() && lw.ffn_down.buf->host_ptr() &&
               ffn_norm_out.host_ptr() && down_buf->host_ptr() &&
               FF >= 256u && H >= 256u && (H & 63u) == 0u && (FF & 63u) == 0u &&
               dtype_supports_dense_gpu_stream(lw.ffn_gate.dtype) &&
               dtype_supports_dense_gpu_stream(lw.ffn_up.dtype) &&
               dtype_supports_dense_gpu_stream(lw.ffn_down.dtype);
    }

    Status run_dense_prefill_gpu_stream() {
        // Double-buffered pinned-RAM PCIe -> GPU Tensor Core FFN streaming (reuses gsc scratch -> 0 duplicate VRAM).
        Status st;
        Device& gdev = *self.dense_prefill_gpu_;
        Stream& gs = gdev.default_stream();
        auto& gsc = self.scratch_for(gdev);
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
        if (!self.dense_stream_stage_[0] || self.dense_stream_stage_[0]->size_bytes() < max_w_b) need_base += max_w_b;
        const std::size_t need_db = (!self.dense_stream_stage_[1] || self.dense_stream_stage_[1]->size_bytes() < max_w_b) ? max_w_b : 0u;
        const uint64_t free_vram = (need_base + need_db > 0u) ? gdev.query_free_mem_bytes() : (1ull << 40);
        constexpr uint64_t kHeadroom = 128ull << 20;
        const bool can_db = (free_vram >= need_base + need_db + kHeadroom);
        const bool can_sb = !can_db && (free_vram >= need_base + kHeadroom);

        bool gpu_ffn_done = false;
        if ((can_db || can_sb) &&
            ensure_gpu_buf(gdev, gsc.norm, h_bytes) && ensure_gpu_buf(gdev, gsc.proj_out, h_bytes) &&
            ensure_gpu_buf(gdev, gsc.gate, ff_bytes) && ensure_gpu_buf(gdev, gsc.up, ff_bytes) &&
            ensure_gpu_buf(gdev, gsc.act, ff_bytes) && ensure_gpu_buf(gdev, self.dense_stream_stage_[0], max_w_b) &&
            (!can_db || ensure_gpu_buf(gdev, self.dense_stream_stage_[1], max_w_b))) {
            const bool pg = self.pin_dense_host_once(gdev, lw.ffn_gate.buf->host_ptr(), g_b);
            const bool pu = self.pin_dense_host_once(gdev, lw.ffn_up.buf->host_ptr(), u_b);
            const bool pd = self.pin_dense_host_once(gdev, lw.ffn_down.buf->host_ptr(), d_b);
            const float ud_g = self.query_dense_nvfp4_uniform_d(lw.ffn_gate);
            const float ud_u = self.query_dense_nvfp4_uniform_d(lw.ffn_up);
            const float ud_d = self.query_dense_nvfp4_uniform_d(lw.ffn_down);
            if (!(st = gdev.copy_to_device_async(gs, *gsc.norm, 0u, ffn_norm_out.host_ptr(), h_bytes))) return st;
            if (!(st = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.ffn_gate.buf->host_ptr(), g_b, 0u, pg))) return st;
            if (can_db) {
                if (!(st = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[1], 0u, lw.ffn_up.buf->host_ptr(), u_b, 1u, pu))) return st;
            }
            if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
            if (!(st = gdev.op_gemm(gs, *gsc.norm, *self.dense_stream_stage_[0], *gsc.gate,
                                    {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                     .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype, .nvfp4_uniform_d = ud_g}))) return st;
            if (!(st = gdev.record_compute_event(gs, 0u))) return st;
            if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
            if (can_db) {
                if (!(st = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.ffn_down.buf->host_ptr(), d_b, 0u, pd))) return st;
                if (!(st = gdev.wait_bg_copy_on_stream(gs, 1u))) return st;
                if (!(st = gdev.op_gemm(gs, *gsc.norm, *self.dense_stream_stage_[1], *gsc.up,
                                        {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                         .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype, .nvfp4_uniform_d = ud_u}))) return st;
            } else {
                if (!(st = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.ffn_up.buf->host_ptr(), u_b, 0u, pu))) return st;
                if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
                if (!(st = gdev.op_gemm(gs, *gsc.norm, *self.dense_stream_stage_[0], *gsc.up,
                                        {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                         .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype, .nvfp4_uniform_d = ud_u}))) return st;
                if (!(st = gdev.record_compute_event(gs, 0u))) return st;
                if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
                if (!(st = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.ffn_down.buf->host_ptr(), d_b, 0u, pd))) return st;
            }
            if (!(st = gdev.op_silu_mul(gs, *gsc.gate, *gsc.up, *gsc.act,
                                        {.count = seq_q * FF, .gelu = cfg.use_gelu}))) return st;
            if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
            if (!(st = gdev.op_gemm(gs, *gsc.act, *self.dense_stream_stage_[0], *gsc.proj_out,
                                    {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                     .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype, .nvfp4_uniform_d = ud_d}))) return st;
            if (!(st = gdev.copy_from_device(down_buf->host_ptr(), *gsc.proj_out, 0u, h_bytes))) return st;
            gpu_ffn_done = true;
        }
        if (!gpu_ffn_done) {
            auto gate_buf_or = self.ensure_scratch(fdev, fsc.gate, ff_bytes);
            auto up_buf_or   = self.ensure_scratch(fdev, fsc.up, ff_bytes);
            auto act_buf_or  = self.ensure_scratch(fdev, fsc.act, ff_bytes);
            if (!gate_buf_or || !up_buf_or || !act_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
            if (!(st = fdev.op_gemm(fs, ffn_norm_out, *lw.ffn_gate.buf, **gate_buf_or,
                                    {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                     .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype}))) return st;
            if (!(st = fdev.op_gemm(fs, ffn_norm_out, *lw.ffn_up.buf, **up_buf_or,
                                    {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                     .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype}))) return st;
            if (!(st = fdev.op_silu_mul(fs, **gate_buf_or, **up_buf_or, **act_buf_or,
                                        {.count = seq_q * FF, .gelu = cfg.use_gelu}))) return st;
            if (!(st = fdev.op_gemm(fs, **act_buf_or, *lw.ffn_down.buf, *down_buf,
                                    {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                     .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype}))) return st;
        }
        return Status::ok();
    }

    Status run_cpu_overflow_gpu_stream() {
        Status st;
        Device& gdev = *self.ffn_stream_dev_;
        Stream& gs = gdev.default_stream();
        auto& gsc = self.scratch_for(gdev);
        auto g_in_or   = self.ensure_scratch(gdev, gsc.norm, h_bytes);
        auto g_gate_or = self.ensure_scratch(gdev, gsc.gate, ff_bytes);
        auto g_up_or   = self.ensure_scratch(gdev, gsc.up, ff_bytes);
        auto g_act_or  = self.ensure_scratch(gdev, gsc.act, ff_bytes);
        auto g_dn_or   = self.ensure_scratch(gdev, gsc.proj_out, h_bytes);
        if (!g_in_or || !g_gate_or || !g_up_or || !g_act_or || !g_dn_or) {
            return Status::out_of_memory("CPU-overflow GPU-streamed FFN scratch allocation failed");
        }
        if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
        if (!(st = gdev.copy_to_device_bg_async(*self.ffn_stream_stage_[0], 0u, lw.ffn_gate.buf->host_ptr(),
                                                lw.ffn_gate.buf->size_bytes(), 0u, lw.cpu_stream_ffn_pinned))) return st;
        if (!(st = gdev.wait_compute_event_on_bg(1u))) return st;
        if (!(st = gdev.copy_to_device_bg_async(*self.ffn_stream_stage_[1], 0u, lw.ffn_up.buf->host_ptr(),
                                                lw.ffn_up.buf->size_bytes(), 1u, lw.cpu_stream_ffn_pinned))) return st;
        if (!(st = gdev.copy_to_device(**g_in_or, 0u, ffn_norm_out.host_ptr(), h_bytes))) return st;

        if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
        if (!(st = gdev.op_gemm(gs, **g_in_or, *self.ffn_stream_stage_[0], **g_gate_or,
                                {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                 .alpha = lw.ffn_gate.tensor_scale, .b_dtype = lw.ffn_gate.dtype}))) return st;
        if (!(st = gdev.record_compute_event(gs, 0u))) return st;
        if (!(st = gdev.wait_compute_event_on_bg(0u))) return st;
        if (!(st = gdev.copy_to_device_bg_async(*self.ffn_stream_stage_[0], 0u, lw.ffn_down.buf->host_ptr(),
                                                lw.ffn_down.buf->size_bytes(), 0u, lw.cpu_stream_ffn_pinned))) return st;

        if (!(st = gdev.wait_bg_copy_on_stream(gs, 1u))) return st;
        if (!(st = gdev.op_gemm(gs, **g_in_or, *self.ffn_stream_stage_[1], **g_up_or,
                                {.M = seq_q, .N = FF, .K = H, .trans_b = true,
                                 .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype,
                                 .reuse_a_preq = true}))) return st;
        if (!(st = gdev.record_compute_event(gs, 1u))) return st;
        if (!(st = gdev.op_silu_mul(gs, **g_gate_or, **g_up_or, **g_act_or,
                                    {.count = seq_q * FF, .gelu = cfg.use_gelu}))) return st;

        if (!(st = gdev.wait_bg_copy_on_stream(gs, 0u))) return st;
        if (!(st = gdev.op_gemm(gs, **g_act_or, *self.ffn_stream_stage_[0], **g_dn_or,
                                {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                 .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype}))) return st;
        if (!(st = gdev.record_compute_event(gs, 0u))) return st;
        return gdev.copy_from_device(down_buf->host_ptr(), **g_dn_or, 0u, h_bytes);
    }

    Status run_co_prefill_gate_up(Buffer& gate_buf, Buffer& up_buf, std::size_t up_rb,
                                  uint32_t up_tail_avail, bool ffn_npu, bool ffn_cpu) {
        Status st;
        uint32_t n_npu = 0u, n_cpu = 0u;
        const uint32_t max_offload = std::min<uint32_t>((FF / 2u) & ~127u, up_tail_avail & ~127u);
        if (ffn_npu && ffn_cpu) {
            n_npu = std::min<uint32_t>(1024u, max_offload & ~511u);
            if (n_npu == 0u) n_npu = 512u;
            const double cfrac = std::min<double>(self.co_prefill_cpu_frac_ * 0.25, 0.055);
            uint32_t rc = static_cast<uint32_t>(std::lround(static_cast<double>(2u * FF) * cfrac));
            n_cpu = std::clamp<uint32_t>(((rc + 64u) / 128u) * 128u, 512u,
                                         (max_offload > n_npu) ? (max_offload - n_npu) : 512u);
        } else if (ffn_cpu) {
            const double cfrac = std::min<double>(self.co_prefill_cpu_frac_ * 0.285, 0.0625);
            uint32_t rc = static_cast<uint32_t>(std::lround(static_cast<double>(2u * FF) * cfrac));
            n_cpu = std::clamp<uint32_t>(((rc + 64u) / 128u) * 128u, 512u, max_offload);
        } else {
            const uint32_t want_npu = (FF >= 12288u && seq_q >= 512u) ? 1024u : 512u;
            n_npu = std::min<uint32_t>(want_npu, max_offload & ~511u);
            if (n_npu == 0u) n_npu = std::min<uint32_t>(512u, max_offload);
        }
        const uint32_t n_gpu = FF - n_npu - n_cpu;

        Status gst = Status::ok();
        if (fdev_is_hip) {
            if (!(st = fdev.record_compute_event(fs, 3u))) return st;
            gst = fdev.op_gemm(fs, ffn_norm_out, *lw.ffn_gate.buf, gate_buf,
                               {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.ffn_gate.dtype});
            if (gst && n_gpu > 0u) {
                gst = fdev.op_gemm(fs, ffn_norm_out, *lw.ffn_up.buf, up_buf,
                                   {.M = seq_q, .N = n_gpu, .K = H, .trans_b = true,
                                    .b_dtype = lw.ffn_up.dtype, .reuse_a_preq = true, .ldc = FF});
            }
            if (!(st = fdev.wait_compute_event_host(3u))) return st;
        } else {
            if (!(st = fdev.synchronize())) return st;
            if (!self.co_gpu_slot_.thr.joinable()) self.co_gpu_slot_.ensure_started();
            self.co_gpu_slot_.submit([&]() -> Status {
                Status s0 = fdev.op_gemm(fs, ffn_norm_out, *lw.ffn_gate.buf, gate_buf,
                                         {.M = seq_q, .N = FF, .K = H, .trans_b = true, .b_dtype = lw.ffn_gate.dtype});
                if (s0 && n_gpu > 0u) {
                    s0 = fdev.op_gemm(fs, ffn_norm_out, *lw.ffn_up.buf, up_buf,
                                      {.M = seq_q, .N = n_gpu, .K = H, .trans_b = true,
                                       .b_dtype = lw.ffn_up.dtype, .reuse_a_preq = true, .ldc = FF});
                }
                if (s0) s0 = fdev.synchronize();
                return s0;
            });
        }

        if (n_npu > 0u && n_cpu > 0u && !self.co_npu_slot_.thr.joinable()) self.co_npu_slot_.ensure_started();
        Status nst = Status::ok();
        Status cst = Status::ok();
        if (n_npu > 0u && n_cpu > 0u) {
            self.co_npu_slot_.submit([&]() -> Status {
                return run_host_view_up_slice(*lw.prefill_npu_dev, ffn_norm_out.host_ptr(), lw.ffn_up, up_buf.host_ptr(),
                                              seq_q, H, FF, up_rb, n_gpu, n_npu, 2u);
            });
            cst = run_host_view_up_slice(*self.co_prefill_dev_, ffn_norm_out.host_ptr(), lw.ffn_up, up_buf.host_ptr(),
                                         seq_q, H, FF, up_rb, n_gpu + n_npu, n_cpu, 4u);
            nst = self.co_npu_slot_.wait();
            if (nst) ++self.stats_.npu_gemm_dispatches;
        } else if (n_cpu > 0u) {
            cst = run_host_view_up_slice(*self.co_prefill_dev_, ffn_norm_out.host_ptr(), lw.ffn_up, up_buf.host_ptr(),
                                         seq_q, H, FF, up_rb, n_gpu, n_cpu, 4u);
        } else {
            nst = run_host_view_up_slice(*lw.prefill_npu_dev, ffn_norm_out.host_ptr(), lw.ffn_up, up_buf.host_ptr(),
                                         seq_q, H, FF, up_rb, n_gpu, n_npu, 2u);
            if (nst) ++self.stats_.npu_gemm_dispatches;
        }

        if (fdev_is_hip) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
        } else {
            gst = self.co_gpu_slot_.wait();
        }
        return !gst ? gst : (!nst ? nst : cst);
    }

    Status run_gated_ffn() {
        Status st;
        const bool use_npu_ffn = lw.prefill_npu_dev && (seq_q >= lw.npu_prefill_thresh) &&
                                 (lw.ffn_gate.npu_buf || lw.ffn_up.npu_buf);
        bool fused_ffn_done = false;
        bool fused_down_done = false;
        BufferPtr act_buf_ptr;
        const bool is_std_act = (cfg.effective_ffn_act() == ModelConfig::FfnActKind::SwiGLU ||
                                 cfg.effective_ffn_act() == ModelConfig::FfnActKind::GeGLU);
        if (is_std_act && !cfg.ffn_gelu_exact && !lw.b_ffn_gate.buf && !lw.b_ffn_up.buf && self.active_task_id_ < 0 &&
            !use_npu_ffn && seq_q <= 8u &&
            lw.ffn_gate.w8a8_act_mode == W8A8ActMode::None && lw.ffn_up.w8a8_act_mode == W8A8ActMode::None &&
            lw.ffn_gate.tensor_scale == 1.0f && lw.ffn_up.tensor_scale == 1.0f) {
            auto act_buf_or = self.ensure_scratch(fdev, fsc.act, ff_bytes);
            if (!act_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
            act_buf_ptr = *act_buf_or;
            if (lw.ffn_gate.dtype == lw.ffn_up.dtype &&
                (lw.ffn_gate.dtype == DType::NVFP4_SPLIT || lw.ffn_gate.dtype == DType::MXFP8)) {
                fused_ffn_done = fdev.op_fused_gate_up_silu_scaled(
                    fs, ffn_norm_out, *lw.ffn_gate.buf, *lw.ffn_up.buf, *act_buf_ptr,
                    seq_q, FF, H, lw.ffn_gate.dtype, lw.ffn_gate.tensor_scale, lw.ffn_up.tensor_scale,
                    cfg.use_gelu, true, true).is_ok();
            }
            if (!fused_ffn_done) {
                fused_ffn_done = fdev.op_fused_gate_up_silu(
                    fs, ffn_norm_out, *lw.ffn_gate.buf, *lw.ffn_up.buf, *act_buf_ptr,
                    seq_q, FF, H, lw.ffn_gate.dtype, lw.ffn_up.dtype, cfg.use_gelu).is_ok();
            }
            if (fused_ffn_done) {
                self.record_gemm_telemetry(fdev, lw.ffn_gate, seq_q);
                self.record_gemm_telemetry(fdev, lw.ffn_up, seq_q);
            }
        }
        if (!fused_ffn_done && lw.ffn_gate_up_cat && is_std_act && !cfg.ffn_gelu_exact &&
            !lw.b_ffn_gate.buf && !lw.b_ffn_up.buf && !lw.b_ffn_down.buf &&
            !use_npu_ffn && !self.active_lora_ && self.active_task_id_ < 0 && !want_ffn_coh &&
            seq_q >= 32u && lw.ffn_down.dtype == DType::NVFP4 &&
            lw.ffn_down.w8a8_act_mode == W8A8ActMode::None) {
            const uint32_t m_pad = (seq_q + 15u) & ~15u;
            const bool f16_gu = !std::getenv("SI_CUDA_NVFP4_FFN_F16") || std::getenv("SI_CUDA_NVFP4_FFN_F16")[0] != '0';
            const std::size_t gu_cat_b = static_cast<std::size_t>(m_pad) * (2u * FF) * (f16_gu ? 2u : 4u);
            auto gu_or = self.ensure_scratch(fdev, fsc.gate, gu_cat_b);
            if (gu_or) {
                Status f_st = fdev.op_fused_ffn_nvfp4(
                    fs, ffn_norm_out, *lw.ffn_gate_up_cat, *lw.ffn_down.buf,
                    **gu_or, *down_buf, seq_q, FF, H,
                    lw.ffn_gu_rel[0], lw.ffn_gu_rel[1], lw.ffn_down.tensor_scale, cfg.use_gelu);
                if (f_st.is_ok()) {
                    self.record_gemm_telemetry(fdev, lw.ffn_gate, seq_q);
                    self.record_gemm_telemetry(fdev, lw.ffn_up, seq_q);
                    self.record_gemm_telemetry(fdev, lw.ffn_down, seq_q);
                    fused_ffn_done = true;
                    fused_down_done = true;
                }
            }
        }
        if (!fused_ffn_done) {
            auto up_buf_or   = want_ffn_coh ? self.ensure_scratch_shared(fdev, fsc.co_up, ff_bytes)
                                            : self.ensure_scratch(fdev, fsc.up, ff_bytes);
            auto gate_buf_or = self.ensure_scratch(fdev, fsc.gate, ff_bytes);
            if (!up_buf_or || !gate_buf_or) return Status::out_of_memory("FFN scratch allocation failed");

            const std::size_t up_rb = dtype_nbytes(lw.ffn_up.dtype, H);
            const uint32_t up_tail_avail = (!lw.ffn_up.npu_buf && !lw.ffn_up.co_tail_host.empty())
                                               ? (FF - lw.ffn_up.co_tail_row_start)
                                               : (FF / 2u);
            const bool has_up_tail = (up_tail_avail >= 512u) &&
                                     (weight_row_host_ptr(lw.ffn_up, FF - 512u, up_rb) != nullptr);
            const bool up_ldc_ok = (lw.ffn_up.dtype == DType::Q8_0 || lw.ffn_up.dtype == DType::Q4_K ||
                                    lw.ffn_up.dtype == DType::Q5_K || lw.ffn_up.dtype == DType::Q6_K ||
                                    lw.ffn_up.dtype == DType::NVFP4 || lw.ffn_up.dtype == DType::NVFP4_SPLIT);
            const bool ffn_coh = fdev_is_igpu && up_ldc_ok &&
                                 seq_q >= 384u && FF >= 4096u && H >= 1024u && ((H & 255u) == 0u) && ((FF & 63u) == 0u) &&
                                 !self.active_lora_ && ffn_norm_out.host_ptr() && (*up_buf_or)->host_ptr() && has_up_tail;
            const bool npu_up_ready =
                lw.prefill_npu_dev != nullptr &&
                (lw.ffn_up.npu_buf != nullptr || !lw.ffn_up.co_tail_host.empty()) &&
                ((lw.prefill_npu_dev->info().supported_quants & dtype_to_quant_bit(lw.ffn_up.dtype)) != 0);
            const bool ffn_npu = ffn_coh && npu_up_ready && seq_q >= lw.npu_prefill_thresh;
            const bool ffn_cpu = ffn_coh && self.co_prefill_dev_ && &fdev != self.co_prefill_dev_;

            if (ffn_npu || ffn_cpu) {
                if (!(st = run_co_prefill_gate_up(**gate_buf_or, **up_buf_or, up_rb, up_tail_avail, ffn_npu, ffn_cpu))) return st;
            } else {
                bool multi_gu = false;
                if (!use_npu_ffn && !self.active_lora_ && seq_q >= 3u &&
                    lw.ffn_gate.dtype == DType::NVFP4 && lw.ffn_up.dtype == DType::NVFP4) {
                    const Device::GemmMultiOut mouts[2] = {
                        {lw.ffn_gate.buf.get(), gate_buf_or->get(), FF, 0u, FF, lw.ffn_gate.dtype, 1.0f, 0.0f},
                        {lw.ffn_up.buf.get(),   up_buf_or->get(),   FF, 0u, FF, lw.ffn_up.dtype,   1.0f, 0.0f},
                    };
                    multi_gu = fdev.op_gemm_multi(fs, ffn_norm_out, mouts, 2u, seq_q, H).is_ok();
                }
                if (!multi_gu) {
                    if (!(st = self.run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, ffn_norm_out, lw.ffn_gate, **gate_buf_or, seq_q, FF, H, false, QsGemmRole::FfnGateUp))) return st;
                    if (!(st = self.run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, ffn_norm_out, lw.ffn_up, **up_buf_or, seq_q, FF, H, /*reuse_a_preq=*/true, QsGemmRole::FfnGateUp))) return st;
                }
                if (lw.b_ffn_gate.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_gate.buf, **gate_buf_or, {.rows = seq_q, .cols = FF}))) return st;
                if (lw.b_ffn_up.buf   && !(st = fdev.op_bias_add(fs, *lw.b_ffn_up.buf,   **up_buf_or,   {.rows = seq_q, .cols = FF}))) return st;
            }
            if (!use_npu_ffn && !self.active_lora_ && self.active_task_id_ < 0 && !cfg.ffn_gelu_exact && !lw.b_ffn_down.buf &&
                lw.ffn_down.w8a8_act_mode == W8A8ActMode::None && seq_q >= 3u) {
                fused_down_done = fdev.op_silu_mul_gemm(fs, **gate_buf_or, **up_buf_or, *lw.ffn_down.buf, *down_buf,
                                                        seq_q, H, FF, lw.ffn_down.dtype,
                                                        lw.ffn_down.tensor_scale, cfg.use_gelu).is_ok();
            }
            if (!fused_down_done) {
                if (!act_buf_ptr) {
                    auto act_buf_or = self.ensure_scratch(fdev, fsc.act, ff_bytes);
                    if (!act_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
                    act_buf_ptr = *act_buf_or;
                }
                if (!(st = self.run_gated_act(fdev, fs, **gate_buf_or, **up_buf_or, *act_buf_ptr, seq_q * FF))) return st;
            }
        }
        if (!fused_down_done) {
            const bool down_can_reuse_preq =
                (lw.ffn_gate.dtype == DType::Q8_0 || lw.ffn_gate.dtype == DType::Q4_K) &&
                (lw.ffn_down.dtype == DType::Q8_0 || lw.ffn_down.dtype == DType::Q4_K ||
                 lw.ffn_down.dtype == DType::Q6_K || lw.ffn_down.dtype == DType::Q5_K);
            if (fused_ffn_done && seq_q == 1u && down_can_reuse_preq && !use_npu_ffn && !self.active_lora_) {
                if (!(st = fdev.op_gemm(fs, *act_buf_ptr, *lw.ffn_down.buf, *down_buf,
                                        {.M = seq_q, .N = H, .K = FF, .trans_b = true,
                                         .alpha = lw.ffn_down.tensor_scale, .b_dtype = lw.ffn_down.dtype,
                                         .reuse_a_preq = true}))) return st;
            } else {
                if (!(st = self.run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *act_buf_ptr, lw.ffn_down, *down_buf, seq_q, H, FF, false, QsGemmRole::FfnDown))) return st;
            }
        }
        if (lw.b_ffn_down.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_down.buf, *down_buf, {.rows = seq_q, .cols = H}))) return st;
        return Status::ok();
    }

    Status run_non_gated_ffn() {
        // Non-gated dense FFN: BERT/RoBERTa GELU FFN OR NemoChonk ReLU^2 FFN
        Status st;
        auto up_buf_or = self.ensure_scratch(fdev, fsc.gdn_qkvz, ff_bytes);
        if (!up_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
        if (!(st = self.run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, ffn_norm_out, lw.ffn_up, **up_buf_or, seq_q, FF, H))) return st;
        if (lw.b_ffn_up.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_up.buf, **up_buf_or, {.rows = seq_q, .cols = FF}))) return st;
        if (cfg.non_gated_gelu_ffn) {
            const std::size_t n_ff = static_cast<std::size_t>(seq_q) * FF;
            if (fdev.info().kind == DeviceKind::Cpu && (*up_buf_or)->host_ptr()) {
                arch_gelu_f32_inplace(static_cast<float*>((*up_buf_or)->host_ptr()), n_ff, cfg.ffn_gelu_exact);
            } else {
                std::vector<float> uh(n_ff);
                if (!(st = fdev.copy_from_device(uh.data(), **up_buf_or, 0, ff_bytes))) return st;
                arch_gelu_f32_inplace(uh.data(), n_ff, cfg.ffn_gelu_exact);
                if (!(st = fdev.copy_to_device(**up_buf_or, 0, uh.data(), ff_bytes))) return st;
            }
        } else {
            if (!(st = self.run_relu_clamp_sqr(fdev, **up_buf_or, **up_buf_or, seq_q * FF))) return st;
        }
        if (!(st = self.run_linear(fdev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **up_buf_or, lw.ffn_down, *down_buf, seq_q, H, FF))) return st;
        if (lw.b_ffn_down.buf && !(st = fdev.op_bias_add(fs, *lw.b_ffn_down.buf, *down_buf, {.rows = seq_q, .cols = H}))) return st;
        return Status::ok();
    }

    Status run() {
        auto down_buf_or = self.ensure_scratch(fdev, fsc.proj_out, h_bytes);
        if (!down_buf_or) return Status::out_of_memory("FFN scratch allocation failed");
        down_buf = *down_buf_or;

        Status st;
        if (lw.streamed_ffn.active && &fdev == self.ffn_stream_dev_ &&
            self.ffn_stream_stage_[0] && self.ffn_stream_stage_[1]) {
            st = run_streamed_nvfp4_ffn();
        } else if (can_dense_prefill_gpu_stream()) {
            st = run_dense_prefill_gpu_stream();
        } else if (lw.cpu_stream_ffn_ready && seq_q >= 16u && !self.active_lora_ &&
                   self.ffn_stream_dev_ && &fdev != self.ffn_stream_dev_ &&
                   self.ffn_stream_stage_[0] && self.ffn_stream_stage_[1]) {
            st = run_cpu_overflow_gpu_stream();
        } else if (lw.ffn_gate.buf) {
            st = run_gated_ffn();
        } else {
            st = run_non_gated_ffn();
        }
        if (!st) return st;
        prof.mark(fdev, prof.dense_ms);
        return Status::ok();
    }
};

Status TransformerModel::run_layer_dense_ffn(LayerWeights& lw, Device& fdev, DeviceScratch& fsc,
                                             Buffer& ffn_norm_out, BufferPtr& down_buf,
                                             uint32_t seq_q, std::size_t h_bytes, bool want_ffn_coh,
                                             uint32_t& streamed_ffn_cursor, TrunkProfile& prof) {
    return DenseFfnRunner(*this, lw, fdev, fsc, ffn_norm_out, down_buf,
                          seq_q, h_bytes, want_ffn_coh, streamed_ffn_cursor, prof).run();
}

struct MoeFfnRunner {
    TransformerModel& self;
    const ModelConfig& cfg;
    uint32_t l;
    TransformerModel::LayerWeights& lw;
    Device& fdev;
    Stream& fs;
    TransformerModel::DeviceScratch& fsc;
    const Buffer& h_buf;
    Buffer& ffn_norm_out;
    Buffer& routed_in;
    BufferPtr& moe_out_buf;
    uint32_t seq_q;
    std::size_t h_bytes;
    const TransformerModel::HoistedMoeState& hoisted;
    TransformerModel::TrunkProfile& prof;

    uint32_t H = 0u;
    uint32_t E = 0u;
    uint32_t K_top = 0u;
    uint32_t FF = 0u;
    bool is_latent_moe = false;
    uint32_t exp_dim = 0u;
    std::size_t exp_bytes_tok = 0u;
    bool has_shexp = false;
    bool shexp_gated = false;
    uint32_t sff = 0u;

    BufferPtr r_logits_buf;
    Buffer* exp_in_buf = nullptr;
    Buffer* exp_out_buf = nullptr;
    BufferPtr lat_in_ptr, lat_out_ptr;
    BufferPtr g4_rtr_ids_outer, g4_rtr_w_outer, g4_rtr_in_buf_outer, g4_exp_in_buf_outer;
    bool g4_fused_rtr_ok_outer = false;
    bool moe_ran_fused = false;
    bool shexp_ran_fused = false;
    bool shexp_launched_async = false;
    BufferPtr async_shexp_out;

    MoeFfnRunner(TransformerModel& s, uint32_t layer_idx, TransformerModel::LayerWeights& weights,
                 Device& dev, TransformerModel::DeviceScratch& scratch,
                 const Buffer& hb, Buffer& ffn_norm, Buffer* shortcut,
                 BufferPtr& out_buf, uint32_t sq, std::size_t h_b,
                 const TransformerModel::HoistedMoeState& h_state,
                 TransformerModel::TrunkProfile& profile)
        : self(s), cfg(s.cfg_), l(layer_idx), lw(weights), fdev(dev), fs(dev.default_stream()),
          fsc(scratch), h_buf(hb), ffn_norm_out(ffn_norm),
          routed_in(shortcut ? *shortcut : ffn_norm), moe_out_buf(out_buf),
          seq_q(sq), h_bytes(h_b), hoisted(h_state), prof(profile),
          H(cfg.hidden_size), E(cfg.num_experts), K_top(cfg.num_experts_per_tok),
          FF(lw.layer_moe_ffn_dim > 0u ? lw.layer_moe_ffn_dim
                                       : (cfg.moe_intermediate_size > 0u ? cfg.moe_intermediate_size : cfg.intermediate_size)),
          is_latent_moe(cfg.moe_latent_size > 0u && lw.moe_latent_down.buf && lw.moe_latent_up.buf),
          exp_dim(is_latent_moe ? cfg.moe_latent_size : H),
          exp_bytes_tok(static_cast<std::size_t>(seq_q) * exp_dim * sizeof(float)),
          has_shexp(lw.shexp_up.buf && lw.shexp_down.buf),
          shexp_gated(lw.shexp_gate.buf != nullptr),
          sff(cfg.parallel_dense_and_moe
                  ? (lw.layer_ffn_dim > 0u ? lw.layer_ffn_dim : cfg.intermediate_size)
                  : (cfg.shared_expert_intermediate_size > 0u ? cfg.shared_expert_intermediate_size : FF)) {}

    Status compute_router_and_latent() {
        Status st;
        auto moe_out_or = self.ensure_scratch(fdev, fsc.proj_out, h_bytes);
        if (!moe_out_or) return Status::out_of_memory("MoE scratch allocation failed");
        moe_out_buf = *moe_out_or;
        exp_in_buf = &routed_in;
        exp_out_buf = moe_out_buf.get();

        if (hoisted.active) {
            r_logits_buf = hoisted.router_logits;
            if (is_latent_moe) {
                auto lo = self.ensure_scratch(fdev, fsc.moe_latent_out, exp_bytes_tok);
                if (!lo) return Status::out_of_memory("Latent MoE scratch failed");
                lat_in_ptr = hoisted.latent_in;
                lat_out_ptr = *lo;
                exp_in_buf = lat_in_ptr.get();
                exp_out_buf = lat_out_ptr.get();
            }
            prof.mark(fdev, prof.moe_rtr_ms);
            return Status::ok();
        }

        auto r_logits_or = self.ensure_scratch(fdev, fsc.moe_logits, static_cast<std::size_t>(seq_q) * E * sizeof(float));
        if (!r_logits_or) return Status::out_of_memory("MoE scratch allocation failed");
        r_logits_buf = *r_logits_or;

        Buffer* router_in_ptr = &routed_in;
        if (cfg.gemma4_router) {
            auto rb_or = self.ensure_scratch(fdev, fsc.post_norm, h_bytes);
            if (!rb_or) return rb_or.status();
            g4_rtr_in_buf_outer = *rb_or;
            if (!(st = fdev.op_rmsnorm(fs, h_buf, *lw.moe_router_scale.buf, *g4_rtr_in_buf_outer,
                                       {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                        .add_one = false}))) return st;
            router_in_ptr = g4_rtr_in_buf_outer.get();
            if (lw.pre_ffn_norm_2.buf) {
                // Use fsc.moe_out (disjoint from fsc.shexp_out) so async launch_async_shexp() never clobbers exp_in_buf!
                auto en2_or = self.ensure_scratch(fdev, fsc.moe_out, h_bytes);
                if (!en2_or) return en2_or.status();
                g4_exp_in_buf_outer = *en2_or;
                if (!(st = fdev.op_rmsnorm(fs, h_buf, *lw.pre_ffn_norm_2.buf, *g4_exp_in_buf_outer,
                                           {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                            .add_one = cfg.rms_norm_add_one}))) return st;
                exp_in_buf = g4_exp_in_buf_outer.get();
            }
        }

        const bool has_pes_dev = !lw.moe_per_expert_scale.empty() && lw.moe_per_expert_scale_dev.buf;
        const bool can_fused_rtr =
            !lw.host_moe_up_exps.valid() && lw.moe_gate_exps.buf && lw.moe_up_exps.buf && lw.moe_down_exps.buf &&
            lw.moe_gate_exps.tensor_scale == 1.0f && lw.moe_up_exps.tensor_scale == 1.0f && lw.moe_down_exps.tensor_scale == 1.0f &&
            (lw.moe_per_expert_scale.empty() || has_pes_dev) &&
            !cfg.expert_gating_sigmoid && (cfg.expert_weights_scale == 1.0f) &&
            !lw.moe_router_bias.buf && !lw.moe_exp_probs_b.buf && !is_latent_moe &&
            seq_q <= 6u && E <= 256u;
        if (can_fused_rtr) {
            const std::size_t tb = static_cast<std::size_t>(seq_q) * K_top * sizeof(int32_t);
            auto tid_or = self.ensure_scratch(fdev, fsc.moe_gpu_ids, tb);
            auto tw_or  = self.ensure_scratch(fdev, fsc.moe_gpu_w, tb);
            if (tid_or && tw_or) {
                Status rs = fdev.op_moe_router_topk(
                    fs, *router_in_ptr, *lw.moe_router.buf, **tid_or, **tw_or,
                    seq_q, H, E, K_top, lw.moe_router.dtype, lw.moe_router.tensor_scale,
                    cfg.norm_topk_prob, has_pes_dev ? lw.moe_per_expert_scale_dev.buf.get() : nullptr, 0u, 0u);
                if (rs.is_ok()) {
                    g4_rtr_ids_outer = *tid_or;
                    g4_rtr_w_outer = *tw_or;
                    g4_fused_rtr_ok_outer = true;
                } else if (rs.code() != StatusCode::Unimplemented) {
                    return rs;
                }
            }
        }
        if (!g4_fused_rtr_ok_outer) {
            if (!(st = fdev.op_gemm(fs, *router_in_ptr, *lw.moe_router.buf, *r_logits_buf,
                                    {.M = seq_q, .N = E, .K = H, .trans_b = true,
                                     .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return st;
            if (lw.moe_router_bias.buf) {
                if (!(st = fdev.op_bias_add(fs, *lw.moe_router_bias.buf, *r_logits_buf, {.rows = seq_q, .cols = E}))) return st;
            }
        }
        if (is_latent_moe) {
            auto li = self.ensure_scratch(fdev, fsc.moe_latent, exp_bytes_tok);
            auto lo = self.ensure_scratch(fdev, fsc.moe_latent_out, exp_bytes_tok);
            if (!li || !lo) return Status::out_of_memory("Latent MoE scratch failed");
            lat_in_ptr = *li;
            lat_out_ptr = *lo;
            if (!(st = fdev.op_gemm(fs, routed_in, *lw.moe_latent_down.buf, *lat_in_ptr,
                                    {.M = seq_q, .N = exp_dim, .K = H, .trans_b = true,
                                     .alpha = lw.moe_latent_down.tensor_scale, .b_dtype = lw.moe_latent_down.dtype}))) return st;
            exp_in_buf = lat_in_ptr.get();
            exp_out_buf = lat_out_ptr.get();
        }
        prof.mark(fdev, prof.moe_rtr_ms);
        return Status::ok();
    }

    void launch_async_shexp() {
        if (!has_shexp) return;
        const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
        if (!shexp_gated) {
            BufferPtr& su_slot = (seq_q > 1u) ? fsc.gdn_qkvz : fsc.shexp_up;
            auto su_or = self.ensure_scratch(fdev, su_slot, sff_bytes);
            auto so_or = self.ensure_scratch(fdev, fsc.shexp_out, h_bytes);
            if (su_or && so_or &&
                fdev.op_gemm(fs, ffn_norm_out, *lw.shexp_up.buf, **su_or,
                             {.M = seq_q, .N = sff, .K = H, .trans_b = true,
                              .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype}).is_ok() &&
                fdev.op_relu_clamp_sqr(fs, **su_or, **su_or, seq_q * sff, cfg.relu_clamp).is_ok() &&
                fdev.op_gemm(fs, **su_or, *lw.shexp_down.buf, **so_or,
                             {.M = seq_q, .N = H, .K = sff, .trans_b = true,
                              .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype}).is_ok()) {
                async_shexp_out = *so_or;
                shexp_launched_async = true;
            }
            return;
        }
        if (lw.shexp_gate.buf && !lw.shexp_gate_inp.buf) {
            // Gated parallel dense MLP (e.g. Gemma 4 26B-A4B GeGLU + post_ffn_norm_1):
            // overlap 100% of GPU dense MLP with host/CPU MoE execution!
            auto su_or = self.ensure_scratch(fdev, fsc.gdn_out, sff_bytes);
            auto sa_or = self.ensure_scratch(fdev, fsc.k, sff_bytes);
            auto so_or = self.ensure_scratch(fdev, fsc.shexp_out, h_bytes);
            if (!su_or || !sa_or || !so_or) return;
            bool act_ok = false;
            const bool sh_std_act = (cfg.effective_ffn_act() == ModelConfig::FfnActKind::SwiGLU ||
                                     cfg.effective_ffn_act() == ModelConfig::FfnActKind::GeGLU);
            if (sh_std_act && seq_q == 1u && lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f) {
                act_ok = fdev.op_fused_gate_up_silu(fs, ffn_norm_out, *lw.shexp_gate.buf, *lw.shexp_up.buf, **sa_or,
                                                    seq_q, sff, H, lw.shexp_gate.dtype, lw.shexp_up.dtype,
                                                    cfg.use_gelu).is_ok();
            }
            if (!act_ok) {
                auto sg_or = self.ensure_scratch(fdev, fsc.q, sff_bytes);
                if (sg_or) {
                    act_ok = fdev.op_gemm(fs, ffn_norm_out, *lw.shexp_gate.buf, **sg_or,
                                          {.M = seq_q, .N = sff, .K = H, .trans_b = true,
                                           .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype}).is_ok() &&
                             fdev.op_gemm(fs, ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                          {.M = seq_q, .N = sff, .K = H, .trans_b = true,
                                           .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype,
                                           .reuse_a_preq = true}).is_ok() &&
                             fdev.op_silu_mul(fs, **sg_or, **su_or, **sa_or,
                                              {.count = seq_q * sff, .gelu = cfg.use_gelu}).is_ok();
                }
            }
            BufferPtr down_dst = *so_or;
            bool down_ready = true;
            if (lw.post_ffn_norm_1.buf) {
                auto sd_or = self.ensure_scratch(fdev, fsc.gdn_qkvz, h_bytes);
                if (sd_or) down_dst = *sd_or;
                else down_ready = false;
            }
            if (act_ok && down_ready &&
                fdev.op_gemm(fs, **sa_or, *lw.shexp_down.buf, *down_dst,
                             {.M = seq_q, .N = H, .K = sff, .trans_b = true,
                              .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype}).is_ok()) {
                bool norm_ok = true;
                if (lw.post_ffn_norm_1.buf) {
                    norm_ok = fdev.op_rmsnorm(fs, *down_dst, *lw.post_ffn_norm_1.buf, **so_or,
                                              {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                               .add_one = cfg.rms_norm_add_one}).is_ok();
                }
                if (norm_ok) {
                    async_shexp_out = *so_or;
                    shexp_launched_async = true;
                }
            }
        }
    }

    Status run_host_mmap_moe() {
        Status st;
        const std::size_t rl_bytes = static_cast<std::size_t>(seq_q) * E * sizeof(float);
        float* out_ptr = ensure_pinned_f32(fdev, fsc.moe_out_pin[hoisted.pin_slot], exp_bytes_tok);
        std::vector<float> rl_fb, lat_fb, out_fb;
        if (!out_ptr) { out_fb.resize(static_cast<std::size_t>(seq_q) * exp_dim, 0.0f); out_ptr = out_fb.data(); }
        float* rl_ptr = nullptr;
        float* lat_ptr = nullptr;

        if (hoisted.active) {
            launch_async_shexp();
            Timer d2h_t;
            if (!(st = fdev.wait_compute_event_host(2u))) return st;
            if (self.profile_moe_) self.prof_d2h_ms_ += d2h_t.elapsed_ms();
            rl_ptr = hoisted.rl_ptr;
            lat_ptr = hoisted.lat_ptr;
        } else {
            rl_ptr = ensure_pinned_f32(fdev, fsc.moe_rl_pin[hoisted.pin_slot], rl_bytes);
            lat_ptr = ensure_pinned_f32(fdev, fsc.moe_lat_pin[hoisted.pin_slot], exp_bytes_tok);
            if (!rl_ptr)  { rl_fb.resize(static_cast<std::size_t>(seq_q) * E); rl_ptr = rl_fb.data(); }
            if (!lat_ptr) { lat_fb.resize(static_cast<std::size_t>(seq_q) * exp_dim); lat_ptr = lat_fb.data(); }
            Timer d2h_t;
            if (fsc.moe_rl_pin[hoisted.pin_slot] && fsc.moe_lat_pin[hoisted.pin_slot]) {
                if (!(st = fdev.copy_from_device_async(fs, rl_ptr, *r_logits_buf, 0, rl_bytes))) return st;
                if (!(st = fdev.copy_from_device_async(fs, lat_ptr, *exp_in_buf, 0, exp_bytes_tok))) return st;
                if (!(st = fs.synchronize())) return st;
            } else {
                if (!(st = fdev.copy_from_device(rl_ptr, *r_logits_buf, 0, rl_bytes))) return st;
                if (!(st = fdev.copy_from_device(lat_ptr, *exp_in_buf, 0, exp_bytes_tok))) return st;
            }
            if (self.profile_moe_) self.prof_d2h_ms_ += d2h_t.elapsed_ms();
            launch_async_shexp();
        }

        if (!(st = self.run_hybrid_moe(fdev, fs, fsc, lw, l, *exp_in_buf, *exp_out_buf,
                                       lat_ptr, rl_ptr, out_ptr, seq_q, exp_dim, FF))) return st;
        moe_ran_fused = true;
        return Status::ok();
    }

    Status try_run_fused_device_moe() {
        Status st;
        const bool is_non_gated_exps = (!lw.moe_gate_exps.buf && lw.moe_up_exps.buf && lw.moe_down_exps.buf);
        if (is_non_gated_exps && lw.moe_up_exps.tensor_scale == 1.0f && lw.moe_down_exps.tensor_scale == 1.0f) {
            const MoeFusedParams mp{
                .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
                .norm_topk_prob = cfg.norm_topk_prob, .gelu = false,
                .gate_dtype = lw.moe_up_exps.dtype, .up_dtype = lw.moe_up_exps.dtype,
                .down_dtype = lw.moe_down_exps.dtype, .non_gated = true,
                .relu_clamp = cfg.relu_clamp, .sigmoid_gating = cfg.expert_gating_sigmoid,
                .router_bias_on_logits = cfg.router_bias_on_logits, .weights_scale = cfg.expert_weights_scale,
            };
            if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, *r_logits_buf,
                                      *lw.moe_up_exps.buf, *lw.moe_up_exps.buf,
                                      *lw.moe_down_exps.buf, *exp_out_buf, mp,
                                      nullptr, nullptr, nullptr, nullptr,
                                      lw.moe_exp_probs_b.buf.get()).is_ok()) {
                self.stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                moe_ran_fused = true;
            }
            return Status::ok();
        }
        if (!((cfg.effective_ffn_act() == ModelConfig::FfnActKind::SwiGLU ||
               cfg.effective_ffn_act() == ModelConfig::FfnActKind::GeGLU) &&
              cfg.effective_moe_gating() != ModelConfig::MoEGatingFunc::SqrtSoftplus &&
              lw.moe_gate_exps.buf && lw.moe_up_exps.buf && lw.moe_down_exps.buf &&
              lw.moe_gate_exps.tensor_scale == 1.0f && lw.moe_up_exps.tensor_scale == 1.0f &&
              lw.moe_down_exps.tensor_scale == 1.0f)) {
            return Status::ok();
        }

        const bool can_fuse_shexp = has_shexp && shexp_gated && seq_q >= 1u && seq_q <= 12u && !is_latent_moe &&
            !cfg.parallel_dense_and_moe && lw.moe_per_expert_scale.empty() &&
            !lw.post_ffn_norm_1.buf && !lw.post_ffn_norm_2.buf &&
            !cfg.expert_gating_sigmoid && (cfg.expert_weights_scale == 1.0f) && !lw.moe_exp_probs_b.buf && (cfg.moe_n_group <= 1u) &&
            lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 &&
            lw.shexp_down.dtype == DType::Q8_0 &&
            (!lw.shexp_gate_inp.buf || lw.shexp_gate_inp.dtype == DType::F32);
        if (can_fuse_shexp) {
            const MoeFusedParams mp_sh{
                .M = seq_q, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
                .norm_topk_prob = g4_fused_rtr_ok_outer ? false : cfg.norm_topk_prob, .gelu = cfg.use_gelu,
                .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype,
                .down_dtype = lw.moe_down_exps.dtype, .shexp_ff = sff,
                .shexp_dtype = lw.shexp_gate.dtype, .preselected_topk = g4_fused_rtr_ok_outer,
            };
            Status mf_st = fdev.op_moe_fused_ffn(fs, *exp_in_buf, g4_fused_rtr_ok_outer ? *g4_rtr_ids_outer : *r_logits_buf,
                                                 *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                 *lw.moe_down_exps.buf, *exp_out_buf, mp_sh,
                                                 lw.shexp_gate.buf.get(), lw.shexp_up.buf.get(),
                                                 lw.shexp_down.buf.get(), lw.shexp_gate_inp.buf.get(),
                                                 g4_fused_rtr_ok_outer ? g4_rtr_w_outer.get() : nullptr);
            if (mf_st.is_ok()) {
                self.stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                moe_ran_fused = true;
                shexp_ran_fused = true;
                return Status::ok();
            }
            SI_LOG_DEBUG("Layer %u fused MoE+shexp (M=%u) fallback: %s", l, seq_q, mf_st.message().c_str());
        }

        if (!lw.moe_per_expert_scale.empty() && lw.moe_per_expert_scale_dev.buf) {
            const MoeFusedParams mp{
                .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
                .norm_topk_prob = g4_fused_rtr_ok_outer ? false : cfg.norm_topk_prob, .gelu = cfg.use_gelu,
                .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype,
                .down_dtype = lw.moe_down_exps.dtype, .preselected_topk = g4_fused_rtr_ok_outer,
                .post_topk_expert_scale = !g4_fused_rtr_ok_outer,
            };
            if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, g4_fused_rtr_ok_outer ? *g4_rtr_ids_outer : *r_logits_buf,
                                      *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                      *lw.moe_down_exps.buf, *exp_out_buf, mp,
                                      nullptr, nullptr, nullptr, nullptr,
                                      g4_fused_rtr_ok_outer ? g4_rtr_w_outer.get() : lw.moe_per_expert_scale_dev.buf.get()).is_ok()) {
                self.stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                moe_ran_fused = true;
            }
            return Status::ok();
        }

        if (cfg.moe_n_group > 1u && cfg.moe_topk_group > 0u && !g4_fused_rtr_ok_outer) {
            std::vector<float> rl_grp(static_cast<std::size_t>(seq_q) * E);
            if (!(st = fdev.copy_from_device(rl_grp.data(), *r_logits_buf, 0, rl_grp.size() * sizeof(float)))) return st;
            std::vector<uint32_t> grp_ids(static_cast<std::size_t>(seq_q) * K_top);
            std::vector<float> grp_w(static_cast<std::size_t>(seq_q) * K_top);
            arch_select_moe_topk(rl_grp.data(), seq_q, E, K_top, cfg,
                                 lw.moe_exp_probs_b_host.empty() ? nullptr : lw.moe_exp_probs_b_host.data(),
                                 lw.moe_per_expert_scale.empty() ? nullptr : lw.moe_per_expert_scale.data(),
                                 static_cast<uint32_t>(lw.moe_per_expert_scale.size()),
                                 grp_ids.data(), grp_w.data());
            const std::size_t ids_b = grp_ids.size() * sizeof(uint32_t);
            const std::size_t w_b   = grp_w.size() * sizeof(float);
            auto ids_or = self.ensure_scratch(fdev, fsc.moe_gpu_ids, ids_b);
            auto w_or   = self.ensure_scratch(fdev, fsc.moe_gpu_w, w_b);
            if (ids_or && w_or &&
                fdev.copy_to_device(**ids_or, 0, grp_ids.data(), ids_b).is_ok() &&
                fdev.copy_to_device(**w_or, 0, grp_w.data(), w_b).is_ok()) {
                const MoeFusedParams mp_grp{
                    .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
                    .norm_topk_prob = false, .gelu = cfg.use_gelu,
                    .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype,
                    .down_dtype = lw.moe_down_exps.dtype, .preselected_topk = true,
                };
                if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, **ids_or,
                                          *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                          *lw.moe_down_exps.buf, *exp_out_buf, mp_grp,
                                          nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                    self.stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
                    moe_ran_fused = true;
                }
            }
            return Status::ok();
        }

        const MoeFusedParams mp{
            .M = seq_q, .H = exp_dim, .FF = FF, .num_experts = E, .top_k = K_top,
            .norm_topk_prob = g4_fused_rtr_ok_outer ? false : cfg.norm_topk_prob, .gelu = cfg.use_gelu,
            .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype,
            .down_dtype = lw.moe_down_exps.dtype, .sigmoid_gating = cfg.expert_gating_sigmoid,
            .router_bias_on_logits = cfg.router_bias_on_logits, .weights_scale = cfg.expert_weights_scale,
            .preselected_topk = g4_fused_rtr_ok_outer,
        };
        if (fdev.op_moe_fused_ffn(fs, *exp_in_buf, g4_fused_rtr_ok_outer ? *g4_rtr_ids_outer : *r_logits_buf,
                                  *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                  *lw.moe_down_exps.buf, *exp_out_buf, mp,
                                  nullptr, nullptr, nullptr, nullptr,
                                  g4_fused_rtr_ok_outer ? g4_rtr_w_outer.get() : lw.moe_exp_probs_b.buf.get()).is_ok()) {
            self.stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;
            moe_ran_fused = true;
        }
        return Status::ok();
    }

    Status run_host_fallback_moe() {
        Status st;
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
        arch_select_moe_topk(router_logits_h.data(), seq_q, E, K_top, cfg,
                             lw.moe_exp_probs_b_host.empty() ? nullptr : lw.moe_exp_probs_b_host.data(),
                             lw.moe_per_expert_scale.empty() ? nullptr : lw.moe_per_expert_scale.data(),
                             static_cast<uint32_t>(lw.moe_per_expert_scale.size()),
                             fb_top_ids.data(), fb_top_w.data());

        std::vector<float> moe_accum_host(static_cast<std::size_t>(seq_q) * exp_dim, 0.0f);
        const std::size_t tok_in_bytes = static_cast<std::size_t>(exp_dim) * sizeof(float);
        const std::size_t tok_ff_bytes = static_cast<std::size_t>(FF) * sizeof(float);
        std::vector<float> exp_out_host(exp_dim);

        const bool use_stacked_fallback = lw.experts.empty() && lw.moe_up_exps.buf != nullptr;
        const std::size_t g_eb = lw.moe_gate_exps.buf ? (static_cast<std::size_t>(FF) * dtype_nbytes(lw.moe_gate_exps.dtype, exp_dim)) : 0u;
        const std::size_t u_eb = lw.moe_up_exps.buf   ? (static_cast<std::size_t>(FF) * dtype_nbytes(lw.moe_up_exps.dtype, exp_dim)) : 0u;
        const std::size_t d_eb = lw.moe_down_exps.buf ? (static_cast<std::size_t>(exp_dim) * dtype_nbytes(lw.moe_down_exps.dtype, FF)) : 0u;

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

        for (uint32_t t = 0u; t < seq_q; ++t) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                const uint32_t eid = fb_top_ids[static_cast<std::size_t>(t) * K_top + k];
                const float eweight = fb_top_w[static_cast<std::size_t>(t) * K_top + k];
                self.moe_heat_.record_hit(l, eid, eweight);
                ++self.stats_.moe_expert_dispatches;

                if (use_stacked_fallback) {
                    if (!(st = self.transfer_buffer(fdev, *exp_in_buf, t * tok_in_bytes, fdev, *fb_in, 0, tok_in_bytes))) return st;
                    if (!(st = self.transfer_buffer(fdev, *lw.moe_up_exps.buf,   eid * u_eb, fdev, *fb_u, 0, u_eb))) return st;
                    if (!(st = self.transfer_buffer(fdev, *lw.moe_down_exps.buf, eid * d_eb, fdev, *fb_d, 0, d_eb))) return st;
                    if (lw.moe_gate_exps.buf) {
                        if (!(st = self.transfer_buffer(fdev, *lw.moe_gate_exps.buf, eid * g_eb, fdev, *fb_g, 0, g_eb))) return st;
                        if (!(st = fdev.op_gemm(fs, *fb_in, *fb_g, *fb_egate, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = lw.moe_gate_exps.tensor_scale, .b_dtype = lw.moe_gate_exps.dtype}))) return st;
                        if (!(st = fdev.op_gemm(fs, *fb_in, *fb_u, *fb_eup,   {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = lw.moe_up_exps.tensor_scale,   .b_dtype = lw.moe_up_exps.dtype}))) return st;
                        if (!(st = self.run_gated_act(fdev, fs, *fb_egate, *fb_eup, *fb_eact, FF))) return st;
                    } else {
                        if (!(st = fdev.op_gemm(fs, *fb_in, *fb_u, *fb_eup, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = lw.moe_up_exps.tensor_scale, .b_dtype = lw.moe_up_exps.dtype}))) return st;
                        if (!(st = self.run_relu_clamp_sqr(fdev, *fb_eup, *fb_eact, FF))) return st;
                    }
                    if (!(st = fdev.op_gemm(fs, *fb_eact, *fb_d, *fb_eout, {.M = 1, .N = exp_dim, .K = FF, .trans_b = true, .alpha = lw.moe_down_exps.tensor_scale, .b_dtype = lw.moe_down_exps.dtype}))) return st;
                    if (!(st = fdev.copy_from_device(exp_out_host.data(), *fb_eout, 0, tok_in_bytes))) return st;
                } else {
                    const auto& ew = lw.experts[eid];
                    Device& edev = *ew.device;
                    Stream& es = edev.default_stream();
                    auto e_in = *edev.allocate(tok_in_bytes);
                    if (!(st = self.transfer_buffer(fdev, *exp_in_buf, t * tok_in_bytes, edev, *e_in, 0, tok_in_bytes))) return st;
                    auto e_up  = *edev.allocate(tok_ff_bytes);
                    auto e_act = *edev.allocate(tok_ff_bytes);
                    auto e_out = *edev.allocate(tok_in_bytes);
                    if (ew.gate.buf) {
                        auto e_gate = *edev.allocate(tok_ff_bytes);
                        if (!(st = edev.op_gemm(es, *e_in, *ew.gate.buf, *e_gate, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = ew.gate.tensor_scale, .b_dtype = ew.gate.dtype}))) return st;
                        if (!(st = edev.op_gemm(es, *e_in, *ew.up.buf,   *e_up,   {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = ew.up.tensor_scale,   .b_dtype = ew.up.dtype}))) return st;
                        if (!(st = self.run_gated_act(edev, es, *e_gate, *e_up, *e_act, FF))) return st;
                    } else {
                        if (!(st = edev.op_gemm(es, *e_in, *ew.up.buf, *e_up, {.M = 1, .N = FF, .K = exp_dim, .trans_b = true, .alpha = ew.up.tensor_scale, .b_dtype = ew.up.dtype}))) return st;
                        if (!(st = self.run_relu_clamp_sqr(edev, *e_up, *e_act, FF))) return st;
                    }
                    if (!(st = edev.op_gemm(es, *e_act, *ew.down.buf, *e_out, {.M = 1, .N = exp_dim, .K = FF, .trans_b = true, .alpha = ew.down.tensor_scale, .b_dtype = ew.down.dtype}))) return st;
                    if (!(st = edev.copy_from_device(exp_out_host.data(), *e_out, 0, tok_in_bytes))) return st;
                }
                float* dst_tok = moe_accum_host.data() + static_cast<std::size_t>(t) * exp_dim;
                for (uint32_t d = 0u; d < exp_dim; ++d) dst_tok[d] += eweight * exp_out_host[d];
            }
        }
        return fdev.copy_to_device(*exp_out_buf, 0, moe_accum_host.data(), exp_bytes_tok);
    }

    Status run_latent_up_and_post_norm() {
        Status st;
        if (is_latent_moe) {
            auto ln_or = self.ensure_scratch(fdev, fsc.moe_latent_norm, exp_bytes_tok);
            if (!ln_or) return ln_or.status();
            Buffer* up_in = exp_out_buf;
            if (lw.moe_routed_norm.buf) {
                if (!(st = fdev.op_rmsnorm(fs, *exp_out_buf, *lw.moe_routed_norm.buf, **ln_or,
                                           {.rows = seq_q, .cols = exp_dim, .eps = cfg.rms_norm_eps,
                                            .add_one = cfg.rms_norm_add_one}))) return st;
                up_in = ln_or->get();
            }
            if (!(st = fdev.op_gemm(fs, *up_in, *lw.moe_latent_up.buf, *moe_out_buf,
                                    {.M = seq_q, .N = H, .K = exp_dim, .trans_b = true,
                                     .b_dtype = lw.moe_latent_up.dtype}))) return st;
        }
        if (lw.post_ffn_norm_2.buf) {
            auto p2_or = self.ensure_scratch(fdev, fsc.post_norm, h_bytes);
            if (!p2_or) return p2_or.status();
            if (!(st = fdev.op_rmsnorm(fs, *moe_out_buf, *lw.post_ffn_norm_2.buf, **p2_or,
                                       {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                        .add_one = cfg.rms_norm_add_one}))) return st;
            moe_out_buf = *p2_or;
        }
        return Status::ok();
    }

    Status run_shared_expert() {
        if (!has_shexp || shexp_ran_fused) return Status::ok();
        Status st;
        if (shexp_launched_async && async_shexp_out) {
            if (!(st = fdev.op_add(fs, *moe_out_buf, *async_shexp_out, *moe_out_buf, {.count = seq_q * H}))) return st;
            prof.mark(fdev, prof.shexp_ms);
            return Status::ok();
        }
        const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
        auto su_or = self.ensure_scratch(fdev, fsc.gdn_out, sff_bytes);
        auto sa_or = self.ensure_scratch(fdev, fsc.k, sff_bytes);
        auto so_or = self.ensure_scratch(fdev, fsc.gdn_qkvz, h_bytes);
        if (!su_or || !sa_or || !so_or) return Status::out_of_memory("shared expert scratch failed");
        bool fused_sh_gu = false;
        bool fused_sh_down = false;
        if (shexp_gated) {
            if (seq_q == 1u && lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f) {
                fused_sh_gu = fdev.op_fused_gate_up_silu(fs, ffn_norm_out, *lw.shexp_gate.buf, *lw.shexp_up.buf, **sa_or,
                                                         seq_q, sff, H, lw.shexp_gate.dtype, lw.shexp_up.dtype,
                                                         cfg.use_gelu).is_ok();
            }
            if (!fused_sh_gu) {
                auto sg_or = self.ensure_scratch(fdev, fsc.q, sff_bytes);
                if (!sg_or) return sg_or.status();
                if (!(st = fdev.op_gemm(fs, ffn_norm_out, *lw.shexp_gate.buf, **sg_or,
                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true,
                                         .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype}))) return st;
                if (!(st = fdev.op_gemm(fs, ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                        {.M = seq_q, .N = sff, .K = H, .trans_b = true,
                                         .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype,
                                         .reuse_a_preq = true}))) return st;
                if (!cfg.ffn_gelu_exact && seq_q >= 3u) {
                    fused_sh_down = fdev.op_silu_mul_gemm(fs, **sg_or, **su_or, *lw.shexp_down.buf, **so_or,
                                                          seq_q, H, sff, lw.shexp_down.dtype,
                                                          lw.shexp_down.tensor_scale, cfg.use_gelu).is_ok();
                }
                if (!fused_sh_down) {
                    if (!(st = self.run_gated_act(fdev, fs, **sg_or, **su_or, **sa_or, seq_q * sff))) return st;
                }
            }
        } else {
            if (!(st = fdev.op_gemm(fs, ffn_norm_out, *lw.shexp_up.buf, **su_or,
                                    {.M = seq_q, .N = sff, .K = H, .trans_b = true,
                                     .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype}))) return st;
            if (!(st = self.run_relu_clamp_sqr(fdev, **su_or, **sa_or, seq_q * sff))) return st;
        }
        if (!fused_sh_down) {
            if (!(st = fdev.op_gemm(fs, **sa_or, *lw.shexp_down.buf, **so_or,
                                    {.M = seq_q, .N = H, .K = sff, .trans_b = true,
                                     .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype,
                                     .reuse_a_preq = fused_sh_gu}))) return st;
        }
        if (lw.shexp_gate_inp.buf) {
            auto sc_or = self.ensure_scratch(fdev, fsc.shexp_sg, static_cast<std::size_t>(seq_q) * sizeof(float));
            if (!sc_or) return sc_or.status();
            if (!(st = fdev.op_gemm(fs, ffn_norm_out, *lw.shexp_gate_inp.buf, **sc_or,
                                    {.M = seq_q, .N = 1, .K = H, .trans_b = true,
                                     .b_dtype = lw.shexp_gate_inp.dtype}))) return st;
            const SigmoidMulParams smp{.rows = seq_q, .cols = H, .scalar_gate = true};
            if (!fdev.op_sigmoid_mul(fs, **sc_or, **so_or, smp).is_ok()) {
                std::vector<float> gv(seq_q), so_h(static_cast<std::size_t>(seq_q) * H);
                if (!(st = fdev.copy_from_device(gv.data(), **sc_or, 0, seq_q * sizeof(float)))) return st;
                if (!(st = fdev.copy_from_device(so_h.data(), **so_or, 0, h_bytes))) return st;
                for (uint32_t t = 0u; t < seq_q; ++t) {
                    const float scv = 1.0f / (1.0f + std::exp(-gv[t]));
                    for (uint32_t d = 0u; d < H; ++d) so_h[static_cast<std::size_t>(t) * H + d] *= scv;
                }
                if (!(st = fdev.copy_to_device(**so_or, 0, so_h.data(), h_bytes))) return st;
            }
        }
        BufferPtr shexp_final = *so_or;
        if (lw.post_ffn_norm_1.buf) {
            auto p1_or = self.ensure_scratch(fdev, fsc.shexp_out, h_bytes);
            if (!p1_or) return p1_or.status();
            if (!(st = fdev.op_rmsnorm(fs, *shexp_final, *lw.post_ffn_norm_1.buf, **p1_or,
                                       {.rows = seq_q, .cols = H, .eps = cfg.rms_norm_eps,
                                        .add_one = cfg.rms_norm_add_one}))) return st;
            shexp_final = *p1_or;
        }
        if (!(st = fdev.op_add(fs, *moe_out_buf, *shexp_final, *moe_out_buf, {.count = seq_q * H}))) return st;
        prof.mark(fdev, prof.shexp_ms);
        return Status::ok();
    }

    Status run() {
        Status st;
        if (!(st = compute_router_and_latent())) return st;
        if (lw.host_moe_up_exps.valid() && lw.host_moe_down_exps.valid()) {
            if (!(st = run_host_mmap_moe())) return st;
        } else {
            if (!(st = try_run_fused_device_moe())) return st;
        }
        if (!moe_ran_fused) {
            if (!(st = run_host_fallback_moe())) return st;
        }
        prof.mark(fdev, prof.moe_ffn_ms);
        if (!(st = run_latent_up_and_post_norm())) return st;
        return run_shared_expert();
    }
};

Status TransformerModel::run_layer_moe_ffn(uint32_t l, LayerWeights& lw, Device& fdev, DeviceScratch& fsc,
                                           const Buffer& h_buf, Buffer& ffn_norm_out, Buffer* shortcut_buf,
                                           BufferPtr& moe_out_buf, uint32_t seq_q, std::size_t h_bytes,
                                           const HoistedMoeState& hoisted, TrunkProfile& prof) {
    return MoeFfnRunner(*this, l, lw, fdev, fsc, h_buf, ffn_norm_out, shortcut_buf,
                        moe_out_buf, seq_q, h_bytes, hoisted, prof).run();
}

} // namespace si
