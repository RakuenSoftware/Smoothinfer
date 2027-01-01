#include "cuda_device.h"
#include "../common/qwen4_gpu_kernels.h"

namespace si::cuda {

namespace {
inline bool nvfp4_moe_disabled() noexcept {
    static const bool dis = env_flag_enabled("SI_DISABLE_NVFP4_MOE");
    return dis;
}

inline bool nvfp4_allow_lossy_ggml_moe() noexcept {
    static const bool allow = env_flag_enabled("SI_CUDA_ALLOW_LOSSY_GGML_NVFP4");
    return allow;
}
inline bool small_dedup_moe_enabled() noexcept {
    static const bool en = !env_flag_enabled("SI_DISABLE_SMALL_DEDUP_MOE");
    return en;
}
inline uint32_t small_dedup_moe_min_m() noexcept {
    static const uint32_t min_m = []() {
        const char* e = std::getenv("SI_SMALL_DEDUP_MIN_M");
        int v = e ? std::atoi(e) : 4;
        return (v >= 2 && v <= 7) ? static_cast<uint32_t>(v) : 4u;
    }();
    return min_m;
}
inline bool moe_uses_q8_1(DType dt, int rad_ty) noexcept {
    return dt == DType::MXFP4 ||
           (rad_ty >= RAD_GG_Q4_0 && rad_ty <= RAD_GG_IQ4_XS) ||
           (rad_ty == RAD_GG_IQ3_XXS);
}
} // namespace

void CudaDevice::init_moe_gdn_runtime() {
    prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_hc_norm));
    if (has_fp4_tc_) {
        // Warp-level mma.sync.aligned.kind::mxf4nvf4 is sm_120a/sm_121a only (sm_100a/103a use tcgen05/cuBLASLt).
        if (cc_major_ >= 12) {
            int* d_flag = nullptr;
            if (cudaMalloc(&d_flag, sizeof(int)) == cudaSuccess && d_flag) {
                int h_flag = 0;
                si::gpu::k_probe_sm120a<<<1u, 1u, 0, stream_->handle()>>>(d_flag);
                if (cudaMemcpyAsync(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost, stream_->handle()) == cudaSuccess &&
                    cudaStreamSynchronize(stream_->handle()) == cudaSuccess) {
                    has_fp4_mma_ = (h_flag == 1);
                }
                (void)cudaFree(d_flag);
            }
        }
    }
    if (has_coop_launch_ && num_sms_ > 0u) {
        gdn_coop_grd_   = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<false>), 128u, num_sms_, 4u);
        gdn_coop_grd_r_ = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<true>), 128u, num_sms_, 4u);
        gdn_mb_coop_grd_ = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_mb_coop), 128u, num_sms_, 2u);
    }
}

Status CudaDevice::op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) {
    q8_preq_invalidate(h);
    const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_enter<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<float*>(h.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) {
    q8_preq_invalidate(n_out);
    const uint32_t blocks = p.tokens * p.hc_count;
    if (blocks == 0 || p.hidden_dim == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_norm<<<blocks, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(h.native_handle()),
        static_cast<const float*>(w.native_handle()),
        static_cast<float*>(n_out.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) {
    q8_preq_invalidate(lo); if (inj) q8_preq_invalidate(*inj);
    const uint32_t stride = inj ? (p.low_rank + p.hc_count) : p.low_rank;
    const uint32_t total = p.tokens * stride;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_split_gate<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(lo_inj.native_handle()),
        static_cast<float*>(lo.native_handle()),
        inj ? static_cast<float*>(inj->native_handle()) : nullptr,
        p.tokens, p.low_rank, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) {
    q8_preq_invalidate(x_out);
    const uint32_t total = p.tokens * p.hidden_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if ((p.hidden_dim & 3u) == 0u) {
        const uint32_t total4 = total >> 2u;
        si::gpu::k_hc_mix_f4<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(n_in.native_handle()),
            static_cast<const float*>(gate.native_handle()),
            static_cast<float*>(x_out.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }
    si::gpu::k_hc_mix<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(n_in.native_handle()),
        static_cast<const float*>(gate.native_handle()),
        static_cast<float*>(x_out.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) {
    q8_preq_invalidate(h);
    const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if ((p.hidden_dim & 3u) == 0u) {
        const uint32_t total4 = total >> 2u;
        si::gpu::k_hc_write_f4<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(y.native_handle()),
            static_cast<const float*>(inj.native_handle()),
            static_cast<float*>(h.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }
    si::gpu::k_hc_write<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(y.native_handle()),
        static_cast<const float*>(inj.native_handle()),
        static_cast<float*>(h.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_hc_static_read(Stream&, const Buffer& h_streams,
                         const Buffer& w_read, const Buffer& norm_w,
                         Buffer& x_out, const HcParams& p) {
    q8_preq_invalidate(x_out);
    if (p.tokens == 0 || p.hidden_dim == 0 || p.hc_count == 0 || p.hc_count > 8u) {
        return Status::unimplemented("cuda op_hc_static_read unsupported shape");
    }
    cudaSetDevice(dev_id_);
    si::gpu::k_hc_static_read<<<p.tokens, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(h_streams.native_handle()),
        static_cast<const float*>(w_read.native_handle()),
        static_cast<const float*>(norm_w.native_handle()),
        static_cast<float*>(x_out.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count, p.eps);
    return check_launch();
}

Status CudaDevice::op_hc_static_write(Stream&, Buffer& h_streams,
                          const Buffer& mix_w, const Buffer& w_write,
                          const Buffer& y, const HcParams& p) {
    q8_preq_invalidate(h_streams);
    const uint32_t total = p.tokens * p.hidden_dim;
    if (total == 0 || p.hc_count == 0 || p.hc_count > 8u) return Status::ok();
    cudaSetDevice(dev_id_);
    const uint32_t n_work = ((p.hidden_dim & 3u) == 0u && p.hc_count == 3u) ? (total >> 2u) : total;
    si::gpu::k_hc_static_write<<<(n_work + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<float*>(h_streams.native_handle()),
        static_cast<const float*>(mix_w.native_handle()),
        static_cast<const float*>(w_write.native_handle()),
        static_cast<const float*>(y.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    return check_launch();
}

Status CudaDevice::op_relu_clamp_sqr(Stream&, const Buffer& x, Buffer& y, uint32_t count, float cap) {
    q8_preq_invalidate(y);
    if (count == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_relu_clamp_sqr<<<(count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<float*>(y.native_handle()),
        count, cap);
    return check_launch();
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
bool CudaDevice::try_hc_read_fused_nvfp4_prefill(Stream& s, Buffer& h,
                                                 const Buffer* prev_y, const Buffer* prev_inj,
                                                 const Buffer& w_norm, const Buffer& w_down_inj,
                                                 const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                                                 const HcParams& p, uint32_t hn, uint32_t out_cols,
                                                 Status& out_st) {
    // Ultra-fast FP16 intermediate HC path for Blackwell prefill (M >= 64):
    // Cuts HC DRAM traffic & VRAM footprint in HALF (16 MB vs 32 MB at M=1024)!
    static const bool hc_w4a4_ok = []() {
        const char* v = std::getenv("SI_CUDA_NVFP4_GEMM_LEVELS");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    const bool hc_native_fp4 = (p.down_inj_dtype == DType::NVFP4 || p.down_inj_dtype == DType::NVFP4_SPLIT) &&
                               (p.up_dtype == DType::NVFP4 || p.up_dtype == DType::NVFP4_SPLIT);
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || capturing_graph_ ||
        !((hc_native_fp4 && hc_w4a4_ok) || nvfp4_allow_lossy_ggml_moe()) ||
        p.tokens < 64u || (hn & 63u) != 0u || (p.low_rank & 63u) != 0u || (p.hidden_dim & 15u) != 0u) {
        return false;
    }
    auto align256 = [](std::size_t x) { return (x + 255u) & ~std::size_t{255u}; };
    const uint32_t m_pad_hc = (p.tokens + 15u) & ~15u;
    const uint32_t r_pad_hc = (m_pad_hc + 127u) & ~127u;
    const bool use_fused_up_mix = (p.up_dtype == DType::Q8_0 && p.low_rank <= 256u &&
                                   (p.hidden_dim & 1u) == 0u);
    const uint32_t out_cols_pad   = (out_cols + 15u) & ~15u;
    const std::size_t n_f16_bytes = align256(static_cast<std::size_t>(m_pad_hc) * hn * sizeof(__half));
    const std::size_t li_bytes    = align256(static_cast<std::size_t>(m_pad_hc) * out_cols_pad * sizeof(float));
    const std::size_t lo_bytes    = use_fused_up_mix ? 0u : align256(static_cast<std::size_t>(m_pad_hc) * p.low_rank * sizeof(float));
    const std::size_t lo_fp4_b    = align256((static_cast<std::size_t>(m_pad_hc) * p.low_rank) >> 1u);
    const std::size_t lo_sf_b     = align256(static_cast<std::size_t>(m_pad_hc) * (p.low_rank >> 4u));
    // Fused k_hc_split_gate_nvfp4 + k_hc_up_mix_{q8_,}nvfp4_tc eliminates view_lo and gate_f16!
    const std::size_t total_arena = use_fused_up_mix
        ? (n_f16_bytes + li_bytes + lo_fp4_b + lo_sf_b)
        : (n_f16_bytes * 2u + li_bytes + lo_bytes);
    if (Status st = ensure_dev_buf(phase_arena_, total_arena, 0u, nullptr, true); !st) {
        out_st = st;
        return true;
    }
    const std::size_t a_fp4_b = (static_cast<std::size_t>(m_pad_hc) * hn) >> 1u;
    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(m_pad_hc, hn);
    const void* prev_a = nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr;
    const void* prev_sf = nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr;
    ensure_dev_buf_opt(nvfp4_a_, a_fp4_b);
    ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b);
    if ((nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr) != prev_a ||
        (nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr) != prev_sf) {
        nvfp4_a_invalidate();
    }
    const bool direct_fp4 = (nvfp4_a_ && nvfp4_a_sf_ &&
                             nvfp4_a_->size_bytes() >= a_fp4_b &&
                             nvfp4_a_sf_->size_bytes() >= a_sf_b &&
                             (p.hidden_dim & 63u) == 0u);
    if (direct_fp4) nvfp4_a_invalidate();
    auto* abase = static_cast<uint8_t*>(phase_arena_->native_handle());
    auto* n_f16 = reinterpret_cast<__half*>(abase);
    const std::size_t off_li = use_fused_up_mix ? n_f16_bytes : (2u * n_f16_bytes);
    CudaBuffer view_li(*this, dev_id_, abase + off_li, li_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);

    si::gpu::k_hc_write_norm_f16_batched<<<(direct_fp4 ? r_pad_hc : p.tokens) * p.hc_count, 256u, 0, stream_->handle()>>>(
        static_cast<float*>(h.native_handle()),
        prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
        prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
        static_cast<const float*>(w_norm.native_handle()),
        n_f16, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u,
        direct_fp4 ? static_cast<uint8_t*>(nvfp4_a_->native_handle()) : nullptr,
        direct_fp4 ? static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()) : nullptr,
        m_pad_hc);
    Status st = check_launch();
    if (!st) {
        out_st = st;
        return true;
    }

    if (!try_nvfp4_gemm_raw(n_f16, true, w_down_inj.native_handle(), p.down_inj_dtype,
                            view_li.native_handle(), false, p.tokens, out_cols, hn, 1.0f, 0.0f,
                            direct_fp4, use_fused_up_mix ? out_cols_pad : 0u)) {
        return false;
    }
    if (use_fused_up_mix) {
        auto* lo_fp4 = reinterpret_cast<uint32_t*>(abase + off_li + li_bytes);
        auto* lo_sf  = reinterpret_cast<uint32_t*>(abase + off_li + li_bytes + lo_fp4_b);
        const std::size_t lo_blks = static_cast<std::size_t>(p.tokens) * (p.low_rank >> 4u);
        si::gpu::k_hc_split_gate_nvfp4<<<static_cast<uint32_t>((lo_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(view_li.native_handle()),
            lo_fp4, lo_sf, static_cast<float*>(inj_out.native_handle()),
            p.tokens, p.low_rank, p.hc_count, out_cols_pad);
        const dim3 grd_um((p.hidden_dim + 63u) / 64u, (p.tokens + 63u) / 64u);
        const std::size_t wup_fp4_b = (static_cast<std::size_t>(hn) * p.low_rank) >> 1u;
        const std::size_t wup_sf_b  = static_cast<std::size_t>(hn) * (p.low_rank >> 4u);
        if (nvfp4_b_ && nvfp4_b_sf_ &&
            nvfp4_b_->size_bytes() >= wup_fp4_b && nvfp4_b_sf_->size_bytes() >= wup_sf_b &&
            p.tokens >= 128u) {
            auto* wup_fp4 = static_cast<uint32_t*>(nvfp4_b_->native_handle());
            auto* wup_sf  = static_cast<uint32_t*>(nvfp4_b_sf_->native_handle());
            const uint32_t wup_blks = hn * (p.low_rank >> 5u);
            si::gpu::k_q8_to_nvfp4_rowmajor<<<(wup_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                static_cast<const uint8_t*>(w_up.native_handle()), wup_fp4, wup_sf, hn, p.low_rank);
            si::gpu::k_hc_up_mix_nvfp4_tc<<<grd_um, 256u, 0, stream_->handle()>>>(
                lo_fp4, lo_sf, wup_fp4, wup_sf,
                n_f16, static_cast<float*>(x_out.native_handle()),
                p.tokens, p.hidden_dim, p.hc_count, p.low_rank);
        } else {
            si::gpu::k_hc_up_mix_q8_nvfp4_tc<<<grd_um, 256u, 0, stream_->handle()>>>(
                lo_fp4, lo_sf,
                static_cast<const uint8_t*>(w_up.native_handle()),
                n_f16, static_cast<float*>(x_out.native_handle()),
                p.tokens, p.hidden_dim, p.hc_count, p.low_rank);
        }
        out_st = check_launch();
        return true;
    }
    CudaBuffer view_lo(*this, dev_id_, abase + off_li + li_bytes, lo_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
    st = op_hc_split_gate(s, view_li, view_lo, &inj_out, p);
    if (!st) {
        out_st = st;
        return true;
    }
    auto* gate_f16 = reinterpret_cast<__half*>(abase + n_f16_bytes);
    if (!try_nvfp4_gemm_raw(view_lo.native_handle(), false, w_up.native_handle(), p.up_dtype,
                            gate_f16, true, p.tokens, hn, p.low_rank, 1.0f, 0.0f)) {
        return false;
    }
    const uint32_t total4 = (p.tokens * p.hidden_dim) >> 2u;
    si::gpu::k_hc_mix_f16<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        n_f16, gate_f16, static_cast<float*>(x_out.native_handle()),
        p.tokens, p.hidden_dim, p.hc_count);
    out_st = check_launch();
    return true;
}
#endif

Status CudaDevice::hc_read_fused_q8_mb(Buffer& h, const Buffer* prev_y, const Buffer* prev_inj,
                                       const Buffer& w_norm, const Buffer& w_down_inj,
                                       const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                                       const HcParams& p, uint32_t hn, uint32_t out_cols) {
    // Ultra-fast Fused M = 2..12 HC path for MTP/Suffix speculative verify (3 launches, 1x weight reads, 0 hc_gate DRAM!):
    const std::size_t n_bytes  = static_cast<std::size_t>(p.tokens) * hn * sizeof(float);
    const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
    const std::size_t lo_bytes = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
    const std::size_t n_alloc  = std::max<std::size_t>(n_bytes,  static_cast<std::size_t>(12u) * hn * sizeof(float));
    const std::size_t q8_alloc = std::max<std::size_t>(q8_bytes, static_cast<std::size_t>(12u) * (hn >> 5u) * sizeof(RadGgmlQ8_1));
    const std::size_t lo_alloc = std::max<std::size_t>(lo_bytes, static_cast<std::size_t>(12u) * p.low_rank * sizeof(float));
    if (Status st = ensure_dev_buf(hc_n_, n_bytes, n_alloc); !st) return st;
    if (Status st = ensure_dev_buf(q8_act_, q8_bytes, q8_alloc); !st) return st;
    if (Status st = ensure_dev_buf(hc_lo_, lo_bytes, lo_alloc); !st) return st;
    auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
    auto* n_q8   = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
    auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

    if (n_q8 && p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
        si::gpu::k_hc_write_norm_q8_1_mb_1024<<<p.tokens * p.hc_count, 1024u, 0, stream_->handle()>>>(
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            n_ptr, n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    } else {
        si::gpu::k_hc_write_norm_q8_1_batched<<<p.tokens * p.hc_count, 256u, 0, stream_->handle()>>>(
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            n_ptr, n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    }
    if (Status st = check_launch(); !st) return st;

    const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
    auto launch_mb = [&]<uint32_t MB>() -> Status {
        si::gpu::k_hc_down_inj_split_q8_0_mb<MB><<<out_cols, 256u, 0, stream_->handle()>>>(
            n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
            lo_ptr, static_cast<float*>(inj_out.native_handle()),
            p.low_rank, p.hc_count, hn, down_rb);
        if (Status s1 = check_launch(); !s1) return s1;
        si::gpu::k_hc_up_mix_q8_0_mb_hc4_lr256<MB><<<(p.hidden_dim + 7u) / 8u, 256u, 0, stream_->handle()>>>(
            lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(x_out.native_handle()), p.hidden_dim);
        return check_launch();
    };
    return dispatch_const_range<2u, 12u>(p.tokens, launch_mb);
}

Status CudaDevice::hc_read_fused_batched_fallback(Stream& s, Buffer& h,
                                                  const Buffer* prev_y, const Buffer* prev_inj,
                                                  const Buffer& w_norm, const Buffer& w_down_inj,
                                                  const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                                                  const HcParams& p, uint32_t hn, uint32_t out_cols) {
    auto align256 = [](std::size_t x) { return (x + 255u) & ~std::size_t{255u}; };
    // Unblocked pre-quantized INT8 MMA Down for ALL M >= 13 (eliminates extra f32->q8_1 launch + view_n re-read!)
    const bool use_preq_int8 = (p.down_inj_dtype == DType::Q8_0 && has_int8_mma_ &&
                                p.tokens >= 13u && (hn & 63u) == 0u);
    // Fused INT8 Tensor Core Up + Sigmoid-Mix (eliminates [M, H*HC] view_gate allocation, write/read & op_hc_mix!)
    const bool use_fused_up_mix_i8 = (p.up_dtype == DType::Q8_0 && has_int8_mma_ &&
                                      p.tokens >= 13u && p.low_rank > 0u && p.low_rank <= 256u &&
                                      (p.low_rank & 31u) == 0u && (p.hidden_dim & 31u) == 0u);
    const std::size_t n_bytes  = align256(static_cast<std::size_t>(p.tokens) * hn * sizeof(float));
    const std::size_t li_bytes = align256(static_cast<std::size_t>(p.tokens) * out_cols * sizeof(float));
    const std::size_t lo_bytes = align256(static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float));
    const std::size_t gate_bytes = use_fused_up_mix_i8 ? 0u : n_bytes;
    const std::size_t total_arena = n_bytes + gate_bytes + li_bytes + lo_bytes;
    if (Status st = ensure_dev_buf(phase_arena_, total_arena, 0u, nullptr, true); !st) return st;
    auto* abase = static_cast<uint8_t*>(phase_arena_->native_handle());
    CudaBuffer view_n(*this, dev_id_, abase, n_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
    CudaBuffer view_li(*this, dev_id_, abase + n_bytes + gate_bytes, li_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
    CudaBuffer view_lo(*this, dev_id_, abase + n_bytes + gate_bytes + li_bytes, lo_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);

    RadGgmlQ8_1* n_q8 = nullptr;
    if (use_preq_int8) {
        const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
        if (Status st = ensure_dev_buf(q8_act_, q8_bytes); !st) return st;
        n_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
    }

    if (n_q8 && p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
        si::gpu::k_hc_write_norm_q8_1_mb_1024<<<p.tokens * p.hc_count, 1024u, 0, stream_->handle()>>>(
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            static_cast<float*>(view_n.native_handle()),
            n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    } else {
        si::gpu::k_hc_write_norm_q8_1_batched<<<p.tokens * p.hc_count, 256u, 0, stream_->handle()>>>(
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            static_cast<float*>(view_n.native_handle()),
            n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    }
    Status st = check_launch();
    if (!st) return st;

    if (use_preq_int8 && n_q8) {
        const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
        launch_q8_0_int8_mma_preq_raw(
            n_q8,
            static_cast<const uint8_t*>(w_down_inj.native_handle()),
            static_cast<float*>(view_li.native_handle()),
            p.tokens, out_cols, hn, down_rb, 1.0f, 0.0f);
        st = check_launch();
        if (!st) return st;
    } else {
        st = op_gemm(s, view_n, w_down_inj, view_li,
                     {.M = p.tokens, .N = out_cols, .K = hn, .trans_b = true, .b_dtype = p.down_inj_dtype});
        if (!st) return st;
    }

    st = op_hc_split_gate(s, view_li, view_lo, &inj_out, p);
    if (!st) return st;

    if (use_fused_up_mix_i8) {
        const uint32_t lo_slabs = p.tokens * (p.low_rank >> 5u);
        const std::size_t lo_q8_b = static_cast<std::size_t>(lo_slabs) * sizeof(RadGgmlQ8_1);
        if (Status qs = ensure_dev_buf(q8_act_, lo_q8_b); !qs) return qs;
        auto* lo_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        launch_quantize_q8_1(static_cast<const float*>(view_lo.native_handle()), lo_q8, lo_slabs);
        const std::size_t up_rb = dtype_nbytes(DType::Q8_0, p.low_rank);
        const dim3 grd((p.hidden_dim + 63u) / 64u, (p.tokens + 63u) / 64u, 1u);
        si::gpu::k_hc_up_mix_q8_0_int8_mma<<<grd, 256u, 0, stream_->handle()>>>(
            lo_q8, static_cast<const float*>(view_n.native_handle()),
            static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(x_out.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count, p.low_rank, up_rb);
        return check_launch();
    }

    CudaBuffer view_gate(*this, dev_id_, abase + n_bytes, n_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
    st = op_gemm(s, view_lo, w_up, view_gate,
                 {.M = p.tokens, .N = hn, .K = p.low_rank, .trans_b = true, .b_dtype = p.up_dtype});
    if (!st) return st;
    return op_hc_mix(s, view_n, view_gate, x_out, p);
}

Status CudaDevice::hc_read_fused_m1(Buffer& h, const Buffer* prev_y, const Buffer* prev_inj,
                                    const Buffer& w_norm, const Buffer& w_down_inj,
                                    const Buffer& w_up, Buffer& x_out, Buffer& inj_out,
                                    const HcParams& p) {
    if (p.down_inj_dtype != DType::Q8_0 || p.up_dtype != DType::Q8_0 ||
        p.low_rank > 512u || (p.low_rank & 31u) != 0u) {
        return Status::unimplemented("cuda op_hc_read_fused M==1 requires Q8_0, low_rank<=512");
    }
    cudaSetDevice(dev_id_);
    const uint32_t hn = p.hc_count * p.hidden_dim;
    const std::size_t n_bytes  = static_cast<std::size_t>(hn) * sizeof(float);
    const std::size_t q8_bytes = static_cast<std::size_t>(hn >> 5u) * sizeof(RadGgmlQ8_1);
    const std::size_t lo_bytes = static_cast<std::size_t>(p.low_rank) * sizeof(float);
    if (Status st = ensure_dev_buf(hc_n_, n_bytes, static_cast<std::size_t>(12u) * n_bytes); !st) return st;
    if (Status st = ensure_dev_buf(q8_act_, q8_bytes, static_cast<std::size_t>(12u) * q8_bytes); !st) return st;
    if (Status st = ensure_dev_buf(hc_lo_, lo_bytes, static_cast<std::size_t>(12u) * lo_bytes); !st) return st;

    auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
    auto* n_q8   = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
    auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

    // 1. Optional prev hc_write + grouped RMSNorm + Q8_1 quantize (1024-thread + Hopper/Blackwell PDL!)
    if (n_q8 && p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
        si::gpu::si_launch_pdl(has_pdl_, dim3(p.hc_count), dim3(1024u), stream_->handle(),
            si::gpu::k_hc_write_norm_q8_1_m1_1024,
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            n_ptr, n_q8, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    } else {
        si::gpu::k_hc_write_norm_q8_1_m1<<<p.hc_count, 256u, 0, stream_->handle()>>>(
            static_cast<float*>(h.native_handle()),
            prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
            prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
            static_cast<const float*>(w_norm.native_handle()),
            n_ptr, n_q8, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
    }
    if (Status st = check_launch(); !st) return st;

    // 2. hc_down_inject (Q8_0) + silu/2*sigmoid split (8 warps/row + PDL weight prefetch!)
    const uint32_t out_cols = p.low_rank + p.hc_count;
    const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
    si::gpu::si_launch_pdl(has_pdl_, dim3(out_cols), dim3(256u), stream_->handle(),
        si::gpu::k_hc_down_inj_split_q8_0_m1_256,
        n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
        lo_ptr, static_cast<float*>(inj_out.native_handle()),
        p.low_rank, p.hc_count, hn, down_rb);
    if (Status st = check_launch(); !st) return st;

    // 3. Shared-mem Lo Q8_1 quantize + hc_up (Q8_0) + sigmoid*N + fused X_q8_out emission into q8_preq_buf_!
    if (p.hc_count == 4u && p.low_rank == 256u) {
        if ((p.hidden_dim & 31u) == 0u) {
            RadGgmlQ8_1* x_q8_out = q8_preq_prepare(p.hidden_dim);
            si::gpu::si_launch_pdl(has_pdl_, dim3(p.hidden_dim >> 5u), dim3(1024u), stream_->handle(),
                si::gpu::k_hc_up_mix_q8_0_m1_hc4_lr256_q8out,
                lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(x_out.native_handle()), x_q8_out, p.hidden_dim);
            if (x_q8_out) q8_preq_commit(x_out, p.hidden_dim);
            return check_launch();
        }
        si::gpu::k_hc_up_mix_q8_0_m1_hc4_lr256<<<(p.hidden_dim + 7u) / 8u, 256u, 0, stream_->handle()>>>(
            lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(x_out.native_handle()), p.hidden_dim);
        return check_launch();
    }
    const std::size_t up_rb = dtype_nbytes(DType::Q8_0, p.low_rank);
    si::gpu::k_hc_up_mix_q8_0_m1<<<(p.hidden_dim + 3u) / 4u, 128u, 0, stream_->handle()>>>(
        lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
        static_cast<float*>(x_out.native_handle()),
        p.hidden_dim, p.hc_count, p.low_rank, up_rb);
    return check_launch();
}

Status CudaDevice::op_hc_read_fused(Stream& s, Buffer& h,
                        const Buffer* prev_y, const Buffer* prev_inj,
                        const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                        Buffer& x_out, Buffer& inj_out, const HcParams& p) {
    q8_preq_invalidate(h); q8_preq_invalidate(inj_out); q8_preq_invalidate(x_out);
    if (p.tokens == 0u || p.hc_count == 0u || p.hidden_dim == 0u ||
        p.low_rank == 0u || (p.hidden_dim & 31u) != 0u) {
        return Status::unimplemented("cuda op_hc_read_fused invalid dims");
    }
    ScopedEv ev_guard(*this, 0, p.tokens == prof_m_);
    if (p.tokens == 1u) {
        return hc_read_fused_m1(h, prev_y, prev_inj, w_norm, w_down_inj, w_up, x_out, inj_out, p);
    }
    cudaSetDevice(dev_id_);
    const uint32_t hn = p.hc_count * p.hidden_dim;
    const uint32_t out_cols = p.low_rank + p.hc_count;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    Status prefill_st = Status::ok();
    if (try_hc_read_fused_nvfp4_prefill(s, h, prev_y, prev_inj, w_norm, w_down_inj, w_up,
                                        x_out, inj_out, p, hn, out_cols, prefill_st)) {
        return prefill_st;
    }
#endif
    if (p.tokens >= 2u && p.tokens <= 12u &&
        p.down_inj_dtype == DType::Q8_0 && p.up_dtype == DType::Q8_0 &&
        p.hc_count == 4u && p.low_rank == 256u) {
        return hc_read_fused_q8_mb(h, prev_y, prev_inj, w_norm, w_down_inj, w_up, x_out, inj_out, p, hn, out_cols);
    }
    return hc_read_fused_batched_fallback(s, h, prev_y, prev_inj, w_norm, w_down_inj, w_up, x_out, inj_out, p, hn, out_cols);
}

Status CudaDevice::op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) {
    q8_preq_invalidate(q); q8_preq_invalidate(gate);
    const uint32_t total = p.tokens * p.n_heads * p.head_dim;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::si_launch_pdl(has_pdl_ && p.tokens == 1u, dim3((total + 255u) / 256u), dim3(256u), stream_->handle(),
        si::gpu::k_q_gate_split,
        static_cast<const float*>(qg.native_handle()),
        static_cast<float*>(q.native_handle()),
        static_cast<float*>(gate.native_handle()),
        p.tokens, p.n_heads, p.head_dim);
    return check_launch();
}

Status CudaDevice::op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) {
    const uint32_t total = p.rows * p.cols;
    if (total == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if (p.rows == 1u && (p.cols & 31u) == 0u) {
        if (RadGgmlQ8_1* y_q8 = q8_preq_prepare(total)) {
            const uint32_t n_slabs = total >> 5u;
            si::gpu::si_launch_pdl(has_pdl_, dim3((n_slabs + 3u) / 4u), dim3(128u), stream_->handle(),
                si::gpu::k_sigmoid_mul_q8out,
                static_cast<const float*>(gate.native_handle()),
                static_cast<float*>(y.native_handle()),
                y_q8, n_slabs, p.scalar_gate ? 1u : 0u);
            q8_preq_commit(y, total);
            return check_launch();
        }
    }
    q8_preq_invalidate(y);
    si::gpu::k_sigmoid_mul<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(gate.native_handle()),
        static_cast<float*>(y.native_handle()),
        p.rows, p.cols, p.scalar_gate ? 1u : 0u);
    return check_launch();
}

std::size_t CudaDevice::gdn_c16_ws_bytes(uint32_t slice_len, uint32_t R,
                                         uint32_t n_v_heads, uint32_t head_v_dim) noexcept {
    const uint32_t n_chunks = (slice_len * R + 15u) >> 4u;
    const std::size_t n_blk = static_cast<std::size_t>(n_v_heads) * n_chunks;
    return n_blk * (2048u + 16u * head_v_dim + 2048u + 2048u + 256u) * sizeof(__half) +
           n_blk * sizeof(float) + 256u;
}

Status CudaDevice::launch_gdn_conv1d(const float* qkvz_ptr, const Buffer& conv_w, Buffer& conv_state,
                                     float* co_ptr, uint32_t seq_len, const GdnGpuParams& p) {
    if (seq_len >= 16u && p.conv_kernel <= 4u) {
        dim3 cgrd((p.conv_dim + 255u) / 256u, (seq_len + 7u) / 8u);
        si::gpu::k_gdn_conv1d_prefill<<<cgrd, 256u, 0, stream_->handle()>>>(
            qkvz_ptr, p.qkvz_stride,
            static_cast<const float*>(conv_w.native_handle()),
            static_cast<const float*>(conv_state.native_handle()),
            co_ptr, seq_len, p.conv_dim, p.conv_kernel);
        if (Status st = check_launch(); !st) return st;
        si::gpu::k_gdn_conv1d_state_upd<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            qkvz_ptr, p.qkvz_stride,
            static_cast<float*>(conv_state.native_handle()),
            seq_len, p.conv_dim, p.conv_kernel);
        return check_launch();
    }
    si::gpu::k_gdn_conv1d<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        qkvz_ptr, p.qkvz_stride,
        static_cast<const float*>(conv_w.native_handle()),
        static_cast<float*>(conv_state.native_handle()),
        co_ptr, seq_len, p.conv_dim, p.conv_kernel);
    return check_launch();
}

bool CudaDevice::try_gdn_coop(const Buffer& qkvz, const Buffer* z_sep, const Buffer& ba,
                              const Buffer* alpha_sep, const Buffer& conv_w, const Buffer* a_log,
                              const Buffer* dt_bias, const Buffer* norm_w, Buffer& conv_state,
                              Buffer& ssm_state, Buffer& out, float* co_ptr, const GdnGpuParams& p) {
    // Cooperative single-launch GDN mega-kernel (M==1 8-lane 128B w/ OutQ8 or M=2..12 multi-token):
    uint32_t R_coop = std::max<uint32_t>(1u, p.householder_count);
    const uint32_t coop_cap = (R_coop == 1u) ? gdn_coop_grd_ : gdn_coop_grd_r_;
    const bool coop_dims_ok = has_coop_launch_ && p.head_k_dim == 128u &&
                              (p.head_v_dim & 31u) == 0u && p.head_v_dim <= 128u;
    const bool coop_m1_ok = coop_dims_ok && coop_cap >= 4u && p.seq_len == 1u;
    const bool coop_mb_ok = coop_dims_ok && gdn_mb_coop_grd_ >= 4u &&
                            p.seq_len >= 2u && p.seq_len <= 12u && R_coop == 1u;
    if (!coop_m1_ok && !coop_mb_ok) return false;

    const float* qkvz_p = static_cast<const float*>(qkvz.native_handle());
    uint32_t qkvz_s     = p.qkvz_stride;
    const float* zsep_p = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
    const float* ba_p   = static_cast<const float*>(ba.native_handle());
    uint32_t ba_s       = p.ba_stride;
    const float* asep_p = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
    const float* cw_p   = static_cast<const float*>(conv_w.native_handle());
    const float* alog_p = a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr;
    const float* dtb_p  = dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr;
    const float* nw_p   = norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr;
    float* cstate_p     = static_cast<float*>(conv_state.native_handle());
    float* sstate_p     = static_cast<float*>(ssm_state.native_handle());
    float* out_p        = static_cast<float*>(out.native_handle());
    uint32_t slen       = p.seq_len;
    uint32_t cdim       = p.conv_dim;
    uint32_t cwk        = p.conv_kernel;
    uint32_t nkh        = p.n_k_heads;
    uint32_t nvh        = p.n_v_heads;
    uint32_t hvd        = p.head_v_dim;
    float neps          = p.norm_eps;
    uint32_t aneg       = p.a_is_neg_exp ? 1u : 0u;
    uint32_t sgate      = p.sigmoid_gate ? 1u : 0u;
    uint32_t tv         = p.tiled_v_heads ? 1u : 0u;
    float dmin          = p.decay_min;
    uint32_t gbn        = p.gate_before_norm ? 1u : 0u;
    if (coop_m1_ok) {
        const uint32_t out_elems = p.n_v_heads * p.head_v_dim;
        RadGgmlQ8_1* out_q8_p = q8_preq_prepare(out_elems);
        void* args[] = {
            &qkvz_p, &qkvz_s, &zsep_p, &ba_p, &ba_s, &asep_p,
            &cw_p, &alog_p, &dtb_p, &nw_p, &cstate_p, &co_ptr, &sstate_p, &out_p,
            &cdim, &cwk, &nkh, &nvh, &hvd, &neps, &aneg, &sgate, &tv, &dmin, &gbn, &R_coop,
            &out_q8_p
        };
        const uint32_t need_blks = std::max(p.n_v_heads * (p.head_v_dim >> 4u),
                                            std::max((p.conv_dim + 127u) / 128u, p.n_v_heads));
        const uint32_t launch_grd = std::min(coop_cap, need_blks);
        const void* k_fn = (R_coop == 1u)
            ? reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<false>)
            : reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop<true>);
        if (si::gpu::si_launch_coop_pdl(has_pdl_, k_fn, dim3(launch_grd), dim3(128u), args, 0, stream_->handle()) == cudaSuccess) {
            if (out_q8_p) q8_preq_commit(out, out_elems);
            return true;
        }
        return false;
    }
    void* args[] = {
        &qkvz_p, &qkvz_s, &zsep_p, &ba_p, &ba_s, &asep_p,
        &cw_p, &alog_p, &dtb_p, &nw_p, &cstate_p, &co_ptr, &sstate_p, &out_p,
        &slen, &cdim, &cwk, &nkh, &nvh, &hvd, &neps, &aneg, &sgate, &tv, &dmin, &gbn
    };
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(si::gpu::k_gdn_mb_coop),
                                       dim3(gdn_mb_coop_grd_), dim3(128u), args, 0, stream_->handle()) == cudaSuccess;
}

bool CudaDevice::try_gdn_chunk16(const Buffer& qkvz, const Buffer* z_sep, const Buffer& ba,
                                 const Buffer* alpha_sep, const Buffer& conv_w, const Buffer* a_log,
                                 const Buffer* dt_bias, const Buffer* norm_w, Buffer& conv_state,
                                 Buffer& ssm_state, Buffer& out, float* co_ptr, uint8_t* c16_ws_base,
                                 uint32_t gdn_slice_len, uint32_t R, const GdnGpuParams& p, Status& out_st) {
    static const bool disable_gdn_c16 = env_flag_enabled("SI_DISABLE_GDN_C16");
    if (disable_gdn_c16 || !has_int8_mma_ || p.seq_len < 16u ||
        p.head_k_dim != 128u || !(p.head_v_dim == 128u || p.head_v_dim == 64u)) {
        return false;
    }
    uint8_t* c16_base = c16_ws_base;
    if (!c16_base) {
        const std::size_t max_ws_bytes = gdn_c16_ws_bytes(gdn_slice_len, R, p.n_v_heads, p.head_v_dim);
        if (ensure_dev_buf_opt(gdn_c16_ws_, max_ws_bytes)) {
            c16_base = static_cast<uint8_t*>(gdn_c16_ws_->native_handle());
        }
    }
    if (!c16_base) return false;

    const auto* qkvz_base = static_cast<const float*>(qkvz.native_handle());
    const auto* zsep_base = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
    const auto* ba_base   = static_cast<const float*>(ba.native_handle());
    const auto* asep_base = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
    auto*       out_base  = static_cast<float*>(out.native_handle());
    const std::size_t v_dim = static_cast<std::size_t>(p.n_v_heads) * p.head_v_dim;
    for (uint32_t off = 0u; off < p.seq_len; off += gdn_slice_len) {
        const uint32_t sn = std::min<uint32_t>(gdn_slice_len, p.seq_len - off);
        const float* qkvz_s = qkvz_base + static_cast<std::size_t>(off) * p.qkvz_stride;
        const float* zsep_s = zsep_base ? (zsep_base + static_cast<std::size_t>(off) * v_dim) : nullptr;
        const float* ba_s   = ba_base + static_cast<std::size_t>(off) * p.ba_stride;
        const float* asep_s = asep_base ? (asep_base + static_cast<std::size_t>(off) * p.n_v_heads) : nullptr;
        float*       out_s  = out_base + static_cast<std::size_t>(off) * v_dim;

        if (Status st = launch_gdn_conv1d(qkvz_s, conv_w, conv_state, co_ptr, sn, p); !st) {
            out_st = st;
            return true;
        }

        const uint32_t n_chunks = (sn * R + 15u) >> 4u;
        const std::size_t n_blk = static_cast<std::size_t>(p.n_v_heads) * n_chunks;
        const std::size_t sz_w   = n_blk * 2048u * sizeof(__half);
        const std::size_t sz_u0  = n_blk * 16u * p.head_v_dim * sizeof(__half);
        const std::size_t sz_qd  = n_blk * 2048u * sizeof(__half);
        const std::size_t sz_kd  = n_blk * 2048u * sizeof(__half);
        const std::size_t sz_mqk = n_blk * 256u * sizeof(__half);
        auto* d_w    = reinterpret_cast<__half*>(c16_base);
        auto* d_u0   = reinterpret_cast<__half*>(c16_base + sz_w);
        auto* d_qd   = reinterpret_cast<__half*>(c16_base + sz_w + sz_u0);
        auto* d_kd   = reinterpret_cast<__half*>(c16_base + sz_w + sz_u0 + sz_qd);
        auto* d_mqk  = reinterpret_cast<__half*>(c16_base + sz_w + sz_u0 + sz_qd + sz_kd);
        auto* d_gend = reinterpret_cast<float*>(c16_base + ((sz_w + sz_u0 + sz_qd + sz_kd + sz_mqk + 15u) & ~std::size_t{15u}));

        si::gpu::k_gdn_chunk16_prep<<<dim3(p.n_v_heads, n_chunks), 128u, 0, stream_->handle()>>>(
            co_ptr, ba_s, p.ba_stride, asep_s,
            a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
            dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
            d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
            sn, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
            p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, p.decay_min, 1u, R);
        if (Status st = check_launch(); !st) { out_st = st; return true; }
        if ((p.head_v_dim & 31u) == 0u) {
            si::gpu::k_gdn_chunk16_recurrence_v32<<<dim3(p.n_v_heads, p.head_v_dim >> 5u), 256u, 0, stream_->handle()>>>(
                d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                static_cast<float*>(ssm_state.native_handle()),
                out_s, sn, p.n_v_heads, p.head_v_dim, R);
        } else {
            si::gpu::k_gdn_chunk16_recurrence<<<dim3(p.n_v_heads, p.head_v_dim >> 4u), 128u, 0, stream_->handle()>>>(
                d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                static_cast<float*>(ssm_state.native_handle()),
                out_s, sn, p.n_v_heads, p.head_v_dim, R);
        }
        if (Status st = check_launch(); !st) { out_st = st; return true; }
        si::gpu::k_gdn_rmsnorm_gate<<<sn * p.n_v_heads, 128u, 0, stream_->handle()>>>(
            out_s, qkvz_s, p.qkvz_stride, zsep_s,
            norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
            sn, p.conv_dim, p.n_v_heads, p.head_v_dim,
            p.norm_eps, p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u);
        if (Status st = check_launch(); !st) { out_st = st; return true; }
    }
    out_st = Status::ok();
    return true;
}

Status CudaDevice::op_gdn_step(Stream&,
                   const Buffer& qkvz, const Buffer* z_sep,
                   const Buffer& ba, const Buffer* alpha_sep,
                   const Buffer& conv_w, const Buffer* a_log,
                   const Buffer* dt_bias, const Buffer* norm_w,
                   Buffer& conv_state, Buffer& ssm_state,
                   Buffer& out, const GdnGpuParams& p,
                   Buffer* snap_conv, Buffer* snap_ssm) {
    q8_preq_invalidate(out);
    if (p.seq_len == 0 || p.n_v_heads == 0 || p.conv_dim == 0) return Status::ok();
    if (p.head_k_dim > 256u || p.head_v_dim > 256u) {
        return Status::unimplemented("cuda op_gdn_step head_dim > 256");
    }
    cudaSetDevice(dev_id_);
    if (snap_conv) {
        cudaMemcpyAsync(snap_conv->native_handle(), conv_state.native_handle(),
                        conv_state.size_bytes(), cudaMemcpyDeviceToDevice, stream_->handle());
    }
    if (snap_ssm) {
        cudaMemcpyAsync(snap_ssm->native_handle(), ssm_state.native_handle(),
                        ssm_state.size_bytes(), cudaMemcpyDeviceToDevice, stream_->handle());
    }
    ScopedEv ev_guard(*this, 6, p.seq_len == prof_m_);
    const uint32_t R = std::max<uint32_t>(1u, p.householder_count);
    const bool want_c16_pre = (p.seq_len >= 16u && p.head_k_dim == 128u &&
                               (p.head_v_dim == 128u || p.head_v_dim == 64u) &&
                               has_int8_mma_);
    const uint32_t gdn_slice_len = (want_c16_pre && p.seq_len > 512u) ? 512u : p.seq_len;
    const std::size_t co_bytes = static_cast<std::size_t>(gdn_slice_len) * p.conv_dim * sizeof(float);
    const std::size_t co_aligned = (co_bytes + 255u) & ~std::size_t{255u};
    float* co_ptr = nullptr;
    uint8_t* c16_ws_base = nullptr;
    const std::size_t c16_ws_bytes = want_c16_pre ? gdn_c16_ws_bytes(gdn_slice_len, R, p.n_v_heads, p.head_v_dim) : 0u;
    if (p.seq_len > 12u && !capturing_graph_) {
        const std::size_t need = co_aligned + c16_ws_bytes;
        if (Status st = ensure_dev_buf(phase_arena_, need, 0u, nullptr, true); !st) return st;
        auto* ab = static_cast<uint8_t*>(phase_arena_->native_handle());
        co_ptr = reinterpret_cast<float*>(ab);
        c16_ws_base = ab + co_aligned;
    } else {
        const std::size_t alloc_co = (p.seq_len <= 12u)
            ? std::max<std::size_t>(co_bytes, static_cast<std::size_t>(12u) * p.conv_dim * sizeof(float))
            : co_bytes;
        if (Status st = ensure_dev_buf(gdn_conv_out_, co_bytes, alloc_co); !st) return st;
        co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
    }

    if (try_gdn_coop(qkvz, z_sep, ba, alpha_sep, conv_w, a_log, dt_bias, norm_w,
                     conv_state, ssm_state, out, co_ptr, p)) {
        return Status::ok();
    }
    Status c16_st = Status::ok();
    if (try_gdn_chunk16(qkvz, z_sep, ba, alpha_sep, conv_w, a_log, dt_bias, norm_w,
                        conv_state, ssm_state, out, co_ptr, c16_ws_base, gdn_slice_len, R, p, c16_st)) {
        return c16_st;
    }

    // Non-c16 fallback requires full-length co_ptr!
    if (gdn_slice_len < p.seq_len) {
        const std::size_t full_co = static_cast<std::size_t>(p.seq_len) * p.conv_dim * sizeof(float);
        if (Status st = ensure_dev_buf(gdn_conv_out_, full_co); !st) return st;
        co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
    }
    if (Status st = launch_gdn_conv1d(static_cast<const float*>(qkvz.native_handle()),
                                      conv_w, conv_state, co_ptr, p.seq_len, p); !st) {
        return st;
    }

    {
        dim3 norm_grd(p.seq_len, (1u + R) * p.n_k_heads);
        si::gpu::k_gdn_l2norm_qk<<<norm_grd, 64u, 0, stream_->handle()>>>(
            co_ptr, p.seq_len, p.conv_dim, p.n_k_heads, p.head_k_dim, R);
        if (Status st = check_launch(); !st) return st;
    }

    if (p.seq_len >= 8u && p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u)) {
        dim3 vt_grd(p.n_v_heads, p.head_v_dim >> 3u);
        si::gpu::k_gdn_recurrence_prefill_vtile<<<vt_grd, 128u, 0, stream_->handle()>>>(
            co_ptr,
            static_cast<const float*>(ba.native_handle()), p.ba_stride,
            alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
            a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
            dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
            static_cast<float*>(ssm_state.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
            p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, R, p.decay_min);
        if (Status st = check_launch(); !st) return st;

        si::gpu::k_gdn_rmsnorm_gate<<<p.seq_len * p.n_v_heads, 128u, 0, stream_->handle()>>>(
            static_cast<float*>(out.native_handle()),
            static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
            z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
            norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
            p.seq_len, p.conv_dim, p.n_v_heads, p.head_v_dim,
            p.norm_eps, p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u);
        return check_launch();
    }

    si::gpu::k_gdn_recurrence<<<p.n_v_heads, 256u, 0, stream_->handle()>>>(
        co_ptr,
        static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
        z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
        static_cast<const float*>(ba.native_handle()), p.ba_stride,
        alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
        a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
        dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
        norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
        static_cast<float*>(ssm_state.native_handle()),
        static_cast<float*>(out.native_handle()),
        p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_k_dim, p.head_v_dim,
        p.norm_eps, p.a_is_neg_exp ? 1u : 0u, p.sigmoid_gate ? 1u : 0u, p.tiled_v_heads ? 1u : 0u,
        R, p.decay_min, p.gate_before_norm ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::op_ple_gate_conv_add(Stream&,
                            const Buffer& k_proj, const Buffer& v_proj,
                            const Buffer& w_norm_key, const Buffer& w_norm_query,
                            const Buffer& w_norm_conv, const Buffer& w_conv1d,
                            Buffer& conv_hist, Buffer& h_stream,
                            const PleGpuParams& p) {
    q8_preq_invalidate(h_stream);
    if (p.seq_len == 0 || p.hidden_dim == 0 || p.hc_count == 0) return Status::ok();
    const uint32_t hlen = (p.conv_width > 1u) ? (p.conv_width - 1u) * p.dilation : 0u;
    if (hlen > 32u) return Status::unimplemented("cuda op_ple_gate_conv_add hist_len > 32");
    cudaSetDevice(dev_id_);
    const uint32_t hn = p.hc_count * p.hidden_dim;
    const std::size_t buf_bytes = (static_cast<std::size_t>(p.seq_len) * hn * sizeof(float) + 255u) & ~std::size_t{255u};
    float* gv_ptr = nullptr;
    float* gvn_ptr = nullptr;
    if (p.seq_len > 12u && !capturing_graph_) {
        if (Status st = ensure_dev_buf(phase_arena_, 2u * buf_bytes, 0u, nullptr, true); !st) return st;
        auto* ab = static_cast<uint8_t*>(phase_arena_->native_handle());
        gv_ptr  = reinterpret_cast<float*>(ab);
        gvn_ptr = reinterpret_cast<float*>(ab + buf_bytes);
    } else {
        const std::size_t alloc_ple_b = (p.seq_len <= 12u)
            ? std::max<std::size_t>(buf_bytes, static_cast<std::size_t>(12u) * p.hc_count * p.hidden_dim * sizeof(float))
            : buf_bytes;
        if (Status st = ensure_dev_buf(ple_gv_, buf_bytes, alloc_ple_b); !st) return st;
        if (Status st = ensure_dev_buf(ple_gvn_, buf_bytes, alloc_ple_b); !st) return st;
        gv_ptr  = static_cast<float*>(ple_gv_->native_handle());
        gvn_ptr = static_cast<float*>(ple_gvn_->native_handle());
    }
    dim3 g1(p.seq_len, p.hc_count);
    si::gpu::k_ple_gate<<<g1, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(k_proj.native_handle()),
        static_cast<const float*>(v_proj.native_handle()),
        static_cast<const float*>(h_stream.native_handle()),
        static_cast<const float*>(w_norm_key.native_handle()),
        static_cast<const float*>(w_norm_query.native_handle()),
        static_cast<const float*>(w_norm_conv.native_handle()),
        gv_ptr, gvn_ptr, p.seq_len, p.hidden_dim, p.hc_count, p.rms_eps, p.add_one ? 1u : 0u);
    Status st = check_launch();
    if (!st) return st;
    si::gpu::k_ple_conv_add<<<(hn + 255u) / 256u, 256u, 0, stream_->handle()>>>(
        gv_ptr, gvn_ptr,
        static_cast<const float*>(w_conv1d.native_handle()),
        static_cast<float*>(conv_hist.native_handle()),
        static_cast<float*>(h_stream.native_handle()),
        p.seq_len, hn, p.conv_width, p.dilation);
    return check_launch();
}

Status CudaDevice::op_moe_router_topk(Stream&, const Buffer& x, const Buffer& router_w,
                          Buffer& top_ids, Buffer& top_w,
                          uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
                          DType router_dtype, float router_scale,
                          bool norm_topk, const Buffer* post_scale,
                          uint32_t ep_start, uint32_t ep_count) {
    q8_preq_invalidate(top_ids); q8_preq_invalidate(top_w);
    if (M == 0u || M > 8u || E == 0u || E > 256u || top_k == 0u || top_k > 32u ||
        (H & 31u) != 0u ||
        (router_dtype != DType::BF16 && router_dtype != DType::Q8_0 && router_dtype != DType::F32)) {
        return Status::unimplemented("cuda op_moe_router_topk unsupported shape/dtype");
    }
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 3, M == prof_m_);
    const std::size_t log_b = std::max<std::size_t>(static_cast<std::size_t>(M) * E * sizeof(float),
                                                    static_cast<std::size_t>(8u) * 256u * sizeof(float));
    const std::size_t done_b = static_cast<std::size_t>(8u) * sizeof(uint32_t);
    if (Status st = ensure_dev_buf(moe_rtr_logits_, log_b, 0u,
            "cuda op_moe_router_topk logits missing in graph"); !st) return st;
    if (!moe_rtr_done_ || moe_rtr_done_->size_bytes() < done_b) {
        if (capturing_graph_) return Status::unimplemented("cuda op_moe_router_topk done missing in graph");
        auto b = allocate(done_b, MemDomain::DeviceLocal);
        if (!b) return b.status();
        moe_rtr_done_ = std::move(*b);
        cudaMemsetAsync(moe_rtr_done_->native_handle(), 0, done_b, stream_->handle());
    }
    const RadGgmlQ8_1* x_q8_ptr = nullptr;
    if (router_dtype == DType::Q8_0) {
        if (q8_preq_match(x, M * H)) {
            x_q8_ptr = static_cast<const RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
        } else {
            const uint32_t slabs = M * (H >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            if (Status st = ensure_dev_buf(q8_act_, q8_b,
                    static_cast<std::size_t>(12u) * (H >> 5u) * sizeof(RadGgmlQ8_1),
                    "cuda op_moe_router_topk q8 missing in graph"); !st) return st;
            auto* qm = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            launch_quantize_q8_1(static_cast<const float*>(x.native_handle()), qm, slabs);
            x_q8_ptr = qm;
        }
    }
    const std::size_t rb = dtype_nbytes(router_dtype, H);
    const dim3 grd(E, M);
    const float* ps_ptr = post_scale ? static_cast<const float*>(post_scale->native_handle()) : nullptr;
    auto launch_rtr = [&]<int DT>() {
        const bool rtr_pdl = has_pdl_ && (M == 1u);
        if (E <= 128u) {
            si::gpu::si_launch_pdl(rtr_pdl, grd, dim3(256u), stream_->handle(),
                si::gpu::k_moe_router_topk_softmax<DT, 128u, 1u>,
                DT == 1 ? nullptr : static_cast<const float*>(x.native_handle()), x_q8_ptr,
                static_cast<const uint8_t*>(router_w.native_handle()),
                static_cast<float*>(moe_rtr_logits_->native_handle()),
                static_cast<uint32_t*>(moe_rtr_done_->native_handle()),
                static_cast<int32_t*>(top_ids.native_handle()),
                static_cast<float*>(top_w.native_handle()),
                ps_ptr, M, H, E, top_k, rb, router_scale, norm_topk ? 1u : 0u, ep_start, ep_count, 1.0f);
        } else {
            si::gpu::si_launch_pdl(rtr_pdl, grd, dim3(256u), stream_->handle(),
                si::gpu::k_moe_router_topk_softmax<DT, 256u, 1u>,
                DT == 1 ? nullptr : static_cast<const float*>(x.native_handle()), x_q8_ptr,
                static_cast<const uint8_t*>(router_w.native_handle()),
                static_cast<float*>(moe_rtr_logits_->native_handle()),
                static_cast<uint32_t*>(moe_rtr_done_->native_handle()),
                static_cast<int32_t*>(top_ids.native_handle()),
                static_cast<float*>(top_w.native_handle()),
                ps_ptr, M, H, E, top_k, rb, router_scale, norm_topk ? 1u : 0u, ep_start, ep_count, 1.0f);
        }
    };
    if (router_dtype == DType::BF16)      launch_rtr.template operator()<0>();
    else if (router_dtype == DType::Q8_0) launch_rtr.template operator()<1>();
    else                                  launch_rtr.template operator()<2>();
    return check_launch();
}

void CudaDevice::zero_out_if_needed(Buffer& out, uint32_t M, uint32_t H, bool accumulate_out) {
    if (!accumulate_out) {
        cudaMemsetAsync(out.native_handle(), 0,
                        static_cast<std::size_t>(M) * H * sizeof(float),
                        stream_->handle());
    }
}

Status CudaDevice::run_moe_grouped(const Buffer& x, const Buffer& gate_exps, const Buffer& up_exps,
                                   const Buffer& down_exps, Buffer& out, const MoeFusedParams& p,
                                   const int32_t* top_ids, const float* top_w, float* act_ptr,
                                   RadGgmlQ8_1* x_q8_ptr, bool nvfp4_grouped, std::size_t act_bytes) {
    const uint32_t eff_E = (p.ep_count > 0u) ? p.ep_count : p.num_experts;
    const uint32_t n_pairs = p.M * p.top_k;
    const std::size_t off_bytes = std::max<std::size_t>(
        static_cast<std::size_t>(eff_E + 1u) * sizeof(uint32_t), 512u * sizeof(uint32_t));
    const std::size_t sp_bytes  = static_cast<std::size_t>(n_pairs) * sizeof(int32_t);
    const std::size_t alloc_sp  = (p.M <= 12u)
        ? std::max<std::size_t>(sp_bytes, static_cast<std::size_t>(12u) * p.top_k * sizeof(int32_t))
        : sp_bytes;
    if (Status st = ensure_dev_buf(moe_exp_off_, off_bytes); !st) return st;
    if (Status st = ensure_dev_buf(moe_sorted_pair_, sp_bytes, alloc_sp); !st) return st;
    auto* exp_off_ptr = static_cast<uint32_t*>(moe_exp_off_->native_handle());
    auto* sp_ptr      = static_cast<int32_t*>(moe_sorted_pair_->native_handle());

    if (eff_E > 512u) {
        si::gpu::k_moe_group_by_expert_large<<<1u, 256u, 0, stream_->handle()>>>(
            top_ids, exp_off_ptr, sp_ptr, n_pairs, eff_E);
    } else {
        si::gpu::k_moe_group_by_expert<<<1u, 256u, 0, stream_->handle()>>>(
            top_ids, exp_off_ptr, sp_ptr, n_pairs, eff_E);
    }
    if (Status st = check_launch(); !st) return st;

    if (nvfp4_grouped) {
        const std::size_t gu_rb = dtype_nbytes(DType::NVFP4, p.H);
        const std::size_t gu_eb = static_cast<std::size_t>(p.FF) * gu_rb;
        const std::size_t dn_rb = dtype_nbytes(DType::NVFP4, p.FF);
        const std::size_t dn_eb = static_cast<std::size_t>(p.H) * dn_rb;
        const uint64_t eff_e = p.preselected_topk ? std::min<uint64_t>(eff_E, 128u) : static_cast<uint64_t>(eff_E);
        if (has_fp4_mma_ && !nvfp4_moe_disabled() && p.M >= 16u &&
            ((p.H & 63u) == 0u) && ((p.FF & 63u) == 0u) &&
            static_cast<uint64_t>(p.M) * p.top_k >= eff_e * 3u) {
            // Native Blackwell OMMA.SF.16864 Triple-FP4 (W4A12_FP4) Grouped MoE for pure DType::NVFP4 (ZERO FP16 unpack!)
            const std::size_t x_fp4_words = static_cast<std::size_t>(p.M) * (p.H >> 3u);
            const std::size_t x_sf_words  = static_cast<std::size_t>(p.M) * (p.H >> 6u);
            const uint32_t a_rows = p.M * p.top_k;
            const std::size_t a_fp4_words = static_cast<std::size_t>(a_rows) * (p.FF >> 3u);
            const std::size_t a_sf_words  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u);
            if (ensure_dev_buf_opt(nvfp4_a_, 3u * x_fp4_words * sizeof(uint32_t)) &&
                ensure_dev_buf_opt(nvfp4_a_sf_, 3u * x_sf_words * sizeof(uint32_t)) &&
                ensure_dev_buf_opt(nvfp4_b_, 3u * a_fp4_words * sizeof(uint32_t)) &&
                ensure_dev_buf_opt(nvfp4_b_sf_, 3u * a_sf_words * sizeof(uint32_t))) {
                nvfp4_a_invalidate();
                auto* x_fp4_0 = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                auto* x_fp4_1 = x_fp4_0 + x_fp4_words;
                auto* x_fp4_2 = x_fp4_1 + x_fp4_words;
                auto* x_sf_0  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                auto* x_sf_1  = x_sf_0 + x_sf_words;
                auto* x_sf_2  = x_sf_1 + x_sf_words;
                auto* a_fp4_0 = static_cast<uint32_t*>(nvfp4_b_->native_handle());
                auto* a_fp4_1 = a_fp4_0 + a_fp4_words;
                auto* a_fp4_2 = a_fp4_1 + a_fp4_words;
                auto* a_sf_0  = static_cast<uint32_t*>(nvfp4_b_sf_->native_handle());
                auto* a_sf_1  = a_sf_0 + a_sf_words;
                auto* a_sf_2  = a_sf_1 + a_sf_words;
                const uint32_t x_blks = p.M * (p.H >> 4u);
                si::gpu::k_f32_to_nvfp4_triple_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()),
                    x_fp4_0, x_sf_0, x_fp4_1, x_sf_1, x_fp4_2, x_sf_2, p.M, p.H);
                if (Status st = check_launch(); !st) return st;
                dim3 grd_gu((p.FF + 31u) / 32u, eff_E, 1u);
                si::gpu::k_moe_grouped_nvfp4_block_mma_gate_up<<<grd_gu, 256u, 0, stream_->handle()>>>(
                    x_fp4_0, x_sf_0, x_fp4_1, x_sf_1, x_fp4_2, x_sf_2, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    a_fp4_0, a_sf_0, a_fp4_1, a_sf_1, a_fp4_2, a_sf_2,
                    p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u);
                if (Status st = check_launch(); !st) return st;
                zero_out_if_needed(out, p.M, p.H, p.accumulate_out);
                dim3 grd_dn((p.H + 63u) / 64u, eff_E, 1u);
                si::gpu::k_moe_grouped_nvfp4_block_mma_down<<<grd_dn, 256u, 0, stream_->handle()>>>(
                    a_fp4_0, a_sf_0, a_fp4_1, a_sf_1, a_fp4_2, a_sf_2, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.H, p.FF, p.top_k, dn_rb, dn_eb);
                return check_launch();
            }
        }
        if (has_tensor_cores_ && has_int8_mma_ && p.M >= 16u &&
            static_cast<uint64_t>(p.M) * p.top_k >= eff_e * 3u) {
            dim3 grd_gu((p.FF + 63u) / 64u, eff_E, 1u);
            si::gpu::k_moe_grouped_nvfp4_f16_tc_gate_up<<<grd_gu, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
                static_cast<const uint8_t*>(gate_exps.native_handle()),
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_ptr, p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u);
            if (Status st = check_launch(); !st) return st;
            zero_out_if_needed(out, p.M, p.H, p.accumulate_out);
            dim3 grd_dn((p.H + 63u) / 64u, eff_E, 1u);
            si::gpu::k_moe_grouped_nvfp4_f16_tc_down<<<grd_dn, 256u, 0, stream_->handle()>>>(
                act_ptr, exp_off_ptr, sp_ptr, top_w,
                static_cast<const uint8_t*>(down_exps.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.H, p.FF, p.top_k, dn_rb, dn_eb);
            return check_launch();
        }
        dim3 grd_gu((p.FF + 3u) / 4u, eff_E, 1u);
        si::gpu::k_moe_grouped_gate_up_act_nvfp4<<<grd_gu, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
            static_cast<const uint8_t*>(gate_exps.native_handle()),
            static_cast<const uint8_t*>(up_exps.native_handle()),
            act_ptr, p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u);
        if (Status st = check_launch(); !st) return st;
        zero_out_if_needed(out, p.M, p.H, p.accumulate_out);
        dim3 grd_dn((p.H + 3u) / 4u, eff_E, 1u);
        si::gpu::k_moe_grouped_down_scatter_nvfp4<<<grd_dn, 128u, 0, stream_->handle()>>>(
            act_ptr, exp_off_ptr, sp_ptr, top_w,
            static_cast<const uint8_t*>(down_exps.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.H, p.FF, p.top_k, dn_rb, dn_eb);
        return check_launch();
    }

    const bool use_fp4_moe = has_fp4_mma_ && !nvfp4_moe_disabled() && (p.M >= 32u) &&
                             ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u) &&
                             (p.non_gated || nvfp4_allow_lossy_ggml_moe());

    bool fused_act_fp4 = false;
    uint32_t* fused_a_fp4_ptr = nullptr;
    uint32_t* fused_a_sf_ptr  = nullptr;
    if (p.non_gated) {
        const std::size_t rb = dtype_nbytes(DType::MXFP4, p.H);
        const std::size_t eb = static_cast<std::size_t>(p.FF) * rb;
        if (use_fp4_moe && (p.FF & 127u) == 0u) {
            const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
            const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
            if (Status st = ensure_dev_buf(nvfp4_a_, x_fp4_b); !st) return st;
            if (Status st = ensure_dev_buf(nvfp4_a_sf_, x_sf_b); !st) return st;
            nvfp4_a_invalidate();
            auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
            auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
            const uint32_t x_blks = p.M * (p.H >> 5u);
            si::gpu::k_f32_to_mxfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
            dim3 grd((p.FF + 63u) / 64u, eff_E, 1u);
            const uint32_t a_rows = p.M * p.top_k;
            const std::size_t a_fp4_b = (static_cast<std::size_t>(a_rows) * (p.FF >> 1u) + 255u) & ~std::size_t{255u};
            const std::size_t a_sf_b  = (static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t) + 255u) & ~std::size_t{255u};
            if (Status st = ensure_dev_buf(phase_arena_, a_fp4_b + a_sf_b, 0u, nullptr, true); !st) return st;
            auto* arena_b   = static_cast<uint8_t*>(phase_arena_->native_handle());
            auto* a_fp4_ptr = reinterpret_cast<uint32_t*>(arena_b);
            auto* a_sf_ptr  = reinterpret_cast<uint32_t*>(arena_b + a_fp4_b);
            si::gpu::k_moe_grouped_mxfp4_mma_up_relu_sqr<<<grd, 256u, 0, stream_->handle()>>>(
                x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                static_cast<const uint8_t*>(up_exps.native_handle()),
                nullptr, a_fp4_ptr, a_sf_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
            if (Status st = check_launch(); !st) return st;
            zero_out_if_needed(out, p.M, p.H, p.accumulate_out);
            const std::size_t drb = dtype_nbytes(DType::MXFP4, p.FF);
            const std::size_t deb = static_cast<std::size_t>(p.H) * drb;
            dim3 dgrd((p.H + 63u) / 64u, eff_E, 1u);
            si::gpu::k_moe_grouped_mxfp4_mma_down<<<dgrd, 256u, 0, stream_->handle()>>>(
                a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                static_cast<const uint8_t*>(down_exps.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.H, p.FF, p.top_k, drb, deb);
            return check_launch();
        }
        dim3 grd((p.FF + 3u) / 4u, eff_E, 1u);
        si::gpu::k_moe_grouped_up_relu_sqr_mxfp4<<<grd, 128u, 0, stream_->handle()>>>(
            x_q8_ptr, exp_off_ptr, sp_ptr,
            static_cast<const uint8_t*>(up_exps.native_handle()),
            act_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
    } else {
        bool did_gu = false;
        if (use_fp4_moe) {
            const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
            const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
            if (Status st = ensure_dev_buf(nvfp4_a_, x_fp4_b); !st) return st;
            if (Status st = ensure_dev_buf(nvfp4_a_sf_, x_sf_b); !st) return st;
            nvfp4_a_invalidate();
            auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
            auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
            const uint32_t x_blks = p.M * (p.H >> 4u);
            si::gpu::k_f32_to_nvfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
            if (p.FF <= 512u && p.down_dtype != DType::MXFP4 && (p.FF & 63u) == 0u) {
                const uint32_t a_rows = p.M * p.top_k;
                const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
                const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
                if (ensure_dev_buf_opt(nvfp4_b_, a_fp4_b) && ensure_dev_buf_opt(nvfp4_b_sf_, a_sf_b)) {
                    fused_a_fp4_ptr = static_cast<uint32_t*>(nvfp4_b_->native_handle());
                    fused_a_sf_ptr  = static_cast<uint32_t*>(nvfp4_b_sf_->native_handle());
                }
            }
            did_gu = si::gpu::launch_moe_grouped_nvfp4_mma_gate_up(
                p.gate_dtype, p.up_dtype, stream_->handle(),
                x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                static_cast<const uint8_t*>(gate_exps.native_handle()),
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu,
                fused_a_fp4_ptr, fused_a_sf_ptr);
            if (did_gu && fused_a_fp4_ptr && fused_a_sf_ptr) fused_act_fp4 = true;
        }
        if (!did_gu && has_int8_mma_ && p.M >= 32u) {
            did_gu = si::gpu::launch_moe_grouped_int8_mma_gate_up(
                p.gate_dtype, p.up_dtype, stream_->handle(),
                x_q8_ptr, exp_off_ptr, sp_ptr,
                static_cast<const uint8_t*>(gate_exps.native_handle()),
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu);
        }
        if (!did_gu && p.gate_dtype == p.up_dtype) {
            did_gu = si::gpu::launch_moe_grouped_gate_up_act(
                p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                static_cast<const uint8_t*>(gate_exps.native_handle()),
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu);
        }
        if (!did_gu && p.H == 2048u && p.gate_dtype == DType::IQ3_XXS && p.up_dtype == DType::IQ4_XS) {
            const std::size_t g_rb = dtype_nbytes(DType::IQ3_XXS, 2048u);
            const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
            const std::size_t u_rb = dtype_nbytes(DType::IQ4_XS, 2048u);
            const std::size_t u_eb = static_cast<std::size_t>(p.FF) * u_rb;
            dim3 grd((p.FF + 7u) / 8u, eff_E, 1u);
            si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS>
                <<<grd, 256u, 0, stream_->handle()>>>(
                    x_q8_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u);
            did_gu = true;
        }
        if (!did_gu) {
            if (Status st = ensure_dev_buf(moe_gate_tmp_, act_bytes); !st) return st;
            auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
            if (!si::gpu::launch_moe_grouped_single_proj(
                    p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    g_ptr, nullptr, eff_E, p.H, p.FF, p.top_k, false, false)) {
                return Status::unimplemented("cuda grouped MoE unsupported gate dtype");
            }
            if (Status st = check_launch(); !st) return st;
            if (!si::gpu::launch_moe_grouped_single_proj(
                    p.up_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, g_ptr, eff_E, p.H, p.FF, p.top_k, true, p.gelu)) {
                return Status::unimplemented("cuda grouped MoE unsupported up dtype");
            }
        }
    }
    if (Status st = check_launch(); !st) return st;

    if (use_fp4_moe && p.FF <= 512u && p.down_dtype != DType::MXFP4) {
        uint32_t* a_fp4_ptr = nullptr;
        uint32_t* a_sf_ptr  = nullptr;
        if (!p.non_gated && fused_act_fp4 && fused_a_fp4_ptr && fused_a_sf_ptr) {
            a_fp4_ptr = fused_a_fp4_ptr;
            a_sf_ptr  = fused_a_sf_ptr;
        } else {
            const uint32_t a_rows = p.M * p.top_k;
            const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
            const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
            if (Status st = ensure_dev_buf(nvfp4_a_, a_fp4_b); !st) return st;
            if (Status st = ensure_dev_buf(nvfp4_a_sf_, a_sf_b); !st) return st;
            nvfp4_a_invalidate();
            a_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
            a_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
            const uint32_t a_blks = a_rows * (p.FF >> 4u);
            si::gpu::k_f32_to_nvfp4_rowmajor<<<(a_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                act_ptr, a_fp4_ptr, a_sf_ptr, a_rows, p.FF);
        }
        zero_out_if_needed(out, p.M, p.H, p.accumulate_out);
        if (si::gpu::launch_moe_grouped_nvfp4_mma_down(
                p.down_dtype, stream_->handle(), a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                static_cast<const uint8_t*>(down_exps.native_handle()),
                static_cast<float*>(out.native_handle()),
                eff_E, p.H, p.FF, p.top_k)) {
            return check_launch();
        }
    }

    const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
    const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
    if (Status st = ensure_dev_buf(moe_q8_act_, q8_b); !st) return st;
    auto* act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
    launch_quantize_q8_1(act_ptr, act_q8_ptr, slabs);
    if (Status st = check_launch(); !st) return st;

    zero_out_if_needed(out, p.M, p.H, p.accumulate_out);
    const bool did_imma_dn = (has_int8_mma_ && p.M >= 32u) &&
        si::gpu::launch_moe_grouped_int8_mma_down(
            p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
            static_cast<const uint8_t*>(down_exps.native_handle()),
            static_cast<float*>(out.native_handle()),
            eff_E, p.H, p.FF, p.top_k);
    if (!did_imma_dn && !si::gpu::launch_moe_grouped_down_scatter(
            p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
            static_cast<const uint8_t*>(down_exps.native_handle()),
            static_cast<float*>(out.native_handle()),
            eff_E, p.H, p.FF, p.top_k)) {
        return Status::unimplemented("cuda grouped MoE unsupported down dtype");
    }
    return check_launch();
}

Status CudaDevice::run_moe_ungrouped(const Buffer& x, const Buffer& gate_exps, const Buffer& up_exps,
                                     const Buffer& down_exps, Buffer& out, const MoeFusedParams& p,
                                     const Buffer* shexp_gate, const Buffer* shexp_up,
                                     const Buffer* shexp_down, const Buffer* shexp_gate_inp,
                                     const int32_t* top_ids, const float* top_w, float* act_ptr,
                                     RadGgmlQ8_1* x_q8_ptr, int d_rad, bool want_shexp,
                                     uint32_t small_dedup_min_m, std::size_t act_bytes,
                                     bool& shexp_handled) {
    shexp_handled = false;
    RadGgmlQ8_1* act_q8_ptr = nullptr;
    if (moe_uses_q8_1(p.down_dtype, d_rad) && (p.FF & 31u) == 0u) {
        const uint32_t extra_sh = (p.M == 1u && want_shexp && p.shexp_ff == p.FF) ? 1u : 0u;
        const uint32_t slabs = (p.M * p.top_k + extra_sh) * (p.FF >> 5u);
        const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = (p.M <= 12u)
            ? std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u * p.top_k + 1u) * (p.FF >> 5u) * sizeof(RadGgmlQ8_1))
            : q8_b;
        if (ensure_dev_buf_opt(moe_q8_act_, q8_b, q8_alloc)) {
            act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
        }
    }

    // High-occupancy 1-row/warp M==1 fused MoE (+ optional Q8_0 shared expert) with Hopper/Blackwell PDL:
    //   Launch 1: Routed Gate+Up+Act (+ ShExp Gate+Up+Act + ShScale) -> ActF32 (L2-resident)
    //   Launch 2: k_quantize_q8_1 (ActF32 -> ActQ8 in L2)
    //   Launch 3: Routed Down+Reduce (+ ShExp Down+Scale+Add)
    if (p.M == 1u && !p.non_gated && x_q8_ptr && act_q8_ptr &&
        (p.H & 31u) == 0u && (p.FF & 31u) == 0u &&
        si::gpu::moe_supports_q8_down_m1(p.down_dtype)) {
        const bool fuse_sh = want_shexp && (p.shexp_ff == p.FF);
        float* sc_ptr = nullptr;
        if (fuse_sh && ensure_dev_buf_opt(shexp_scale_, 64u)) {
            sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
        }
        const bool use_sh = fuse_sh && (sc_ptr != nullptr);
        const uint32_t total_exps = p.top_k + (use_sh ? 1u : 0u);
        const std::size_t f32_act_b = static_cast<std::size_t>(total_exps) * p.FF * sizeof(float);
        float* m1_act_ptr = ensure_dev_buf_opt(moe_act_, f32_act_b,
                static_cast<std::size_t>(12u * p.top_k + 1u) * p.FF * sizeof(float))
            ? static_cast<float*>(moe_act_->native_handle()) : nullptr;
        if (m1_act_ptr && (!want_shexp || use_sh) &&
            si::gpu::launch_moe_gate_up_f32_shexp_m1(
                p.gate_dtype, p.up_dtype, stream_->handle(),
                static_cast<const float*>(x.native_handle()), x_q8_ptr, top_ids,
                static_cast<const uint8_t*>(gate_exps.native_handle()),
                static_cast<const uint8_t*>(up_exps.native_handle()),
                use_sh ? static_cast<const uint8_t*>(shexp_gate->native_handle()) : nullptr,
                use_sh ? static_cast<const uint8_t*>(shexp_up->native_handle()) : nullptr,
                (use_sh && shexp_gate_inp) ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                m1_act_ptr, sc_ptr, p.H, p.FF, p.top_k, p.gelu, has_pdl_)) {
            const uint32_t q_slabs = total_exps * (p.FF >> 5u);
            launch_quantize_q8_1(m1_act_ptr, act_q8_ptr, q_slabs, true);
            if (Status st = check_launch(); !st) return st;
            if (si::gpu::launch_moe_down_reduce_shexp_m1(
                    p.down_dtype, stream_->handle(),
                    act_q8_ptr, top_ids, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    use_sh ? static_cast<const uint8_t*>(shexp_down->native_handle()) : nullptr,
                    sc_ptr, static_cast<float*>(out.native_handle()),
                    p.H, p.FF, p.top_k, p.accumulate_out, has_pdl_)) {
                shexp_handled = true;
                return check_launch();
            }
        }
    }

    // Small-batch (2 <= M <= 6) deduplicated-expert path ON by default (opt-out via SI_DISABLE_SMALL_DEDUP_MOE=1).
    if (small_dedup_moe_enabled() && !p.non_gated && p.M >= small_dedup_min_m && p.M <= 6u &&
        (p.M * p.top_k) <= 96u && x_q8_ptr != nullptr && act_q8_ptr != nullptr &&
        (p.H & 31u) == 0u && (p.FF & 31u) == 0u) {
        const uint32_t np = p.M * p.top_k;
        const std::size_t sm_bytes = 512u * sizeof(uint32_t); // UniqEid[96]+UniqOff[97]+UniqPairs[96]+UniqCnt[1]
        if (ensure_dev_buf_opt(moe_exp_off_, sm_bytes)) {
            auto* base = static_cast<uint32_t*>(moe_exp_off_->native_handle());
            int32_t*  u_eid   = reinterpret_cast<int32_t*>(base);
            uint32_t* u_off   = base + 128u;
            int32_t*  u_pairs = reinterpret_cast<int32_t*>(base + 256u);
            uint32_t* u_cnt   = base + 384u;
            si::gpu::k_moe_small_group_uniq<<<1u, 32u, 0, stream_->handle()>>>(
                top_ids, u_eid, u_off, u_pairs, u_cnt, np);
            if (si::gpu::launch_moe_small_gate_up_mixed(
                    p.gate_dtype, p.up_dtype, stream_->handle(),
                    x_q8_ptr, u_eid, u_off, u_pairs, u_cnt,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
                if (Status st = check_launch(); !st) return st;
                const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
                launch_quantize_q8_1(act_ptr, act_q8_ptr, slabs);
                zero_out_if_needed(out, p.M, p.H, p.accumulate_out);
                if (si::gpu::launch_moe_small_down(
                        p.down_dtype, stream_->handle(), act_q8_ptr,
                        u_eid, u_off, u_pairs, u_cnt, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.M, p.H, p.FF, p.top_k)) {
                    return check_launch();
                }
            }
        }
    }

    bool did_fused_mxfp4_up_q8 = false;
    if (p.non_gated) {
        if (p.up_dtype == DType::MXFP4 && act_q8_ptr &&
            si::gpu::launch_moe_up_relu_sqr_q8_mxfp4(
                stream_->handle(), x_q8_ptr, top_ids,
                static_cast<const uint8_t*>(up_exps.native_handle()),
                act_q8_ptr, p.M, p.H, p.FF, p.top_k, p.relu_clamp)) {
            did_fused_mxfp4_up_q8 = true;
        } else if (!si::gpu::launch_moe_up_relu_sqr(p.up_dtype, stream_->handle(),
                                                    static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                    top_ids, static_cast<const uint8_t*>(up_exps.native_handle()),
                                                    act_ptr, p.M, p.H, p.FF, p.top_k, p.relu_clamp)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported non-gated up dtype");
        }
    } else if (p.gate_dtype == p.up_dtype) {
        if (!si::gpu::launch_moe_gate_up_act(p.gate_dtype, stream_->handle(),
                                             static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                             top_ids,
                                             static_cast<const uint8_t*>(gate_exps.native_handle()),
                                             static_cast<const uint8_t*>(up_exps.native_handle()),
                                             act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported gate/up dtype");
        }
    } else if (si::gpu::launch_moe_gate_up_act_mixed(p.gate_dtype, p.up_dtype, stream_->handle(),
                                                     static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                     top_ids,
                                                     static_cast<const uint8_t*>(gate_exps.native_handle()),
                                                     static_cast<const uint8_t*>(up_exps.native_handle()),
                                                     act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
        // Fused zero-smem mixed-dtype Gate+Up+Activation!
    } else {
        const std::size_t alloc_gt = (p.M <= 12u)
            ? std::max<std::size_t>(act_bytes, static_cast<std::size_t>(12u) * p.top_k * p.FF * sizeof(float))
            : act_bytes;
        if (Status st = ensure_dev_buf(moe_gate_tmp_, act_bytes, alloc_gt); !st) return st;
        auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
        if (!si::gpu::launch_moe_single_proj(p.gate_dtype, stream_->handle(),
                                             static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                             top_ids,
                                             static_cast<const uint8_t*>(gate_exps.native_handle()),
                                             g_ptr, nullptr, p.M, p.H, p.FF, p.top_k, false, false)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported gate dtype");
        }
        if (Status st = check_launch(); !st) return st;
        if (!si::gpu::launch_moe_single_proj(p.up_dtype, stream_->handle(),
                                             static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                             top_ids,
                                             static_cast<const uint8_t*>(up_exps.native_handle()),
                                             act_ptr, g_ptr, p.M, p.H, p.FF, p.top_k, true, p.gelu)) {
            return Status::unimplemented("cuda op_moe_fused_ffn unsupported up dtype");
        }
    }
    if (Status st = check_launch(); !st) return st;

    if (act_q8_ptr && !did_fused_mxfp4_up_q8) {
        const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
        launch_quantize_q8_1(act_ptr, act_q8_ptr, slabs);
    }
    if (!si::gpu::launch_moe_down_reduce(p.down_dtype, stream_->handle(),
                                         act_ptr, act_q8_ptr, top_ids, top_w,
                                         static_cast<const uint8_t*>(down_exps.native_handle()),
                                         static_cast<float*>(out.native_handle()),
                                         p.M, p.H, p.FF, p.top_k)) {
        return Status::unimplemented("cuda op_moe_fused_ffn unsupported down dtype");
    }
    return check_launch();
}

Status CudaDevice::run_moe_shexp_tail(const Buffer& x, Buffer& out, const MoeFusedParams& p,
                                      const Buffer* shexp_gate, const Buffer* shexp_up,
                                      const Buffer* shexp_down, const Buffer* shexp_gate_inp,
                                      RadGgmlQ8_1* x_q8_ptr) {
    const std::size_t sa_bytes = static_cast<std::size_t>(p.M) * p.shexp_ff * sizeof(float);
    const std::size_t alloc_sa = (p.M <= 12u)
        ? std::max<std::size_t>(sa_bytes, static_cast<std::size_t>(12u) * p.shexp_ff * sizeof(float))
        : sa_bytes;
    if (Status st = ensure_dev_buf(shexp_act_, sa_bytes, alloc_sa); !st) return st;
    if (Status st = ensure_dev_buf(shexp_scale_, 64u); !st) return st;
    auto* sa_ptr = static_cast<float*>(shexp_act_->native_handle());
    auto* sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
    const std::size_t gu_rb = dtype_nbytes(DType::Q8_0, p.H);
    const std::size_t dn_rb = dtype_nbytes(DType::Q8_0, p.shexp_ff);
    if (p.M == 1u) {
        si::gpu::k_shexp_gu_silu_sg_q8_0_m1<<<((p.shexp_ff + 1u) / 2u) + 1u, 64u, 0, stream_->handle()>>>(
            x_q8_ptr, static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(shexp_gate->native_handle()),
            static_cast<const uint8_t*>(shexp_up->native_handle()),
            shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
            sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
        if (Status st = check_launch(); !st) return st;
        si::gpu::k_shexp_down_add_q8_0_m1<<<(p.H + 7u) / 8u, 256u, 0, stream_->handle()>>>(
            sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
            static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
        return check_launch();
    }
    auto launch_sh_mb = [&]<uint32_t MB>() -> Status {
        si::gpu::k_shexp_gu_silu_sg_q8_0_mb<MB><<<((p.shexp_ff + 1u) / 2u) + 1u, 64u, 0, stream_->handle()>>>(
            x_q8_ptr, static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(shexp_gate->native_handle()),
            static_cast<const uint8_t*>(shexp_up->native_handle()),
            shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
            sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
        if (Status s1 = check_launch(); !s1) return s1;
        if (p.shexp_ff <= p.H && (p.shexp_ff & 31u) == 0u) {
            const uint32_t sa_slabs = MB * (p.shexp_ff >> 5u);
            const std::size_t sa_q8_b = static_cast<std::size_t>(sa_slabs) * sizeof(RadGgmlQ8_1);
            RadGgmlQ8_1* sa_q8_ptr = (q8_act_ && q8_act_->size_bytes() >= sa_q8_b)
                ? static_cast<RadGgmlQ8_1*>(q8_act_->native_handle()) : x_q8_ptr;
            if (sa_q8_ptr == static_cast<RadGgmlQ8_1*>(q8_preq_buf_ ? q8_preq_buf_->native_handle() : nullptr)) {
                q8_preq_invalidate_all();
            }
            launch_quantize_q8_1(sa_ptr, sa_q8_ptr, sa_slabs);
            si::gpu::k_shexp_down_add_q8_0_preq_mb<MB><<<(p.H + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                sa_q8_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
        } else {
            si::gpu::k_shexp_down_add_q8_0_mb<MB><<<(p.H + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
        }
        return check_launch();
    };
    return dispatch_const_range<2u, 12u>(p.M, launch_sh_mb);
}

Status CudaDevice::op_moe_fused_ffn(Stream&,
                        const Buffer& x, const Buffer& router_logits,
                        const Buffer& gate_exps, const Buffer& up_exps,
                        const Buffer& down_exps, Buffer& out,
                        const MoeFusedParams& p,
                        const Buffer* shexp_gate,
                        const Buffer* shexp_up,
                        const Buffer* shexp_down,
                        const Buffer* shexp_gate_inp,
                        const Buffer* router_bias,
                        const Buffer* expert_slot_map,
                        const Buffer* host_up_exps,
                        const Buffer* host_down_exps,
                        void* cputail_slot_dev,
                        uint32_t* cputail_dseq,
                        uint32_t* cputail_hits,
                        const Buffer* host_gate_exps) {
    (void)expert_slot_map; (void)host_up_exps; (void)host_down_exps; (void)host_gate_exps;
    (void)cputail_slot_dev; (void)cputail_dseq; (void)cputail_hits;
    if (p.M == 0 || p.H == 0 || p.FF == 0 || p.num_experts == 0 || p.top_k == 0) return Status::ok();
    ScopedEv ev_guard(*this, 4, p.M == prof_m_);
    if (!p.preselected_topk && p.num_experts > 512u) {
        return Status::unimplemented("cuda op_moe_fused_ffn num_experts > 512");
    }
    if (p.preselected_topk && router_bias == nullptr) {
        return Status::invalid_argument("cuda op_moe_fused_ffn preselected_topk requires top_weights in router_bias");
    }
    const bool want_shexp = (shexp_gate != nullptr && shexp_up != nullptr &&
                             shexp_down != nullptr && p.shexp_ff > 0u);
    if (want_shexp) {
        if (p.M > 12u || p.shexp_dtype != DType::Q8_0 ||
            (p.M == 1u ? (p.shexp_ff > 1024u) : (p.shexp_ff > 512u)) ||
            (p.shexp_ff & 31u) != 0u || (p.H & 31u) != 0u) {
            return Status::unimplemented("cuda op_moe_fused_ffn fused shexp requires M<=12, Q8_0");
        }
    }
    cudaSetDevice(dev_id_);

    const uint32_t max_grouped_e = p.preselected_topk ? 4096u : 512u;
    const bool likely_fp4_moe =
        has_fp4_mma_ && !nvfp4_moe_disabled() && !want_shexp && (p.M >= 32u) &&
        (p.num_experts <= max_grouped_e) && ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u) &&
        (p.non_gated ? (p.up_dtype == DType::MXFP4 && (p.FF & 127u) == 0u)
                     : (nvfp4_allow_lossy_ggml_moe() && p.FF <= 512u && si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                        p.gate_dtype != DType::MXFP4 && p.gate_dtype != DType::NVFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                        p.up_dtype != DType::MXFP4 && p.up_dtype != DType::NVFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.down_dtype) && p.down_dtype != DType::NVFP4));
    const bool skip_f32_act_alloc = likely_fp4_moe && !capturing_graph_;

    const std::size_t act_bytes = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
    float* act_ptr = nullptr;
    if (!skip_f32_act_alloc) {
        if (p.M > 12u && !capturing_graph_) {
            if (Status st = ensure_dev_buf(phase_arena_, act_bytes, 0u, nullptr, true); !st) return st;
            act_ptr = static_cast<float*>(phase_arena_->native_handle());
        } else {
            const std::size_t alloc_act_b = std::max<std::size_t>(
                act_bytes, static_cast<std::size_t>(12u) * p.top_k * p.FF * sizeof(float));
            if (Status st = ensure_dev_buf(moe_act_, act_bytes, alloc_act_b); !st) return st;
            act_ptr = static_cast<float*>(moe_act_->native_handle());
        }
    }

    const int32_t* top_ids = nullptr;
    const float* top_w = nullptr;
    if (p.preselected_topk) {
        top_ids = static_cast<const int32_t*>(router_logits.native_handle());
        top_w   = static_cast<const float*>(router_bias->native_handle());
    } else {
        const std::size_t ids_bytes = static_cast<std::size_t>(p.M) * p.top_k * sizeof(int32_t);
        const std::size_t w_bytes   = static_cast<std::size_t>(p.M) * p.top_k * sizeof(float);
        const std::size_t alloc_ids = (p.M <= 12u) ? std::max<std::size_t>(ids_bytes, static_cast<std::size_t>(12u) * p.top_k * sizeof(int32_t)) : ids_bytes;
        const std::size_t alloc_w   = (p.M <= 12u) ? std::max<std::size_t>(w_bytes,   static_cast<std::size_t>(12u) * p.top_k * sizeof(float))   : w_bytes;
        if (Status st = ensure_dev_buf(moe_top_ids_, ids_bytes, alloc_ids); !st) return st;
        if (Status st = ensure_dev_buf(moe_top_w_, w_bytes, alloc_w); !st) return st;
        auto* tids_mut = static_cast<int32_t*>(moe_top_ids_->native_handle());
        auto* tw_mut   = static_cast<float*>(moe_top_w_->native_handle());
        if (p.sigmoid_gating) {
            si::gpu::k_moe_topk_sigmoid<<<p.M, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(router_logits.native_handle()),
                router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                tids_mut, tw_mut, p.M, p.num_experts, p.top_k,
                p.norm_topk_prob ? 1u : 0u, p.router_bias_on_logits ? 1u : 0u, p.weights_scale,
                p.ep_start, p.ep_count);
        } else {
            const float* ps_ptr = (p.post_topk_expert_scale && router_bias)
                                      ? static_cast<const float*>(router_bias->native_handle()) : nullptr;
            if (p.M == 1u && p.num_experts <= 256u) {
                si::gpu::si_launch_pdl(has_pdl_, dim3(1u), dim3(32u), stream_->handle(),
                    si::gpu::k_moe_topk_softmax_m1_warp,
                    static_cast<const float*>(router_logits.native_handle()),
                    tids_mut, tw_mut, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                    p.ep_start, p.ep_count);
            } else {
                si::gpu::k_moe_topk_softmax<<<p.M, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(router_logits.native_handle()),
                    tids_mut, tw_mut, p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                    p.ep_start, p.ep_count);
            }
        }
        if (Status st = check_launch(); !st) return st;
        top_ids = tids_mut;
        top_w   = tw_mut;
    }

    const int g_rad = si::gpu::dtype_to_rad_ggml(p.gate_dtype);
    const int u_rad = si::gpu::dtype_to_rad_ggml(p.up_dtype);
    const int d_rad = si::gpu::dtype_to_rad_ggml(p.down_dtype);
    const bool nvfp4_grouped = !p.non_gated && p.gate_dtype == DType::NVFP4 &&
                               p.up_dtype == DType::NVFP4 && p.down_dtype == DType::NVFP4 &&
                               ((p.H & 63u) == 0u) && ((p.FF & 63u) == 0u);

    ScopedQ8Invalidate inv_moe_out{this, &out};
    RadGgmlQ8_1* x_q8_ptr = nullptr;
    const bool need_x_q8 = !likely_fp4_moe &&
        (moe_uses_q8_1(p.gate_dtype, g_rad) || moe_uses_q8_1(p.up_dtype, u_rad) || want_shexp) &&
        ((p.H & 31u) == 0u);
    if (need_x_q8 && q8_preq_match(x, p.M * p.H)) {
        x_q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
    } else if (need_x_q8) {
        const uint32_t slabs = p.M * (p.H >> 5u);
        const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = (p.M <= 12u)
            ? std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u) * (p.H >> 5u) * sizeof(RadGgmlQ8_1))
            : q8_b;
        if (ensure_dev_buf_opt(q8_act_, q8_b, q8_alloc)) {
            x_q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            launch_quantize_q8_1(static_cast<const float*>(x.native_handle()), x_q8_ptr, slabs);
        }
    }

    const uint32_t small_dedup_min_m = small_dedup_moe_min_m();
    const bool prefer_small_dedup = small_dedup_moe_enabled() && !p.non_gated &&
                                    p.M >= small_dedup_min_m && p.M <= 7u && (p.M * p.top_k) <= 96u;
    const bool can_grouped =
        ((p.M >= 8u) || p.accumulate_out) && !(prefer_small_dedup && x_q8_ptr != nullptr) && (p.num_experts <= max_grouped_e) &&
        ((p.H & 31u) == 0u) && ((p.FF & 31u) == 0u) &&
        (nvfp4_grouped || likely_fp4_moe || x_q8_ptr != nullptr) &&
        (p.non_gated ? (p.up_dtype == DType::MXFP4)
                     : (si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                        p.gate_dtype != DType::MXFP4 &&
                        si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                        p.up_dtype != DType::MXFP4)) &&
        si::gpu::moe_dtype_supports_grouped(p.down_dtype);

    bool shexp_handled = false;
    if (can_grouped) {
        if (Status st = run_moe_grouped(x, gate_exps, up_exps, down_exps, out, p,
                                        top_ids, top_w, act_ptr, x_q8_ptr, nvfp4_grouped, act_bytes); !st) {
            return st;
        }
    } else {
        if (Status st = run_moe_ungrouped(x, gate_exps, up_exps, down_exps, out, p,
                                          shexp_gate, shexp_up, shexp_down, shexp_gate_inp,
                                          top_ids, top_w, act_ptr, x_q8_ptr, d_rad, want_shexp,
                                          small_dedup_min_m, act_bytes, shexp_handled); !st) {
            return st;
        }
    }
    if (want_shexp && !shexp_handled && x_q8_ptr) {
        return run_moe_shexp_tail(x, out, p, shexp_gate, shexp_up, shexp_down, shexp_gate_inp, x_q8_ptr);
    }
    return Status::ok();
}

Status CudaDevice::op_build_draft_head_1bit(Stream&, const Buffer& lm_head_w, DType w_dtype,
                                uint32_t vocab, uint32_t K,
                                Buffer& out_signs, Buffer& out_scales) {
    if (K != 2048u || vocab == 0u) {
        return Status::unimplemented("cuda 2-bit draft head requires K=2048");
    }
    const int rty = si::gpu::dtype_to_rad_ggml(w_dtype);
    if (rty != RAD_GG_Q8_0 && rty != RAD_GG_Q6_K && rty != RAD_GG_Q5_K &&
        rty != RAD_GG_Q4_K && rty != RAD_GG_Q4_0) {
        return Status::unimplemented("cuda 2-bit draft head unsupported dtype");
    }
    cudaSetDevice(dev_id_);
    const std::size_t rb = dtype_nbytes(w_dtype, K);
    auto launch = [&]<int T>() {
        si::gpu::k_draft_head_2bit_build_ggml<T><<<vocab, 64u, 0, stream_->handle()>>>(
            static_cast<const uint8_t*>(lm_head_w.native_handle()),
            static_cast<uint32_t*>(out_signs.native_handle()),
            static_cast<__half*>(out_scales.native_handle()),
            vocab, K, rb);
    };
    if (rty == RAD_GG_Q8_0)      launch.template operator()<RAD_GG_Q8_0>();
    else if (rty == RAD_GG_Q6_K) launch.template operator()<RAD_GG_Q6_K>();
    else if (rty == RAD_GG_Q5_K) launch.template operator()<RAD_GG_Q5_K>();
    else if (rty == RAD_GG_Q4_K) launch.template operator()<RAD_GG_Q4_K>();
    else                         launch.template operator()<RAD_GG_Q4_0>();
    return check_launch();
}

Status CudaDevice::op_draft_head_1bit_argmax_launch(Stream&, const Buffer& x,
                                        const Buffer& signs, const Buffer& scales,
                                        const Buffer& lm_head_w, DType w_dtype,
                                        uint32_t vocab, uint32_t K) {
    if (K != 2048u || vocab == 0u ||
        !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
        return Status::unimplemented("cuda 2-bit draft head argmax unavailable");
    }
    const int rty = si::gpu::dtype_to_rad_ggml(w_dtype);
    if (rty != RAD_GG_Q8_0 && rty != RAD_GG_Q6_K && rty != RAD_GG_Q5_K &&
        rty != RAD_GG_Q4_K && rty != RAD_GG_Q4_0) {
        return Status::unimplemented("cuda 2-bit draft head argmax unsupported dtype");
    }
    cudaSetDevice(dev_id_);
    constexpr uint32_t kCands = 128u;
    si::gpu::k_draft_head_2bit_screen_k2048<<<kCands, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<const uint32_t*>(signs.native_handle()),
        static_cast<const __half*>(scales.native_handle()),
        d_argmax_idx_, vocab);
    Status st = check_launch();
    if (!st) return st;

    const uint32_t slabs = K >> 5u;
    const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
    const std::size_t q8_alloc = std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u) * slabs * sizeof(RadGgmlQ8_1));
    if (Status st = ensure_dev_buf(q8_act_, q8_b, q8_alloc); !st) return st;
    auto* x_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
    launch_quantize_q8_1(static_cast<const float*>(x.native_handle()), x_q8, slabs);
    const std::size_t rb = dtype_nbytes(w_dtype, K);
    auto launch_rr = [&]<int T>() {
        si::gpu::k_draft_head_rerank_ggml<T><<<kCands / 4u, 128u, 0, stream_->handle()>>>(
            x_q8, static_cast<const uint8_t*>(lm_head_w.native_handle()),
            d_argmax_idx_, d_argmax_val_, kCands, K, rb);
    };
    if (rty == RAD_GG_Q8_0)      launch_rr.template operator()<RAD_GG_Q8_0>();
    else if (rty == RAD_GG_Q6_K) launch_rr.template operator()<RAD_GG_Q6_K>();
    else if (rty == RAD_GG_Q5_K) launch_rr.template operator()<RAD_GG_Q5_K>();
    else if (rty == RAD_GG_Q4_K) launch_rr.template operator()<RAD_GG_Q4_K>();
    else                         launch_rr.template operator()<RAD_GG_Q4_0>();
    st = check_launch();
    if (!st) return st;

    st = launch_argmax_stage2(kCands);
    if (!st) return st;
    cudaError_t e = cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream_->handle());
    return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
}

StatusOr<int32_t> CudaDevice::op_draft_head_1bit_argmax(Stream& s, const Buffer& x,
                                            const Buffer& signs, const Buffer& scales,
                                            const Buffer& lm_head_w, DType w_dtype,
                                            uint32_t vocab, uint32_t K) {
    Status st = op_draft_head_1bit_argmax_launch(s, x, signs, scales, lm_head_w, w_dtype, vocab, K);
    if (!st) return st;
    st = stream_->synchronize();
    if (!st) return st;
    return *h_argmax_pinned_;
}

} // namespace si::cuda
