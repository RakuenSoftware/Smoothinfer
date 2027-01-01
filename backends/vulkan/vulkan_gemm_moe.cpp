#include "vulkan_device.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace si::vk {

namespace {

struct GemmPush {
    uint32_t M, N, K, b_dtype;
    float alpha, beta;
};

struct MoeQGuPush {
    uint32_t M, H, FF, top_k, gate_dt, up_dt, use_gelu;
};

struct MoeQDnPush {
    uint32_t M, H, FF, top_k, down_dt, accumulate;
};

} // namespace

Status VulkanDevice::op_fused_gate_up_silu(Stream& s, const Buffer& x,
                             const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                             uint32_t M, uint32_t FF, uint32_t H,
                             DType gate_dt, DType up_dt, bool gelu) {
    if (M == 0u || FF == 0u || H == 0u) return Status::ok();
    if (!has_fast_sg_gemv_) {
        const std::size_t up_bytes = static_cast<std::size_t>(M) * FF * sizeof(float);
        auto up_buf = allocate(up_bytes, MemDomain::DeviceLocal);
        if (!up_buf) return up_buf.status();
        Status st = op_gemm(s, x, w_gate, act, {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = gate_dt});
        if (!st) return st;
        st = op_gemm(s, x, w_up, **up_buf, {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = up_dt});
        if (!st) return st;
        st = op_silu_mul(s, act, **up_buf, act, {.count = M * FF, .gelu = gelu});
        if (!st) return st;
        return synchronize();
    }
    if (M != 1u || gate_dt != up_dt) {
        return Status::unimplemented("vulkan op_fused_gate_up_silu: fallback");
    }
    const uint64_t work = 2ull * static_cast<uint64_t>(FF) * H;
    struct Push { uint32_t N, K, use_gelu; } pc{FF, H, gelu ? 1u : 0u};
    const uint32_t gx = (FF + 3u) / 4u;
    if (has_dp4a_q8_ && !has_wmma_f16_ &&
        ((gate_dt == DType::Q4_K && (H & 255u) == 0u) || (gate_dt == DType::Q8_0 && (H & 63u) == 0u)) &&
        FF >= 32u) {
        // Non-WMMA DP4A GPUs (e.g. Intel Xe-LP): 2x DP4A GEMV sharing cached A_q8_1 + silu_mul beats FP32 dot4_nib 2.2x!
        const std::size_t up_bytes = static_cast<std::size_t>(M) * FF * sizeof(float);
        if (Status st = ensure_buf(fused_up_buf_, up_bytes); !st) return st;
        Status st = op_gemm(s, x, w_gate, act, {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = gate_dt});
        if (!st) return st;
        st = op_gemm(s, x, w_up, *fused_up_buf_, {.M = M, .N = FF, .K = H, .trans_b = true, .b_dtype = up_dt});
        if (!st) return st;
        return op_silu_mul(s, act, *fused_up_buf_, act, {.count = M * FF, .gelu = gelu});
    }
    if (gate_dt == DType::Q4_K && (H & 255u) == 0u) {
        return dispatch_compute(pipe_gate_up_silu_q4_k_, {&x, &w_gate, &w_up, &act},
                                &pc, sizeof(pc), gx, 1, 1, 1u << 3, work);
    }
    if (gate_dt == DType::Q8_0 && (H & 63u) == 0u) {
        return dispatch_compute(pipe_gate_up_silu_q8_0_, {&x, &w_gate, &w_up, &act},
                                &pc, sizeof(pc), gx, 1, 1, 1u << 3, work);
    }
    if (gate_dt == DType::NVFP4 && (H & 63u) == 0u) {
        return dispatch_compute(pipe_gate_up_silu_nvfp4_, {&x, &w_gate, &w_up, &act},
                                &pc, sizeof(pc), gx, 1, 1, 1u << 3, work);
    }
    return Status::unimplemented("vulkan op_fused_gate_up_silu: dtype fallback");
}

Status VulkanDevice::op_fused_qkv(Stream& s, const Buffer& x,
                    const Buffer& wq, const Buffer& wk, const Buffer& wv,
                    Buffer& q, Buffer& k, Buffer& v,
                    uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                    DType q_dt, DType k_dt, DType v_dt) {
    if (M == 0u || Q_dim == 0u || KV_dim == 0u || H == 0u) return Status::ok();
    if (!has_fast_sg_gemv_) {
        Status st = op_gemm(s, x, wq, q, {.M = M, .N = Q_dim, .K = H, .trans_b = true, .b_dtype = q_dt});
        if (!st) return st;
        st = op_gemm(s, x, wk, k, {.M = M, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = k_dt});
        if (!st) return st;
        return op_gemm(s, x, wv, v, {.M = M, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = v_dt});
    }
    if (M != 1u || (Q_dim & 7u) != 0u || (KV_dim & 7u) != 0u) {
        return Status::unimplemented("vulkan op_fused_qkv: fallback");
    }
    const uint32_t total_n = Q_dim + 2u * KV_dim;
    const uint64_t work = static_cast<uint64_t>(total_n) * H;
    struct Push { uint32_t Q_dim, KV_dim, K; } pc{Q_dim, KV_dim, H};
    const uint32_t gx = (total_n + 7u) / 8u;
    const uint32_t wmask = (1u << 4) | (1u << 5) | (1u << 6);
    if (has_dp4a_q8_ && !has_wmma_f16_ &&
        (((q_dt == DType::Q4_K && k_dt == DType::Q4_K && (v_dt == DType::Q4_K || v_dt == DType::Q6_K)) && (H & 255u) == 0u) ||
         (q_dt == DType::Q8_0 && k_dt == DType::Q8_0 && v_dt == DType::Q8_0 && (H & 63u) == 0u)) &&
        Q_dim >= 32u && KV_dim >= 32u) {
        // Non-WMMA DP4A GPUs (e.g. Intel Xe-LP): 3x DP4A GEMV sharing cached A_q8_1 beats FP32 dot4_nib!
        Status st = op_gemm(s, x, wq, q, {.M = M, .N = Q_dim, .K = H, .trans_b = true, .b_dtype = q_dt});
        if (!st) return st;
        st = op_gemm(s, x, wk, k, {.M = M, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = k_dt});
        if (!st) return st;
        return op_gemm(s, x, wv, v, {.M = M, .N = KV_dim, .K = H, .trans_b = true, .b_dtype = v_dt});
    }
    if (q_dt == DType::Q4_K && k_dt == DType::Q4_K &&
        (v_dt == DType::Q4_K || v_dt == DType::Q6_K) && (H & 255u) == 0u) {
        const uint32_t vi = (v_dt == DType::Q6_K) ? 1u : 0u;
        return dispatch_compute(pipe_qkv_q4_k_[vi], {&x, &wq, &wk, &wv, &q, &k, &v},
                                &pc, sizeof(pc), gx, 1, 1, wmask, work);
    }
    if (q_dt == DType::Q8_0 && k_dt == DType::Q8_0 && v_dt == DType::Q8_0 && (H & 63u) == 0u) {
        return dispatch_compute(pipe_qkv_q8_0_, {&x, &wq, &wk, &wv, &q, &k, &v},
                                &pc, sizeof(pc), gx, 1, 1, wmask, work);
    }
    if (q_dt == DType::NVFP4 && k_dt == DType::NVFP4 && v_dt == DType::NVFP4 && (H & 63u) == 0u) {
        return dispatch_compute(pipe_qkv_nvfp4_, {&x, &wq, &wk, &wv, &q, &k, &v},
                                &pc, sizeof(pc), gx, 1, 1, wmask, work);
    }
    return Status::unimplemented("vulkan op_fused_qkv: dtype fallback");
}

Status VulkanDevice::op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c,
               const GemmParams& p) {
    if (p.dtype != DType::F32) {
        return Status::unimplemented("vulkan op_gemm requires F32 activations");
    }
    if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
    const uint64_t work = static_cast<uint64_t>(p.M) * p.N * p.K;

    // 0. Stage 3 Native SmoothQuant W8A8 DP4A path (planar S8[N,K] + F32[N] row scales).
    if (p.b_dtype == DType::I8 && p.w8a8_act_mode != W8A8ActMode::None) {
        if (!p.b_row_scales || !p.trans_b) {
            return Status::invalid_argument("vulkan W8A8 op_gemm requires trans_b=true and b_row_scales");
        }
        if (!has_dp4a_q8_ || pipe_gemm_w8a8_dp4a_[0].pipeline == VK_NULL_HANDLE ||
            (p.K & 3u) != 0u || p.K > 131072u) {
            return Status::unimplemented("vulkan W8A8 op_gemm requires DP4A and K%4==0 (K<=131072)");
        }
        if (Status qst = ensure_a_w8a8(a, p.M, p.K, p.w8a8_act_mode, p.a_static_scale, p.a_scale_policy_id); !qst) {
            return qst;
        }
        struct W8A8Push {
            uint32_t M, N, K, ldc, c_col_offset;
            float alpha, beta;
        } wpc{p.M, p.N, p.K, p.ldc, p.c_col_offset, p.alpha, p.beta};
        if (has_wmma_i8_ && pipe_gemm_w8a8_wmma_[0].pipeline != VK_NULL_HANDLE &&
            p.M >= 16u && (p.K & 63u) == 0u) {
            const bool use128 = (p.M >= 96u) && (pipe_gemm_w8a8_wmma_[1].pipeline != VK_NULL_HANDLE);
            const uint32_t bm = use128 ? 128u : 64u;
            const uint32_t gx = (p.N + 127u) / 128u;
            const uint32_t gy = (p.M + bm - 1u) / bm;
            return dispatch_compute(pipe_gemm_w8a8_wmma_[use128 ? 1u : 0u],
                                    {a_w8a8_buf_.get(), a_w8a8_s_buf_.get(), &b, p.b_row_scales, &c},
                                    &wpc, sizeof(wpc), gx, gy, 1, 1u << 4, work);
        }
        const bool use_m16 = (p.M > 12u);
        const uint32_t di = (p.M < 4u) ? 0u : ((p.M <= 8u) ? (p.M - 3u) : (use_m16 ? 7u : 6u));
        const uint32_t cols_sg = (di == 0u) ? 2u : 4u;
        const uint32_t rows_wg = moe_quant_wg_y() * cols_sg;
        const uint32_t gx = (p.N + rows_wg - 1u) / rows_wg;
        const uint32_t gy = (p.M < 4u) ? p.M : (use_m16 ? ((p.M + 15u) / 16u) : ((p.M <= 12u) ? 1u : ((p.M + 11u) / 12u)));
        return dispatch_compute(pipe_gemm_w8a8_dp4a_[di],
                                {a_w8a8_buf_.get(), a_w8a8_s_buf_.get(), &b, p.b_row_scales, &c},
                                &wpc, sizeof(wpc), gy, gx, 1, 1u << 4, work);
    }
    const uint32_t dt_code = shader_dtype_code(p.b_dtype);
    if (dt_code == 0xFFFFFFFFu) {
        return Status::unimplemented(std::string("vulkan op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
    }

    // 1. Cached FP16 A16 path:
    //    - M = 2..8 (Q4_K/Q8_0/Q6_K): packed-FP16 Wave32 coalesced multi-row GEMV (~80 GB/s DDR5, 16 waves/SIMD!)
    //    - M = 4..16 (other dtypes) & M = 9..16: RDNA3 WMMA 16x64x64
    //    - M > 16: Software-pipelined double-buffered RDNA3 WMMA 64x128x32
    const bool is_nvfp4_dt = (p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT) && (p.K & 63u) == 0u;
    const bool mrow_dt_ok =
        (p.b_dtype == DType::Q4_K && (p.K & 255u) == 0u) ||
        (p.b_dtype == DType::Q5_K && (p.K & 255u) == 0u) ||
        (p.b_dtype == DType::Q8_0 && (p.K & 63u) == 0u) ||
        (p.b_dtype == DType::Q6_K && (p.K & 255u) == 0u) ||
        is_nvfp4_dt;
    // Non-WMMA FP16 Wave32 GPUs (e.g. Intel UHD 770 Xe-LP) use tiled SPEC_M=8 mrow for ALL M >= 4 prefill!
    // Hardware DP4A Q8_0 prefill GEMM (M >= 4): zero weight unpack, 2x smaller int8 activation cache,
    // SPEC_M up to 12 (1 weight pass for M=9..12!), and full top-down scheduling on Intel Xe / RDNA / Vega-20.
    const bool dp4a_q8_ok = has_dp4a_q8_ && p.b_dtype == DType::Q8_0 && p.trans_b &&
                            p.ldc == 0u && p.c_col_offset == 0u &&
                            (p.K & 63u) == 0u && p.K >= 256u &&
                            (p.M <= 12u || !has_wmma_f16_);
    const bool dp4a_k_ok  = has_dp4a_q8_ && p.trans_b &&
                            p.ldc == 0u && p.c_col_offset == 0u &&
                            (p.K & 255u) == 0u && p.K >= 256u &&
                            (p.M <= 12u || !has_wmma_f16_) &&
                            (p.b_dtype == DType::Q5_K ||
                             (p.b_dtype == DType::Q6_K && (p.M >= 4u || p.N >= 32u)) ||
                             (p.b_dtype == DType::Q4_K && (p.M >= 4u || (!has_wmma_f16_ && p.N >= 32u))));
    if (dp4a_q8_ok || dp4a_k_ok) {
        if (Status qst = ensure_a_q8_1(a, static_cast<std::size_t>(p.M) * p.K); !qst) return qst;
        return dispatch_gemm_dp4a_prequant(b, c, p, dt_code, work);
    }

    const bool mrow_ok = has_fp16_mrow_ && p.trans_b && p.ldc == 0u &&
                         p.c_col_offset == 0u && p.K >= 256u && mrow_dt_ok &&
                         ((is_nvfp4_dt && p.M >= 2u && (p.M <= 5u || !has_wmma_f16_)) ||
                          (!is_nvfp4_dt && p.M >= 4u && (p.M <= 8u || !has_wmma_f16_)));
    const uint32_t wmma_dt = (dt_code <= 9u) ? dt_code : ((dt_code == 17u) ? 10u : ((dt_code == 18u) ? 11u : 0xFFFFFFFFu));
    if (p.c_col_offset == 0u &&
        (mrow_ok || (has_wmma_f16_ && p.trans_b && p.M >= 4u && p.K >= 256u && !(has_fast_sg_gemv_ && (p.N <= 2u || (p.M <= 8u && p.N <= 8u)) && (dt_code <= 2u || dt_code == 7u)))) &&
        (p.K & 31u) == 0u && wmma_dt <= 11u) {
        const bool k_aligned = (dt_code == 5u || dt_code == 6u || dt_code == 9u)
                                   ? ((p.K & 255u) == 0u)
                                   : ((dt_code == 17u || dt_code == 18u) ? ((p.K & 63u) == 0u) : true);
        if (k_aligned) {
            if (Status cst = ensure_a_f16(a, static_cast<std::size_t>(p.M) * p.K); !cst) return cst;
            GemmPush pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};
            if (mrow_ok) {
                const uint32_t gx8 = (p.N + 7u) / 8u;
                const uint32_t gy  = (p.M <= 8u) ? 1u : ((p.M + 7u) / 8u);
                if (is_nvfp4_dt) {
                    const uint32_t nv_mi = (p.M <= 8u) ? (p.M - 2u) : 6u;
                    const PipelineBundle& mpipe = (p.b_dtype == DType::NVFP4)
                        ? pipe_gemm_quant_nvfp4_mrow_[nv_mi]
                        : pipe_gemm_quant_nvfp4_split_mrow_[nv_mi];
                    return dispatch_compute(mpipe, {a_f16_buf_.get(), &b, &c},
                                            &pc, sizeof(pc), gx8, gy, 1, 1u << 2, work);
                }
                const uint32_t mi  = (p.M <= 8u) ? (p.M - 4u) : 4u;
                const PipelineBundle& mpipe =
                    (p.b_dtype == DType::Q4_K) ? pipe_gemm_quant_q4_k_mrow_[mi] :
                    (p.b_dtype == DType::Q5_K) ? pipe_gemm_quant_q5_k_mrow_[mi] :
                    (p.b_dtype == DType::Q8_0) ? pipe_gemm_quant_q8_0_mrow_[mi] :
                    pipe_gemm_quant_q6_k_mrow_[mi];
                return dispatch_compute(mpipe, {a_f16_buf_.get(), &b, &c},
                                        &pc, sizeof(pc), gx8, gy, 1, 1u << 2, work);
            }
            struct WmmaPush {
                uint32_t M, N, K, b_dtype;
                float alpha, beta;
                uint32_t ldc;
            } wpc{p.M, p.N, p.K, wmma_dt, p.alpha, p.beta, p.ldc};
            if (is_nvfp4_dt && p.M >= 64u) {
                const uint32_t sp = (p.b_dtype == DType::NVFP4_SPLIT) ? 1u : 0u;
                if (pipe_gemm_quant_nvfp4_wmma_[sp].pipeline != VK_NULL_HANDLE) {
                    const uint32_t gx = (p.N + 127u) / 128u;
                    const uint32_t gy = (p.M + 127u) / 128u;
                    return dispatch_compute(pipe_gemm_quant_nvfp4_wmma_[sp], {a_f16_buf_.get(), &b, &c},
                                            &wpc, sizeof(wpc), gx, gy, 1, 1u << 2, work);
                }
            }
            if (p.M <= 16u && (p.K & 63u) == 0u) {
                const uint32_t gx16 = (p.N + 63u) / 64u;
                return dispatch_compute(pipe_gemm_quant_wmma_m16_[wmma_dt], {a_f16_buf_.get(), &b, &c},
                                        &wpc, sizeof(wpc), gx16, 1, 1, 1u << 2, work);
            }
            const uint32_t gx = (p.N + 127u) / 128u;
            const uint32_t gy = (p.M + 63u) / 64u;
            return dispatch_compute(pipe_gemm_quant_wmma_[wmma_dt], {a_f16_buf_.get(), &b, &c},
                                    &wpc, sizeof(wpc), gx, gy, 1, 1u << 2, work);
        }
    }

    const bool has_strided_c = (p.ldc != 0u && p.ldc != p.N) || (p.c_col_offset != 0u);
    const bool is_dense_dt = (p.b_dtype == DType::F32 || p.b_dtype == DType::F16 ||
                              p.b_dtype == DType::BF16 || p.b_dtype == DType::FP8_E4M3);
    // Multi-row subgroup dense GEMV (SPEC_M=1/4/8): avoids severe EU underutilization when
    // the 64x64 tiled GEMM would launch < 16 workgroups (e.g. moe_router N=256 -> 4 WGs, gdn ba N=64 -> 1 WG).
    const uint32_t tiled_wgs = ((p.N + 63u) / 64u) * ((p.M + 63u) / 64u);
    const bool dense_sg_prefill_ok = has_fast_sg_gemv_ && p.trans_b && !has_strided_c &&
        is_dense_dt && (p.K & 3u) == 0u &&
        (p.M <= 8u || p.N <= 2u || (p.M <= 128u && tiled_wgs < 16u && (p.b_dtype == DType::F32 || !has_wmma_f16_)));
    if (dense_sg_prefill_ok) {
        GemmPush pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};
        const uint32_t gd = dense_dtype_index(p.b_dtype);
        const uint32_t wg_y = moe_quant_wg_y();
        const bool small_n_mpar = (p.N <= 2u && p.M > 1u);
        const uint32_t rows_wg = wg_y * 2u;
        const uint32_t gx = small_n_mpar ? 1u : (p.N + rows_wg - 1u) / rows_wg;
        const uint32_t mi = (small_n_mpar || p.M < 4u) ? 0u : ((p.M == 4u) ? 1u : 2u);
        const uint32_t gy = small_n_mpar ? ((p.M + wg_y - 1u) / wg_y)
                          : ((mi == 0u) ? p.M : ((mi == 1u) ? 1u : ((p.M + 7u) / 8u)));
        return dispatch_compute(pipe_gemm_dense_gemv_[gd][mi], {&a, &b, &c},
                                &pc, sizeof(pc), gx, gy, 1, 1u << 2, work);
    }
    const bool tiled_f32_ok = (p.b_dtype == DType::F32) && (!p.trans_b || p.M >= 4u);
    const bool tiled_dense_ok = p.trans_b && (p.M >= 8u) &&
        (p.b_dtype == DType::F16 || p.b_dtype == DType::BF16 || p.b_dtype == DType::FP8_E4M3);
    if (!has_strided_c && (tiled_f32_ok || tiled_dense_ok)) {
        struct Push {
            uint32_t M;
            uint32_t N;
            uint32_t K;
            uint32_t trans_b;
            float alpha;
            float beta;
        } pc{p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta};
        const uint32_t gd = dense_dtype_index(p.b_dtype);
        const uint32_t gx = (p.N + 63u) / 64u;
        const uint32_t gy = (p.M + 63u) / 64u;
        return dispatch_compute(pipe_gemm_[gd], {&a, &b, &c}, &pc, sizeof(pc), gx, gy, 1, 1u << 2, work);
    }
    if (p.b_dtype == DType::F32 && !p.trans_b) {
        return Status::unimplemented("vulkan op_gemm strided output requires trans_b=true");
    }
    if (!p.trans_b) {
        return Status::invalid_argument("vulkan quantized op_gemm requires trans_b=true");
    }

    GemmPush pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};

    // 2. Specialized zero-divergence subgroup decode GEMV kernels (SIMD8/16/32/64, 2 cols/subgroup, 8 cols/WG).
    if (has_fast_sg_gemv_ && p.M <= 8u && !has_strided_c) {
        const PipelineBundle* decode_pipe = nullptr;
        bool needs_iq_lut = false;
        switch (p.b_dtype) {
            case DType::Q8_0:
                if ((p.K & 63u) == 0u) decode_pipe = ((p.K >> 6u) < gemv_sg_) ? &pipe_gemm_quant_q8_0_shortk_ : &pipe_gemm_quant_q8_0_;
                break;
            case DType::Q4_K:    if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_q4_k_; break;
            case DType::Q5_K:    if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_q5_k_; break;
            case DType::Q6_K:    if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_q6_k_; break;
            case DType::NVFP4:       if ((p.K & 63u)  == 0u) decode_pipe = &pipe_gemm_quant_nvfp4_; break;
            case DType::NVFP4_SPLIT: if ((p.K & 63u)  == 0u) decode_pipe = &pipe_gemm_quant_nvfp4_split_; break;
            case DType::IQ3_XXS: if ((p.K & 255u) == 0u) { decode_pipe = &pipe_gemm_quant_iq3_xxs_; needs_iq_lut = true; } break;
            case DType::IQ4_XS:  if ((p.K & 255u) == 0u) decode_pipe = &pipe_gemm_quant_iq4_xs_; break;
            default: break;
        }
        if (decode_pipe) {
            const uint32_t gx = (p.N + 7u) / 8u;
            if (needs_iq_lut) {
                return dispatch_compute(*decode_pipe, {&a, &b, &c, iq_lut_buf_.get()},
                                        &pc, sizeof(pc), gx, p.M, 1, 1u << 2, work);
            }
            return dispatch_compute(*decode_pipe, {&a, &b, &c},
                                    &pc, sizeof(pc), gx, p.M, 1, 1u << 2, work);
        }
    }

    struct QuantPush {
        uint32_t M;
        uint32_t N;
        uint32_t K;
        uint32_t b_dtype;
        float alpha;
        float beta;
        uint32_t ldc;
        uint32_t c_col_offset;
    } qpc{p.M, p.N, p.K, dt_code, p.alpha, p.beta, p.ldc, p.c_col_offset};
    const uint32_t gx = (p.N + 3u) / 4u;
    const uint32_t gy = (p.M + 3u) / 4u;
    return dispatch_compute(pipe_gemm_quant_, {&a, &b, &c, iq_lut_buf_.get()}, &qpc, sizeof(qpc), gx, gy, 1, 1u << 2, work);
}

Status VulkanDevice::op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
    HcOpsPush pc{0u, p.tokens, p.hidden_dim, p.hc_count, 0u, 0u, 0.0f};
    const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
    return dispatch_compute(pipe_hc_ops_, {&x, &x, &h, &h, &x}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
}

Status VulkanDevice::op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
    HcOpsPush pc{1u, p.tokens, p.hidden_dim, p.hc_count, p.add_one ? 1u : 0u, 0u, p.eps};
    return dispatch_compute(pipe_hc_ops_, {&h, &w, &n_out, &n_out, &h}, &pc, sizeof(pc), p.tokens * p.hc_count, 1u, 1u, 1u << 2);
}

Status VulkanDevice::op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) {
    if (p.tokens == 0u || p.hc_count == 0u) return Status::ok();
    const uint32_t in_stride = inj ? (p.low_rank + p.hc_count) : p.low_rank;
    if (in_stride == 0u) return Status::ok();
    HcOpsPush pc{2u, p.tokens, p.hidden_dim, p.hc_count, p.low_rank, inj ? 1u : 0u, 0.0f};
    const uint32_t total = p.tokens * in_stride;
    const uint32_t wmask = inj ? ((1u << 2) | (1u << 3)) : (1u << 2);
    return dispatch_compute(pipe_hc_ops_, {&lo_inj, &lo_inj, &lo, inj ? inj : &lo, &lo_inj}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, wmask);
}

Status VulkanDevice::op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
    HcOpsPush pc{3u, p.tokens, p.hidden_dim, p.hc_count, 0u, 0u, 0.0f};
    const uint32_t total = p.tokens * p.hidden_dim;
    return dispatch_compute(pipe_hc_ops_, {&n_in, &gate, &x_out, &x_out, &n_in}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
}

Status VulkanDevice::op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
    HcOpsPush pc{4u, p.tokens, p.hidden_dim, p.hc_count, 0u, 0u, 0.0f};
    const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
    return dispatch_compute(pipe_hc_ops_, {&y, &inj, &h, &h, &y}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
}

Status VulkanDevice::op_hc_read_fused(Stream& s, Buffer& h,
                        const Buffer* prev_y, const Buffer* prev_inj,
                        const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                        Buffer& x_out, Buffer& inj_out, const HcParams& p) {
    if (p.tokens == 0u || p.hidden_dim == 0u || p.hc_count == 0u) return Status::ok();
    const uint32_t HN = p.hc_count * p.hidden_dim;
    const bool dp4a_hc_ready = has_dp4a_q8_ && pipe_hc_down_inj_split_q8_0_dp4a_.pipeline != VK_NULL_HANDLE;
    const bool dp4a_prefill_ok = dp4a_hc_ready && p.tokens >= 4u &&
                                 HN >= 256u && (!has_wmma_f16_ || p.tokens <= 12u);
    const uint32_t max_fused_m = has_fp16_mrow_ ? 3u : 8u;
    if (!has_fast_sg_gemv_ || (!dp4a_prefill_ok && p.tokens > max_fused_m) ||
        p.down_inj_dtype != DType::Q8_0 || p.up_dtype != DType::Q8_0 ||
        (HN & 63u) != 0u || (p.low_rank & 63u) != 0u || p.low_rank == 0u) {
        return Status::unimplemented("vulkan op_hc_read_fused unsupported shape/dtype");
    }
    const std::size_t n_b  = static_cast<std::size_t>(p.tokens) * HN * sizeof(float);
    const std::size_t lo_b = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
    if (Status st = ensure_buf(hc_n_, n_b); !st) return st;
    if (Status st = ensure_buf(hc_lo_, lo_b); !st) return st;

    const bool has_prev = (prev_y != nullptr && prev_inj != nullptr);
    const bool dp4a_decode_ok = !dp4a_prefill_ok && dp4a_hc_ready && p.low_rank <= 2048u;
    const bool fused_norm_q8 = (dp4a_prefill_ok || dp4a_decode_ok) &&
                               pipe_hc_norm_q8_.pipeline != VK_NULL_HANDLE &&
                               (p.hidden_dim & 31u) == 0u;
    Status st = Status::ok();
    if (fused_norm_q8) {
        const std::size_t elems = static_cast<std::size_t>(p.tokens) * HN;
        const std::size_t slabs = elems >> 5u;
        if (!(st = ensure_buf(a_q8_buf_, elems))) return st;
        if (!(st = ensure_buf(a_q8_d_buf_, slabs * 2u * sizeof(float)))) return st;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            cached_a_q8_src_ = VK_NULL_HANDLE;
            cached_a_q8_elems_ = 0;
        }
        struct HcNormQ8Push { uint32_t tokens, H, hc, add_one, has_prev; float eps; } npc{
            p.tokens, p.hidden_dim, p.hc_count, p.add_one ? 1u : 0u, has_prev ? 1u : 0u, p.eps
        };
        const uint32_t wmask0 = (has_prev ? (1u << 2) : 0u) | (1u << 3) | (1u << 5) | (1u << 6);
        st = dispatch_compute(pipe_hc_norm_q8_,
                              {has_prev ? prev_y : &w_norm, &w_norm, &h, hc_n_.get(),
                               has_prev ? prev_inj : &w_norm, a_q8_buf_.get(), a_q8_d_buf_.get()},
                              &npc, sizeof(npc), p.tokens * p.hc_count, 1u, 1u, wmask0);
        if (!st) return st;
    } else {
        HcOpsPush opc{
            7u, p.tokens, p.hidden_dim, p.hc_count, p.add_one ? 1u : 0u, has_prev ? 1u : 0u, p.eps
        };
        const uint32_t wmask0 = has_prev ? ((1u << 2) | (1u << 3)) : (1u << 3);
        st = dispatch_compute(pipe_hc_ops_,
                              {has_prev ? prev_y : &w_norm, &w_norm, &h, hc_n_.get(), has_prev ? prev_inj : &w_norm},
                              &opc, sizeof(opc), p.tokens * p.hc_count, 1u, 1u, wmask0);
        if (!st) return st;
    }

    struct HcFusedPush { uint32_t M, H, hc, lr; } fpc{ p.tokens, p.hidden_dim, p.hc_count, p.low_rank };
    const uint32_t n_down = p.low_rank + p.hc_count;
    if (dp4a_prefill_ok) {
        // Prefill (M >= 4): reuse SPEC_M=16 DP4A Q8_0 GEMM for W_down_inj (skipping f32_to_q8_1 when fused_norm_q8),
        // quantize Lo once to Q8_1, then dispatch coalesced SLM DP4A up_mix (SPEC_M=4/8/12/16).
        const std::size_t li_b = static_cast<std::size_t>(p.tokens) * n_down * sizeof(float);
        if (!(st = ensure_buf(hc_lo_inj_, li_b))) return st;
        const GemmParams gp{.M = p.tokens, .N = n_down, .K = HN, .trans_b = true, .b_dtype = DType::Q8_0};
        if (fused_norm_q8) {
            const uint64_t work = static_cast<uint64_t>(gp.M) * gp.N * gp.K;
            if (!(st = dispatch_gemm_dp4a_prequant(w_down_inj, *hc_lo_inj_, gp, 3u, work))) return st;
        } else {
            if (!(st = op_gemm(s, *hc_n_, w_down_inj, *hc_lo_inj_, gp))) return st;
        }
        if (pipe_hc_split_gate_q8_.pipeline != VK_NULL_HANDLE) {
            const std::size_t lo_elems = static_cast<std::size_t>(p.tokens) * p.low_rank;
            const std::size_t lo_slabs = lo_elems >> 5u;
            if (!(st = ensure_buf(a_q8_buf_, lo_elems))) return st;
            if (!(st = ensure_buf(a_q8_d_buf_, lo_slabs * 2u * sizeof(float)))) return st;
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                cached_a_q8_src_ = VK_NULL_HANDLE;
                cached_a_q8_elems_ = 0;
            }
            struct HcSplitQ8Push { uint32_t tokens, lr, hc, pad0, pad1; float pad2; } spc{
                p.tokens, p.low_rank, p.hc_count, 0u, 0u, 0.0f
            };
            const uint32_t wmask_sg = (1u << 4) | (1u << 5) | (1u << 6);
            st = dispatch_compute(pipe_hc_split_gate_q8_,
                                  {hc_lo_inj_.get(), hc_lo_inj_.get(), hc_lo_inj_.get(), hc_lo_inj_.get(),
                                   &inj_out, a_q8_buf_.get(), a_q8_d_buf_.get()},
                                  &spc, sizeof(spc), p.tokens, 1u, 1u, wmask_sg);
            if (!st) return st;
        } else {
            if (!(st = op_hc_split_gate(s, *hc_lo_inj_, *hc_lo_, &inj_out, p))) return st;
            if (!(st = ensure_a_q8_1(*hc_lo_, static_cast<std::size_t>(p.tokens) * p.low_rank))) return st;
        }
        const uint32_t wg_y = moe_quant_wg_y();
        if (p.low_rank > 256u) {
            return dispatch_compute(pipe_hc_up_mix_q8_0_dp4a_tiled_,
                                    {a_q8_buf_.get(), a_q8_d_buf_.get(), &w_up, hc_n_.get(), &x_out},
                                    &fpc, sizeof(fpc), (p.tokens + 7u) / 8u,
                                    (p.hidden_dim + wg_y - 1u) / wg_y, 1u, 1u << 4);
        }
        static constexpr uint32_t kHcUpPreqM[4] = {4u, 8u, 12u, 16u};
        uint32_t best_i = 0u;
        uint32_t best_tiles = (p.tokens + kHcUpPreqM[0] - 1u) / kHcUpPreqM[0];
        for (uint32_t i = 1u; i < 4u; ++i) {
            const uint32_t tiles = (p.tokens + kHcUpPreqM[i] - 1u) / kHcUpPreqM[i];
            if (tiles < best_tiles) {
                best_tiles = tiles;
                best_i = i;
            }
        }
        return dispatch_compute(pipe_hc_up_mix_q8_0_dp4a_preq_[best_i],
                                {a_q8_buf_.get(), a_q8_d_buf_.get(), &w_up, hc_n_.get(), &x_out},
                                &fpc, sizeof(fpc), best_tiles,
                                (p.hidden_dim + wg_y - 1u) / wg_y, 1u, 1u << 4);
    }
    if (dp4a_decode_ok) {
        if (!fused_norm_q8) {
            if (Status qst = ensure_a_q8_1(*hc_n_, static_cast<std::size_t>(p.tokens) * HN); !qst) return qst;
        }
        const uint32_t wg_y = moe_quant_wg_y();
        const uint32_t rows_wg = wg_y * 2u;
        st = dispatch_compute(pipe_hc_down_inj_split_q8_0_dp4a_,
                              {a_q8_buf_.get(), a_q8_d_buf_.get(), &w_down_inj, hc_lo_.get(), &inj_out},
                              &fpc, sizeof(fpc), (n_down + rows_wg - 1u) / rows_wg, p.tokens, 1u, (1u << 3) | (1u << 4));
        if (!st) return st;
        return dispatch_compute(pipe_hc_up_mix_q8_0_dp4a_m1_,
                                {hc_lo_.get(), hc_lo_.get(), &w_up, hc_n_.get(), &x_out},
                                &fpc, sizeof(fpc), p.tokens, (p.hidden_dim + wg_y - 1u) / wg_y, 1u, 1u << 4);
    }
    st = dispatch_compute(pipe_hc_down_inj_split_q8_0_,
                          {hc_n_.get(), &w_down_inj, hc_lo_.get(), &inj_out},
                          &fpc, sizeof(fpc), (n_down + 7u) / 8u, p.tokens, 1u, (1u << 2) | (1u << 3));
    if (!st) return st;

    return dispatch_compute(pipe_hc_up_mix_q8_0_,
                            {hc_lo_.get(), &w_up, hc_n_.get(), &x_out},
                            &fpc, sizeof(fpc), (p.hidden_dim + 3u) / 4u, p.tokens, 1u, 1u << 3);
}

Status VulkanDevice::op_moe_fused_ffn(Stream&,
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
    (void)host_up_exps; (void)host_down_exps; (void)host_gate_exps;
    (void)cputail_slot_dev; (void)cputail_dseq; (void)cputail_hits;
    if (p.M == 0u || p.H == 0u || p.FF == 0u || p.num_experts == 0u || p.top_k == 0u) return Status::ok();
    const bool has_shexp = (shexp_gate != nullptr);
    const uint32_t max_sh_m = has_fp16_mrow_ ? 3u : 8u;
    const bool shexp_ok = !has_shexp || (
        p.M <= max_sh_m &&
        shexp_up != nullptr && shexp_down != nullptr && p.shexp_ff > 0u &&
        has_moe_quant_ &&
        is_quant_moe_dt(p.shexp_dtype, p.H, has_dp4a_q8_) &&
        is_quant_moe_dt(p.shexp_dtype, p.shexp_ff, has_dp4a_q8_) &&
        shexp_gate->size_bytes() < 0xFFFFFF00ULL &&
        shexp_up->size_bytes() < 0xFFFFFF00ULL &&
        shexp_down->size_bytes() < 0xFFFFFF00ULL);
    const bool common_ok = !p.non_gated && !p.sigmoid_gating && p.weights_scale == 1.0f &&
        (p.post_topk_expert_scale || p.preselected_topk || router_bias == nullptr) &&
        shexp_ok && expert_slot_map == nullptr &&
        p.num_experts <= 512u && p.top_k <= 16u;
    const bool nvfp4_moe_ok = common_ok && has_moe_nvfp4_ && !has_shexp &&
        p.gate_dtype == DType::NVFP4 && p.up_dtype == DType::NVFP4 && p.down_dtype == DType::NVFP4 &&
        (p.H & 63u) == 0u && (p.FF & 63u) == 0u;
    const bool quant_moe_ok = common_ok && has_moe_quant_ && !nvfp4_moe_ok &&
        is_quant_moe_dt(p.gate_dtype, p.H, has_dp4a_q8_) &&
        is_quant_moe_dt(p.up_dtype, p.H, has_dp4a_q8_) &&
        is_quant_moe_dt(p.down_dtype, p.FF, has_dp4a_q8_) &&
        gate_exps.size_bytes() < 0xFFFFFF00ULL &&
        up_exps.size_bytes() < 0xFFFFFF00ULL &&
        down_exps.size_bytes() < 0xFFFFFF00ULL;
    if (!nvfp4_moe_ok && !quant_moe_ok) {
        return Status::unimplemented("vulkan op_moe_fused_ffn supports NVFP4/GGUF quantized gated MoE (E<=512, K<=16)");
    }
    if (p.preselected_topk && router_bias == nullptr) {
        return Status::invalid_argument("vulkan op_moe_fused_ffn preselected_topk requires top_weights in router_bias");
    }
    if (p.preselected_topk && p.ep_count > 0u) {
        return Status::unimplemented("vulkan op_moe_fused_ffn preselected_topk with ep_count requires pre-remapped IDs");
    }

    const Buffer* top_ids_buf = &router_logits;
    const Buffer* top_w_buf   = router_bias;
    if (!p.preselected_topk) {
        const std::size_t ids_b = static_cast<std::size_t>(p.M) * p.top_k * sizeof(int32_t);
        const std::size_t w_b   = static_cast<std::size_t>(p.M) * p.top_k * sizeof(float);
        if (Status st = ensure_buf(moe_top_ids_, ids_b); !st) return st;
        if (Status st = ensure_buf(moe_top_w_, w_b); !st) return st;
        struct TopKPush { uint32_t M, E, top_k, norm_topk, post_scale, ep_start, ep_count; } tpc{
            p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u,
            (p.post_topk_expert_scale && router_bias != nullptr) ? 1u : 0u,
            p.ep_start, p.ep_count
        };
        const Buffer* ps_buf = (p.post_topk_expert_scale && router_bias != nullptr) ? router_bias : &router_logits;
        Status st = dispatch_compute(pipe_moe_topk_softmax_,
                                     {&router_logits, ps_buf, moe_top_ids_.get(), moe_top_w_.get()},
                                     &tpc, sizeof(tpc), p.M, 1u, 1u, (1u << 2) | (1u << 3));
        if (!st) return st;
        top_ids_buf = moe_top_ids_.get();
        top_w_buf   = moe_top_w_.get();
    }

    static const bool disable_moe_group = env_flag_enabled("SI_VK_DISABLE_MOE_GROUP");
    if (nvfp4_moe_ok) {
        const bool use_nvfp4_wmma = !disable_moe_group && has_moe_nvfp4_wmma_ && (p.M >= 16u);
        if (use_nvfp4_wmma) {
            const std::size_t total_slots = static_cast<std::size_t>(p.M) * p.top_k;
            if (Status st = ensure_a_f16(x, static_cast<std::size_t>(p.M) * p.H); !st) return st;
            if (Status st = ensure_buf(moe_slot_list_, total_slots * sizeof(uint32_t)); !st) return st;
            if (Status st = ensure_buf(moe_task_buf_, total_slots * 3u * sizeof(uint32_t)); !st) return st;
            if (Status st = ensure_buf(moe_indirect_buf_, 6u * sizeof(uint32_t)); !st) return st;
            if (Status st = ensure_buf(moe_act_f16_, total_slots * p.FF * sizeof(uint16_t)); !st) return st;
            if (Status st = ensure_buf(moe_tmp_out_, total_slots * p.H * sizeof(float)); !st) return st;

            struct GrpPush { uint32_t M, E, top_k, gx_gu, gx_dn; } grp_pc{
                p.M, p.num_experts, p.top_k, (p.FF + 63u) / 64u, (p.H + 63u) / 64u
            };
            if (Status st = dispatch_compute(pipe_moe_group_experts_32_,
                                             {top_ids_buf, moe_slot_list_.get(), moe_task_buf_.get(), moe_indirect_buf_.get()},
                                             &grp_pc, sizeof(grp_pc), 1u, 1u, 1u, (1u << 1) | (1u << 2) | (1u << 3)); !st) {
                return st;
            }
            struct WmmaGuPush { uint32_t H, FF, top_k, use_gelu; } wgpc{
                p.H, p.FF, p.top_k, p.gelu ? 1u : 0u
            };
            if (Status st = dispatch_compute(pipe_moe_gu_grp_nvfp4_wmma_,
                                             {a_f16_buf_.get(), moe_slot_list_.get(), moe_task_buf_.get(),
                                              &gate_exps, &up_exps, moe_act_f16_.get()},
                                             &wgpc, sizeof(wgpc), 0u, 0u, 0u, 1u << 5, 0u,
                                             moe_indirect_buf_.get(), 0u); !st) {
                return st;
            }
            struct WmmaDnPush { uint32_t H, FF, top_k, pad0; } wdpc{ p.H, p.FF, p.top_k, 0u };
            if (Status st = dispatch_compute(pipe_moe_dn_grp_nvfp4_wmma_,
                                             {moe_act_f16_.get(), moe_slot_list_.get(), moe_task_buf_.get(),
                                              top_w_buf, &down_exps, moe_tmp_out_.get()},
                                             &wdpc, sizeof(wdpc), 0u, 0u, 0u, 1u << 5, 0u,
                                             moe_indirect_buf_.get(), 3u * sizeof(uint32_t)); !st) {
                return st;
            }
            const uint32_t H4 = p.H >> 2u;
            struct RedPush { uint32_t M, H4, top_k, accumulate; } rpc{
                p.M, H4, p.top_k, p.accumulate_out ? 1u : 0u
            };
            return dispatch_compute(pipe_moe_reduce_slots_,
                                    {top_ids_buf, moe_tmp_out_.get(), &out},
                                    &rpc, sizeof(rpc), (p.M * H4 + 255u) / 256u, 1u, 1u, 1u << 2);
        }
        const std::size_t act_b = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
        if (Status st = ensure_buf(moe_act_, act_b); !st) return st;
        struct GuPush { uint32_t M, H, FF, top_k, use_gelu; } gpc{
            p.M, p.H, p.FF, p.top_k, p.gelu ? 1u : 0u
        };
        Status st = dispatch_compute(pipe_moe_gate_up_act_nvfp4_,
                                     {&x, top_ids_buf, &gate_exps, &up_exps, moe_act_.get()},
                                     &gpc, sizeof(gpc), (p.FF + 7u) / 8u, p.top_k, p.M, 1u << 4);
        if (!st) return st;

        struct DnPush { uint32_t M, H, FF, top_k, accumulate; } dpc{
            p.M, p.H, p.FF, p.top_k, p.accumulate_out ? 1u : 0u
        };
        return dispatch_compute(pipe_moe_down_reduce_nvfp4_,
                                {moe_act_.get(), top_ids_buf, top_w_buf, &down_exps, &out},
                                &dpc, sizeof(dpc), (p.H + 7u) / 8u, p.M, 1u, 1u << 4);
    }

    const std::size_t act_b = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
    if (Status st = ensure_buf(moe_act_, act_b); !st) return st;

    const uint32_t g_dt = shader_dtype_code(p.gate_dtype);
    const uint32_t u_dt = shader_dtype_code(p.up_dtype);
    const uint32_t d_dt = shader_dtype_code(p.down_dtype);
    const bool use_dp4a_gu = has_dp4a_q8_ && is_quant_moe_dt(p.gate_dtype, p.H, true) && is_quant_moe_dt(p.up_dtype, p.H, true);
    const bool use_dp4a_dn = has_dp4a_q8_ && is_quant_moe_dt(p.down_dtype, p.FF, true);
    const bool use_dp4a_sh = has_shexp && has_dp4a_q8_ &&
                             is_quant_moe_dt(p.shexp_dtype, p.H, true) && is_quant_moe_dt(p.shexp_dtype, p.shexp_ff, true);
    const bool use_grouped_dp4a = !disable_moe_group && has_moe_grouped_ && use_dp4a_gu && use_dp4a_dn && (p.M >= 4u);

    Status st = Status::ok();
    if (use_dp4a_gu || use_dp4a_sh) {
        if (!(st = ensure_a_q8_1(x, static_cast<std::size_t>(p.M) * p.H))) return st;
    }
    if (!(st = dispatch_moe_routed_gate_up(x, top_ids_buf, gate_exps, up_exps, p, g_dt, u_dt,
                                           use_dp4a_gu, use_grouped_dp4a))) {
        return st;
    }
    const uint32_t sh_dt = has_shexp ? shader_dtype_code(p.shexp_dtype) : 0u;
    if (has_shexp) {
        // Overlap shared-expert gate-scalar + gate/up/act with routed MoE gate/up (zero hazard on x!).
        if (!(st = dispatch_moe_shexp_gate_up(x, shexp_gate, shexp_up, shexp_gate_inp, p, sh_dt, use_dp4a_sh))) {
            return st;
        }
    }
    if (!(st = dispatch_moe_routed_down(top_ids_buf, top_w_buf, down_exps, out, p, d_dt,
                                        use_dp4a_dn, use_grouped_dp4a))) {
        return st;
    }
    if (!has_shexp) return Status::ok();
    return dispatch_moe_shexp_down(shexp_down, out, p, sh_dt, use_dp4a_sh);
}

Status VulkanDevice::dispatch_moe_routed_gate_up(const Buffer& x, const Buffer* top_ids_buf,
                                                 const Buffer& gate_exps, const Buffer& up_exps,
                                                 const MoeFusedParams& p, uint32_t g_dt, uint32_t u_dt,
                                                 bool use_dp4a_gu, bool use_grouped_dp4a) {
    const uint32_t moe_rows_wg = moe_quant_wg_y() * 2u;
    if (use_grouped_dp4a) {
        const std::size_t total_slots = static_cast<std::size_t>(p.M) * p.top_k;
        if (Status est = ensure_buf(moe_slot_list_, total_slots * sizeof(uint32_t)); !est) return est;
        if (Status est = ensure_buf(moe_task_buf_, total_slots * 10u * sizeof(uint32_t)); !est) return est;
        if (Status est = ensure_buf(moe_indirect_buf_, 6u * sizeof(uint32_t)); !est) return est;
        const uint32_t gx_gu = (p.FF + moe_rows_wg - 1u) / moe_rows_wg;
        const uint32_t gx_dn = (p.H + moe_rows_wg - 1u) / moe_rows_wg;
        struct GrpPush { uint32_t M, E, top_k, gx_gu, gx_dn; } grp_pc{
            p.M, p.num_experts, p.top_k, gx_gu, gx_dn
        };
        if (Status st = dispatch_compute(pipe_moe_group_experts_,
                                         {top_ids_buf, moe_slot_list_.get(), moe_task_buf_.get(), moe_indirect_buf_.get()},
                                         &grp_pc, sizeof(grp_pc), 1u, 1u, 1u, (1u << 1) | (1u << 2) | (1u << 3)); !st) {
            return st;
        }
        auto gu_pipe_or = get_or_create_moe_gu_grp_dp4a_pipe(g_dt, u_dt);
        if (!gu_pipe_or) return gu_pipe_or.status();
        struct GrpGuPush { uint32_t H, FF, top_k, gate_dt, up_dt, use_gelu, M; } ggpc{
            p.H, p.FF, p.top_k, g_dt, u_dt, p.gelu ? 1u : 0u, p.M
        };
        return dispatch_compute(**gu_pipe_or,
                                {a_q8_buf_.get(), a_q8_d_buf_.get(), moe_task_buf_.get(), &gate_exps, &up_exps,
                                 moe_act_.get(), iq_lut_buf_.get()},
                                &ggpc, sizeof(ggpc), 0u, 0u, 0u, 1u << 5, 0u, moe_indirect_buf_.get(), 0u);
    }
    MoeQGuPush qgpc{p.M, p.H, p.FF, p.top_k, g_dt, u_dt, p.gelu ? 1u : 0u};
    const uint32_t gx = (p.FF + moe_rows_wg - 1u) / moe_rows_wg;
    if (use_dp4a_gu) {
        auto gu_pipe_or = get_or_create_moe_gu_dp4a_pipe(g_dt, u_dt);
        if (!gu_pipe_or) return gu_pipe_or.status();
        return dispatch_compute(**gu_pipe_or,
                                {a_q8_buf_.get(), a_q8_d_buf_.get(), top_ids_buf, &gate_exps, &up_exps,
                                 moe_act_.get(), iq_lut_buf_.get()},
                                &qgpc, sizeof(qgpc), gx, p.top_k, p.M, 1u << 5);
    }
    auto gu_pipe_or = get_or_create_moe_gu_pipe(g_dt, u_dt);
    if (!gu_pipe_or) return gu_pipe_or.status();
    return dispatch_compute(**gu_pipe_or,
                            {&x, top_ids_buf, &gate_exps, &up_exps, moe_act_.get(), iq_lut_buf_.get()},
                            &qgpc, sizeof(qgpc), gx, p.top_k, p.M, 1u << 4);
}

Status VulkanDevice::dispatch_moe_routed_down(const Buffer* top_ids_buf, const Buffer* top_w_buf,
                                              const Buffer& down_exps, Buffer& out,
                                              const MoeFusedParams& p, uint32_t d_dt,
                                              bool use_dp4a_dn, bool use_grouped_dp4a) {
    const uint32_t moe_rows_wg = moe_quant_wg_y() * 2u;
    if (use_grouped_dp4a) {
        const std::size_t act_elems = static_cast<std::size_t>(p.M) * p.top_k * p.FF;
        const std::size_t tmp_bytes = static_cast<std::size_t>(p.M) * p.top_k * p.H * sizeof(float);
        if (Status qst = quantize_buf_q8_1(*moe_act_, act_elems, moe_act_q8_, moe_act_d_); !qst) return qst;
        if (Status est = ensure_buf(moe_tmp_out_, tmp_bytes); !est) return est;
        auto dn_pipe_or = get_or_create_moe_dn_grp_dp4a_pipe(d_dt);
        if (!dn_pipe_or) return dn_pipe_or.status();
        struct GrpDnPush { uint32_t H, FF, down_dt, total_slots; } gdpc{
            p.H, p.FF, d_dt, static_cast<uint32_t>(p.M * p.top_k)
        };
        if (Status st = dispatch_compute(**dn_pipe_or,
                                         {moe_act_q8_.get(), moe_act_d_.get(), moe_task_buf_.get(), top_w_buf, &down_exps,
                                          moe_tmp_out_.get(), iq_lut_buf_.get()},
                                         &gdpc, sizeof(gdpc), 0u, 0u, 0u, 1u << 5, 0u,
                                         moe_indirect_buf_.get(), 3u * sizeof(uint32_t)); !st) {
            return st;
        }
        const uint32_t H4 = p.H >> 2u;
        struct RedPush { uint32_t M, H4, top_k, accumulate; } rpc{
            p.M, H4, p.top_k, p.accumulate_out ? 1u : 0u
        };
        return dispatch_compute(pipe_moe_reduce_slots_,
                                {top_ids_buf, moe_tmp_out_.get(), &out},
                                &rpc, sizeof(rpc), (p.M * H4 + 255u) / 256u, 1u, 1u, 1u << 2);
    }
    MoeQDnPush qdpc{p.M, p.H, p.FF, p.top_k, d_dt, p.accumulate_out ? 1u : 0u};
    const uint32_t gx = (p.H + moe_rows_wg - 1u) / moe_rows_wg;
    if (use_dp4a_dn) {
        const std::size_t act_elems = static_cast<std::size_t>(p.M) * p.top_k * p.FF;
        if (Status qst = quantize_buf_q8_1(*moe_act_, act_elems, moe_act_q8_, moe_act_d_); !qst) return qst;
        auto dn_pipe_or = get_or_create_moe_dn_dp4a_pipe(d_dt);
        if (!dn_pipe_or) return dn_pipe_or.status();
        return dispatch_compute(**dn_pipe_or,
                                {moe_act_q8_.get(), moe_act_d_.get(), top_ids_buf, top_w_buf, &down_exps,
                                 &out, iq_lut_buf_.get()},
                                &qdpc, sizeof(qdpc), gx, p.M, 1u, 1u << 5);
    }
    auto dn_pipe_or = get_or_create_moe_dn_pipe(d_dt);
    if (!dn_pipe_or) return dn_pipe_or.status();
    return dispatch_compute(**dn_pipe_or,
                            {moe_act_.get(), top_ids_buf, top_w_buf, &down_exps, &out, iq_lut_buf_.get()},
                            &qdpc, sizeof(qdpc), gx, p.M, 1u, 1u << 4);
}

Status VulkanDevice::dispatch_moe_shexp_gate_up(const Buffer& x, const Buffer* shexp_gate,
                                                const Buffer* shexp_up, const Buffer* shexp_gate_inp,
                                                const MoeFusedParams& p, uint32_t sh_dt, bool use_dp4a_sh) {
    const std::size_t sh_meta_b = static_cast<std::size_t>(p.M) * sizeof(float);
    const std::size_t sh_act_b  = static_cast<std::size_t>(p.M) * p.shexp_ff * sizeof(float);
    if (Status est = ensure_buf(shexp_top_ids_, sh_meta_b); !est) return est;
    if (Status est = ensure_buf(shexp_top_w_, sh_meta_b); !est) return est;
    if (Status est = ensure_buf(shexp_act_, sh_act_b); !est) return est;

    HcOpsPush sgpc{8u, p.M, p.H, 0u, 0u, shexp_gate_inp ? 1u : 0u, 0.0f};
    if (Status st = dispatch_compute(pipe_hc_ops_,
                                     {&x, shexp_gate_inp ? shexp_gate_inp : &x, shexp_top_w_.get(), shexp_top_ids_.get(), &x},
                                     &sgpc, sizeof(sgpc), p.M, 1u, 1u, (1u << 2) | (1u << 3)); !st) {
        return st;
    }

    const uint32_t moe_rows_wg = moe_quant_wg_y() * 2u;
    const uint32_t gx = (p.shexp_ff + moe_rows_wg - 1u) / moe_rows_wg;
    if (use_dp4a_sh) {
        auto sh_gu_or = get_or_create_moe_gu_dp4a_pipe(sh_dt, sh_dt);
        if (!sh_gu_or) return sh_gu_or.status();
        MoeQGuPush sh_qgpc{p.M, p.H, p.shexp_ff, 1u, sh_dt, sh_dt, p.gelu ? 1u : 0u};
        return dispatch_compute(**sh_gu_or,
                                {a_q8_buf_.get(), a_q8_d_buf_.get(), shexp_top_ids_.get(), shexp_gate, shexp_up,
                                 shexp_act_.get(), iq_lut_buf_.get()},
                                &sh_qgpc, sizeof(sh_qgpc), gx, 1u, p.M, 1u << 5);
    }
    if (p.M == 1u && p.shexp_dtype == DType::Q8_0 && (p.H & 63u) == 0u) {
        struct Push { uint32_t N, K, use_gelu; } fgu{p.shexp_ff, p.H, p.gelu ? 1u : 0u};
        return dispatch_compute(pipe_gate_up_silu_q8_0_, {&x, shexp_gate, shexp_up, shexp_act_.get()},
                                &fgu, sizeof(fgu), (p.shexp_ff + 3u) / 4u, 1u, 1u, 1u << 3);
    }
    if (p.M == 1u && p.shexp_dtype == DType::Q4_K && (p.H & 255u) == 0u) {
        struct Push { uint32_t N, K, use_gelu; } fgu{p.shexp_ff, p.H, p.gelu ? 1u : 0u};
        return dispatch_compute(pipe_gate_up_silu_q4_k_, {&x, shexp_gate, shexp_up, shexp_act_.get()},
                                &fgu, sizeof(fgu), (p.shexp_ff + 3u) / 4u, 1u, 1u, 1u << 3);
    }
    auto sh_gu_or = get_or_create_moe_gu_pipe(sh_dt, sh_dt);
    if (!sh_gu_or) return sh_gu_or.status();
    MoeQGuPush sh_qgpc{p.M, p.H, p.shexp_ff, 1u, sh_dt, sh_dt, p.gelu ? 1u : 0u};
    return dispatch_compute(**sh_gu_or,
                            {&x, shexp_top_ids_.get(), shexp_gate, shexp_up, shexp_act_.get(), iq_lut_buf_.get()},
                            &sh_qgpc, sizeof(sh_qgpc), gx, 1u, p.M, 1u << 4);
}

Status VulkanDevice::dispatch_moe_shexp_down(const Buffer* shexp_down, Buffer& out,
                                             const MoeFusedParams& p, uint32_t sh_dt, bool use_dp4a_sh) {
    const uint32_t moe_rows_wg = moe_quant_wg_y() * 2u;
    const uint32_t gx = (p.H + moe_rows_wg - 1u) / moe_rows_wg;
    MoeQDnPush sh_qdpc{p.M, p.H, p.shexp_ff, 1u, sh_dt, 1u};
    if (use_dp4a_sh) {
        const std::size_t sh_elems = static_cast<std::size_t>(p.M) * p.shexp_ff;
        if (Status qst = quantize_buf_q8_1(*shexp_act_, sh_elems, moe_act_q8_, moe_act_d_); !qst) return qst;
        auto sh_dn_or = get_or_create_moe_dn_dp4a_pipe(sh_dt);
        if (!sh_dn_or) return sh_dn_or.status();
        return dispatch_compute(**sh_dn_or,
                                {moe_act_q8_.get(), moe_act_d_.get(), shexp_top_ids_.get(), shexp_top_w_.get(),
                                 shexp_down, &out, iq_lut_buf_.get()},
                                &sh_qdpc, sizeof(sh_qdpc), gx, p.M, 1u, 1u << 5);
    }
    auto sh_dn_or = get_or_create_moe_dn_pipe(sh_dt);
    if (!sh_dn_or) return sh_dn_or.status();
    return dispatch_compute(**sh_dn_or,
                            {shexp_act_.get(), shexp_top_ids_.get(), shexp_top_w_.get(), shexp_down, &out, iq_lut_buf_.get()},
                            &sh_qdpc, sizeof(sh_qdpc), gx, p.M, 1u, 1u << 4);
}

Status VulkanDevice::quantize_buf_q8_1(const Buffer& src, std::size_t elems, BufferPtr& q8_buf, BufferPtr& d_buf) {
    const std::size_t slabs = elems >> 5u;
    if (Status st = ensure_buf(q8_buf, elems); !st) return st;
    if (Status st = ensure_buf(d_buf, slabs * 2u * sizeof(float)); !st) return st;
    struct QPush { uint32_t num_slabs; } qpc{static_cast<uint32_t>(slabs)};
    const uint32_t qgx = (qpc.num_slabs + 7u) / 8u;
    return dispatch_compute(pipe_f32_to_q8_1_, {&src, q8_buf.get(), d_buf.get()},
                            &qpc, sizeof(qpc), qgx, 1, 1, (1u << 1) | (1u << 2));
}

Status VulkanDevice::dispatch_gemm_dp4a_prequant(const Buffer& b, Buffer& c, const GemmParams& p,
                                   uint32_t dt_code, uint64_t work) {
    GemmPush pc{p.M, p.N, p.K, dt_code, p.alpha, p.beta};
    const uint32_t rows_wg = moe_quant_wg_y() * 2u;
    const uint32_t gx = (p.N + rows_wg - 1u) / rows_wg;
    // Index into kDp4aM[8] = {1, 4, 5, 6, 7, 8, 12, 16}; Q8_0 coalesced uses 0-spill SPEC_M=16 for M > 12:
    const bool use_m16 = (p.b_dtype == DType::Q8_0 && p.M > 12u);
    const uint32_t di = (p.M < 4u) ? 0u : ((p.M <= 8u) ? (p.M - 3u) : (use_m16 ? 7u : 6u));
    const uint32_t gy = (p.M < 4u) ? p.M : (use_m16 ? ((p.M + 15u) / 16u) : ((p.M <= 12u) ? 1u : ((p.M + 11u) / 12u)));
    const PipelineBundle* family =
        (p.b_dtype == DType::Q8_0) ? pipe_gemm_quant_q8_0_dp4a_ :
        (p.b_dtype == DType::Q4_K) ? pipe_gemm_quant_q4_k_dp4a_ :
        (p.b_dtype == DType::Q5_K) ? pipe_gemm_quant_q5_k_dp4a_ : pipe_gemm_quant_q6_k_dp4a_;
    return dispatch_compute(family[di], {a_q8_buf_.get(), a_q8_d_buf_.get(), &b, &c},
                            &pc, sizeof(pc), gy, gx, 1, 1u << 3, work);
}

Status VulkanDevice::ensure_a_f16(const Buffer& a, std::size_t elems) {
    const std::size_t f16_bytes = elems * sizeof(uint16_t);
    if (!a_f16_buf_ || a_f16_buf_->size_bytes() < f16_bytes) {
        if (Status st = ensure_buf(a_f16_buf_, f16_bytes); !st) return st;
        std::lock_guard<std::mutex> lock(queue_mutex_);
        cached_a_f16_src_ = VK_NULL_HANDLE;
        cached_a_f16_elems_ = 0;
    }
    const auto* av = dynamic_cast<const VulkanBuffer*>(&a);
    const VkBuffer vk_a = av ? av->vk_buffer() : VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (vk_a != VK_NULL_HANDLE && cached_a_f16_src_ == vk_a && cached_a_f16_elems_ == elems) {
            return Status::ok();
        }
    }
    struct ConvPush { uint32_t count4; } cpc{static_cast<uint32_t>(elems >> 2u)};
    const uint32_t cgx = (cpc.count4 + 255u) / 256u;
    if (Status cst = dispatch_compute(pipe_f32_to_f16_, {&a, a_f16_buf_.get()}, &cpc, sizeof(cpc), cgx, 1, 1, 1u << 1); !cst) {
        return cst;
    }
    std::lock_guard<std::mutex> lock(queue_mutex_);
    cached_a_f16_src_ = vk_a;
    cached_a_f16_elems_ = elems;
    return Status::ok();
}

Status VulkanDevice::ensure_a_q8_1(const Buffer& a, std::size_t elems) {
    const std::size_t slabs = elems >> 5u;
    const std::size_t d_bytes = slabs * 2u * sizeof(float);
    if (!a_q8_buf_ || a_q8_buf_->size_bytes() < elems ||
        !a_q8_d_buf_ || a_q8_d_buf_->size_bytes() < d_bytes) {
        if (Status st = ensure_buf(a_q8_buf_, elems); !st) return st;
        if (Status st = ensure_buf(a_q8_d_buf_, d_bytes); !st) return st;
        std::lock_guard<std::mutex> lock(queue_mutex_);
        cached_a_q8_src_ = VK_NULL_HANDLE;
        cached_a_q8_elems_ = 0;
    }
    const auto* av = dynamic_cast<const VulkanBuffer*>(&a);
    const VkBuffer vk_a = av ? av->vk_buffer() : VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (vk_a != VK_NULL_HANDLE && cached_a_q8_src_ == vk_a && cached_a_q8_elems_ == elems) {
            return Status::ok();
        }
    }
    if (Status qst = quantize_buf_q8_1(a, elems, a_q8_buf_, a_q8_d_buf_); !qst) return qst;
    std::lock_guard<std::mutex> lock(queue_mutex_);
    cached_a_q8_src_ = vk_a;
    cached_a_q8_elems_ = elems;
    return Status::ok();
}

Status VulkanDevice::ensure_a_w8a8(const Buffer& a, uint32_t M, uint32_t K,
                                   W8A8ActMode mode, float static_scale, uint32_t policy_id) {
    const std::size_t q_bytes = static_cast<std::size_t>(M) * K;
    const std::size_t s_bytes = static_cast<std::size_t>(M) * sizeof(float);
    uint32_t sbits = 0u;
    std::memcpy(&sbits, &static_scale, sizeof(sbits));

    if (!a_w8a8_buf_ || a_w8a8_buf_->size_bytes() < q_bytes ||
        !a_w8a8_s_buf_ || a_w8a8_s_buf_->size_bytes() < s_bytes) {
        if (Status st = ensure_buf(a_w8a8_buf_, q_bytes); !st) return st;
        if (Status st = ensure_buf(a_w8a8_s_buf_, s_bytes); !st) return st;
        std::lock_guard<std::mutex> lock(queue_mutex_);
        cached_a_w8a8_src_ = VK_NULL_HANDLE;
    }
    const auto* av = dynamic_cast<const VulkanBuffer*>(&a);
    const VkBuffer vk_a = av ? av->vk_buffer() : VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (vk_a != VK_NULL_HANDLE && cached_a_w8a8_src_ == vk_a &&
            cached_a_w8a8_m_ == M && cached_a_w8a8_k_ == K &&
            cached_a_w8a8_mode_ == mode && cached_a_w8a8_policy_ == policy_id &&
            cached_a_w8a8_sbits_ == sbits) {
            return Status::ok();
        }
    }
    struct QPush { uint32_t M, K, mode; float static_scale; } qpc{
        M, K, static_cast<uint32_t>(mode), static_scale
    };
    if (Status qst = dispatch_compute(pipe_f32_to_w8a8_i8_,
                                      {&a, a_w8a8_buf_.get(), a_w8a8_s_buf_.get()},
                                      &qpc, sizeof(qpc), M, 1, 1, (1u << 1) | (1u << 2)); !qst) {
        return qst;
    }
    std::lock_guard<std::mutex> lock(queue_mutex_);
    cached_a_w8a8_src_ = vk_a;
    cached_a_w8a8_m_ = M;
    cached_a_w8a8_k_ = K;
    cached_a_w8a8_mode_ = mode;
    cached_a_w8a8_policy_ = policy_id;
    cached_a_w8a8_sbits_ = sbits;
    return Status::ok();
}

} // namespace si::vk
