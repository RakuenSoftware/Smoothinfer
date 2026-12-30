#include "cuda_device.h"
#include "../common/attn_gpu_kernels.h"
#include "../common/dflash2_gpu_kernels.h"
#include "../common/inkling2_gpu_kernels.h"

namespace si::cuda {

namespace {
inline int sm120_fp4_attn_mode() {
    static const int mode = []() -> int {
        const char* v = std::getenv("SI_CUDA_FA2_SM120_FP4_MODE");
        if (!v || !*v) return -1;
        if (v[0] == '0') return 0;
        if (v[0] == '1') return 1;
        if (v[0] == '2') return 2;
        if (v[0] == '3') return 3;
        return -1;
    }();
    return mode;
}

inline uint32_t sm120_fp4_br(uint32_t hd, uint32_t dt, bool hq) {
    if (hd == 512u) return 32u; // kDWarps=4
    return 128u; // kDWarps=1 for HD=64/128/256 (s_K/s_VT union fits 15-bit Q!) // kDWarps=1 -> max KV reuse & 0 cross-warp syncs
}

inline std::size_t sm120_fp4_total_smem(uint32_t hd, uint32_t dt, bool hq) {
    const uint32_t br = sm120_fp4_br(hd, dt, hq);
    const uint32_t d_warps = 128u / br;
    const uint32_t qp = hq ? 2u : 1u;
    const std::size_t q_b = (dt == 9u)
        ? (static_cast<std::size_t>(qp) * br * (hd + 16u))
        : (static_cast<std::size_t>(qp) * br * ((hd >> 3u) + 1u) * sizeof(uint32_t));
    const std::size_t k_b = (dt == 9u)
        ? (static_cast<std::size_t>(64u) * (hd + 16u))
        : (static_cast<std::size_t>(64u) * ((hd >> 3u) + 1u) * sizeof(uint32_t));
    const std::size_t k_reg_b = (d_warps > 1u && k_b < 16384u) ? std::size_t{16384u} : k_b;
    const std::size_t vt_b = static_cast<std::size_t>(hd) * 9u * sizeof(uint32_t);
    const std::size_t dyn_b = (hd == 128u || hd == 256u)
        ? (((q_b + 15u) & ~std::size_t{15u}) + std::max(k_reg_b, vt_b))
        : (((q_b + k_reg_b + 15u) & ~std::size_t{15u}) + vt_b);
    const uint32_t nblk16 = hd >> 4u;
    const uint32_t vsc_w = (nblk16 + 3u) >> 2u;
    const std::size_t static_b =
        static_cast<std::size_t>(br) * 4u +
        ((dt == 5u) ? (static_cast<std::size_t>((hq ? 2u : 1u) * br + 64u) * vsc_w * 4u) : 12u) +
        ((dt == 9u) ? (64u * (hd >> 5u) * 4u) : 256u) +
        static_cast<std::size_t>(nblk16) * 64u * 4u + 256u;
    return dyn_b + static_b;
}
} // namespace

void launch_fa2_sm120_fp4(
    cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt, uint32_t g_pack,
    bool split_k, bool hi_prec_q, int p_levels,
    uint32_t num_splits, float* partial_o, float* partial_ml, const uint32_t* pos_ptr);

void CudaDevice::init_attn_runtime() {
    prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_qk_norm_rope));
}

Status CudaDevice::op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                       const Buffer* q_norm_w, const Buffer* k_norm_w,
                       const QkNormRopeParams& p) {
    q8_preq_invalidate(q); q8_preq_invalidate(k);
    if (p.tokens == 0 || p.head_dim == 0 || (p.n_q_heads + p.n_kv_heads) == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                           (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                           (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                           (p.rope_proportional ? 128u : 0u);
    dim3 grd(p.tokens, p.n_q_heads + p.n_kv_heads);
    si::gpu::k_qk_norm_rope<<<grd, 64u, 0, stream_->handle()>>>(
        static_cast<float*>(q.native_handle()),
        static_cast<float*>(k.native_handle()),
        q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
        k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
        p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
        p.rope_dim, capturing_graph_ ? d_pos_ : nullptr);
    return check_launch();
}

Status CudaDevice::op_qk_norm_rope_kv_store(Stream&, Buffer& q,
                                const Buffer& k_src, const Buffer& v_src,
                                const Buffer* q_norm_w, const Buffer* k_norm_w,
                                Buffer& k_dst, Buffer& v_dst,
                                const QkNormRopeParams& p, KVDType kv_dtype) {
    q8_preq_invalidate(q);
    const uint32_t dt = static_cast<uint32_t>(kv_dtype);
    if (p.tokens == 0u || p.head_dim == 0u || p.head_dim > 512u || (p.head_dim & 1u) != 0u ||
        (dt != 0u && dt != 1u && dt != 2u && (dt < 5u || dt > 9u))) {
        return Status::unimplemented("cuda op_qk_norm_rope_kv_store: unsupported kv_dtype/head_dim");
    }
    cudaSetDevice(dev_id_);
    const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                           (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                           (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                           (p.v_norm ? 64u : 0u) | (p.rope_proportional ? 128u : 0u);
    dim3 grd(p.tokens, p.n_q_heads + 2u * p.n_kv_heads);
    si::gpu::si_launch_pdl(has_pdl_ && p.tokens == 1u, grd, dim3(64u), stream_->handle(),
        si::gpu::k_qk_norm_rope_kv_store,
        static_cast<float*>(q.native_handle()),
        static_cast<const float*>(k_src.native_handle()),
        static_cast<const float*>(v_src.native_handle()),
        q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
        k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
        static_cast<uint32_t*>(k_dst.native_handle()),
        static_cast<uint32_t*>(v_dst.native_handle()),
        p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
        p.rope_dim, dt, capturing_graph_ ? d_pos_ : nullptr);
    return check_launch();
}

Status CudaDevice::op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                   Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) {
    if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    dim3 grd(p.seq_q * p.n_kv_heads, 2u);
    si::gpu::k_kv_store<<<grd, 64u, 0, stream_->handle()>>>(
        static_cast<const float*>(k_src.native_handle()),
        static_cast<const float*>(v_src.native_handle()),
        static_cast<uint32_t*>(k_dst.native_handle()),
        static_cast<uint32_t*>(v_dst.native_handle()),
        p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype),
        capturing_graph_ ? d_pos_ : nullptr);
    return check_launch();
}

Status CudaDevice::op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                    Buffer& out, const AttentionParams& p) {
    q8_preq_invalidate(out);
    if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
        return Status::ok();
    }
    const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
    const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 7, p.seq_q == prof_m_);

    if (p.seq_q >= 1u && p.seq_q <= 16u) {
        // Split-K Multi-Q INT8 Tensor Core FlashDecoding for seq_q=8..16 (e.g., DFlash2 M=16 verify):
        // reads K/V ONCE per q_per_blk (8x less KV bandwidth than k_attention_splitk_gqa) + 450 TFLOPS INT8 TC!
        static const bool disable_nvfp4_fa2_sk = env_flag_enabled("SI_DISABLE_NVFP4_FA2_I8");
        static const bool disable_splitk_fa2_i8 = env_flag_enabled("SI_DISABLE_SPLITK_FA2_I8");
        const std::size_t fa2_i8_smem = (128u + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t);
        if (!disable_splitk_fa2_i8 &&
            has_tensor_cores_ && has_int8_mma_ && fa2_i8_smem <= max_optin_smem_ &&
            p.seq_q >= 8u && p.seq_q <= 16u &&
            (kv_dt == 2u || ((kv_dt >= 5u && kv_dt <= 9u) && !disable_nvfp4_fa2_sk)) &&
            (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u) &&
            (p.n_heads % p.n_kv_heads == 0u)) {
            const uint32_t gqa = p.n_heads / p.n_kv_heads;
            const uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                                  : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                                  : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
            const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
            const uint32_t h_blks = p.n_kv_heads * g_grps;
            const uint32_t max_kv_all = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
            const uint32_t q0_max = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
            const uint32_t min_kv_all = (p.sliding_window > 0u && q0_max > p.sliding_window)
                                            ? (q0_max - p.sliding_window) : 0u;
            const uint32_t eff_span = (max_kv_all > min_kv_all) ? (max_kv_all - min_kv_all) : 0u;
            if (eff_span >= 128u) {
            const int fp4_mode = sm120_fp4_attn_mode();
            const bool auto_sm120_fp4_sk = (fp4_mode < 0) && (p.head_dim == 64u) &&
                (kv_dt == 9u || (kv_dt == 5u && scale <= 0.25f));
            const bool want_sm120_fp4_sk = has_fp4_mma_ && (kv_dt == 9u || kv_dt == 5u) &&
                (fp4_mode >= 1 || auto_sm120_fp4_sk) &&
                (sm120_fp4_total_smem(p.head_dim, kv_dt, false) <= max_optin_smem_);
            static const bool env_hi_q_sk0 = env_flag_enabled("SI_CUDA_FA2_HI_PREC_Q");
            static const bool env_lo_q_sk0 = env_flag_enabled("SI_CUDA_FA2_NO_HI_PREC_Q");
            const bool use_hi_q_fp4_sk0 = !env_lo_q_sk0 &&
                (sm120_fp4_total_smem(p.head_dim, kv_dt, true) <= max_optin_smem_) &&
                (env_hi_q_sk0 || true);
            const uint32_t sk_br = want_sm120_fp4_sk ? sm120_fp4_br(p.head_dim, kv_dt, use_hi_q_fp4_sk0) : 128u;
            const uint32_t q_per_blk = sk_br / g_pack;
            const uint32_t q_blks = (p.seq_q + q_per_blk - 1u) / q_per_blk;
            const uint32_t base_blks = q_blks * h_blks;
            const uint32_t n_tiles_kv = want_sm120_fp4_sk ? ((eff_span + 63u) >> 6u) : ((eff_span + 31u) >> 5u);
            const uint32_t target_splits = std::min<uint32_t>(
                32u, std::max<uint32_t>(1u, (std::max<uint32_t>(16u, num_sms_) + base_blks - 1u) / base_blks));
            const uint32_t num_splits = capturing_graph_
                ? target_splits
                : std::min<uint32_t>(target_splits, std::max<uint32_t>(1u, n_tiles_kv));
            bool fa2_scratch_ok = true;
            if (num_splits > 1u) {
                const std::size_t need_po = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * p.head_dim * sizeof(float);
                const std::size_t need_ml = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * 2u * sizeof(float);
                const std::size_t alloc_po = std::max<std::size_t>(need_po, static_cast<std::size_t>(p.seq_q) * p.n_heads * target_splits * p.head_dim * sizeof(float));
                const std::size_t alloc_ml = std::max<std::size_t>(need_ml, static_cast<std::size_t>(p.seq_q) * p.n_heads * target_splits * 2u * sizeof(float));
                fa2_scratch_ok = ensure_dev_buf_opt(fa2_splitk_po_, need_po, alloc_po) &&
                                 ensure_dev_buf_opt(fa2_splitk_ml_, need_ml, alloc_ml);
            }
            if (fa2_scratch_ok) {
            dim3 grd(q_blks, h_blks, num_splits);
            static const bool env_hi_q = env_flag_enabled("SI_CUDA_FA2_HI_PREC_Q");
            static const bool env_lo_q = env_flag_enabled("SI_CUDA_FA2_NO_HI_PREC_Q");
            const std::size_t hi_smem_req = (256u + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t);
            const bool use_hi_q = !env_lo_q && (hi_smem_req + 2048u <= max_optin_smem_) &&
                                  (env_hi_q || true);
            if (want_sm120_fp4_sk) {
                const int p_lvls = (fp4_mode >= 1) ? fp4_mode : 3;
                const bool use_hi_q_fp4 = !env_lo_q &&
                    (sm120_fp4_total_smem(p.head_dim, kv_dt, true) <= max_optin_smem_) &&
                    (env_hi_q || true);
                launch_fa2_sm120_fp4(
                    stream_->handle(), grd,
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                    p.head_dim, kv_dt, g_pack, num_splits > 1u, use_hi_q_fp4, p_lvls,
                    num_splits,
                    (num_splits > 1u) ? static_cast<float*>(fa2_splitk_po_->native_handle()) : nullptr,
                    (num_splits > 1u) ? static_cast<float*>(fa2_splitk_ml_->native_handle()) : nullptr,
                    capturing_graph_ ? d_pos_ : nullptr);
                Status st = check_launch();
                if (!st) return st;
                if (num_splits > 1u) {
                    const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
                    dim3 red_grd(p.n_heads, p.seq_q);
                    si::gpu::k_attention_reduce<<<red_grd, red_blk, 0, stream_->handle()>>>(
                        static_cast<const float*>(fa2_splitk_po_->native_handle()),
                        static_cast<const float*>(fa2_splitk_ml_->native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.n_heads, p.head_dim, num_splits, kv_dt);
                    return check_launch();
                }
                return Status::ok();
            }
                        auto launch_sk = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V, bool SK, bool HQ>() {
                constexpr std::size_t kDynSmem = ((HQ ? 256u : 128u) + 32u) * (HD_V + 16u) + HD_V * 9u * sizeof(uint32_t);
                static bool s_attr_set = false;
                if constexpr (kDynSmem > 49152u) {
                    if (!s_attr_set) {
                        cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, SK, HQ>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(kDynSmem));
                        s_attr_set = true;
                    }
                }
                si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, SK, HQ><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                    num_splits,
                    SK ? static_cast<float*>(fa2_splitk_po_->native_handle()) : nullptr,
                    SK ? static_cast<float*>(fa2_splitk_ml_->native_handle()) : nullptr,
                    capturing_graph_ ? d_pos_ : nullptr);
            };
            auto dispatch_sk = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V>() {
                if (num_splits > 1u) {
                    if (use_hi_q) launch_sk.template operator()<HD_V, GP, DT_V, true, true>();
                    else          launch_sk.template operator()<HD_V, GP, DT_V, true, false>();
                } else {
                    if (use_hi_q) launch_sk.template operator()<HD_V, GP, DT_V, false, true>();
                    else          launch_sk.template operator()<HD_V, GP, DT_V, false, false>();
                }
            };
            auto dispatch_dt = [&]<uint32_t HD_V, uint32_t GP>() {
                if      (kv_dt == 5u) dispatch_sk.template operator()<HD_V, GP, 5u>();
                else if (kv_dt == 6u) dispatch_sk.template operator()<HD_V, GP, 6u>();
                else if (kv_dt == 7u) dispatch_sk.template operator()<HD_V, GP, 7u>();
                else if (kv_dt == 8u) dispatch_sk.template operator()<HD_V, GP, 8u>();
                else if (kv_dt == 9u) dispatch_sk.template operator()<HD_V, GP, 9u>();
                else                  dispatch_sk.template operator()<HD_V, GP, 2u>();
            };
            auto dispatch_gp = [&]<uint32_t HD_V>() {
                if      (g_pack == 16u) dispatch_dt.template operator()<HD_V, 16u>();
                else if (g_pack == 8u)  dispatch_dt.template operator()<HD_V, 8u>();
                else if (g_pack == 4u)  dispatch_dt.template operator()<HD_V, 4u>();
                else                    dispatch_dt.template operator()<HD_V, 1u>();
            };
            if      (p.head_dim == 256u) dispatch_gp.template operator()<256u>();
            else if (p.head_dim == 128u) dispatch_gp.template operator()<128u>();
            else                         dispatch_gp.template operator()<64u>();
            Status st = check_launch();
            if (!st) return st;
            if (num_splits > 1u) {
                const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
                dim3 red_grd(p.n_heads, p.seq_q);
                si::gpu::k_attention_reduce<<<red_grd, red_blk, 0, stream_->handle()>>>(
                    static_cast<const float*>(fa2_splitk_po_->native_handle()),
                    static_cast<const float*>(fa2_splitk_ml_->native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.n_heads, p.head_dim, num_splits, kv_dt);
                return check_launch();
            }
            return Status::ok();
            }
            }
        }

        // Pre-warm split-K scratch for seq_q=1..16 (12*16 = 16*12 = 192 splits) so multi-slot graphs never reallocate!
        const uint32_t kMaxSplits = (p.seq_q == 1u) ? 128u : ((p.seq_q <= 12u) ? 16u : 12u);
        const uint32_t split_q = (p.seq_q == 1u) ? 1u : p.seq_q;
        const std::size_t max_po_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * p.head_dim * sizeof(float);
        const std::size_t max_ml_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * 2u * sizeof(float);
        const std::size_t alloc_po_b = std::max<std::size_t>(max_po_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * p.head_dim * sizeof(float));
        const std::size_t alloc_ml_b = std::max<std::size_t>(max_ml_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * 2u * sizeof(float));
        if (Status st = ensure_dev_buf(splitk_po_, max_po_bytes, alloc_po_b); !st) return st;
        if (Status st = ensure_dev_buf(splitk_ml_, max_ml_bytes, alloc_ml_b); !st) return st;

        const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
        const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                    ? (max_kv - p.sliding_window) : 0u;
        const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
        const uint32_t gqa = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
        const bool use_gqa_fast = (p.seq_q == 1u || p.causal) &&
            (gqa >= 1u && gqa <= 16u && (p.n_heads % p.n_kv_heads == 0u)) &&
            (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u) &&
            (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || (kv_dt >= 5u && kv_dt <= 9u));

        if (use_gqa_fast) {
            // Saturate all SMs without excessive empty splits in CUDA Graphs (sliding window <= 2048 -> 32 splits max!)
            const uint32_t eff_heads = p.n_kv_heads * p.seq_q;
            const uint32_t cap_splits = (p.seq_q == 1u && p.sliding_window > 0u && p.sliding_window <= 2048u)
                ? 32u : kMaxSplits;
            const uint32_t desired_ctas = (p.seq_q == 1u && !capturing_graph_ && span >= 4096u)
                ? std::max<uint32_t>(96u, num_sms_ * 6u)
                : 96u;
            const uint32_t target_splits = std::min<uint32_t>(
                cap_splits, std::max<uint32_t>(p.seq_q == 1u ? 16u : 8u, (desired_ctas + eff_heads - 1u) / eff_heads));
            const uint32_t eff_span = span + (p.seq_q > 1u ? (p.seq_q - 1u) : 0u);
            const uint32_t num_splits = capturing_graph_
                ? target_splits
                : std::min<uint32_t>(target_splits, std::max<uint32_t>(1u, (eff_span + 31u) / 32u));
            dim3 grd(p.n_kv_heads, num_splits, p.seq_q);
            auto launch_gqa = [&]<uint32_t HD_V, uint32_t DT_V>() {
                auto go = [&]<bool GT8>() {
                    si::gpu::si_launch_pdl(has_pdl_ && p.seq_q == 1u, grd, dim3(256u), stream_->handle(),
                        si::gpu::k_attention_splitk_gqa<HD_V, DT_V, false, GT8>,
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(splitk_po_->native_handle()),
                        static_cast<float*>(splitk_ml_->native_handle()),
                        min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                        scale, p.logit_softcap, p.sliding_window,
                        capturing_graph_ ? d_pos_ : nullptr,
                        static_cast<float*>(nullptr), static_cast<uint32_t*>(nullptr),
                        static_cast<const float*>(nullptr), static_cast<uint16_t*>(nullptr),
                        static_cast<RadGgmlQ8_1*>(nullptr));
                };
                if (gqa > 8u) go.template operator()<true>();
                else          go.template operator()<false>();
            };
            auto dispatch_dt = [&]<uint32_t HD_V>() {
                if      (kv_dt == 2u) launch_gqa.template operator()<HD_V, 2u>();
                else if (kv_dt == 5u) launch_gqa.template operator()<HD_V, 5u>();
                else if (kv_dt == 6u) launch_gqa.template operator()<HD_V, 6u>();
                else if (kv_dt == 7u) launch_gqa.template operator()<HD_V, 7u>();
                else if (kv_dt == 8u) launch_gqa.template operator()<HD_V, 8u>();
                else if (kv_dt == 9u) launch_gqa.template operator()<HD_V, 9u>();
                else if (kv_dt == 1u) launch_gqa.template operator()<HD_V, 1u>();
                else                  launch_gqa.template operator()<HD_V, 0u>();
            };
            const bool use_hd64_direct = (p.head_dim == 64u) && (kv_dt == 9u || kv_dt == 5u) &&
                (gqa == 1u || gqa == 2u || gqa == 4u || gqa == 8u);
            if (use_hd64_direct) {
                const bool hq64 = (scale > 0.25f);
                auto go64 = [&]<uint32_t DT_V, uint32_t GN>() {
                    if (hq64) {
                        si::gpu::si_launch_pdl(has_pdl_ && p.seq_q == 1u, grd, dim3(128u), stream_->handle(),
                            si::gpu::k_attention_splitk_hd64_direct<DT_V, GN, true>,
                            static_cast<const float*>(q.native_handle()),
                            static_cast<const uint32_t*>(k.native_handle()),
                            static_cast<const uint32_t*>(v.native_handle()),
                            static_cast<float*>(splitk_po_->native_handle()),
                            static_cast<float*>(splitk_ml_->native_handle()),
                            min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                            scale, p.logit_softcap, p.sliding_window,
                            capturing_graph_ ? d_pos_ : nullptr);
                    } else {
                        si::gpu::si_launch_pdl(has_pdl_ && p.seq_q == 1u, grd, dim3(128u), stream_->handle(),
                            si::gpu::k_attention_splitk_hd64_direct<DT_V, GN, false>,
                            static_cast<const float*>(q.native_handle()),
                            static_cast<const uint32_t*>(k.native_handle()),
                            static_cast<const uint32_t*>(v.native_handle()),
                            static_cast<float*>(splitk_po_->native_handle()),
                            static_cast<float*>(splitk_ml_->native_handle()),
                            min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                            scale, p.logit_softcap, p.sliding_window,
                            capturing_graph_ ? d_pos_ : nullptr);
                    }
                };
                auto go64_gqa = [&]<uint32_t DT_V>() {
                    if      (gqa == 8u) go64.template operator()<DT_V, 8u>();
                    else if (gqa == 4u) go64.template operator()<DT_V, 4u>();
                    else if (gqa == 2u) go64.template operator()<DT_V, 2u>();
                    else                go64.template operator()<DT_V, 1u>();
                };
                if (kv_dt == 9u) go64_gqa.template operator()<9u>();
                else             go64_gqa.template operator()<5u>();
            }
            else if (p.head_dim == 512u) dispatch_dt.template operator()<512u>();
            else if (p.head_dim == 256u) dispatch_dt.template operator()<256u>();
            else if (p.head_dim == 128u) dispatch_dt.template operator()<128u>();
            else                         dispatch_dt.template operator()<64u>();
            Status st = check_launch();
            if (!st) return st;
            const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
            dim3 red_grd(p.n_heads, p.seq_q);
            si::gpu::si_launch_pdl(has_pdl_ && p.seq_q == 1u, red_grd, dim3(red_blk), stream_->handle(),
                si::gpu::k_attention_reduce,
                static_cast<const float*>(splitk_po_->native_handle()),
                static_cast<const float*>(splitk_ml_->native_handle()),
                static_cast<float*>(out.native_handle()),
                p.n_heads, p.head_dim, num_splits, kv_dt);
            return check_launch();
        }

        if (p.seq_q == 1u && (capturing_graph_ || span >= 64u)) {
            const uint32_t num_splits = capturing_graph_ ? 16u : std::min<uint32_t>(32u, (span + 31u) / 32u);
            dim3 grd(p.n_heads, num_splits);
            si::gpu::k_attention_splitk<<<grd, 64u, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(splitk_po_->native_handle()),
                static_cast<float*>(splitk_ml_->native_handle()),
                min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits,
                scale, p.logit_softcap, kv_dt, p.sliding_window,
                capturing_graph_ ? d_pos_ : nullptr);
            Status st = check_launch();
            if (!st) return st;
            si::gpu::k_attention_reduce<<<p.n_heads, 64u, 0, stream_->handle()>>>(
                static_cast<const float*>(splitk_po_->native_handle()),
                static_cast<const float*>(splitk_ml_->native_handle()),
                static_cast<float*>(out.native_handle()),
                p.n_heads, p.head_dim, num_splits, kv_dt);
            return check_launch();
        }
    }

    // Direct zero-FP16/FP32-dequant fallback ONLY when INT8 TC FA2 is unavailable (pre-sm_80 or seq_q < 8).
    // On sm_80+ with seq_q >= 8, HD=64/128/256/512 (including Gemma 4 scale > 0.25 with HI_PREC_Q=true)
    // run directly on native INT8 Tensor Core FA2 below (10-15x faster than num_splits=1 Split-K!).
    const std::size_t fa2_512_req = (32u + 32u) * (512u + 16u) + 512u * 9u * sizeof(uint32_t);
    const bool can_fa2_i8_prefill = has_int8_mma_ && p.seq_q >= 8u &&
        ((p.head_dim == 512u && fa2_512_req <= max_optin_smem_) ||
         (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u));
    if ((kv_dt >= 5u && kv_dt <= 9u) && !can_fa2_i8_prefill &&
        (p.head_dim == 512u ||
         (scale > 0.25f && (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u))) &&
        p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads == 0u) && (p.n_heads / p.n_kv_heads) <= 16u) {
        const uint32_t max_kv0 = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
        const uint32_t min_kv0 = (p.sliding_window > 0u && max_kv0 > p.sliding_window) ? (max_kv0 - p.sliding_window) : 0u;
        const uint32_t num_splits = 1u;
        const std::size_t po_b = static_cast<std::size_t>(p.seq_q) * p.n_heads * p.head_dim * sizeof(float);
        const std::size_t ml_b = static_cast<std::size_t>(p.seq_q) * p.n_heads * 2u * sizeof(float);
        if (Status st = ensure_dev_buf(splitk_po_, po_b, po_b); !st) return st;
        if (Status st = ensure_dev_buf(splitk_ml_, ml_b, ml_b); !st) return st;
        dim3 grd(p.n_kv_heads, num_splits, p.seq_q);
        auto launch_fp_hd_dt = [&]<uint32_t HD_V, uint32_t DT_V>() {
            si::gpu::k_attention_splitk_gqa<HD_V, DT_V><<<grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(splitk_po_->native_handle()),
                static_cast<float*>(splitk_ml_->native_handle()),
                min_kv0, max_kv0, p.n_heads, p.n_kv_heads, num_splits,
                scale, p.logit_softcap, p.sliding_window, nullptr,
                static_cast<float*>(nullptr), static_cast<uint32_t*>(nullptr),
                static_cast<const float*>(nullptr), static_cast<uint16_t*>(nullptr),
                static_cast<RadGgmlQ8_1*>(nullptr));
        };
        auto launch_fp_hd = [&]<uint32_t HD_V>() {
            if      (kv_dt == 5u) launch_fp_hd_dt.template operator()<HD_V, 5u>();
            else if (kv_dt == 6u) launch_fp_hd_dt.template operator()<HD_V, 6u>();
            else if (kv_dt == 7u) launch_fp_hd_dt.template operator()<HD_V, 7u>();
            else if (kv_dt == 8u) launch_fp_hd_dt.template operator()<HD_V, 8u>();
            else                  launch_fp_hd_dt.template operator()<HD_V, 9u>();
        };
        if      (p.head_dim == 512u) launch_fp_hd.template operator()<512u>();
        else if (p.head_dim == 256u) launch_fp_hd.template operator()<256u>();
        else if (p.head_dim == 128u) launch_fp_hd.template operator()<128u>();
        else                         launch_fp_hd.template operator()<64u>();
        Status st = check_launch();
        if (!st) return st;
        const uint32_t rblk = std::min<uint32_t>(256u, std::max<uint32_t>(64u, p.head_dim));
        si::gpu::k_attention_reduce<<<dim3(p.n_heads, p.seq_q), rblk, 0, stream_->handle()>>>(
            static_cast<const float*>(splitk_po_->native_handle()),
            static_cast<const float*>(splitk_ml_->native_handle()),
            static_cast<float*>(out.native_handle()),
            p.n_heads, p.head_dim, num_splits, kv_dt);
        return check_launch();
    }

    constexpr std::size_t kReqDynSmem512 = 2u * 32u * (512u + 8u) * sizeof(half);
    if (has_int8_mma_ && kReqDynSmem512 <= max_optin_smem_ && p.seq_q >= 8u && p.head_dim == 512u &&
        (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u) &&
        p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads == 0u)) {
        const uint32_t gqa = p.n_heads / p.n_kv_heads;
        const uint32_t g_pack = (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                              : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
        const uint32_t q_per_blk = 32u / g_pack;
        const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
        dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
        constexpr std::size_t kDynSmem512 = 2u * 32u * (512u + 8u) * sizeof(half);
        auto launch_512 = [&]<uint32_t GP>() {
            static bool s_cfg = false;
            if (!s_cfg) {
                (void)cudaFuncSetAttribute(si::gpu::k_attention_prefill_wmma_gqa<512u, GP>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(kDynSmem512));
                s_cfg = true;
            }
            si::gpu::k_attention_prefill_wmma_gqa<512u, GP><<<grd, 256u, kDynSmem512, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
        };
        if      (g_pack == 8u) launch_512.template operator()<8u>();
        else if (g_pack == 4u) launch_512.template operator()<4u>();
        else                   launch_512.template operator()<1u>();
        return check_launch();
    }

    // All FA2/WMMA prefill attention kernels use sm_80+ mma.sync.aligned -> gate on has_int8_mma_ & opt-in smem!
    if (has_int8_mma_ && p.seq_q >= 8u &&
        (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || (kv_dt >= 5u && kv_dt <= 9u)) &&
        (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u)) {
        const uint32_t gqa = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
        const bool has_fp8_tc = (cc_major_ > 8) || (cc_major_ == 8 && cc_minor_ >= 9);
        const uint32_t fa2_br = (p.head_dim == 512u) ? 32u : 128u;
        const std::size_t i8_smem_req = (fa2_br + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t);
        // Native Ada/Hopper/Blackwell FP8/FP4 Tensor Core FA2 for FP8/MXFP8/MXFP4 (per-head / per-32 scales, scale<=0.25);
        // per-16 NVFP4, HD=512, and unscaled (scale>0.25) use native INT8 TC FA2 below (0 FP16/FP32 dequant!).
        if (has_fp8_tc && p.head_dim <= 256u && i8_smem_req <= max_optin_smem_ && (kv_dt >= 6u && kv_dt <= 8u) &&
            scale <= 0.25f && p.seq_q >= 8u && (p.n_heads % p.n_kv_heads == 0u)) {
            uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                            : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                            : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
            // Lower g_pack when grid would under-fill SMs (e.g. sq=512, KVH=2, gqa=8 -> 64 < 84 SMs on RTX 5080!)
            auto ctas_for_gp = [&](uint32_t gp) -> uint32_t {
                const uint32_t qpb = 128u / gp;
                const uint32_t grps = (gp == 1u) ? gqa : (gqa / gp);
                return ((p.seq_q + qpb - 1u) / qpb) * p.n_kv_heads * grps;
            };
            while (g_pack > 1u && ctas_for_gp(g_pack) < num_sms_) {
                if      (g_pack == 16u) g_pack = 8u;
                else if (g_pack == 8u)  g_pack = 4u;
                else                    g_pack = 1u;
            }
            const uint32_t q_per_blk = 128u / g_pack;
            const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
            dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
            auto launch_fp8 = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V>() {
                constexpr std::size_t kDynSmem = (128u + 32u) * (HD_V + 16u) + HD_V * 9u * sizeof(uint32_t);
                static bool s_attr_set = false;
                if constexpr (kDynSmem > 49152u) {
                    if (!s_attr_set) {
                        cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_fp8_fp4_tc<HD_V, GP, DT_V>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(kDynSmem));
                        s_attr_set = true;
                    }
                }
                si::gpu::k_attention_prefill_fa2_fp8_fp4_tc<HD_V, GP, DT_V><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
            };
            auto dispatch_fp_dt = [&]<uint32_t HD_V, uint32_t GP>() {
                if      (kv_dt == 5u) launch_fp8.template operator()<HD_V, GP, 5u>();
                else if (kv_dt == 6u) launch_fp8.template operator()<HD_V, GP, 6u>();
                else if (kv_dt == 7u) launch_fp8.template operator()<HD_V, GP, 7u>();
                else                  launch_fp8.template operator()<HD_V, GP, 8u>();
            };
            auto dispatch_fp_gp = [&]<uint32_t HD_V>() {
                if      (g_pack == 16u) dispatch_fp_dt.template operator()<HD_V, 16u>();
                else if (g_pack == 8u)  dispatch_fp_dt.template operator()<HD_V, 8u>();
                else if (g_pack == 4u)  dispatch_fp_dt.template operator()<HD_V, 4u>();
                else                    dispatch_fp_dt.template operator()<HD_V, 1u>();
            };
            if      (p.head_dim == 256u) dispatch_fp_gp.template operator()<256u>();
            else if (p.head_dim == 128u) dispatch_fp_gp.template operator()<128u>();
            else                         dispatch_fp_gp.template operator()<64u>();
            return check_launch();
        }
        // Blackwell SM120/SM121 Native FP4 Tensor Core Hybrid FA2 (OMMA.SF.16864.UE4M3.4X, ZERO V re-quantization!)
        {
            const int fp4_mode = sm120_fp4_attn_mode();
            // Empirical Blackwell sm_120a routing:
            // - HD=64/128/256: fa2_i8_tc (2 CTAs/SM at HD<=128, 15-bit Q) is 1.14x-1.90x faster (0.443/0.618/1.299 ms).
            // - HD=512: native SM120 FP4 Triple-P is 1.09x (Q8_NVFP4) to 1.95x (NVFP4) faster with 4x tighter error.
            const bool auto_sm120_fp4 = (fp4_mode < 0) &&
                (p.head_dim == 512u && (kv_dt == 9u || (kv_dt == 5u && scale <= 0.25f)));
            const bool want_sm120_fp4 = has_fp4_mma_ && (kv_dt == 9u || kv_dt == 5u) &&
                (fp4_mode >= 1 || auto_sm120_fp4) &&
                p.seq_q >= 8u && (p.n_heads % p.n_kv_heads == 0u) &&
                (sm120_fp4_total_smem(p.head_dim, kv_dt, false) <= max_optin_smem_);
            if (want_sm120_fp4) {
                static const bool env_hi_q_fp4 = env_flag_enabled("SI_CUDA_FA2_HI_PREC_Q");
                static const bool env_lo_q_fp4 = env_flag_enabled("SI_CUDA_FA2_NO_HI_PREC_Q");
                const bool use_hi_q_fp4 = !env_lo_q_fp4 &&
                    (sm120_fp4_total_smem(p.head_dim, kv_dt, true) <= max_optin_smem_) &&
                    (env_hi_q_fp4 || true);
                const uint32_t fp4_br = sm120_fp4_br(p.head_dim, kv_dt, use_hi_q_fp4);
                uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                                : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                                : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
                auto ctas_for_gp = [&](uint32_t gp) -> uint32_t {
                    const uint32_t qpb = fp4_br / gp;
                    const uint32_t grps = (gp == 1u) ? gqa : (gqa / gp);
                    return ((p.seq_q + qpb - 1u) / qpb) * p.n_kv_heads * grps;
                };
                while (g_pack > 1u && ctas_for_gp(g_pack) < num_sms_) {
                    if      (g_pack == 16u) g_pack = 8u;
                    else if (g_pack == 8u)  g_pack = 4u;
                    else                    g_pack = 1u;
                }
                const uint32_t q_per_blk = fp4_br / g_pack;
                const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
                dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
                const int p_lvls = (fp4_mode >= 1) ? fp4_mode : 3;
                launch_fa2_sm120_fp4(
                    stream_->handle(), grd,
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                    p.head_dim, kv_dt, g_pack, false, use_hi_q_fp4, p_lvls,
                    1u, nullptr, nullptr, nullptr);
                return check_launch();
            }
        }
                // Native INT8 Tensor Core FA2 for I8 and NVFP4/FP8/MXFP8/MXFP4 KV caches (sm_80+ s8/u8 MMA, ZERO FP16 dequant!):
        static const bool disable_nvfp4_fa2_i8 = env_flag_enabled("SI_DISABLE_NVFP4_FA2_I8");
        if (i8_smem_req <= max_optin_smem_ && (kv_dt == 2u || ((kv_dt >= 5u && kv_dt <= 9u) && !disable_nvfp4_fa2_i8 && !(kv_dt == 5u && scale > 0.25f))) &&
            p.seq_q >= 8u && (p.n_heads % p.n_kv_heads == 0u)) {
            uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                            : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                            : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
            auto ctas_for_gp = [&](uint32_t gp) -> uint32_t {
                const uint32_t qpb = fa2_br / gp;
                const uint32_t grps = (gp == 1u) ? gqa : (gqa / gp);
                return ((p.seq_q + qpb - 1u) / qpb) * p.n_kv_heads * grps;
            };
            while (g_pack > 1u && ctas_for_gp(g_pack) < num_sms_) {
                if      (g_pack == 16u) g_pack = 8u;
                else if (g_pack == 8u)  g_pack = 4u;
                else                    g_pack = 1u;
            }
            const uint32_t q_per_blk = fa2_br / g_pack;
            const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
            dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
            static const bool env_hi_q2 = env_flag_enabled("SI_CUDA_FA2_HI_PREC_Q");
            static const bool env_lo_q2 = env_flag_enabled("SI_CUDA_FA2_NO_HI_PREC_Q");
            const std::size_t hi_smem_req2 = (2u * fa2_br + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t);
            const std::size_t static_smem_pad = (p.head_dim == 512u) ? 20480u : 4096u;
            const bool use_hi_q2 = !env_lo_q2 && (hi_smem_req2 + static_smem_pad <= max_optin_smem_) &&
                                   (env_hi_q2 || true);
            auto launch_i8_hq = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V, bool HQ>() {
                constexpr uint32_t kBrV = (HD_V == 512u) ? 32u : 128u;
                constexpr std::size_t kDynSmem = ((HQ ? (2u * kBrV) : kBrV) + 32u) * (HD_V + 16u) + HD_V * 9u * sizeof(uint32_t);
                static bool s_attr_set = false;
                if constexpr (kDynSmem > 49152u) {
                    if (!s_attr_set) {
                        cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, false, HQ>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(kDynSmem));
                        s_attr_set = true;
                    }
                }
                si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, false, HQ><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
            };
            auto launch_i8 = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V>() {
                if (use_hi_q2) launch_i8_hq.template operator()<HD_V, GP, DT_V, true>();
                else           launch_i8_hq.template operator()<HD_V, GP, DT_V, false>();
            };
            auto dispatch_dt = [&]<uint32_t HD_V, uint32_t GP>() {
                if      (kv_dt == 5u) launch_i8.template operator()<HD_V, GP, 5u>();
                else if (kv_dt == 6u) launch_i8.template operator()<HD_V, GP, 6u>();
                else if (kv_dt == 7u) launch_i8.template operator()<HD_V, GP, 7u>();
                else if (kv_dt == 8u) launch_i8.template operator()<HD_V, GP, 8u>();
                else if (kv_dt == 9u) launch_i8.template operator()<HD_V, GP, 9u>();
                else                  launch_i8.template operator()<HD_V, GP, 2u>();
            };
            auto dispatch_gp = [&]<uint32_t HD_V>() {
                if      (g_pack == 16u) dispatch_dt.template operator()<HD_V, 16u>();
                else if (g_pack == 8u)  dispatch_dt.template operator()<HD_V, 8u>();
                else if (g_pack == 4u)  dispatch_dt.template operator()<HD_V, 4u>();
                else                    dispatch_dt.template operator()<HD_V, 1u>();
            };
            if      (p.head_dim == 512u) dispatch_gp.template operator()<512u>();
            else if (p.head_dim == 256u) dispatch_gp.template operator()<256u>();
            else if (p.head_dim == 128u) dispatch_gp.template operator()<128u>();
            else                         dispatch_gp.template operator()<64u>();
            return check_launch();
        }
        const std::size_t br128_smem_req = (128u + 32u) * (p.head_dim + 8u) * sizeof(half);
        const bool use_br128 = (kv_dt <= 2u) && (p.head_dim <= 256u) && (p.seq_q >= 64u) && (p.n_heads % p.n_kv_heads == 0u) && (br128_smem_req <= max_optin_smem_);
        if (use_br128) {
            const uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                                  : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                                  : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
            const uint32_t q_per_blk = 128u / g_pack;
            const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
            dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
            const std::size_t dyn_smem = (128u + 32u) * (p.head_dim + 8u) * sizeof(half);
            auto launch_br128 = [&]<uint32_t HD_V, uint32_t GP>() {
                static bool configured = false;
                if (!configured) {
                    (void)cudaFuncSetAttribute(
                        si::gpu::k_attention_prefill_fa2_br128<HD_V, GP>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(dyn_smem));
                    configured = true;
                }
                si::gpu::k_attention_prefill_fa2_br128<HD_V, GP><<<grd, 256u, dyn_smem, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            };
            auto dispatch_gp = [&]<uint32_t HD_V>() {
                if      (g_pack == 16u) launch_br128.template operator()<HD_V, 16u>();
                else if (g_pack == 8u)  launch_br128.template operator()<HD_V, 8u>();
                else if (g_pack == 4u)  launch_br128.template operator()<HD_V, 4u>();
                else                    launch_br128.template operator()<HD_V, 1u>();
            };
            if      (p.head_dim == 256u) dispatch_gp.template operator()<256u>();
            else if (p.head_dim == 128u) dispatch_gp.template operator()<128u>();
            else                         dispatch_gp.template operator()<64u>();
            return check_launch();
        }
        const std::size_t gqa_smem_req = 2u * 32u * (p.head_dim + 8u) * sizeof(half);
        const bool use_gqa_fa2 = (kv_dt <= 2u) && (p.head_dim <= 256u) && (p.seq_q >= 32u) && (p.n_heads % p.n_kv_heads == 0u) && (gqa >= 4u) &&
                                 ((gqa % 8u == 0u) || (gqa % 4u == 0u)) && (gqa_smem_req <= max_optin_smem_);
        if (use_gqa_fa2) {
            const bool g8 = (gqa % 8u == 0u);
            const uint32_t q_per_blk = g8 ? 4u : 8u;
            const uint32_t g_grps = g8 ? (gqa / 8u) : (gqa / 4u);
            dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
            auto launch_gqa_fa2 = [&]<uint32_t HD_V>() {
                constexpr std::size_t kDynSmem = 2u * 32u * (HD_V + 8u) * sizeof(half);
                if (g8) {
                    si::gpu::k_attention_prefill_wmma_gqa<HD_V, 8u><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                        p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
                } else {
                    si::gpu::k_attention_prefill_wmma_gqa<HD_V, 4u><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                        p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
                }
            };
            if      (p.head_dim == 256u) launch_gqa_fa2.template operator()<256u>();
            else if (p.head_dim == 128u) launch_gqa_fa2.template operator()<128u>();
            else                         launch_gqa_fa2.template operator()<64u>();
            return check_launch();
        }
        if (kv_dt <= 2u && p.head_dim <= 256u) {
        dim3 grd((p.seq_q + 31u) / 32u, p.n_heads);
        if (p.head_dim == 64u) {
            si::gpu::k_attention_prefill_wmma<64u><<<grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
        } else if (p.head_dim == 128u) {
            si::gpu::k_attention_prefill_wmma<128u><<<grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
        } else {
            si::gpu::k_attention_prefill_wmma<256u><<<grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
        }
        return check_launch();
        }
    }

    if (p.seq_q >= 2u && p.head_dim <= 256u) {
        dim3 grd((p.seq_q + 3u) / 4u, p.n_heads);
        dim3 blk(32u, 4u);
        si::gpu::k_attention_prefill<<<grd, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(q.native_handle()),
            static_cast<const uint32_t*>(k.native_handle()),
            static_cast<const uint32_t*>(v.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt,
            capturing_graph_ ? d_pos_ : nullptr);
        return check_launch();
    }

    si::gpu::k_attention_quant<<<p.seq_q * p.n_heads, 64u, 0, stream_->handle()>>>(
        static_cast<const float*>(q.native_handle()),
        static_cast<const uint32_t*>(k.native_handle()),
        static_cast<const uint32_t*>(v.native_handle()),
        static_cast<float*>(out.native_handle()),
        p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
        p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
    return check_launch();
}

Status CudaDevice::op_dflash_tap_copy(Stream&, const Buffer& residual, Buffer& tap_src,
                          uint32_t src_row_start, uint32_t rows, uint32_t hidden,
                          uint32_t tap_idx, uint32_t n_taps) {
    q8_preq_invalidate(tap_src);
    if (rows == 0u || hidden == 0u || tap_idx >= n_taps) return Status::ok();
    cudaSetDevice(dev_id_);
    const uint32_t work = ((hidden & 3u) == 0u) ? (hidden >> 2u) : hidden;
    dim3 grd((work + 255u) / 256u, rows);
    si::gpu::k_dflash_tap_copy<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(residual.native_handle()),
        static_cast<float*>(tap_src.native_handle()),
        src_row_start, rows, hidden, tap_idx, n_taps);
    return check_launch();
}

Status CudaDevice::op_dflash_conv(Stream&, const Buffer& x, const Buffer& coef,
                      const Buffer& base_kernel, Buffer& out,
                      uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                      uint32_t coef_col_off, uint32_t base_row_off,
                      uint32_t taps, uint32_t group_size, uint32_t block_size) {
    q8_preq_invalidate(out);
    if (rows == 0u || hidden == 0u) return Status::ok();
    cudaSetDevice(dev_id_);
    const uint32_t work = ((hidden & 3u) == 0u && (group_size & 3u) == 0u) ? (hidden >> 2u) : hidden;
    dim3 grd((work + 255u) / 256u, rows);
    si::gpu::k_dflash_conv<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<const float*>(coef.native_handle()),
        static_cast<const float*>(base_kernel.native_handle()),
        static_cast<float*>(out.native_handle()),
        rows, hidden, coef_pitch, coef_col_off, base_row_off, taps, group_size, block_size);
    return check_launch();
}

Status CudaDevice::op_dflash_conv_add_rmsnorm(Stream&, const Buffer& h, const Buffer& coef,
                                  const Buffer& base_kernel, Buffer& x_res,
                                  const Buffer& norm_w, Buffer& y_norm,
                                  uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                                  uint32_t coef_col_off, uint32_t base_row_off,
                                  uint32_t taps, uint32_t group_size, uint32_t block_size,
                                  float eps) {
    q8_preq_invalidate(x_res); q8_preq_invalidate(y_norm);
    if (rows == 0u || hidden == 0u) return Status::ok();
    cudaSetDevice(dev_id_);
    si::gpu::k_dflash_conv_add_rmsnorm<<<rows, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(h.native_handle()),
        static_cast<const float*>(coef.native_handle()),
        static_cast<const float*>(base_kernel.native_handle()),
        static_cast<float*>(x_res.native_handle()),
        static_cast<const float*>(norm_w.native_handle()),
        static_cast<float*>(y_norm.native_handle()),
        rows, hidden, coef_pitch, coef_col_off, base_row_off, taps, group_size, block_size, eps);
    return check_launch();
}

Status CudaDevice::op_dflash_kv_store(Stream&, const Buffer& k_f32, const Buffer& v_f32,
                          Buffer& ctx_k_f16, Buffer& ctx_v_f16,
                          uint32_t rows, uint32_t kv_dim,
                          uint32_t pos_start, uint32_t window) {
    if (rows == 0u || kv_dim == 0u || window == 0u) return Status::ok();
    cudaSetDevice(dev_id_);
    dim3 grd((kv_dim + 255u) / 256u, rows);
    si::gpu::k_dflash_kv_store_f16<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(k_f32.native_handle()),
        static_cast<const float*>(v_f32.native_handle()),
        static_cast<half*>(ctx_k_f16.native_handle()),
        static_cast<half*>(ctx_v_f16.native_handle()),
        rows, kv_dim, pos_start, window);
    return check_launch();
}

Status CudaDevice::op_dflash_attn(Stream&, const Buffer& q_f32,
                      const Buffer& ctx_k_f16, const Buffer& ctx_v_f16,
                      const Buffer& blk_k_f32, const Buffer& blk_v_f32,
                      Buffer& out_f32, uint32_t rows,
                      uint32_t ctx_start_pos, uint32_t ctx_end_pos,
                      uint32_t q_pos_start, uint32_t window,
                      uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                      float scale) {
    q8_preq_invalidate(out_f32);
    if (rows == 0u || n_heads == 0u || n_kv_heads == 0u) return Status::ok();
    if (head_dim != 64u && head_dim != 128u && head_dim != 256u) {
        return Status::unimplemented("cuda op_dflash_attn supports head_dim 64/128/256");
    }
    cudaSetDevice(dev_id_);
    static const bool disable_df_attn_tc = env_flag_enabled("SI_DISABLE_DFLASH_ATTN_TC");
    const uint32_t gqa = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 0u;
    if (!disable_df_attn_tc && has_int8_mma_ && head_dim == 128u && rows <= 16u &&
        (n_heads % n_kv_heads == 0u) && gqa >= 1u && gqa <= 4u) {
        const uint32_t blk_win_lo = (window > 0u && q_pos_start + 1u > window) ? (q_pos_start + 1u - window) : 0u;
        const uint32_t blk_p_lo = std::max(blk_win_lo, ctx_start_pos);
        const uint32_t n_ctx_blk = (ctx_end_pos > blk_p_lo) ? (ctx_end_pos - blk_p_lo) : 0u;
        const uint32_t total_kv = n_ctx_blk + rows;
        const uint32_t n_tiles_kv = (total_kv + 31u) >> 5u;
        const uint32_t target_splits = std::min<uint32_t>(
            16u, std::max<uint32_t>(1u, (std::max<uint32_t>(16u, num_sms_) + n_kv_heads - 1u) / n_kv_heads));
        const uint32_t num_splits = (n_tiles_kv <= 2u) ? 1u : std::min<uint32_t>(target_splits, n_tiles_kv);
        if (num_splits > 1u) {
            const std::size_t need_po = static_cast<std::size_t>(rows) * n_heads * num_splits * head_dim * sizeof(float);
            const std::size_t need_ml = static_cast<std::size_t>(rows) * n_heads * num_splits * 2u * sizeof(float);
            if (Status st = ensure_dev_buf(fa2_splitk_po_, need_po); !st) return st;
            if (Status st = ensure_dev_buf(fa2_splitk_ml_, need_ml); !st) return st;
            dim3 tc_grd(n_kv_heads, num_splits);
            si::gpu::k_dflash_attn_f16_tc<128u, true><<<tc_grd, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(q_f32.native_handle()),
                static_cast<const half*>(ctx_k_f16.native_handle()),
                static_cast<const half*>(ctx_v_f16.native_handle()),
                static_cast<const float*>(blk_k_f32.native_handle()),
                static_cast<const float*>(blk_v_f32.native_handle()),
                static_cast<float*>(out_f32.native_handle()),
                rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale,
                num_splits,
                static_cast<float*>(fa2_splitk_po_->native_handle()),
                static_cast<float*>(fa2_splitk_ml_->native_handle()));
            Status st = check_launch();
            if (!st) return st;
            dim3 red_grd(n_heads, rows);
            si::gpu::k_attention_reduce<<<red_grd, 64u, 0, stream_->handle()>>>(
                static_cast<const float*>(fa2_splitk_po_->native_handle()),
                static_cast<const float*>(fa2_splitk_ml_->native_handle()),
                static_cast<float*>(out_f32.native_handle()),
                n_heads, head_dim, num_splits, 0u);
            return check_launch();
        }
        dim3 tc_grd(n_kv_heads, 1u);
        si::gpu::k_dflash_attn_f16_tc<128u, false><<<tc_grd, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(q_f32.native_handle()),
            static_cast<const half*>(ctx_k_f16.native_handle()),
            static_cast<const half*>(ctx_v_f16.native_handle()),
            static_cast<const float*>(blk_k_f32.native_handle()),
            static_cast<const float*>(blk_v_f32.native_handle()),
            static_cast<float*>(out_f32.native_handle()),
            rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
        return check_launch();
    }
    dim3 grd(n_heads, rows);
    if (head_dim == 128u) {
        si::gpu::k_dflash_attn_f16<128u><<<grd, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(q_f32.native_handle()),
            static_cast<const half*>(ctx_k_f16.native_handle()),
            static_cast<const half*>(ctx_v_f16.native_handle()),
            static_cast<const float*>(blk_k_f32.native_handle()),
            static_cast<const float*>(blk_v_f32.native_handle()),
            static_cast<float*>(out_f32.native_handle()),
            rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
    } else if (head_dim == 64u) {
        si::gpu::k_dflash_attn_f16<64u><<<grd, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(q_f32.native_handle()),
            static_cast<const half*>(ctx_k_f16.native_handle()),
            static_cast<const half*>(ctx_v_f16.native_handle()),
            static_cast<const float*>(blk_k_f32.native_handle()),
            static_cast<const float*>(blk_v_f32.native_handle()),
            static_cast<float*>(out_f32.native_handle()),
            rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
    } else {
        si::gpu::k_dflash_attn_f16<256u><<<grd, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(q_f32.native_handle()),
            static_cast<const half*>(ctx_k_f16.native_handle()),
            static_cast<const half*>(ctx_v_f16.native_handle()),
            static_cast<const float*>(blk_k_f32.native_handle()),
            static_cast<const float*>(blk_v_f32.native_handle()),
            static_cast<float*>(out_f32.native_handle()),
            rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
    }
    return check_launch();
}

Status CudaDevice::op_row_topk(Stream&, const Buffer& logits,
                   Buffer& out_ids, Buffer& out_vals,
                   uint32_t rows, uint32_t cols, uint32_t k) {
    if (rows == 0u || cols == 0u || k == 0u || k > 32u) {
        return Status::invalid_argument("cuda op_row_topk invalid shape");
    }
    const uint32_t blocks = (cols + 2047u) / 2048u;
    const uint32_t n_cand = blocks * k;
    if (n_cand > 4096u) {
        return Status::unimplemented("cuda op_row_topk: blocks*k exceeds 4096");
    }
    const std::size_t part_id_b = static_cast<std::size_t>(rows) * n_cand * sizeof(int32_t);
    const std::size_t part_val_b = static_cast<std::size_t>(rows) * n_cand * sizeof(float);
    if (Status st = ensure_dev_buf(topk_part_ids_, part_id_b); !st) return st;
    if (Status st = ensure_dev_buf(topk_part_vals_, part_val_b); !st) return st;
    cudaSetDevice(dev_id_);
    dim3 g1(blocks, rows);
    si::gpu::k_row_topk_stage1<<<g1, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(logits.native_handle()),
        static_cast<int32_t*>(topk_part_ids_->native_handle()),
        static_cast<float*>(topk_part_vals_->native_handle()),
        rows, cols, k, blocks);
    Status st = check_launch();
    if (!st) return st;
    dim3 g2(1u, rows);
    si::gpu::k_row_topk_stage2<<<g2, 256u, 0, stream_->handle()>>>(
        static_cast<const int32_t*>(topk_part_ids_->native_handle()),
        static_cast<const float*>(topk_part_vals_->native_handle()),
        static_cast<int32_t*>(out_ids.native_handle()),
        static_cast<float*>(out_vals.native_handle()),
        rows, n_cand, k);
    return check_launch();
}

Status CudaDevice::op_gemm_nf2g32(Stream&, const Buffer& a, const Buffer& b_nf2,
                      Buffer& c, uint32_t M, uint32_t N, uint32_t K,
                      std::size_t sc_offset, float alpha) {
    q8_preq_invalidate(c);
    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) {
        return Status::invalid_argument("cuda op_gemm_nf2g32 invalid shape");
    }
    cudaSetDevice(dev_id_);
    const auto* a_base = static_cast<const float*>(a.native_handle());
    const auto* qs_u8 = static_cast<const uint8_t*>(b_nf2.native_handle());
    const auto* qs = static_cast<const uint2*>(b_nf2.native_handle());
    const auto* sc = reinterpret_cast<const half*>(qs_u8 + sc_offset);
    auto* c_base = static_cast<float*>(c.native_handle());
    if (has_tensor_cores_ && has_int8_mma_ && M > 16u) {
        const uint32_t n_blks = (N + 63u) / 64u;
        const uint32_t m_blks = (M + 63u) / 64u;
        si::gpu::k_gemm_nf2g32_tc<4u, false><<<dim3(n_blks, m_blks), 256u, 0, stream_->handle()>>>(
            a_base, qs, sc, c_base, M, N, K, alpha);
        return check_launch();
    }
    if (has_int8_mma_ && M >= 2u) {
        const uint32_t n_blks = (N + 63u) / 64u;
        const uint32_t n_ktiles = (K + 127u) >> 7u;
        const uint32_t sms = std::max<uint32_t>(16u, num_sms_);
        uint32_t sk = 1u;
        if (n_blks < sms && n_ktiles >= 32u) {
            sk = std::min<uint32_t>(4u, std::max<uint32_t>(1u, (3u * sms + n_blks - 1u) / n_blks));
        }
        uint32_t m0 = 0u;
        while (m0 < M) {
            const uint32_t chunk = std::min<uint32_t>(16u, M - m0);
            float* c_dst = c_base + static_cast<std::size_t>(m0) * N;
            if (sk > 1u) {
                cudaMemsetAsync(c_dst, 0, static_cast<std::size_t>(chunk) * N * sizeof(float), stream_->handle());
                si::gpu::k_gemm_nf2g32_tc<1u, true><<<dim3(n_blks, sk), 256u, 0, stream_->handle()>>>(
                    a_base + static_cast<std::size_t>(m0) * K, qs, sc, c_dst, chunk, N, K, alpha);
            } else {
                si::gpu::k_gemm_nf2g32_tc<1u, false><<<n_blks, 256u, 0, stream_->handle()>>>(
                    a_base + static_cast<std::size_t>(m0) * K, qs, sc, c_dst, chunk, N, K, alpha);
            }
            Status st = check_launch();
            if (!st) return st;
            m0 += chunk;
        }
        return Status::ok();
    }
    const uint32_t grd = (N + 3u) / 4u;
    uint32_t m0 = 0u;
    while (m0 < M) {
        const uint32_t chunk = std::min<uint32_t>(16u, M - m0);
        const float* ap = a_base + static_cast<std::size_t>(m0) * K;
        float* cp = c_base + static_cast<std::size_t>(m0) * N;
        auto go = [&]<uint32_t MB>() {
            si::gpu::k_gemm_nf2g32_mb<MB><<<grd, 128u, 0, stream_->handle()>>>(ap, qs, sc, cp, N, K, alpha);
        };
        dispatch_const_range<1u, 16u>(chunk, go);
        Status st = check_launch();
        if (!st) return st;
        m0 += chunk;
    }
    return Status::ok();
}

Status CudaDevice::op_fused_gate_up_silu_nf2g32(Stream& s, const Buffer& a,
                                    const Buffer& w_gate, std::size_t sc_off_g,
                                    const Buffer& w_up, std::size_t sc_off_u,
                                    Buffer& act_out, uint32_t M, uint32_t N, uint32_t K) {
    q8_preq_invalidate(act_out);
    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) {
        return Status::invalid_argument("cuda op_fused_gate_up_silu_nf2g32 invalid shape");
    }
    if (!has_int8_mma_ || M > 16u) {
        const std::size_t up_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
        if (Status st = ensure_dev_buf(nf2_up_scratch_, up_bytes); !st) return st;
        Status st = op_gemm_nf2g32(s, a, w_gate, act_out, M, N, K, sc_off_g, 1.0f);
        if (!st) return st;
        st = op_gemm_nf2g32(s, a, w_up, *nf2_up_scratch_, M, N, K, sc_off_u, 1.0f);
        if (!st) return st;
        return op_silu_mul(s, act_out, *nf2_up_scratch_, act_out, {.count = M * N, .gelu = false});
    }
    cudaSetDevice(dev_id_);
    const auto* qg = static_cast<const uint2*>(w_gate.native_handle());
    const auto* sg = reinterpret_cast<const half*>(static_cast<const uint8_t*>(w_gate.native_handle()) + sc_off_g);
    const auto* qu = static_cast<const uint2*>(w_up.native_handle());
    const auto* su = reinterpret_cast<const half*>(static_cast<const uint8_t*>(w_up.native_handle()) + sc_off_u);
    const uint32_t grd = (N + 63u) / 64u;
    si::gpu::k_fused_gate_up_silu_nf2g32_tc_m16<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(a.native_handle()), qg, sg, qu, su,
        static_cast<float*>(act_out.native_handle()), M, N, K);
    return check_launch();
}

Status CudaDevice::op_inkling2_attn_res_mix(Stream&, const Buffer* const* states, uint32_t n_states,
                                const Buffer& query, Buffer& out,
                                uint32_t M, uint32_t n_queries, uint32_t H, float eps) {
    q8_preq_invalidate(out);
    if (M == 0u || n_queries == 0u || H == 0u || n_states == 0u ||
        n_states > si::gpu::Inkling2StatePtrs::kMaxStates) {
        return Status::invalid_argument("cuda op_inkling2_attn_res_mix invalid shape");
    }
    cudaSetDevice(dev_id_);
    si::gpu::Inkling2StatePtrs ptrs{};
    for (uint32_t i = 0u; i < n_states; ++i) {
        ptrs.ptrs[i] = static_cast<const float*>(states[i]->native_handle());
    }
    const dim3 grid(M, n_queries, 1u);
    si::gpu::k_inkling2_attn_res_mix<<<grid, 256u, 0, stream_->handle()>>>(
        ptrs, n_states,
        static_cast<const float*>(query.native_handle()),
        static_cast<float*>(out.native_handle()),
        M, n_queries, H, eps);
    return check_launch();
}

Status CudaDevice::op_inkling2_sconv_res(Stream&, const Buffer& x, const Buffer& taps,
                             const Buffer* dyn_taps, Buffer& state, Buffer& out,
                             uint32_t M, uint32_t C, uint32_t n_heads, uint32_t kconv,
                             bool advance_state) {
    q8_preq_invalidate(state); q8_preq_invalidate(out);
    if (M == 0u || C == 0u || kconv == 0u || kconv > 8u) {
        return Status::invalid_argument("cuda op_inkling2_sconv_res invalid shape");
    }
    cudaSetDevice(dev_id_);
    const uint32_t grd = (C + 255u) / 256u;
    si::gpu::k_inkling2_sconv_res<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<const float*>(taps.native_handle()),
        dyn_taps ? static_cast<const float*>(dyn_taps->native_handle()) : nullptr,
        static_cast<float*>(state.native_handle()),
        static_cast<float*>(out.native_handle()),
        M, C, n_heads, kconv, advance_state ? 1u : 0u);
    return check_launch();
}

Status CudaDevice::op_inkling2_l2clip_vnorm_kv_store(Stream&,
                                         Buffer& q, const Buffer& q_scale,
                                         const Buffer& k_src, const Buffer& v_src,
                                         Buffer& r, const Buffer& r_scale,
                                         Buffer& k_dst, Buffer& v_dst,
                                         uint32_t M, uint32_t pos_offset,
                                         uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                         float qk_clip, float rel_clip,
                                         float log_n_floor, float log_alpha, float eps,
                                         KVDType kv_dtype) {
    q8_preq_invalidate(q); q8_preq_invalidate(r);
    if (M == 0u || nh == 0u || nkv == 0u || hd == 0u || hd > 512u) {
        return Status::invalid_argument("cuda op_inkling2_l2clip_vnorm_kv_store invalid shape");
    }
    if (kv_dtype != KVDType::F32 && kv_dtype != KVDType::F16 &&
        kv_dtype != KVDType::I8 && kv_dtype != KVDType::NVFP4) {
        return Status::unimplemented("cuda op_inkling2_l2clip_vnorm_kv_store unsupported KVDType");
    }
    cudaSetDevice(dev_id_);
    const dim3 grid(M, nh + 2u * nkv, 1u);
    si::gpu::k_inkling2_l2clip_vnorm_kv_store<<<grid, 64u, 0, stream_->handle()>>>(
        static_cast<float*>(q.native_handle()),
        q_scale.size_bytes() ? static_cast<const float*>(q_scale.native_handle()) : nullptr,
        static_cast<const float*>(k_src.native_handle()),
        static_cast<const float*>(v_src.native_handle()),
        (d_rel > 0u && r.size_bytes()) ? static_cast<float*>(r.native_handle()) : nullptr,
        (d_rel > 0u && r_scale.size_bytes()) ? static_cast<const float*>(r_scale.native_handle()) : nullptr,
        static_cast<uint32_t*>(k_dst.native_handle()),
        static_cast<uint32_t*>(v_dst.native_handle()),
        M, pos_offset, nh, nkv, hd, d_rel,
        qk_clip, rel_clip, log_n_floor, log_alpha, eps,
        static_cast<uint32_t>(kv_dtype));
    return check_launch();
}

Status CudaDevice::op_inkling2_attn_rel_sink(Stream&, const Buffer& q,
                                 const Buffer& k_cache, const Buffer& v_cache,
                                 const Buffer& r, const Buffer& rel_proj,
                                 const Buffer& sink, const Buffer& gate, Buffer& out,
                                 uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                 uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                 uint32_t extent, uint32_t window, KVDType kv_dtype) {
    q8_preq_invalidate(out);
    if (M == 0u || nh == 0u || nkv == 0u || hd == 0u || hd > 256u) {
        return Status::invalid_argument("cuda op_inkling2_attn_rel_sink invalid shape");
    }
    if (kv_dtype != KVDType::F32 && kv_dtype != KVDType::F16 &&
        kv_dtype != KVDType::I8 && kv_dtype != KVDType::NVFP4) {
        return Status::unimplemented("cuda op_inkling2_attn_rel_sink unsupported KVDType");
    }
    cudaSetDevice(dev_id_);
    const auto* qp    = static_cast<const float*>(q.native_handle());
    const auto* kcp   = static_cast<const uint32_t*>(k_cache.native_handle());
    const auto* vcp   = static_cast<const uint32_t*>(v_cache.native_handle());
    const auto* rp    = (d_rel > 0u && r.size_bytes()) ? static_cast<const float*>(r.native_handle()) : nullptr;
    const auto* relp  = (d_rel > 0u && rel_proj.size_bytes()) ? static_cast<const float*>(rel_proj.native_handle()) : nullptr;
    const auto* sinkp = sink.size_bytes() ? static_cast<const float*>(sink.native_handle()) : nullptr;
    const auto* gatep = gate.size_bytes() ? static_cast<const float*>(gate.native_handle()) : nullptr;
    auto* op          = static_cast<float*>(out.native_handle());

    const uint32_t eff_kv = (window > 0u) ? std::min(seq_kv, window) : seq_kv;
    if (M <= 4u && eff_kv >= 256u) {
        const uint32_t base_blks = std::max<uint32_t>(1u, M * nh);
        const uint32_t target_sp = std::min<uint32_t>(16u, std::max<uint32_t>(2u, (std::max<uint32_t>(num_sms_, 32u) * 2u) / base_blks));
        const uint32_t n_splits  = std::min<uint32_t>(target_sp, std::max<uint32_t>(1u, eff_kv / 64u));
        if (n_splits >= 2u) {
            const std::size_t need_po = static_cast<std::size_t>(M) * nh * n_splits * hd * sizeof(float);
            const std::size_t need_ml = static_cast<std::size_t>(M) * nh * n_splits * 2u * sizeof(float);
            if (Status st = ensure_dev_buf(splitk_po_, need_po); !st) return st;
            if (Status st = ensure_dev_buf(splitk_ml_, need_ml); !st) return st;
            const dim3 g1(n_splits, nh, M);
            auto* po = static_cast<float*>(splitk_po_->native_handle());
            auto* ml = static_cast<float*>(splitk_ml_->native_handle());
            switch (kv_dtype) {
                case KVDType::F32:
                    si::gpu::k_inkling2_attn_rel_sink_splitk_p1<0u><<<g1, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                    break;
                case KVDType::F16:
                    si::gpu::k_inkling2_attn_rel_sink_splitk_p1<1u><<<g1, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                    break;
                case KVDType::I8:
                    si::gpu::k_inkling2_attn_rel_sink_splitk_p1<2u><<<g1, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                    break;
                case KVDType::NVFP4:
                    si::gpu::k_inkling2_attn_rel_sink_splitk_p1<5u><<<g1, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                    break;
                default: break;
            }
            const dim3 g2(M, nh, 1u);
            si::gpu::k_inkling2_attn_rel_sink_splitk_p2<<<g2, 128u, 0, stream_->handle()>>>(
                po, ml, sinkp, gatep, op, M, nh, hd, n_splits);
            return check_launch();
        }
    }

    if (has_tensor_cores_ && has_int8_mma_ && M >= 16u && hd <= 128u && (hd & 15u) == 0u) {
        const dim3 fgrid((M + 63u) / 64u, nh, 1u);
        switch (kv_dtype) {
            case KVDType::F32:
                si::gpu::k_inkling2_attn_rel_sink_fa2_tc<0u><<<fgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::F16:
                si::gpu::k_inkling2_attn_rel_sink_fa2_tc<1u><<<fgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::I8:
                si::gpu::k_inkling2_attn_rel_sink_fa2_tc<2u><<<fgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::NVFP4:
                si::gpu::k_inkling2_attn_rel_sink_fa2_tc<5u><<<fgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            default: break;
        }
        return check_launch();
    }
    if (M >= 16u && hd <= 128u) {
        const dim3 pgrid((M + 3u) / 4u, nh, 1u);
        switch (kv_dtype) {
            case KVDType::F32:
                si::gpu::k_inkling2_attn_rel_sink_prefill<0u><<<pgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::F16:
                si::gpu::k_inkling2_attn_rel_sink_prefill<1u><<<pgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::I8:
                si::gpu::k_inkling2_attn_rel_sink_prefill<2u><<<pgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::NVFP4:
                si::gpu::k_inkling2_attn_rel_sink_prefill<5u><<<pgrid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            default: break;
        }
        return check_launch();
    }

    const dim3 grid(M, nh, 1u);
    switch (kv_dtype) {
        case KVDType::F32:
            si::gpu::k_inkling2_attn_rel_sink<0u><<<grid, 128u, 0, stream_->handle()>>>(
                qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
            break;
        case KVDType::F16:
            si::gpu::k_inkling2_attn_rel_sink<1u><<<grid, 128u, 0, stream_->handle()>>>(
                qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
            break;
        case KVDType::I8:
            si::gpu::k_inkling2_attn_rel_sink<2u><<<grid, 128u, 0, stream_->handle()>>>(
                qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
            break;
        case KVDType::NVFP4:
            si::gpu::k_inkling2_attn_rel_sink<5u><<<grid, 128u, 0, stream_->handle()>>>(
                qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
            break;
        default: break;
    }
    return check_launch();
}

Status CudaDevice::op_inkling2_rms_concat(Stream&, const Buffer& x, const Buffer& msg,
                              Buffer& out, uint32_t M, uint32_t H, float eps) {
    q8_preq_invalidate(out);
    if (M == 0u || H == 0u) return Status::ok();
    cudaSetDevice(dev_id_);
    const dim3 grid(M, 2u, 1u);
    si::gpu::k_inkling2_rms_concat<<<grid, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<const float*>(msg.native_handle()),
        static_cast<float*>(out.native_handle()),
        M, H, eps);
    return check_launch();
}

Status CudaDevice::op_inkling2_controller_blend(Stream&, const Buffer& x, const Buffer& msg,
                                    const Buffer& forget_in, const Buffer& gain_in,
                                    Buffer& out, uint32_t M, uint32_t H) {
    q8_preq_invalidate(out);
    const std::size_t count = static_cast<std::size_t>(M) * H;
    if (count == 0u) return Status::ok();
    cudaSetDevice(dev_id_);
    const uint32_t grd = static_cast<uint32_t>((count + 255u) / 256u);
    si::gpu::k_inkling2_controller_blend<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(x.native_handle()),
        static_cast<const float*>(msg.native_handle()),
        static_cast<const float*>(forget_in.native_handle()),
        static_cast<const float*>(gain_in.native_handle()),
        static_cast<float*>(out.native_handle()),
        count);
    return check_launch();
}

Status CudaDevice::op_inkling2_situ_mul(Stream&, const Buffer& gate, const Buffer& up,
                            Buffer& out, std::size_t count,
                            float gate_cap, float up_cap) {
    q8_preq_invalidate(out);
    if (count == 0u) return Status::ok();
    cudaSetDevice(dev_id_);
    const uint32_t grd = static_cast<uint32_t>((count + 255u) / 256u);
    si::gpu::k_inkling2_situ_mul<<<grd, 256u, 0, stream_->handle()>>>(
        static_cast<const float*>(gate.native_handle()),
        static_cast<const float*>(up.native_handle()),
        static_cast<float*>(out.native_handle()),
        count, gate_cap, up_cap);
    return check_launch();
}


Status CudaDevice::launch_mxfp8_gemm(const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) {
    const auto* a_ptr = static_cast<const float*>(a.native_handle());
    const auto* b_ptr = static_cast<const uint8_t*>(b.native_handle());
    auto* c_ptr       = static_cast<float*>(c.native_handle());
    if (has_tensor_cores_ && has_int8_mma_ && p.M >= 16u && (p.K & 63u) == 0u) {
        const dim3 grd((p.N + 63u) / 64u, (p.M + 63u) / 64u);
        si::gpu::k_gemm_mxfp8_f16_tc<<<grd, 256u, 0, stream_->handle()>>>(
            a_ptr, b_ptr, c_ptr, p.M, p.N, p.K, p.alpha, p.beta);
        return check_launch();
    }
    const dim3 grd((p.N + 3u) / 4u, p.M);
    si::gpu::k_gemv_mxfp8_cuda<<<grd, 128u, 0, stream_->handle()>>>(
        a_ptr, b_ptr, c_ptr, p.M, p.N, p.K, p.alpha, p.beta);
    return check_launch();
}

} // namespace si::cuda
