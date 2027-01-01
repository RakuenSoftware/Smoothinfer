#include "cuda_device.h"
#include "../common/attn_gpu_kernels.h"
#include "../common/dflash2_gpu_kernels.h"
#include "../common/inkling2_gpu_kernels.h"

namespace si::cuda {

namespace {
inline uint32_t nvfp4_kv_soar_mode() {
    static const uint32_t m = []() -> uint32_t {
        const char* v = std::getenv("SI_KV_NVFP4_SOAR");
        if (!v || !*v) return 2u;   // Default: SOAR-LS v3 on NVFP4 K + V (2.3x lower KL!)
        if (v[0] == '0') return 3u; // Explicit opt-out to plain max/6
        if (v[0] == '1') return 1u; // SOAR-LS v3 on NVFP4 V only
        return 2u;                  // SOAR-LS v3 on NVFP4 K + V
    }();
    return m;
}

inline int sm120_fp4_attn_mode() {
    static const int mode = []() -> int {
        const char* v = std::getenv("SI_CUDA_FA2_SM120_FP4_MODE");
        if (!v || !*v) return -1;
        if (v[0] == '0') return 0;
        if (v[0] == '1') return 1;
        if (v[0] == '2') return 2;
        if (v[0] == '3') return 3;
        if (v[0] == '4') return 4;
        return -1;
    }();
    return mode;
}

inline uint32_t sm120_base_kv_dt(uint32_t dt) noexcept {
    if (dt == 11u || dt == 13u || dt == 15u) return 9u;
    if (dt == 12u || dt == 14u || dt == 16u) return 10u;
    return dt;
}

inline uint32_t sm120_fp4_br(uint32_t hd, uint32_t dt, bool hq) {
    (void)hq;
    const uint32_t bdt = sm120_base_kv_dt(dt);
    if (hd == 64u)  return 128u;               // kDWarps=1
    if (hd == 128u) return (bdt == 9u) ? 64u : 128u; // dt=9: kBr=64 (2 CTAs/SM); dt=10/5: kBr=128 (2x Q-rows!)
    if (hd == 512u && bdt == 10u) return 16u;  // kDWarps=8 (91.7 KB SMEM <= 99 KB, native OMMA.SF!)
    return 32u;                                // kDWarps=4 for HD=256 and HD=512(dt=5/9)
}

inline std::size_t sm120_fp4_total_smem(uint32_t hd, uint32_t dt, bool hq) {
    const uint32_t bdt = sm120_base_kv_dt(dt);
    const uint32_t br = sm120_fp4_br(hd, dt, hq);
    const uint32_t d_warps = 128u / br;
    const uint32_t k_chunk_h = (hd == 512u && bdt == 10u) ? 256u : hd;
    const uint32_t qp = (bdt == 5u) ? (hq ? 6u : 1u)
                      : (hq ? 2u : 1u);
    const std::size_t q_b = (bdt == 10u)
        ? (static_cast<std::size_t>(qp) * br * (hd + 8u) * sizeof(half))
        : ((bdt == 9u)
            ? (static_cast<std::size_t>(qp) * br * (hd + 16u))
            : (static_cast<std::size_t>(qp) * br * ((hd >> 3u) + 1u) * sizeof(uint32_t)));
    const std::size_t k_b = (bdt == 10u)
        ? (static_cast<std::size_t>(64u) * (k_chunk_h + 8u) * sizeof(half))
        : ((bdt == 9u)
            ? (static_cast<std::size_t>(64u) * (hd + 16u))
            : (static_cast<std::size_t>(64u) * ((hd >> 3u) + 1u) * sizeof(uint32_t)));
    const std::size_t k_reg_b = (d_warps > 1u && k_b < 16384u) ? std::size_t{16384u} : k_b;
    const std::size_t vt_planes = (dt >= 11u && dt <= 14u && hd <= 256u) ? 2u : 1u;
    const std::size_t vt_b = vt_planes * static_cast<std::size_t>(hd) * 9u * sizeof(uint32_t);
    const bool alias_kv = (hd == 512u) || (hd == 256u && bdt == 10u) || (hd == 128u && bdt == 10u && dt >= 11u && dt <= 14u);
    const std::size_t dyn_b = alias_kv
        ? (((q_b + 15u) & ~std::size_t{15u}) + std::max(k_reg_b, vt_b))
        : (((q_b + k_reg_b + 15u) & ~std::size_t{15u}) + vt_b);
    const uint32_t nblk16 = hd >> 4u;
    const uint32_t vsc_w = (nblk16 + 3u) >> 2u;
    const std::size_t static_b =
        static_cast<std::size_t>(br) * 4u +
        ((bdt == 5u) ? (static_cast<std::size_t>(br + 64u) * vsc_w * 4u) : 12u) +
        ((bdt == 9u) ? (64u * (hd >> 5u) * 4u) : 256u) +
        static_cast<std::size_t>(nblk16) * 64u * 4u * (((dt == 13u || dt == 14u) && hd <= 256u) || (dt == 15u || dt == 16u) ? 2u : 1u) + 256u;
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

void launch_decode_sm120_fp4(
    cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt,
    bool split_k, uint32_t num_splits, float* partial_o, float* partial_ml,
    const uint32_t* pos_ptr);

bool prewarm_sm120_e0m3(int dev_id, int cc_major, int cc_minor);
bool has_sm120_e0m3_runtime(int dev_id, int cc_major, int cc_minor);
bool launch_fa2_sm120_e0m3(
    int dev_id, cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt, uint32_t g_pack,
    bool split_k, uint32_t num_splits, float* partial_o, float* partial_ml,
    const uint32_t* pos_ptr);
bool launch_decode_sm120_e0m3(
    int dev_id, cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt,
    bool split_k, uint32_t num_splits, float* partial_o, float* partial_ml,
    const uint32_t* pos_ptr, bool use_pdl = false);

void CudaDevice::init_attn_runtime() {
    prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_qk_norm_rope));
    if (has_fp4_mma_) {
        (void)prewarm_sm120_e0m3(dev_id_, cc_major_, cc_minor_);
    }
}

QsBackendCaps CudaDevice::qs_caps() const noexcept {
    QsBackendCaps caps{};
    caps.has_dp4a = (cc_major_ > 6) || (cc_major_ == 6 && cc_minor_ >= 1);
    caps.has_fp16_mma = has_tensor_cores_;
    caps.has_int8_mma = has_int8_mma_;
    caps.has_fp8_mma = (cc_major_ > 8) || (cc_major_ == 8 && cc_minor_ >= 9);
    caps.has_fp4_mma = has_fp4_mma_;
    caps.has_sm120_e0m3 = has_fp4_mma_ && has_sm120_e0m3_runtime(dev_id_, cc_major_, cc_minor_);
    caps.supports_packed_int4_kv = true;
    caps.supports_multiplane_gemm = (has_fp4_tc_ || has_tensor_cores_ || caps.has_dp4a);
    caps.max_act_planes = has_fp4_tc_ ? 3u : 2u;
    if (caps.has_sm120_e0m3) {
        caps.preferred_kv_arith = QsArithmetic::GpuSm120E0M3;
    } else if (caps.has_int8_mma) {
        caps.preferred_kv_arith = QsArithmetic::GpuInt8Mma;
    } else if (caps.has_dp4a) {
        caps.preferred_kv_arith = QsArithmetic::GpuDp4a;
    } else {
        caps.preferred_kv_arith = QsArithmetic::ScalarF32;
    }
    if (caps.has_fp4_mma || has_fp4_tc_) {
        caps.preferred_gemm_arith = QsArithmetic::GpuFp4Mma;
    } else if (caps.has_int8_mma) {
        caps.preferred_gemm_arith = QsArithmetic::GpuInt8Mma;
    } else if (caps.has_fp16_mma) {
        caps.preferred_gemm_arith = QsArithmetic::GpuFp16Wmma;
    } else if (caps.has_dp4a) {
        caps.preferred_gemm_arith = QsArithmetic::GpuDp4a;
    } else {
        caps.preferred_gemm_arith = QsArithmetic::ScalarF32;
    }
    return caps;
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
    const bool is_kpc_m1 = (dt >= 21u && dt <= 23u && p.tokens == 1u);
    if (p.tokens == 0u || p.head_dim == 0u || p.head_dim > 512u || (p.head_dim & 1u) != 0u ||
        (!is_kpc_m1 && dt != 0u && dt != 1u && dt != 2u && (dt < 5u || dt > 20u))) {
        return Status::unimplemented("cuda op_qk_norm_rope_kv_store: unsupported kv_dtype/head_dim");
    }
    cudaSetDevice(dev_id_);
    const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                           (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                           (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                           (p.v_norm ? 64u : 0u) | (p.rope_proportional ? 128u : 0u);
    dim3 grd(p.tokens, p.n_q_heads + 2u * p.n_kv_heads);
    const auto launch_qk_kv = [&](auto kernel_fn) {
        si::gpu::si_launch_pdl(has_pdl_ && p.tokens == 1u, grd, dim3(64u), stream_->handle(),
            kernel_fn,
            static_cast<float*>(q.native_handle()),
            static_cast<const float*>(k_src.native_handle()),
            static_cast<const float*>(v_src.native_handle()),
            q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
            k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
            static_cast<uint32_t*>(k_dst.native_handle()),
            static_cast<uint32_t*>(v_dst.native_handle()),
            p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
            p.rope_dim, dt | ((dt == 5u) ? (nvfp4_kv_soar_mode() << 8u) : 0u), capturing_graph_ ? d_pos_ : nullptr);
    };
    switch (dt) {
        case  2u: launch_qk_kv(si::gpu::k_qk_norm_rope_kv_store_qs<2>);  break;
        case 15u: launch_qk_kv(si::gpu::k_qk_norm_rope_kv_store_qs<15>); break;
        case 17u: launch_qk_kv(si::gpu::k_qk_norm_rope_kv_store_qs<17>); break;
        case 18u: launch_qk_kv(si::gpu::k_qk_norm_rope_kv_store_qs<18>); break;
        case 19u: launch_qk_kv(si::gpu::k_qk_norm_rope_kv_store_qs<19>); break;
        case 20u: launch_qk_kv(si::gpu::k_qk_norm_rope_kv_store_qs<20>); break;
        case 21u:
        case 22u:
        case 23u: {
            const uint32_t bdim_kpc = (p.head_dim >= 128u && (p.head_dim & 31u) == 0u) ? 128u : 64u;
            auto launch_kpc = [&]<uint32_t VBITS>() {
                si::gpu::si_launch_pdl(has_pdl_ && p.tokens == 1u, grd, dim3(bdim_kpc), stream_->handle(),
                    si::gpu::k_qk_norm_rope_kv_store_kpc<VBITS>,
                    static_cast<float*>(q.native_handle()),
                    static_cast<const float*>(k_src.native_handle()),
                    static_cast<const float*>(v_src.native_handle()),
                    q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
                    k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
                    static_cast<uint32_t*>(k_dst.native_handle()),
                    static_cast<uint32_t*>(v_dst.native_handle()),
                    p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
                    p.rope_dim, capturing_graph_ ? d_pos_ : nullptr);
            };
            if      (dt == 21u) launch_kpc.template operator()<4u>();
            else if (dt == 22u) launch_kpc.template operator()<5u>();
            else                launch_kpc.template operator()<6u>();
            break;
        }
        default:  launch_qk_kv(si::gpu::k_qk_norm_rope_kv_store);        break;
    }
    return check_launch();
}

Status CudaDevice::op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                   Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) {
    if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if (kv_dtype_is_kpc(p.kv_dtype)) {
        const uint32_t* pos_ptr = capturing_graph_ ? d_pos_ : nullptr;
        if (p.seq_q == 1u && p.head_dim <= 512u) {
            dim3 grd_m1(p.n_kv_heads, 2u);
            const uint32_t bdim_m1 = (p.head_dim >= 128u && (p.head_dim & 31u) == 0u) ? 128u : 64u;
            auto launch_m1 = [&]<uint32_t VBITS>() {
                si::gpu::si_launch_pdl(has_pdl_, grd_m1, dim3(bdim_m1), stream_->handle(),
                    si::gpu::k_kv_store_kpc_m1<VBITS>,
                    static_cast<const float*>(k_src.native_handle()),
                    static_cast<const float*>(v_src.native_handle()),
                    static_cast<uint8_t*>(k_dst.native_handle()),
                    static_cast<uint32_t*>(v_dst.native_handle()),
                    p.n_kv_heads, p.head_dim, p.dst_pos_offset, pos_ptr);
            };
            if      (p.kv_dtype == KVDType::K4_INT4) launch_m1.template operator()<4u>();
            else if (p.kv_dtype == KVDType::K5_INT5) launch_m1.template operator()<5u>();
            else                                     launch_m1.template operator()<6u>();
            return check_launch();
        }
        const uint32_t num_pages = pos_ptr
            ? ((p.seq_q == 1u) ? 1u : (kv_kpc_num_pages(p.seq_q) + 1u))
            : (kv_kpc_tok_page(p.dst_pos_offset + p.seq_q - 1u) - kv_kpc_tok_page(p.dst_pos_offset) + 1u);
        dim3 grd_k(num_pages, p.n_kv_heads);
        dim3 grd_v(p.seq_q * p.n_kv_heads);
        const uint32_t bdim_v = (p.head_dim >= 128u && (p.head_dim & 31u) == 0u) ? 128u : 64u;
        si::gpu::k_kv_store_kpc_k<<<grd_k, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(k_src.native_handle()),
            static_cast<uint8_t*>(k_dst.native_handle()),
            p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, pos_ptr);
        auto launch_v = [&]<uint32_t VBITS>() {
            si::gpu::k_kv_store_kpc_v<VBITS><<<grd_v, bdim_v, 0, stream_->handle()>>>(
                static_cast<const float*>(v_src.native_handle()),
                static_cast<uint32_t*>(v_dst.native_handle()),
                p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, pos_ptr);
        };
        if      (p.kv_dtype == KVDType::K4_INT4) launch_v.template operator()<4u>();
        else if (p.kv_dtype == KVDType::K5_INT5) launch_v.template operator()<5u>();
        else                                     launch_v.template operator()<6u>();
        return check_launch();
    }
    dim3 grd(p.seq_q * p.n_kv_heads, 2u);
    si::gpu::k_kv_store<<<grd, 64u, 0, stream_->handle()>>>(
        static_cast<const float*>(k_src.native_handle()),
        static_cast<const float*>(v_src.native_handle()),
        static_cast<uint32_t*>(k_dst.native_handle()),
        static_cast<uint32_t*>(v_dst.native_handle()),
        p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype) | ((p.kv_dtype == KVDType::NVFP4) ? (nvfp4_kv_soar_mode() << 8u) : 0u),
        capturing_graph_ ? d_pos_ : nullptr);
    return check_launch();
}

namespace {

struct GqaTileGrid {
    uint32_t g_pack;
    uint32_t q_blks;
    uint32_t h_blks;
};

GqaTileGrid compute_gqa_grid(uint32_t seq_q, uint32_t n_heads, uint32_t n_kv_heads,
                             uint32_t br, uint32_t max_g_pack) noexcept {
    const uint32_t gqa = n_heads / n_kv_heads;
    uint32_t g_pack = 1u;
    if (max_g_pack >= 16u && gqa >= 16u && (gqa % 16u == 0u)) g_pack = 16u;
    else if (max_g_pack >= 8u && gqa >= 8u && (gqa % 8u == 0u)) g_pack = 8u;
    else if (max_g_pack >= 4u && gqa >= 4u && (gqa % 4u == 0u)) g_pack = 4u;
    const uint32_t q_per_blk = br / g_pack;
    const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
    return GqaTileGrid{
        g_pack,
        (seq_q + q_per_blk - 1u) / q_per_blk,
        n_kv_heads * g_grps,
    };
}

template <auto KernelFn>
void configure_optin_smem_once(std::size_t dyn_smem) noexcept {
    static bool s_configured = false;
    if (!s_configured) {
        (void)cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(dyn_smem));
        s_configured = true;
    }
}

template <typename Fn>
void dispatch_hd_64_128_256(uint32_t head_dim, Fn&& fn) {
    if      (head_dim == 256u) fn.template operator()<256u>();
    else if (head_dim == 128u) fn.template operator()<128u>();
    else                       fn.template operator()<64u>();
}

GqaTileGrid compute_gqa_grid_sm_aware(uint32_t seq_q, uint32_t n_heads, uint32_t n_kv_heads,
                                      uint32_t br, uint32_t num_sms) noexcept {
    const uint32_t gqa = n_heads / n_kv_heads;
    uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                    : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                    : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
    auto ctas_for_gp = [&](uint32_t gp) -> uint32_t {
        const uint32_t qpb = br / gp;
        const uint32_t grps = (gp == 1u) ? gqa : (gqa / gp);
        return ((seq_q + qpb - 1u) / qpb) * n_kv_heads * grps;
    };
    while (g_pack > 1u && ctas_for_gp(g_pack) < num_sms) {
        if      (g_pack == 16u) g_pack = 8u;
        else if (g_pack == 8u)  g_pack = 4u;
        else                    g_pack = 1u;
    }
    const uint32_t q_per_blk = br / g_pack;
    const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
    return GqaTileGrid{
        g_pack,
        (seq_q + q_per_blk - 1u) / q_per_blk,
        n_kv_heads * g_grps,
    };
}

template <typename Fn>
void dispatch_gpack_1_4_8_16(uint32_t g_pack, Fn&& fn) {
    if      (g_pack == 16u) fn.template operator()<16u>();
    else if (g_pack == 8u)  fn.template operator()<8u>();
    else if (g_pack == 4u)  fn.template operator()<4u>();
    else                    fn.template operator()<1u>();
}

template <typename Fn>
void dispatch_kv_dt_i8_fp(uint32_t kv_dt, Fn&& fn) {
    if      (kv_dt == 5u)  fn.template operator()<5u>();
    else if (kv_dt == 6u)  fn.template operator()<6u>();
    else if (kv_dt == 7u)  fn.template operator()<7u>();
    else if (kv_dt == 8u)  fn.template operator()<8u>();
    else if (kv_dt == 9u)  fn.template operator()<9u>();
    else if (kv_dt == 11u) fn.template operator()<11u>();
    else if (kv_dt == 12u) fn.template operator()<12u>();
    else if (kv_dt == 13u) fn.template operator()<13u>();
    else if (kv_dt == 14u) fn.template operator()<14u>();
    else if (kv_dt == 15u) fn.template operator()<15u>();
    else if (kv_dt == 16u) fn.template operator()<16u>();
    else if (kv_dt == 17u) fn.template operator()<17u>();
    else if (kv_dt == 18u) fn.template operator()<18u>();
    else if (kv_dt == 19u) fn.template operator()<19u>();
    else if (kv_dt == 20u) fn.template operator()<20u>();
    else                   fn.template operator()<2u>();
}

} // namespace

Status CudaDevice::launch_attention_reduce(const Buffer& po, const Buffer& ml, Buffer& out,
                                           uint32_t n_heads, uint32_t seq_q, uint32_t head_dim,
                                           uint32_t num_splits, uint32_t kv_dt,
                                           uint32_t red_blk, bool use_pdl,
                                           RadGgmlQ8_1* out_q8) {
    // Parallelize across splits (up to 8 groups of hd4 threads) whenever num_splits >= 4 on standard HD<=256!
    const uint32_t base_dt = kv_dt & 0xFFu;
    uint32_t eff_blk = red_blk;
    if (base_dt != 3u && base_dt != 4u && num_splits >= 4u) {
        if      (head_dim == 64u)  eff_blk = std::max<uint32_t>(eff_blk, 128u);
        else if (head_dim == 128u) eff_blk = std::max<uint32_t>(eff_blk, 256u);
        else if (head_dim == 256u) eff_blk = std::max<uint32_t>(eff_blk, 256u);
    }
    dim3 red_grd(n_heads, seq_q);
    if (use_pdl) {
        si::gpu::si_launch_pdl(true, red_grd, dim3(eff_blk), stream_->handle(),
            si::gpu::k_attention_reduce,
            static_cast<const float*>(po.native_handle()),
            static_cast<const float*>(ml.native_handle()),
            static_cast<float*>(out.native_handle()),
            n_heads, head_dim, num_splits, kv_dt, out_q8);
    } else {
        si::gpu::k_attention_reduce<<<red_grd, eff_blk, 0, stream_->handle()>>>(
            static_cast<const float*>(po.native_handle()),
            static_cast<const float*>(ml.native_handle()),
            static_cast<float*>(out.native_handle()),
            n_heads, head_dim, num_splits, kv_dt, out_q8);
    }
    Status st = check_launch();
    if (st && out_q8 && seq_q == 1u && (head_dim & 31u) == 0u && head_dim <= 512u && (eff_blk & 31u) == 0u) {
        q8_preq_commit(out, n_heads * head_dim);
    }
    return st;
}

bool CudaDevice::try_attention_splitk_fa2_i8(const Buffer& q, const Buffer& k, const Buffer& v,
                                             Buffer& out, const AttentionParams& p,
                                             float scale, uint32_t kv_dt, Status& out_st) {
    // Split-K Multi-Q INT8/FP4 Tensor Core FlashDecoding for seq_q=8..16 (e.g., DFlash2 M=16 verify):
    // reads K/V ONCE per q_per_blk (8x less KV bandwidth than k_attention_splitk_gqa) + TC!
    static const bool disable_nvfp4_fa2_sk = env_flag_enabled("SI_DISABLE_NVFP4_FA2_I8");
    static const bool disable_splitk_fa2_i8 = env_flag_enabled("SI_DISABLE_SPLITK_FA2_I8");
    const std::size_t fa2_i8_smem = (128u + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t);
    const bool is_e0m3_dt = (kv_dt >= 11u && kv_dt <= 16u);
    const bool allow_e0m3_sk = is_e0m3_dt && has_fp4_mma_ && !disable_nvfp4_fa2_sk &&
        (sm120_fp4_attn_mode() != 0) && has_sm120_e0m3_runtime(dev_id_, cc_major_, cc_minor_);
    const bool allow_int4_i8_sk = (kv_dt >= 11u && kv_dt <= 20u) && !disable_nvfp4_fa2_sk;
    const bool allow_qs4_sk = (kv_dt == 10u && has_fp4_mma_ && !disable_nvfp4_fa2_sk) || allow_e0m3_sk;
    if (disable_splitk_fa2_i8 || !has_tensor_cores_ || !has_int8_mma_ ||
        (!allow_e0m3_sk && fa2_i8_smem > max_optin_smem_) || p.seq_q < 8u || p.seq_q > 16u ||
        !(kv_dt == 2u || ((kv_dt >= 5u && kv_dt <= 9u) && !disable_nvfp4_fa2_sk) || allow_qs4_sk || allow_int4_i8_sk) ||
        !(p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || (allow_qs4_sk && p.head_dim == 512u)) ||
        (p.n_heads % p.n_kv_heads != 0u)) {
        return false;
    }
    const uint32_t max_kv_all = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
    const uint32_t q0_max = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
    const uint32_t min_kv_all = (p.sliding_window > 0u && q0_max > p.sliding_window)
                                    ? (q0_max - p.sliding_window) : 0u;
    const uint32_t eff_span = (max_kv_all > min_kv_all) ? (max_kv_all - min_kv_all) : 0u;
    if (eff_span < 128u) return false;

    const int fp4_mode = sm120_fp4_attn_mode();
    const bool sm120_eligible_sk = (kv_dt == 10u || kv_dt == 9u || kv_dt == 5u) || allow_e0m3_sk;
    const bool auto_sm120_fp4_sk = (fp4_mode < 0) && sm120_eligible_sk;
    const bool want_sm120_fp4_sk = has_fp4_mma_ && sm120_eligible_sk &&
        (fp4_mode >= 1 || auto_sm120_fp4_sk) &&
        (sm120_fp4_total_smem(p.head_dim, kv_dt, is_e0m3_dt) <= max_optin_smem_);
    if (kv_dt == 10u && !want_sm120_fp4_sk) return false;
    static const bool env_hi_q = env_flag_enabled("SI_CUDA_FA2_HI_PREC_Q");
    static const bool env_lo_q = env_flag_enabled("SI_CUDA_FA2_NO_HI_PREC_Q");
    const bool use_hi_q_fp4 = !env_lo_q &&
        (sm120_fp4_total_smem(p.head_dim, kv_dt, true) <= max_optin_smem_) &&
        (env_hi_q || true);
    const uint32_t sk_br = want_sm120_fp4_sk ? sm120_fp4_br(p.head_dim, kv_dt, use_hi_q_fp4) : 128u;
    const GqaTileGrid g = compute_gqa_grid(p.seq_q, p.n_heads, p.n_kv_heads, sk_br, 16u);
    const uint32_t base_blks = g.q_blks * g.h_blks;
    const uint32_t n_tiles_kv = want_sm120_fp4_sk ? ((eff_span + 63u) >> 6u) : ((eff_span + 31u) >> 5u);
    const uint32_t target_splits = std::min<uint32_t>(
        32u, std::max<uint32_t>(1u, (std::max<uint32_t>(16u, num_sms_) + base_blks - 1u) / base_blks));
    const uint32_t num_splits = capturing_graph_
        ? target_splits
        : std::min<uint32_t>(target_splits, std::max<uint32_t>(1u, n_tiles_kv));
    if (num_splits > 1u || !capturing_graph_) {
        const std::size_t max_po = static_cast<std::size_t>(p.seq_q) * p.n_heads * 32u * p.head_dim * sizeof(float);
        const std::size_t max_ml = static_cast<std::size_t>(p.seq_q) * p.n_heads * 32u * 2u * sizeof(float);
        const std::size_t need_po = capturing_graph_
            ? (static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * p.head_dim * sizeof(float))
            : max_po;
        const std::size_t need_ml = capturing_graph_
            ? (static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * 2u * sizeof(float))
            : max_ml;
        if (!ensure_dev_buf_opt(fa2_splitk_po_, need_po, max_po) ||
            !ensure_dev_buf_opt(fa2_splitk_ml_, need_ml, max_ml)) {
            return false;
        }
    }

    dim3 grd(g.q_blks, g.h_blks, num_splits);
    if (want_sm120_fp4_sk) {
        if (is_e0m3_dt) {
            if (!launch_fa2_sm120_e0m3(
                    dev_id_, stream_->handle(), grd,
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                    p.head_dim, kv_dt, g.g_pack, num_splits > 1u,
                    num_splits,
                    (num_splits > 1u) ? static_cast<float*>(fa2_splitk_po_->native_handle()) : nullptr,
                    (num_splits > 1u) ? static_cast<float*>(fa2_splitk_ml_->native_handle()) : nullptr,
                    capturing_graph_ ? d_pos_ : nullptr)) {
                return false;
            }
        } else {
            const int p_lvls = (fp4_mode >= 1) ? fp4_mode : 4;
            launch_fa2_sm120_fp4(
                stream_->handle(), grd,
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                p.head_dim, kv_dt, g.g_pack, num_splits > 1u, use_hi_q_fp4, p_lvls,
                num_splits,
                (num_splits > 1u) ? static_cast<float*>(fa2_splitk_po_->native_handle()) : nullptr,
                (num_splits > 1u) ? static_cast<float*>(fa2_splitk_ml_->native_handle()) : nullptr,
                capturing_graph_ ? d_pos_ : nullptr);
        }
        out_st = check_launch();
        if (!out_st || num_splits <= 1u) return true;
        const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
        out_st = launch_attention_reduce(*fa2_splitk_po_, *fa2_splitk_ml_, out,
                                         p.n_heads, p.seq_q, p.head_dim, num_splits, kv_dt | 0x10000u, red_blk, false);
        return true;
    }

    const bool is_f16_pv_sk = (kv_dt >= 15u && kv_dt <= 20u);
    const bool is_f16_k_sk  = (kv_dt == 16u || kv_dt == 20u);
    const bool can_per32_q_sk = (is_f16_pv_sk && !is_f16_k_sk);
    const std::size_t hi_smem_req = is_f16_pv_sk
        ? ((p.head_dim <= 128u && !is_f16_k_sk)
            ? ((256u + 32u) * p.head_dim + p.head_dim * 16u * sizeof(uint32_t))
            : (256u * p.head_dim + std::max<std::size_t>((is_f16_k_sk ? 64u : 32u) * p.head_dim, p.head_dim * 16u * sizeof(uint32_t))))
        : ((256u + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t));
    // For qs4..qs8 (Q8_0 K + FP16-TC PV), HQ=false uses per-32 INT8 Q (1 plane, 1 MMA/blk) for real scaled attention;
    // unscaled (scale > 0.25) or SI_CUDA_FA2_HI_PREC_Q=1 uses 15-bit 2-plane Q (HQ=true).
    const bool use_hi_q = !env_lo_q && (hi_smem_req + 2048u <= max_optin_smem_) &&
                          (env_hi_q || !can_per32_q_sk || (scale > 0.25f));
    auto launch_sk = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V, bool SK, bool HQ>() {
        constexpr std::size_t kDynSmem = si::gpu::fa2_i8_tc_dyn_smem<HD_V, DT_V, HQ>();
        if constexpr (kDynSmem > 24576u) {
            configure_optin_smem_once<si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, SK, HQ>>(kDynSmem);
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
    dispatch_hd_64_128_256(p.head_dim, [&]<uint32_t HD_V>() {
        dispatch_gpack_1_4_8_16(g.g_pack, [&]<uint32_t GP>() {
            dispatch_kv_dt_i8_fp(kv_dt, [&]<uint32_t DT_V>() {
                if (num_splits > 1u) {
                    if (use_hi_q) launch_sk.template operator()<HD_V, GP, DT_V, true, true>();
                    else          launch_sk.template operator()<HD_V, GP, DT_V, true, false>();
                } else {
                    if (use_hi_q) launch_sk.template operator()<HD_V, GP, DT_V, false, true>();
                    else          launch_sk.template operator()<HD_V, GP, DT_V, false, false>();
                }
            });
        });
    });
    out_st = check_launch();
    if (!out_st || num_splits <= 1u) return true;
    const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
    out_st = launch_attention_reduce(*fa2_splitk_po_, *fa2_splitk_ml_, out,
                                     p.n_heads, p.seq_q, p.head_dim, num_splits, kv_dt | 0x10000u, red_blk, false);
    return true;
}

bool CudaDevice::try_attention_decode_splitk(const Buffer& q, const Buffer& k, const Buffer& v,
                                             Buffer& out, const AttentionParams& p,
                                             float scale, uint32_t kv_dt, Status& out_st) {
    if (p.seq_q < 1u || p.seq_q > 16u) return false;
    if (try_attention_splitk_fa2_i8(q, k, v, out, p, scale, kv_dt, out_st)) return true;

    // Native Blackwell SM120 OMMA.SF.16864 Quad-P decode for ALL NVFP4/Q8_NVFP4/F16_NVFP4 shapes
    // (seq_q=1..16, HD=64/128/256/512, any seq_kv >= 1): ZERO float extraction or INT8 expansion of NVFP4 KV!
    const bool is_e0m3_dec = (kv_dt >= 11u && kv_dt <= 16u) &&
        has_sm120_e0m3_runtime(dev_id_, cc_major_, cc_minor_);
    if (has_fp4_mma_ && (sm120_fp4_attn_mode() != 0) &&
        (kv_dt == 5u || kv_dt == 9u || kv_dt == 10u || is_e0m3_dec) &&
        (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u) &&
        p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads == 0u)) {
        const uint32_t gqa = p.n_heads / p.n_kv_heads;
        const uint32_t q_per_blk = (gqa <= 16u) ? (16u / gqa) : 1u;
        const uint32_t h_groups  = (gqa <= 16u) ? 1u : ((gqa + 15u) >> 4u);
        const uint32_t q_blks    = (p.seq_q + q_per_blk - 1u) / q_per_blk;
        const uint32_t h_blks    = p.n_kv_heads * h_groups;
        const uint32_t base_blks = q_blks * h_blks;

        const uint32_t max_kv_all = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
        const uint32_t q0_max     = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
        const uint32_t min_kv_all = (p.sliding_window > 0u && q0_max > p.sliding_window)
                                        ? (q0_max - p.sliding_window) : 0u;
        const uint32_t eff_span   = (max_kv_all > min_kv_all) ? (max_kv_all - min_kv_all) : 0u;
        const uint32_t n_tiles_kv = std::max<uint32_t>(1u, (eff_span + 63u) >> 6u);
        const uint32_t cap_splits = (p.seq_q == 1u && p.sliding_window > 0u && p.sliding_window <= 2048u)
            ? 32u : ((p.seq_q == 1u) ? 128u : 16u);
        const uint32_t desired_ctas = (p.seq_q == 1u && eff_span >= 4096u)
            ? std::max<uint32_t>(96u, num_sms_ * 4u)
            : ((p.seq_q == 1u && eff_span >= 1024u)
                ? std::max<uint32_t>(96u, num_sms_ * (capturing_graph_ ? 3u : 3u))
                : (capturing_graph_ ? 96u : std::max<uint32_t>(32u, num_sms_ * 2u)));
        const uint32_t target_splits = std::min<uint32_t>(
            cap_splits, std::max<uint32_t>(1u, (desired_ctas + base_blks - 1u) / base_blks));
        const uint32_t num_splits = capturing_graph_
            ? target_splits
            : std::min<uint32_t>(target_splits, n_tiles_kv);

        // Pre-warm split-K scratch to full kMaxSplits on warmup so hybrid sliding_window + full_attention
        // layers never trigger a reallocation during CUDA decode graph capture!
        const uint32_t kMaxDecSplits = (p.seq_q == 1u) ? 128u : ((p.seq_q <= 12u) ? 16u : 12u);
        const uint32_t split_q_pre   = (p.seq_q == 1u) ? 1u : p.seq_q;
        const std::size_t max_po_b   = static_cast<std::size_t>(split_q_pre) * p.n_heads * kMaxDecSplits * p.head_dim * sizeof(float);
        const std::size_t max_ml_b   = static_cast<std::size_t>(split_q_pre) * p.n_heads * kMaxDecSplits * 2u * sizeof(float);
        const std::size_t alloc_po_b = std::max<std::size_t>(max_po_b, static_cast<std::size_t>(12u * 16u) * p.n_heads * p.head_dim * sizeof(float));
        const std::size_t alloc_ml_b = std::max<std::size_t>(max_ml_b, static_cast<std::size_t>(12u * 16u) * p.n_heads * 2u * sizeof(float));
        if (num_splits > 1u || !capturing_graph_) {
            const std::size_t req_po = capturing_graph_
                ? (static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * p.head_dim * sizeof(float))
                : max_po_b;
            const std::size_t req_ml = capturing_graph_
                ? (static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * 2u * sizeof(float))
                : max_ml_b;
            if (Status sb = ensure_dev_buf(splitk_po_, req_po, alloc_po_b); !sb) { out_st = sb; return true; }
            if (Status sb = ensure_dev_buf(splitk_ml_, req_ml, alloc_ml_b); !sb) { out_st = sb; return true; }
        }

        dim3 grd(q_blks, h_blks, num_splits);
        if (is_e0m3_dec) {
            if (!launch_decode_sm120_e0m3(
                    dev_id_, stream_->handle(), grd,
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                    p.head_dim, kv_dt, num_splits > 1u, num_splits,
                    (num_splits > 1u) ? static_cast<float*>(splitk_po_->native_handle()) : nullptr,
                    (num_splits > 1u) ? static_cast<float*>(splitk_ml_->native_handle()) : nullptr,
                    capturing_graph_ ? d_pos_ : nullptr,
                    has_pdl_ && p.seq_q == 1u)) {
                return false;
            }
        } else {
            launch_decode_sm120_fp4(
                stream_->handle(), grd,
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                p.head_dim, kv_dt, num_splits > 1u, num_splits,
                (num_splits > 1u) ? static_cast<float*>(splitk_po_->native_handle()) : nullptr,
                (num_splits > 1u) ? static_cast<float*>(splitk_ml_->native_handle()) : nullptr,
                capturing_graph_ ? d_pos_ : nullptr);
        }
        out_st = check_launch();
        if (!out_st || num_splits <= 1u) return true;
        const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
        RadGgmlQ8_1* out_q8 = (p.emit_q8_preq && p.seq_q == 1u && !p.out_gate &&
                               kv_dt != 3u && kv_dt != 4u &&
                               (p.head_dim & 31u) == 0u && p.head_dim <= 512u)
            ? q8_preq_prepare(p.n_heads * p.head_dim) : nullptr;
        out_st = launch_attention_reduce(*splitk_po_, *splitk_ml_, out,
                                         p.n_heads, p.seq_q, p.head_dim, num_splits, kv_dt | 0x10000u, red_blk,
                                         has_pdl_ && p.seq_q == 1u, out_q8);
        return true;
    }

    // Pre-warm split-K scratch for seq_q=1..16 (12*16 = 16*12 = 192 splits) so multi-slot graphs never reallocate!
    const uint32_t kMaxSplits = (p.seq_q == 1u) ? 128u : ((p.seq_q <= 12u) ? 16u : 12u);
    const uint32_t split_q = (p.seq_q == 1u) ? 1u : p.seq_q;
    const std::size_t max_po_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * p.head_dim * sizeof(float);
    const std::size_t max_ml_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * 2u * sizeof(float);
    const std::size_t alloc_po_b = std::max<std::size_t>(max_po_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * p.head_dim * sizeof(float));
    const std::size_t alloc_ml_b = std::max<std::size_t>(max_ml_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * 2u * sizeof(float));
    if (Status st = ensure_dev_buf(splitk_po_, max_po_bytes, alloc_po_b); !st) { out_st = st; return true; }
    if (Status st = ensure_dev_buf(splitk_ml_, max_ml_bytes, alloc_ml_b); !st) { out_st = st; return true; }

    const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
    const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                ? (max_kv - p.sliding_window) : 0u;
    const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
    const uint32_t gqa = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
    const bool use_gqa_fast = (p.seq_q == 1u || p.causal) &&
        (gqa >= 1u && gqa <= 16u && (p.n_heads % p.n_kv_heads == 0u)) &&
        (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u) &&
        (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || (kv_dt >= 5u && kv_dt <= 20u));

    if (use_gqa_fast) {
        // Saturate all SMs without excessive empty splits in CUDA Graphs (sliding window <= 2048 -> 32 splits max!)
        const uint32_t eff_heads = p.n_kv_heads * p.seq_q;
        const uint32_t cap_splits = (p.seq_q == 1u && p.sliding_window > 0u && p.sliding_window <= 2048u)
            ? 32u : kMaxSplits;
        const uint32_t desired_ctas = (p.seq_q == 1u && span >= 4096u)
            ? std::max<uint32_t>(96u, num_sms_ * (capturing_graph_ ? 4u : 6u))
            : ((p.seq_q == 1u && span >= 1024u)
                ? std::max<uint32_t>(96u, num_sms_ * (capturing_graph_ ? 2u : 3u))
                : 96u);
        const uint32_t max_useful_splits = (p.seq_q == 1u && span >= 512u)
            ? std::max<uint32_t>(16u, span / 64u)
            : cap_splits;
        const uint32_t target_splits = std::min<uint32_t>(
            std::min<uint32_t>(cap_splits, max_useful_splits),
            std::max<uint32_t>(p.seq_q == 1u ? 16u : 8u, (desired_ctas + eff_heads - 1u) / eff_heads));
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
            else if (kv_dt == 9u)  launch_gqa.template operator()<HD_V, 9u>();
            else if (kv_dt == 10u) launch_gqa.template operator()<HD_V, 10u>();
            else if (kv_dt == 11u) launch_gqa.template operator()<HD_V, 11u>();
            else if (kv_dt == 12u) launch_gqa.template operator()<HD_V, 12u>();
            else if (kv_dt == 13u) launch_gqa.template operator()<HD_V, 13u>();
            else if (kv_dt == 14u) launch_gqa.template operator()<HD_V, 14u>();
            else if (kv_dt == 15u) launch_gqa.template operator()<HD_V, 15u>();
            else if (kv_dt == 16u) launch_gqa.template operator()<HD_V, 16u>();
            else if (kv_dt == 17u) launch_gqa.template operator()<HD_V, 17u>();
            else if (kv_dt == 18u) launch_gqa.template operator()<HD_V, 18u>();
            else if (kv_dt == 19u) launch_gqa.template operator()<HD_V, 19u>();
            else if (kv_dt == 20u) launch_gqa.template operator()<HD_V, 20u>();
            else if (kv_dt == 1u)  launch_gqa.template operator()<HD_V, 1u>();
            else                  launch_gqa.template operator()<HD_V, 0u>();
        };
        const bool use_hd64_direct = (p.head_dim == 64u) && (kv_dt == 9u || kv_dt == 5u || kv_dt == 10u) &&
            (gqa == 1u || gqa == 2u || gqa == 4u || gqa == 8u);
        if (use_hd64_direct) {
            const bool hq64 = (kv_dt != 10u) && (scale > 0.25f);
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
            if      (kv_dt == 10u) go64_gqa.template operator()<10u>();
            else if (kv_dt == 9u)  go64_gqa.template operator()<9u>();
            else                   go64_gqa.template operator()<5u>();
        } else if (p.head_dim == 512u) {
            dispatch_dt.template operator()<512u>();
        } else {
            dispatch_hd_64_128_256(p.head_dim, dispatch_dt);
        }
        out_st = check_launch();
        if (!out_st) return true;
        const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
        RadGgmlQ8_1* out_q8 = (p.emit_q8_preq && p.seq_q == 1u && !p.out_gate &&
                               kv_dt != 3u && kv_dt != 4u &&
                               (p.head_dim & 31u) == 0u && p.head_dim <= 512u)
            ? q8_preq_prepare(p.n_heads * p.head_dim) : nullptr;
        out_st = launch_attention_reduce(*splitk_po_, *splitk_ml_, out,
                                         p.n_heads, p.seq_q, p.head_dim, num_splits, kv_dt | 0x10000u,
                                         red_blk, has_pdl_ && p.seq_q == 1u, out_q8);
        return true;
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
        out_st = check_launch();
        if (!out_st) return true;
        out_st = launch_attention_reduce(*splitk_po_, *splitk_ml_, out,
                                         p.n_heads, 1u, p.head_dim, num_splits, kv_dt, 64u, false);
        return true;
    }
    return false;
}

bool CudaDevice::try_attention_prefill_hd512(const Buffer& q, const Buffer& k, const Buffer& v,
                                             Buffer& out, const AttentionParams& p,
                                             float scale, uint32_t kv_dt, Status& out_st) {
    constexpr std::size_t kDynSmem512 = 2u * 32u * (512u + 8u) * sizeof(half);
    const bool defer_qs4_512_to_sm120 = (kv_dt == 10u) && has_fp4_mma_ &&
        (sm120_fp4_attn_mode() != 0) &&
        (sm120_fp4_total_smem(512u, 10u, false) <= max_optin_smem_);
    if (defer_qs4_512_to_sm120 ||
        !has_int8_mma_ || kDynSmem512 > max_optin_smem_ || p.seq_q < 8u || p.head_dim != 512u ||
        !(kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || kv_dt == 10u) ||
        p.n_kv_heads == 0u || (p.n_heads % p.n_kv_heads != 0u)) {
        return false;
    }
    const GqaTileGrid g = compute_gqa_grid(p.seq_q, p.n_heads, p.n_kv_heads, 32u, 8u);
    dim3 grd(g.q_blks, g.h_blks);
    auto launch_512 = [&]<uint32_t GP>() {
        configure_optin_smem_once<si::gpu::k_attention_prefill_wmma_gqa<512u, GP>>(kDynSmem512);
        si::gpu::k_attention_prefill_wmma_gqa<512u, GP><<<grd, 256u, kDynSmem512, stream_->handle()>>>(
            static_cast<const float*>(q.native_handle()),
            static_cast<const uint32_t*>(k.native_handle()),
            static_cast<const uint32_t*>(v.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
    };
    if      (g.g_pack == 8u) launch_512.template operator()<8u>();
    else if (g.g_pack == 4u) launch_512.template operator()<4u>();
    else                     launch_512.template operator()<1u>();
    out_st = check_launch();
    return true;
}

bool CudaDevice::try_attention_prefill_tc(const Buffer& q, const Buffer& k, const Buffer& v,
                                          Buffer& out, const AttentionParams& p,
                                          float scale, uint32_t kv_dt, Status& out_st) {
    // All FA2/WMMA prefill attention kernels use sm_80+ mma.sync.aligned -> gate on has_int8_mma_ & opt-in smem!
    if (!has_int8_mma_ || p.seq_q < 8u ||
        !(kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || (kv_dt >= 5u && kv_dt <= 20u)) ||
        !(p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u)) {
        return false;
    }
    const uint32_t gqa = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
    const bool has_fp8_tc = (cc_major_ > 8) || (cc_major_ == 8 && cc_minor_ >= 9);
    const uint32_t fa2_br = (p.head_dim == 512u) ? 32u : 128u;
    const std::size_t i8_smem_req = (fa2_br + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t);

    // 0a. Native Ada/Hopper/Blackwell FP8 Tensor Core FA2 for FP8 (kv_dt==6, scale<=0.25);
    // MXFP8(7) & MXFP4(8) use per-32-block 15-bit Q + uint8 P INT8 FA2 below (avoids 3-bit-mantissa FP8 Q/P loss!).
    if (has_fp8_tc && p.head_dim <= 256u && i8_smem_req <= max_optin_smem_ &&
        (kv_dt == 6u) && scale <= 0.25f &&
        p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads == 0u)) {
        const GqaTileGrid g = compute_gqa_grid_sm_aware(p.seq_q, p.n_heads, p.n_kv_heads, 128u, num_sms_);
        dim3 grd(g.q_blks, g.h_blks);
        auto launch_fp8 = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V>() {
            constexpr std::size_t kDynSmem = (128u + 32u) * (HD_V + 16u) + HD_V * 9u * sizeof(uint32_t);
            if constexpr (kDynSmem > 49152u) {
                configure_optin_smem_once<si::gpu::k_attention_prefill_fa2_fp8_fp4_tc<HD_V, GP, DT_V>>(kDynSmem);
            }
            si::gpu::k_attention_prefill_fa2_fp8_fp4_tc<HD_V, GP, DT_V><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
        };
        dispatch_hd_64_128_256(p.head_dim, [&]<uint32_t HD_V>() {
            dispatch_gpack_1_4_8_16(g.g_pack, [&]<uint32_t GP>() {
                if      (kv_dt == 6u) launch_fp8.template operator()<HD_V, GP, 6u>();
                else if (kv_dt == 7u) launch_fp8.template operator()<HD_V, GP, 7u>();
                else                  launch_fp8.template operator()<HD_V, GP, 8u>();
            });
        });
        out_st = check_launch();
        return true;
    }

    // 0b. Blackwell SM120/SM121 Native FP4 Tensor Core Hybrid FA2 (OMMA.SF.16864.UE4M3.4X — ZERO NVFP4 V conversion!):
    {
        const int fp4_mode = sm120_fp4_attn_mode();
        static const bool force_e0m3_1p_pre = env_flag_enabled("SI_FORCE_SM120_E0M3_PREFILL");
        const bool is_e0m3_pre = ((kv_dt >= 11u && kv_dt <= 14u) ||
            ((kv_dt == 15u || kv_dt == 16u) && force_e0m3_1p_pre)) &&
            has_sm120_e0m3_runtime(dev_id_, cc_major_, cc_minor_);
        const bool eligible_dt = (kv_dt == 9u || kv_dt == 5u || kv_dt == 10u || is_e0m3_pre);
        const bool auto_sm120_fp4 = (fp4_mode < 0) && eligible_dt;
        const bool want_sm120_fp4 = has_fp4_mma_ && eligible_dt &&
            (fp4_mode >= 1 || auto_sm120_fp4) &&
            p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads == 0u) &&
            (sm120_fp4_total_smem(p.head_dim, kv_dt, is_e0m3_pre) <= max_optin_smem_);
        if (want_sm120_fp4) {
            static const bool env_hi_q_fp4 = env_flag_enabled("SI_CUDA_FA2_HI_PREC_Q");
            static const bool env_lo_q_fp4 = env_flag_enabled("SI_CUDA_FA2_NO_HI_PREC_Q");
            const bool use_hi_q_fp4 = is_e0m3_pre || (!env_lo_q_fp4 &&
                (sm120_fp4_total_smem(p.head_dim, kv_dt, true) <= max_optin_smem_) &&
                (env_hi_q_fp4 || true));
            const uint32_t fp4_br = sm120_fp4_br(p.head_dim, kv_dt, use_hi_q_fp4);
            const GqaTileGrid g = compute_gqa_grid_sm_aware(p.seq_q, p.n_heads, p.n_kv_heads, fp4_br, num_sms_);
            dim3 grd(g.q_blks, g.h_blks);
            if (is_e0m3_pre) {
                if (!launch_fa2_sm120_e0m3(
                        dev_id_, stream_->handle(), grd,
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                        p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                        p.head_dim, kv_dt, g.g_pack, false,
                        1u, nullptr, nullptr, nullptr)) {
                    return false;
                }
            } else {
                const int p_lvls = (fp4_mode >= 1) ? fp4_mode : 4;
                launch_fa2_sm120_fp4(
                    stream_->handle(), grd,
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                    p.head_dim, kv_dt, g.g_pack, false, use_hi_q_fp4, p_lvls,
                    1u, nullptr, nullptr, nullptr);
            }
            out_st = check_launch();
            return true;
        }
    }

    // 1. Native INT8 Tensor Core FA2 for I8 and non-SM120/portable path for NVFP4/FP8/MXFP8/MXFP4/Q8_NVFP4 & INT4 2P/J2P KV caches:
    static const bool disable_nvfp4_fa2_i8 = env_flag_enabled("SI_DISABLE_NVFP4_FA2_I8");
    const bool is_int4_2p_pre = (kv_dt >= 11u && kv_dt <= 20u);
    if (i8_smem_req <= max_optin_smem_ &&
        (kv_dt == 2u || (((kv_dt >= 5u && kv_dt <= 9u) || is_int4_2p_pre) && !disable_nvfp4_fa2_i8 && !(kv_dt == 5u && scale > 0.25f))) &&
        p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads == 0u)) {
        const GqaTileGrid g = compute_gqa_grid_sm_aware(p.seq_q, p.n_heads, p.n_kv_heads, fa2_br, num_sms_);
        dim3 grd(g.q_blks, g.h_blks);
        static const bool env_hi_q2 = env_flag_enabled("SI_CUDA_FA2_HI_PREC_Q");
        static const bool env_lo_q2 = env_flag_enabled("SI_CUDA_FA2_NO_HI_PREC_Q");
        const bool is_f16_pv2 = (kv_dt >= 15u && kv_dt <= 20u);
        const bool is_f16_k2  = (kv_dt == 12u || kv_dt == 14u || kv_dt == 16u || kv_dt == 20u);
        const bool can_per32_q2 = (is_f16_pv2 && !is_f16_k2);
        const std::size_t hi_smem_req2 = is_f16_pv2
            ? ((p.head_dim <= 128u && !is_f16_k2)
                ? ((2u * fa2_br + 32u) * p.head_dim + p.head_dim * 16u * sizeof(uint32_t))
                : ((2u * fa2_br) * p.head_dim + std::max<std::size_t>((is_f16_k2 ? 64u : 32u) * p.head_dim, p.head_dim * 16u * sizeof(uint32_t))))
            : ((2u * fa2_br + 32u) * (p.head_dim + 16u) + std::max<std::size_t>(p.head_dim * 9u * sizeof(uint32_t), 32u * (p.head_dim + 16u)));
        const std::size_t static_smem_pad = (p.head_dim == 512u) ? 20480u : 4096u;
        const bool use_hi_q2 = !env_lo_q2 && (hi_smem_req2 + static_smem_pad <= max_optin_smem_) &&
                               (env_hi_q2 || !can_per32_q2 || (scale > 0.25f));
        auto launch_i8_hq = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V, bool HQ>() {
            constexpr std::size_t kDynSmem = si::gpu::fa2_i8_tc_dyn_smem<HD_V, DT_V, HQ>();
            if constexpr (kDynSmem > 24576u) {
                configure_optin_smem_once<si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, false, HQ>>(kDynSmem);
            }
            si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, false, HQ><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
        };
        auto run_hd = [&]<uint32_t HD_V>() {
            dispatch_gpack_1_4_8_16(g.g_pack, [&]<uint32_t GP>() {
                dispatch_kv_dt_i8_fp(kv_dt, [&]<uint32_t DT_V>() {
                    if (use_hi_q2) launch_i8_hq.template operator()<HD_V, GP, DT_V, true>();
                    else           launch_i8_hq.template operator()<HD_V, GP, DT_V, false>();
                });
            });
        };
        if (p.head_dim == 512u) run_hd.template operator()<512u>();
        else                    dispatch_hd_64_128_256(p.head_dim, run_hd);
        out_st = check_launch();
        return true;
    }

    // Paths 2-4 (FP16 TC / WMMA) handle F32/F16/I8 and mixed F16_NVFP4 (10) with HD <= 256.
    if ((kv_dt > 2u && kv_dt != 10u) || p.head_dim > 256u) return false;

    // 2. FP16 Tensor Core BR128 FA2 prefill:
    const std::size_t br128_smem_req = (128u + 32u) * (p.head_dim + 8u) * sizeof(half);
    if (p.seq_q >= 64u && (p.n_heads % p.n_kv_heads == 0u) && br128_smem_req <= max_optin_smem_) {
        const GqaTileGrid g = compute_gqa_grid_sm_aware(p.seq_q, p.n_heads, p.n_kv_heads, 128u, num_sms_);
        dim3 grd(g.q_blks, g.h_blks);
        dispatch_hd_64_128_256(p.head_dim, [&]<uint32_t HD_V>() {
            dispatch_gpack_1_4_8_16(g.g_pack, [&]<uint32_t GP>() {
                constexpr std::size_t kDynSmem = (128u + 32u) * (HD_V + 8u) * sizeof(half);
                configure_optin_smem_once<si::gpu::k_attention_prefill_fa2_br128<HD_V, GP>>(kDynSmem);
                si::gpu::k_attention_prefill_fa2_br128<HD_V, GP><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            });
        });
        out_st = check_launch();
        return true;
    }

    // 3. FP16 WMMA GQA prefill (seq_q >= 32, gqa multiple of 4 or 8):
    const std::size_t gqa_smem_req = 2u * 32u * (p.head_dim + 8u) * sizeof(half);
    if (p.seq_q >= 32u && (p.n_heads % p.n_kv_heads == 0u) && gqa >= 4u &&
        ((gqa % 8u == 0u) || (gqa % 4u == 0u)) && gqa_smem_req <= max_optin_smem_) {
        const GqaTileGrid g = compute_gqa_grid(p.seq_q, p.n_heads, p.n_kv_heads, 32u, 8u);
        dim3 grd(g.q_blks, g.h_blks);
        dispatch_hd_64_128_256(p.head_dim, [&]<uint32_t HD_V>() {
            constexpr std::size_t kDynSmem = 2u * 32u * (HD_V + 8u) * sizeof(half);
            auto run_gp = [&]<uint32_t GP>() {
                si::gpu::k_attention_prefill_wmma_gqa<HD_V, GP><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            };
            if (g.g_pack == 8u) run_gp.template operator()<8u>();
            else                run_gp.template operator()<4u>();
        });
        out_st = check_launch();
        return true;
    }

    // 4. Standard FP16 WMMA prefill (seq_q >= 8):
    dim3 grd((p.seq_q + 31u) / 32u, p.n_heads);
    dispatch_hd_64_128_256(p.head_dim, [&]<uint32_t HD_V>() {
        si::gpu::k_attention_prefill_wmma<HD_V><<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(q.native_handle()),
            static_cast<const uint32_t*>(k.native_handle()),
            static_cast<const uint32_t*>(v.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
    });
    out_st = check_launch();
    return true;
}

Status CudaDevice::op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                    Buffer& out, const AttentionParams& p) {
    q8_preq_invalidate(out);
    if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
        return Status::ok();
    }
    const uint32_t k_rht = kv_k_rht_block(p.kv_dtype);
    const uint32_t v_rht = kv_v_rht_block(p.kv_dtype);
    const bool do_k_rht = (k_rht > 0u && p.head_dim >= 32u && (p.head_dim & 31u) == 0u);
    const bool do_v_rht = (v_rht > 0u && p.head_dim >= 32u && (p.head_dim & 31u) == 0u);
    if (!do_k_rht && !do_v_rht) {
        return op_attention_impl(q, k, v, out, p);
    }
    // Native in-kernel RHT fusion (zero k_rht_heads launches, zero rht_q_buf_ traffic!) covers:
    //  1) Decode/SplitK GQA & SM120 E0M3 (seq_q <= 16, HD in {64,128,256,512}, gqa in 1..16)
    //  2) Prefill FA2 INT8 TC & SM120 E0M3 (seq_q >= 8, has_int8_mma_, HD in {64,128,256,512})
    static const bool disable_nvfp4_fa2_i8 = env_flag_enabled("SI_DISABLE_NVFP4_FA2_I8");
    const bool hd_std = (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u);
    const uint32_t gqa = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
    const uint32_t fa2_br = (p.head_dim == 512u) ? 32u : 128u;
    const std::size_t i8_smem_req = (fa2_br + 32u) * (p.head_dim + 16u) + p.head_dim * 9u * sizeof(uint32_t);
    const bool dec_native = (p.seq_q >= 1u && p.seq_q <= 16u) && (p.seq_q == 1u || p.causal) &&
                            hd_std && (gqa >= 1u && gqa <= 16u);
    const bool pre_native = (p.seq_q > 16u) && has_int8_mma_ && hd_std && (gqa >= 1u) &&
                            (i8_smem_req <= max_optin_smem_) && !disable_nvfp4_fa2_i8;
    if (dec_native || pre_native || kv_dtype_is_kpc(p.kv_dtype)) {
        return op_attention_impl(q, k, v, out, p);
    }
    cudaSetDevice(dev_id_);
    const Buffer* q_eff = &q;
    if (do_k_rht) {
        const uint32_t total_qh = p.seq_q * p.n_heads;
        const std::size_t need_b = static_cast<std::size_t>(total_qh) * p.head_dim * sizeof(float);
        const std::size_t alloc_b = std::max<std::size_t>(need_b, static_cast<std::size_t>(64u) * p.n_heads * p.head_dim * sizeof(float));
        if (Status sb = ensure_dev_buf(rht_q_buf_, need_b, alloc_b); !sb) return sb;
        const uint32_t total_b32 = total_qh * (p.head_dim >> 5u);
        const uint32_t grd = (total_b32 + 7u) >> 3u;
        si::gpu::k_rht_heads<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(q.native_handle()),
            static_cast<float*>(rht_q_buf_->native_handle()),
            total_qh, p.head_dim, k_rht, 1u);
        if (Status sb = check_launch(); !sb) return sb;
        q_eff = rht_q_buf_.get();
    }
    AttentionParams p_in = p;
    if (do_v_rht) {
        p_in.out_gate = nullptr;
        p_in.emit_f16_preq = false;
        p_in.emit_q8_preq = false;
    }
    if (Status st = op_attention_impl(*q_eff, k, v, out, p_in); !st) return st;
    if (do_v_rht) {
        const uint32_t total_oh = p.seq_q * p.n_heads;
        const uint32_t total_b32 = total_oh * (p.head_dim >> 5u);
        const uint32_t grd = (total_b32 + 7u) >> 3u;
        si::gpu::k_rht_heads<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(out.native_handle()),
            static_cast<float*>(out.native_handle()),
            total_oh, p.head_dim, v_rht, 0u);
        if (Status sb = check_launch(); !sb) return sb;
    }
    return Status::ok();
}

Status CudaDevice::op_attention_impl(const Buffer& q, const Buffer& k, const Buffer& v,
                    Buffer& out, const AttentionParams& p) {
    const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
    const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 7, p.seq_q == prof_m_);

    Status st = Status::ok();
    if (kv_dtype_is_kpc(p.kv_dtype)) {
        const uint32_t gqa = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
        const bool hd_std = (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u);
        // 1. Decode Split-K path (seq_q <= 16, standard HD, gqa in 1..16)
        if (p.seq_q <= 16u && (p.seq_q == 1u || p.causal) && hd_std && gqa >= 1u && gqa <= 16u) {
            const uint32_t kMaxSplits = (p.seq_q == 1u) ? 128u : ((p.seq_q <= 12u) ? 16u : 12u);
            const uint32_t split_q = (p.seq_q == 1u) ? 1u : p.seq_q;
            const std::size_t max_po_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * p.head_dim * sizeof(float);
            const std::size_t max_ml_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * 2u * sizeof(float);
            const std::size_t alloc_po_b = std::max<std::size_t>(max_po_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * p.head_dim * sizeof(float));
            const std::size_t alloc_ml_b = std::max<std::size_t>(max_ml_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * 2u * sizeof(float));
            if (Status sb = ensure_dev_buf(splitk_po_, max_po_bytes, alloc_po_b); !sb) return sb;
            if (Status sb = ensure_dev_buf(splitk_ml_, max_ml_bytes, alloc_ml_b); !sb) return sb;

            const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;
            const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
            const uint32_t eff_heads = p.n_kv_heads * p.seq_q;
            const uint32_t cap_splits = (p.seq_q == 1u && p.sliding_window > 0u && p.sliding_window <= 2048u) ? 32u : kMaxSplits;
            const bool use_nw4 = (gqa <= 4u);
            const uint32_t n_pages_est = std::max<uint32_t>(1u, kv_kpc_num_pages(span + (p.seq_q > 1u ? (p.seq_q - 1u) : 0u)));
            // 1 full hardware wave: NWARPS=4 (128t, 10KB SMEM) fits 8 CTAs/SM, NWARPS=8 fits 4 CTAs/SM!
            const uint32_t sm_mult = (p.seq_q == 1u && span >= 512u)
                ? (use_nw4 ? 8u : 4u)
                : 2u;
            const uint32_t desired_ctas = std::max<uint32_t>(96u, num_sms_ * sm_mult);
            const uint32_t wave_splits = std::max<uint32_t>(p.seq_q == 1u ? 16u : 8u, desired_ctas / eff_heads);
            const uint32_t target_splits = std::min<uint32_t>(cap_splits, wave_splits);
            const uint32_t num_splits = capturing_graph_
                ? std::min<uint32_t>(target_splits, std::max<uint32_t>(16u, n_pages_est + 4u))
                : std::min<uint32_t>(target_splits, std::max<uint32_t>(1u, n_pages_est));
            dim3 grd(p.n_kv_heads, num_splits, p.seq_q);
            const uint32_t kpc_vbits = kv_kpc_v_bits(p.kv_dtype);
            auto launch_dec = [&]<uint32_t HD_V>() {
                auto go_vb = [&]<bool GT8, uint32_t NW, uint32_t VB>() {
                    si::gpu::si_launch_pdl(has_pdl_ && p.seq_q == 1u, grd, dim3(NW * 32u), stream_->handle(),
                        si::gpu::k_attention_kpc_decode_splitk<HD_V, GT8, NW, VB>,
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint8_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(splitk_po_->native_handle()),
                        static_cast<float*>(splitk_ml_->native_handle()),
                        min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                        scale, p.logit_softcap, p.sliding_window,
                        capturing_graph_ ? d_pos_ : nullptr);
                };
                auto go = [&]<bool GT8, uint32_t NW>() {
                    if      (kpc_vbits == 4u) go_vb.template operator()<GT8, NW, 4u>();
                    else if (kpc_vbits == 5u) go_vb.template operator()<GT8, NW, 5u>();
                    else                      go_vb.template operator()<GT8, NW, 6u>();
                };
                if      (gqa > 8u)  go.template operator()<true, 8u>();
                else if (use_nw4)   go.template operator()<false, 4u>();
                else                go.template operator()<false, 8u>();
            };
            if (p.head_dim == 512u) launch_dec.template operator()<512u>();
            else                    dispatch_hd_64_128_256(p.head_dim, launch_dec);
            if (Status sb = check_launch(); !sb) return sb;
            const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
            RadGgmlQ8_1* out_q8 = (p.emit_q8_preq && p.seq_q == 1u && !p.out_gate &&
                                   (p.head_dim & 31u) == 0u && p.head_dim <= 512u)
                ? q8_preq_prepare(p.n_heads * p.head_dim) : nullptr;
            return launch_attention_reduce(*splitk_po_, *splitk_ml_, out,
                                           p.n_heads, p.seq_q, p.head_dim, num_splits, kv_dt | 0x10000u,
                                           red_blk, has_pdl_ && p.seq_q == 1u, out_q8);
        }
        // 2. CUDA SM80+ 48KB XOR-Swizzled Dual-2x-Rate FP16 TC FA2 Prefill (2 barriers/page, 0 spills, ldmatrix.x4.trans)
        const std::size_t f16_smem_req = ((p.head_dim <= 128u) ? (128u + 32u + 32u) : (128u + 32u))
            * static_cast<std::size_t>(p.head_dim) * sizeof(uint16_t);
        if (has_tensor_cores_ && cc_major_ >= 8 && gqa >= 1u &&
            (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u) &&
            f16_smem_req <= max_optin_smem_) {
            const GqaTileGrid g = compute_gqa_grid_sm_aware(p.seq_q, p.n_heads, p.n_kv_heads, 128u, num_sms_);
            dim3 grd(g.q_blks, g.h_blks);
            const uint32_t kpc_vbits = kv_kpc_v_bits(p.kv_dtype);
            auto run_fa2 = [&]<uint32_t HD_V>() {
                dispatch_gpack_1_4_8_16(g.g_pack, [&]<uint32_t GP>() {
                    auto go_vb = [&]<uint32_t VB>() {
                        constexpr std::size_t kDynSmem = si::gpu::fa2_kpc_f16_dyn_smem<HD_V>();
                        if constexpr (kDynSmem > 24576u) {
                            configure_optin_smem_once<si::gpu::k_attention_prefill_fa2_kpc<HD_V, GP, VB>>(kDynSmem);
                        }
                        si::gpu::k_attention_prefill_fa2_kpc<HD_V, GP, VB><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                            static_cast<const float*>(q.native_handle()),
                            static_cast<const uint8_t*>(k.native_handle()),
                            static_cast<const uint32_t*>(v.native_handle()),
                            static_cast<float*>(out.native_handle()),
                            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
                    };
                    if      (kpc_vbits == 4u) go_vb.template operator()<4u>();
                    else if (kpc_vbits == 5u) go_vb.template operator()<5u>();
                    else                      go_vb.template operator()<6u>();
                });
            };
            dispatch_hd_64_128_256(p.head_dim, run_fa2);
            return check_launch();
        }
        // 3. Portable FP32 KPC Prefill fallback (HD=512, non-standard HD, or pre-SM80)
        dim3 grd(p.seq_q, p.n_heads);
        auto launch_f32 = [&]<uint32_t BITS_V>() {
            si::gpu::k_attention_kpc_prefill_f32<BITS_V><<<grd, 32u, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint8_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
        };
        if      (p.kv_dtype == KVDType::K4_INT4) launch_f32.template operator()<4u>();
        else if (p.kv_dtype == KVDType::K5_INT5) launch_f32.template operator()<5u>();
        else                                     launch_f32.template operator()<6u>();
        return check_launch();
    }
    if (try_attention_decode_splitk(q, k, v, out, p, scale, kv_dt, st)) return st;

    // Direct zero-FP16/FP32-dequant fallback ONLY when INT8 TC FA2 is unavailable (pre-sm_80 or seq_q < 8).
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
        if (Status sb = ensure_dev_buf(splitk_po_, po_b, po_b); !sb) return sb;
        if (Status sb = ensure_dev_buf(splitk_ml_, ml_b, ml_b); !sb) return sb;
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
        if (p.head_dim == 512u) launch_fp_hd.template operator()<512u>();
        else                    dispatch_hd_64_128_256(p.head_dim, launch_fp_hd);
        if (Status sb = check_launch(); !sb) return sb;
        const uint32_t rblk = std::min<uint32_t>(256u, std::max<uint32_t>(64u, p.head_dim));
        return launch_attention_reduce(*splitk_po_, *splitk_ml_, out,
                                       p.n_heads, p.seq_q, p.head_dim, num_splits, kv_dt, rblk, false);
    }

    if (try_attention_prefill_hd512(q, k, v, out, p, scale, kv_dt, st)) return st;
    if (try_attention_prefill_tc(q, k, v, out, p, scale, kv_dt, st))    return st;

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
            return launch_attention_reduce(*fa2_splitk_po_, *fa2_splitk_ml_, out_f32,
                                           n_heads, rows, head_dim, num_splits, 0u, 64u, false);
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
    dispatch_hd_64_128_256(head_dim, [&]<uint32_t HD_V>() {
        si::gpu::k_dflash_attn_f16<HD_V><<<grd, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(q_f32.native_handle()),
            static_cast<const half*>(ctx_k_f16.native_handle()),
            static_cast<const half*>(ctx_v_f16.native_handle()),
            static_cast<const float*>(blk_k_f32.native_handle()),
            static_cast<const float*>(blk_v_f32.native_handle()),
            static_cast<float*>(out_f32.native_handle()),
            rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
    });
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
