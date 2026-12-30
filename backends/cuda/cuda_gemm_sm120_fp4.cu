#include "cuda_device.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace si::cuda {

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080

namespace {

#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define SI_SM120_FP4_GEMM_ARCH 1
#else
#define SI_SM120_FP4_GEMM_ARCH 0
#endif

constexpr float kActPreScale    = 8.0f;
constexpr float kInvActPreScale = 0.125f;

__device__ __forceinline__ uint8_t sm120_f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v > 448.0f) v = 448.0f;
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
}

__device__ __forceinline__ float sm120_ue4m3_to_f32(uint8_t bits) {
    const uint8_t b = bits & 0x7Fu;
    if (b == 0x7Fu) return 448.0f;
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(hr));
}

#if SI_SM120_FP4_GEMM_ARCH
__device__ __forceinline__ void sm120_cp_async_16b(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void sm120_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void sm120_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint8_t sm120_pack_e2m1x2_dq(float a, float b, float& dqa, float& dqb) {
    uint32_t out = 0u;
    uint32_t h2_raw = 0u;
    asm("{\n\t"
        ".reg .b8 byte0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %3, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, byte0;\n\t"
        "cvt.u32.u8 %0, byte0;\n\t"
        "}"
        : "=r"(out), "=r"(h2_raw)
        : "f"(a), "f"(b));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_raw);
    const float2 f2 = __half22float2(h2);
    dqa = f2.x;
    dqb = f2.y;
    return static_cast<uint8_t>(out);
}

__device__ __forceinline__ uint32_t sm120_pack_e2m1x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    uint32_t out = 0u;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

__device__ __forceinline__ void sm120_omma_m16n8k64_e2m1(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "%10, {0, 0}, "
        "%11, {0, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb));
}

template <uint32_t LEVELS>
__device__ __forceinline__ void sm120_pack_a16_planes(
    const float v[16],
    uint32_t out_w0[LEVELS],
    uint32_t out_w1[LEVELS],
    uint8_t  out_sf[LEVELS]) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));

    if (amax == 0.0f) {
        #pragma unroll
        for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
            out_w0[lv] = 0u;
            out_w1[lv] = 0u;
            out_sf[lv] = 0u;
        }
        return;
    }

    if constexpr (LEVELS == 1u) {
        // QS1 (W4A4): 6-candidate algebraic decoupled SOAR-LS UE4M3 scale selection
        const float am = amax * kActPreScale;
        const uint8_t cands[6] = {
            sm120_f32_to_ue4m3(am * (1.0f / 6.0f)),
            sm120_f32_to_ue4m3(am * (1.0f / 6.75f)),
            sm120_f32_to_ue4m3(am * 0.25f),
            sm120_f32_to_ue4m3(am * (1.0f / 4.75f)),
            sm120_f32_to_ue4m3(am * (1.0f / 7.2f)),
            sm120_f32_to_ue4m3(am * (1.0f / 5.25f)),
        };
        uint8_t best_sf = cands[0];
        float best_obj = 3.402823466e+38f;
        uint32_t bw0 = 0u, bw1 = 0u;
        auto eval_s1 = [&](uint8_t sf_c) {
            const float sc = sm120_ue4m3_to_f32(sf_c);
            if (sc <= 0.0f) return;
            const float inv = kActPreScale / sc;
            const float dsc = sc * kInvActPreScale;
            float num = 0.0f, den = 0.0f;
            uint8_t b[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float x0 = v[2 * p + 0], x1 = v[2 * p + 1];
                float dq0 = 0.0f, dq1 = 0.0f;
                b[p] = sm120_pack_e2m1x2_dq(x0 * inv, x1 * inv, dq0, dq1);
                num = fmaf(x0, dq0, fmaf(x1, dq1, num));
                den = fmaf(dq0, dq0, fmaf(dq1, dq1, den));
            }
            if (!(den > 0.0f)) return;
            uint8_t out_s = sf_c;
            float obj = dsc * fmaf(dsc, den, -2.0f * num);
            if (num > 0.0f) {
                const uint8_t sf_ls = sm120_f32_to_ue4m3((num / den) * kActPreScale);
                const float dsc_ls = sm120_ue4m3_to_f32(sf_ls) * kInvActPreScale;
                if (dsc_ls > 0.0f) {
                    const float obj_ls = dsc_ls * fmaf(dsc_ls, den, -2.0f * num);
                    if (obj_ls < obj) { obj = obj_ls; out_s = sf_ls; }
                }
            }
            if (obj < best_obj) {
                best_obj = obj; best_sf = out_s;
                bw0 = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8u) |
                      (static_cast<uint32_t>(b[2]) << 16u) | (static_cast<uint32_t>(b[3]) << 24u);
                bw1 = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8u) |
                      (static_cast<uint32_t>(b[6]) << 16u) | (static_cast<uint32_t>(b[7]) << 24u);
            }
        };
        #pragma unroll
        for (int ci = 0; ci < 6; ++ci) {
            bool dup = false;
            #pragma unroll
            for (int pj = 0; pj < ci; ++pj) {
                if (cands[ci] == cands[pj]) dup = true;
            }
            if (!dup) eval_s1(cands[ci]);
        }
        out_sf[0] = best_sf; out_w0[0] = bw0; out_w1[0] = bw1;
        return;
    }

    // L>=2: independent per-plane UE4M3 scales -> pick best 4-over-6 plane-0 + adaptive residual-amax plane-1/2!
    const float am = amax * kActPreScale;
    const uint8_t sf0_6 = sm120_f32_to_ue4m3(am * (1.0f / 6.0f));
    const uint8_t sf0_4 = sm120_f32_to_ue4m3(am * 0.25f);
    uint8_t sf0 = sf0_6;
    float sc0 = sm120_ue4m3_to_f32(sf0);
    float rem[16];
    auto quant_p0 = [&](uint8_t sf_c, float r_out[16], uint32_t& w0_o, uint32_t& w1_o, float& r_amax) -> float {
        const float sc = sm120_ue4m3_to_f32(sf_c);
        const float inv = (sc > 0.0f) ? (kActPreScale / sc) : 0.0f;
        const float dsc = sc * (1.0f / kActPreScale);
        float err = 0.0f, rmax = 0.0f;
        uint8_t b[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float x0 = v[2 * p + 0], x1 = v[2 * p + 1];
            float dq0 = 0.0f, dq1 = 0.0f;
            b[p] = sm120_pack_e2m1x2_dq(x0 * inv, x1 * inv, dq0, dq1);
            const float e0 = x0 - dq0 * dsc, e1 = x1 - dq1 * dsc;
            r_out[2 * p + 0] = e0; r_out[2 * p + 1] = e1;
            rmax = fmaxf(rmax, fmaxf(fabsf(e0), fabsf(e1)));
            err = fmaf(e0, e0, fmaf(e1, e1, err));
        }
        w0_o = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8u) |
               (static_cast<uint32_t>(b[2]) << 16u) | (static_cast<uint32_t>(b[3]) << 24u);
        w1_o = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8u) |
               (static_cast<uint32_t>(b[6]) << 16u) | (static_cast<uint32_t>(b[7]) << 24u);
        r_amax = rmax;
        return err;
    };
    float r1_amax = 0.0f;
    float err0 = quant_p0(sf0_6, rem, out_w0[0], out_w1[0], r1_amax);
    if (sf0_4 != sf0_6) {
        float rem_alt[16], r1_alt = 0.0f;
        uint32_t w0_alt = 0u, w1_alt = 0u;
        const float err_alt = quant_p0(sf0_4, rem_alt, w0_alt, w1_alt, r1_alt);
        if (err_alt < err0) {
            sf0 = sf0_4; sc0 = sm120_ue4m3_to_f32(sf0_4);
            out_w0[0] = w0_alt; out_w1[0] = w1_alt; r1_amax = r1_alt;
            #pragma unroll
            for (int i = 0; i < 16; ++i) rem[i] = rem_alt[i];
        }
    }
    (void)sc0;
    out_sf[0] = sf0;

    if constexpr (LEVELS == 2u) {
        // Adaptive residual-amax plane-1 with 4-over-6 selection (independent out_sf[1]!)
        if (r1_amax == 0.0f) {
            out_sf[1] = 0u; out_w0[1] = 0u; out_w1[1] = 0u;
            return;
        }
        const float am1 = r1_amax * kActPreScale;
        const uint8_t c1[4] = {
            sm120_f32_to_ue4m3(am1 * (1.0f / 6.0f)),
            sm120_f32_to_ue4m3(am1 * 0.25f),
            sm120_f32_to_ue4m3(am1 * (1.0f / 6.75f)),
            sm120_f32_to_ue4m3(am1 * (1.0f / 4.75f)),
        };
        uint8_t best_sf1 = c1[0];
        float best_obj1 = 3.402823466e+38f;
        uint32_t bw0_1 = 0u, bw1_1 = 0u;
        auto eval_p1 = [&](uint8_t sf_c) {
            const float sc = sm120_ue4m3_to_f32(sf_c);
            if (sc <= 0.0f) return;
            const float inv = kActPreScale / sc;
            const float dsc = sc * kInvActPreScale;
            float num = 0.0f, den = 0.0f;
            uint8_t b[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float x0 = rem[2 * p + 0], x1 = rem[2 * p + 1];
                float dq0 = 0.0f, dq1 = 0.0f;
                b[p] = sm120_pack_e2m1x2_dq(x0 * inv, x1 * inv, dq0, dq1);
                num = fmaf(x0, dq0, fmaf(x1, dq1, num));
                den = fmaf(dq0, dq0, fmaf(dq1, dq1, den));
            }
            if (!(den > 0.0f)) return;
            uint8_t out_s = sf_c;
            float obj = dsc * fmaf(dsc, den, -2.0f * num);
            if (num > 0.0f) {
                const uint8_t sf_ls = sm120_f32_to_ue4m3((num / den) * kActPreScale);
                const float dsc_ls = sm120_ue4m3_to_f32(sf_ls) * kInvActPreScale;
                if (dsc_ls > 0.0f) {
                    const float obj_ls = dsc_ls * fmaf(dsc_ls, den, -2.0f * num);
                    if (obj_ls < obj) { obj = obj_ls; out_s = sf_ls; }
                }
            }
            if (obj < best_obj1) {
                best_obj1 = obj; best_sf1 = out_s;
                bw0_1 = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8u) |
                        (static_cast<uint32_t>(b[2]) << 16u) | (static_cast<uint32_t>(b[3]) << 24u);
                bw1_1 = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8u) |
                        (static_cast<uint32_t>(b[6]) << 16u) | (static_cast<uint32_t>(b[7]) << 24u);
            }
        };
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            bool dup = false;
            #pragma unroll
            for (int pj = 0; pj < ci; ++pj) {
                if (c1[ci] == c1[pj]) dup = true;
            }
            if (!dup) eval_p1(c1[ci]);
        }
        out_sf[1] = best_sf1; out_w0[1] = bw0_1; out_w1[1] = bw1_1;
    } else {
        // LEVELS == 3u: adaptive residual-amax for plane 1 and plane 2!
        const uint8_t sf1 = (r1_amax > 0.0f) ? sm120_f32_to_ue4m3((r1_amax * kActPreScale) * (1.0f / 6.0f)) : 0u;
        const float sc1   = sm120_ue4m3_to_f32(sf1);
        const float inv1  = (sc1 > 0.0f) ? (kActPreScale / sc1) : 0.0f;
        const float dsc1  = sc1 * (1.0f / kActPreScale);
        out_sf[1] = sf1;
        float r2_amax = 0.0f;
        {
            uint8_t b[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float x0 = rem[2 * p + 0], x1 = rem[2 * p + 1];
                float dq0 = 0.0f, dq1 = 0.0f;
                b[p] = sm120_pack_e2m1x2_dq(x0 * inv1, x1 * inv1, dq0, dq1);
                const float e0 = x0 - dq0 * dsc1, e1 = x1 - dq1 * dsc1;
                rem[2 * p + 0] = e0; rem[2 * p + 1] = e1;
                r2_amax = fmaxf(r2_amax, fmaxf(fabsf(e0), fabsf(e1)));
            }
            out_w0[1] = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8u) |
                        (static_cast<uint32_t>(b[2]) << 16u) | (static_cast<uint32_t>(b[3]) << 24u);
            out_w1[1] = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8u) |
                        (static_cast<uint32_t>(b[6]) << 16u) | (static_cast<uint32_t>(b[7]) << 24u);
        }
        const uint8_t sf2 = (r2_amax > 0.0f) ? sm120_f32_to_ue4m3((r2_amax * kActPreScale) * (1.0f / 6.0f)) : 0u;
        const float sc2   = sm120_ue4m3_to_f32(sf2);
        const float inv2  = (sc2 > 0.0f) ? (kActPreScale / sc2) : 0.0f;
        out_sf[2] = sf2;
        out_w0[2] = sm120_pack_e2m1x8(
            rem[0]*inv2, rem[1]*inv2, rem[2]*inv2, rem[3]*inv2,
            rem[4]*inv2, rem[5]*inv2, rem[6]*inv2, rem[7]*inv2);
        out_w1[2] = sm120_pack_e2m1x8(
            rem[8]*inv2, rem[9]*inv2, rem[10]*inv2, rem[11]*inv2,
            rem[12]*inv2, rem[13]*inv2, rem[14]*inv2, rem[15]*inv2);
    }
}
#endif

// ============================================================================
// 1. Fused Linear 3-Plane Activation Quantizer (1 launch, shared across QKV/Gate+Up!)
//    Layout (100% 16-byte cp.async coalesced in GEMM K-loop!):
//      A_qs[lv][m][kb*8 + 0..7] : contiguous 32B per 64-elem K-block
//      A_sf[lv][kb][m]          : contiguous along M_pad -> 16B cp.async in GEMM!
// ============================================================================
template <uint32_t LEVELS, bool FUSED_ACT>
__global__ void __launch_bounds__(256)
k_quant_a_nvfp4_multi_linear(const float* __restrict__ A,
                             const float* __restrict__ Up,
                             uint32_t* __restrict__ A_qs,
                             uint32_t* __restrict__ A_sf,
                             uint32_t M, uint32_t M_pad, uint32_t K, uint32_t gelu) {
#if SI_SM120_FP4_GEMM_ARCH
    const uint32_t nb16  = K >> 4u;
    const uint32_t nb64  = K >> 6u;
    const uint32_t m     = blockIdx.y;
    const uint32_t b16   = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_pad || b16 >= nb16) return;

    const std::size_t plane_qs_stride = static_cast<std::size_t>(M_pad) * (K >> 3u);
    const std::size_t plane_sf_stride = static_cast<std::size_t>(nb64) * M_pad;
    const std::size_t qs_off = static_cast<std::size_t>(m) * (K >> 3u) + static_cast<std::size_t>(b16) * 2u;
    const uint32_t kb = b16 >> 2u;
    const uint32_t sb = b16 & 3u;

    if (m >= M) {
        #pragma unroll
        for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
            *reinterpret_cast<uint2*>(A_qs + lv * plane_qs_stride + qs_off) = make_uint2(0u, 0u);
            if (sb == 0u) A_sf[lv * plane_sf_stride + static_cast<std::size_t>(kb) * M_pad + m] = 0u;
        }
        return;
    }

    const std::size_t off = static_cast<std::size_t>(m) * K + (static_cast<std::size_t>(b16) << 4u);
    const float4* ap = reinterpret_cast<const float4*>(A + off);
    float v[16];
    if constexpr (FUSED_ACT) {
        const float4* up = reinterpret_cast<const float4*>(Up + off);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 gf = ap[i], uf = up[i];
            auto act = [gelu](float g, float u) -> float {
                const float ag = gelu
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + __expf(-g)));
                return ag * u;
            };
            v[4 * i + 0] = act(gf.x, uf.x); v[4 * i + 1] = act(gf.y, uf.y);
            v[4 * i + 2] = act(gf.z, uf.z); v[4 * i + 3] = act(gf.w, uf.w);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = ap[i];
            v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        }
    }

    uint32_t w0[LEVELS], w1[LEVELS];
    uint8_t sf[LEVELS];
    sm120_pack_a16_planes<LEVELS>(v, w0, w1, sf);

    #pragma unroll
    for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
        *reinterpret_cast<uint2*>(A_qs + lv * plane_qs_stride + qs_off) = make_uint2(w0[lv], w1[lv]);
        const uint32_t s_my = static_cast<uint32_t>(sf[lv]);
        const uint32_t base = (threadIdx.x & 31u) & ~3u;
        const uint32_t s0 = __shfl_sync(0xffffffffu, s_my, base + 0u);
        const uint32_t s1 = __shfl_sync(0xffffffffu, s_my, base + 1u);
        const uint32_t s2 = __shfl_sync(0xffffffffu, s_my, base + 2u);
        const uint32_t s3 = __shfl_sync(0xffffffffu, s_my, base + 3u);
        if (sb == 0u) {
            A_sf[lv * plane_sf_stride + static_cast<std::size_t>(kb) * M_pad + m] =
                s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
        }
    }
#else
    (void)A; (void)Up; (void)A_qs; (void)A_sf; (void)M; (void)M_pad; (void)K; (void)gelu;
#endif
}

// ============================================================================
// 2. All-cp.async Zero-Bank-Conflict Single-Launch Fused Triple-FP4 Kernel
//    - 100% async 16-byte cp.async.cg.shared.global for A_qs, A_sf, B_qs, B_sf!
//    - ZERO blocking global loads inside K-loop!
//    - XOR-swizzled SMEM (h2 ^ (r & 1u)) -> ZERO SMEM bank conflicts!
//    - Loads B[BN, 64] ONCE per K-tile into registers and reuses across ALL
//      (kMTiles x LEVELS) OMMA.SF.16864 passes into shared FP32 accumulators!
//    - Supports Small-M (BM=16, BN=64 + Split-K), Med-M (BM=64, BN=64),
//      and Large-M (BM=64, BN=128 / BM=128, BN=128)!
// ============================================================================
template <uint32_t BM, uint32_t BN, uint32_t M_WARPS, uint32_t N_WARPS,
          uint32_t LEVELS, uint32_t STAGES, bool SPLIT_K>
__global__ void __launch_bounds__(M_WARPS * N_WARPS * 32u, (BM == 16u) ? 4 : 2)
k_gemm_nvfp4_sm120_preq(const uint32_t* __restrict__ A_qs,
                        const uint32_t* __restrict__ A_sf,
                        const uint32_t* __restrict__ B_qs,
                        const uint32_t* __restrict__ B_sf,
                        float* __restrict__ C,
                        uint32_t M, uint32_t M_pad, uint32_t N, uint32_t K,
                        float alpha_s2, float beta, uint32_t split_k) {
#if SI_SM120_FP4_GEMM_ARCH
    constexpr uint32_t kThreads = M_WARPS * N_WARPS * 32u;
    constexpr uint32_t kMTiles  = (BM / M_WARPS) / 16u;
    constexpr uint32_t kNTiles  = (BN / N_WARPS) / 8u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;
    const uint32_t wm    = warp / N_WARPS;
    const uint32_t wn    = warp % N_WARPS;

    const uint32_t n0    = blockIdx.x * BN;
    const uint32_t m0    = blockIdx.y * BM;
    if (m0 >= M || n0 >= N) return;

    const uint32_t nb64  = K >> 6u;
    const uint32_t k_u32 = K >> 3u;
    const std::size_t plane_qs_stride = static_cast<std::size_t>(M_pad) * k_u32;
    const std::size_t plane_sf_stride = static_cast<std::size_t>(nb64) * M_pad;

    uint32_t kb_beg = 0u;
    uint32_t kb_end = nb64;
    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        const uint32_t chunk = (nb64 + split_k - 1u) / split_k;
        kb_beg = sp * chunk;
        kb_end = min(nb64, kb_beg + chunk);
        if (kb_beg >= kb_end) return;
    }

    // Multi-stage double/triple-buffered SMEM (100% 16B cp.async, XOR-swizzled!)
    __shared__ __align__(16) uint32_t sA[STAGES][LEVELS][BM][8];
    __shared__ __align__(16) uint32_t sSfa[STAGES][LEVELS][BM];
    __shared__ __align__(16) uint32_t sB[STAGES][BN][8];
    __shared__ __align__(16) uint32_t sSfb[STAGES][128]; // full 128-row swizzled tile = 32 x 16B cp.async!

    float c[kMTiles][kNTiles][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < kMTiles; ++mt)
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            c[mt][nt][0] = 0.0f; c[mt][nt][1] = 0.0f;
            c[mt][nt][2] = 0.0f; c[mt][nt][3] = 0.0f;
        }

    constexpr uint32_t kAU4   = LEVELS * BM * 2u;
    constexpr uint32_t kBU4   = BN * 2u;
    constexpr uint32_t kASfU4 = LEVELS * (BM / 4u);
    constexpr uint32_t kBSfU4 = 32u; // 128 uint32_t / 4
    const uint32_t r_tile_b   = n0 >> 7u;
    const uint32_t b_sf_off   = n0 & 127u; // 0 or 64

    auto issue_stage = [&](uint32_t kb, uint32_t st) {
        const uint32_t k_off = kb << 3u;
        // 1. A_qs (XOR-swizzle h2 ^ (rm & 1u) -> 0 bank conflicts!)
        #pragma unroll
        for (uint32_t idx = tid; idx < kAU4; idx += kThreads) {
            const uint32_t h2 = idx & 1u;
            const uint32_t t1 = idx >> 1u;
            const uint32_t rm = t1 % BM;
            const uint32_t lv = t1 / BM;
            const uint32_t gm = m0 + rm;
            const uint32_t swz_h2 = h2 ^ (rm & 1u);
            const uint32_t* gptr = A_qs + lv * plane_qs_stride + static_cast<std::size_t>(gm) * k_u32 + k_off + (h2 << 2u);
            sm120_cp_async_16b(&sA[st][lv][rm][swz_h2 << 2u], gptr, gm < M_pad);
        }
        // 2. B_qs (XOR-swizzle h2 ^ (rn & 1u) -> 0 bank conflicts!)
        #pragma unroll
        for (uint32_t idx = tid; idx < kBU4; idx += kThreads) {
            const uint32_t rn = idx >> 1u;
            const uint32_t h2 = idx & 1u;
            const uint32_t gn = n0 + rn;
            const uint32_t swz_h2 = h2 ^ (rn & 1u);
            const uint32_t* gptr = B_qs + static_cast<std::size_t>(gn) * k_u32 + k_off + (h2 << 2u);
            sm120_cp_async_16b(&sB[st][rn][swz_h2 << 2u], gptr, gn < N);
        }
        // 3. A_sf (100% coalesced 16-byte cp.async!)
        #pragma unroll
        for (uint32_t idx = tid; idx < kASfU4; idx += kThreads) {
            const uint32_t m4 = idx % (BM / 4u);
            const uint32_t lv = idx / (BM / 4u);
            const uint32_t gm = m0 + (m4 << 2u);
            const uint32_t* gptr = A_sf + lv * plane_sf_stride + static_cast<std::size_t>(kb) * M_pad + gm;
            sm120_cp_async_16b(&sSfa[st][lv][m4 << 2u], gptr, gm < M_pad);
        }
        // 4. B_sf (100% coalesced 16-byte cp.async of 128-row swizzled tile!)
        if (tid < kBSfU4) {
            const uint32_t* gptr = B_sf + (static_cast<std::size_t>(r_tile_b) * nb64 + kb) * 128u + (tid << 2u);
            sm120_cp_async_16b(&sSfb[st][tid << 2u], gptr, true);
        }
        sm120_cp_async_commit();
    };

    const uint32_t num_k = kb_end - kb_beg;
    // Prime pipeline with up to STAGES - 1 stages in flight!
    const uint32_t prime = min(num_k, STAGES - 1u);
    for (uint32_t p = 0u; p < prime; ++p) {
        issue_stage(kb_beg + p, p);
    }

    const uint32_t m_base_w = wm * (kMTiles * 16u);
    const uint32_t n_base_w = wn * (kNTiles * 8u);

    for (uint32_t step = 0u; step < num_k; ++step) {
        const uint32_t st = step % STAGES;
        // Issue next future stage BEFORE waiting for current stage (keeps STAGES-1 in flight!)
        if (step + (STAGES - 1u) < num_k) {
            issue_stage(kb_beg + step + (STAGES - 1u), (step + STAGES - 1u) % STAGES);
        }
        if constexpr (STAGES == 3u) {
            if (step + 2u < num_k) sm120_cp_async_wait<2>();
            else if (step + 1u < num_k) sm120_cp_async_wait<1>();
            else sm120_cp_async_wait<0>();
        } else {
            if (step + 1u < num_k) sm120_cp_async_wait<1>();
            else sm120_cp_async_wait<0>();
        }
        __syncthreads();

        // Load B tile ONCE into registers -> reused across kMTiles * LEVELS!
        uint32_t b0[kNTiles], b1[kNTiles], sfb[kNTiles];
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t nr = n_base_w + nt * 8u + grp;
            const uint32_t swz0 = (nr & 1u) << 2u;
            const uint32_t swz1 = swz0 ^ 4u;
            b0[nt]  = sB[st][nr][swz0 + tig];
            b1[nt]  = sB[st][nr][swz1 + tig];
            const uint32_t loc = b_sf_off + nr;
            sfb[nt] = sSfb[st][(loc & 31u) * 4u + (loc >> 5u)];
        }

        // Accumulate all LEVELS planes directly into shared FP32 accumulators c[kMTiles][kNTiles][4]!
        #pragma unroll
        for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < kMTiles; ++mt) {
                const uint32_t r0 = m_base_w + mt * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                const uint32_t swz0 = (r0 & 1u) << 2u;
                const uint32_t swz1 = swz0 ^ 4u;
                const uint32_t sfa_row = r0 + ((tig & 1u) << 3u);
                const uint32_t a0  = sA[st][lv][r0][swz0 + tig];
                const uint32_t a1  = sA[st][lv][r1][swz0 + tig];
                const uint32_t a2  = sA[st][lv][r0][swz1 + tig];
                const uint32_t a3  = sA[st][lv][r1][swz1 + tig];
                const uint32_t sfa = sSfa[st][lv][sfa_row];
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    sm120_omma_m16n8k64_e2m1(c[mt][nt][0], c[mt][nt][1], c[mt][nt][2], c[mt][nt][3],
                                             a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                }
            }
        }
        __syncthreads();
    }

    const float out_sc = alpha_s2 * kInvActPreScale;
    #pragma unroll
    for (uint32_t mt = 0u; mt < kMTiles; ++mt) {
        const uint32_t gm0 = m0 + m_base_w + mt * 16u + grp;
        const uint32_t gm1 = gm0 + 8u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t gn0 = n0 + n_base_w + nt * 8u + (tig << 1u);
            const uint32_t gn1 = gn0 + 1u;
            auto store_elem = [&](uint32_t gm, uint32_t gn, float val) {
                if (gm < M && gn < N) {
                    float* dst = C + static_cast<std::size_t>(gm) * N + gn;
                    const float v = val * out_sc;
                    if constexpr (SPLIT_K) atomicAdd(dst, v);
                    else *dst = (beta == 0.0f) ? v : fmaf(beta, *dst, v);
                }
            };
            store_elem(gm0, gn0, c[mt][nt][0]);
            store_elem(gm0, gn1, c[mt][nt][1]);
            store_elem(gm1, gn0, c[mt][nt][2]);
            store_elem(gm1, gn1, c[mt][nt][3]);
        }
    }
#else
    (void)A_qs; (void)A_sf; (void)B_qs; (void)B_sf; (void)C;
    (void)M; (void)M_pad; (void)N; (void)K; (void)alpha_s2; (void)beta; (void)split_k;
#endif
}

} // namespace

void launch_quant_a_nvfp4_multi_linear(
    cudaStream_t stream,
    const float* A, const float* Up,
    uint32_t* A_qs, uint32_t* A_sf,
    uint32_t M, uint32_t K,
    uint32_t levels, bool fused_act, bool gelu) {
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t nb16  = K >> 4u;
    dim3 grd((nb16 + 255u) / 256u, M_pad);
    const uint32_t g = gelu ? 1u : 0u;
    if (fused_act) {
        if      (levels == 3u) k_quant_a_nvfp4_multi_linear<3u, true><<<grd, 256u, 0, stream>>>(A, Up, A_qs, A_sf, M, M_pad, K, g);
        else if (levels == 2u) k_quant_a_nvfp4_multi_linear<2u, true><<<grd, 256u, 0, stream>>>(A, Up, A_qs, A_sf, M, M_pad, K, g);
        else                   k_quant_a_nvfp4_multi_linear<1u, true><<<grd, 256u, 0, stream>>>(A, Up, A_qs, A_sf, M, M_pad, K, g);
    } else {
        if      (levels == 3u) k_quant_a_nvfp4_multi_linear<3u, false><<<grd, 256u, 0, stream>>>(A, Up, A_qs, A_sf, M, M_pad, K, g);
        else if (levels == 2u) k_quant_a_nvfp4_multi_linear<2u, false><<<grd, 256u, 0, stream>>>(A, Up, A_qs, A_sf, M, M_pad, K, g);
        else                   k_quant_a_nvfp4_multi_linear<1u, false><<<grd, 256u, 0, stream>>>(A, Up, A_qs, A_sf, M, M_pad, K, g);
    }
}

bool launch_gemm_nvfp4_sm120_preq(
    cudaStream_t stream,
    const uint32_t* A_qs, const uint32_t* A_sf,
    const uint32_t* B_qs, const uint32_t* B_sf,
    float* C,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha_s2, float beta, uint32_t levels, uint32_t num_sms) {
    if ((K & 63u) != 0u || M == 0u || N == 0u || K == 0u) return false;
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t nb64  = K >> 6u;

    if (M <= 16u) {
        // Small-M: BM=16, BN=64, 1x4 warps (128t), 3-stage cp.async + Split-K for high SM occupancy!
        const uint32_t gx = (N + 63u) / 64u;
        uint32_t sk = 1u;
        if (beta == 0.0f && gx < num_sms * 3u && nb64 >= 8u) {
            sk = std::min<uint32_t>(4u, std::max<uint32_t>(1u, (num_sms * 3u + gx - 1u) / gx));
            if (nb64 < sk * 4u) sk = std::max<uint32_t>(1u, nb64 / 4u);
        }
        if (sk > 1u) {
            cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
            dim3 grd(gx, 1u, sk);
            if      (levels == 3u) k_gemm_nvfp4_sm120_preq<16u, 64u, 1u, 4u, 3u, 3u, true><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, sk);
            else if (levels == 2u) k_gemm_nvfp4_sm120_preq<16u, 64u, 1u, 4u, 2u, 3u, true><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, sk);
            else                   k_gemm_nvfp4_sm120_preq<16u, 64u, 1u, 4u, 1u, 3u, true><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, sk);
        } else {
            dim3 grd(gx, 1u, 1u);
            if      (levels == 3u) k_gemm_nvfp4_sm120_preq<16u, 64u, 1u, 4u, 3u, 3u, false><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
            else if (levels == 2u) k_gemm_nvfp4_sm120_preq<16u, 64u, 1u, 4u, 2u, 3u, false><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
            else                   k_gemm_nvfp4_sm120_preq<16u, 64u, 1u, 4u, 1u, 3u, false><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
        }
    } else if (M <= 64u) {
        // Med-M: BM=64, BN=64, 2x2 warps (128t), 3-stage cp.async (28 KB SMEM, 3 CTAs/SM!)
        const uint32_t gx = (N + 63u) / 64u;
        const uint32_t gy = (M + 63u) / 64u;
        uint32_t sk = 1u;
        if (beta == 0.0f && gx * gy < num_sms * 2u && nb64 >= 8u) {
            sk = std::min<uint32_t>(3u, std::max<uint32_t>(1u, (num_sms * 2u + gx * gy - 1u) / (gx * gy)));
            if (nb64 < sk * 4u) sk = std::max<uint32_t>(1u, nb64 / 4u);
        }
        if (sk > 1u) {
            cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
            dim3 grd(gx, gy, sk);
            if      (levels == 3u) k_gemm_nvfp4_sm120_preq<64u, 64u, 2u, 2u, 3u, 3u, true><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, sk);
            else if (levels == 2u) k_gemm_nvfp4_sm120_preq<64u, 64u, 2u, 2u, 2u, 3u, true><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, sk);
            else                   k_gemm_nvfp4_sm120_preq<64u, 64u, 2u, 2u, 1u, 3u, true><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, sk);
        } else {
            dim3 grd(gx, gy, 1u);
            if      (levels == 3u) k_gemm_nvfp4_sm120_preq<64u, 64u, 2u, 2u, 3u, 3u, false><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
            else if (levels == 2u) k_gemm_nvfp4_sm120_preq<64u, 64u, 2u, 2u, 2u, 3u, false><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
            else                   k_gemm_nvfp4_sm120_preq<64u, 64u, 2u, 2u, 1u, 3u, false><<<grd, 128u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
        }
    } else if (M <= 256u) {
        // Mid-Large M (65..256): BM=64, BN=128, 4x2 warps (256t, 32 acc regs, 3-stage cp.async, 2x CTAs vs 128x128!)
        dim3 grd((N + 127u) / 128u, (M + 63u) / 64u, 1u);
        if      (levels == 3u) k_gemm_nvfp4_sm120_preq<64u, 128u, 4u, 2u, 3u, 3u, false><<<grd, 256u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
        else if (levels == 2u) k_gemm_nvfp4_sm120_preq<64u, 128u, 4u, 2u, 2u, 3u, false><<<grd, 256u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
        else                   k_gemm_nvfp4_sm120_preq<64u, 128u, 4u, 2u, 1u, 3u, false><<<grd, 256u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
    } else {
        // Large-M (> 256): BM=128, BN=128, 4x2 warps (256t, 64 acc regs, 2-stage all-cp.async, 24x B reuse!)
        dim3 grd((N + 127u) / 128u, (M + 127u) / 128u, 1u);
        if      (levels == 3u) k_gemm_nvfp4_sm120_preq<128u, 128u, 4u, 2u, 3u, 2u, false><<<grd, 256u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
        else if (levels == 2u) k_gemm_nvfp4_sm120_preq<128u, 128u, 4u, 2u, 2u, 2u, false><<<grd, 256u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
        else                   k_gemm_nvfp4_sm120_preq<128u, 128u, 4u, 2u, 1u, 2u, false><<<grd, 256u, 0, stream>>>(A_qs, A_sf, B_qs, B_sf, C, M, M_pad, N, K, alpha_s2, beta, 1u);
    }
    return true;
}

#endif // CUDART_VERSION >= 12080

} // namespace si::cuda
