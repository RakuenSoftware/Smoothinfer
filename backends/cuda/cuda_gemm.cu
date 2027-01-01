#include "cuda_device.h"
#include "../common/ggml_gpu_kernels.h"

namespace si::cuda {

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
void launch_quant_a_nvfp4_multi_linear(
    cudaStream_t stream,
    const float* A, const float* Up,
    uint32_t* A_qs, uint32_t* A_sf,
    uint32_t M, uint32_t K,
    uint32_t levels, bool fused_act, bool gelu);

bool launch_gemm_nvfp4_sm120_preq(
    cudaStream_t stream,
    const uint32_t* A_qs, const uint32_t* A_sf,
    const uint32_t* B_qs, const uint32_t* B_sf,
    float* C,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha_s2, float beta, uint32_t levels, uint32_t num_sms);
#endif

namespace {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080

inline int nvfp4_fused_sm120_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("SI_CUDA_NVFP4_FUSED_GEMM");
        if (!v || !v[0]) return 1; // 1 = auto optimal (M=4..32 single-launch fused 1.67-1.92x faster; M>32 cuBLASLt 182.8 TF)
        return std::atoi(v);       // 0 = force cuBLASLt, 2 = force single-launch fused all M>=4
    }();
    return mode;
}

inline bool nvfp4_use_fused_sm120(uint32_t M) noexcept {
    const int m = nvfp4_fused_sm120_mode();
    if (m <= 0) return false;
    if (m >= 2) return M >= 4u;
    return M >= 4u && M <= 32u;
}

inline bool nvfp4_allow_lossy_ggml_dequant() noexcept {
    static const bool allow = env_flag_enabled("SI_CUDA_ALLOW_LOSSY_GGML_NVFP4");
    return allow;
}

inline bool is_native_nvfp4_weight_dtype(DType dt) noexcept {
    return dt == DType::NVFP4 || dt == DType::NVFP4_SPLIT;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
__device__ __forceinline__ uint8_t nvfp4_pack_pair_dq(float a, float b, float& dqa, float& dqb) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
    return static_cast<uint8_t>(out & 0xFFu);
#else
    auto q1 = [](float x, float& dq) -> uint8_t {
        const uint8_t sign = (x < 0.0f) ? 8u : 0u;
        const float ax = fabsf(x);
        uint8_t mag = 0u; float mv = 0.0f;
        if      (ax < 0.25f) { mag = 0u; mv = 0.0f; }
        else if (ax < 0.75f) { mag = 1u; mv = 0.5f; }
        else if (ax < 1.25f) { mag = 2u; mv = 1.0f; }
        else if (ax < 1.75f) { mag = 3u; mv = 1.5f; }
        else if (ax < 2.50f) { mag = 4u; mv = 2.0f; }
        else if (ax < 3.50f) { mag = 5u; mv = 3.0f; }
        else if (ax < 5.00f) { mag = 6u; mv = 4.0f; }
        else                 { mag = 7u; mv = 6.0f; }
        dq = sign ? -mv : mv;
        return sign | mag;
    };
    return static_cast<uint8_t>(q1(a, dqa) | (q1(b, dqb) << 4u));
#endif
}

constexpr float kNvfp4P0Scale    = 1.0f;
constexpr float kNvfp4InvP0Scale = 1.0f;
constexpr float kNvfp4P1Scale    = 8.0f;
constexpr float kNvfp4InvP1Scale = 0.125f;

template <uint32_t LEVELS>
__device__ __forceinline__ void nvfp4_quantize_16_multi(const float v[16], uint8_t* dst_base,
                                                        std::size_t fp4_off, std::size_t plane_bytes,
                                                        uint8_t* sf_dst, std::size_t sf_plane_bytes,
                                                        uint32_t row, uint32_t k_sf, uint32_t k_sf_pad) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const std::size_t sf_idx = si::gpu::nvfp4_sf_swizzle_idx(row, k_sf, k_sf_pad);

    if constexpr (LEVELS == 1u) {
        // QS1 (W4A4): exhaustive consecutive UE4M3 neighborhood [-3..+6] around amax/6 + decoupled algebraic SOAR-LS
        if (amax == 0.0f) {
            sf_dst[sf_idx] = 0u;
            *reinterpret_cast<uint2*>(dst_base + fp4_off) = make_uint2(0u, 0u);
            return;
        }
        const float am = amax * kNvfp4P0Scale;
        const int base_idx = static_cast<int>(si::gpu::nvfp4_f32_to_ue4m3(am * (1.0f / 6.0f)));
        uint8_t best_sf = static_cast<uint8_t>(max(1, min(0x7E, base_idx)));
        float best_obj = 3.402823466e+38f;
        uint32_t best_w0 = 0u, best_w1 = 0u;
        int prev_ci = -1;
        #pragma unroll
        for (int d = -3; d <= 6; ++d) {
            const int ci = max(1, min(0x7E, base_idx + d));
            if (ci == prev_ci) continue;
            prev_ci = ci;
            const uint8_t sf_c = static_cast<uint8_t>(ci);
            const float sc = si::gpu::nvfp4_ue4m3_to_f32(sf_c);
            if (!(sc > 0.0f)) continue;
            const float inv = kNvfp4P0Scale / sc;
            const float dsc = sc * kNvfp4InvP0Scale;
            float num = 0.0f, den = 0.0f;
            uint8_t b[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float x0 = v[2 * p + 0], x1 = v[2 * p + 1];
                float dq0 = 0.0f, dq1 = 0.0f;
                b[p] = nvfp4_pack_pair_dq(x0 * inv, x1 * inv, dq0, dq1);
                num = fmaf(x0, dq0, fmaf(x1, dq1, num));
                den = fmaf(dq0, dq0, fmaf(dq1, dq1, den));
            }
            if (!(den > 0.0f)) continue;
            uint8_t out_sf = sf_c;
            float obj = dsc * fmaf(dsc, den, -2.0f * num);
            if (num > 0.0f) {
                const uint8_t sf_ls = si::gpu::nvfp4_f32_to_ue4m3((num / den) * kNvfp4P0Scale);
                const float dsc_ls = si::gpu::nvfp4_ue4m3_to_f32(sf_ls) * kNvfp4InvP0Scale;
                if (dsc_ls > 0.0f) {
                    const float obj_ls = dsc_ls * fmaf(dsc_ls, den, -2.0f * num);
                    if (obj_ls < obj) { obj = obj_ls; out_sf = sf_ls; }
                }
            }
            if (obj < best_obj) {
                best_obj = obj; best_sf = out_sf;
                best_w0 = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8u) |
                          (static_cast<uint32_t>(b[2]) << 16u) | (static_cast<uint32_t>(b[3]) << 24u);
                best_w1 = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8u) |
                          (static_cast<uint32_t>(b[6]) << 16u) | (static_cast<uint32_t>(b[7]) << 24u);
            }
        }
        sf_dst[sf_idx] = best_sf;
        *reinterpret_cast<uint2*>(dst_base + fp4_off) = make_uint2(best_w0, best_w1);
        return;
    }

    if constexpr (LEVELS == 2u) {
        // QS2 (W4A8_FP4): Joint 2-Plane SOAR-LS (5 P0 {-1,0,1,2,4} x 2 P1 {0,4} + LS, P1 scale 8x)
        if (amax == 0.0f) {
            sf_dst[sf_idx] = 0u;
            sf_dst[sf_plane_bytes + sf_idx] = 0u;
            *reinterpret_cast<uint2*>(dst_base + fp4_off) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(dst_base + plane_bytes + fp4_off) = make_uint2(0u, 0u);
            return;
        }
        const int base0 = static_cast<int>(si::gpu::nvfp4_f32_to_ue4m3((amax * kNvfp4P0Scale) * (1.0f / 6.0f)));
        const int d0_arr[5] = {-1, 0, 1, 2, 4};
        const int d1_arr[2] = {0, 4};
        uint8_t best_sf0 = static_cast<uint8_t>(max(1, min(0x7E, base0)));
        uint8_t best_sf1 = 0u;
        uint32_t bw0_0 = 0u, bw1_0 = 0u;
        uint32_t bw0_1 = 0u, bw1_1 = 0u;
        float best_err2 = 3.402823466e+38f;
        int prev0 = -1;
        #pragma unroll
        for (int k0 = 0; k0 < 5; ++k0) {
            const int ci0 = max(1, min(0x7E, base0 + d0_arr[k0]));
            if (ci0 == prev0) continue;
            prev0 = ci0;
            const uint8_t sf_c0 = static_cast<uint8_t>(ci0);
            const float sc0 = si::gpu::nvfp4_ue4m3_to_f32(sf_c0);
            if (!(sc0 > 0.0f)) continue;
            const float inv0 = kNvfp4P0Scale / sc0;
            const float dsc0 = sc0 * kNvfp4InvP0Scale;
            float r1[16];
            float r1_norm2 = 0.0f, r1_amax = 0.0f;
            uint8_t b0[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float x0 = v[2 * p + 0], x1 = v[2 * p + 1];
                float dq0 = 0.0f, dq1 = 0.0f;
                b0[p] = nvfp4_pack_pair_dq(x0 * inv0, x1 * inv0, dq0, dq1);
                const float e0 = x0 - dq0 * dsc0, e1 = x1 - dq1 * dsc0;
                r1[2 * p + 0] = e0; r1[2 * p + 1] = e1;
                r1_amax = fmaxf(r1_amax, fmaxf(fabsf(e0), fabsf(e1)));
                r1_norm2 = fmaf(e0, e0, fmaf(e1, e1, r1_norm2));
            }
            const uint32_t w0_0 = static_cast<uint32_t>(b0[0]) | (static_cast<uint32_t>(b0[1]) << 8u) |
                                  (static_cast<uint32_t>(b0[2]) << 16u) | (static_cast<uint32_t>(b0[3]) << 24u);
            const uint32_t w1_0 = static_cast<uint32_t>(b0[4]) | (static_cast<uint32_t>(b0[5]) << 8u) |
                                  (static_cast<uint32_t>(b0[6]) << 16u) | (static_cast<uint32_t>(b0[7]) << 24u);
            if (!(r1_amax > 0.0f)) {
                best_sf0 = sf_c0; best_sf1 = 0u;
                bw0_0 = w0_0; bw1_0 = w1_0;
                bw0_1 = 0u; bw1_1 = 0u;
                break;
            }
            const int base1 = static_cast<int>(si::gpu::nvfp4_f32_to_ue4m3((r1_amax * kNvfp4P1Scale) * (1.0f / 6.0f)));
            int prev1 = -1;
            #pragma unroll
            for (int k1 = 0; k1 < 2; ++k1) {
                const int ci1 = max(1, min(0x7E, base1 + d1_arr[k1]));
                if (ci1 == prev1) continue;
                prev1 = ci1;
                const uint8_t sf_c1 = static_cast<uint8_t>(ci1);
                const float sc1 = si::gpu::nvfp4_ue4m3_to_f32(sf_c1);
                if (!(sc1 > 0.0f)) continue;
                const float inv1 = kNvfp4P1Scale / sc1;
                const float dsc1 = sc1 * kNvfp4InvP1Scale;
                float num = 0.0f, den = 0.0f;
                uint8_t b1[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const float x0 = r1[2 * p + 0], x1 = r1[2 * p + 1];
                    float dq0 = 0.0f, dq1 = 0.0f;
                    b1[p] = nvfp4_pack_pair_dq(x0 * inv1, x1 * inv1, dq0, dq1);
                    num = fmaf(x0, dq0, fmaf(x1, dq1, num));
                    den = fmaf(dq0, dq0, fmaf(dq1, dq1, den));
                }
                if (!(den > 0.0f)) continue;
                uint8_t out_sf1 = sf_c1;
                float err2 = r1_norm2 + dsc1 * fmaf(dsc1, den, -2.0f * num);
                if (num > 0.0f) {
                    const uint8_t sf_ls = si::gpu::nvfp4_f32_to_ue4m3((num / den) * kNvfp4P1Scale);
                    const float dsc_ls = si::gpu::nvfp4_ue4m3_to_f32(sf_ls) * kNvfp4InvP1Scale;
                    if (dsc_ls > 0.0f) {
                        const float err2_ls = r1_norm2 + dsc_ls * fmaf(dsc_ls, den, -2.0f * num);
                        if (err2_ls < err2) { err2 = err2_ls; out_sf1 = sf_ls; }
                    }
                }
                if (err2 < best_err2) {
                    best_err2 = err2;
                    best_sf0 = sf_c0; best_sf1 = out_sf1;
                    bw0_0 = w0_0; bw1_0 = w1_0;
                    bw0_1 = static_cast<uint32_t>(b1[0]) | (static_cast<uint32_t>(b1[1]) << 8u) |
                            (static_cast<uint32_t>(b1[2]) << 16u) | (static_cast<uint32_t>(b1[3]) << 24u);
                    bw1_1 = static_cast<uint32_t>(b1[4]) | (static_cast<uint32_t>(b1[5]) << 8u) |
                            (static_cast<uint32_t>(b1[6]) << 16u) | (static_cast<uint32_t>(b1[7]) << 24u);
                }
            }
        }
        sf_dst[sf_idx] = best_sf0;
        sf_dst[sf_plane_bytes + sf_idx] = best_sf1;
        *reinterpret_cast<uint2*>(dst_base + fp4_off) = make_uint2(bw0_0, bw1_0);
        *reinterpret_cast<uint2*>(dst_base + plane_bytes + fp4_off) = make_uint2(bw0_1, bw1_1);
        return;
    }
    (void)sf_plane_bytes;

    // L=3: 4x pre-scaled peak-4.0 with ceiling guard so sc_eff >= sc_raw -> |rem| <= 4.0 and 8*(rem - dq) never saturates E2M1!
    const float sc_raw = (amax * kNvfp4P0Scale) * 0.25f;
    uint8_t sf_u8 = si::gpu::nvfp4_f32_to_ue4m3(sc_raw);
    float sc_eff  = si::gpu::nvfp4_ue4m3_to_f32(sf_u8);
    if (sf_u8 < 0x7Eu && sc_eff < sc_raw) {
        ++sf_u8;
        sc_eff = si::gpu::nvfp4_ue4m3_to_f32(sf_u8);
    }
    const float inv_sc  = (sc_eff > 0.0f) ? (kNvfp4P0Scale / sc_eff) : 0.0f;
    sf_dst[si::gpu::nvfp4_sf_swizzle_idx(row, k_sf, k_sf_pad)] = sf_u8;

    float rem[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) rem[i] = v[i] * inv_sc;

    #pragma unroll
    for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
        uint8_t bytes[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float dq0 = 0.0f, dq1 = 0.0f;
            bytes[p] = nvfp4_pack_pair_dq(rem[2 * p + 0], rem[2 * p + 1], dq0, dq1);
            if constexpr (LEVELS > 1u) {
                rem[2 * p + 0] = (rem[2 * p + 0] - dq0) * 8.0f;
                rem[2 * p + 1] = (rem[2 * p + 1] - dq1) * 8.0f;
            }
        }
        const uint32_t w0 = static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8u) |
                            (static_cast<uint32_t>(bytes[2]) << 16u) | (static_cast<uint32_t>(bytes[3]) << 24u);
        const uint32_t w1 = static_cast<uint32_t>(bytes[4]) | (static_cast<uint32_t>(bytes[5]) << 8u) |
                            (static_cast<uint32_t>(bytes[6]) << 16u) | (static_cast<uint32_t>(bytes[7]) << 24u);
        *reinterpret_cast<uint2*>(dst_base + static_cast<std::size_t>(lv) * plane_bytes + fp4_off) = make_uint2(w0, w1);
    }
}

template <uint32_t LEVELS>
__global__ void __launch_bounds__(256)
k_f32_to_nvfp4_multi_swizzled_2d(const float* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                                 uint8_t* __restrict__ dst_sf, uint32_t M, uint32_t M_pad, uint32_t K) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (M_pad + 127u) & ~127u;
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t sf_plane_bytes = static_cast<std::size_t>(r_pad) * k_sf_pad;
    const uint32_t row      = blockIdx.y;
    const uint32_t blk      = blockIdx.x * 256u + threadIdx.x;
    if (blk >= k_sf_pad || row >= M) return;
    if (blk >= k_sf) {
        for (uint32_t pr = row; pr < r_pad; pr += M) {
            const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
            dst_sf[pidx] = 0u;
            if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        }
        return;
    }
    const float4* sp = reinterpret_cast<const float4*>(src + (static_cast<std::size_t>(row) * K) + (blk << 4u));
    float v[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = sp[i];
        v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16_multi<LEVELS>(v, dst_fp4, fp4_off, plane_bytes, dst_sf, sf_plane_bytes, row, blk, k_sf_pad);
    for (uint32_t pr = row + M; pr < r_pad; pr += M) {
        const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
        dst_sf[pidx] = 0u;
        if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        if (pr < M_pad) {
            const std::size_t p_off = (static_cast<std::size_t>(pr) * k_sf + blk) * 8u;
            #pragma unroll
            for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
                *reinterpret_cast<uint64_t*>(dst_fp4 + static_cast<std::size_t>(lv) * plane_bytes + p_off) = 0ull;
            }
        }
    }
}

template <uint32_t LEVELS>
__global__ void __launch_bounds__(256)
k_silu_mul_to_nvfp4_multi_swizzled_2d(const float* __restrict__ gate, const float* __restrict__ up,
                                      uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf,
                                      uint32_t M, uint32_t M_pad, uint32_t K, uint32_t gelu) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (M_pad + 127u) & ~127u;
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t sf_plane_bytes = static_cast<std::size_t>(r_pad) * k_sf_pad;
    const uint32_t row      = blockIdx.y;
    const uint32_t blk      = blockIdx.x * 256u + threadIdx.x;
    if (blk >= k_sf_pad || row >= M) return;
    if (blk >= k_sf) {
        for (uint32_t pr = row; pr < r_pad; pr += M) {
            const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
            dst_sf[pidx] = 0u;
            if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        }
        return;
    }
    const std::size_t elem_off = static_cast<std::size_t>(row) * K + (blk << 4u);
    const float4* gp = reinterpret_cast<const float4*>(gate + elem_off);
    const float4* up_p = reinterpret_cast<const float4*>(up + elem_off);
    auto act_fn = [gelu](float g, float u) -> float {
        const float ag = gelu
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + __expf(-g)));
        return ag * u;
    };
    float v[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 gf = gp[i], uf = up_p[i];
        v[4 * i + 0] = act_fn(gf.x, uf.x); v[4 * i + 1] = act_fn(gf.y, uf.y);
        v[4 * i + 2] = act_fn(gf.z, uf.z); v[4 * i + 3] = act_fn(gf.w, uf.w);
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16_multi<LEVELS>(v, dst_fp4, fp4_off, plane_bytes, dst_sf, sf_plane_bytes, row, blk, k_sf_pad);
    for (uint32_t pr = row + M; pr < r_pad; pr += M) {
        const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
        dst_sf[pidx] = 0u;
        if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        if (pr < M_pad) {
            const std::size_t p_off = (static_cast<std::size_t>(pr) * k_sf + blk) * 8u;
            #pragma unroll
            for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
                *reinterpret_cast<uint64_t*>(dst_fp4 + static_cast<std::size_t>(lv) * plane_bytes + p_off) = 0ull;
            }
        }
    }
}

inline void launch_f32_to_nvfp4_act(cudaStream_t stream, const float* src, uint8_t* dst_fp4,
                                    uint8_t* dst_sf, uint32_t M, uint32_t M_pad, uint32_t K, uint32_t lv) {
    const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
    dim3 qgrd((k_sf_pad + 255u) / 256u, M);
    if      (lv == 3u) k_f32_to_nvfp4_multi_swizzled_2d<3u><<<qgrd, 256u, 0, stream>>>(src, dst_fp4, dst_sf, M, M_pad, K);
    else if (lv == 2u) k_f32_to_nvfp4_multi_swizzled_2d<2u><<<qgrd, 256u, 0, stream>>>(src, dst_fp4, dst_sf, M, M_pad, K);
    else               k_f32_to_nvfp4_multi_swizzled_2d<1u><<<qgrd, 256u, 0, stream>>>(src, dst_fp4, dst_sf, M, M_pad, K);
}

inline bool nvfp4_ffn_f16_scratch_enabled() noexcept {
    static const bool en = []() -> bool {
        const char* v = std::getenv("SI_CUDA_NVFP4_FFN_F16");
        if (!v || !v[0]) return true; // Default ON: FP16 Gate+Up/QKV intermediate fits 64MB L2 & halves scratch VRAM!
        return v[0] != '0';
    }();
    return en;
}

template <uint32_t LEVELS, bool IS_F16>
__global__ void __launch_bounds__(256)
k_silu_mul_cat_to_nvfp4_multi_swizzled_2d(const void* __restrict__ gu_cat,
                                          uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf,
                                          uint32_t M, uint32_t M_pad, uint32_t FF,
                                          float rel_g, float rel_u, uint32_t gelu) {
    const uint32_t k_sf     = FF >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (M_pad + 127u) & ~127u;
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * FF) >> 1u;
    const std::size_t sf_plane_bytes = static_cast<std::size_t>(r_pad) * k_sf_pad;
    const uint32_t row      = blockIdx.y;
    const uint32_t blk      = blockIdx.x * 256u + threadIdx.x;
    if (blk >= k_sf_pad || row >= M) return;
    if (blk >= k_sf) {
        for (uint32_t pr = row; pr < r_pad; pr += M) {
            const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
            dst_sf[pidx] = 0u;
            if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        }
        return;
    }
    const std::size_t row_off = static_cast<std::size_t>(row) * (2u * FF);
    const std::size_t g_off   = row_off + (static_cast<std::size_t>(blk) << 4u);
    const std::size_t u_off   = g_off + FF;
    auto act_fn = [gelu](float g, float u) -> float {
        const float ag = gelu
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + __expf(-g)));
        return ag * u;
    };
    float v[16];
    if constexpr (IS_F16) {
        const uint4* gp = reinterpret_cast<const uint4*>(static_cast<const __half*>(gu_cat) + g_off);
        const uint4* up = reinterpret_cast<const uint4*>(static_cast<const __half*>(gu_cat) + u_off);
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 g4 = gp[c], u4 = up[c];
            const uint32_t gw[4] = {g4.x, g4.y, g4.z, g4.w};
            const uint32_t uw[4] = {u4.x, u4.y, u4.z, u4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[p]));
                const float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&uw[p]));
                v[c * 8 + p * 2 + 0] = act_fn(gf.x * rel_g, uf.x * rel_u);
                v[c * 8 + p * 2 + 1] = act_fn(gf.y * rel_g, uf.y * rel_u);
            }
        }
    } else {
        const float4* gp = reinterpret_cast<const float4*>(static_cast<const float*>(gu_cat) + g_off);
        const float4* up = reinterpret_cast<const float4*>(static_cast<const float*>(gu_cat) + u_off);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 gf = gp[i], uf = up[i];
            v[4 * i + 0] = act_fn(gf.x * rel_g, uf.x * rel_u);
            v[4 * i + 1] = act_fn(gf.y * rel_g, uf.y * rel_u);
            v[4 * i + 2] = act_fn(gf.z * rel_g, uf.z * rel_u);
            v[4 * i + 3] = act_fn(gf.w * rel_g, uf.w * rel_u);
        }
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16_multi<LEVELS>(v, dst_fp4, fp4_off, plane_bytes, dst_sf, sf_plane_bytes, row, blk, k_sf_pad);
    for (uint32_t pr = row + M; pr < r_pad; pr += M) {
        const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
        dst_sf[pidx] = 0u;
        if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        if (pr < M_pad) {
            const std::size_t p_off = (static_cast<std::size_t>(pr) * k_sf + blk) * 8u;
            #pragma unroll
            for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
                *reinterpret_cast<uint64_t*>(dst_fp4 + static_cast<std::size_t>(lv) * plane_bytes + p_off) = 0ull;
            }
        }
    }
}

template <bool IS_F16>
__global__ void __launch_bounds__(256)
k_split_scale_4way(const void* __restrict__ src_cat,
                   float* __restrict__ o0, float* __restrict__ o1,
                   float* __restrict__ o2, float* __restrict__ o3,
                   uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3,
                   float s0, float s1, float s2, float s3, uint32_t M) {
    const uint32_t tot_n = n0 + n1 + n2 + n3;
    const uint32_t tot_v4 = tot_n >> 2u;
    const uint32_t row = blockIdx.y;
    const uint32_t c4  = blockIdx.x * 256u + threadIdx.x;
    if (row >= M || c4 >= tot_v4) return;
    const uint32_t col = c4 << 2u;

    float4 fv;
    const std::size_t src_off = static_cast<std::size_t>(row) * tot_n + col;
    if constexpr (IS_F16) {
        const uint2 h4 = *reinterpret_cast<const uint2*>(static_cast<const __half*>(src_cat) + src_off);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
        fv = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        fv = *reinterpret_cast<const float4*>(static_cast<const float*>(src_cat) + src_off);
    }

    float* dst = nullptr;
    uint32_t loc = 0u, dst_n = 0u;
    float sc = 1.0f;
    if (col < n0) {
        dst = o0; loc = col; dst_n = n0; sc = s0;
    } else if (col < n0 + n1) {
        dst = o1; loc = col - n0; dst_n = n1; sc = s1;
    } else if (col < n0 + n1 + n2) {
        dst = o2; loc = col - n0 - n1; dst_n = n2; sc = s2;
    } else {
        dst = o3; loc = col - n0 - n1 - n2; dst_n = n3; sc = s3;
    }
    if (dst) {
        fv.x *= sc; fv.y *= sc; fv.z *= sc; fv.w *= sc;
        *reinterpret_cast<float4*>(dst + static_cast<std::size_t>(row) * dst_n + loc) = fv;
    }
}

template <uint32_t LEVELS>
__global__ void __launch_bounds__(256)
k_sigmoid_mul_to_nvfp4_multi_swizzled_2d(const float* __restrict__ gate, const float* __restrict__ y,
                                         uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf,
                                         uint32_t M, uint32_t M_pad, uint32_t K) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (M_pad + 127u) & ~127u;
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t sf_plane_bytes = static_cast<std::size_t>(r_pad) * k_sf_pad;
    const uint32_t row      = blockIdx.y;
    const uint32_t blk      = blockIdx.x * 256u + threadIdx.x;
    if (blk >= k_sf_pad || row >= M) return;
    if (blk >= k_sf) {
        for (uint32_t pr = row; pr < r_pad; pr += M) {
            const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
            dst_sf[pidx] = 0u;
            if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        }
        return;
    }
    const std::size_t off = static_cast<std::size_t>(row) * K + (static_cast<std::size_t>(blk) << 4u);
    const float4* gp = reinterpret_cast<const float4*>(gate + off);
    const float4* yp = reinterpret_cast<const float4*>(y + off);
    float v[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 gf = gp[i], yf = yp[i];
        v[4 * i + 0] = yf.x / (1.0f + __expf(-gf.x));
        v[4 * i + 1] = yf.y / (1.0f + __expf(-gf.y));
        v[4 * i + 2] = yf.z / (1.0f + __expf(-gf.z));
        v[4 * i + 3] = yf.w / (1.0f + __expf(-gf.w));
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16_multi<LEVELS>(v, dst_fp4, fp4_off, plane_bytes, dst_sf, sf_plane_bytes, row, blk, k_sf_pad);
    for (uint32_t pr = row + M; pr < r_pad; pr += M) {
        const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad);
        dst_sf[pidx] = 0u;
        if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
        if (pr < M_pad) {
            const std::size_t p_off = (static_cast<std::size_t>(pr) * k_sf + blk) * 8u;
            #pragma unroll
            for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
                *reinterpret_cast<uint64_t*>(dst_fp4 + static_cast<std::size_t>(lv) * plane_bytes + p_off) = 0ull;
            }
        }
    }
}

__device__ __forceinline__ float nvfp4_block_sum_f32(float v, float* s_warp) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = blockDim.x >> 5u;
    v = si::gpu::subwarp32_allreduce_sum(v);
    if (lane == 0u) s_warp[warp] = v;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_warp[w];
        s_warp[0] = tot;
    }
    __syncthreads();
    return s_warp[0];
}

// Warp-convergent 4-lane (16-float) direct multi-plane NVFP4 quantization + swizzled scale write.
// Caller MUST invoke with all 32 lanes of every warp active; stores are guarded by `valid`.
template <uint32_t LEVELS>
__device__ __forceinline__ void nvfp4_emit_4lane_multi(float4 yv, bool valid, uint32_t row, uint32_t blk,
                                                       uint32_t rows, uint32_t M_pad, uint32_t r_pad,
                                                       uint32_t k_sf, std::size_t plane_bytes,
                                                       uint8_t* __restrict__ dst_fp4,
                                                       uint8_t* __restrict__ dst_sf) {
    const uint32_t sub = threadIdx.x & 3u;
    float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    const std::size_t sf_plane_bytes = static_cast<std::size_t>(r_pad) * ((k_sf + 3u) & ~3u);

    if constexpr (LEVELS == 1u) {
        uint8_t enc_sf = 0u, out_sf = 0u;
        const int base_idx = (amax > 0.0f) ? static_cast<int>(si::gpu::nvfp4_f32_to_ue4m3((amax * kNvfp4P0Scale) * (1.0f / 6.0f))) : 0;
        float best_obj = 3.402823466e+38f;
        if (amax > 0.0f) {
            enc_sf = static_cast<uint8_t>(max(1, min(0x7E, base_idx)));
            out_sf = enc_sf;
        }
        #pragma unroll
        for (int d = -3; d <= 6; ++d) {
            const uint8_t sf_c = (amax > 0.0f) ? static_cast<uint8_t>(max(1, min(0x7E, base_idx + d))) : 0u;
            const float sc = si::gpu::nvfp4_ue4m3_to_f32(sf_c);
            const float inv = (sc > 0.0f) ? (kNvfp4P0Scale / sc) : 0.0f;
            const float dsc = sc * kNvfp4InvP0Scale;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            (void)nvfp4_pack_pair_dq(yv.x * inv, yv.y * inv, d0, d1);
            (void)nvfp4_pack_pair_dq(yv.z * inv, yv.w * inv, d2, d3);
            float num = fmaf(yv.x, d0, fmaf(yv.y, d1, fmaf(yv.z, d2, yv.w * d3)));
            float den = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
            num += __shfl_xor_sync(0xFFFFFFFFu, num, 1); num += __shfl_xor_sync(0xFFFFFFFFu, num, 2);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1); den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            if (amax > 0.0f && dsc > 0.0f && den > 0.0f) {
                uint8_t cand_out = sf_c;
                float obj = dsc * fmaf(dsc, den, -2.0f * num);
                if (num > 0.0f) {
                    const uint8_t sf_ls = si::gpu::nvfp4_f32_to_ue4m3((num / den) * kNvfp4P0Scale);
                    const float dsc_ls = si::gpu::nvfp4_ue4m3_to_f32(sf_ls) * kNvfp4InvP0Scale;
                    if (dsc_ls > 0.0f) {
                        const float obj_ls = dsc_ls * fmaf(dsc_ls, den, -2.0f * num);
                        if (obj_ls < obj) { obj = obj_ls; cand_out = sf_ls; }
                    }
                }
                if (obj < best_obj) { best_obj = obj; enc_sf = sf_c; out_sf = cand_out; }
            }
        }
        const float sc_enc = si::gpu::nvfp4_ue4m3_to_f32(enc_sf);
        const float inv_enc = (sc_enc > 0.0f) ? (kNvfp4P0Scale / sc_enc) : 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
        const uint8_t b0 = nvfp4_pack_pair_dq(yv.x * inv_enc, yv.y * inv_enc, dq0, dq1);
        const uint8_t b1 = nvfp4_pack_pair_dq(yv.z * inv_enc, yv.w * inv_enc, dq2, dq3);
        const uint32_t pk16 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8u);
        const uint32_t mate = __shfl_xor_sync(0xFFFFFFFFu, pk16, 1);
        const uint32_t w32  = pk16 | (mate << 16u);
        const uint32_t w_hi = __shfl_xor_sync(0xFFFFFFFFu, w32, 2);
        if (valid && sub == 0u) {
            dst_sf[si::gpu::nvfp4_sf_swizzle_idx(row, blk, k_sf)] = out_sf;
            *reinterpret_cast<uint2*>(dst_fp4 + fp4_off) = make_uint2(w32, w_hi);
        }
    } else if constexpr (LEVELS == 2u) {
        uint8_t sf0 = 0u, sf1_enc = 0u, sf1_out = 0u;
        float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
        uint8_t p0_b0 = 0u, p0_b1 = 0u;
        const int base0 = (amax > 0.0f) ? static_cast<int>(si::gpu::nvfp4_f32_to_ue4m3((amax * kNvfp4P0Scale) * (1.0f / 6.0f))) : 0;
        const int d0_arr[5] = {-1, 0, 1, 2, 4};
        const int d1_arr[2] = {0, 4};
        float best_err2 = 3.402823466e+38f;
        #pragma unroll
        for (int k0 = 0; k0 < 5; ++k0) {
            const uint8_t sf_c0 = (amax > 0.0f) ? static_cast<uint8_t>(max(1, min(0x7E, base0 + d0_arr[k0]))) : 0u;
            const float sc0 = si::gpu::nvfp4_ue4m3_to_f32(sf_c0);
            const float inv0 = (sc0 > 0.0f) ? (kNvfp4P0Scale / sc0) : 0.0f;
            const float dsc0 = sc0 * kNvfp4InvP0Scale;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            const uint8_t cb0 = nvfp4_pack_pair_dq(yv.x * inv0, yv.y * inv0, q0, q1);
            const uint8_t cb1 = nvfp4_pack_pair_dq(yv.z * inv0, yv.w * inv0, q2, q3);
            const float er0 = yv.x - q0 * dsc0, er1 = yv.y - q1 * dsc0, er2 = yv.z - q2 * dsc0, er3 = yv.w - q3 * dsc0;
            float r1_amax = fmaxf(fmaxf(fabsf(er0), fabsf(er1)), fmaxf(fabsf(er2), fabsf(er3)));
            r1_amax = fmaxf(r1_amax, __shfl_xor_sync(0xFFFFFFFFu, r1_amax, 1));
            r1_amax = fmaxf(r1_amax, __shfl_xor_sync(0xFFFFFFFFu, r1_amax, 2));
            float r1_norm2 = fmaf(er0, er0, fmaf(er1, er1, fmaf(er2, er2, er3 * er3)));
            r1_norm2 += __shfl_xor_sync(0xFFFFFFFFu, r1_norm2, 1);
            r1_norm2 += __shfl_xor_sync(0xFFFFFFFFu, r1_norm2, 2);
            if (amax > 0.0f && dsc0 > 0.0f && !(r1_amax > 0.0f) && 0.0f < best_err2) {
                best_err2 = 0.0f; sf0 = sf_c0; sf1_enc = 0u; sf1_out = 0u;
                p0_b0 = cb0; p0_b1 = cb1;
                res0 = 0.0f; res1 = 0.0f; res2 = 0.0f; res3 = 0.0f;
            }
            const bool has_r1 = (amax > 0.0f) && (dsc0 > 0.0f) && (r1_amax > 0.0f);
            const int base1 = has_r1 ? static_cast<int>(si::gpu::nvfp4_f32_to_ue4m3((r1_amax * kNvfp4P1Scale) * (1.0f / 6.0f))) : 0;
            #pragma unroll
            for (int k1 = 0; k1 < 2; ++k1) {
                const uint8_t sf_c1 = has_r1 ? static_cast<uint8_t>(max(1, min(0x7E, base1 + d1_arr[k1]))) : 0u;
                const float sc1 = si::gpu::nvfp4_ue4m3_to_f32(sf_c1);
                const float inv1 = (sc1 > 0.0f) ? (kNvfp4P1Scale / sc1) : 0.0f;
                const float dsc1 = sc1 * kNvfp4InvP1Scale;
                float d0v = 0.0f, d1v = 0.0f, d2v = 0.0f, d3v = 0.0f;
                (void)nvfp4_pack_pair_dq(er0 * inv1, er1 * inv1, d0v, d1v);
                (void)nvfp4_pack_pair_dq(er2 * inv1, er3 * inv1, d2v, d3v);
                float num = fmaf(er0, d0v, fmaf(er1, d1v, fmaf(er2, d2v, er3 * d3v)));
                float den = fmaf(d0v, d0v, fmaf(d1v, d1v, fmaf(d2v, d2v, d3v * d3v)));
                num += __shfl_xor_sync(0xFFFFFFFFu, num, 1); num += __shfl_xor_sync(0xFFFFFFFFu, num, 2);
                den += __shfl_xor_sync(0xFFFFFFFFu, den, 1); den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
                if (has_r1 && dsc1 > 0.0f && den > 0.0f) {
                    uint8_t cand_out = sf_c1;
                    float err2 = r1_norm2 + dsc1 * fmaf(dsc1, den, -2.0f * num);
                    if (num > 0.0f) {
                        const uint8_t sf_ls = si::gpu::nvfp4_f32_to_ue4m3((num / den) * kNvfp4P1Scale);
                        const float dsc_ls = si::gpu::nvfp4_ue4m3_to_f32(sf_ls) * kNvfp4InvP1Scale;
                        if (dsc_ls > 0.0f) {
                            const float err2_ls = r1_norm2 + dsc_ls * fmaf(dsc_ls, den, -2.0f * num);
                            if (err2_ls < err2) { err2 = err2_ls; cand_out = sf_ls; }
                        }
                    }
                    if (err2 < best_err2) {
                        best_err2 = err2;
                        sf0 = sf_c0; sf1_enc = sf_c1; sf1_out = cand_out;
                        p0_b0 = cb0; p0_b1 = cb1;
                        res0 = er0; res1 = er1; res2 = er2; res3 = er3;
                    }
                }
            }
        }
        const uint32_t pk16_0 = static_cast<uint32_t>(p0_b0) | (static_cast<uint32_t>(p0_b1) << 8u);
        const uint32_t w32_0  = pk16_0 | (__shfl_xor_sync(0xFFFFFFFFu, pk16_0, 1) << 16u);
        const uint32_t w_hi_0 = __shfl_xor_sync(0xFFFFFFFFu, w32_0, 2);
        const float sc1_enc = si::gpu::nvfp4_ue4m3_to_f32(sf1_enc);
        const float inv1 = (sc1_enc > 0.0f) ? (kNvfp4P1Scale / sc1_enc) : 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        const uint8_t p1_b0 = nvfp4_pack_pair_dq(res0 * inv1, res1 * inv1, u0, u1);
        const uint8_t p1_b1 = nvfp4_pack_pair_dq(res2 * inv1, res3 * inv1, u2, u3);
        const uint32_t pk16_1 = static_cast<uint32_t>(p1_b0) | (static_cast<uint32_t>(p1_b1) << 8u);
        const uint32_t w32_1  = pk16_1 | (__shfl_xor_sync(0xFFFFFFFFu, pk16_1, 1) << 16u);
        const uint32_t w_hi_1 = __shfl_xor_sync(0xFFFFFFFFu, w32_1, 2);
        if (valid && sub == 0u) {
            const std::size_t sf_idx = si::gpu::nvfp4_sf_swizzle_idx(row, blk, k_sf);
            dst_sf[sf_idx] = sf0;
            dst_sf[sf_plane_bytes + sf_idx] = sf1_out;
            *reinterpret_cast<uint2*>(dst_fp4 + fp4_off) = make_uint2(w32_0, w_hi_0);
            *reinterpret_cast<uint2*>(dst_fp4 + plane_bytes + fp4_off) = make_uint2(w32_1, w_hi_1);
        }
    } else {
        const float sc_raw = (amax * kNvfp4P0Scale) * 0.25f;
        uint8_t sf_u8 = si::gpu::nvfp4_f32_to_ue4m3(sc_raw);
        float sc_eff  = si::gpu::nvfp4_ue4m3_to_f32(sf_u8);
        if (sf_u8 < 0x7Eu && sc_eff < sc_raw) {
            ++sf_u8;
            sc_eff = si::gpu::nvfp4_ue4m3_to_f32(sf_u8);
        }
        const float inv_sc  = (sc_eff > 0.0f) ? (kNvfp4P0Scale / sc_eff) : 0.0f;
        if (valid && sub == 0u) {
            dst_sf[si::gpu::nvfp4_sf_swizzle_idx(row, blk, k_sf)] = sf_u8;
        }
        float r0 = yv.x * inv_sc, r1 = yv.y * inv_sc, r2 = yv.z * inv_sc, r3 = yv.w * inv_sc;
        #pragma unroll
        for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
            float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
            const uint8_t b0 = nvfp4_pack_pair_dq(r0, r1, dq0, dq1);
            const uint8_t b1 = nvfp4_pack_pair_dq(r2, r3, dq2, dq3);
            r0 = (r0 - dq0) * 8.0f; r1 = (r1 - dq1) * 8.0f;
            r2 = (r2 - dq2) * 8.0f; r3 = (r3 - dq3) * 8.0f;
            const uint32_t pk16 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8u);
            const uint32_t mate = __shfl_xor_sync(0xFFFFFFFFu, pk16, 1);
            const uint32_t w32  = pk16 | (mate << 16u);
            const uint32_t w_hi = __shfl_xor_sync(0xFFFFFFFFu, w32, 2);
            if (valid && sub == 0u) {
                *reinterpret_cast<uint2*>(dst_fp4 + static_cast<std::size_t>(lv) * plane_bytes + fp4_off) = make_uint2(w32, w_hi);
            }
        }
    }

    if (valid && sub == 0u) {
        for (uint32_t pr = row + rows; pr < r_pad; pr += rows) {
            const std::size_t pidx = si::gpu::nvfp4_sf_swizzle_idx(pr, blk, k_sf);
            dst_sf[pidx] = 0u;
            if constexpr (LEVELS == 2u) dst_sf[sf_plane_bytes + pidx] = 0u;
            if (pr < M_pad) {
                const std::size_t p_off = (static_cast<std::size_t>(pr) * k_sf + blk) * 8u;
                #pragma unroll
                for (uint32_t lv = 0u; lv < LEVELS; ++lv) {
                    *reinterpret_cast<uint64_t*>(dst_fp4 + static_cast<std::size_t>(lv) * plane_bytes + p_off) = 0ull;
                }
            }
        }
    }
}

template <uint32_t LEVELS>
__global__ void __launch_bounds__(512)
k_postnorm_add_rmsnorm_nvfp4(const float* __restrict__ a, const float* __restrict__ b,
                             const float* __restrict__ w_post, const float* __restrict__ w_next,
                             float* __restrict__ h_out, float* __restrict__ y_norm,
                             uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf,
                             uint32_t rows, uint32_t M_pad, uint32_t cols,
                             float post_eps, uint32_t post_add_one,
                             float next_eps, uint32_t next_add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const uint32_t c4  = cols >> 2u;
    const uint32_t k_sf = cols >> 4u;
    const uint32_t r_pad = (M_pad + 127u) & ~127u;
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * cols) >> 1u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    const float4* a4  = reinterpret_cast<const float4*>(a + base);
    const float4* b4  = reinterpret_cast<const float4*>(b + base);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    float4* h4 = reinterpret_cast<float4*>(h_out + base);
    float4* y4 = reinterpret_cast<float4*>(y_norm + base);

    if (c4 <= blockDim.x * 4u) {
        float4 br[4];
        float sum_b = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * blockDim.x;
            if (i < c4) {
                const float4 bv = b4[i];
                br[k] = bv;
                sum_b = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sum_b))));
            }
        }
        const float inv_post = rsqrtf(nvfp4_block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);

        float4 hr[4];
        float sum_h = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * blockDim.x;
            if (i < c4) {
                const float4 av = a4[i];
                const float4 bv = br[k];
                const float4 wp = wp4[i];
                const float p0 = post_add_one ? (1.0f + wp.x) : wp.x;
                const float p1 = post_add_one ? (1.0f + wp.y) : wp.y;
                const float p2 = post_add_one ? (1.0f + wp.z) : wp.z;
                const float p3 = post_add_one ? (1.0f + wp.w) : wp.w;
                const float4 hv = make_float4(
                    fmaf(bv.x * inv_post, p0, av.x),
                    fmaf(bv.y * inv_post, p1, av.y),
                    fmaf(bv.z * inv_post, p2, av.z),
                    fmaf(bv.w * inv_post, p3, av.w));
                hr[k] = hv;
                h4[i] = hv;
                sum_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_h))));
            }
        }
        const float inv_next = rsqrtf(nvfp4_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);

        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * blockDim.x;
            const bool valid = (i < c4);
            float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                const float4 hv = hr[k];
                const float4 wn = wn4[i];
                const float n0 = next_add_one ? (1.0f + wn.x) : wn.x;
                const float n1 = next_add_one ? (1.0f + wn.y) : wn.y;
                const float n2 = next_add_one ? (1.0f + wn.z) : wn.z;
                const float n3 = next_add_one ? (1.0f + wn.w) : wn.w;
                yv = make_float4(hv.x * inv_next * n0, hv.y * inv_next * n1,
                                 hv.z * inv_next * n2, hv.w * inv_next * n3);
                __stcs(&y4[i], yv);
            }
            nvfp4_emit_4lane_multi<LEVELS>(yv, valid, row, i >> 2u, rows, M_pad, r_pad, k_sf, plane_bytes, dst_fp4, dst_sf);
        }
        return;
    }

    const uint32_t c4_ceil = (c4 + blockDim.x - 1u) & ~(blockDim.x - 1u);
    float sum_b = 0.0f;
    for (uint32_t i = tid; i < c4; i += blockDim.x) {
        const float4 bv = b4[i];
        sum_b = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sum_b))));
    }
    const float inv_post = rsqrtf(nvfp4_block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);

    float sum_h = 0.0f;
    for (uint32_t i = tid; i < c4; i += blockDim.x) {
        const float4 av = a4[i];
        const float4 bv = b4[i];
        const float4 wp = wp4[i];
        const float p0 = post_add_one ? (1.0f + wp.x) : wp.x;
        const float p1 = post_add_one ? (1.0f + wp.y) : wp.y;
        const float p2 = post_add_one ? (1.0f + wp.z) : wp.z;
        const float p3 = post_add_one ? (1.0f + wp.w) : wp.w;
        const float4 hv = make_float4(
            fmaf(bv.x * inv_post, p0, av.x), fmaf(bv.y * inv_post, p1, av.y),
            fmaf(bv.z * inv_post, p2, av.z), fmaf(bv.w * inv_post, p3, av.w));
        h4[i] = hv;
        sum_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_h))));
    }
    const float inv_next = rsqrtf(nvfp4_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);

    for (uint32_t base_i = 0u; base_i < c4_ceil; base_i += blockDim.x) {
        const uint32_t i = base_i + tid;
        const bool valid = (i < c4);
        float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            const float4 hv = h4[i];
            const float4 wn = wn4[i];
            const float n0 = next_add_one ? (1.0f + wn.x) : wn.x;
            const float n1 = next_add_one ? (1.0f + wn.y) : wn.y;
            const float n2 = next_add_one ? (1.0f + wn.z) : wn.z;
            const float n3 = next_add_one ? (1.0f + wn.w) : wn.w;
            yv = make_float4(hv.x * inv_next * n0, hv.y * inv_next * n1,
                             hv.z * inv_next * n2, hv.w * inv_next * n3);
            __stcs(&y4[i], yv);
        }
        nvfp4_emit_4lane_multi<LEVELS>(yv, valid, row, i >> 2u, rows, M_pad, r_pad, k_sf, plane_bytes, dst_fp4, dst_sf);
    }
}

template <uint32_t LEVELS>
__global__ void __launch_bounds__(512)
k_add_rmsnorm_nvfp4(const float* __restrict__ a, const float* __restrict__ b,
                    const float* __restrict__ w,
                    float* __restrict__ h_out, float* __restrict__ y_norm,
                    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf,
                    uint32_t rows, uint32_t M_pad, uint32_t cols,
                    float eps, uint32_t add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const uint32_t c4  = cols >> 2u;
    const uint32_t k_sf = cols >> 4u;
    const uint32_t r_pad = (M_pad + 127u) & ~127u;
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * cols) >> 1u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    const float4* a4 = reinterpret_cast<const float4*>(a + base);
    const float4* b4 = reinterpret_cast<const float4*>(b + base);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* h4 = reinterpret_cast<float4*>(h_out + base);
    float4* y4 = reinterpret_cast<float4*>(y_norm + base);

    if (c4 <= blockDim.x * 4u) {
        float4 hr[4];
        float sum_h = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * blockDim.x;
            if (i < c4) {
                const float4 av = a4[i], bv = b4[i];
                const float4 hv = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
                hr[k] = hv;
                h4[i] = hv;
                sum_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_h))));
            }
        }
        const float inv = rsqrtf(nvfp4_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * blockDim.x;
            const bool valid = (i < c4);
            float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                const float4 hv = hr[k], wn = w4[i];
                const float n0 = add_one ? (1.0f + wn.x) : wn.x;
                const float n1 = add_one ? (1.0f + wn.y) : wn.y;
                const float n2 = add_one ? (1.0f + wn.z) : wn.z;
                const float n3 = add_one ? (1.0f + wn.w) : wn.w;
                yv = make_float4(hv.x * inv * n0, hv.y * inv * n1, hv.z * inv * n2, hv.w * inv * n3);
                __stcs(&y4[i], yv);
            }
            nvfp4_emit_4lane_multi<LEVELS>(yv, valid, row, i >> 2u, rows, M_pad, r_pad, k_sf, plane_bytes, dst_fp4, dst_sf);
        }
        return;
    }

    const uint32_t c4_ceil = (c4 + blockDim.x - 1u) & ~(blockDim.x - 1u);
    float sum_h = 0.0f;
    for (uint32_t i = tid; i < c4; i += blockDim.x) {
        const float4 av = a4[i], bv = b4[i];
        const float4 hv = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
        h4[i] = hv;
        sum_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_h))));
    }
    const float inv = rsqrtf(nvfp4_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + eps);
    for (uint32_t base_i = 0u; base_i < c4_ceil; base_i += blockDim.x) {
        const uint32_t i = base_i + tid;
        const bool valid = (i < c4);
        float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            const float4 hv = h4[i], wn = w4[i];
            const float n0 = add_one ? (1.0f + wn.x) : wn.x;
            const float n1 = add_one ? (1.0f + wn.y) : wn.y;
            const float n2 = add_one ? (1.0f + wn.z) : wn.z;
            const float n3 = add_one ? (1.0f + wn.w) : wn.w;
            yv = make_float4(hv.x * inv * n0, hv.y * inv * n1, hv.z * inv * n2, hv.w * inv * n3);
            __stcs(&y4[i], yv);
        }
        nvfp4_emit_4lane_multi<LEVELS>(yv, valid, row, i >> 2u, rows, M_pad, r_pad, k_sf, plane_bytes, dst_fp4, dst_sf);
    }
}

template <uint32_t LEVELS>
__global__ void __launch_bounds__(512)
k_rmsnorm_nvfp4(const float* __restrict__ x, const float* __restrict__ w,
                float* __restrict__ y,
                uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf,
                uint32_t rows, uint32_t M_pad, uint32_t cols,
                float eps, uint32_t add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const uint32_t c4  = cols >> 2u;
    const uint32_t k_sf = cols >> 4u;
    const uint32_t r_pad = (M_pad + 127u) & ~127u;
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * cols) >> 1u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y + base);

    const uint32_t c4_ceil = (c4 + blockDim.x - 1u) & ~(blockDim.x - 1u);
    float sum_x = 0.0f;
    for (uint32_t i = tid; i < c4; i += blockDim.x) {
        const float4 xv = x4[i];
        sum_x = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sum_x))));
    }
    const float inv = rsqrtf(nvfp4_block_sum_f32(sum_x, s_warp) / static_cast<float>(cols) + eps);
    for (uint32_t base_i = 0u; base_i < c4_ceil; base_i += blockDim.x) {
        const uint32_t i = base_i + tid;
        const bool valid = (i < c4);
        float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            const float4 xv = x4[i], wn = w4[i];
            const float n0 = add_one ? (1.0f + wn.x) : wn.x;
            const float n1 = add_one ? (1.0f + wn.y) : wn.y;
            const float n2 = add_one ? (1.0f + wn.z) : wn.z;
            const float n3 = add_one ? (1.0f + wn.w) : wn.w;
            yv = make_float4(xv.x * inv * n0, xv.y * inv * n1, xv.z * inv * n2, xv.w * inv * n3);
            __stcs(&y4[i], yv);
        }
        nvfp4_emit_4lane_multi<LEVELS>(yv, valid, row, i >> 2u, rows, M_pad, r_pad, k_sf, plane_bytes, dst_fp4, dst_sf);
    }
}

#endif

inline constexpr uint64_t nvfp4_plan_key(uint32_t m_key, uint32_t n_pad, uint32_t k,
                                         bool c_is_f16 = false) noexcept {
    return (c_is_f16 ? (1ULL << 63) : 0ULL) |
           (static_cast<uint64_t>(m_key) << 40) |
           (static_cast<uint64_t>(n_pad) << 20) |
           static_cast<uint64_t>(k);
}
#endif
} // namespace

void CudaDevice::init_gemm_runtime() {
    prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_dequant_q8_0_to_f16));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (has_fp4_tc_) {
        prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_f32_to_nvfp4_swizzled_2d));
        prewarm_cuda_kernel(reinterpret_cast<const void*>(si::gpu::k_silu_mul_to_nvfp4_swizzled_2d));
    }
#endif
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // Pre-warm cuBLASLt Blackwell NVFP4 cubin/JIT ONCE at init so Chunk 1 of prefill has ZERO 80ms cold spike!
    if (cublaslt_ && has_fp4_tc_) {
        // Compact ~23 MiB temporary prewarm (freed immediately) using runtime workspace size so even 8 GB Blackwell SKUs prewarm large-NK cubins cleanly.
        constexpr uint32_t kWm = 384u, kWn = 4096u, kWk = 4096u;
        constexpr std::size_t kWs = kNvfp4LtWsBytes;
        void *da = nullptr, *db = nullptr, *dc = nullptr, *dsa = nullptr, *dsb = nullptr, *dws = nullptr;
        if (cudaMalloc(&da, (kWm * kWk) / 2u) == cudaSuccess &&
            cudaMalloc(&db, (kWn * kWk) / 2u) == cudaSuccess &&
            cudaMalloc(&dc, kWm * kWn * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&dsa, si::gpu::nvfp4_sf_bytes(kWm, kWk)) == cudaSuccess &&
            cudaMalloc(&dsb, si::gpu::nvfp4_sf_bytes(kWn, kWk)) == cudaSuccess &&
            cudaMalloc(&dws, kWs) == cudaSuccess) {
            cudaMemsetAsync(da, 0, (kWm * kWk) / 2u, stream_->handle());
            cudaMemsetAsync(db, 0, (kWn * kWk) / 2u, stream_->handle());
            cudaMemsetAsync(dsa, 0, si::gpu::nvfp4_sf_bytes(kWm, kWk), stream_->handle());
            cudaMemsetAsync(dsb, 0, si::gpu::nvfp4_sf_bytes(kWn, kWk), stream_->handle());
            cublasLtMatmulDesc_t desc = nullptr;
            if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                const cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
                const cublasLtMatmulMatrixScale_t sc = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc, sizeof(sc));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc, sizeof(sc));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsb, sizeof(dsb));
                (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsa, sizeof(dsa));
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWs, sizeof(kWs));
                    const float alpha_v = 1.0f, beta_v = 0.0f;
                    // Pre-warm small/mid/large-M (16..384) and 1K/2K/4K-NK Blackwell FP4 TC cubins
                    // reusing the same scratch so first short or long prompt has zero JIT spike.
                    struct WarmShape { uint32_t m, n, k; };
                    static constexpr WarmShape kShapes[] = {
                        {16u, 1024u, 1024u}, {48u, 1024u, 1024u}, {112u, 1024u, 1024u},
                        {16u, 256u, 4096u}, {112u, 256u, 4096u}, {112u, 4096u, 1024u},
                        {112u, 512u, 2048u}, {112u, 2048u, 512u},
                        {128u, 2048u, 2048u}, {256u, 2048u, 2048u},
                        {144u, 4096u, 4096u}, {384u, 4096u, 4096u},
                    };
                    for (const auto& ws : kShapes) {
                        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
                        if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, ws.k, ws.n, ws.k) == CUBLAS_STATUS_SUCCESS &&
                            cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, ws.k, ws.m, ws.k) == CUBLAS_STATUS_SUCCESS &&
                            cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, ws.n, ws.m, ws.n) == CUBLAS_STATUS_SUCCESS) {
                            cublasLtMatmulHeuristicResult_t heur{};
                            int found = 0;
                            if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, desc, layA, layB, layC, layC, pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0) {
                                (void)cublasLtMatmul(cublaslt_, desc, &alpha_v, db, layA, da, layB, &beta_v, dc, layC, dc, layC, &heur.algo, dws, kWs, stream_->handle());
                            }
                        }
                        if (layC) cublasLtMatrixLayoutDestroy(layC);
                        if (layB) cublasLtMatrixLayoutDestroy(layB);
                        if (layA) cublasLtMatrixLayoutDestroy(layA);
                    }
                    (void)cudaStreamSynchronize(stream_->handle());
                    cublasLtMatmulPreferenceDestroy(pref);
                }
                cublasLtMatmulDescDestroy(desc);
            }
        }
        if (dws) cudaFree(dws);
        if (dsb) cudaFree(dsb);
        if (dsa) cudaFree(dsa);
        if (dc)  cudaFree(dc);
        if (db)  cudaFree(db);
        if (da)  cudaFree(da);
    }
#endif
}

static void pack_nvfp4_planar_slice(const BlockNVFP4* blks, uint32_t src_row_beg, uint32_t n_rows,
                                    uint32_t nb64, std::size_t row_qs_b,
                                    uint8_t* qs_dst, uint32_t* sf_dst32) {
    for (uint32_t lr = 0u; lr < n_rows; ++lr) {
        const BlockNVFP4* brow = blks + static_cast<std::size_t>(src_row_beg + lr) * nb64;
        uint8_t* qrow = qs_dst + static_cast<std::size_t>(lr) * row_qs_b;
        const uint32_t r_tile   = lr >> 7u;
        const uint32_t r_loc    = lr & 127u;
        const uint32_t row_grp  = r_loc & 31u;
        const uint32_t row_quad = r_loc >> 5u;
        const std::size_t tile_base = static_cast<std::size_t>(r_tile) * nb64;
        const std::size_t lane_off  = static_cast<std::size_t>(row_grp) * 4u + row_quad;
        for (uint32_t b = 0u; b < nb64; ++b) {
            std::memcpy(qrow + static_cast<std::size_t>(b) * 32u, brow[b].qs, 32u);
            uint32_t sw = 0u;
            std::memcpy(&sw, brow[b].sc, 4u);
            sf_dst32[(tile_base + b) * 128u + lane_off] = sw;
        }
    }
}

StatusOr<BufferPtr> CudaDevice::upload_quantized_weight(DType dt, const void* src,
                                            uint64_t rows, uint64_t cols,
                                            MemDomain domain) {
    if (dt != DType::NVFP4 || domain != MemDomain::DeviceLocal ||
        !src || rows == 0u || cols == 0u || (cols & 63u) != 0u) {
        return Status::unimplemented("cuda upload_quantized_weight: fallback to raw");
    }
    const uint32_t N = static_cast<uint32_t>(rows);
    const uint32_t K = static_cast<uint32_t>(cols);
    const uint32_t nb64 = K >> 6u;
    const std::size_t total_blks = static_cast<std::size_t>(N) * nb64;
    const auto* blks = static_cast<const BlockNVFP4*>(src);
    const float d0 = blks[0].d;
    uint32_t d0_bits = 0u;
    std::memcpy(&d0_bits, &d0, sizeof(uint32_t));
    bool uniform_d = true;
    for (std::size_t i = 1u; i < total_blks; ++i) {
        uint32_t bi = 0u;
        std::memcpy(&bi, &blks[i].d, sizeof(uint32_t));
        if (bi != d0_bits) { uniform_d = false; break; }
    }
    if (!uniform_d) {
        return Status::unimplemented("cuda upload_quantized_weight: non-uniform NVFP4 d");
    }

    const uint32_t N_pad = (N + 15u) & ~15u;
    const std::size_t row_qs_b = static_cast<std::size_t>(K >> 1u);
    const std::size_t qs_bytes = (static_cast<std::size_t>(N_pad) * row_qs_b + 255ull) & ~255ull;
    const std::size_t sf_bytes = si::gpu::nvfp4_sf_bytes(N_pad, K);
    const std::size_t tot_bytes = qs_bytes + sf_bytes;

    std::vector<uint8_t> staged(tot_bytes, 0u);
    uint8_t* qs_dst = staged.data();
    auto* sf_dst32 = reinterpret_cast<uint32_t*>(staged.data() + qs_bytes);

    auto pack_rows = [&](uint32_t r_beg, uint32_t r_end) {
        // r_beg is aligned to 128-row tiles below when parallelized, or 0 when single-threaded.
        const std::size_t tile_sf_words = static_cast<std::size_t>(nb64) * 128ull;
        pack_nvfp4_planar_slice(blks, r_beg, r_end - r_beg, nb64, row_qs_b,
                                qs_dst + static_cast<std::size_t>(r_beg) * row_qs_b,
                                sf_dst32 + static_cast<std::size_t>(r_beg >> 7u) * tile_sf_words);
    };

    if (tot_bytes >= (4ull * 1024ull * 1024ull) && N >= 256u) {
        const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        const uint32_t chunk = (((N + n_thr - 1u) / n_thr) + 127u) & ~127u;
        for (uint32_t t = 0u; t < n_thr; ++t) {
            const uint32_t rb = t * chunk;
            const uint32_t re = std::min<uint32_t>(N, rb + chunk);
            if (rb < re) workers.emplace_back(pack_rows, rb, re);
        }
        for (auto& w : workers) w.join();
    } else {
        pack_rows(0u, N);
    }

    auto buf_or = allocate(tot_bytes, MemDomain::DeviceLocal);
    if (!buf_or) return buf_or.status();
    Status st = copy_to_device(**buf_or, 0, staged.data(), tot_bytes);
    if (!st) return st;
    auto* cb = static_cast<CudaBuffer*>(buf_or->get());
    cb->set_nvfp4_meta(CudaBuffer::Nvfp4PlanarMeta{
        .active = true,
        .N = N,
        .N_pad = N_pad,
        .K = K,
        .sf_offset = qs_bytes,
        .scale2 = d0,
    });
    has_nvfp4_planar_weights_ = true;
    return buf_or;
}

bool CudaDevice::launch_cublas_gemm_ex(const void* b_ptr, cudaDataType_t b_type,
                                       const void* a_ptr, cudaDataType_t a_type,
                                       void* c_ptr, const GemmParams& p, cublasGemmAlgo_t algo) const {
    const float alpha_v = p.alpha;
    const float beta_v  = p.beta;
    const int ldc_val = static_cast<int>((p.ldc > 0u) ? p.ldc : p.N);
    void* c_dst = static_cast<float*>(c_ptr) + p.c_col_offset;
    return cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
        &alpha_v,
        b_ptr, b_type, static_cast<int>(p.K),
        a_ptr, a_type, static_cast<int>(p.K),
        &beta_v,
        c_dst, CUDA_R_32F, ldc_val,
        CUBLAS_COMPUTE_32F, algo) == CUBLAS_STATUS_SUCCESS;
}

bool CudaDevice::try_gemm_nvfp4_planar(const Buffer& a, const Buffer& b, Buffer& c,
                                       const GemmParams& p, Status& out_st) {
    // Native Compact Planar+Swizzled Blackwell NVFP4 path (36 B / 64 elems):
    //   - M >= 16: ZERO weight conversion! Passes qs & swizzled sf directly to cuBLASLt FP4 TC!
    //   - M = 1..15: Blackwell sm_120a cvt.rn.f16x2.e2m1x2 coalesced GEMV!
    if (p.b_dtype != DType::NVFP4 || !p.trans_b || (p.K & 63u) != 0u || (p.ldc != 0u && p.ldc != p.N) || p.c_col_offset != 0u) return false;
    const auto& cb = static_cast<const CudaBuffer&>(b);
    const auto& pm = cb.nvfp4_meta();
    if (!pm.active || pm.N != p.N || pm.K != p.K) return false;

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const uint32_t lv_req = resolve_qs_levels(p.M, p.qs_role, p.N, p.qs_act_levels);
    if (!nvfp4_lt_disabled() && has_fp4_mma_ && nvfp4_use_fused_sm120(p.M) && lv_req >= 2u) {
        const uint32_t lv = lv_req;
        if (ensure_nvfp4_lt_scratch((p.M + 15u) & ~15u, p.K, 0u, lv)) {
            const bool reuse_a = p.reuse_a_preq && nvfp4_a_match(a, p.M, p.K, false, lv) &&
                                 c.native_handle() != a.native_handle();
            if (!reuse_a) {
                launch_quant_a_nvfp4_multi_linear(
                    stream_->handle(),
                    static_cast<const float*>(a.native_handle()), nullptr,
                    static_cast<uint32_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint32_t*>(nvfp4_a_sf_->native_handle()),
                    p.M, p.K, lv, false, false);
                if (c.native_handle() != a.native_handle()) nvfp4_a_commit(a, p.M, p.K, false, lv);
                else nvfp4_a_invalidate();
            }
            if (launch_gemm_nvfp4_sm120_preq(
                    stream_->handle(),
                    static_cast<const uint32_t*>(nvfp4_a_->native_handle()),
                    static_cast<const uint32_t*>(nvfp4_a_sf_->native_handle()),
                    reinterpret_cast<const uint32_t*>(cb.native_handle()),
                    cb.nvfp4_sf_ptr(),
                    static_cast<float*>(c.native_handle()),
                    p.M, p.N, p.K, p.alpha * pm.scale2, p.beta, lv, num_sms_)) {
                out_st = check_launch();
                return true;
            }
        }
    }
    if (!nvfp4_lt_disabled() && cublaslt_ && has_fp4_tc_ &&
        nvfp4_lt_eligible(p.M, p.N, p.K)) {
        const uint32_t M_pad = (p.M + 15u) & ~15u;
        const uint32_t N_pad = pm.N_pad;
        const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                      (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
        const bool need_pad = !can_write_direct && (M_pad != p.M || N_pad != p.N);
        const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
        const uint64_t key = nvfp4_plan_key(M_pad, N_pad, p.K);
        const bool lt_ready = ensure_nvfp4_lt_scratch(M_pad, p.K, c_pad_b, lv_req) &&
                              (!capturing_graph_ || nvfp4_plan_cache_.find(key) != nvfp4_plan_cache_.end());
        if (lt_ready) {
            const uint32_t lv = lv_req;
            const bool reuse_a = nvfp4_a_match(a, p.M, p.K, true, lv) &&
                                 c.native_handle() != a.native_handle();
            if (!reuse_a) {
                launch_f32_to_nvfp4_act(stream_->handle(),
                    static_cast<const float*>(a.native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K, lv);
                if (c.native_handle() != a.native_handle()) nvfp4_a_commit(a, p.M, p.K, true, lv);
                else nvfp4_a_invalidate();
            }

            if (execute_nvfp4_plan(p.M, M_pad, p.N, N_pad, p.K, false,
                                   cb.native_handle(), cb.nvfp4_sf_raw(),
                                   nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                                   c.native_handle(), p.alpha * pm.scale2, p.beta,
                                   need_pad, kNvfp4LtWsBytes, lv)) {
                out_st = check_launch();
                return true;
            }
        }
    }
#endif
    const float alpha_s2 = p.alpha * pm.scale2;
    const auto* a_ptr = static_cast<const float*>(a.native_handle());
    auto* c_ptr = static_cast<float*>(c.native_handle());
    if (p.M == 1u) {
        if (p.N <= 512u) {
            si::gpu::si_launch_pdl(has_pdl_, dim3(p.N), dim3(128u), stream_->handle(),
                si::gpu::k_gemv_nvfp4_planar_m1_1r,
                a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
        } else {
            si::gpu::si_launch_pdl(has_pdl_, dim3((p.N + 7u) / 8u), dim3(128u), stream_->handle(),
                si::gpu::k_gemv_nvfp4_planar_m1_2r,
                a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
        }
        out_st = check_launch();
        return true;
    }
    if (p.M >= 2u && p.M <= 16u) {
        const uint32_t gx = (p.N + 7u) / 8u;
        auto launch_mb = [&]<uint32_t MB>() {
            si::gpu::k_gemv_nvfp4_planar_mb<MB><<<gx, 128u, 0, stream_->handle()>>>(
                a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
        };
        dispatch_const_range<2u, 16u>(p.M, launch_mb);
        out_st = check_launch();
        return true;
    }
    si::gpu::k_gemv_nvfp4_planar_multi_m<<<dim3((p.N + 3u) / 4u, p.M), 128u, 0, stream_->handle()>>>(
        a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.M, p.N, p.K, alpha_s2, p.beta);
    out_st = check_launch();
    return true;
}

bool CudaDevice::ensure_cublas_a_dt16(const Buffer& a, const Buffer& c, uint32_t M, uint32_t K,
                                      bool is_bf16, bool reuse_a_preq) {
    const std::size_t a_16_bytes = static_cast<std::size_t>(M) * K * sizeof(uint16_t);
    const void* prev_a = cublas_a_f16_ ? cublas_a_f16_->native_handle() : nullptr;
    if (!ensure_dev_buf_opt(cublas_a_f16_, a_16_bytes)) return false;
    if (cublas_a_f16_->native_handle() != prev_a) cublas_a_invalidate();
    const bool reuse_hit = reuse_a_preq &&
        (cublas_a_last_ptr_ == a.native_handle()) &&
        (cublas_a_last_m_ == M) && (cublas_a_last_k_ == K) &&
        (cublas_a_last_bf16_ == is_bf16) && (c.native_handle() != a.native_handle());
    if (!reuse_hit) {
        const std::size_t a_elems = static_cast<std::size_t>(M) * K;
        const uint32_t a_grd = static_cast<uint32_t>(((a_elems + 3u) / 4u + 255u) / 256u);
        if (is_bf16) {
            si::gpu::k_f32_to_bf16<<<a_grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<uint16_t*>(cublas_a_f16_->native_handle()), a_elems);
        } else {
            si::gpu::k_f32_to_f16<<<a_grd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<half*>(cublas_a_f16_->native_handle()), a_elems);
        }
        if (c.native_handle() != a.native_handle()) {
            cublas_a_last_ptr_ = a.native_handle();
            cublas_a_last_m_ = M;
            cublas_a_last_k_ = K;
            cublas_a_last_bf16_ = is_bf16;
        } else {
            cublas_a_invalidate();
        }
    }
    return true;
}

bool CudaDevice::try_gemm_cublas_dt16(const Buffer& a, const Buffer& b, Buffer& c,
                                      const GemmParams& p, Status& out_st) {
    // Direct zero-weight-copy cuBLAS BF16 (sm_80+) / F16 (sm_60 P100 & sm_70+ Volta..Blackwell).
    // Gate on M >= 32 or (M >= 16 && N >= 1024) so tiny BF16 projections stay on zero-overhead k_gemm_bf16.
    if (!cublas_ || !has_fast_fp16_ || !p.trans_b ||
        !(p.M >= 32u || (p.M >= 16u && p.N >= 1024u)) ||
        !(p.b_dtype == DType::BF16 || p.b_dtype == DType::F16)) {
        return false;
    }
    const bool is_bf16 = (p.b_dtype == DType::BF16);
    if (is_bf16 && !has_int8_mma_) return false;
    if (!ensure_cublas_a_dt16(a, c, p.M, p.K, is_bf16, p.reuse_a_preq)) return false;
    const cudaDataType_t dt16 = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    const cublasGemmAlgo_t algo = has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
    if (!launch_cublas_gemm_ex(b.native_handle(), dt16, cublas_a_f16_->native_handle(), dt16,
                               c.native_handle(), p, algo)) {
        return false;
    }
    out_st = check_launch();
    return true;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
bool CudaDevice::try_gemm_nvfp4_dequant(const Buffer& a, const Buffer& b, Buffer& c,
                                        const GemmParams& p, Status& out_st) {
    // Blackwell sm_120+ Native NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) cublasLtMatmul path.
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || !p.trans_b || capturing_graph_ ||
        (p.ldc != 0u && p.ldc != p.N) || p.c_col_offset != 0u ||
        !(is_native_nvfp4_weight_dtype(p.b_dtype) || nvfp4_allow_lossy_ggml_dequant()) ||
        !si::gpu::can_dequant_to_nvfp4(p.b_dtype) ||
        !(p.M >= 64u || (p.M >= 32u && (p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT))) ||
        p.N < 256u || (p.K & 63u) != 0u) {
        return false;
    }
    const uint32_t M_pad = (p.M + 15u) & ~15u;
    const uint32_t N_pad = (p.N + 15u) & ~15u;
    const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                  (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
    const bool need_pad = !can_write_direct && (M_pad != p.M || N_pad != p.N);
    constexpr std::size_t kWsBytes = kNvfp4LtWsBytes;
    const uint32_t lv = resolve_qs_levels(p.M, p.qs_role, p.N, p.qs_act_levels);
    if (!ensure_nvfp4_ab_scratch(M_pad, N_pad, p.K, need_pad, kWsBytes, lv) ||
        !si::gpu::launch_dequant_to_nvfp4(
            p.b_dtype, stream_->handle(),
            static_cast<const uint8_t*>(b.native_handle()),
            static_cast<uint8_t*>(nvfp4_b_->native_handle()),
            static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), p.N, N_pad, p.K, p.nvfp4_uniform_d > 0.0f)) {
        return false;
    }
    const bool reuse_a = p.reuse_a_preq && nvfp4_a_match(a, p.M, p.K, true, lv) &&
                         c.native_handle() != a.native_handle();
    if (!reuse_a) {
        launch_f32_to_nvfp4_act(stream_->handle(),
            static_cast<const float*>(a.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()),
            static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K, lv);
        if (c.native_handle() != a.native_handle()) nvfp4_a_commit(a, p.M, p.K, true, lv);
        else nvfp4_a_invalidate();
    }

    const float alpha_v = (p.b_dtype == DType::NVFP4 && p.nvfp4_uniform_d > 0.0f)
                              ? (p.alpha * p.nvfp4_uniform_d) : p.alpha;
    if (!execute_nvfp4_plan(p.M, M_pad, p.N, N_pad, p.K, false,
                            nvfp4_b_->native_handle(), nvfp4_b_sf_->native_handle(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            c.native_handle(), alpha_v, p.beta,
                            need_pad, kWsBytes, lv)) {
        return false;
    }
    out_st = check_launch();
    return true;
}
#endif

bool CudaDevice::try_gemm_nvfp4_qs_i8(const Buffer& a, const Buffer& b, Buffer& c,
                                      const GemmParams& p, Status& out_st) {
    if ((p.b_dtype != DType::NVFP4 && p.b_dtype != DType::NVFP4_SPLIT) ||
        !p.trans_b || (p.K & 63u) != 0u || p.M < 16u ||
        p.ldc != 0u || p.c_col_offset != 0u) {
        return false;
    }
    const bool allow_path = (!has_fp4_tc_ || nvfp4_lt_disabled() ||
                             qs_policy_.tier != QsTier::Off || p.qs_act_levels > 0u);
    if (!allow_path) return false;
    const uint32_t planes = qs_resolve_i8_planes(qs_policy_, p.M, p.qs_role, p.N, p.qs_act_levels);
    const std::size_t total_blk16 = static_cast<std::size_t>(p.M) * (p.K >> 4u);
    const std::size_t q_bytes = static_cast<std::size_t>(planes) * total_blk16 * sizeof(int4);
    const std::size_t d_bytes = static_cast<std::size_t>(planes) * total_blk16 * sizeof(float);
    if (!ensure_dev_buf_opt(qs_a_i8_q_, q_bytes, q_bytes) ||
        !ensure_dev_buf_opt(qs_a_i8_d_, d_bytes, d_bytes)) {
        return false;
    }
    const void* a_ptr = a.native_handle();
    const bool cache_hit = p.reuse_a_preq && qs_a_i8_src_ == a_ptr &&
                           qs_a_i8_m_ == p.M && qs_a_i8_k_ == p.K &&
                           qs_a_i8_planes_ == planes &&
                           c.native_handle() != a_ptr;
    auto* aq = static_cast<int4*>(qs_a_i8_q_->native_handle());
    auto* ad = static_cast<float*>(qs_a_i8_d_->native_handle());
    if (!cache_hit) {
        si::gpu::launch_quantize_qs_i8_blk16(
            stream_->handle(), static_cast<const float*>(a_ptr), aq, ad, p.M, p.K, planes);
        if (c.native_handle() != a_ptr) {
            qs_a_i8_src_ = a_ptr;
            qs_a_i8_m_ = p.M;
            qs_a_i8_k_ = p.K;
            qs_a_i8_planes_ = planes;
        } else {
            qs_a_i8_src_ = nullptr;
        }
    }
    const auto mma = has_tensor_cores_ ? si::gpu::GpuMmaKind::CudaWmma : si::gpu::GpuMmaKind::None;
    if (!si::gpu::launch_nvfp4_qs_i8_gemm(
            p.b_dtype, stream_->handle(), mma, aq, ad,
            static_cast<const uint8_t*>(b.native_handle()),
            static_cast<float*>(c.native_handle()),
            p.M, p.N, p.K, p.alpha, p.beta, planes)) {
        return false;
    }
    out_st = check_launch();
    return true;
}

bool CudaDevice::try_gemm_cublas_dequant(const Buffer& a, const Buffer& b, Buffer& c,
                                         const GemmParams& p, Status& out_st) {
    if (!cublas_ || !p.trans_b || capturing_graph_) return false;
    // Fast cuBLAS FP16 path for quantized/low-precision prefill GEMMs on sm_60 (P100) & sm_70+.
    // Skip misaligned-N (N%8!=0) Q8_0 shapes when sm_80+ INT8 MMA is available.
    const bool cublas_q8_misaligned_n = (p.b_dtype == DType::Q8_0 && has_int8_mma_ &&
                                         (p.N & 7u) != 0u && (p.K & 63u) == 0u);
    if (has_fast_fp16_ && (p.M >= 32u || (p.M >= 16u && p.N >= 1024u)) && !cublas_q8_misaligned_n) {
        const std::size_t b_f16_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(half);
        const bool direct_f16 = (p.b_dtype == DType::F16);
        if (direct_f16 || b_f16_bytes <= max_deq_scratch_bytes_) {
            bool b_ready = direct_f16;
            const void* b_f16_ptr = direct_f16 ? b.native_handle() : nullptr;
            if (!direct_f16 && ensure_dev_buf_opt(cublas_b_f16_, b_f16_bytes)) {
                auto* b_dst = static_cast<half*>(cublas_b_f16_->native_handle());
                b_ready = si::gpu::launch_dequant_to_f16(
                    p.b_dtype, stream_->handle(),
                    static_cast<const uint8_t*>(b.native_handle()), b_dst, p.N, p.K);
                b_f16_ptr = b_dst;
            }
            if (b_ready && b_f16_ptr && ensure_cublas_a_dt16(a, c, p.M, p.K, false, p.reuse_a_preq)) {
                const cublasGemmAlgo_t algo = has_cublas_fp16_tc_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
                if (launch_cublas_gemm_ex(b_f16_ptr, CUDA_R_16F, cublas_a_f16_->native_handle(), CUDA_R_16F,
                                          c.native_handle(), p, algo)) {
                    out_st = check_launch();
                    return true;
                }
            }
        }
    }
    // Pascal sm_61 (GTX 1050..1080 Ti / P40) fast FP32 cuBLAS prefill fallback (avoids 1/64-rate FP16):
    if (!has_fast_fp16_ && p.M >= 16u) {
        const std::size_t b_f32_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(float);
        if (b_f32_bytes <= max_deq_scratch_bytes_) {
            if (ensure_dev_buf_opt(cublas_b_f32_, b_f32_bytes) && si::gpu::launch_dequant_to_f32(
                    p.b_dtype, stream_->handle(),
                    static_cast<const uint8_t*>(b.native_handle()),
                    static_cast<float*>(cublas_b_f32_->native_handle()), p.N, p.K)) {
                if (launch_cublas_gemm_ex(cublas_b_f32_->native_handle(), CUDA_R_32F,
                                          a.native_handle(), CUDA_R_32F,
                                          c.native_handle(), p, CUBLAS_GEMM_DEFAULT)) {
                    out_st = check_launch();
                    return true;
                }
            }
        }
    }
    return false;
}

bool CudaDevice::try_gemm_w8a8(const Buffer& a, const Buffer& b, Buffer& c,
                               const GemmParams& p, Status& out_st) {
    if (p.b_dtype != DType::I8 || p.w8a8_act_mode == W8A8ActMode::None) return false;
    if (!p.b_row_scales || !p.trans_b) {
        out_st = Status::invalid_argument("cuda W8A8 op_gemm requires trans_b=true and b_row_scales");
        return true;
    }
    const std::size_t q_bytes = static_cast<std::size_t>(p.M) * p.K;
    const std::size_t s_bytes = static_cast<std::size_t>(p.M) * sizeof(float);
    if (!ensure_dev_buf_opt(w8a8_a_i8_, q_bytes, q_bytes) ||
        !ensure_dev_buf_opt(w8a8_a_sc_, s_bytes, std::max<std::size_t>(s_bytes, 1024u))) {
        out_st = Status::out_of_memory("cuda W8A8 activation scratch allocation failed");
        return true;
    }
    uint32_t sbits = 0u;
    std::memcpy(&sbits, &p.a_static_scale, sizeof(sbits));
    const void* a_ptr = a.native_handle();
    const bool cache_hit = p.reuse_a_preq && w8a8_a_src_ == a_ptr &&
                           w8a8_a_m_ == p.M && w8a8_a_k_ == p.K &&
                           w8a8_a_mode_ == p.w8a8_act_mode &&
                           w8a8_a_policy_ == p.a_scale_policy_id &&
                           w8a8_a_sbits_ == sbits;
    auto* aq_ptr = static_cast<int8_t*>(w8a8_a_i8_->native_handle());
    auto* as_ptr = static_cast<float*>(w8a8_a_sc_->native_handle());
    if (!cache_hit) {
        si::gpu::launch_w8a8_quantize_a(stream_->handle(), static_cast<const float*>(a_ptr),
                                        aq_ptr, as_ptr, p.M, p.K,
                                        p.w8a8_act_mode, p.a_static_scale);
        if (c.native_handle() != a_ptr) {
            w8a8_a_src_ = a_ptr;
            w8a8_a_m_ = p.M;
            w8a8_a_k_ = p.K;
            w8a8_a_mode_ = p.w8a8_act_mode;
            w8a8_a_policy_ = p.a_scale_policy_id;
            w8a8_a_sbits_ = sbits;
        }
    }
    if (!si::gpu::launch_w8a8_gemm(stream_->handle(), aq_ptr, as_ptr,
                                   static_cast<const int8_t*>(b.native_handle()),
                                   static_cast<const float*>(p.b_row_scales->native_handle()),
                                   static_cast<float*>(c.native_handle()),
                                   p.M, p.N, p.K, p.ldc, p.c_col_offset,
                                   p.alpha, p.beta, has_int8_mma_)) {
        out_st = Status::unimplemented("cuda W8A8 op_gemm unsupported K (>131072)");
        return true;
    }
    out_st = check_launch();
    return true;
}

Status CudaDevice::op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) {
    if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
    ScopedQ8Invalidate inv_c_guard{this, &c};
    cudaSetDevice(dev_id_);
    const int prof_tag = (p.N >= 100000u) ? 5
                       : (p.b_dtype == DType::F32) ? 3
                       : (p.b_dtype == DType::Q5_K) ? 2
                       : 1;
    struct FlushOnExit {
        CudaDevice* d;
        bool do_flush;
        ~FlushOnExit() { if (do_flush) d->prof_flush(); }
    } flush_guard{this, prof_ops_ && p.N >= 100000u && p.M == prof_m_ && !capturing_graph_};
    ScopedEv ev_guard(*this, prof_tag, p.M == prof_m_);
    if (p.b_dtype == DType::F32) {
        return launch_f32_gemm(a, b, c, p);
    }
    Status fast_st = Status::ok();
    if (try_gemm_w8a8(a, b, c, p, fast_st)) return fast_st;
    if (try_gemm_nvfp4_planar(a, b, c, p, fast_st)) return fast_st;
    // Native CUDA MXFP8 GEMM: Blackwell/SM80+ FP16 Tensor Core BM=64,BN=64 (M >= 16) + fast vectorized GEMV (M < 16)
    if (p.trans_b && p.b_dtype == DType::MXFP8 && (p.K & 31u) == 0u && p.ldc == 0u && p.c_col_offset == 0u) {
        return launch_mxfp8_gemm(a, b, c, p);
    }
    if (try_gemm_cublas_dt16(a, b, c, p, fast_st)) return fast_st;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (try_gemm_nvfp4_dequant(a, b, c, p, fast_st)) return fast_st;
#endif
    if (try_gemm_nvfp4_qs_i8(a, b, c, p, fast_st)) return fast_st;
    if (try_gemm_cublas_dequant(a, b, c, p, fast_st)) return fast_st;

    const auto mma = has_tensor_cores_ ? si::gpu::GpuMmaKind::CudaWmma : si::gpu::GpuMmaKind::None;
    const bool want_q8_int8_mma = (p.b_dtype == DType::Q8_0 && has_int8_mma_ && p.M >= 13u && (p.K & 63u) == 0u);
    const int rad_ty_c = si::gpu::dtype_to_rad_ggml(p.b_dtype);
    const bool is_q8_fmt_c = (rad_ty_c >= RAD_GG_Q4_0 && rad_ty_c <= RAD_GG_IQ4_XS) ||
                             (rad_ty_c >= RAD_GG_IQ2_XXS && rad_ty_c <= RAD_GG_IQ3_XXS);
    const bool gemm_uses_q8 = ((p.K & 31u) == 0u) && (
        (p.b_dtype == DType::MXFP4 && p.M == 1u) ||
        (is_q8_fmt_c && p.M < 16u &&
         !(p.b_dtype == DType::Q4_K && p.M == 1u && (p.K & 255u) == 0u) &&
         !(p.b_dtype == DType::Q4_K && p.M >= 8u && has_tensor_cores_ && (p.K & 255u) == 0u) &&
         !(p.b_dtype == DType::Q5_K && p.M >= 13u && has_tensor_cores_ && (p.K & 255u) == 0u) &&
         !(p.b_dtype == DType::Q8_0 && p.M >= 13u && (p.K & 63u) == 0u && !has_int8_mma_)));
    const uint32_t a_elems = p.M * p.K;
    const bool can_reuse_q8 = gemm_uses_q8 && q8_preq_match(a, a_elems);
    bool populated_preq = false;
    RadGgmlQ8_1* q8_ptr = nullptr;
    if (can_reuse_q8) {
        q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
    } else if (gemm_uses_q8 && p.M <= 12u && c.native_handle() != a.native_handle()) {
        q8_ptr = q8_preq_prepare(a_elems);
        if (q8_ptr) populated_preq = true;
    }
    if (!q8_ptr && (p.M < 16u || want_q8_int8_mma) && (p.K & 31u) == 0u) {
        const std::size_t q8_bytes = static_cast<std::size_t>(p.M) * (p.K >> 5) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = (p.M <= 12u)
            ? std::max<std::size_t>(q8_bytes, static_cast<std::size_t>(12u) * (p.K >> 5) * sizeof(RadGgmlQ8_1))
            : q8_bytes;
        if (ensure_dev_buf_opt(q8_act_, q8_bytes, q8_alloc)) {
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        }
    }
    if ((p.ldc != 0u && p.ldc != p.N) || p.c_col_offset != 0u) {
        return Status::unimplemented("cuda op_gemm strided output unsupported on ggml kernel path");
    }
    if (!si::gpu::launch_ggml_gemm(p.b_dtype, stream_->handle(), mma,
                                   static_cast<const float*>(a.native_handle()),
                                   static_cast<const uint8_t*>(b.native_handle()),
                                   static_cast<float*>(c.native_handle()),
                                   p.M, p.N, p.K, p.alpha, p.beta, q8_ptr, has_int8_mma_, can_reuse_q8, 0u, num_sms_, has_pdl_)) {
        return Status::unimplemented(std::string("cuda op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
    }
    if (populated_preq) q8_preq_commit(a, a_elems);
    return check_launch();
}

Status CudaDevice::op_gemm_multi(Stream&, const Buffer& a,
                     const GemmMultiOut* outs, uint32_t count,
                     uint32_t M, uint32_t K) {
    if (!outs || count < 2u || M == 0u || K == 0u || (K & 31u) != 0u) {
        return Status::unimplemented("cuda op_gemm_multi unsupported shape");
    }
    struct InvalidateMulti {
        CudaDevice* d;
        const GemmMultiOut* outs;
        uint32_t count;
        ~InvalidateMulti() {
            for (uint32_t i = 0u; i < count; ++i) {
                if (outs[i].c) d->q8_preq_invalidate(*outs[i].c);
            }
        }
    } inv_multi_guard{this, outs, count};
    // Stage 3.3: Native SmoothQuant W8A8 multi-output GEMM (fused QKV / Gate+Up with per-output b_row_scales & policy-safe A reuse).
    if (outs[0].b_dtype == DType::I8 && outs[0].w8a8_act_mode != W8A8ActMode::None) {
        bool all_w8 = true;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || !outs[i].b_row_scales ||
                outs[i].b_dtype != DType::I8 || outs[i].w8a8_act_mode == W8A8ActMode::None) {
                all_w8 = false; break;
            }
        }
        if (all_w8) {
            cudaSetDevice(dev_id_);
            for (uint32_t i = 0u; i < count; ++i) {
                GemmParams gp{};
                gp.M = M;
                gp.N = outs[i].N;
                gp.K = K;
                gp.trans_b = true;
                gp.alpha = outs[i].alpha;
                gp.beta = outs[i].beta;
                gp.dtype = DType::F32;
                gp.b_dtype = DType::I8;
                gp.reuse_a_preq = (i > 0u);
                gp.ldc = outs[i].c_row_stride;
                gp.c_col_offset = outs[i].c_col_offset;
                gp.b_row_scales = outs[i].b_row_scales;
                gp.a_static_scale = outs[i].a_static_scale;
                gp.w8a8_act_mode = outs[i].w8a8_act_mode;
                gp.a_scale_policy_id = outs[i].a_scale_policy_id;
                Status fast_st = Status::ok();
                if (!try_gemm_w8a8(a, *outs[i].b, *outs[i].c, gp, fast_st)) {
                    return Status::unimplemented("cuda W8A8 op_gemm_multi failed");
                }
                if (!fast_st) return fast_st;
            }
            return Status::ok();
        }
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // Prefill / batch (M >= kNvfp4LtMinM) planar NVFP4 multi-output GEMM: quantizes A ONCE -> cuBLASLt FP4 TC for all outputs!
    ScopedEv ev_multi_guard(*this, 1, M == prof_m_);
    if (!nvfp4_lt_disabled() && M >= kNvfp4LtMinM && cublaslt_ && has_fp4_tc_ &&
        outs[0].b_dtype == DType::NVFP4 && (K & 63u) == 0u &&
        (M >= 13u || K >= 2048u)) {
        bool all_ok = true;
        uint32_t max_n_pad = 0u;
        const uint32_t M_pad = (M + 15u) & ~15u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::NVFP4 ||
                !nvfp4_lt_eligible(M, outs[i].N, K) || outs[i].c_col_offset != 0u ||
                (outs[i].c_row_stride != 0u && outs[i].c_row_stride != outs[i].N)) {
                all_ok = false; break;
            }
            const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
            const auto& pm = cb.nvfp4_meta();
            if (!pm.active || pm.N != outs[i].N || pm.K != K) { all_ok = false; break; }
            if (capturing_graph_) {
                const uint64_t key = nvfp4_plan_key(M_pad, pm.N_pad, K);
                if (nvfp4_plan_cache_.find(key) == nvfp4_plan_cache_.end()) { all_ok = false; break; }
            }
            max_n_pad = std::max(max_n_pad, pm.N_pad);
        }
        if (all_ok) {
            cudaSetDevice(dev_id_);
            bool any_pad = false;
            for (uint32_t i = 0u; i < count; ++i) {
                const auto& pm = static_cast<const CudaBuffer&>(*outs[i].b).nvfp4_meta();
                const bool can_dir = (pm.N_pad == outs[i].N) && (outs[i].beta == 0.0f) &&
                                     (outs[i].c->size_bytes() >= static_cast<std::size_t>(M_pad) * outs[i].N * sizeof(float));
                if (!can_dir && (M_pad != M || pm.N_pad != outs[i].N)) any_pad = true;
            }
            const std::size_t c_pad_b = any_pad ? (static_cast<std::size_t>(M_pad) * max_n_pad * sizeof(float)) : 0u;
            if (has_fp4_mma_ && nvfp4_use_fused_sm120(M) && resolve_qs_levels(M, QsGemmRole::NormInput) >= 2u) {
                const uint32_t lv = resolve_qs_levels(M, QsGemmRole::NormInput);
                if (ensure_nvfp4_lt_scratch(M_pad, K, 0u)) {
                    launch_quant_a_nvfp4_multi_linear(
                        stream_->handle(),
                        static_cast<const float*>(a.native_handle()), nullptr,
                        static_cast<uint32_t*>(nvfp4_a_->native_handle()),
                        static_cast<uint32_t*>(nvfp4_a_sf_->native_handle()),
                        M, K, lv, false, false);
                    nvfp4_a_commit(a, M, K, false, lv);
                    bool all_fused_ok = true;
                    for (uint32_t i = 0u; i < count; ++i) {
                        const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
                        const auto& pm = cb.nvfp4_meta();
                        if (!launch_gemm_nvfp4_sm120_preq(
                                stream_->handle(),
                                static_cast<const uint32_t*>(nvfp4_a_->native_handle()),
                                static_cast<const uint32_t*>(nvfp4_a_sf_->native_handle()),
                                reinterpret_cast<const uint32_t*>(cb.native_handle()),
                                cb.nvfp4_sf_ptr(),
                                static_cast<float*>(outs[i].c->native_handle()),
                                M, outs[i].N, K, outs[i].alpha * pm.scale2, outs[i].beta, lv, num_sms_)) {
                            all_fused_ok = false; break;
                        }
                    }
                    if (all_fused_ok) return check_launch();
                }
            }
            if (ensure_nvfp4_lt_scratch(M_pad, K, c_pad_b)) {
                const uint32_t lv = resolve_qs_levels(M, QsGemmRole::NormInput);
                if (!nvfp4_a_match(a, M, K, true, lv)) {
                    launch_f32_to_nvfp4_act(stream_->handle(),
                        static_cast<const float*>(a.native_handle()),
                        static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                        static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K, lv);
                    nvfp4_a_commit(a, M, K, true, lv);
                }

                bool all_lt_ok = true;
                for (uint32_t i = 0u; i < count; ++i) {
                    const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
                    const auto& pm = cb.nvfp4_meta();
                    const uint32_t N_pad = pm.N_pad;
                    const bool can_dir = (N_pad == outs[i].N) && (outs[i].beta == 0.0f) &&
                                         (outs[i].c->size_bytes() >= static_cast<std::size_t>(M_pad) * outs[i].N * sizeof(float));
                    const bool need_pad = !can_dir && (M_pad != M || N_pad != outs[i].N);
                    if (!execute_nvfp4_plan(M, M_pad, outs[i].N, N_pad, K, false,
                                            cb.native_handle(), cb.nvfp4_sf_raw(),
                                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                                            outs[i].c->native_handle(), outs[i].alpha * pm.scale2, outs[i].beta,
                                            need_pad, kNvfp4LtWsBytes, lv)) {
                        all_lt_ok = false; break;
                    }
                }
                if (all_lt_ok) return check_launch();
            }
        }
    }
#endif
    if (M > 12u) {
        return Status::unimplemented("cuda op_gemm_multi unsupported M > 12");
    }
    if (outs[0].b_dtype == DType::NVFP4 && count <= si::gpu::Nvfp4MultiDesc::kMaxOut && (K & 63u) == 0u) {
        si::gpu::Nvfp4MultiDesc desc{};
        desc.count = count;
        desc.prefix[0] = 0u;
        bool all_ok = true;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::NVFP4 ||
                outs[i].N == 0u || (outs[i].N & 1u) != 0u) {
                all_ok = false; break;
            }
            const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
            const auto& pm = cb.nvfp4_meta();
            if (!pm.active || pm.N != outs[i].N || pm.K != K) { all_ok = false; break; }
            desc.Qs[i]        = cb.nvfp4_qs_ptr();
            desc.Sf[i]        = cb.nvfp4_sf_ptr();
            desc.C[i]         = static_cast<float*>(outs[i].c->native_handle());
            desc.prefix[i+1u] = desc.prefix[i] + outs[i].N;
            desc.c_col_off[i] = outs[i].c_col_offset;
            desc.c_stride[i]  = (outs[i].c_row_stride > 0u) ? outs[i].c_row_stride : outs[i].N;
            desc.alpha_s2[i]  = outs[i].alpha * pm.scale2;
            desc.beta[i]      = outs[i].beta;
        }
        if (all_ok) {
            cudaSetDevice(dev_id_);
            const uint32_t total_N = desc.prefix[count];
            const uint32_t gx = (total_N + 7u) / 8u;
            const auto* a_ptr = static_cast<const float*>(a.native_handle());
            auto launch_m = [&]<uint32_t MB>() {
                si::gpu::k_gemv_nvfp4_planar_multi_out<MB><<<gx, 128u, 0, stream_->handle()>>>(a_ptr, desc, K);
            };
            dispatch_const_range<1u, 12u>(M, launch_m);
            return check_launch();
        }
        return Status::unimplemented("cuda op_gemm_multi NVFP4 requires planar weights with even N");
    }
    if (count > si::gpu::Q8MultiDesc::kMaxOut) {
        return Status::unimplemented("cuda op_gemm_multi unsupported count");
    }
    si::gpu::Q8MultiDesc desc{};
    desc.count = count;
    desc.prefix[0] = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::Q8_0 || outs[i].N == 0u) {
            return Status::unimplemented("cuda op_gemm_multi requires non-empty Q8_0 outputs");
        }
        desc.B[i]         = static_cast<const uint8_t*>(outs[i].b->native_handle());
        desc.C[i]         = static_cast<float*>(outs[i].c->native_handle());
        desc.prefix[i+1u] = desc.prefix[i] + outs[i].N;
        desc.c_col_off[i] = outs[i].c_col_offset;
        desc.c_stride[i]  = (outs[i].c_row_stride > 0u) ? outs[i].c_row_stride : outs[i].N;
        desc.alpha[i]     = outs[i].alpha;
        desc.beta[i]      = outs[i].beta;
    }
    cudaSetDevice(dev_id_);
    const uint32_t a_elems = M * K;
    const bool reuse_q8 = q8_preq_match(a, a_elems);
    bool populated_preq = false;
    RadGgmlQ8_1* q8_ptr = nullptr;
    if (reuse_q8) {
        q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
    } else {
        q8_ptr = q8_preq_prepare(a_elems);
        if (q8_ptr) {
            populated_preq = true;
        } else {
            const std::size_t q8_bytes = static_cast<std::size_t>(M) * (K >> 5) * sizeof(RadGgmlQ8_1);
            const std::size_t q8_alloc = std::max<std::size_t>(
                q8_bytes, static_cast<std::size_t>(12u) * (K >> 5) * sizeof(RadGgmlQ8_1));
            if (Status st = ensure_dev_buf(q8_act_, q8_bytes, q8_alloc); !st) return st;
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        }
    }
    if (!si::gpu::launch_ggml_q8_0_multi(stream_->handle(),
                                         static_cast<const float*>(a.native_handle()),
                                         desc, M, K, q8_ptr, reuse_q8)) {
        return Status::unimplemented("cuda op_gemm_multi launch failed");
    }
    if (populated_preq) q8_preq_commit(a, a_elems);
    return check_launch();
}

Status CudaDevice::op_silu_mul_gemm(Stream&, const Buffer& gate, const Buffer& up,
                        const Buffer& w_down, Buffer& out,
                        uint32_t M, uint32_t N, uint32_t K,
                        DType down_dt, float alpha, bool gelu) {
    q8_preq_invalidate(out);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || (K & 63u) != 0u || M == 0u || N == 0u) {
        return Status::unimplemented("cuda op_silu_mul_gemm unsupported");
    }
    const auto& cb = static_cast<const CudaBuffer&>(w_down);
    const auto& pm = cb.nvfp4_meta();
    const bool is_planar = (down_dt == DType::NVFP4 && pm.active && pm.N == N && pm.K == K &&
                            nvfp4_lt_eligible(M, N, K));
    const bool is_dequant = !is_planar && !capturing_graph_ &&
                            (is_native_nvfp4_weight_dtype(down_dt) || nvfp4_allow_lossy_ggml_dequant()) &&
                            si::gpu::can_dequant_to_nvfp4(down_dt) &&
                            (M >= 64u || (M >= 32u && (down_dt == DType::NVFP4 || down_dt == DType::NVFP4_SPLIT))) &&
                            N >= 256u;
    if (!is_planar && !is_dequant) {
        return Status::unimplemented("cuda op_silu_mul_gemm unsupported shape/dtype");
    }
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 1, M == prof_m_);
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t N_pad = is_planar ? pm.N_pad : ((N + 15u) & ~15u);
    const bool can_write_direct = (N_pad == N) &&
                                  (out.size_bytes() >= static_cast<std::size_t>(M_pad) * N * sizeof(float));
    const bool need_pad = !can_write_direct && (M_pad != M || N_pad != N);
    const void* b_mat = nullptr;
    const void* b_sf  = nullptr;
    std::size_t ws_bytes = kNvfp4LtWsBytes;
    float eff_alpha = alpha;
    if (is_planar) {
        const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
        if (!ensure_nvfp4_lt_scratch(M_pad, K, c_pad_b)) {
            return Status::unimplemented("cuda op_silu_mul_gemm scratch unavailable");
        }
        b_mat = cb.native_handle();
        b_sf  = cb.nvfp4_sf_raw();
        eff_alpha = alpha * pm.scale2;
    } else {
        if (!ensure_nvfp4_ab_scratch(M_pad, N_pad, K, need_pad, ws_bytes) ||
            !si::gpu::launch_dequant_to_nvfp4(
                down_dt, stream_->handle(),
                static_cast<const uint8_t*>(w_down.native_handle()),
                static_cast<uint8_t*>(nvfp4_b_->native_handle()),
                static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), N, N_pad, K, false)) {
            return Status::unimplemented("cuda op_silu_mul_gemm dequant scratch unavailable");
        }
        b_mat = nvfp4_b_->native_handle();
        b_sf  = nvfp4_b_sf_->native_handle();
    }
    if (is_planar && has_fp4_mma_ && nvfp4_use_fused_sm120(M) && resolve_qs_levels(M, QsGemmRole::FfnDown, N) >= 2u) {
        const uint32_t lv = resolve_qs_levels(M, QsGemmRole::FfnDown, N);
        nvfp4_a_invalidate();
        if (ensure_nvfp4_lt_scratch(M_pad, K, 0u)) {
            launch_quant_a_nvfp4_multi_linear(
                stream_->handle(),
                static_cast<const float*>(gate.native_handle()),
                static_cast<const float*>(up.native_handle()),
                static_cast<uint32_t*>(nvfp4_a_->native_handle()),
                static_cast<uint32_t*>(nvfp4_a_sf_->native_handle()),
                M, K, lv, true, gelu);
            if (launch_gemm_nvfp4_sm120_preq(
                    stream_->handle(),
                    static_cast<const uint32_t*>(nvfp4_a_->native_handle()),
                    static_cast<const uint32_t*>(nvfp4_a_sf_->native_handle()),
                    reinterpret_cast<const uint32_t*>(b_mat),
                    static_cast<const uint32_t*>(b_sf),
                    static_cast<float*>(out.native_handle()),
                    M, N, K, eff_alpha, 0.0f, lv, num_sms_)) {
                return check_launch();
            }
        }
    }
    const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
    dim3 qgrd((k_sf_pad + 255u) / 256u, M);
    nvfp4_a_invalidate();
    const uint32_t act_lv = resolve_qs_levels(M, QsGemmRole::FfnDown, N);
    if (act_lv == 3u) {
        k_silu_mul_to_nvfp4_multi_swizzled_2d<3u><<<qgrd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()), static_cast<const float*>(up.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()),
            M, M_pad, K, gelu ? 1u : 0u);
    } else if (act_lv == 2u) {
        k_silu_mul_to_nvfp4_multi_swizzled_2d<2u><<<qgrd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()), static_cast<const float*>(up.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()),
            M, M_pad, K, gelu ? 1u : 0u);
    } else {
        k_silu_mul_to_nvfp4_multi_swizzled_2d<1u><<<qgrd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()), static_cast<const float*>(up.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()),
            M, M_pad, K, gelu ? 1u : 0u);
    }
    if (!execute_nvfp4_plan(M, M_pad, N, N_pad, K, false,
                            b_mat, b_sf,
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            out.native_handle(), eff_alpha, 0.0f,
                            need_pad, ws_bytes, act_lv)) {
        return Status::device_error("cuda op_silu_mul_gemm cublasLtMatmul failed");
    }
    return check_launch();
#else
    (void)gate; (void)up; (void)w_down; (void)out;
    (void)M; (void)N; (void)K; (void)down_dt; (void)alpha; (void)gelu;
    return Status::unimplemented("cuda op_silu_mul_gemm requires CUDA 12.8+");
#endif
}

Status CudaDevice::op_fused_gate_up_silu(Stream&, const Buffer& x,
                             const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                             uint32_t M, uint32_t FF, uint32_t H,
                             DType gate_dt, DType up_dt, bool gelu) {
    if (M == 0u || FF == 0u || H == 0u || gate_dt != up_dt) {
        return Status::unimplemented("cuda op_fused_gate_up_silu unsupported shape/dtype");
    }
    if (gate_dt == DType::Q8_0 && M == 1u && (H & 31u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        const bool hit_x = q8_preq_match(x, H);
        RadGgmlQ8_1* q8_ptr = nullptr;
        if (hit_x) {
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
        } else {
            const uint32_t total_slabs = H >> 5u;
            const std::size_t q8_b = static_cast<std::size_t>(total_slabs) * sizeof(RadGgmlQ8_1);
            if (Status st = ensure_dev_buf(q8_act_, q8_b,
                    static_cast<std::size_t>(12u) * total_slabs * sizeof(RadGgmlQ8_1),
                    "cuda op_fused_gate_up_silu q8_act_ missing in graph"); !st) return st;
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), q8_ptr, total_slabs);
        }
        const std::size_t rb = dtype_nbytes(DType::Q8_0, H);
        if ((FF & 31u) == 0u && FF > 1152u) {
            const std::size_t out_q8_b = static_cast<std::size_t>(FF >> 5u) * sizeof(RadGgmlQ8_1);
            // Double-buffer output Q8_1 so out_q8 never aliases q8_ptr when hit_x is true!
            BufferPtr& dst_slot = hit_x ? q8_act_ : q8_preq_buf_;
            RadGgmlQ8_1* out_q8 = ensure_dev_buf_opt(dst_slot, out_q8_b,
                    static_cast<std::size_t>(12u) * 1024u * sizeof(RadGgmlQ8_1))
                ? static_cast<RadGgmlQ8_1*>(dst_slot->native_handle()) : nullptr;
            if (FF <= 6144u) {
                si::gpu::k_fused_gate_up_silu_q8_0_m1_q8out<true><<<FF >> 5u, 512u, 0, stream_->handle()>>>(
                    q8_ptr,
                    static_cast<const uint8_t*>(w_gate.native_handle()),
                    static_cast<const uint8_t*>(w_up.native_handle()),
                    static_cast<float*>(act.native_handle()),
                    out_q8, FF, H, rb, gelu ? 1u : 0u);
            } else {
                si::gpu::k_fused_gate_up_silu_q8_0_m1_q8out<false><<<FF >> 5u, 512u, 0, stream_->handle()>>>(
                    q8_ptr,
                    static_cast<const uint8_t*>(w_gate.native_handle()),
                    static_cast<const uint8_t*>(w_up.native_handle()),
                    static_cast<float*>(act.native_handle()),
                    out_q8, FF, H, rb, gelu ? 1u : 0u);
            }
            if (out_q8) {
                if (hit_x) std::swap(q8_preq_buf_, q8_act_);
                q8_preq_commit(act, FF);
            } else {
                q8_preq_invalidate(act);
            }
        } else {
            si::gpu::k_fused_gate_up_silu_q8_0_m1<<<(FF + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                q8_ptr,
                static_cast<const uint8_t*>(w_gate.native_handle()),
                static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(act.native_handle()),
                FF, H, rb, gelu ? 1u : 0u);
            q8_preq_invalidate(act);
        }
        return check_launch();
    }
    if (gate_dt == DType::Q4_K && M == 1u && (H & 255u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        si::gpu::k_fused_gate_up_silu_q4_k_m1<<<(FF + 3u) / 4u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(w_gate.native_handle()),
            static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(act.native_handle()),
            FF, H, gelu ? 1u : 0u);
        q8_preq_invalidate(act);
        return check_launch();
    }
    if (gate_dt != DType::NVFP4 || M > 8u || (H & 63u) != 0u) {
        return Status::unimplemented("cuda op_fused_gate_up_silu unsupported shape/dtype");
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // On Blackwell FP4 TC, M >= kNvfp4LtMinM is 2-4.6x faster via op_gemm_multi + op_silu_mul_gemm than SIMT GEMV.
    if (!nvfp4_lt_disabled() && cublaslt_ && has_fp4_tc_ && nvfp4_lt_eligible(M, FF, H)) {
        return Status::unimplemented("cuda op_fused_gate_up_silu deferring M>=3 planar NVFP4 to cuBLASLt FP4 TC");
    }
#endif
    q8_preq_invalidate(act);
    cudaSetDevice(dev_id_);
    ScopedEv ev_guard(*this, 1, M == prof_m_);
    const auto& cbg = static_cast<const CudaBuffer&>(w_gate);
    const auto& cbu = static_cast<const CudaBuffer&>(w_up);
    const auto& pmg = cbg.nvfp4_meta();
    const auto& pmu = cbu.nvfp4_meta();
    if (pmg.active && pmu.active && pmg.N == FF && pmg.K == H && pmu.N == FF && pmu.K == H) {
        const uint32_t gx = (FF + 3u) / 4u;
        const auto* x_ptr = static_cast<const float*>(x.native_handle());
        auto* act_ptr = static_cast<float*>(act.native_handle());
        const uint32_t gf = gelu ? 1u : 0u;
        auto launch_gu = [&]<uint32_t MB>() {
            si::gpu::k_fused_gate_up_silu_nvfp4_planar<MB><<<gx, 128u, 0, stream_->handle()>>>(
                x_ptr, cbg.nvfp4_qs_ptr(), cbg.nvfp4_sf_ptr(), pmg.scale2,
                cbu.nvfp4_qs_ptr(), cbu.nvfp4_sf_ptr(), pmu.scale2,
                act_ptr, FF, H, gf);
        };
        dispatch_const_range<1u, 8u>(M, launch_gu);
        return check_launch();
    }
    if (M == 1u && !pmg.active && !pmu.active) {
        si::gpu::k_fused_gate_up_silu_nvfp4_m1<<<(FF + 3u) / 4u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(w_gate.native_handle()),
            static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(act.native_handle()),
            FF, H, gelu ? 1u : 0u);
        return check_launch();
    }
    return Status::unimplemented("cuda op_fused_gate_up_silu unsupported layout");
}

Status CudaDevice::op_fused_qkv(Stream& s, const Buffer& x,
                    const Buffer& wq, const Buffer& wk, const Buffer& wv,
                    Buffer& q, Buffer& k, Buffer& v,
                    uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                    DType q_dt, DType k_dt, DType v_dt) {
    ScopedQ8Invalidate inv_qkv_guard{this, &q, &k, &v};
    if (M == 0u || (Q_dim & 1u) != 0u || (KV_dim & 1u) != 0u) {
        return Status::unimplemented("cuda op_fused_qkv unsupported shape");
    }
    if (M == 1u && q_dt == DType::Q4_K && k_dt == DType::Q4_K &&
        (v_dt == DType::Q4_K || v_dt == DType::Q6_K) && (H & 255u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        si::gpu::k_fused_qkv_q4_k_m1<<<(Q_dim + 2u * KV_dim + 7u) / 8u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(wq.native_handle()),
            static_cast<const uint8_t*>(wk.native_handle()),
            static_cast<const uint8_t*>(wv.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            static_cast<float*>(v.native_handle()),
            Q_dim, KV_dim, H, (v_dt == DType::Q6_K) ? 1u : 0u);
        return check_launch();
    }
    if (M == 1u && q_dt == DType::Q8_0 && k_dt == DType::Q8_0 && v_dt == DType::Q8_0 && (H & 31u) == 0u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        RadGgmlQ8_1* q8_ptr = nullptr;
        if (q8_preq_match(x, H)) {
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_preq_buf_->native_handle());
        } else {
            const uint32_t total_slabs = H >> 5u;
            const std::size_t q8_b = static_cast<std::size_t>(total_slabs) * sizeof(RadGgmlQ8_1);
            if (Status st = ensure_dev_buf(q8_act_, q8_b,
                    static_cast<std::size_t>(12u) * total_slabs * sizeof(RadGgmlQ8_1),
                    "cuda op_fused_qkv q8_act_ missing in graph"); !st) return st;
            q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), q8_ptr, total_slabs);
        }
        const std::size_t rb = dtype_nbytes(DType::Q8_0, H);
        si::gpu::k_fused_qkv_q8_0_m1<<<(Q_dim + 2u * KV_dim + 7u) / 8u, 128u, 0, stream_->handle()>>>(
            q8_ptr,
            static_cast<const uint8_t*>(wq.native_handle()),
            static_cast<const uint8_t*>(wk.native_handle()),
            static_cast<const uint8_t*>(wv.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            static_cast<float*>(v.native_handle()),
            Q_dim, KV_dim, H, rb);
        return check_launch();
    }
    if (q_dt != DType::NVFP4 || k_dt != DType::NVFP4 || v_dt != DType::NVFP4 || (H & 63u) != 0u) {
        return Status::unimplemented("cuda op_fused_qkv unsupported shape/dtype");
    }
    const auto& cbq = static_cast<const CudaBuffer&>(wq);
    if (cbq.nvfp4_meta().active) {
        const GemmMultiOut outs[3] = {
            {&wq, &q, Q_dim, 0u, Q_dim, q_dt, 1.0f, 0.0f},
            {&wk, &k, KV_dim, 0u, KV_dim, k_dt, 1.0f, 0.0f},
            {&wv, &v, KV_dim, 0u, KV_dim, v_dt, 1.0f, 0.0f},
        };
        return op_gemm_multi(s, x, outs, 3u, M, H);
    }
    if (M > 12u) {
        return Status::unimplemented("cuda op_fused_qkv unsupported M > 12");
    }
    if (M == 1u) {
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, true);
        si::gpu::k_fused_qkv_nvfp4_m1<<<(Q_dim + 2u * KV_dim + 7u) / 8u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint8_t*>(wq.native_handle()),
            static_cast<const uint8_t*>(wk.native_handle()),
            static_cast<const uint8_t*>(wv.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            static_cast<float*>(v.native_handle()),
            Q_dim, KV_dim, H);
        return check_launch();
    }
    return Status::unimplemented("cuda op_fused_qkv unsupported layout");
}

Status CudaDevice::op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                    Buffer& out, const EmbeddingParams& p) {
    q8_preq_invalidate(out);
    if (p.tokens == 0 || p.hidden_dim == 0) return Status::ok();
    cudaSetDevice(dev_id_);
    if (!si::gpu::launch_ggml_embedding(p.weight_dtype, stream_->handle(),
                                        static_cast<const uint8_t*>(table.native_handle()),
                                        static_cast<const int32_t*>(token_ids.native_handle()),
                                        static_cast<float*>(out.native_handle()),
                                        p.tokens, p.hidden_dim, p.vocab_size, p.scale)) {
        return Status::unimplemented(std::string("cuda op_embedding unsupported dtype: ") + dtype_name(p.weight_dtype));
    }
    return check_launch();
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080

bool CudaDevice::try_nvfp4_gemm_raw(const void* a_ptr, bool a_is_f16,
                        const void* b_ptr, DType b_dtype,
                        void* c_ptr, bool c_is_f16,
                        uint32_t M, uint32_t N, uint32_t K,
                        float alpha_v, float beta_v,
                        bool a_already_nvfp4,
                        uint32_t c_row_stride) {
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || capturing_graph_ ||
        !(is_native_nvfp4_weight_dtype(b_dtype) || nvfp4_allow_lossy_ggml_dequant()) ||
        M < 64u || N < 256u || (K & 63u) != 0u) {
        return false;
    }
    const uint32_t M_pad = (M + 15u) & ~15u;
    const uint32_t N_pad = (N + 15u) & ~15u;
    const bool direct_c = (beta_v == 0.0f) &&
                          ((c_is_f16 && N_pad == N) || (!c_is_f16 && c_row_stride == N_pad));
    const bool need_pad = !direct_c && (M_pad != M || N_pad != N);
    if (c_is_f16 && need_pad) return false;
    constexpr std::size_t kWsBytes = kNvfp4LtWsBytes;
    const void* pre_a  = nvfp4_a_    ? nvfp4_a_->native_handle()    : nullptr;
    const void* pre_sf = nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr;
    if (!ensure_nvfp4_ab_scratch(M_pad, N_pad, K, need_pad, kWsBytes, 1u)) {
        return false;
    }
    if (a_already_nvfp4 &&
        ((nvfp4_a_    ? nvfp4_a_->native_handle()    : nullptr) != pre_a ||
         (nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr) != pre_sf)) {
        a_already_nvfp4 = false;
    }
    if (!si::gpu::launch_dequant_to_nvfp4(
            b_dtype, stream_->handle(),
            static_cast<const uint8_t*>(b_ptr),
            static_cast<uint8_t*>(nvfp4_b_->native_handle()),
            static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), N, N_pad, K)) {
        return false;
    }
    if (!a_already_nvfp4) {
        nvfp4_a_invalidate();
        if (a_is_f16) {
            const std::size_t a_blks = si::gpu::nvfp4_sf_bytes(M_pad, K);
            si::gpu::k_f16_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                static_cast<const __half*>(a_ptr),
                static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
        } else {
            const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
            dim3 qgrd((k_sf_pad + 255u) / 256u, M);
            si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(a_ptr),
                static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
        }
    }
    return execute_nvfp4_plan(M, M_pad, N, N_pad, K, c_is_f16,
                              nvfp4_b_->native_handle(), nvfp4_b_sf_->native_handle(),
                              nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                              c_ptr, alpha_v, beta_v, need_pad, kWsBytes, 1u, false);
}
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
bool CudaDevice::ensure_nvfp4_lt_scratch(uint32_t M_pad, uint32_t K, std::size_t c_pad_b, uint32_t min_levels) {
    const uint32_t max_lv = resolve_qs_max_levels(min_levels);
    const std::size_t a_fp4_b = ((static_cast<std::size_t>(M_pad) * K) >> 1u) * max_lv;
    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K) * max_lv;
    const void* prev_a = nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr;
    const void* prev_sf = nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr;
    const bool a_ok  = ensure_dev_buf_opt(nvfp4_a_, a_fp4_b, (16u * 33280u) >> 1u, true);
    const bool sf_ok = ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u), true);
    if ((nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr) != prev_a ||
        (nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr) != prev_sf) {
        nvfp4_a_invalidate();
    }
    if (!a_ok || !sf_ok) return false;
    if (!ensure_dev_buf_opt(cublaslt_ws_, kNvfp4LtWsBytes)) return false;
    if (c_pad_b > 0u && !ensure_dev_buf_opt(nvfp4_c_pad_, c_pad_b, 0u, true)) return false;
    return true;
}

bool CudaDevice::ensure_nvfp4_ab_scratch(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                         bool need_pad, std::size_t ws_bytes,
                                         uint32_t act_levels) {
    const uint32_t lv = (act_levels > 0u) ? act_levels : resolve_qs_max_levels();
    const std::size_t a_fp4_b = ((static_cast<std::size_t>(M_pad) * K) >> 1u) * lv;
    const std::size_t b_fp4_b = (static_cast<std::size_t>(N_pad) * K) >> 1u;
    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K) * lv;
    const std::size_t b_sf_b  = si::gpu::nvfp4_sf_bytes(N_pad, K);
    const void* prev_a = nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr;
    const void* prev_sf = nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr;
    const bool a_ok  = ensure_dev_buf_opt(nvfp4_a_, a_fp4_b);
    const bool sf_ok = ensure_dev_buf_opt(nvfp4_a_sf_, a_sf_b);
    if ((nvfp4_a_ ? nvfp4_a_->native_handle() : nullptr) != prev_a ||
        (nvfp4_a_sf_ ? nvfp4_a_sf_->native_handle() : nullptr) != prev_sf) {
        nvfp4_a_invalidate();
    }
    if (!a_ok || !sf_ok) return false;
    if (!ensure_dev_buf_opt(nvfp4_b_, b_fp4_b) || !ensure_dev_buf_opt(nvfp4_b_sf_, b_sf_b)) return false;
    if (!ensure_dev_buf_opt(cublaslt_ws_, ws_bytes)) return false;
    if (need_pad && !ensure_dev_buf_opt(nvfp4_c_pad_, static_cast<std::size_t>(M_pad) * N_pad * sizeof(float))) {
        return false;
    }
    return true;
}

CudaDevice::Nvfp4Plan* CudaDevice::get_or_create_nvfp4_plan(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                    bool c_is_f16,
                                    const void* a_mat, const void* a_sc_ptr,
                                    const void* b_mat, const void* b_sc_ptr,
                                    void* c_mat, std::size_t ws_bytes,
                                    bool can_autotune, uint32_t act_levels) {
    const uint64_t key = nvfp4_plan_key(M_pad, N_pad, K, c_is_f16);
    if (auto it = nvfp4_plan_cache_.find(key); it != nvfp4_plan_cache_.end()) {
        return &it->second;
    }
    if (capturing_graph_) return nullptr;
    Nvfp4Plan plan{};
    if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        const cublasOperation_t opA = CUBLAS_OP_T;
        const cublasOperation_t opB = CUBLAS_OP_N;
        const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
        plan.a_sf_ptr = a_sc_ptr;
        plan.b_sf_ptr = b_sc_ptr;
        const cudaDataType_t c_type = c_is_f16 ? CUDA_R_16F : CUDA_R_32F;
        if (cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_4F_E2M1, K, N_pad, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_4F_E2M1, K, M_pad, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.layC, c_type, N_pad, M_pad, N_pad) == CUBLAS_STATUS_SUCCESS) {
            const uint64_t akey = nvfp4_plan_key(nvfp4_m_bucket(M_pad), N_pad, K, c_is_f16);
            if (auto ait = nvfp4_algo_cache_.find(akey); ait != nvfp4_algo_cache_.end()) {
                plan.algo = ait->second;
                plan.valid = true;
            } else {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    (void)cublasLtMatmulPreferenceSetAttribute(
                        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                    static const bool enable_tune = []() -> bool {
                        const char* v = std::getenv("SI_ENABLE_NVFP4_AUTOTUNE");
                        if (!v || !v[0]) return true; // Default ON: 1-time-per-shape heuristic pin (up to +11.5% on Blackwell!)
                        return v[0] != '0';
                    }();
                    static const bool log_tune = env_flag_enabled("SI_PROFILE_NVFP4_TUNE");
                    const bool should_tune = enable_tune && can_autotune &&
                                             (M_pad >= 128u && N_pad >= 256u);
                    constexpr int kMaxHeur = 6;
                    const int req_heur = should_tune ? kMaxHeur : 1;
                    cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
                    int found = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, plan.desc, plan.layA, plan.layB,
                                                       plan.layC, plan.layC, pref, req_heur,
                                                       heurs, &found) == CUBLAS_STATUS_SUCCESS &&
                        found > 0) {
                        int best_idx = 0;
                        if (should_tune && found > 1 &&
                            a_mat && b_mat && c_mat && cublaslt_ws_) {
                            // Single-plane async-event batch autotune: 1 warmup + 1 plane/algo + 1 single GPU sync!
                            // Preserves optimal Blackwell algo selection while cutting Chunk-0 cold-start ~6x.
                            (void)act_levels;
                            cudaEvent_t evs[kMaxHeur + 1]{};
                            bool ev_ok = true;
                            for (int ei = 0; ei <= found; ++ei) {
                                if (cudaEventCreate(&evs[ei]) != cudaSuccess) { ev_ok = false; break; }
                            }
                            if (ev_ok) {
                                const float alpha_t = 1.0f, beta0_t = 0.0f;
                                (void)cublasLtMatmul(cublaslt_, plan.desc, &alpha_t,
                                                     a_mat, plan.layA, b_mat, plan.layB,
                                                     &beta0_t, c_mat, plan.layC, c_mat, plan.layC,
                                                     &heurs[0].algo, cublaslt_ws_->native_handle(),
                                                     ws_bytes, stream_->handle());
                                int cand_idx[kMaxHeur]{};
                                int n_cand = 0;
                                cudaEventRecord(evs[0], stream_->handle());
                                for (int hi = 0; hi < found; ++hi) {
                                    if (heurs[hi].workspaceSize > ws_bytes) continue;
                                    const cublasStatus_t tst = cublasLtMatmul(
                                        cublaslt_, plan.desc, &alpha_t,
                                        a_mat, plan.layA, b_mat, plan.layB,
                                        &beta0_t, c_mat, plan.layC, c_mat, plan.layC,
                                        &heurs[hi].algo, cublaslt_ws_->native_handle(),
                                        ws_bytes, stream_->handle());
                                    if (tst != CUBLAS_STATUS_SUCCESS) continue;
                                    cand_idx[n_cand++] = hi;
                                    cudaEventRecord(evs[n_cand], stream_->handle());
                                }
                                if (n_cand > 0 && cudaEventSynchronize(evs[n_cand]) == cudaSuccess) {
                                    float best_ms = 1e30f;
                                    float h0_ms = -1.0f;
                                    for (int ci = 0; ci < n_cand; ++ci) {
                                        float ms = 0.0f;
                                        if (cudaEventElapsedTime(&ms, evs[ci], evs[ci + 1]) == cudaSuccess && ms > 0.0f) {
                                            if (cand_idx[ci] == 0) h0_ms = ms;
                                            if (ms < best_ms) {
                                                best_ms = ms;
                                                best_idx = cand_idx[ci];
                                            }
                                        }
                                    }
                                    if (log_tune) {
                                        std::fprintf(stderr,
                                            "[nvfp4-tune] M=%u N=%u K=%u f16c=%d found=%d best=%d h0=%.4fms best=%.4fms\n",
                                            M_pad, N_pad, K, c_is_f16 ? 1 : 0, found, best_idx, h0_ms, best_ms);
                                    }
                                }
                            }
                            for (int ei = 0; ei <= found; ++ei) {
                                if (evs[ei]) cudaEventDestroy(evs[ei]);
                            }
                        }
                        plan.algo = heurs[best_idx].algo;
                        plan.valid = true;
                        nvfp4_algo_cache_.emplace(akey, plan.algo);
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
            }
        }
    }
    if (plan.valid) {
        return &nvfp4_plan_cache_.emplace(key, plan).first->second;
    }
    if (plan.layC) cublasLtMatrixLayoutDestroy(plan.layC);
    if (plan.layB) cublasLtMatrixLayoutDestroy(plan.layB);
    if (plan.layA) cublasLtMatrixLayoutDestroy(plan.layA);
    if (plan.desc) cublasLtMatmulDescDestroy(plan.desc);
    return nullptr;
}


bool CudaDevice::execute_nvfp4_plan(uint32_t M, uint32_t M_pad, uint32_t N, uint32_t N_pad, uint32_t K,
                        bool c_is_f16,
                        const void* a_mat, const void* a_sc_ptr,
                        const void* b_mat, const void* b_sc_ptr,
                        void* c_ptr, float alpha_v, float beta_v,
                        bool need_pad, std::size_t ws_bytes, uint32_t act_levels,
                        bool act_prescaled) {
    void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : c_ptr;
    const bool tune_ok = (need_pad || beta_v == 0.0f);
    const uint32_t act_lv = (act_levels > 0u) ? act_levels
        : ((nvfp4_a_ && b_mat == nvfp4_a_->native_handle()) ? resolve_qs_levels(M) : 1u);
    Nvfp4Plan* plan_ptr = get_or_create_nvfp4_plan(
        M_pad, N_pad, K, c_is_f16, a_mat, a_sc_ptr, b_mat, b_sc_ptr, c_dst, ws_bytes, tune_ok, act_lv);
    if (!plan_ptr) return false;
    Nvfp4Plan& plan = *plan_ptr;
    if (plan.a_sf_ptr != a_sc_ptr) {
        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
        plan.a_sf_ptr = a_sc_ptr;
    }
    const std::size_t plane_bytes = (static_cast<std::size_t>(M_pad) * K) >> 1u;
    const std::size_t sf_plane_bytes = si::gpu::nvfp4_sf_bytes(M_pad, K);
    const bool indep_sf = (act_lv == 2u);
    float lv_scale = 1.0f;
    for (uint32_t lv = 0u; lv < act_lv; ++lv) {
        const void* b_lv = static_cast<const uint8_t*>(b_mat) + static_cast<std::size_t>(lv) * plane_bytes;
        const void* b_sf_lv = indep_sf
            ? (static_cast<const uint8_t*>(b_sc_ptr) + static_cast<std::size_t>(lv) * sf_plane_bytes)
            : b_sc_ptr;
        if (plan.b_sf_ptr != b_sf_lv) {
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf_lv, sizeof(b_sf_lv));
            plan.b_sf_ptr = b_sf_lv;
        }
        const float pre_inv = act_prescaled
            ? (indep_sf ? ((lv == 0u) ? kNvfp4InvP0Scale : kNvfp4InvP1Scale) : kNvfp4InvP0Scale)
            : 1.0f;
        const float a_lv = indep_sf ? (alpha_v * pre_inv) : (alpha_v * pre_inv * lv_scale);
        const float b_eff = (lv == 0u) ? (need_pad ? 0.0f : beta_v) : 1.0f;
        if (cublasLtMatmul(cublaslt_, plan.desc, &a_lv,
                           a_mat, plan.layA, b_lv, plan.layB, &b_eff,
                           c_dst, plan.layC, c_dst, plan.layC,
                           &plan.algo, cublaslt_ws_->native_handle(), ws_bytes,
                           stream_->handle()) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        lv_scale *= 0.125f;
    }
    if (need_pad) {
        if (c_is_f16) {
            cudaMemcpyAsync(c_ptr, c_dst, static_cast<std::size_t>(M) * N * sizeof(__half),
                            cudaMemcpyDeviceToDevice, stream_->handle());
        } else {
            const std::size_t out_n = static_cast<std::size_t>(M) * N;
            si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(c_dst), static_cast<float*>(c_ptr),
                M, N, N_pad, beta_v);
        }
    }
    return true;
}
#endif

void CudaDevice::launch_quantize_q8_1(const float* src, RadGgmlQ8_1* dst, uint32_t slabs, bool use_pdl) {
    if (use_pdl) {
        si::gpu::si_launch_pdl(has_pdl_, dim3((slabs + 3u) / 4u), dim3(128u), stream_->handle(),
                               si::gpu::k_quantize_q8_1, src, dst, slabs);
    } else {
        si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(src, dst, slabs);
    }
}

void CudaDevice::launch_q8_0_int8_mma_preq_raw(const RadGgmlQ8_1* a_q8, const uint8_t* b_q8, float* c,
                                               uint32_t M, uint32_t N, uint32_t K, std::size_t rb,
                                               float alpha, float beta) {
    si::gpu::launch_q8_0_int8_mma_preq(stream_->handle(), a_q8, b_q8, c, M, N, K, rb, alpha, beta, num_sms_);
}


StatusOr<BufferPtr> CudaDevice::upload_concat_nvfp4_weights(const void* const* srcs, const uint64_t* rows,
                                                            uint32_t count, uint64_t cols, MemDomain domain,
                                                            std::vector<BufferPtr>& out_views,
                                                            std::vector<float>& out_rel_scales) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!has_fp4_tc_ || domain != MemDomain::DeviceLocal ||
        !srcs || !rows || count < 2u || count > 4u || cols == 0u || (cols & 63u) != 0u) {
        return Status::unimplemented("cuda upload_concat_nvfp4_weights unsupported");
    }
    const uint32_t K = static_cast<uint32_t>(cols);
    const uint32_t nb64 = K >> 6u;
    const std::size_t row_qs_b = static_cast<std::size_t>(K >> 1u);
    const std::size_t tile_sf_b = static_cast<std::size_t>(nb64) * 128ull * sizeof(uint32_t);

    uint32_t part_n[4]{};
    float scale2s[4]{};
    std::size_t qs_b[4]{}, sf_b[4]{};
    std::size_t total_qs = 0u, total_sf = 0u;
    uint32_t total_n = 0u;
    float max_s2 = 0.0f;

    // 1. Validate all parts and uniform per-part BlockNVFP4.d BEFORE any GPU allocation.
    for (uint32_t i = 0u; i < count; ++i) {
        if (!srcs[i] || rows[i] == 0u || (rows[i] & 127u) != 0u) {
            return Status::unimplemented("cuda upload_concat_nvfp4_weights requires N%128>0");
        }
        const uint32_t N = static_cast<uint32_t>(rows[i]);
        const auto* blks = static_cast<const BlockNVFP4*>(srcs[i]);
        const std::size_t total_blks = static_cast<std::size_t>(N) * nb64;
        const float d0 = blks[0].d;
        uint32_t d0_bits = 0u;
        std::memcpy(&d0_bits, &d0, sizeof(uint32_t));
        for (std::size_t b = 1u; b < total_blks; ++b) {
            uint32_t bi = 0u;
            std::memcpy(&bi, &blks[b].d, sizeof(uint32_t));
            if (bi != d0_bits) {
                return Status::unimplemented("cuda upload_concat_nvfp4_weights: non-uniform NVFP4 d");
            }
        }
        part_n[i] = N;
        scale2s[i] = d0;
        qs_b[i] = static_cast<std::size_t>(N) * row_qs_b;
        sf_b[i] = static_cast<std::size_t>(N >> 7u) * tile_sf_b;
        total_qs += qs_b[i];
        total_sf += sf_b[i];
        total_n  += N;
        if (std::fabs(d0) > max_s2) max_s2 = std::fabs(d0);
    }
    if (max_s2 <= 0.0f) max_s2 = 1.0f;

    // 2. Allocate the final concatenated GPU buffer EXACTLY ONCE (zero temporary GPU allocations).
    cudaSetDevice(dev_id_);
    auto cat_or = allocate(total_qs + total_sf, MemDomain::DeviceLocal);
    if (!cat_or) return cat_or.status();
    BufferPtr cat_buf = std::move(*cat_or);
    auto* cat_cb = static_cast<CudaBuffer*>(cat_buf.get());
    auto* base = static_cast<uint8_t*>(cat_cb->native_handle());

    // 3. Stream packed qs & 128x4-swizzled sf directly into final GPU offsets via bounded pinned host staging.
    constexpr std::size_t kMaxSlotBytes = 4ull * 1024ull * 1024ull; // <= 4 MiB per slot (<= 8 MiB double-buffered)
    const std::size_t tile_qs_b = 128ull * row_qs_b;
    const std::size_t tile_tot_b = tile_qs_b + tile_sf_b;
    const uint32_t max_tiles = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxSlotBytes / tile_tot_b));
    const uint32_t chunk_rows = max_tiles * 128u;
    const std::size_t slot_qs_b = static_cast<std::size_t>(chunk_rows) * row_qs_b;
    const std::size_t slot_sf_b = static_cast<std::size_t>(max_tiles) * tile_sf_b;
    const std::size_t slot_bytes = slot_qs_b + slot_sf_b;

    struct BoundedPinnedStage {
        uint8_t* ptr = nullptr;
        cudaEvent_t ev[2]{nullptr, nullptr};
        bool in_flight[2]{false, false};
        std::vector<uint8_t> fallback;
        bool use_pinned = false;

        void init(std::size_t per_slot) {
            if (cudaMallocHost(&ptr, per_slot * 2u) == cudaSuccess && ptr) {
                if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess) {
                    use_pinned = true;
                    return;
                }
            }
            cleanup();
            fallback.resize(per_slot);
        }
        void cleanup() noexcept {
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) { (void)cudaEventDestroy(ev[i]); ev[i] = nullptr; }
                in_flight[i] = false;
            }
            if (ptr) { (void)cudaFreeHost(ptr); ptr = nullptr; }
            use_pinned = false;
        }
        ~BoundedPinnedStage() { cleanup(); }
    } stage;
    stage.init(slot_bytes);

    auto pack_chunk = [&](const BlockNVFP4* blks, uint32_t c_beg, uint32_t n_rows,
                          uint8_t* qs_dst, uint32_t* sf_dst32) {
        auto work = [&](uint32_t loc_beg, uint32_t loc_end) {
            const std::size_t tile_sf_words = static_cast<std::size_t>(nb64) * 128ull;
            pack_nvfp4_planar_slice(blks, c_beg + loc_beg, loc_end - loc_beg, nb64, row_qs_b,
                                    qs_dst + static_cast<std::size_t>(loc_beg) * row_qs_b,
                                    sf_dst32 + static_cast<std::size_t>(loc_beg >> 7u) * tile_sf_words);
        };
        if (n_rows >= 512u && row_qs_b >= 1024u) {
            const uint32_t n_thr = std::min<uint32_t>(4u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
            const uint32_t t_step = ((n_rows / n_thr) + 127u) & ~127u;
            std::vector<std::thread> workers;
            workers.reserve(n_thr);
            for (uint32_t lb = 0u; lb < n_rows; lb += t_step) {
                const uint32_t le = std::min<uint32_t>(n_rows, lb + t_step);
                workers.emplace_back(work, lb, le);
            }
            for (auto& w : workers) w.join();
        } else {
            work(0u, n_rows);
        }
    };

    uint32_t slot = 0u;
    std::size_t cur_qs = 0u, cur_sf = 0u;
    cudaError_t copy_err = cudaSuccess;
    for (uint32_t i = 0u; i < count && copy_err == cudaSuccess; ++i) {
        const auto* blks = static_cast<const BlockNVFP4*>(srcs[i]);
        for (uint32_t r = 0u; r < part_n[i]; r += chunk_rows) {
            const uint32_t n_r = std::min<uint32_t>(chunk_rows, part_n[i] - r);
            const std::size_t c_qs_b = static_cast<std::size_t>(n_r) * row_qs_b;
            const std::size_t c_sf_b = static_cast<std::size_t>(n_r >> 7u) * tile_sf_b;

            uint8_t* slot_base = nullptr;
            if (stage.use_pinned) {
                if (stage.in_flight[slot]) {
                    (void)cudaEventSynchronize(stage.ev[slot]);
                    stage.in_flight[slot] = false;
                }
                slot_base = stage.ptr + static_cast<std::size_t>(slot) * slot_bytes;
            } else {
                slot_base = stage.fallback.data();
            }
            uint8_t* qs_stage = slot_base;
            auto* sf_stage32 = reinterpret_cast<uint32_t*>(slot_base + c_qs_b);
            pack_chunk(blks, r, n_r, qs_stage, sf_stage32);

            uint8_t* dst_qs = base + cur_qs + static_cast<std::size_t>(r) * row_qs_b;
            uint8_t* dst_sf = base + total_qs + cur_sf + static_cast<std::size_t>(r >> 7u) * tile_sf_b;
            if (stage.use_pinned) {
                cudaError_t e1 = cudaMemcpyAsync(dst_qs, qs_stage, c_qs_b, cudaMemcpyHostToDevice, stream_->handle());
                cudaError_t e2 = (e1 == cudaSuccess)
                    ? cudaMemcpyAsync(dst_sf, sf_stage32, c_sf_b, cudaMemcpyHostToDevice, stream_->handle())
                    : e1;
                if (e2 != cudaSuccess) { copy_err = e2; break; }
                (void)cudaEventRecord(stage.ev[slot], stream_->handle());
                stage.in_flight[slot] = true;
                slot ^= 1u;
            } else {
                cudaError_t e1 = cudaMemcpy(dst_qs, qs_stage, c_qs_b, cudaMemcpyHostToDevice);
                cudaError_t e2 = (e1 == cudaSuccess)
                    ? cudaMemcpy(dst_sf, sf_stage32, c_sf_b, cudaMemcpyHostToDevice)
                    : e1;
                if (e2 != cudaSuccess) { copy_err = e2; break; }
            }
        }
        cur_qs += qs_b[i];
        cur_sf += sf_b[i];
    }
    if (stage.use_pinned) {
        (void)cudaStreamSynchronize(stream_->handle());
    }
    if (copy_err != cudaSuccess) {
        return Status::device_error(std::string("cuda upload_concat_nvfp4_weights H2D failed: ") + cuda_err_str(copy_err));
    }

    // 4. Attach metadata to concatenated parent buffer and build RAII sub-views with zero extra storage.
    cat_cb->set_nvfp4_meta(CudaBuffer::Nvfp4PlanarMeta{
        .active = true,
        .N = total_n,
        .N_pad = total_n,
        .K = K,
        .sf_offset = total_qs,
        .scale2 = max_s2,
    });

    out_views.resize(count);
    out_rel_scales.resize(count);
    cur_qs = 0u;
    cur_sf = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        auto view = std::make_shared<CudaBuffer>(*this, dev_id_, base + cur_qs, qs_b[i] + sf_b[i],
                                                 MemDomain::DeviceLocal, false, false, nullptr, false);
        view->set_parent(cat_buf);
        view->set_nvfp4_meta(CudaBuffer::Nvfp4PlanarMeta{
            .active = true,
            .N = part_n[i],
            .N_pad = part_n[i],
            .K = K,
            .sf_offset = (total_qs + cur_sf) - cur_qs,
            .scale2 = scale2s[i],
        });
        out_views[i] = std::move(view);
        out_rel_scales[i] = scale2s[i] / max_s2;
        cur_qs += qs_b[i];
        cur_sf += sf_b[i];
    }
    has_nvfp4_planar_weights_ = true;
    return cat_buf;
#else
    (void)srcs; (void)rows; (void)count; (void)cols; (void)domain;
    (void)out_views; (void)out_rel_scales;
    return Status::unimplemented("cuda upload_concat_nvfp4_weights requires CUDA 12.8+");
#endif
}

Status CudaDevice::op_fused_ffn_nvfp4(Stream&, const Buffer& x,
                                      const Buffer& w_gate_up_cat, const Buffer& w_down,
                                      Buffer& scratch_gu, Buffer& out,
                                      uint32_t M, uint32_t FF, uint32_t H,
                                      float rel_g, float rel_u, float alpha_d, bool gelu) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || M < 32u ||
        (H & 63u) != 0u || (FF & 63u) != 0u) {
        return Status::unimplemented("cuda op_fused_ffn_nvfp4 unsupported");
    }
    const auto& c_gu = static_cast<const CudaBuffer&>(w_gate_up_cat);
    const auto& pm_gu = c_gu.nvfp4_meta();
    const auto& c_dn = static_cast<const CudaBuffer&>(w_down);
    const auto& pm_dn = c_dn.nvfp4_meta();
    if (!pm_gu.active || pm_gu.N != 2u * FF || pm_gu.K != H ||
        !pm_dn.active || pm_dn.N != H || pm_dn.K != FF) {
        return Status::unimplemented("cuda op_fused_ffn_nvfp4 requires planar NVFP4 weights");
    }
    const bool use_f16 = nvfp4_ffn_f16_scratch_enabled();
    const uint32_t M_pad = (M + 15u) & ~15u;
    const std::size_t gu_elem_sz = use_f16 ? sizeof(__half) : sizeof(float);
    if (scratch_gu.size_bytes() < static_cast<std::size_t>(M_pad) * (2u * FF) * gu_elem_sz) {
        return Status::unimplemented("cuda op_fused_ffn_nvfp4 scratch_gu too small");
    }
    const uint32_t max_k = std::max(H, FF);
    const bool dn_can_dir = (pm_dn.N_pad == H) &&
                            (out.size_bytes() >= static_cast<std::size_t>(M_pad) * H * sizeof(float));
    const bool dn_need_pad = !dn_can_dir && (M_pad != M || pm_dn.N_pad != H);
    const std::size_t c_pad_b = dn_need_pad ? (static_cast<std::size_t>(M_pad) * pm_dn.N_pad * sizeof(float)) : 0u;
    if (!ensure_nvfp4_lt_scratch(M_pad, max_k, c_pad_b)) {
        return Status::unimplemented("cuda op_fused_ffn_nvfp4 scratch unavailable");
    }
    cudaSetDevice(dev_id_);
    // 1. Reuse norm-fused nvfp4_a_ when already prequantized for x[M, H], else quantize ONCE!
    const uint32_t lv_gu = resolve_qs_levels(M, QsGemmRole::FfnGateUp);
    if (!nvfp4_a_match(x, M, H, true, lv_gu)) {
        launch_f32_to_nvfp4_act(stream_->handle(),
            static_cast<const float*>(x.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()),
            static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, H, lv_gu);
    }
    nvfp4_a_invalidate();
    q8_preq_invalidate(out);
    // 2. Single [M, 2*FF] Gate+Up GEMM into FP16 (or F32) scratch_gu
    if (!execute_nvfp4_plan(M, M_pad, 2u * FF, pm_gu.N_pad, H, use_f16,
                            c_gu.native_handle(), c_gu.nvfp4_sf_raw(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            scratch_gu.native_handle(), pm_gu.scale2, 0.0f,
                            false, kNvfp4LtWsBytes, lv_gu)) {
        return Status::device_error("cuda op_fused_ffn_nvfp4 Gate+Up failed");
    }
    // 3. Fused SiLU/GeLU(gate * rel_g) * (up * rel_u) -> multi-plane NVFP4 quantize directly into nvfp4_a_
    const uint32_t k_sf_pad = ((FF >> 4u) + 3u) & ~3u;
    dim3 qgrd((k_sf_pad + 255u) / 256u, M);
    const uint32_t lv = resolve_qs_levels(M, QsGemmRole::FfnDown, H);
    const uint32_t g = gelu ? 1u : 0u;
    if (use_f16) {
        if      (lv == 3u) k_silu_mul_cat_to_nvfp4_multi_swizzled_2d<3u, true><<<qgrd, 256u, 0, stream_->handle()>>>(scratch_gu.native_handle(), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, FF, rel_g, rel_u, g);
        else if (lv == 2u) k_silu_mul_cat_to_nvfp4_multi_swizzled_2d<2u, true><<<qgrd, 256u, 0, stream_->handle()>>>(scratch_gu.native_handle(), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, FF, rel_g, rel_u, g);
        else               k_silu_mul_cat_to_nvfp4_multi_swizzled_2d<1u, true><<<qgrd, 256u, 0, stream_->handle()>>>(scratch_gu.native_handle(), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, FF, rel_g, rel_u, g);
    } else {
        if      (lv == 3u) k_silu_mul_cat_to_nvfp4_multi_swizzled_2d<3u, false><<<qgrd, 256u, 0, stream_->handle()>>>(scratch_gu.native_handle(), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, FF, rel_g, rel_u, g);
        else if (lv == 2u) k_silu_mul_cat_to_nvfp4_multi_swizzled_2d<2u, false><<<qgrd, 256u, 0, stream_->handle()>>>(scratch_gu.native_handle(), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, FF, rel_g, rel_u, g);
        else               k_silu_mul_cat_to_nvfp4_multi_swizzled_2d<1u, false><<<qgrd, 256u, 0, stream_->handle()>>>(scratch_gu.native_handle(), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, FF, rel_g, rel_u, g);
    }
    // 4. Down GEMM directly into out
    if (!execute_nvfp4_plan(M, M_pad, H, pm_dn.N_pad, FF, false,
                            c_dn.native_handle(), c_dn.nvfp4_sf_raw(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            out.native_handle(), alpha_d * pm_dn.scale2, 0.0f,
                            dn_need_pad, kNvfp4LtWsBytes, lv)) {
        return Status::device_error("cuda op_fused_ffn_nvfp4 Down failed");
    }
    return check_launch();
#else
    (void)x; (void)w_gate_up_cat; (void)w_down; (void)scratch_gu; (void)out;
    (void)M; (void)FF; (void)H; (void)rel_g; (void)rel_u; (void)alpha_d; (void)gelu;
    return Status::unimplemented("cuda op_fused_ffn_nvfp4 requires CUDA 12.8+");
#endif
}

Status CudaDevice::op_fused_qkvg_cat_nvfp4(Stream&, const Buffer& x,
                                           const Buffer& w_cat, Buffer& scratch_cat,
                                           Buffer* const* outs, const uint32_t* ns,
                                           const float* rel_scales, uint32_t count,
                                           uint32_t M, uint32_t K) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || M < 32u ||
        count < 2u || count > 4u || (K & 63u) != 0u) {
        return Status::unimplemented("cuda op_fused_qkvg_cat_nvfp4 unsupported");
    }
    const auto& cc = static_cast<const CudaBuffer&>(w_cat);
    const auto& pm = cc.nvfp4_meta();
    uint32_t tot_n = 0u;
    uint32_t n_arr[4] = {0u, 0u, 0u, 0u};
    float    s_arr[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float*   o_arr[4] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t i = 0u; i < count; ++i) {
        if (!outs[i] || (ns[i] & 3u) != 0u) return Status::unimplemented("cuda op_fused_qkvg_cat_nvfp4 invalid out");
        n_arr[i] = ns[i];
        s_arr[i] = rel_scales[i];
        o_arr[i] = static_cast<float*>(outs[i]->native_handle());
        tot_n += ns[i];
    }
    if (!pm.active || pm.N != tot_n || pm.K != K) {
        return Status::unimplemented("cuda op_fused_qkvg_cat_nvfp4 shape mismatch");
    }
    const bool use_f16 = nvfp4_ffn_f16_scratch_enabled();
    const uint32_t M_pad = (M + 15u) & ~15u;
    const std::size_t es = use_f16 ? sizeof(__half) : sizeof(float);
    if (scratch_cat.size_bytes() < static_cast<std::size_t>(M_pad) * tot_n * es) {
        return Status::unimplemented("cuda op_fused_qkvg_cat_nvfp4 scratch too small");
    }
    if (!ensure_nvfp4_lt_scratch(M_pad, K, 0u)) {
        return Status::unimplemented("cuda op_fused_qkvg_cat_nvfp4 lt scratch unavailable");
    }
    cudaSetDevice(dev_id_);
    const uint32_t lv_qkv = resolve_qs_levels(M, QsGemmRole::Qkv);
    if (!nvfp4_a_match(x, M, K, true, lv_qkv)) {
        launch_f32_to_nvfp4_act(stream_->handle(),
            static_cast<const float*>(x.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()),
            static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K, lv_qkv);
        nvfp4_a_commit(x, M, K, true, lv_qkv);
    }
    for (uint32_t i = 0u; i < count; ++i) q8_preq_invalidate(*outs[i]);
    if (!execute_nvfp4_plan(M, M_pad, tot_n, pm.N_pad, K, use_f16,
                            cc.native_handle(), cc.nvfp4_sf_raw(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            scratch_cat.native_handle(), pm.scale2, 0.0f,
                            false, kNvfp4LtWsBytes, lv_qkv)) {
        return Status::device_error("cuda op_fused_qkvg_cat_nvfp4 GEMM failed");
    }
    const uint32_t tot_v4 = tot_n >> 2u;
    dim3 sgrd((tot_v4 + 255u) / 256u, M);
    if (use_f16) {
        k_split_scale_4way<true><<<sgrd, 256u, 0, stream_->handle()>>>(
            scratch_cat.native_handle(), o_arr[0], o_arr[1], o_arr[2], o_arr[3],
            n_arr[0], n_arr[1], n_arr[2], n_arr[3],
            s_arr[0], s_arr[1], s_arr[2], s_arr[3], M);
    } else {
        k_split_scale_4way<false><<<sgrd, 256u, 0, stream_->handle()>>>(
            scratch_cat.native_handle(), o_arr[0], o_arr[1], o_arr[2], o_arr[3],
            n_arr[0], n_arr[1], n_arr[2], n_arr[3],
            s_arr[0], s_arr[1], s_arr[2], s_arr[3], M);
    }
    return check_launch();
#else
    (void)x; (void)w_cat; (void)scratch_cat; (void)outs; (void)ns; (void)rel_scales; (void)count; (void)M; (void)K;
    return Status::unimplemented("cuda op_fused_qkvg_cat_nvfp4 requires CUDA 12.8+");
#endif
}

Status CudaDevice::op_sigmoid_mul_gemm(Stream&, const Buffer& gate, const Buffer& y,
                                       const Buffer& w_out, Buffer& out,
                                       uint32_t M, uint32_t N, uint32_t K,
                                       DType w_dt, float alpha) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (nvfp4_lt_disabled() || !cublaslt_ || !has_fp4_tc_ || w_dt != DType::NVFP4 ||
        M < 32u || (K & 63u) != 0u) {
        return Status::unimplemented("cuda op_sigmoid_mul_gemm unsupported");
    }
    const auto& cw = static_cast<const CudaBuffer&>(w_out);
    const auto& pm = cw.nvfp4_meta();
    if (!pm.active || pm.N != N || pm.K != K) {
        return Status::unimplemented("cuda op_sigmoid_mul_gemm requires planar NVFP4");
    }
    const uint32_t M_pad = (M + 15u) & ~15u;
    const bool can_dir = (pm.N_pad == N) &&
                         (out.size_bytes() >= static_cast<std::size_t>(M_pad) * N * sizeof(float));
    const bool need_pad = !can_dir && (M_pad != M || pm.N_pad != N);
    const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * pm.N_pad * sizeof(float)) : 0u;
    if (!ensure_nvfp4_lt_scratch(M_pad, K, c_pad_b)) {
        return Status::unimplemented("cuda op_sigmoid_mul_gemm scratch unavailable");
    }
    cudaSetDevice(dev_id_);
    q8_preq_invalidate(out);
    nvfp4_a_invalidate();
    const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
    dim3 qgrd((k_sf_pad + 255u) / 256u, M);
    const uint32_t lv = resolve_qs_levels(M, QsGemmRole::OProj, N);
    if      (lv == 3u) k_sigmoid_mul_to_nvfp4_multi_swizzled_2d<3u><<<qgrd, 256u, 0, stream_->handle()>>>(static_cast<const float*>(gate.native_handle()), static_cast<const float*>(y.native_handle()), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
    else if (lv == 2u) k_sigmoid_mul_to_nvfp4_multi_swizzled_2d<2u><<<qgrd, 256u, 0, stream_->handle()>>>(static_cast<const float*>(gate.native_handle()), static_cast<const float*>(y.native_handle()), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
    else               k_sigmoid_mul_to_nvfp4_multi_swizzled_2d<1u><<<qgrd, 256u, 0, stream_->handle()>>>(static_cast<const float*>(gate.native_handle()), static_cast<const float*>(y.native_handle()), static_cast<uint8_t*>(nvfp4_a_->native_handle()), static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
    if (!execute_nvfp4_plan(M, M_pad, N, pm.N_pad, K, false,
                            cw.native_handle(), cw.nvfp4_sf_raw(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            out.native_handle(), alpha * pm.scale2, 0.0f,
                            need_pad, kNvfp4LtWsBytes, lv)) {
        return Status::device_error("cuda op_sigmoid_mul_gemm GEMM failed");
    }
    return check_launch();
#else
    (void)gate; (void)y; (void)w_out; (void)out; (void)M; (void)N; (void)K; (void)w_dt; (void)alpha;
    return Status::unimplemented("cuda op_sigmoid_mul_gemm requires CUDA 12.8+");
#endif
}


bool CudaDevice::try_postnorm_add_rmsnorm_nvfp4(const Buffer& a, const Buffer& b,
                                                const Buffer& w_post, const Buffer& w_next,
                                                Buffer& h_out, Buffer& y_norm,
                                                uint32_t rows, uint32_t cols,
                                                float post_eps, bool post_add_one,
                                                float next_eps, bool next_add_one) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const uint32_t M_pad = (rows + 15u) & ~15u;
    if (!ensure_nvfp4_lt_scratch(M_pad, cols, 0u)) return false;
    cudaSetDevice(dev_id_);
    const uint32_t blk = (cols >= 2048u) ? 512u : 256u;
    const uint32_t lv = resolve_qs_levels(rows, QsGemmRole::NormInput);
    auto* dst_fp4 = static_cast<uint8_t*>(nvfp4_a_->native_handle());
    auto* dst_sf  = static_cast<uint8_t*>(nvfp4_a_sf_->native_handle());
    if (lv == 3u) {
        k_postnorm_add_rmsnorm_nvfp4<3u><<<rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()), static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w_post.native_handle()), static_cast<const float*>(w_next.native_handle()),
            static_cast<float*>(h_out.native_handle()), static_cast<float*>(y_norm.native_handle()),
            dst_fp4, dst_sf, rows, M_pad, cols, post_eps, post_add_one ? 1u : 0u, next_eps, next_add_one ? 1u : 0u);
    } else if (lv == 2u) {
        k_postnorm_add_rmsnorm_nvfp4<2u><<<rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()), static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w_post.native_handle()), static_cast<const float*>(w_next.native_handle()),
            static_cast<float*>(h_out.native_handle()), static_cast<float*>(y_norm.native_handle()),
            dst_fp4, dst_sf, rows, M_pad, cols, post_eps, post_add_one ? 1u : 0u, next_eps, next_add_one ? 1u : 0u);
    } else {
        k_postnorm_add_rmsnorm_nvfp4<1u><<<rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()), static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w_post.native_handle()), static_cast<const float*>(w_next.native_handle()),
            static_cast<float*>(h_out.native_handle()), static_cast<float*>(y_norm.native_handle()),
            dst_fp4, dst_sf, rows, M_pad, cols, post_eps, post_add_one ? 1u : 0u, next_eps, next_add_one ? 1u : 0u);
    }
    nvfp4_a_commit(y_norm, rows, cols, true, lv);
    return true;
#else
    (void)a; (void)b; (void)w_post; (void)w_next; (void)h_out; (void)y_norm;
    (void)rows; (void)cols; (void)post_eps; (void)post_add_one; (void)next_eps; (void)next_add_one;
    return false;
#endif
}

bool CudaDevice::try_add_rmsnorm_nvfp4(const Buffer& a, const Buffer& b, const Buffer& w,
                                       Buffer& h_out, Buffer& y_norm, const RmsNormParams& p) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const uint32_t M_pad = (p.rows + 15u) & ~15u;
    if (!ensure_nvfp4_lt_scratch(M_pad, p.cols, 0u)) return false;
    cudaSetDevice(dev_id_);
    const uint32_t blk = (p.cols >= 2048u) ? 512u : 256u;
    const uint32_t lv = resolve_qs_levels(p.rows, QsGemmRole::NormInput);
    auto* dst_fp4 = static_cast<uint8_t*>(nvfp4_a_->native_handle());
    auto* dst_sf  = static_cast<uint8_t*>(nvfp4_a_sf_->native_handle());
    if (lv == 3u) {
        k_add_rmsnorm_nvfp4<3u><<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()), static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w.native_handle()),
            static_cast<float*>(h_out.native_handle()), static_cast<float*>(y_norm.native_handle()),
            dst_fp4, dst_sf, p.rows, M_pad, p.cols, p.eps, p.add_one ? 1u : 0u);
    } else if (lv == 2u) {
        k_add_rmsnorm_nvfp4<2u><<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()), static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w.native_handle()),
            static_cast<float*>(h_out.native_handle()), static_cast<float*>(y_norm.native_handle()),
            dst_fp4, dst_sf, p.rows, M_pad, p.cols, p.eps, p.add_one ? 1u : 0u);
    } else {
        k_add_rmsnorm_nvfp4<1u><<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()), static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w.native_handle()),
            static_cast<float*>(h_out.native_handle()), static_cast<float*>(y_norm.native_handle()),
            dst_fp4, dst_sf, p.rows, M_pad, p.cols, p.eps, p.add_one ? 1u : 0u);
    }
    nvfp4_a_commit(y_norm, p.rows, p.cols, true, lv);
    return true;
#else
    (void)a; (void)b; (void)w; (void)h_out; (void)y_norm; (void)p;
    return false;
#endif
}

bool CudaDevice::try_rmsnorm_nvfp4(const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const uint32_t M_pad = (p.rows + 15u) & ~15u;
    if (!ensure_nvfp4_lt_scratch(M_pad, p.cols, 0u)) return false;
    cudaSetDevice(dev_id_);
    const uint32_t blk = (p.cols >= 2048u) ? 512u : 256u;
    const uint32_t lv = resolve_qs_levels(p.rows, QsGemmRole::NormInput);
    auto* dst_fp4 = static_cast<uint8_t*>(nvfp4_a_->native_handle());
    auto* dst_sf  = static_cast<uint8_t*>(nvfp4_a_sf_->native_handle());
    if (lv == 3u) {
        k_rmsnorm_nvfp4<3u><<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), static_cast<const float*>(w.native_handle()),
            static_cast<float*>(y.native_handle()), dst_fp4, dst_sf, p.rows, M_pad, p.cols, p.eps, p.add_one ? 1u : 0u);
    } else if (lv == 2u) {
        k_rmsnorm_nvfp4<2u><<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), static_cast<const float*>(w.native_handle()),
            static_cast<float*>(y.native_handle()), dst_fp4, dst_sf, p.rows, M_pad, p.cols, p.eps, p.add_one ? 1u : 0u);
    } else {
        k_rmsnorm_nvfp4<1u><<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), static_cast<const float*>(w.native_handle()),
            static_cast<float*>(y.native_handle()), dst_fp4, dst_sf, p.rows, M_pad, p.cols, p.eps, p.add_one ? 1u : 0u);
    }
    nvfp4_a_commit(y, p.rows, p.cols, true, lv);
    return true;
#else
    (void)x; (void)w; (void)y; (void)p;
    return false;
#endif
}

} // namespace si::cuda
