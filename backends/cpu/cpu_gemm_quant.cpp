#include "cpu/cpu_kernels.h"
#include "smoothinfer/quant.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_X86_64 1
#else
#define SI_X86_64 0
#endif

namespace si::cpu {

#if SI_X86_64
// Adapted from Smooth-Radiance libavx/avx_gemm_tile.cpp:
// 16x16 in-register AVX-512 transpose + 8x48 outer-product FMA microkernel (24 ZMM accumulators,
// zero horizontal reductions) for quantized prefill weight reuse!
__attribute__((target("avx512f,fma")))
inline void tr16_avx512(__m512i r[16]) noexcept {
    __m512i t[16], u[16], v[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i]     = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for (int q = 0; q < 4; ++q) {
        u[4 * q + 0] = _mm512_unpacklo_epi64(t[4 * q],     t[4 * q + 2]);
        u[4 * q + 1] = _mm512_unpackhi_epi64(t[4 * q],     t[4 * q + 2]);
        u[4 * q + 2] = _mm512_unpacklo_epi64(t[4 * q + 1], t[4 * q + 3]);
        u[4 * q + 3] = _mm512_unpackhi_epi64(t[4 * q + 1], t[4 * q + 3]);
    }
    for (int c = 0; c < 4; ++c) {
        v[c]      = _mm512_shuffle_i32x4(u[c],     u[4 + c],  0x88);
        v[4 + c]  = _mm512_shuffle_i32x4(u[c],     u[4 + c],  0xdd);
        v[8 + c]  = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0x88);
        v[12 + c] = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0xdd);
    }
    for (int c = 0; c < 4; ++c) {
        r[c]      = _mm512_shuffle_i32x4(v[c],     v[8 + c],  0x88);
        r[8 + c]  = _mm512_shuffle_i32x4(v[c],     v[8 + c],  0xdd);
        r[4 + c]  = _mm512_shuffle_i32x4(v[4 + c], v[12 + c], 0x88);
        r[12 + c] = _mm512_shuffle_i32x4(v[4 + c], v[12 + c], 0xdd);
    }
}

__attribute__((target("avx512f,fma")))
void pack_panel_48_avx512(const float* src, uint32_t ld, uint32_t kc, float* dst) noexcept {
    constexpr uint32_t NR = 48;
    uint32_t k = 0;
    for (; k + 16 <= kc; k += 16) {
        for (uint32_t c0 = 0; c0 < NR; c0 += 16) {
            __m512i r[16];
            for (int i = 0; i < 16; ++i) {
                r[i] = _mm512_castps_si512(_mm512_loadu_ps(src + (c0 + i) * ld + k));
            }
            tr16_avx512(r);
            for (int j = 0; j < 16; ++j) {
                _mm512_storeu_ps(dst + (k + j) * NR + c0, _mm512_castsi512_ps(r[j]));
            }
        }
    }
    for (; k < kc; ++k) {
        for (uint32_t c = 0; c < NR; ++c) dst[k * NR + c] = src[c * ld + k];
    }
}

template <int MR>
__attribute__((target("avx512f,fma")))
void microkernel_48_avx512(const float* A, uint32_t lda, const float* P, uint32_t kc, float* C) noexcept {
    constexpr uint32_t NR = 48;
    __m512 acc[MR][3];
    for (int i = 0; i < MR; ++i) {
        acc[i][0] = _mm512_loadu_ps(C + i * NR +  0);
        acc[i][1] = _mm512_loadu_ps(C + i * NR + 16);
        acc[i][2] = _mm512_loadu_ps(C + i * NR + 32);
    }
    for (uint32_t k = 0; k < kc; ++k) {
        const float* pk = P + static_cast<std::size_t>(k) * NR;
        const __m512 b0 = _mm512_loadu_ps(pk +  0);
        const __m512 b1 = _mm512_loadu_ps(pk + 16);
        const __m512 b2 = _mm512_loadu_ps(pk + 32);
        for (int i = 0; i < MR; ++i) {
            const __m512 va = _mm512_set1_ps(A[static_cast<std::size_t>(i) * lda + k]);
            acc[i][0] = _mm512_fmadd_ps(va, b0, acc[i][0]);
            acc[i][1] = _mm512_fmadd_ps(va, b1, acc[i][1]);
            acc[i][2] = _mm512_fmadd_ps(va, b2, acc[i][2]);
        }
    }
    for (int i = 0; i < MR; ++i) {
        _mm512_storeu_ps(C + i * NR +  0, acc[i][0]);
        _mm512_storeu_ps(C + i * NR + 16, acc[i][1]);
        _mm512_storeu_ps(C + i * NR + 32, acc[i][2]);
    }
}

__attribute__((target("avx512f,fma")))
void run_panel_48_avx512(const float* A, uint32_t M, uint32_t lda,
                         const float* P, uint32_t kc, float* C_tile) noexcept {
    constexpr uint32_t NR = 48;
    uint32_t m = 0;
    for (; m + 8 <= M; m += 8) microkernel_48_avx512<8>(A + static_cast<std::size_t>(m) * lda, lda, P, kc, C_tile + static_cast<std::size_t>(m) * NR);
    const uint32_t rem = M - m;
    const float* Am = A + static_cast<std::size_t>(m) * lda;
    float* Cm = C_tile + static_cast<std::size_t>(m) * NR;
    switch (rem) {
        case 7: microkernel_48_avx512<7>(Am, lda, P, kc, Cm); break;
        case 6: microkernel_48_avx512<6>(Am, lda, P, kc, Cm); break;
        case 5: microkernel_48_avx512<5>(Am, lda, P, kc, Cm); break;
        case 4: microkernel_48_avx512<4>(Am, lda, P, kc, Cm); break;
        case 3: microkernel_48_avx512<3>(Am, lda, P, kc, Cm); break;
        case 2: microkernel_48_avx512<2>(Am, lda, P, kc, Cm); break;
        case 1: microkernel_48_avx512<1>(Am, lda, P, kc, Cm); break;
        default: break;
    }
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void f32_to_bf16_pairs_avx512(const float* src, uint32_t* dst_pairs, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_loadu_ps(src + i);
        const __m512 hi = _mm512_loadu_ps(src + i + 16);
        const __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(dst_pairs + (i >> 1), reinterpret_cast<__m512i>(bh));
    }
    for (; i + 1 < n; i += 2) {
        const uint32_t b0 = f32_to_bf16(src[i]);
        const uint32_t b1 = f32_to_bf16(src[i + 1]);
        dst_pairs[i >> 1] = b0 | (b1 << 16);
    }
}


static const float* nvfp4_fp8_pos_lut() noexcept {
    static const auto kLut = []() {
        std::array<float, 128> t{};
        for (uint32_t i = 0; i < 127u; ++i) t[i] = fp8_e4m3_to_f32(static_cast<uint8_t>(i));
        t[127] = 0.0f;
        return t;
    }();
    return kLut.data();
}

template <bool IS_SPLIT>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,fma")))
void dequant_pack_16_nvfp4_bf16_avx512(const uint8_t* b_rows, std::size_t row_bytes,
                                       uint32_t full_k, uint32_t k0, uint32_t kc,
                                       uint32_t sub_cols, uint32_t c0, uint32_t* dst_pairs) noexcept {
    constexpr uint32_t NR = 48;
    alignas(64) static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const __m512 lut = _mm512_loadu_ps(kE2M1);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m512i z512 = _mm512_setzero_si512();
    const float* fp8 = nvfp4_fp8_pos_lut();
    const uint32_t kp_total = kc >> 1;
    const std::size_t q_off_base = static_cast<std::size_t>(k0) >> 1;
    const std::size_t s_off_base = (static_cast<std::size_t>(full_k) >> 1) + (static_cast<std::size_t>(k0) >> 4);
    const uint32_t blk0 = k0 >> 6;

    for (uint32_t kp = 0; kp < kp_total; kp += 16) {
        const uint32_t rel_k = kp << 1; // 32-element step
        __m512i r[16];
        for (uint32_t i = 0; i < sub_cols; ++i) {
            const uint8_t* row = b_rows + static_cast<std::size_t>(i) * row_bytes;
            const uint8_t* qp = nullptr;
            float sc0 = 0.0f, sc1 = 0.0f;
            if constexpr (!IS_SPLIT) {
                const auto* blk = reinterpret_cast<const BlockNVFP4*>(row) + blk0 + (rel_k >> 6);
                const uint32_t half = (rel_k >> 5) & 1u;
                qp = blk->qs + half * 16u;
                sc0 = blk->d * fp8[blk->sc[half * 2u + 0u] & 0x7Fu];
                sc1 = blk->d * fp8[blk->sc[half * 2u + 1u] & 0x7Fu];
            } else {
                qp = row + q_off_base + (rel_k >> 1);
                const uint8_t* sp = row + s_off_base + (rel_k >> 4);
                sc0 = fp8[sp[0] & 0x7Fu];
                sc1 = fp8[sp[1] & 0x7Fu];
            }
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
            const __m128i lo_n = _mm_and_si128(raw, m_lo);
            const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
            const __m512 v0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo_n, hi_n)), lut), _mm512_set1_ps(sc0));
            const __m512 v1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo_n, hi_n)), lut), _mm512_set1_ps(sc1));
            r[i] = reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(v1, v0));
        }
        for (uint32_t i = sub_cols; i < 16u; ++i) r[i] = z512;
        tr16_avx512(r);
        for (uint32_t j = 0; j < 16u; ++j) {
            _mm512_storeu_si512(dst_pairs + static_cast<std::size_t>(kp + j) * NR + c0, r[j]);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void pack_subpanel_16_bf16_avx512(const float* src16, uint32_t ld, uint32_t kc,
                                  uint32_t c0, uint32_t* dst_pairs) noexcept {
    constexpr uint32_t NR = 48;
    const uint32_t kp_total = kc >> 1;
    for (uint32_t kp = 0; kp < kp_total; kp += 16) {
        __m512i r[16];
        for (int i = 0; i < 16; ++i) {
            const float* sp = src16 + static_cast<std::size_t>(i) * ld + (kp << 1);
            const __m512 lo = _mm512_loadu_ps(sp);
            const __m512 hi = _mm512_loadu_ps(sp + 16);
            r[i] = reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(hi, lo));
        }
        tr16_avx512(r);
        for (int j = 0; j < 16; ++j) {
            _mm512_storeu_si512(dst_pairs + (kp + j) * NR + c0, r[j]);
        }
    }
}

template <int MR>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void microkernel_48_bf16_avx512(const uint32_t* A_pairs, uint32_t lda_pairs,
                                const uint32_t* P_pairs, uint32_t kp_total, float* C) noexcept {
    constexpr uint32_t NR = 48;
    __m512 acc[MR][3];
    for (int i = 0; i < MR; ++i) {
        acc[i][0] = _mm512_loadu_ps(C + i * NR +  0);
        acc[i][1] = _mm512_loadu_ps(C + i * NR + 16);
        acc[i][2] = _mm512_loadu_ps(C + i * NR + 32);
    }
    for (uint32_t kp = 0; kp < kp_total; ++kp) {
        const uint32_t* pk = P_pairs + static_cast<std::size_t>(kp) * NR;
        const __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(pk +  0));
        const __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(pk + 16));
        const __m512bh b2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(pk + 32));
        for (int i = 0; i < MR; ++i) {
            const __m512bh va = reinterpret_cast<__m512bh>(
                _mm512_set1_epi32(static_cast<int>(A_pairs[static_cast<std::size_t>(i) * lda_pairs + kp])));
            acc[i][0] = _mm512_dpbf16_ps(acc[i][0], va, b0);
            acc[i][1] = _mm512_dpbf16_ps(acc[i][1], va, b1);
            acc[i][2] = _mm512_dpbf16_ps(acc[i][2], va, b2);
        }
    }
    for (int i = 0; i < MR; ++i) {
        _mm512_storeu_ps(C + i * NR +  0, acc[i][0]);
        _mm512_storeu_ps(C + i * NR + 16, acc[i][1]);
        _mm512_storeu_ps(C + i * NR + 32, acc[i][2]);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void run_panel_48_bf16_avx512(const uint32_t* A_pairs, uint32_t M, uint32_t lda_pairs,
                              const uint32_t* P_pairs, uint32_t kp_total, float* C_tile) noexcept {
    constexpr uint32_t NR = 48;
    uint32_t m = 0;
    for (; m + 8 <= M; m += 8) {
        microkernel_48_bf16_avx512<8>(A_pairs + static_cast<std::size_t>(m) * lda_pairs, lda_pairs,
                                      P_pairs, kp_total, C_tile + static_cast<std::size_t>(m) * NR);
    }
    const uint32_t rem = M - m;
    const uint32_t* Am = A_pairs + static_cast<std::size_t>(m) * lda_pairs;
    float* Cm = C_tile + static_cast<std::size_t>(m) * NR;
    switch (rem) {
        case 7: microkernel_48_bf16_avx512<7>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 6: microkernel_48_bf16_avx512<6>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 5: microkernel_48_bf16_avx512<5>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 4: microkernel_48_bf16_avx512<4>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 3: microkernel_48_bf16_avx512<3>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 2: microkernel_48_bf16_avx512<2>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 1: microkernel_48_bf16_avx512<1>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        default: break;
    }
}
template <int MR>
__attribute__((target("avx2,fma")))
void microkernel_16_avx2(const float* A, uint32_t lda, const float* P, uint32_t kc, float* C) noexcept {
    constexpr uint32_t NR = 16;
    __m256 acc[MR][2];
    for (int i = 0; i < MR; ++i) {
        acc[i][0] = _mm256_loadu_ps(C + i * NR + 0);
        acc[i][1] = _mm256_loadu_ps(C + i * NR + 8);
    }
    for (uint32_t k = 0; k < kc; ++k) {
        const float* pk = P + static_cast<std::size_t>(k) * NR;
        const __m256 b0 = _mm256_loadu_ps(pk + 0);
        const __m256 b1 = _mm256_loadu_ps(pk + 8);
        for (int i = 0; i < MR; ++i) {
            const __m256 va = _mm256_set1_ps(A[static_cast<std::size_t>(i) * lda + k]);
            acc[i][0] = _mm256_fmadd_ps(va, b0, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(va, b1, acc[i][1]);
        }
    }
    for (int i = 0; i < MR; ++i) {
        _mm256_storeu_ps(C + i * NR + 0, acc[i][0]);
        _mm256_storeu_ps(C + i * NR + 8, acc[i][1]);
    }
}

__attribute__((target("avx2,fma")))
void pack_panel_16_avx2(const float* tmp_rows, uint32_t kc, float* packed) noexcept {
    constexpr uint32_t NR = 16;
    uint32_t k = 0;
    for (; k + 8 <= kc; k += 8) {
        for (uint32_t c_blk = 0; c_blk < 16; c_blk += 8) {
            __m256 r0 = _mm256_loadu_ps(tmp_rows + (c_blk + 0) * kc + k);
            __m256 r1 = _mm256_loadu_ps(tmp_rows + (c_blk + 1) * kc + k);
            __m256 r2 = _mm256_loadu_ps(tmp_rows + (c_blk + 2) * kc + k);
            __m256 r3 = _mm256_loadu_ps(tmp_rows + (c_blk + 3) * kc + k);
            __m256 r4 = _mm256_loadu_ps(tmp_rows + (c_blk + 4) * kc + k);
            __m256 r5 = _mm256_loadu_ps(tmp_rows + (c_blk + 5) * kc + k);
            __m256 r6 = _mm256_loadu_ps(tmp_rows + (c_blk + 6) * kc + k);
            __m256 r7 = _mm256_loadu_ps(tmp_rows + (c_blk + 7) * kc + k);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
            _mm256_storeu_ps(packed + (k + 0) * NR + c_blk, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(packed + (k + 1) * NR + c_blk, _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(packed + (k + 2) * NR + c_blk, _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(packed + (k + 3) * NR + c_blk, _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(packed + (k + 4) * NR + c_blk, _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(packed + (k + 5) * NR + c_blk, _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(packed + (k + 6) * NR + c_blk, _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(packed + (k + 7) * NR + c_blk, _mm256_permute2f128_ps(s3, s7, 0x31));
        }
    }
    for (; k < kc; ++k) {
        for (uint32_t cc = 0; cc < NR; ++cc) {
            packed[static_cast<std::size_t>(k) * NR + cc] = tmp_rows[static_cast<std::size_t>(cc) * kc + k];
        }
    }
}

__attribute__((target("avx2,fma")))
void run_panel_16_avx2(const float* A, uint32_t M, uint32_t lda,
                       const float* P, uint32_t kc, float* C_tile) noexcept {
    constexpr uint32_t NR = 16;
    uint32_t m = 0;
    for (; m + 6 <= M; m += 6) {
        microkernel_16_avx2<6>(A + static_cast<std::size_t>(m) * lda, lda, P, kc, C_tile + static_cast<std::size_t>(m) * NR);
    }
    const uint32_t rem = M - m;
    const float* Am = A + static_cast<std::size_t>(m) * lda;
    float* Cm = C_tile + static_cast<std::size_t>(m) * NR;
    switch (rem) {
        case 5: microkernel_16_avx2<5>(Am, lda, P, kc, Cm); break;
        case 4: microkernel_16_avx2<4>(Am, lda, P, kc, Cm); break;
        case 3: microkernel_16_avx2<3>(Am, lda, P, kc, Cm); break;
        case 2: microkernel_16_avx2<2>(Am, lda, P, kc, Cm); break;
        case 1: microkernel_16_avx2<1>(Am, lda, P, kc, Cm); break;
        default: break;
    }
}
#endif

static void dequantize_row_slice(DType dt, const uint8_t* row_base, uint32_t full_k,
                                 uint32_t k0, float* dst, uint32_t kc) noexcept {
    if (dt == DType::MXFP8) {
        dequantize_mxfp8_planar_row(row_base + k0, row_base + full_k + (k0 >> 5), dst, kc);
        return;
    }
    if (dt == DType::NVFP4_SPLIT) {
        dequantize_nvfp4_planar_row(row_base + (k0 >> 1), row_base + (full_k >> 1) + (k0 >> 4), 1.0f, dst, kc);
        return;
    }
    const std::size_t blk_el = dtype_block_elements(dt);
    const std::size_t blk_sz = dtype_block_bytes(dt);
    const std::size_t byte_off = (static_cast<std::size_t>(k0) / blk_el) * blk_sz;
    dequantize_row(dt, row_base + byte_off, dst, kc);
}

#if SI_X86_64
static inline bool is_q8_1_4x4_dtype(DType dt, uint32_t K) noexcept {
    return dtype_supports_q8_1_4x4(dt, K);
}

static inline void vec_dot_q8_1_4x4_dispatch(DType dt, const BlockQ8_1* const a_ptrs[4], uint32_t mc,
                                             const void* r0, const void* r1,
                                             const void* r2, const void* r3,
                                             uint32_t K, float d4x4[4][4]) noexcept {
    (void)vec_dot_q8_1_quant_4x4_simd(dt, a_ptrs, mc, r0, r1, r2, r3, K, d4x4);
}
#endif

namespace {

template <uint32_t W>
inline void store_gemm_vec(float* dst, const float* src, float alpha, float beta) noexcept {
    if (beta == 0.0f) {
        for (uint32_t u = 0u; u < W; ++u) dst[u] = alpha * src[u];
    } else {
        for (uint32_t u = 0u; u < W; ++u) dst[u] = alpha * src[u] + beta * dst[u];
    }
}

inline void store_gemm_row(float* dst, const float* src, uint32_t cols, float alpha, float beta) noexcept {
    if (beta == 0.0f) {
        if (alpha == 1.0f) {
            std::memcpy(dst, src, static_cast<std::size_t>(cols) * sizeof(float));
        } else {
            for (uint32_t cc = 0u; cc < cols; ++cc) dst[cc] = alpha * src[cc];
        }
    } else {
        for (uint32_t cc = 0u; cc < cols; ++cc) dst[cc] = alpha * src[cc] + beta * dst[cc];
    }
}

struct CpuGemmAPreqCache {
    struct alignas(32) BlockQ8_0Qs { int8_t qs[32]; };
    struct BlockQ8_0Ds { float d; float neg128_s; };

    const float* a_ptr = nullptr;
    uint32_t M = 0u;
    uint32_t K = 0u;
    bool q8_valid = false;
    bool bm_valid = false;
    bool bf16_valid = false;
    bool w8a8_valid = false;
    W8A8ActMode w8a8_mode = W8A8ActMode::None;
    uint32_t w8a8_policy_id = 0u;
    uint32_t w8a8_static_bits = 0u;

    std::vector<BlockQ8_1> a_q8;
    std::vector<BlockQ8_0Qs> a_bm_qs;
    std::vector<BlockQ8_0Ds> a_bm_ds;
    std::vector<uint32_t> a_bf16;
    std::vector<int8_t> a_w8a8_i8;
    std::vector<float> a_w8a8_scales;
    std::vector<int32_t> a_w8a8_sums;

    void invalidate() noexcept {
        q8_valid = false;
        bm_valid = false;
        bf16_valid = false;
        w8a8_valid = false;
    }

    struct W8A8QuantA {
        const int8_t* i8;
        const float* scales;
        const int32_t* sums;
    };

    W8A8QuantA ensure_w8a8(ThreadPool& pool, const float* a, uint32_t m, uint32_t k,
                           W8A8ActMode mode, float static_scale, uint32_t policy_id,
                           uint32_t max_threads) {
        uint32_t sbits = 0u;
        std::memcpy(&sbits, &static_scale, sizeof(sbits));
        const std::size_t need = static_cast<std::size_t>(m) * k;
        if (a_w8a8_i8.size() < need) a_w8a8_i8.resize(need);
        if (a_w8a8_scales.size() < m) a_w8a8_scales.resize(m);
        if (a_w8a8_sums.size() < m) a_w8a8_sums.resize(m);

        const bool hit = w8a8_valid && w8a8_mode == mode &&
                         w8a8_policy_id == policy_id && w8a8_static_bits == sbits;
        if (!hit) {
            int8_t* const dst_q = a_w8a8_i8.data();
            float* const dst_s = a_w8a8_scales.data();
            int32_t* const dst_sum = a_w8a8_sums.data();
            auto quant_rows = [&](std::size_t mb, std::size_t me) {
                for (std::size_t r = mb; r < me; ++r) {
                    const float* ar = a + r * k;
                    int8_t* qr = dst_q + r * k;
                    float sc = 0.0f;
                    float inv_s = 0.0f;
                    if (mode == W8A8ActMode::StaticPerTensor) {
                        sc = static_scale;
                        inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    } else {
                        float amax = 0.0f;
                        for (uint32_t c = 0u; c < k; ++c) {
                            const float v = std::fabs(ar[c]);
                            if (v > amax) amax = v;
                        }
                        if (amax > 0.0f) {
                            sc = amax / 127.0f;
                            inv_s = 127.0f / amax;
                        }
                    }
                    int32_t rsum = 0;
                    if (inv_s == 0.0f) {
                        std::memset(qr, 0, k);
                    } else {
                        for (uint32_t c = 0u; c < k; ++c) {
                            const int q = std::clamp<int>(
                                static_cast<int>(std::nearbyintf(ar[c] * inv_s)), -127, 127);
                            qr[c] = static_cast<int8_t>(q);
                            rsum += q;
                        }
                    }
                    dst_s[r] = sc;
                    dst_sum[r] = rsum;
                }
            };
            if (m >= 4u && static_cast<std::size_t>(m) * k >= 32768u) {
                pool.parallel_for_capped(m, max_threads, quant_rows);
            } else {
                quant_rows(0u, m);
            }
            w8a8_valid = true;
            w8a8_mode = mode;
            w8a8_policy_id = policy_id;
            w8a8_static_bits = sbits;
        }
        return {a_w8a8_i8.data(), a_w8a8_scales.data(), a_w8a8_sums.data()};
    }

    bool matches(const float* a, uint32_t m, uint32_t k) const noexcept {
        return a_ptr == a && M == m && K == k;
    }

    BlockQ8_1* ensure_q8(ThreadPool& pool, const float* a, uint32_t m, uint32_t k,
                         uint32_t max_threads, bool allow_parallel) {
        const uint32_t nb_q8 = k >> 5u;
        const std::size_t need_q8 = static_cast<std::size_t>(m) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        BlockQ8_1* const ptr = a_q8.data();
        if (!q8_valid) {
            if (allow_parallel && m >= 4u) {
                pool.parallel_for_capped(m, max_threads, [&](std::size_t m_b, std::size_t m_e) {
                    for (std::size_t i = m_b; i < m_e; ++i) {
                        quantize_row_q8_1(a + i * k, ptr + i * nb_q8, k);
                    }
                });
            } else {
                for (uint32_t i = 0u; i < m; ++i) {
                    quantize_row_q8_1(a + static_cast<std::size_t>(i) * k,
                                      ptr + static_cast<std::size_t>(i) * nb_q8, k);
                }
            }
            q8_valid = true;
            bm_valid = false;
        }
        return ptr;
    }

    std::pair<const int8_t*, const float*> ensure_q8_bm(ThreadPool& pool, const BlockQ8_1* a_q8_ptr,
                                                        uint32_t m, uint32_t nb_q8, uint32_t max_threads) {
        const std::size_t need_q8 = static_cast<std::size_t>(m) * nb_q8;
        if (a_bm_qs.size() < need_q8) a_bm_qs.resize(need_q8);
        if (a_bm_ds.size() < need_q8) a_bm_ds.resize(need_q8);
        auto* qs_mut = a_bm_qs.data();
        auto* ds_mut = a_bm_ds.data();
        if (!bm_valid) {
            auto pack_blk_range = [&](std::size_t b_beg, std::size_t b_end) {
                for (std::size_t b = b_beg; b < b_end; ++b) {
                    const std::size_t dst_base = b * m;
                    for (uint32_t i = 0u; i < m; ++i) {
                        const BlockQ8_1& src = a_q8_ptr[static_cast<std::size_t>(i) * nb_q8 + b];
                        std::memcpy(qs_mut[dst_base + i].qs, src.qs, 32u);
                        ds_mut[dst_base + i] = {src.d, -128.0f * src.s};
                    }
                }
            };
            if (need_q8 >= 1024u) pool.parallel_for_capped(nb_q8, max_threads, pack_blk_range);
            else pack_blk_range(0u, nb_q8);
            bm_valid = true;
        }
        return {reinterpret_cast<const int8_t*>(qs_mut), reinterpret_cast<const float*>(ds_mut)};
    }

#if SI_X86_64
    const uint32_t* ensure_bf16(ThreadPool& pool, const float* a, uint32_t m, uint32_t k,
                                uint32_t max_threads) {
        const uint32_t k_pairs = k >> 1u;
        const std::size_t need_a = static_cast<std::size_t>(m) * k_pairs;
        if (a_bf16.size() < need_a) a_bf16.resize(need_a);
        if (!bf16_valid) {
            uint32_t* const dst_bf16 = a_bf16.data();
            if (static_cast<std::size_t>(m) * k >= 262144u) {
                pool.parallel_for_capped(m, max_threads, [&](std::size_t m_b, std::size_t m_e) {
                    for (std::size_t row = m_b; row < m_e; ++row) {
                        f32_to_bf16_pairs_avx512(a + row * k, dst_bf16 + row * k_pairs, k);
                    }
                });
            } else {
                for (uint32_t row = 0u; row < m; ++row) {
                    f32_to_bf16_pairs_avx512(a + static_cast<std::size_t>(row) * k,
                                             dst_bf16 + static_cast<std::size_t>(row) * k_pairs, k);
                }
            }
            bf16_valid = true;
        }
        return a_bf16.data();
    }
#endif
};

CpuGemmAPreqCache& cpu_gemm_a_cache() noexcept {
    static thread_local CpuGemmAPreqCache cache;
    return cache;
}

#if SI_X86_64

// Unified zero-alloc 4x4 Q8_1 x (NVFP4 / NVFP4_SPLIT / MXFP4 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ*) VNNI / AVX2 tiled GEMM.
// For NVFP4 / NVFP4_SPLIT, defaults to fused 15-bit dual-plane native integer (W4A15_I8: q_hi + q_lo),
// unpacking each 4-row NVFP4 weight tile ONCE in SIMD registers and reusing across both planes!
bool try_gemm_quant_4x4_q8(ThreadPool& pool, const CpuFeatures& features,
                           CpuGemmAPreqCache& a_cache,
                           const float* a, const uint8_t* b_bytes, float* c,
                           const GemmParams& p, std::size_t row_bytes, std::size_t out_ldc,
                           const QsPolicy& qs_policy) {
    const bool is_fp4_4x4 =
        ((p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT) && (p.K & 63u) == 0u) ||
        (p.b_dtype == DType::MXFP4 && (p.K & 31u) == 0u);
    const bool is_ggml_4x4 =
        ((p.b_dtype == DType::Q8_0 && (p.K & 31u) == 0u) ||
         (p.b_dtype == DType::Q4_K && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::IQ2_XXS && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::IQ2_XS && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::IQ2_S && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::IQ3_XXS && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::IQ4_XS && (p.K & 255u) == 0u) ||
         (p.b_dtype == DType::Q5_K && (p.K & 255u) == 0u && p.M <= 8u) ||
         (p.b_dtype == DType::Q6_K && (p.K & 255u) == 0u && p.M <= 8u)) &&
        ((p.M >= 2u && p.M <= 3u) ||
         (features.simd == SimdLevel::Avx2Fma && p.M >= 2u && (features.has_avx_vnni || p.M <= 8u)));
    const bool is_nvfp4_avx512_vnni =
        (p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT) &&
        (p.K & 63u) == 0u && features.has_avx512_vnni &&
        (!features.has_avx512_bf16 || p.M <= 32u);
    if (!(((is_fp4_4x4 && (features.simd == SimdLevel::Avx2Fma || p.M < 4u || is_nvfp4_avx512_vnni)) || is_ggml_4x4) &&
          p.K >= 256u && p.N >= 32u)) {
        return false;
    }

    const uint32_t nb_q8 = p.K >> 5u;
    const uint32_t qs_planes = qs_resolve_i8_planes(qs_policy, p.M, p.qs_role, p.N, p.qs_act_levels);
    const bool use_nvfp4_dual_15b =
        (p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT) &&
        cpu_nvfp4_hi_prec_enabled() && (qs_planes >= 2u);
    const uint32_t eff_M = use_nvfp4_dual_15b ? (p.M * 2u) : p.M;
    thread_local std::vector<BlockQ8_1> a_q8_dual;
    const BlockQ8_1* a_q8_ptr = nullptr;
    if (use_nvfp4_dual_15b) {
        const std::size_t need_blks = static_cast<std::size_t>(eff_M) * nb_q8;
        if (a_q8_dual.size() < need_blks) a_q8_dual.resize(need_blks);
        BlockQ8_1* dst_mut = a_q8_dual.data();
        auto q_dual_rows = [&](std::size_t r_beg, std::size_t r_end) {
            for (std::size_t i = r_beg; i < r_end; ++i) {
                quantize_row_q8_1_dual_15bit(
                    a + i * p.K,
                    dst_mut + (2u * i + 0u) * nb_q8,
                    dst_mut + (2u * i + 1u) * nb_q8,
                    p.K);
            }
        };
        if (p.M >= 4u && static_cast<std::size_t>(p.M) * nb_q8 >= 512u) {
            pool.parallel_for_capped(p.M, p.max_threads, q_dual_rows);
        } else {
            q_dual_rows(0u, p.M);
        }
        a_q8_ptr = dst_mut;
    } else {
        a_q8_ptr = a_cache.ensure_q8(pool, a, p.M, p.K, p.max_threads, true);
    }
    const bool use_q8_mx4 = (p.b_dtype == DType::Q8_0 && p.M >= 8u);
    const bool use_nvfp4_mx4_packed = is_nvfp4_avx512_vnni && (eff_M >= 2u);
    struct alignas(64) BlockNvQs64 { int8_t qs[64]; };
    struct alignas(32) BlockNvMeta64 { float d[4]; int32_t bias[4]; };
    thread_local std::vector<BlockNvQs64> a_nv_qs;
    thread_local std::vector<BlockNvMeta64> a_nv_meta;
    const int8_t* a_qs_ptr = nullptr;
    const float*  a_ds_ptr = nullptr;
    if (use_nvfp4_mx4_packed) {
        const uint32_t nb64 = p.K >> 6u;
        const std::size_t need_nv = static_cast<std::size_t>(eff_M) * nb64;
        if (a_nv_qs.size() < need_nv) a_nv_qs.resize(need_nv);
        if (a_nv_meta.size() < need_nv) a_nv_meta.resize(need_nv);
        BlockNvQs64* qs_mut = a_nv_qs.data();
        BlockNvMeta64* mt_mut = a_nv_meta.data();
        auto pack_nv_range = [&](std::size_t b_beg, std::size_t b_end) {
            for (std::size_t b = b_beg; b < b_end; ++b) {
                const std::size_t dst_base = b * eff_M;
                for (uint32_t i = 0u; i < eff_M; ++i) {
                    const BlockQ8_1& aq0 = a_q8_ptr[static_cast<std::size_t>(i) * nb_q8 + b * 2u + 0u];
                    const BlockQ8_1& aq1 = a_q8_ptr[static_cast<std::size_t>(i) * nb_q8 + b * 2u + 1u];
                    int8_t* dq = qs_mut[dst_base + i].qs;
                    std::memcpy(dq +  0u, aq0.qs +  0u, 16u);
                    std::memcpy(dq + 16u, aq1.qs +  0u, 16u);
                    std::memcpy(dq + 32u, aq0.qs + 16u, 16u);
                    std::memcpy(dq + 48u, aq1.qs + 16u, 16u);
                    BlockNvMeta64& dm = mt_mut[dst_base + i];
                    dm.d[0] = aq0.d; dm.d[1] = aq1.d; dm.d[2] = aq0.d; dm.d[3] = aq1.d;
                    dm.bias[0] = 12 * aq0.sum_q0; dm.bias[1] = 12 * aq1.sum_q0;
                    dm.bias[2] = 12 * aq0.sum_q1; dm.bias[3] = 12 * aq1.sum_q1;
                }
            }
        };
        if (need_nv >= 1024u) pool.parallel_for_capped(nb64, p.max_threads, pack_nv_range);
        else pack_nv_range(0u, nb64);
        a_qs_ptr = reinterpret_cast<const int8_t*>(qs_mut);
        a_ds_ptr = reinterpret_cast<const float*>(mt_mut);
    } else if (use_q8_mx4) {
        std::tie(a_qs_ptr, a_ds_ptr) = a_cache.ensure_q8_bm(pool, a_q8_ptr, p.M, nb_q8, p.max_threads);
    }

    const std::size_t n_groups = (p.N + 3u) >> 2u;
    pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_begin, std::size_t g_end) {
        const std::size_t n_begin = g_begin << 2u;
        const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2u);
        std::size_t j = n_begin;
        if (use_q8_mx4) {
            for (; j + 4u <= n_end; j += 4u) {
                if (j + 8u < n_end) {
                    __builtin_prefetch(b_bytes + (j + 4u) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 6u) * row_bytes, 0, 1);
                }
                const uint8_t* r0 = b_bytes + (j + 0u) * row_bytes;
                const uint8_t* r1 = b_bytes + (j + 1u) * row_bytes;
                const uint8_t* r2 = b_bytes + (j + 2u) * row_bytes;
                const uint8_t* r3 = b_bytes + (j + 3u) * row_bytes;
                for (uint32_t i0 = 0u; i0 < p.M; i0 += 32u) {
                    const uint32_t mc = std::min<uint32_t>(32u, p.M - i0);
                    float dmx4[32][4];
                    vec_dot_q8_0_q8_1_mx4_packed(a_qs_ptr + static_cast<std::size_t>(i0) * 32u,
                                                 a_ds_ptr + static_cast<std::size_t>(i0) * 2u,
                                                 p.M, mc, r0, r1, r2, r3, p.K, dmx4);
                    for (uint32_t m = 0u; m < mc; ++m) {
                        store_gemm_vec<4u>(c + static_cast<std::size_t>(i0 + m) * out_ldc + p.c_col_offset + j,
                                           dmx4[m], p.alpha, p.beta);
                    }
                }
            }
        }
        if (use_nvfp4_mx4_packed) {
            const bool is_split = (p.b_dtype == DType::NVFP4_SPLIT);
            for (; j + 4u <= n_end; j += 4u) {
                if (j + 8u < n_end) {
                    __builtin_prefetch(b_bytes + (j + 4u) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 6u) * row_bytes, 0, 1);
                }
                const uint8_t* r0 = b_bytes + (j + 0u) * row_bytes;
                const uint8_t* r1 = b_bytes + (j + 1u) * row_bytes;
                const uint8_t* r2 = b_bytes + (j + 2u) * row_bytes;
                const uint8_t* r3 = b_bytes + (j + 3u) * row_bytes;
                for (uint32_t i0 = 0u; i0 < eff_M; i0 += 12u) {
                    const uint32_t mc = std::min<uint32_t>(12u, eff_M - i0);
                    float dmx4[12][4];
                    vec_dot_nvfp4_q8_1_mx4_packed(a_qs_ptr + static_cast<std::size_t>(i0) * 64u,
                                                  a_ds_ptr + static_cast<std::size_t>(i0) * 8u,
                                                  eff_M, mc, is_split, r0, r1, r2, r3, p.K, dmx4);
                    if (use_nvfp4_dual_15b) {
                        const uint32_t tok0 = i0 >> 1u;
                        const uint32_t tc = mc >> 1u;
                        for (uint32_t m = 0u; m < tc; ++m) {
                            float sum4[4] = {
                                dmx4[2u * m][0] + dmx4[2u * m + 1u][0],
                                dmx4[2u * m][1] + dmx4[2u * m + 1u][1],
                                dmx4[2u * m][2] + dmx4[2u * m + 1u][2],
                                dmx4[2u * m][3] + dmx4[2u * m + 1u][3]
                            };
                            store_gemm_vec<4u>(c + static_cast<std::size_t>(tok0 + m) * out_ldc + p.c_col_offset + j,
                                               sum4, p.alpha, p.beta);
                        }
                    } else {
                        for (uint32_t m = 0u; m < mc; ++m) {
                            store_gemm_vec<4u>(c + static_cast<std::size_t>(i0 + m) * out_ldc + p.c_col_offset + j,
                                               dmx4[m], p.alpha, p.beta);
                        }
                    }
                }
            }
        }
        const uint32_t mb_tile_raw = std::max<uint32_t>(4u, q8_1_mx4_max_m(p.b_dtype, p.K));
        const uint32_t mb_tile = use_nvfp4_dual_15b ? (mb_tile_raw & ~1u) : mb_tile_raw;
        for (; j + 4u <= n_end; j += 4u) {
            if (j + 8u < n_end) {
                __builtin_prefetch(b_bytes + (j + 4u) * row_bytes, 0, 1);
                __builtin_prefetch(b_bytes + (j + 6u) * row_bytes, 0, 1);
            }
            const uint8_t* r0 = b_bytes + (j + 0u) * row_bytes;
            const uint8_t* r1 = b_bytes + (j + 1u) * row_bytes;
            const uint8_t* r2 = b_bytes + (j + 2u) * row_bytes;
            const uint8_t* r3 = b_bytes + (j + 3u) * row_bytes;
            for (uint32_t i0 = 0u; i0 < eff_M; i0 += mb_tile) {
                const uint32_t mc = std::min<uint32_t>(mb_tile, eff_M - i0);
                const BlockQ8_1* a_ptrs[16];
                for (uint32_t m = 0u; m < mc; ++m) {
                    a_ptrs[m] = a_q8_ptr + static_cast<std::size_t>(i0 + m) * nb_q8;
                }
                float dmx4[16][4];
                (void)vec_dot_q8_1_quant_mx4_simd(p.b_dtype, a_ptrs, mc, r0, r1, r2, r3, p.K, dmx4);
                if (use_nvfp4_dual_15b) {
                    const uint32_t tok0 = i0 >> 1u;
                    const uint32_t tc = mc >> 1u;
                    for (uint32_t m = 0u; m < tc; ++m) {
                        float sum4[4] = {
                            dmx4[2u * m][0] + dmx4[2u * m + 1u][0],
                            dmx4[2u * m][1] + dmx4[2u * m + 1u][1],
                            dmx4[2u * m][2] + dmx4[2u * m + 1u][2],
                            dmx4[2u * m][3] + dmx4[2u * m + 1u][3]
                        };
                        store_gemm_vec<4u>(c + static_cast<std::size_t>(tok0 + m) * out_ldc + p.c_col_offset + j,
                                           sum4, p.alpha, p.beta);
                    }
                } else {
                    for (uint32_t m = 0u; m < mc; ++m) {
                        store_gemm_vec<4u>(c + static_cast<std::size_t>(i0 + m) * out_ldc + p.c_col_offset + j,
                                           dmx4[m], p.alpha, p.beta);
                    }
                }
            }
        }
        for (; j < n_end; ++j) {
            const uint8_t* brow = b_bytes + j * row_bytes;
            for (uint32_t i = 0u; i < p.M; ++i) {
                float dot_val = 0.0f;
                if (use_nvfp4_dual_15b) {
                    float d_hi = 0.0f, d_lo = 0.0f;
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, a_q8_ptr + static_cast<std::size_t>(2u * i + 0u) * nb_q8, brow, p.K, d_hi);
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, a_q8_ptr + static_cast<std::size_t>(2u * i + 1u) * nb_q8, brow, p.K, d_lo);
                    dot_val = d_hi + d_lo;
                } else {
                    const BlockQ8_1* aq = a_q8_ptr + static_cast<std::size_t>(i) * nb_q8;
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, aq, brow, p.K, dot_val);
                }
                const float prod = p.alpha * dot_val;
                float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
            }
        }
    });
    return true;
}

// Smooth-Radiance libavx 6x16 AVX2+FMA outer-product tiled prefill driver (Intel i7-14700K etc.).
// Skip for BF16/F16 at M <= 16 (zero-pack 2xM streaming hits full DDR5 BW) and MXFP4 at M <= 8.
bool try_gemm_quant_avx2_panel16(ThreadPool& pool, const CpuFeatures& features,
                                 const float* a, const uint8_t* b_bytes, float* c,
                                 const GemmParams& p, std::size_t row_bytes, std::size_t out_ldc) {
    if (features.simd != SimdLevel::Avx2Fma || p.M < 4u || p.K < 256u ||
        ((p.b_dtype == DType::BF16 || p.b_dtype == DType::F16) && p.M <= 16u) ||
        (p.b_dtype == DType::MXFP4 && p.M <= 8u)) {
        return false;
    }
    constexpr uint32_t NR = 16u;
    const uint32_t blk_el = static_cast<uint32_t>(dtype_block_elements(p.b_dtype));
    const uint32_t kc_base = std::max<uint32_t>(blk_el, (512u / blk_el) * blk_el);
    const uint32_t n_panels = (p.N + NR - 1u) / NR;

    pool.parallel_for_capped(n_panels, p.max_threads, [&](std::size_t p_begin, std::size_t p_end) {
        thread_local std::vector<float> tmp_rows;
        thread_local std::vector<float> packed;
        thread_local std::vector<float> c_tile;
        const std::size_t need_p = static_cast<std::size_t>(NR) * kc_base;
        if (tmp_rows.size() < need_p) tmp_rows.resize(need_p);
        if (packed.size() < need_p) packed.resize(need_p);
        const std::size_t need_c = static_cast<std::size_t>(p.M) * NR;
        if (c_tile.size() < need_c) c_tile.resize(need_c);

        for (std::size_t pi = p_begin; pi < p_end; ++pi) {
            const uint32_t n0 = static_cast<uint32_t>(pi) * NR;
            const uint32_t cols = std::min<uint32_t>(NR, p.N - n0);
            std::fill_n(c_tile.data(), need_c, 0.0f);

            for (uint32_t k0 = 0u; k0 < p.K; k0 += kc_base) {
                const uint32_t kc = std::min<uint32_t>(kc_base, p.K - k0);
                for (uint32_t cc = 0u; cc < cols; ++cc) {
                    dequantize_row_slice(p.b_dtype, b_bytes + (n0 + cc) * row_bytes, p.K, k0,
                                         tmp_rows.data() + static_cast<std::size_t>(cc) * kc, kc);
                }
                for (uint32_t cc = cols; cc < NR; ++cc) {
                    std::fill_n(tmp_rows.data() + static_cast<std::size_t>(cc) * kc, kc, 0.0f);
                }
                pack_panel_16_avx2(tmp_rows.data(), kc, packed.data());
                run_panel_16_avx2(a + k0, p.M, p.K, packed.data(), kc, c_tile.data());
            }

            for (uint32_t m = 0u; m < p.M; ++m) {
                store_gemm_row(c + static_cast<std::size_t>(m) * out_ldc + p.c_col_offset + n0,
                               c_tile.data() + static_cast<std::size_t>(m) * NR,
                               cols, p.alpha, p.beta);
            }
        }
    });
    return true;
}

// Smooth-Radiance libavx 8x48 outer-product tiled prefill driver:
// AVX-512_BF16 (_mm512_dpbf16_ps, 32 MACs/cycle) when available, else AVX-512F FMA (16 MACs/cycle).
bool try_gemm_quant_avx512_panel48(ThreadPool& pool, const CpuFeatures& features,
                                   CpuGemmAPreqCache& a_cache,
                                   const float* a, const uint8_t* b_bytes, float* c,
                                   const GemmParams& p, std::size_t row_bytes, std::size_t out_ldc) {
    if (features.simd != SimdLevel::Avx512F || p.M < 4u || p.K < 256u) {
        return false;
    }
    constexpr uint32_t NR = 48u;
    const uint32_t blk_el = static_cast<uint32_t>(dtype_block_elements(p.b_dtype));
    const uint32_t kc_base = std::max<uint32_t>(blk_el, (512u / blk_el) * blk_el);
    const uint32_t n_panels = (p.N + NR - 1u) / NR;
    const bool lowp_weight = (p.b_dtype == DType::BF16 || p.b_dtype == DType::FP8_E4M3 ||
                              p.b_dtype == DType::MXFP4 || p.b_dtype == DType::MXFP8 ||
                              p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT);
    const bool use_bf16 = features.has_avx512_bf16 && (p.K % 32u == 0u) && (kc_base % 32u == 0u) &&
                          (p.M >= 16u || lowp_weight);

    const uint32_t k_pairs = p.K >> 1u;
    const uint32_t* const a_bf16_ptr = use_bf16 ? a_cache.ensure_bf16(pool, a, p.M, p.K, p.max_threads) : nullptr;
    pool.parallel_for_capped(n_panels, p.max_threads, [&](std::size_t p_begin, std::size_t p_end) {
        thread_local std::vector<float> tmp_rows;
        thread_local std::vector<float> packed_f32;
        thread_local std::vector<uint32_t> packed_bf16;
        thread_local std::vector<float> c_tile;
        const std::size_t need_tmp = static_cast<std::size_t>(use_bf16 ? 16u : NR) * kc_base;
        if (tmp_rows.size() < need_tmp) tmp_rows.resize(need_tmp);
        if (use_bf16) {
            const std::size_t need_pb = static_cast<std::size_t>(kc_base >> 1u) * NR;
            if (packed_bf16.size() < need_pb) packed_bf16.resize(need_pb);
        } else {
            const std::size_t need_pf = static_cast<std::size_t>(NR) * kc_base;
            if (packed_f32.size() < need_pf) packed_f32.resize(need_pf);
        }
        const std::size_t need_ct = static_cast<std::size_t>(p.M) * NR;
        if (c_tile.size() < need_ct) c_tile.resize(need_ct);

        for (std::size_t pi = p_begin; pi < p_end; ++pi) {
            const uint32_t n0 = static_cast<uint32_t>(pi) * NR;
            const uint32_t cols = std::min<uint32_t>(NR, p.N - n0);
            std::fill_n(c_tile.data(), need_ct, 0.0f);

            for (uint32_t k0 = 0u; k0 < p.K; k0 += kc_base) {
                const uint32_t kc = std::min<uint32_t>(kc_base, p.K - k0);
                if (use_bf16 && (kc % 32u == 0u)) {
                    // Dequantize & pack 16 rows at a time (fused zero-buffer for NVFP4/NVFP4_SPLIT!)
                    for (uint32_t c0 = 0u; c0 < NR; c0 += 16u) {
                        const uint32_t sub_cols = (c0 < cols) ? std::min<uint32_t>(16u, cols - c0) : 0u;
                        if (p.b_dtype == DType::NVFP4 && (k0 & 63u) == 0u) {
                            dequant_pack_16_nvfp4_bf16_avx512<false>(
                                b_bytes + (n0 + c0) * row_bytes, row_bytes, p.K, k0, kc, sub_cols, c0, packed_bf16.data());
                        } else if (p.b_dtype == DType::NVFP4_SPLIT && (k0 & 31u) == 0u) {
                            dequant_pack_16_nvfp4_bf16_avx512<true>(
                                b_bytes + (n0 + c0) * row_bytes, row_bytes, p.K, k0, kc, sub_cols, c0, packed_bf16.data());
                        } else {
                            for (uint32_t i = 0u; i < sub_cols; ++i) {
                                dequantize_row_slice(p.b_dtype, b_bytes + (n0 + c0 + i) * row_bytes, p.K, k0,
                                                     tmp_rows.data() + static_cast<std::size_t>(i) * kc, kc);
                            }
                            for (uint32_t i = sub_cols; i < 16u; ++i) {
                                std::fill_n(tmp_rows.data() + static_cast<std::size_t>(i) * kc, kc, 0.0f);
                            }
                            pack_subpanel_16_bf16_avx512(tmp_rows.data(), kc, kc, c0, packed_bf16.data());
                        }
                    }
                    run_panel_48_bf16_avx512(a_bf16_ptr + (k0 >> 1u), p.M, k_pairs,
                                             packed_bf16.data(), kc >> 1u, c_tile.data());
                } else {
                    const std::size_t need_full = static_cast<std::size_t>(NR) * kc;
                    if (tmp_rows.size() < need_full) tmp_rows.resize(need_full);
                    if (packed_f32.size() < need_full) packed_f32.resize(need_full);
                    for (uint32_t cc = 0u; cc < cols; ++cc) {
                        dequantize_row_slice(p.b_dtype, b_bytes + (n0 + cc) * row_bytes, p.K, k0,
                                             tmp_rows.data() + static_cast<std::size_t>(cc) * kc, kc);
                    }
                    for (uint32_t cc = cols; cc < NR; ++cc) {
                        std::fill_n(tmp_rows.data() + static_cast<std::size_t>(cc) * kc, kc, 0.0f);
                    }
                    pack_panel_48_avx512(tmp_rows.data(), kc, kc, packed_f32.data());
                    run_panel_48_avx512(a + k0, p.M, p.K, packed_f32.data(), kc, c_tile.data());
                }
            }

            for (uint32_t m = 0u; m < p.M; ++m) {
                store_gemm_row(c + static_cast<std::size_t>(m) * out_ldc + p.c_col_offset + n0,
                               c_tile.data() + static_cast<std::size_t>(m) * NR,
                               cols, p.alpha, p.beta);
            }
        }
    });
    return true;
}

// High-bandwidth BF16 / F16 streaming path: 2xM multi-token (M >= 2) or 4-row streaming (M == 1).
bool try_gemm_quant_dt16_stream(ThreadPool& pool, const float* a, const uint8_t* b_bytes, float* c,
                                const GemmParams& p, std::size_t row_bytes, std::size_t out_ldc) {
    if (!((p.b_dtype == DType::BF16 || p.b_dtype == DType::F16) && p.K >= 128u && p.N >= 32u)) {
        return false;
    }
    const bool is_bf16 = (p.b_dtype == DType::BF16);
    if (p.M >= 2u) {
        const std::size_t n_pairs = (p.N + 1u) >> 1u;
        pool.parallel_for_capped(n_pairs, p.max_threads, [&](std::size_t p_begin, std::size_t p_end) {
            const std::size_t n_begin = p_begin << 1u;
            const std::size_t n_end = std::min<std::size_t>(p.N, p_end << 1u);
            std::size_t j = n_begin;
            for (; j + 2u <= n_end; j += 2u) {
                if (j + 4u < n_end) {
                    __builtin_prefetch(b_bytes + (j + 2u) * row_bytes, 0, 1);
                    __builtin_prefetch(b_bytes + (j + 3u) * row_bytes, 0, 1);
                }
                const uint8_t* r0 = b_bytes + (j + 0u) * row_bytes;
                const uint8_t* r1 = b_bytes + (j + 1u) * row_bytes;
                uint32_t i = 0u;
                while (i < p.M) {
                    const uint32_t rem = p.M - i;
                    if (rem >= 2u) {
                        const uint32_t mt = (rem == 7u) ? 4u : std::min<uint32_t>(rem, 6u);
                        const float* a_ptrs[6];
                        float o0[6], o1[6];
                        for (uint32_t t = 0u; t < mt; ++t) {
                            a_ptrs[t] = a + static_cast<std::size_t>(i + t) * p.K;
                        }
                        if (is_bf16) vec_dot_bf16_f32_2xM(a_ptrs, mt, r0, r1, p.K, o0, o1);
                        else         vec_dot_f16_f32_2xM (a_ptrs, mt, r0, r1, p.K, o0, o1);
                        for (uint32_t t = 0u; t < mt; ++t) {
                            const float pair[2] = {o0[t], o1[t]};
                            store_gemm_vec<2u>(c + static_cast<std::size_t>(i + t) * out_ldc + p.c_col_offset + j,
                                               pair, p.alpha, p.beta);
                        }
                        i += mt;
                    } else {
                        const float* arow = a + static_cast<std::size_t>(i) * p.K;
                        const float pair[2] = {
                            vec_dot_quant_f32(p.b_dtype, arow, r0, p.K),
                            vec_dot_quant_f32(p.b_dtype, arow, r1, p.K),
                        };
                        store_gemm_vec<2u>(c + static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j,
                                           pair, p.alpha, p.beta);
                        i += 1u;
                    }
                }
            }
            for (; j < n_end; ++j) {
                const uint8_t* brow = b_bytes + j * row_bytes;
                for (uint32_t i = 0u; i < p.M; ++i) {
                    const float prod = p.alpha * vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, brow, p.K);
                    float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                    dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
                }
            }
        });
        return true;
    }

    const std::size_t n_groups = (p.N + 3u) >> 2u;
    pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_begin, std::size_t g_end) {
        const std::size_t n_begin = g_begin << 2u;
        const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2u);
        std::size_t j = n_begin;
        for (; j + 4u <= n_end; j += 4u) {
            if (j + 8u < n_end) {
                __builtin_prefetch(b_bytes + (j + 4u) * row_bytes, 0, 1);
                __builtin_prefetch(b_bytes + (j + 5u) * row_bytes, 0, 1);
                __builtin_prefetch(b_bytes + (j + 6u) * row_bytes, 0, 1);
                __builtin_prefetch(b_bytes + (j + 7u) * row_bytes, 0, 1);
            }
            float d4[4];
            if (is_bf16) vec_dot_bf16_f32_x4(a, b_bytes + (j + 0u) * row_bytes, b_bytes + (j + 1u) * row_bytes,
                                             b_bytes + (j + 2u) * row_bytes, b_bytes + (j + 3u) * row_bytes, p.K, d4);
            else         vec_dot_f16_f32_x4 (a, b_bytes + (j + 0u) * row_bytes, b_bytes + (j + 1u) * row_bytes,
                                             b_bytes + (j + 2u) * row_bytes, b_bytes + (j + 3u) * row_bytes, p.K, d4);
            store_gemm_vec<4u>(c + p.c_col_offset + j, d4, p.alpha, p.beta);
        }
        for (; j < n_end; ++j) {
            const float prod = p.alpha * vec_dot_quant_f32(p.b_dtype, a, b_bytes + j * row_bytes, p.K);
            float& dst = c[p.c_col_offset + j];
            dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
        }
    });
    return true;
}

template <typename EvalX4, typename Eval1>
void run_blocked_x4(ThreadPool& pool, const uint8_t* b_bytes, float* c,
                    const GemmParams& p, std::size_t row_bytes, std::size_t out_ldc,
                    EvalX4&& eval_x4, Eval1&& eval_1) {
    const std::size_t n_groups = (p.N + 3u) >> 2u;
    pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_begin, std::size_t g_end) {
        const std::size_t n_begin = g_begin << 2u;
        const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2u);
        std::size_t j = n_begin;
        for (; j + 4u <= n_end; j += 4u) {
            if (j + 8u < n_end) {
                __builtin_prefetch(b_bytes + (j + 4u) * row_bytes, 0, 1);
                __builtin_prefetch(b_bytes + (j + 5u) * row_bytes, 0, 1);
                __builtin_prefetch(b_bytes + (j + 6u) * row_bytes, 0, 1);
                __builtin_prefetch(b_bytes + (j + 7u) * row_bytes, 0, 1);
            }
            const uint8_t* r0 = b_bytes + (j + 0u) * row_bytes;
            const uint8_t* r1 = b_bytes + (j + 1u) * row_bytes;
            const uint8_t* r2 = b_bytes + (j + 2u) * row_bytes;
            const uint8_t* r3 = b_bytes + (j + 3u) * row_bytes;
            for (uint32_t i = 0u; i < p.M; ++i) {
                float dots[4];
                eval_x4(i, r0, r1, r2, r3, dots);
                store_gemm_vec<4u>(c + static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j,
                                   dots, p.alpha, p.beta);
            }
        }
        for (; j < n_end; ++j) {
            const uint8_t* brow = b_bytes + j * row_bytes;
            for (uint32_t i = 0u; i < p.M; ++i) {
                const float prod = p.alpha * eval_1(i, brow);
                float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
            }
        }
    });
}

// 4-row blocked decode paths (Q8_1 integer SIMD for GGML quants, F32 streaming for FP4/FP8/DT16).
bool try_gemm_quant_blocked_x4(ThreadPool& pool, const CpuFeatures& features,
                               CpuGemmAPreqCache& a_cache,
                               const float* a, const uint8_t* b_bytes, float* c,
                               const GemmParams& p, std::size_t row_bytes, std::size_t out_ldc) {
    const bool can_simd = (features.has_avx512_vnni || features.simd == SimdLevel::Avx2Fma ||
                           features.simd == SimdLevel::Avx512F);
    if (!can_simd || (p.K % dtype_block_elements(p.b_dtype) != 0u)) {
        return false;
    }
    const bool q8_simd_dtype = (p.b_dtype == DType::Q8_0 || p.b_dtype == DType::Q4_0 ||
                                p.b_dtype == DType::Q4_K || p.b_dtype == DType::Q5_K || p.b_dtype == DType::Q6_K ||
                                p.b_dtype == DType::IQ2_XXS || p.b_dtype == DType::IQ2_XS || p.b_dtype == DType::IQ2_S ||
                                p.b_dtype == DType::IQ3_XXS || p.b_dtype == DType::IQ4_XS);
    if (q8_simd_dtype && p.K >= 256u && p.N >= 32u) {
        const uint32_t nb_q8 = p.K >> 5u;
        const BlockQ8_1* const a_q8_ptr = a_cache.ensure_q8(pool, a, p.M, p.K, p.max_threads, false);
        run_blocked_x4(pool, b_bytes, c, p, row_bytes, out_ldc,
            [&](uint32_t i, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3, float dots[4]) {
                const BlockQ8_1* aq = a_q8_ptr + static_cast<std::size_t>(i) * nb_q8;
                if (!vec_dot_q8_1_quant_x4_simd(p.b_dtype, aq, r0, r1, r2, r3, p.K, dots)) {
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, aq, r0, p.K, dots[0]);
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, aq, r1, p.K, dots[1]);
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, aq, r2, p.K, dots[2]);
                    (void)vec_dot_q8_1_quant_simd(p.b_dtype, aq, r3, p.K, dots[3]);
                }
            },
            [&](uint32_t i, const uint8_t* brow) {
                float dot_val = 0.0f;
                (void)vec_dot_q8_1_quant_simd(p.b_dtype, a_q8_ptr + static_cast<std::size_t>(i) * nb_q8, brow, p.K, dot_val);
                return dot_val;
            });
        return true;
    }

    const bool f32_x4_dtype = (p.b_dtype == DType::MXFP8 || p.b_dtype == DType::NVFP4_SPLIT ||
                               p.b_dtype == DType::NVFP4 || p.b_dtype == DType::BF16 || p.b_dtype == DType::F16);
    if (f32_x4_dtype && p.N >= 16u) {
        run_blocked_x4(pool, b_bytes, c, p, row_bytes, out_ldc,
            [&](uint32_t i, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3, float dots[4]) {
                const float* ar = a + static_cast<std::size_t>(i) * p.K;
                if (!vec_dot_quant_f32_x4(p.b_dtype, ar, r0, r1, r2, r3, p.K, dots)) {
                    dots[0] = vec_dot_quant_f32(p.b_dtype, ar, r0, p.K);
                    dots[1] = vec_dot_quant_f32(p.b_dtype, ar, r1, p.K);
                    dots[2] = vec_dot_quant_f32(p.b_dtype, ar, r2, p.K);
                    dots[3] = vec_dot_quant_f32(p.b_dtype, ar, r3, p.K);
                }
            },
            [&](uint32_t i, const uint8_t* brow) {
                return vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, brow, p.K);
            });
        return true;
    }
    return false;
}
#endif

// ============================================================================
// Stage 2: Native SmoothQuant W8A8 (planar S8[N,K] + F32[N] row scales)
// Single-pass sign-compensated VNNI (AVX512-VNNI / AVX-VNNI), zero-saturation
// AVX2 fallback, and exact scalar INT32 reference oracle.
// ============================================================================
inline int64_t w8a8_dot_scalar_i32(const int8_t* a, const int8_t* b, uint32_t K) noexcept {
    int64_t acc = 0;
    for (uint32_t k = 0u; k < K; ++k) {
        acc += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
    }
    return acc;
}

#if SI_X86_64
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline int32_t hsum_zmm_epi32(__m512i v) noexcept {
    const __m256i lo = _mm512_castsi512_si256(v);
    const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    const __m256i s256 = _mm256_add_epi32(lo, hi);
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
    const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s32);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
void w8a8_dot_6x4_avx512_vnni(const int8_t* const a_ptrs[6], const int32_t a_sums[6], uint32_t mc,
                              const int8_t* b0, const int8_t* b1, const int8_t* b2, const int8_t* b3,
                              uint32_t K, int64_t out[6][4]) noexcept {
    const __m512i x80 = _mm512_set1_epi8(static_cast<char>(0x80u));
    const uint32_t k_vec = K & ~63u;
    int64_t tot[6][4] = {};
    for (uint32_t k0 = 0u; k0 < k_vec; k0 += 32768u) {
        const uint32_t k1 = std::min<uint32_t>(k_vec, k0 + 32768u);
        __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512(), c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
        __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512(), c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
        __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512(), c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
        __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512(), c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();
        __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512(), c42 = _mm512_setzero_si512(), c43 = _mm512_setzero_si512();
        __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512(), c52 = _mm512_setzero_si512(), c53 = _mm512_setzero_si512();
        if (mc == 6u) {
            for (uint32_t k = k0; k < k1; k += 64u) {
                const __m512i vb0 = _mm512_xor_si512(_mm512_loadu_si512(b0 + k), x80);
                const __m512i vb1 = _mm512_xor_si512(_mm512_loadu_si512(b1 + k), x80);
                const __m512i vb2 = _mm512_xor_si512(_mm512_loadu_si512(b2 + k), x80);
                const __m512i vb3 = _mm512_xor_si512(_mm512_loadu_si512(b3 + k), x80);
                const __m512i va0 = _mm512_loadu_si512(a_ptrs[0] + k);
                c00 = _mm512_dpbusd_epi32(c00, vb0, va0); c01 = _mm512_dpbusd_epi32(c01, vb1, va0);
                c02 = _mm512_dpbusd_epi32(c02, vb2, va0); c03 = _mm512_dpbusd_epi32(c03, vb3, va0);
                const __m512i va1 = _mm512_loadu_si512(a_ptrs[1] + k);
                c10 = _mm512_dpbusd_epi32(c10, vb0, va1); c11 = _mm512_dpbusd_epi32(c11, vb1, va1);
                c12 = _mm512_dpbusd_epi32(c12, vb2, va1); c13 = _mm512_dpbusd_epi32(c13, vb3, va1);
                const __m512i va2 = _mm512_loadu_si512(a_ptrs[2] + k);
                c20 = _mm512_dpbusd_epi32(c20, vb0, va2); c21 = _mm512_dpbusd_epi32(c21, vb1, va2);
                c22 = _mm512_dpbusd_epi32(c22, vb2, va2); c23 = _mm512_dpbusd_epi32(c23, vb3, va2);
                const __m512i va3 = _mm512_loadu_si512(a_ptrs[3] + k);
                c30 = _mm512_dpbusd_epi32(c30, vb0, va3); c31 = _mm512_dpbusd_epi32(c31, vb1, va3);
                c32 = _mm512_dpbusd_epi32(c32, vb2, va3); c33 = _mm512_dpbusd_epi32(c33, vb3, va3);
                const __m512i va4 = _mm512_loadu_si512(a_ptrs[4] + k);
                c40 = _mm512_dpbusd_epi32(c40, vb0, va4); c41 = _mm512_dpbusd_epi32(c41, vb1, va4);
                c42 = _mm512_dpbusd_epi32(c42, vb2, va4); c43 = _mm512_dpbusd_epi32(c43, vb3, va4);
                const __m512i va5 = _mm512_loadu_si512(a_ptrs[5] + k);
                c50 = _mm512_dpbusd_epi32(c50, vb0, va5); c51 = _mm512_dpbusd_epi32(c51, vb1, va5);
                c52 = _mm512_dpbusd_epi32(c52, vb2, va5); c53 = _mm512_dpbusd_epi32(c53, vb3, va5);
            }
        } else {
            for (uint32_t k = k0; k < k1; k += 64u) {
                const __m512i vb0 = _mm512_xor_si512(_mm512_loadu_si512(b0 + k), x80);
                const __m512i vb1 = _mm512_xor_si512(_mm512_loadu_si512(b1 + k), x80);
                const __m512i vb2 = _mm512_xor_si512(_mm512_loadu_si512(b2 + k), x80);
                const __m512i vb3 = _mm512_xor_si512(_mm512_loadu_si512(b3 + k), x80);
                const __m512i va0 = _mm512_loadu_si512(a_ptrs[0] + k);
                c00 = _mm512_dpbusd_epi32(c00, vb0, va0); c01 = _mm512_dpbusd_epi32(c01, vb1, va0);
                c02 = _mm512_dpbusd_epi32(c02, vb2, va0); c03 = _mm512_dpbusd_epi32(c03, vb3, va0);
                if (mc > 1u) {
                    const __m512i va1 = _mm512_loadu_si512(a_ptrs[1] + k);
                    c10 = _mm512_dpbusd_epi32(c10, vb0, va1); c11 = _mm512_dpbusd_epi32(c11, vb1, va1);
                    c12 = _mm512_dpbusd_epi32(c12, vb2, va1); c13 = _mm512_dpbusd_epi32(c13, vb3, va1);
                }
                if (mc > 2u) {
                    const __m512i va2 = _mm512_loadu_si512(a_ptrs[2] + k);
                    c20 = _mm512_dpbusd_epi32(c20, vb0, va2); c21 = _mm512_dpbusd_epi32(c21, vb1, va2);
                    c22 = _mm512_dpbusd_epi32(c22, vb2, va2); c23 = _mm512_dpbusd_epi32(c23, vb3, va2);
                }
                if (mc > 3u) {
                    const __m512i va3 = _mm512_loadu_si512(a_ptrs[3] + k);
                    c30 = _mm512_dpbusd_epi32(c30, vb0, va3); c31 = _mm512_dpbusd_epi32(c31, vb1, va3);
                    c32 = _mm512_dpbusd_epi32(c32, vb2, va3); c33 = _mm512_dpbusd_epi32(c33, vb3, va3);
                }
                if (mc > 4u) {
                    const __m512i va4 = _mm512_loadu_si512(a_ptrs[4] + k);
                    c40 = _mm512_dpbusd_epi32(c40, vb0, va4); c41 = _mm512_dpbusd_epi32(c41, vb1, va4);
                    c42 = _mm512_dpbusd_epi32(c42, vb2, va4); c43 = _mm512_dpbusd_epi32(c43, vb3, va4);
                }
            }
        }
        tot[0][0] += hsum_zmm_epi32(c00); tot[0][1] += hsum_zmm_epi32(c01); tot[0][2] += hsum_zmm_epi32(c02); tot[0][3] += hsum_zmm_epi32(c03);
        if (mc > 1u) { tot[1][0] += hsum_zmm_epi32(c10); tot[1][1] += hsum_zmm_epi32(c11); tot[1][2] += hsum_zmm_epi32(c12); tot[1][3] += hsum_zmm_epi32(c13); }
        if (mc > 2u) { tot[2][0] += hsum_zmm_epi32(c20); tot[2][1] += hsum_zmm_epi32(c21); tot[2][2] += hsum_zmm_epi32(c22); tot[2][3] += hsum_zmm_epi32(c23); }
        if (mc > 3u) { tot[3][0] += hsum_zmm_epi32(c30); tot[3][1] += hsum_zmm_epi32(c31); tot[3][2] += hsum_zmm_epi32(c32); tot[3][3] += hsum_zmm_epi32(c33); }
        if (mc > 4u) { tot[4][0] += hsum_zmm_epi32(c40); tot[4][1] += hsum_zmm_epi32(c41); tot[4][2] += hsum_zmm_epi32(c42); tot[4][3] += hsum_zmm_epi32(c43); }
        if (mc > 5u) { tot[5][0] += hsum_zmm_epi32(c50); tot[5][1] += hsum_zmm_epi32(c51); tot[5][2] += hsum_zmm_epi32(c52); tot[5][3] += hsum_zmm_epi32(c53); }
    }
    const int8_t* bs[4] = {b0, b1, b2, b3};
    for (uint32_t m = 0u; m < mc; ++m) {
        int32_t tail_asum = 0;
        for (uint32_t k = k_vec; k < K; ++k) tail_asum += static_cast<int32_t>(a_ptrs[m][k]);
        const int64_t comp = 128LL * static_cast<int64_t>(a_sums[m] - tail_asum);
        for (uint32_t n = 0u; n < 4u; ++n) {
            int64_t tdot = 0;
            for (uint32_t k = k_vec; k < K; ++k) {
                tdot += static_cast<int32_t>(a_ptrs[m][k]) * static_cast<int32_t>(bs[n][k]);
            }
            out[m][n] = tot[m][n] - comp + tdot;
        }
    }
}

__attribute__((target("avx2,fma,avxvnni")))
inline int32_t hsum_ymm_epi32_vnni(__m256i v) noexcept {
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s32);
}

// 3x4 AVX-VNNI register-blocked kernel (12 YMM accumulators out of 16 -> 33% less B traffic on Intel 14700K!)
__attribute__((target("avx2,fma,avxvnni")))
void w8a8_dot_3x4_avx_vnni(const int8_t* const a_ptrs[3], const int32_t a_sums[3], uint32_t mc,
                           const int8_t* b0, const int8_t* b1, const int8_t* b2, const int8_t* b3,
                           uint32_t K, int64_t out[3][4]) noexcept {
    const __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80u));
    const uint32_t k_vec = K & ~31u;
    int64_t tot[3][4] = {};
    for (uint32_t k0 = 0u; k0 < k_vec; k0 += 32768u) {
        const uint32_t k1 = std::min<uint32_t>(k_vec, k0 + 32768u);
        __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256(), c02 = _mm256_setzero_si256(), c03 = _mm256_setzero_si256();
        __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256(), c12 = _mm256_setzero_si256(), c13 = _mm256_setzero_si256();
        __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256(), c22 = _mm256_setzero_si256(), c23 = _mm256_setzero_si256();
        if (mc == 3u) {
            for (uint32_t k = k0; k < k1; k += 32u) {
                const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptrs[0] + k));
                const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptrs[1] + k));
                const __m256i va2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptrs[2] + k));
                const __m256i vb0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + k)), x80);
                c00 = _mm256_dpbusd_avx_epi32(c00, vb0, va0); c10 = _mm256_dpbusd_avx_epi32(c10, vb0, va1); c20 = _mm256_dpbusd_avx_epi32(c20, vb0, va2);
                const __m256i vb1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + k)), x80);
                c01 = _mm256_dpbusd_avx_epi32(c01, vb1, va0); c11 = _mm256_dpbusd_avx_epi32(c11, vb1, va1); c21 = _mm256_dpbusd_avx_epi32(c21, vb1, va2);
                const __m256i vb2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + k)), x80);
                c02 = _mm256_dpbusd_avx_epi32(c02, vb2, va0); c12 = _mm256_dpbusd_avx_epi32(c12, vb2, va1); c22 = _mm256_dpbusd_avx_epi32(c22, vb2, va2);
                const __m256i vb3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + k)), x80);
                c03 = _mm256_dpbusd_avx_epi32(c03, vb3, va0); c13 = _mm256_dpbusd_avx_epi32(c13, vb3, va1); c23 = _mm256_dpbusd_avx_epi32(c23, vb3, va2);
            }
        } else {
            for (uint32_t k = k0; k < k1; k += 32u) {
                const __m256i vb0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + k)), x80);
                const __m256i vb1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + k)), x80);
                const __m256i vb2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + k)), x80);
                const __m256i vb3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + k)), x80);
                const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptrs[0] + k));
                c00 = _mm256_dpbusd_avx_epi32(c00, vb0, va0); c01 = _mm256_dpbusd_avx_epi32(c01, vb1, va0);
                c02 = _mm256_dpbusd_avx_epi32(c02, vb2, va0); c03 = _mm256_dpbusd_avx_epi32(c03, vb3, va0);
                if (mc > 1u) {
                    const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptrs[1] + k));
                    c10 = _mm256_dpbusd_avx_epi32(c10, vb0, va1); c11 = _mm256_dpbusd_avx_epi32(c11, vb1, va1);
                    c12 = _mm256_dpbusd_avx_epi32(c12, vb2, va1); c13 = _mm256_dpbusd_avx_epi32(c13, vb3, va1);
                }
            }
        }
        tot[0][0] += hsum_ymm_epi32_vnni(c00); tot[0][1] += hsum_ymm_epi32_vnni(c01); tot[0][2] += hsum_ymm_epi32_vnni(c02); tot[0][3] += hsum_ymm_epi32_vnni(c03);
        if (mc > 1u) { tot[1][0] += hsum_ymm_epi32_vnni(c10); tot[1][1] += hsum_ymm_epi32_vnni(c11); tot[1][2] += hsum_ymm_epi32_vnni(c12); tot[1][3] += hsum_ymm_epi32_vnni(c13); }
        if (mc > 2u) { tot[2][0] += hsum_ymm_epi32_vnni(c20); tot[2][1] += hsum_ymm_epi32_vnni(c21); tot[2][2] += hsum_ymm_epi32_vnni(c22); tot[2][3] += hsum_ymm_epi32_vnni(c23); }
    }
    const int8_t* bs[4] = {b0, b1, b2, b3};
    for (uint32_t m = 0u; m < mc; ++m) {
        int32_t tail_asum = 0;
        for (uint32_t k = k_vec; k < K; ++k) tail_asum += static_cast<int32_t>(a_ptrs[m][k]);
        const int64_t comp = 128LL * static_cast<int64_t>(a_sums[m] - tail_asum);
        for (uint32_t n = 0u; n < 4u; ++n) {
            int64_t tdot = 0;
            for (uint32_t k = k_vec; k < K; ++k) {
                tdot += static_cast<int32_t>(a_ptrs[m][k]) * static_cast<int32_t>(bs[n][k]);
            }
            out[m][n] = tot[m][n] - comp + tdot;
        }
    }
}

// Zero-saturation exact AVX2 fallback (uses abs(b) in [0,128] * sign(a,b) in [-127,127], max pair sum = 32512 <= 32767).
__attribute__((target("avx2,fma")))
inline int32_t hsum_ymm_epi32_avx2(__m256i v) noexcept {
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s32);
}

__attribute__((target("avx2,fma")))
void w8a8_dot_2x4_avx2(const int8_t* const a_ptrs[2], uint32_t mc,
                       const int8_t* b0, const int8_t* b1, const int8_t* b2, const int8_t* b3,
                       uint32_t K, int64_t out[2][4]) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    const uint32_t k_vec = K & ~31u;
    int64_t tot[2][4] = {};
    for (uint32_t k0 = 0u; k0 < k_vec; k0 += 32768u) {
        const uint32_t k1 = std::min<uint32_t>(k_vec, k0 + 32768u);
        __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256(), c02 = _mm256_setzero_si256(), c03 = _mm256_setzero_si256();
        __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256(), c12 = _mm256_setzero_si256(), c13 = _mm256_setzero_si256();
        for (uint32_t k = k0; k < k1; k += 32u) {
            const __m256i b0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + k));
            const __m256i b1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + k));
            const __m256i b2v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + k));
            const __m256i b3v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + k));
            const __m256i ab0 = _mm256_abs_epi8(b0v), ab1 = _mm256_abs_epi8(b1v);
            const __m256i ab2 = _mm256_abs_epi8(b2v), ab3 = _mm256_abs_epi8(b3v);
            const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptrs[0] + k));
            c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(_mm256_maddubs_epi16(ab0, _mm256_sign_epi8(va0, b0v)), ones));
            c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(_mm256_maddubs_epi16(ab1, _mm256_sign_epi8(va0, b1v)), ones));
            c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(_mm256_maddubs_epi16(ab2, _mm256_sign_epi8(va0, b2v)), ones));
            c03 = _mm256_add_epi32(c03, _mm256_madd_epi16(_mm256_maddubs_epi16(ab3, _mm256_sign_epi8(va0, b3v)), ones));
            if (mc > 1u) {
                const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptrs[1] + k));
                c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(_mm256_maddubs_epi16(ab0, _mm256_sign_epi8(va1, b0v)), ones));
                c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(_mm256_maddubs_epi16(ab1, _mm256_sign_epi8(va1, b1v)), ones));
                c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(_mm256_maddubs_epi16(ab2, _mm256_sign_epi8(va1, b2v)), ones));
                c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(_mm256_maddubs_epi16(ab3, _mm256_sign_epi8(va1, b3v)), ones));
            }
        }
        tot[0][0] += hsum_ymm_epi32_avx2(c00); tot[0][1] += hsum_ymm_epi32_avx2(c01);
        tot[0][2] += hsum_ymm_epi32_avx2(c02); tot[0][3] += hsum_ymm_epi32_avx2(c03);
        if (mc > 1u) {
            tot[1][0] += hsum_ymm_epi32_avx2(c10); tot[1][1] += hsum_ymm_epi32_avx2(c11);
            tot[1][2] += hsum_ymm_epi32_avx2(c12); tot[1][3] += hsum_ymm_epi32_avx2(c13);
        }
    }
    const int8_t* bs[4] = {b0, b1, b2, b3};
    for (uint32_t m = 0u; m < mc; ++m) {
        for (uint32_t n = 0u; n < 4u; ++n) {
            int64_t tdot = 0;
            for (uint32_t k = k_vec; k < K; ++k) {
                tdot += static_cast<int32_t>(a_ptrs[m][k]) * static_cast<int32_t>(bs[n][k]);
            }
            out[m][n] = tot[m][n] + tdot;
        }
    }
}
#endif

void gemm_w8a8_f32(ThreadPool& pool, const CpuFeatures& features,
                   CpuGemmAPreqCache& a_cache,
                   const float* a, const int8_t* b, const float* b_row_scales,
                   float* c, const GemmParams& p, std::size_t out_ldc) {
    const auto qa = a_cache.ensure_w8a8(pool, a, p.M, p.K, p.w8a8_act_mode,
                                        p.a_static_scale, p.a_scale_policy_id, p.max_threads);
    const char* force_env = std::getenv("SI_CPU_W8A8_MODE");
    const bool force_scalar = force_env && std::strcmp(force_env, "scalar") == 0;
    const bool force_avx2   = force_env && std::strcmp(force_env, "avx2") == 0;
    const bool force_vnni256 = force_env && std::strcmp(force_env, "avx_vnni") == 0;

    const bool use_avx512_vnni =
#if SI_X86_64
        !force_scalar && !force_avx2 && !force_vnni256 && features.has_avx512_vnni && p.K >= 64u;
#else
        false;
#endif
    const bool use_avx_vnni =
#if SI_X86_64
        !force_scalar && !force_avx2 && !use_avx512_vnni && features.has_avx_vnni && p.K >= 32u;
#else
        false;
#endif
    const bool use_avx2 =
#if SI_X86_64
        !force_scalar && !use_avx512_vnni && !use_avx_vnni && features.has_avx2 && p.K >= 32u;
#else
        false;
#endif

    const std::size_t n_groups = (p.N + 3u) >> 2u;
    pool.parallel_for_capped(n_groups, p.max_threads, [&](std::size_t g_beg, std::size_t g_end) {
        const std::size_t n_beg = g_beg << 2u;
        const std::size_t n_end = std::min<std::size_t>(p.N, g_end << 2u);
        std::size_t j = n_beg;
        for (; j + 4u <= n_end; j += 4u) {
            const int8_t* b0 = b + (j + 0u) * p.K;
            const int8_t* b1 = b + (j + 1u) * p.K;
            const int8_t* b2 = b + (j + 2u) * p.K;
            const int8_t* b3 = b + (j + 3u) * p.K;
            const float bs0 = b_row_scales[j + 0u];
            const float bs1 = b_row_scales[j + 1u];
            const float bs2 = b_row_scales[j + 2u];
            const float bs3 = b_row_scales[j + 3u];

#if SI_X86_64
            if (use_avx512_vnni) {
                for (uint32_t m0 = 0u; m0 < p.M; m0 += 6u) {
                    const uint32_t mc = std::min<uint32_t>(6u, p.M - m0);
                    const int8_t* ap[6] = {
                        qa.i8 + static_cast<std::size_t>(m0 + 0u) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 1u ? 1u : 0u)) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 2u ? 2u : 0u)) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 3u ? 3u : 0u)) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 4u ? 4u : 0u)) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 5u ? 5u : 0u)) * p.K,
                    };
                    const int32_t asum[6] = {
                        qa.sums[m0 + 0u],
                        qa.sums[m0 + (mc > 1u ? 1u : 0u)],
                        qa.sums[m0 + (mc > 2u ? 2u : 0u)],
                        qa.sums[m0 + (mc > 3u ? 3u : 0u)],
                        qa.sums[m0 + (mc > 4u ? 4u : 0u)],
                        qa.sums[m0 + (mc > 5u ? 5u : 0u)],
                    };
                    int64_t dots[6][4];
                    w8a8_dot_6x4_avx512_vnni(ap, asum, mc, b0, b1, b2, b3, p.K, dots);
                    for (uint32_t dm = 0u; dm < mc; ++dm) {
                        const float as = qa.scales[m0 + dm];
                        const float v4[4] = {
                            as * bs0 * static_cast<float>(dots[dm][0]),
                            as * bs1 * static_cast<float>(dots[dm][1]),
                            as * bs2 * static_cast<float>(dots[dm][2]),
                            as * bs3 * static_cast<float>(dots[dm][3]),
                        };
                        store_gemm_vec<4u>(c + static_cast<std::size_t>(m0 + dm) * out_ldc + p.c_col_offset + j,
                                           v4, p.alpha, p.beta);
                    }
                }
                continue;
            }
            if (use_avx_vnni) {
                for (uint32_t m0 = 0u; m0 < p.M; m0 += 3u) {
                    const uint32_t mc = std::min<uint32_t>(3u, p.M - m0);
                    const int8_t* ap[3] = {
                        qa.i8 + static_cast<std::size_t>(m0 + 0u) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 1u ? 1u : 0u)) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 2u ? 2u : 0u)) * p.K,
                    };
                    const int32_t asum[3] = {
                        qa.sums[m0 + 0u],
                        qa.sums[m0 + (mc > 1u ? 1u : 0u)],
                        qa.sums[m0 + (mc > 2u ? 2u : 0u)],
                    };
                    int64_t dots[3][4];
                    w8a8_dot_3x4_avx_vnni(ap, asum, mc, b0, b1, b2, b3, p.K, dots);
                    for (uint32_t dm = 0u; dm < mc; ++dm) {
                        const float as = qa.scales[m0 + dm];
                        const float v4[4] = {
                            as * bs0 * static_cast<float>(dots[dm][0]),
                            as * bs1 * static_cast<float>(dots[dm][1]),
                            as * bs2 * static_cast<float>(dots[dm][2]),
                            as * bs3 * static_cast<float>(dots[dm][3]),
                        };
                        store_gemm_vec<4u>(c + static_cast<std::size_t>(m0 + dm) * out_ldc + p.c_col_offset + j,
                                           v4, p.alpha, p.beta);
                    }
                }
                continue;
            }
            if (use_avx2) {
                for (uint32_t m0 = 0u; m0 < p.M; m0 += 2u) {
                    const uint32_t mc = std::min<uint32_t>(2u, p.M - m0);
                    const int8_t* ap[2] = {
                        qa.i8 + static_cast<std::size_t>(m0 + 0u) * p.K,
                        qa.i8 + static_cast<std::size_t>(m0 + (mc > 1u ? 1u : 0u)) * p.K,
                    };
                    int64_t dots[2][4];
                    w8a8_dot_2x4_avx2(ap, mc, b0, b1, b2, b3, p.K, dots);
                    for (uint32_t dm = 0u; dm < mc; ++dm) {
                        const float as = qa.scales[m0 + dm];
                        const float v4[4] = {
                            as * bs0 * static_cast<float>(dots[dm][0]),
                            as * bs1 * static_cast<float>(dots[dm][1]),
                            as * bs2 * static_cast<float>(dots[dm][2]),
                            as * bs3 * static_cast<float>(dots[dm][3]),
                        };
                        store_gemm_vec<4u>(c + static_cast<std::size_t>(m0 + dm) * out_ldc + p.c_col_offset + j,
                                           v4, p.alpha, p.beta);
                    }
                }
                continue;
            }
#endif
            for (uint32_t m = 0u; m < p.M; ++m) {
                const int8_t* ar = qa.i8 + static_cast<std::size_t>(m) * p.K;
                const float as = qa.scales[m];
                const float v4[4] = {
                    as * bs0 * static_cast<float>(w8a8_dot_scalar_i32(ar, b0, p.K)),
                    as * bs1 * static_cast<float>(w8a8_dot_scalar_i32(ar, b1, p.K)),
                    as * bs2 * static_cast<float>(w8a8_dot_scalar_i32(ar, b2, p.K)),
                    as * bs3 * static_cast<float>(w8a8_dot_scalar_i32(ar, b3, p.K)),
                };
                store_gemm_vec<4u>(c + static_cast<std::size_t>(m) * out_ldc + p.c_col_offset + j,
                                   v4, p.alpha, p.beta);
            }
        }
        for (; j < n_end; ++j) {
            const int8_t* brow = b + j * p.K;
            const float bs = b_row_scales[j];
            for (uint32_t m = 0u; m < p.M; ++m) {
                const int8_t* ar = qa.i8 + static_cast<std::size_t>(m) * p.K;
                const float prod = p.alpha * qa.scales[m] * bs *
                                   static_cast<float>(w8a8_dot_scalar_i32(ar, brow, p.K));
                float& dst = c[static_cast<std::size_t>(m) * out_ldc + p.c_col_offset + j];
                dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
            }
        }
    });
}

} // namespace

void invalidate_gemm_a_preq_cache() noexcept {
    cpu_gemm_a_cache().invalidate();
}

void gemm_quant_f32(ThreadPool& pool, const CpuFeatures& features,
                    const float* a, const void* b, float* c, const GemmParams& p,
                    const QsPolicy& qs_policy) {
    if (p.M == 0 || p.N == 0 || p.K == 0) return;
    auto& a_cache = cpu_gemm_a_cache();
    if (!p.reuse_a_preq || !a_cache.matches(a, p.M, p.K)) {
        a_cache.invalidate();
        a_cache.a_ptr = a;
        a_cache.M = p.M;
        a_cache.K = p.K;
    }
    const std::size_t out_ldc = (p.ldc > 0u) ? p.ldc : p.N;
    const auto a_lo = reinterpret_cast<std::uintptr_t>(a);
    const auto a_hi = a_lo + static_cast<std::size_t>(p.M) * p.K * sizeof(float);
    const auto c_lo = reinterpret_cast<std::uintptr_t>(c);
    const auto c_hi = c_lo + static_cast<std::size_t>(p.M) * out_ldc * sizeof(float);
    struct AliasGuard {
        CpuGemmAPreqCache& cache;
        bool aliases;
        ~AliasGuard() { if (aliases) cache.invalidate(); }
    } alias_guard{a_cache, (c_lo < a_hi) && (a_lo < c_hi)};

    if (p.b_dtype == DType::F32) {
        gemm_f32(pool, features.simd, a, static_cast<const float*>(b), c, p);
        return;
    }
    if (p.b_dtype == DType::I8 && p.w8a8_act_mode != W8A8ActMode::None &&
        p.b_row_scales != nullptr && p.b_row_scales->host_ptr() != nullptr) {
        gemm_w8a8_f32(pool, features, a_cache, a, static_cast<const int8_t*>(b),
                      static_cast<const float*>(p.b_row_scales->host_ptr()), c, p, out_ldc);
        return;
    }
    const std::size_t row_bytes = dtype_nbytes(p.b_dtype, p.K);
    const auto* b_bytes = static_cast<const uint8_t*>(b);

#if SI_X86_64
    if (try_gemm_quant_4x4_q8(pool, features, a_cache, a, b_bytes, c, p, row_bytes, out_ldc, qs_policy)) return;
    if (try_gemm_quant_avx2_panel16(pool, features, a, b_bytes, c, p, row_bytes, out_ldc)) return;
    if (try_gemm_quant_avx512_panel48(pool, features, a_cache, a, b_bytes, c, p, row_bytes, out_ldc)) return;
    if (try_gemm_quant_dt16_stream(pool, a, b_bytes, c, p, row_bytes, out_ldc)) return;
    if (try_gemm_quant_blocked_x4(pool, features, a_cache, a, b_bytes, c, p, row_bytes, out_ldc)) return;
#else
    (void)qs_policy;
#endif

    // Decode / low-M streaming fallback: parallelize across N with software prefetch ahead.
    pool.parallel_for(p.N, [&](std::size_t n_begin, std::size_t n_end) {
        for (std::size_t j = n_begin; j < n_end; ++j) {
            if (j + 2u < n_end) {
                __builtin_prefetch(b_bytes + (j + 2u) * row_bytes, 0, 1);
            }
            const uint8_t* brow = b_bytes + j * row_bytes;
            for (uint32_t i = 0u; i < p.M; ++i) {
                const float prod = p.alpha * vec_dot_quant_f32(p.b_dtype, a + static_cast<std::size_t>(i) * p.K, brow, p.K);
                float& dst = c[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                dst = (p.beta == 0.0f) ? prod : (prod + p.beta * dst);
            }
        }
    });
}

bool gemm_fused_gate_up_silu_f32(ThreadPool& pool, const CpuFeatures& features,
                                 const float* x, const void* w_gate, const void* w_up, float* act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu,
                                 const QsPolicy& qs_policy) {
    invalidate_gemm_a_preq_cache();
#if SI_X86_64
    // Fused M=2..6 BF16/F16 Gate+Up+GeGLU/SiLU with 64-row sequential gate/up bursts (100% DDR5 open-page bursts, 1 barrier, 1.5 KB L1D staging!).
    if (M >= 2u && M <= 6u && H >= 128u && FF >= 32u &&
        (gate_dt == DType::BF16 || gate_dt == DType::F16) && up_dt == gate_dt &&
        (features.simd == SimdLevel::Avx2Fma || features.simd == SimdLevel::Avx512F)) {
        const bool is_bf16 = (gate_dt == DType::BF16);
        const std::size_t rb = static_cast<std::size_t>(H) * 2u;
        const auto* g_bytes = static_cast<const uint8_t*>(w_gate);
        const auto* u_bytes = static_cast<const uint8_t*>(w_up);
        const float* a_ptrs[6];
        for (uint32_t t = 0u; t < M; ++t) a_ptrs[t] = x + static_cast<std::size_t>(t) * H;
        constexpr std::size_t kChunkRows = 64u;
        const std::size_t n_pairs = (FF + 1u) >> 1;
        pool.parallel_for(n_pairs, [&](std::size_t pb, std::size_t pe) {
            const std::size_t nb = pb << 1;
            const std::size_t ne = std::min<std::size_t>(FF, pe << 1);
            float g_buf[kChunkRows][6];
            for (std::size_t j0 = nb; j0 < ne; ) {
                const std::size_t j_end = std::min<std::size_t>(ne, j0 + kChunkRows);
                const std::size_t cnt = j_end - j0;
                const std::size_t cnt_even = cnt & ~std::size_t{1u};
                // Sequential burst 1: gate rows [j0, j_end)
                for (std::size_t r = 0u; r < cnt_even; r += 2u) {
                    const std::size_t j = j0 + r;
                    if (r + 4u <= cnt_even) {
                        __builtin_prefetch(g_bytes + (j + 2u) * rb, 0, 1);
                        __builtin_prefetch(g_bytes + (j + 3u) * rb, 0, 1);
                    }
                    if (is_bf16) vec_dot_bf16_f32_2xM(a_ptrs, M, g_bytes + (j + 0u) * rb, g_bytes + (j + 1u) * rb, H, g_buf[r], g_buf[r + 1u]);
                    else         vec_dot_f16_f32_2xM (a_ptrs, M, g_bytes + (j + 0u) * rb, g_bytes + (j + 1u) * rb, H, g_buf[r], g_buf[r + 1u]);
                }
                if (cnt_even < cnt) {
                    const std::size_t j = j0 + cnt_even;
                    for (uint32_t t = 0u; t < M; ++t) g_buf[cnt_even][t] = vec_dot_quant_f32(gate_dt, a_ptrs[t], g_bytes + j * rb, H);
                }
                // Sequential burst 2: up rows [j0, j_end) + fused GeGLU/SiLU write
                for (std::size_t r = 0u; r < cnt_even; r += 2u) {
                    const std::size_t j = j0 + r;
                    if (r + 4u <= cnt_even) {
                        __builtin_prefetch(u_bytes + (j + 2u) * rb, 0, 1);
                        __builtin_prefetch(u_bytes + (j + 3u) * rb, 0, 1);
                    }
                    float u0[6], u1[6];
                    if (is_bf16) vec_dot_bf16_f32_2xM(a_ptrs, M, u_bytes + (j + 0u) * rb, u_bytes + (j + 1u) * rb, H, u0, u1);
                    else         vec_dot_f16_f32_2xM (a_ptrs, M, u_bytes + (j + 0u) * rb, u_bytes + (j + 1u) * rb, H, u0, u1);
                    for (uint32_t t = 0u; t < M; ++t) {
                        float* dst = act + static_cast<std::size_t>(t) * FF + j;
                        dst[0] = activate_gate_mul(g_buf[r][t],      u0[t], gelu);
                        dst[1] = activate_gate_mul(g_buf[r + 1u][t], u1[t], gelu);
                    }
                }
                if (cnt_even < cnt) {
                    const std::size_t j = j0 + cnt_even;
                    for (uint32_t t = 0u; t < M; ++t) {
                        const float uv = vec_dot_quant_f32(up_dt, a_ptrs[t], u_bytes + j * rb, H);
                        act[static_cast<std::size_t>(t) * FF + j] = activate_gate_mul(g_buf[cnt_even][t], uv, gelu);
                    }
                }
                j0 = j_end;
            }
        });
        return true;
    }
    const bool has_simd = (features.has_avx512_vnni || features.simd == SimdLevel::Avx2Fma || features.simd == SimdLevel::Avx512F);
    auto is_q8_dt = [](DType dt) noexcept {
        return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K || dt == DType::Q6_K ||
               dt == DType::IQ2_XXS || dt == DType::IQ2_XS || dt == DType::IQ2_S ||
               dt == DType::IQ3_XXS || dt == DType::IQ4_XS || dt == DType::MXFP4 || dt == DType::NVFP4 || dt == DType::NVFP4_SPLIT;
    };
    auto is_f32_x4_dt = [](DType dt) noexcept {
        return dt == DType::MXFP8 || dt == DType::BF16 || dt == DType::F16;
    };
    if (!has_simd || H < 256u || FF < 32u ||
        (H % dtype_block_elements(gate_dt) != 0) || (H % dtype_block_elements(up_dt) != 0)) {
        return false;
    }

    const std::size_t g_row_bytes = dtype_nbytes(gate_dt, H);
    const std::size_t u_row_bytes = dtype_nbytes(up_dt, H);
    const auto* g_bytes = static_cast<const uint8_t*>(w_gate);
    const auto* u_bytes = static_cast<const uint8_t*>(w_up);

    const uint32_t qs_planes = qs_resolve_i8_planes(qs_policy, M, QsGemmRole::FfnGateUp, FF);
    const bool use_dual_15b =
        ((gate_dt == DType::NVFP4 || gate_dt == DType::NVFP4_SPLIT) ||
         (up_dt   == DType::NVFP4 || up_dt   == DType::NVFP4_SPLIT)) &&
        cpu_nvfp4_hi_prec_enabled() && (qs_planes >= 2u);

    // Fused M=2..8 4x4 Q8_1 VNNI Gate+Up+SiLU/GeGLU (1 Q8_1 quantize, 1 barrier, zero intermediate DRAM traffic!).
    const bool allow_m_4x4 = (M >= 2u) && ((M <= 3u) || (features.simd == SimdLevel::Avx2Fma && M <= 8u));
    if (allow_m_4x4 && is_q8_1_4x4_dtype(gate_dt, H) && is_q8_1_4x4_dtype(up_dt, H)) {
        const uint32_t nb_q8 = H >> 5;
        const uint32_t eff_M = use_dual_15b ? (M * 2u) : M;
        thread_local std::vector<BlockQ8_1> a_q8;
        const std::size_t need_q8 = static_cast<std::size_t>(eff_M) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        if (use_dual_15b) {
            for (uint32_t i = 0u; i < M; ++i) {
                quantize_row_q8_1_dual_15bit(
                    x + static_cast<std::size_t>(i) * H,
                    a_q8.data() + static_cast<std::size_t>(2u * i + 0u) * nb_q8,
                    a_q8.data() + static_cast<std::size_t>(2u * i + 1u) * nb_q8, H);
            }
        } else {
            for (uint32_t i = 0u; i < M; ++i) {
                quantize_row_q8_1(x + static_cast<std::size_t>(i) * H,
                                  a_q8.data() + static_cast<std::size_t>(i) * nb_q8, H);
            }
        }
        const BlockQ8_1* const a_q8_ptr = a_q8.data();
        const std::size_t n_groups = (FF + 3u) >> 2;
        pool.parallel_for(n_groups, [&](std::size_t gb, std::size_t ge) {
            const std::size_t nb = gb << 2;
            const std::size_t ne = std::min<std::size_t>(FF, ge << 2);
            std::size_t j = nb;
            for (; j + 4 <= ne; j += 4) {
                if (j + 8 < ne) {
                    __builtin_prefetch(g_bytes + (j + 4) * g_row_bytes, 0, 1);
                    __builtin_prefetch(u_bytes + (j + 4) * u_row_bytes, 0, 1);
                }
                const uint8_t* gr[4] = {g_bytes + (j + 0) * g_row_bytes, g_bytes + (j + 1) * g_row_bytes,
                                        g_bytes + (j + 2) * g_row_bytes, g_bytes + (j + 3) * g_row_bytes};
                const uint8_t* ur[4] = {u_bytes + (j + 0) * u_row_bytes, u_bytes + (j + 1) * u_row_bytes,
                                        u_bytes + (j + 2) * u_row_bytes, u_bytes + (j + 3) * u_row_bytes};
                for (uint32_t i0 = 0u; i0 < eff_M; i0 += 4u) {
                    const uint32_t mc = std::min<uint32_t>(4u, eff_M - i0);
                    const BlockQ8_1* a_ptrs[4] = {
                        a_q8_ptr + static_cast<std::size_t>(i0 + 0u) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 1u ? 1u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 2u ? 2u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 3u ? 3u : 0u)) * nb_q8,
                    };
                    float gd[4][4], ud[4][4];
                    vec_dot_q8_1_4x4_dispatch(gate_dt, a_ptrs, mc, gr[0], gr[1], gr[2], gr[3], H, gd);
                    vec_dot_q8_1_4x4_dispatch(up_dt,   a_ptrs, mc, ur[0], ur[1], ur[2], ur[3], H, ud);
                    if (use_dual_15b) {
                        const uint32_t tok0 = i0 >> 1u;
                        const uint32_t tc = mc >> 1u;
                        for (uint32_t m = 0u; m < tc; ++m) {
                            float* dst = act + static_cast<std::size_t>(tok0 + m) * FF + j;
                            for (int r = 0; r < 4; ++r) {
                                dst[r] = activate_gate_mul(gd[2u * m][r] + gd[2u * m + 1u][r],
                                                           ud[2u * m][r] + ud[2u * m + 1u][r], gelu);
                            }
                        }
                    } else {
                        for (uint32_t m = 0u; m < mc; ++m) {
                            float* dst = act + static_cast<std::size_t>(i0 + m) * FF + j;
                            for (int r = 0; r < 4; ++r) dst[r] = activate_gate_mul(gd[m][r], ud[m][r], gelu);
                        }
                    }
                }
            }
            for (; j < ne; ++j) {
                for (uint32_t i = 0u; i < M; ++i) {
                    float gv = 0.0f, uv = 0.0f;
                    if (use_dual_15b) {
                        const BlockQ8_1* a_hi = a_q8_ptr + static_cast<std::size_t>(2u * i + 0u) * nb_q8;
                        const BlockQ8_1* a_lo = a_q8_ptr + static_cast<std::size_t>(2u * i + 1u) * nb_q8;
                        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                        (void)vec_dot_q8_1_quant_simd(gate_dt, a_hi, g_bytes + j * g_row_bytes, H, g0);
                        (void)vec_dot_q8_1_quant_simd(gate_dt, a_lo, g_bytes + j * g_row_bytes, H, g1);
                        (void)vec_dot_q8_1_quant_simd(up_dt,   a_hi, u_bytes + j * u_row_bytes, H, u0);
                        (void)vec_dot_q8_1_quant_simd(up_dt,   a_lo, u_bytes + j * u_row_bytes, H, u1);
                        gv = g0 + g1; uv = u0 + u1;
                    } else {
                        const BlockQ8_1* aq = a_q8_ptr + static_cast<std::size_t>(i) * nb_q8;
                        (void)vec_dot_q8_1_quant_simd(gate_dt, aq, g_bytes + j * g_row_bytes, H, gv);
                        (void)vec_dot_q8_1_quant_simd(up_dt,   aq, u_bytes + j * u_row_bytes, H, uv);
                    }
                    act[static_cast<std::size_t>(i) * FF + j] = activate_gate_mul(gv, uv, gelu);
                }
            }
        });
        return true;
    }

    const bool use_q8 = is_q8_dt(gate_dt) && is_q8_dt(up_dt) &&
                        ((gate_dt != DType::NVFP4 && gate_dt != DType::NVFP4_SPLIT) || (H & 63u) == 0u) &&
                        ((up_dt   != DType::NVFP4 && up_dt   != DType::NVFP4_SPLIT) || (H & 63u) == 0u);
    const bool use_f32x4 = !use_q8 && is_f32_x4_dt(gate_dt) && is_f32_x4_dt(up_dt);
    if (M != 1u || (!use_q8 && !use_f32x4)) return false;

    const uint32_t nb_q8 = H >> 5;
    const BlockQ8_1* a_q8_ptr = nullptr;
    thread_local std::vector<BlockQ8_1> a_q8;
    if (use_q8) {
        const std::size_t need_q8 = static_cast<std::size_t>(use_dual_15b ? 2u : 1u) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        if (use_dual_15b) {
            quantize_row_q8_1_dual_15bit(x, a_q8.data(), a_q8.data() + nb_q8, H);
        } else {
            quantize_row_q8_1(x, a_q8.data(), H);
        }
        a_q8_ptr = a_q8.data();
    }

    const bool dual_g_4x4 = use_dual_15b && is_q8_1_4x4_dtype(gate_dt, H);
    const bool dual_u_4x4 = use_dual_15b && is_q8_1_4x4_dtype(up_dt, H);
    const std::size_t n_groups = (FF + 3u) >> 2;
    pool.parallel_for(n_groups, [&](std::size_t gb, std::size_t ge) {
        const std::size_t nb = gb << 2;
        const std::size_t ne = std::min<std::size_t>(FF, ge << 2);
        std::size_t j = nb;
        for (; j + 4 <= ne; j += 4) {
            if (j + 8 < ne) {
                __builtin_prefetch(g_bytes + (j + 4) * g_row_bytes, 0, 1);
                __builtin_prefetch(u_bytes + (j + 4) * u_row_bytes, 0, 1);
                __builtin_prefetch(g_bytes + (j + 5) * g_row_bytes, 0, 1);
                __builtin_prefetch(u_bytes + (j + 5) * u_row_bytes, 0, 1);
            }
            float gd[4], ud[4];
            if (use_q8 && use_dual_15b) {
                const BlockQ8_1* a2[4] = {a_q8_ptr, a_q8_ptr + nb_q8, a_q8_ptr, a_q8_ptr};
                if (dual_g_4x4) {
                    float d2[4][4];
                    vec_dot_q8_1_4x4_dispatch(gate_dt, a2, 2u,
                        g_bytes + (j + 0) * g_row_bytes, g_bytes + (j + 1) * g_row_bytes,
                        g_bytes + (j + 2) * g_row_bytes, g_bytes + (j + 3) * g_row_bytes, H, d2);
                    for (int r = 0; r < 4; ++r) gd[r] = d2[0][r] + d2[1][r];
                } else {
                    float g0[4], g1[4];
                    (void)vec_dot_q8_1_quant_x4_simd(gate_dt, a_q8_ptr,
                        g_bytes + (j + 0) * g_row_bytes, g_bytes + (j + 1) * g_row_bytes,
                        g_bytes + (j + 2) * g_row_bytes, g_bytes + (j + 3) * g_row_bytes, H, g0);
                    (void)vec_dot_q8_1_quant_x4_simd(gate_dt, a_q8_ptr + nb_q8,
                        g_bytes + (j + 0) * g_row_bytes, g_bytes + (j + 1) * g_row_bytes,
                        g_bytes + (j + 2) * g_row_bytes, g_bytes + (j + 3) * g_row_bytes, H, g1);
                    for (int r = 0; r < 4; ++r) gd[r] = g0[r] + g1[r];
                }
                if (dual_u_4x4) {
                    float d2[4][4];
                    vec_dot_q8_1_4x4_dispatch(up_dt, a2, 2u,
                        u_bytes + (j + 0) * u_row_bytes, u_bytes + (j + 1) * u_row_bytes,
                        u_bytes + (j + 2) * u_row_bytes, u_bytes + (j + 3) * u_row_bytes, H, d2);
                    for (int r = 0; r < 4; ++r) ud[r] = d2[0][r] + d2[1][r];
                } else {
                    float u0[4], u1[4];
                    (void)vec_dot_q8_1_quant_x4_simd(up_dt, a_q8_ptr,
                        u_bytes + (j + 0) * u_row_bytes, u_bytes + (j + 1) * u_row_bytes,
                        u_bytes + (j + 2) * u_row_bytes, u_bytes + (j + 3) * u_row_bytes, H, u0);
                    (void)vec_dot_q8_1_quant_x4_simd(up_dt, a_q8_ptr + nb_q8,
                        u_bytes + (j + 0) * u_row_bytes, u_bytes + (j + 1) * u_row_bytes,
                        u_bytes + (j + 2) * u_row_bytes, u_bytes + (j + 3) * u_row_bytes, H, u1);
                    for (int r = 0; r < 4; ++r) ud[r] = u0[r] + u1[r];
                }
            } else if (use_q8) {
                (void)vec_dot_q8_1_quant_x4_simd(
                    gate_dt, a_q8_ptr,
                    g_bytes + (j + 0) * g_row_bytes, g_bytes + (j + 1) * g_row_bytes,
                    g_bytes + (j + 2) * g_row_bytes, g_bytes + (j + 3) * g_row_bytes, H, gd);
                (void)vec_dot_q8_1_quant_x4_simd(
                    up_dt, a_q8_ptr,
                    u_bytes + (j + 0) * u_row_bytes, u_bytes + (j + 1) * u_row_bytes,
                    u_bytes + (j + 2) * u_row_bytes, u_bytes + (j + 3) * u_row_bytes, H, ud);
            } else {
                (void)vec_dot_quant_f32_x4(
                    gate_dt, x,
                    g_bytes + (j + 0) * g_row_bytes, g_bytes + (j + 1) * g_row_bytes,
                    g_bytes + (j + 2) * g_row_bytes, g_bytes + (j + 3) * g_row_bytes, H, gd);
                (void)vec_dot_quant_f32_x4(
                    up_dt, x,
                    u_bytes + (j + 0) * u_row_bytes, u_bytes + (j + 1) * u_row_bytes,
                    u_bytes + (j + 2) * u_row_bytes, u_bytes + (j + 3) * u_row_bytes, H, ud);
            }
            for (int r = 0; r < 4; ++r) act[j + r] = activate_gate_mul(gd[r], ud[r], gelu);
        }
        for (; j < ne; ++j) {
            float gv = 0.0f, uv = 0.0f;
            if (use_q8 && use_dual_15b) {
                float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                (void)vec_dot_q8_1_quant_simd(gate_dt, a_q8_ptr,         g_bytes + j * g_row_bytes, H, g0);
                (void)vec_dot_q8_1_quant_simd(gate_dt, a_q8_ptr + nb_q8, g_bytes + j * g_row_bytes, H, g1);
                (void)vec_dot_q8_1_quant_simd(up_dt,   a_q8_ptr,         u_bytes + j * u_row_bytes, H, u0);
                (void)vec_dot_q8_1_quant_simd(up_dt,   a_q8_ptr + nb_q8, u_bytes + j * u_row_bytes, H, u1);
                gv = g0 + g1; uv = u0 + u1;
            } else if (use_q8) {
                (void)vec_dot_q8_1_quant_simd(gate_dt, a_q8_ptr, g_bytes + j * g_row_bytes, H, gv);
                (void)vec_dot_q8_1_quant_simd(up_dt,   a_q8_ptr, u_bytes + j * u_row_bytes, H, uv);
            } else {
                gv = vec_dot_quant_f32(gate_dt, x, g_bytes + j * g_row_bytes, H);
                uv = vec_dot_quant_f32(up_dt,   x, u_bytes + j * u_row_bytes, H);
            }
            act[j] = activate_gate_mul(gv, uv, gelu);
        }
    });
    return true;
#else
    (void)pool; (void)features; (void)x; (void)w_gate; (void)w_up; (void)act;
    (void)M; (void)FF; (void)H; (void)gate_dt; (void)up_dt; (void)gelu; (void)qs_policy;
    return false;
#endif
}

bool gemm_fused_qkv_f32(ThreadPool& pool, const CpuFeatures& features,
                        const float* x, const void* wq, const void* wk, const void* wv,
                        float* q, float* k, float* v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt,
                        const QsPolicy& qs_policy) {
    invalidate_gemm_a_preq_cache();
#if SI_X86_64
    // Fused M=2..6 BF16/F16 QKV using linear full-K 2xM streaming (1 barrier instead of 3!).
    if (M >= 2u && M <= 6u && H >= 128u && (Q_dim & 1u) == 0u && (KV_dim & 1u) == 0u &&
        (q_dt == DType::BF16 || q_dt == DType::F16) && k_dt == q_dt && v_dt == q_dt &&
        (features.simd == SimdLevel::Avx2Fma || features.simd == SimdLevel::Avx512F)) {
        const bool is_bf16 = (q_dt == DType::BF16);
        const std::size_t rb = static_cast<std::size_t>(H) * 2u;
        const auto* qb = static_cast<const uint8_t*>(wq);
        const auto* kb = static_cast<const uint8_t*>(wk);
        const auto* vb = static_cast<const uint8_t*>(wv);
        const float* a_ptrs[6];
        for (uint32_t t = 0u; t < M; ++t) a_ptrs[t] = x + static_cast<std::size_t>(t) * H;
        const std::size_t pq = Q_dim >> 1;
        const std::size_t pk = KV_dim >> 1;
        const std::size_t total_p = pq + pk + pk;
        pool.parallel_for(total_p, [&](std::size_t pb, std::size_t pe) {
            for (std::size_t p_idx = pb; p_idx < pe; ++p_idx) {
                const uint8_t* base = nullptr;
                float* out_base = nullptr;
                std::size_t out_stride = 0;
                std::size_t j = 0;
                if (p_idx < pq) {
                    j = p_idx << 1; base = qb; out_base = q; out_stride = Q_dim;
                } else if (p_idx < pq + pk) {
                    j = (p_idx - pq) << 1; base = kb; out_base = k; out_stride = KV_dim;
                } else {
                    j = (p_idx - pq - pk) << 1; base = vb; out_base = v; out_stride = KV_dim;
                }
                float o0[6], o1[6];
                if (is_bf16) vec_dot_bf16_f32_2xM(a_ptrs, M, base + (j + 0) * rb, base + (j + 1) * rb, H, o0, o1);
                else         vec_dot_f16_f32_2xM (a_ptrs, M, base + (j + 0) * rb, base + (j + 1) * rb, H, o0, o1);
                for (uint32_t t = 0u; t < M; ++t) {
                    float* dst = out_base + static_cast<std::size_t>(t) * out_stride + j;
                    dst[0] = o0[t];
                    dst[1] = o1[t];
                }
            }
        });
        return true;
    }
    const bool has_simd = (features.has_avx512_vnni || features.simd == SimdLevel::Avx2Fma || features.simd == SimdLevel::Avx512F);
    auto is_q8_dt = [](DType dt) noexcept {
        return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q5_K || dt == DType::Q6_K ||
               dt == DType::IQ2_XXS || dt == DType::IQ2_XS || dt == DType::IQ2_S ||
               dt == DType::IQ3_XXS || dt == DType::IQ4_XS || dt == DType::MXFP4 || dt == DType::NVFP4 || dt == DType::NVFP4_SPLIT;
    };
    auto is_f32_x4_dt = [](DType dt) noexcept {
        return dt == DType::MXFP8 || dt == DType::BF16 || dt == DType::F16;
    };
    if (!has_simd || H < 256u || (Q_dim & 3u) != 0u || (KV_dim & 3u) != 0u ||
        (H % dtype_block_elements(q_dt) != 0) ||
        (H % dtype_block_elements(k_dt) != 0) ||
        (H % dtype_block_elements(v_dt) != 0)) {
        return false;
    }

    const std::size_t q_rb = dtype_nbytes(q_dt, H);
    const std::size_t k_rb = dtype_nbytes(k_dt, H);
    const std::size_t v_rb = dtype_nbytes(v_dt, H);
    const auto* qb = static_cast<const uint8_t*>(wq);
    const auto* kb = static_cast<const uint8_t*>(wk);
    const auto* vb = static_cast<const uint8_t*>(wv);
    const std::size_t gq = Q_dim >> 2;
    const std::size_t gk = KV_dim >> 2;
    const std::size_t total_g = gq + gk + gk;

    const uint32_t qs_planes = qs_resolve_i8_planes(qs_policy, M, QsGemmRole::Qkv, Q_dim);
    const bool use_dual_15b =
        ((q_dt == DType::NVFP4 || q_dt == DType::NVFP4_SPLIT) ||
         (k_dt == DType::NVFP4 || k_dt == DType::NVFP4_SPLIT) ||
         (v_dt == DType::NVFP4 || v_dt == DType::NVFP4_SPLIT)) &&
        cpu_nvfp4_hi_prec_enabled() && (qs_planes >= 2u);

    // Fused M=2..8 4x4 Q8_1 VNNI QKV (1 Q8_1 quantize, 1 barrier instead of 3!).
    const bool allow_m_4x4 = (M >= 2u) && ((M <= 3u) || (features.simd == SimdLevel::Avx2Fma && M <= 8u));
    if (allow_m_4x4 && is_q8_1_4x4_dtype(q_dt, H) && is_q8_1_4x4_dtype(k_dt, H) && is_q8_1_4x4_dtype(v_dt, H)) {
        const uint32_t nb_q8 = H >> 5;
        const uint32_t eff_M = use_dual_15b ? (M * 2u) : M;
        thread_local std::vector<BlockQ8_1> a_q8;
        const std::size_t need_q8 = static_cast<std::size_t>(eff_M) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        if (use_dual_15b) {
            for (uint32_t i = 0u; i < M; ++i) {
                quantize_row_q8_1_dual_15bit(
                    x + static_cast<std::size_t>(i) * H,
                    a_q8.data() + static_cast<std::size_t>(2u * i + 0u) * nb_q8,
                    a_q8.data() + static_cast<std::size_t>(2u * i + 1u) * nb_q8, H);
            }
        } else {
            for (uint32_t i = 0u; i < M; ++i) {
                quantize_row_q8_1(x + static_cast<std::size_t>(i) * H,
                                  a_q8.data() + static_cast<std::size_t>(i) * nb_q8, H);
            }
        }
        const BlockQ8_1* const a_q8_ptr = a_q8.data();
        pool.parallel_for(total_g, [&](std::size_t gb, std::size_t ge) {
            for (std::size_t g = gb; g < ge; ++g) {
                DType dt; const uint8_t* base; std::size_t rb; float* out_base; std::size_t out_ld; std::size_t j;
                if (g < gq) {
                    dt = q_dt; base = qb; rb = q_rb; out_base = q; out_ld = Q_dim; j = g << 2;
                } else if (g < gq + gk) {
                    dt = k_dt; base = kb; rb = k_rb; out_base = k; out_ld = KV_dim; j = (g - gq) << 2;
                } else {
                    dt = v_dt; base = vb; rb = v_rb; out_base = v; out_ld = KV_dim; j = (g - gq - gk) << 2;
                }
                const uint8_t* r0 = base + (j + 0) * rb;
                const uint8_t* r1 = base + (j + 1) * rb;
                const uint8_t* r2 = base + (j + 2) * rb;
                const uint8_t* r3 = base + (j + 3) * rb;
                for (uint32_t i0 = 0u; i0 < eff_M; i0 += 4u) {
                    const uint32_t mc = std::min<uint32_t>(4u, eff_M - i0);
                    const BlockQ8_1* a_ptrs[4] = {
                        a_q8_ptr + static_cast<std::size_t>(i0 + 0u) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 1u ? 1u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 2u ? 2u : 0u)) * nb_q8,
                        a_q8_ptr + static_cast<std::size_t>(i0 + (mc > 3u ? 3u : 0u)) * nb_q8,
                    };
                    float d4x4[4][4];
                    vec_dot_q8_1_4x4_dispatch(dt, a_ptrs, mc, r0, r1, r2, r3, H, d4x4);
                    if (use_dual_15b) {
                        const uint32_t tok0 = i0 >> 1u;
                        const uint32_t tc = mc >> 1u;
                        for (uint32_t m = 0u; m < tc; ++m) {
                            float sum4[4] = {
                                d4x4[2u * m][0] + d4x4[2u * m + 1u][0],
                                d4x4[2u * m][1] + d4x4[2u * m + 1u][1],
                                d4x4[2u * m][2] + d4x4[2u * m + 1u][2],
                                d4x4[2u * m][3] + d4x4[2u * m + 1u][3]
                            };
                            std::memcpy(out_base + static_cast<std::size_t>(tok0 + m) * out_ld + j, sum4, 4u * sizeof(float));
                        }
                    } else {
                        for (uint32_t m = 0u; m < mc; ++m) {
                            std::memcpy(out_base + static_cast<std::size_t>(i0 + m) * out_ld + j, d4x4[m], 4u * sizeof(float));
                        }
                    }
                }
            }
        });
        return true;
    }

    const bool use_q8 = is_q8_dt(q_dt) && is_q8_dt(k_dt) && is_q8_dt(v_dt) &&
                        ((q_dt != DType::NVFP4 && q_dt != DType::NVFP4_SPLIT) || (H & 63u) == 0u) &&
                        ((k_dt != DType::NVFP4 && k_dt != DType::NVFP4_SPLIT) || (H & 63u) == 0u) &&
                        ((v_dt != DType::NVFP4 && v_dt != DType::NVFP4_SPLIT) || (H & 63u) == 0u);
    const bool use_f32x4 = !use_q8 && is_f32_x4_dt(q_dt) && is_f32_x4_dt(k_dt) && is_f32_x4_dt(v_dt);
    if (M != 1u || (!use_q8 && !use_f32x4)) return false;

    const uint32_t nb_q8 = H >> 5;
    const BlockQ8_1* a_q8_ptr = nullptr;
    thread_local std::vector<BlockQ8_1> a_q8;
    if (use_q8) {
        const std::size_t need_q8 = static_cast<std::size_t>(use_dual_15b ? 2u : 1u) * nb_q8;
        if (a_q8.size() < need_q8) a_q8.resize(need_q8);
        if (use_dual_15b) {
            quantize_row_q8_1_dual_15bit(x, a_q8.data(), a_q8.data() + nb_q8, H);
        } else {
            quantize_row_q8_1(x, a_q8.data(), H);
        }
        a_q8_ptr = a_q8.data();
    }

    pool.parallel_for(total_g, [&](std::size_t gb, std::size_t ge) {
        for (std::size_t g = gb; g < ge; ++g) {
            auto run4 = [&](DType dt, const uint8_t* base, std::size_t rb, std::size_t j, float* dst) {
                if (use_q8 && use_dual_15b) {
                    if (is_q8_1_4x4_dtype(dt, H)) {
                        const BlockQ8_1* a2[4] = {a_q8_ptr, a_q8_ptr + nb_q8, a_q8_ptr, a_q8_ptr};
                        float d2[4][4];
                        vec_dot_q8_1_4x4_dispatch(dt, a2, 2u,
                            base + (j + 0) * rb, base + (j + 1) * rb,
                            base + (j + 2) * rb, base + (j + 3) * rb, H, d2);
                        for (int r = 0; r < 4; ++r) dst[r] = d2[0][r] + d2[1][r];
                    } else {
                        float d0[4], d1[4];
                        (void)vec_dot_q8_1_quant_x4_simd(dt, a_q8_ptr,
                            base + (j + 0) * rb, base + (j + 1) * rb,
                            base + (j + 2) * rb, base + (j + 3) * rb, H, d0);
                        (void)vec_dot_q8_1_quant_x4_simd(dt, a_q8_ptr + nb_q8,
                            base + (j + 0) * rb, base + (j + 1) * rb,
                            base + (j + 2) * rb, base + (j + 3) * rb, H, d1);
                        for (int r = 0; r < 4; ++r) dst[r] = d0[r] + d1[r];
                    }
                } else if (use_q8) {
                    (void)vec_dot_q8_1_quant_x4_simd(dt, a_q8_ptr,
                        base + (j + 0) * rb, base + (j + 1) * rb,
                        base + (j + 2) * rb, base + (j + 3) * rb, H, dst);
                } else {
                    (void)vec_dot_quant_f32_x4(dt, x,
                        base + (j + 0) * rb, base + (j + 1) * rb,
                        base + (j + 2) * rb, base + (j + 3) * rb, H, dst);
                }
            };
            if (g < gq) {
                run4(q_dt, qb, q_rb, g << 2, q + (g << 2));
            } else if (g < gq + gk) {
                const std::size_t j = (g - gq) << 2;
                run4(k_dt, kb, k_rb, j, k + j);
            } else {
                const std::size_t j = (g - gq - gk) << 2;
                run4(v_dt, vb, v_rb, j, v + j);
            }
        }
    });
    return true;
#else
    (void)pool; (void)features; (void)x; (void)wq; (void)wk; (void)wv; (void)q; (void)k; (void)v;
    (void)M; (void)Q_dim; (void)KV_dim; (void)H; (void)q_dt; (void)k_dt; (void)v_dt; (void)qs_policy;
    return false;
#endif
}

} // namespace si::cpu
