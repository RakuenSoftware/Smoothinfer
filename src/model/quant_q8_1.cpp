#include "model/quant_internal.h"
#include "smoothinfer/ggml_decode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace si {
using detail::kValuesMxfp4;
using detail::e8m0_to_f32_half;
using detail::get_scale_min_k4;
using detail::fp8_e4m3_pos_half_lut;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
using detail::quant_has_avx2_fma_f16c;
using detail::quant_has_avx512_vnni;
using detail::quant_has_avx_vnni;
using detail::hsum4_i32_avx2;
using detail::hsum8_i32_avx2;
using detail::cvt_f16x4_f16c;
using detail::hsum256_ps_avx2;
#endif

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
namespace {
__attribute__((always_inline, target("avx2")))
static inline __m128i hsum4x4_128(__m128i s0, __m128i s1, __m128i s2, __m128i s3) noexcept {
    const __m128i sum01 = _mm_add_epi32(_mm_unpacklo_epi32(s0, s1), _mm_unpackhi_epi32(s0, s1));
    const __m128i sum23 = _mm_add_epi32(_mm_unpacklo_epi32(s2, s3), _mm_unpackhi_epi32(s2, s3));
    return _mm_add_epi32(_mm_unpacklo_epi64(sum01, sum23), _mm_unpackhi_epi64(sum01, sum23));
}

// Extract bit S (0..7) of each byte in qh into bit 4 (0x10) using a single 16-bit shift + mask
// (no cross-byte bleed since only bit 4 is kept; eliminates mu register and vpcmpeqb).
template <int S>
__attribute__((always_inline, target("avx2")))
static inline __m256i q5k_hi_bit(__m256i qh, __m256i v16) noexcept {
    if constexpr (S < 4) return _mm256_and_si256(_mm256_slli_epi16(qh, 4 - S), v16);
    else if constexpr (S == 4) return _mm256_and_si256(qh, v16);
    else return _mm256_and_si256(_mm256_srli_epi16(qh, S - 4), v16);
}

__attribute__((target("avx2")))
static inline __m128i hsum256_x4_epi32_avx2(__m256i r0, __m256i r1, __m256i r2, __m256i r3) noexcept {
    const __m256i t0 = _mm256_add_epi32(_mm256_unpacklo_epi32(r0, r1), _mm256_unpackhi_epi32(r0, r1));
    const __m256i t1 = _mm256_add_epi32(_mm256_unpacklo_epi32(r2, r3), _mm256_unpackhi_epi32(r2, r3));
    const __m256i s  = _mm256_add_epi32(_mm256_unpacklo_epi64(t0, t1), _mm256_unpackhi_epi64(t0, t1));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

// Float-bias accumulation for unsigned-shifted Q8_1 dot products:
//   term = aq.d * float(raw_i32) + (-bias) * aq.s
//   acc += vd * term
// Cancels the bias inside `term` BEFORE adding into `acc` (preventing accumulator
// cancellation) while eliminating GPR->XMM integer bias broadcast (vmovd + vpbroadcastd
// on Port 5), removing shuffle-port contention with hsum256_x4_epi32_avx2.
// Relies on BlockQ8_1 invariant: aq.s == aq.d * float(aq.sum_q0 + aq.sum_q1).
__attribute__((always_inline, target("avx2,fma")))
static inline __m128 mul_q8_1_float_bias(__m128 vd, __m128 v_neg_bias,
                                         __m128i raw_i32, const float& aq_d, const float& aq_s) noexcept {
    const __m128 v_d = _mm_broadcast_ss(&aq_d);
    const __m128 v_s = _mm_broadcast_ss(&aq_s);
    const __m128 term = _mm_fmadd_ps(v_d, _mm_cvtepi32_ps(raw_i32), _mm_mul_ps(v_neg_bias, v_s));
    return _mm_mul_ps(vd, term);
}

__attribute__((always_inline, target("avx2,fma")))
static inline __m128 fmadd_q8_1_float_bias(__m128 acc, __m128 vd, __m128 v_neg_bias,
                                           __m128i raw_i32, const float& aq_d, const float& aq_s) noexcept {
    const __m128 v_d = _mm_broadcast_ss(&aq_d);
    const __m128 v_s = _mm_broadcast_ss(&aq_s);
    const __m128 term = _mm_fmadd_ps(v_d, _mm_cvtepi32_ps(raw_i32), _mm_mul_ps(v_neg_bias, v_s));
    return _mm_fmadd_ps(vd, term, acc);
}

#define SI_DP_VNNI256(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_AVX2(w, av)    _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)

#define SI_DEF_NVFP4_Q8_1_X4(FN_NAME, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
void FN_NAME(const BlockQ8_1* a, uint32_t nb64, \
             const void* r0, const void* r1, \
             const void* r2, const void* r3, \
             float out[4]) noexcept { \
    const auto* b0 = static_cast<const BlockNVFP4*>(r0); \
    const auto* b1 = static_cast<const BlockNVFP4*>(r1); \
    const auto* b2 = static_cast<const BlockNVFP4*>(r2); \
    const auto* b3 = static_cast<const BlockNVFP4*>(r3); \
    const float* fp8_half = fp8_e4m3_pos_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_row = [&](const uint8_t* qp, const __m256i& av, __m256i& dp_out) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        dp_out = DP_EXPR(_mm256_set_m128i(_mm_unpackhi_epi8(ql, qh), _mm_unpacklo_epi8(ql, qh)), av); \
    }; \
    for (uint32_t b = 0; b < nb64; ++b) { \
        const __m128 vd_blk = _mm_setr_ps(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        for (int half = 0; half < 2; ++half) { \
            const BlockQ8_1& aq = a[b * 2u + static_cast<uint32_t>(half)]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const int qoff = half * 16; \
            __m256i dp0, dp1, dp2, dp3; \
            dp_row(b0[b].qs + qoff, av, dp0); dp_row(b1[b].qs + qoff, av, dp1); \
            dp_row(b2[b].qs + qoff, av, dp2); dp_row(b3[b].qs + qoff, av, dp3); \
            const __m128i sum_lo = _mm_sub_epi32(hsum4x4_128(_mm256_castsi256_si128(dp0), _mm256_castsi256_si128(dp1), _mm256_castsi256_si128(dp2), _mm256_castsi256_si128(dp3)), _mm_set1_epi32(12 * aq.sum_q0)); \
            const __m128i sum_hi = _mm_sub_epi32(hsum4x4_128(_mm256_extracti128_si256(dp0, 1), _mm256_extracti128_si256(dp1, 1), _mm256_extracti128_si256(dp2, 1), _mm256_extracti128_si256(dp3, 1)), _mm_set1_epi32(12 * aq.sum_q1)); \
            const int s0 = half * 2, s1 = s0 + 1; \
            const __m128 sc_lo = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s0] & 0x7Fu], fp8_half[b1[b].sc[s0] & 0x7Fu], fp8_half[b2[b].sc[s0] & 0x7Fu], fp8_half[b3[b].sc[s0] & 0x7Fu])); \
            const __m128 sc_hi = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s1] & 0x7Fu], fp8_half[b1[b].sc[s1] & 0x7Fu], fp8_half[b2[b].sc[s1] & 0x7Fu], fp8_half[b3[b].sc[s1] & 0x7Fu])); \
            acc = _mm_fmadd_ps(_mm_fmadd_ps(_mm_cvtepi32_ps(sum_lo), sc_lo, _mm_mul_ps(_mm_cvtepi32_ps(sum_hi), sc_hi)), _mm_set1_ps(aq.d), acc); \
        } \
    } \
    _mm_storeu_ps(out, acc); \
}

#if SI_HAS_AVXVNNI_TARGET
SI_DEF_NVFP4_Q8_1_X4(vec_dot_nvfp4_q8_1_x4_avxvnni, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_NVFP4_Q8_1_X4(vec_dot_nvfp4_q8_1_x4_avx2, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_NVFP4_Q8_1_X4


static const std::array<float, 256>& e8m0_half_lut() noexcept {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> t{};
        for (uint32_t e = 0u; e < 256u; ++e) {
            t[e] = e8m0_to_f32_half(static_cast<uint8_t>(e));
        }
        return t;
    }();
    return kLut;
}

#define SI_DEF_MXFP4_Q8_1(FN_1R, FN_X4, TARGET_ATTR, DP_EXPR) \
[[maybe_unused]] __attribute__((target(TARGET_ATTR))) \
float FN_1R(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* blks = static_cast<const BlockMXFP4*>(b_row); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        const float da = a[b].d; \
        if (da == 0.0f) continue; \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs)); \
        const __m128i qlo = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qhi = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        const __m256i p32 = DP_EXPR(_mm256_set_m128i(qhi, qlo), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))); \
        const int32_t dot = hsum8_i32_avx2(p32) - 12 * (a[b].sum_q0 + a[b].sum_q1); \
        total += e8m0_to_f32_half(blks[b].e) * da * static_cast<float>(dot); \
    } \
    return total; \
} \
template <bool Sparse> \
__attribute__((target(TARGET_ATTR))) \
void FN_X4(const BlockQ8_1* a, const uint16_t* active_blks, uint32_t n_iter, \
           const void* r0, const void* r1, const void* r2, const void* r3, float out[4]) noexcept { \
    const auto* b0 = static_cast<const BlockMXFP4*>(r0); \
    const auto* b1 = static_cast<const BlockMXFP4*>(r1); \
    const auto* b2 = static_cast<const BlockMXFP4*>(r2); \
    const auto* b3 = static_cast<const BlockMXFP4*>(r3); \
    const float* e_lut = e8m0_half_lut().data(); \
    const __m256i lut_u8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0)); \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 v_neg12 = _mm_set1_ps(-12.0f); \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_row = [&](const uint8_t* qp, const __m256i& av) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m_lo); \
        return DP_EXPR(_mm256_shuffle_epi8(lut_u8, nib), av); \
    }; \
    for (uint32_t idx = 0; idx < n_iter; ++idx) { \
        const uint32_t b = Sparse ? static_cast<uint32_t>(active_blks[idx]) : idx; \
        const float da = a[b].d; \
        if constexpr (!Sparse) { if (da == 0.0f) continue; } \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        const __m256i s0 = dp_row(b0[b].qs, av), s1 = dp_row(b1[b].qs, av); \
        const __m256i s2 = dp_row(b2[b].qs, av), s3 = dp_row(b3[b].qs, av); \
        const __m128 ef = _mm_set_ps(e_lut[b3[b].e], e_lut[b2[b].e], e_lut[b1[b].e], e_lut[b0[b].e]); \
        acc = fmadd_q8_1_float_bias(acc, ef, v_neg12, hsum256_x4_epi32_avx2(s0, s1, s2, s3), da, a[b].s); \
    } \
    _mm_storeu_ps(out, acc); \
}

SI_DEF_MXFP4_Q8_1(vec_dot_mxfp4_q8_1_avx512vnni, vec_dot_mxfp4_q8_1_x4_avx512vnni_impl, "avx512f,avx512bw,avx512vl,avx512vnni,fma", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_MXFP4_Q8_1(vec_dot_mxfp4_q8_1_avxvnni, vec_dot_mxfp4_q8_1_x4_avxvnni_impl, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_MXFP4_Q8_1(vec_dot_mxfp4_q8_1_avx2, vec_dot_mxfp4_q8_1_x4_avx2_impl, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_MXFP4_Q8_1

#define SI_DEF_MXFP4_MX4(FN_NAME, TARGET_ATTR, DP_EXPR) \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME##_impl(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb, \
                           const void* r0, const void* r1, const void* r2, const void* r3, \
                           float out[][4]) noexcept { \
    const uint32_t eff_m = (MC > 0u) ? MC : m_cnt; \
    if (nb == 0u || eff_m == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], _mm_setzero_ps()); \
        return; \
    } \
    const auto* b0 = static_cast<const BlockMXFP4*>(r0); \
    const auto* b1 = static_cast<const BlockMXFP4*>(r1); \
    const auto* b2 = static_cast<const BlockMXFP4*>(r2); \
    const auto* b3 = static_cast<const BlockMXFP4*>(r3); \
    const float* e_lut = e8m0_half_lut().data(); \
    const __m256i lut_u8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0)); \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 v_neg12 = _mm_set1_ps(-12.0f); \
    alignas(16) __m128 acc[(MC > 0u) ? MC : 16u]; \
    auto dec_w = [&](const uint8_t* qp, __m256i& dst) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m_lo); \
        dst = _mm256_shuffle_epi8(lut_u8, nib); \
    }; \
    { \
        __m256i w0, w1, w2, w3; \
        dec_w(b0[0].qs, w0); dec_w(b1[0].qs, w1); dec_w(b2[0].qs, w2); dec_w(b3[0].qs, w3); \
        const __m128 ef = _mm_set_ps(e_lut[b3[0].e], e_lut[b2[0].e], e_lut[b1[0].e], e_lut[b0[0].e]); \
        for (uint32_t m = 0u; m < eff_m; ++m) { \
            const BlockQ8_1& aq = a_rows[m][0]; \
            if (aq.d == 0.0f) { acc[m] = _mm_setzero_ps(); continue; } \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i p0 = DP_EXPR(w0, av), p1 = DP_EXPR(w1, av), p2 = DP_EXPR(w2, av), p3 = DP_EXPR(w3, av); \
            acc[m] = mul_q8_1_float_bias(ef, v_neg12, hsum256_x4_epi32_avx2(p0, p1, p2, p3), aq.d, aq.s); \
        } \
    } \
    for (uint32_t b = 1u; b < nb; ++b) { \
        __m256i w0, w1, w2, w3; \
        dec_w(b0[b].qs, w0); dec_w(b1[b].qs, w1); dec_w(b2[b].qs, w2); dec_w(b3[b].qs, w3); \
        const __m128 ef = _mm_set_ps(e_lut[b3[b].e], e_lut[b2[b].e], e_lut[b1[b].e], e_lut[b0[b].e]); \
        for (uint32_t m = 0u; m < eff_m; ++m) { \
            const BlockQ8_1& aq = a_rows[m][b]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i p0 = DP_EXPR(w0, av), p1 = DP_EXPR(w1, av), p2 = DP_EXPR(w2, av), p3 = DP_EXPR(w3, av); \
            acc[m] = fmadd_q8_1_float_bias(acc[m], ef, v_neg12, hsum256_x4_epi32_avx2(p0, p1, p2, p3), aq.d, aq.s); \
        } \
    } \
    for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], acc[m]); \
} \
static void FN_NAME(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, \
                    float out[][4]) noexcept { \
    switch (m_cnt) { \
        case 2u: FN_NAME##_impl<2u>(a_rows, 2u, nb, r0, r1, r2, r3, out); return; \
        case 3u: FN_NAME##_impl<3u>(a_rows, 3u, nb, r0, r1, r2, r3, out); return; \
        case 4u: FN_NAME##_impl<4u>(a_rows, 4u, nb, r0, r1, r2, r3, out); return; \
        default: FN_NAME##_impl<0u>(a_rows, m_cnt, nb, r0, r1, r2, r3, out); return; \
    } \
}

SI_DEF_MXFP4_MX4(vec_dot_mxfp4_q8_1_mx4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_MXFP4_MX4(vec_dot_mxfp4_q8_1_mx4_avxvnni, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_MXFP4_MX4(vec_dot_mxfp4_q8_1_mx4_avx2, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_MXFP4_MX4
#undef SI_DP_VNNI256
#undef SI_DP_AVX2

} // namespace
#endif

namespace {

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q8_0_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ8_0*>(b_row);
    const __m512i v_xor = _mm512_set1_epi8(static_cast<char>(0x80));
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b + 1].qs));
        const __m512i wu = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), v_xor);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs));
        const __m512i av = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, av);
        const int32_t d0 = hsum8_i32_avx2(_mm512_castsi512_si256(prod)) - 128 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = hsum8_i32_avx2(_mm512_extracti64x4_epi64(prod, 1)) - 128 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0) +
                 _cvtsh_ss(blks[b + 1].d) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const __m256i w0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs)),
                                            _mm256_set1_epi8(static_cast<char>(0x80)));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w0, a0);
        const int32_t d0 = hsum8_i32_avx2(prod) - 128 * (a[b].sum_q0 + a[b].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q4_0_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ4_0*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b + 1].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m_lo), _mm_and_si128(r0, m_lo));
        const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m_lo), _mm_and_si128(r1, m_lo));
        const __m512i qv = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs));
        const __m512i av = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv, av);
        const int32_t d0 = hsum8_i32_avx2(_mm512_castsi512_si256(prod)) - 8 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = hsum8_i32_avx2(_mm512_extracti64x4_epi64(prod, 1)) - 8 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0) +
                 _cvtsh_ss(blks[b + 1].d) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m_lo), _mm_and_si128(r0, m_lo));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0, a0);
        const int32_t d0 = hsum8_i32_avx2(prod) - 8 * (a[b].sum_q0 + a[b].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q4_k_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ4_K*>(b_row);
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        const BlockQ8_1* ab = a + (b << 3);
        float blk_acc = 0.0f;
        float min_acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int s0 = g * 2;
            const int s1 = g * 2 + 1;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(s0, blks[b].scales, sc0, m0);
            get_scale_min_k4(s1, blks[b].scales, sc1, m1);

            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + g * 32));
            const __m256i q_lo = _mm256_and_si256(raw, m_lo);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo);
            const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);

            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs));
            const __m512i a64 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);

            const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, a64);
            const int32_t dot0 = hsum8_i32_avx2(_mm512_castsi512_si256(prod));
            const int32_t dot1 = hsum8_i32_avx2(_mm512_extracti64x4_epi64(prod, 1));

            blk_acc += static_cast<float>(sc0) * ab[s0].d * static_cast<float>(dot0) +
                       static_cast<float>(sc1) * ab[s1].d * static_cast<float>(dot1);
            min_acc += static_cast<float>(m0) * ab[s0].s +
                       static_cast<float>(m1) * ab[s1].s;
        }
        total += d * blk_acc - dmin * min_acc;
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline float q6k_pair_vnni(__m256i qa, __m256i qb, const BlockQ8_1* an, const int8_t* scn, int ua, int ub) noexcept {
    const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(qa), qb, 1);
    const __m512i a64 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[ua].qs))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[ub].qs)), 1);
    const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, a64);
    const int32_t p0 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(prod, 0)) - 32 * an[ua].sum_q0;
    const int32_t p1 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(prod, 1)) - 32 * an[ua].sum_q1;
    const int32_t p2 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(prod, 2)) - 32 * an[ub].sum_q0;
    const int32_t p3 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(prod, 3)) - 32 * an[ub].sum_q1;
    return an[ua].d * static_cast<float>(scn[2 * ua + 0] * p0 + scn[2 * ua + 1] * p1) +
           an[ub].d * static_cast<float>(scn[2 * ub + 0] * p2 + scn[2 * ub + 1] * p3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q6_k_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ6_K*>(b_row);
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i m_hi2 = _mm256_set1_epi8(0x03);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const uint8_t* ql = blks[b].ql;
        const uint8_t* qh = blks[b].qh;
        const int8_t* sc = blks[b].scales;
        const BlockQ8_1* ab = a + (b << 3);
        float blk_acc = 0.0f;
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64 + 32));
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + n * 32));

            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4));
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4));

            const BlockQ8_1* an = ab + n * 4;
            const int8_t* scn = sc + n * 8;
            blk_acc += q6k_pair_vnni(q1, q2, an, scn, 0, 1);
            blk_acc += q6k_pair_vnni(q3, q4, an, scn, 2, 3);
        }
        total += d * blk_acc;
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_mxfp4_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockMXFP4*>(b_row);
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b + 1].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo)),
                                            _mm_shuffle_epi8(lut_u8, _mm_and_si128(r0, m_lo)));
        const __m256i q1 = _mm256_set_m128i(_mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(r1, 4), m_lo)),
                                            _mm_shuffle_epi8(lut_u8, _mm_and_si128(r1, m_lo)));
        const __m512i qv = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs));
        const __m512i av = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv, av);
        const int32_t d0 = hsum8_i32_avx2(_mm512_castsi512_si256(prod)) - 12 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = hsum8_i32_avx2(_mm512_extracti64x4_epi64(prod, 1)) - 12 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += e8m0_to_f32_half(blks[b].e) * a[b].d * static_cast<float>(d0) +
                 e8m0_to_f32_half(blks[b + 1].e) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo)),
                                            _mm_shuffle_epi8(lut_u8, _mm_and_si128(r0, m_lo)));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0, a0);
        const int32_t d0 = hsum8_i32_avx2(prod) - 12 * (a[b].sum_q0 + a[b].sum_q1);
        total += e8m0_to_f32_half(blks[b].e) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q8_0_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 5;
    const auto* b0 = static_cast<const BlockQ8_0*>(r0);
    const auto* b1 = static_cast<const BlockQ8_0*>(r1);
    const auto* b2 = static_cast<const BlockQ8_0*>(r2);
    const auto* b3 = static_cast<const BlockQ8_0*>(r3);
    const __m512i v_xor = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i v_zero = _mm512_setzero_si512();
    const __m128 v_neg128 = _mm_set1_ps(-128.0f);
    __m128 acc = _mm_setzero_ps();

    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m512i av = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs)), 1);

#define SI_DOT_Q8_PAIR(bx) _mm512_dpbusd_epi32(v_zero, _mm512_xor_si512( \
            _mm512_inserti64x4( \
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((bx)[b].qs))), \
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>((bx)[b + 1].qs)), 1), v_xor), av)
        const __m512i p0 = SI_DOT_Q8_PAIR(b0);
        const __m512i p1 = SI_DOT_Q8_PAIR(b1);
        const __m512i p2 = SI_DOT_Q8_PAIR(b2);
        const __m512i p3 = SI_DOT_Q8_PAIR(b3);
#undef SI_DOT_Q8_PAIR

        const __m128i raw0 = hsum256_x4_epi32_avx2(
            _mm512_castsi512_si256(p0), _mm512_castsi512_si256(p1),
            _mm512_castsi512_si256(p2), _mm512_castsi512_si256(p3));
        const __m128i raw1 = hsum256_x4_epi32_avx2(
            _mm512_extracti64x4_epi64(p0, 1), _mm512_extracti64x4_epi64(p1, 1),
            _mm512_extracti64x4_epi64(p2, 1), _mm512_extracti64x4_epi64(p3, 1));
        acc = fmadd_q8_1_float_bias(acc, cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d),
                                    v_neg128, raw0, a[b].d, a[b].s);
        acc = fmadd_q8_1_float_bias(acc, cvt_f16x4_f16c(b0[b + 1].d, b1[b + 1].d, b2[b + 1].d, b3[b + 1].d),
                                    v_neg128, raw1, a[b + 1].d, a[b + 1].s);
    }
    if (b < nb) {
        const __m256i v_xor2 = _mm256_set1_epi8(static_cast<char>(0x80));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i z2 = _mm256_setzero_si256();
        const __m256i p0 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), v_xor2), a0);
        const __m256i p1 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), v_xor2), a0);
        const __m256i p2 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)), v_xor2), a0);
        const __m256i p3 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)), v_xor2), a0);
        acc = fmadd_q8_1_float_bias(acc, cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d),
                                    v_neg128, hsum256_x4_epi32_avx2(p0, p1, p2, p3), a[b].d, a[b].s);
    }
    _mm_storeu_ps(out, acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q4_k_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 8;
    const auto* b0 = static_cast<const BlockQ4_K*>(r0);
    const auto* b1 = static_cast<const BlockQ4_K*>(r1);
    const auto* b2 = static_cast<const BlockQ4_K*>(r2);
    const auto* b3 = static_cast<const BlockQ4_K*>(r3);
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    const __m512i v_zero = _mm512_setzero_si512();
    __m128 total = _mm_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const __m128 dv = cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d);
        const __m128 dmv = cvt_f16x4_f16c(b0[b].dmin, b1[b].dmin, b2[b].dmin, b3[b].dmin);
        const BlockQ8_1* ab = a + (b << 3);
        __m128 blk_acc = _mm_setzero_ps();
        __m128 min_acc = _mm_setzero_ps();

        for (int g = 0; g < 4; ++g) {
            const int s0 = g * 2;
            const int s1 = g * 2 + 1;

            const __m512i a64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)), 1);

            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs + g * 32));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs + g * 32));
            const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs + g * 32));
            const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs + g * 32));
            const __m512i p0 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw0, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m_lo), 1), a64);
            const __m512i p1 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw1, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m_lo), 1), a64);
            const __m512i p2 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw2, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw2, 4), m_lo), 1), a64);
            const __m512i p3 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw3, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw3, 4), m_lo), 1), a64);

            const __m128 d0 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(
                _mm512_castsi512_si256(p0), _mm512_castsi512_si256(p1),
                _mm512_castsi512_si256(p2), _mm512_castsi512_si256(p3)));
            const __m128 d1 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(
                _mm512_extracti64x4_epi64(p0, 1), _mm512_extracti64x4_epi64(p1, 1),
                _mm512_extracti64x4_epi64(p2, 1), _mm512_extracti64x4_epi64(p3, 1)));

            uint8_t sc0_0, m0_0, sc1_0, m1_0;
            uint8_t sc0_1, m0_1, sc1_1, m1_1;
            uint8_t sc0_2, m0_2, sc1_2, m1_2;
            uint8_t sc0_3, m0_3, sc1_3, m1_3;
            get_scale_min_k4(s0, b0[b].scales, sc0_0, m0_0); get_scale_min_k4(s1, b0[b].scales, sc1_0, m1_0);
            get_scale_min_k4(s0, b1[b].scales, sc0_1, m0_1); get_scale_min_k4(s1, b1[b].scales, sc1_1, m1_1);
            get_scale_min_k4(s0, b2[b].scales, sc0_2, m0_2); get_scale_min_k4(s1, b2[b].scales, sc1_2, m1_2);
            get_scale_min_k4(s0, b3[b].scales, sc0_3, m0_3); get_scale_min_k4(s1, b3[b].scales, sc1_3, m1_3);

            const __m128 sc0v = _mm_setr_ps(sc0_0, sc0_1, sc0_2, sc0_3);
            const __m128 sc1v = _mm_setr_ps(sc1_0, sc1_1, sc1_2, sc1_3);
            const __m128 m0v  = _mm_setr_ps(m0_0,  m0_1,  m0_2,  m0_3);
            const __m128 m1v  = _mm_setr_ps(m1_0,  m1_1,  m1_2,  m1_3);

            blk_acc = _mm_fmadd_ps(_mm_mul_ps(sc0v, _mm_set1_ps(ab[s0].d)), d0, blk_acc);
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(sc1v, _mm_set1_ps(ab[s1].d)), d1, blk_acc);
            min_acc = _mm_fmadd_ps(m0v, _mm_set1_ps(ab[s0].s), min_acc);
            min_acc = _mm_fmadd_ps(m1v, _mm_set1_ps(ab[s1].s), min_acc);
        }
        total = _mm_fmadd_ps(dv, blk_acc, _mm_fnmadd_ps(dmv, min_acc, total));
    }
    _mm_storeu_ps(out, total);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q4_0_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 5;
    const auto* b0 = static_cast<const BlockQ4_0*>(r0);
    const auto* b1 = static_cast<const BlockQ4_0*>(r1);
    const auto* b2 = static_cast<const BlockQ4_0*>(r2);
    const auto* b3 = static_cast<const BlockQ4_0*>(r3);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m128 v_neg8 = _mm_set1_ps(-8.0f);
    __m128 acc = _mm_setzero_ps();

    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m512i av = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs)), 1);

#define SI_DOT_Q40_PAIR(bx, out_p) do { \
            const __m128i _x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>((bx)[b].qs)); \
            const __m128i _x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>((bx)[b + 1].qs)); \
            const __m256i _q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(_x0, 4), m_lo), _mm_and_si128(_x0, m_lo)); \
            const __m256i _q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(_x1, 4), m_lo), _mm_and_si128(_x1, m_lo)); \
            (out_p) = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_q0), _q1, 1), av); \
        } while (0)
        __m512i p0, p1, p2, p3;
        SI_DOT_Q40_PAIR(b0, p0);
        SI_DOT_Q40_PAIR(b1, p1);
        SI_DOT_Q40_PAIR(b2, p2);
        SI_DOT_Q40_PAIR(b3, p3);
#undef SI_DOT_Q40_PAIR

        const __m128i raw0 = hsum256_x4_epi32_avx2(
            _mm512_castsi512_si256(p0), _mm512_castsi512_si256(p1),
            _mm512_castsi512_si256(p2), _mm512_castsi512_si256(p3));
        const __m128i raw1 = hsum256_x4_epi32_avx2(
            _mm512_extracti64x4_epi64(p0, 1), _mm512_extracti64x4_epi64(p1, 1),
            _mm512_extracti64x4_epi64(p2, 1), _mm512_extracti64x4_epi64(p3, 1));
        acc = fmadd_q8_1_float_bias(acc, cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d),
                                    v_neg8, raw0, a[b].d, a[b].s);
        acc = fmadd_q8_1_float_bias(acc, cvt_f16x4_f16c(b0[b + 1].d, b1[b + 1].d, b2[b + 1].d, b3[b + 1].d),
                                    v_neg8, raw1, a[b + 1].d, a[b + 1].s);
    }
    if (b < nb) {
        float tmp[4]; _mm_storeu_ps(tmp, acc);
        out[0] = tmp[0] + vec_dot_q4_0_q8_1_vnni(a + b, b0 + b, 32);
        out[1] = tmp[1] + vec_dot_q4_0_q8_1_vnni(a + b, b1 + b, 32);
        out[2] = tmp[2] + vec_dot_q4_0_q8_1_vnni(a + b, b2 + b, 32);
        out[3] = tmp[3] + vec_dot_q4_0_q8_1_vnni(a + b, b3 + b, 32);
        return;
    }
    _mm_storeu_ps(out, acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q6_k_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 8;
    const BlockQ6_K* rows[4] = {
        static_cast<const BlockQ6_K*>(r0),
        static_cast<const BlockQ6_K*>(r1),
        static_cast<const BlockQ6_K*>(r2),
        static_cast<const BlockQ6_K*>(r3),
    };
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i m_hi2 = _mm256_set1_epi8(0x03);
    const __m512i v_zero = _mm512_setzero_si512();
    __m128 acc = _mm_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ8_1* ab = a + (b << 3);
        float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int n = 0; n < 2; ++n) {
            const BlockQ8_1* an = ab + n * 4;
            const __m512i a01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[0].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[1].qs)), 1);
            const __m512i a23 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[2].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[3].qs)), 1);
            const int32_t b00 = 32 * an[0].sum_q0, b01 = 32 * an[0].sum_q1;
            const int32_t b10 = 32 * an[1].sum_q0, b11 = 32 * an[1].sum_q1;
            const int32_t b20 = 32 * an[2].sum_q0, b21 = 32 * an[2].sum_q1;
            const int32_t b30 = 32 * an[3].sum_q0, b31 = 32 * an[3].sum_q1;
            const float ad0 = an[0].d, ad1 = an[1].d, ad2 = an[2].d, ad3 = an[3].d;

            for (int r = 0; r < 4; ++r) {
                const uint8_t* ql = rows[r][b].ql + n * 64;
                const uint8_t* qh = rows[r][b].qh + n * 32;
                const int8_t* scn = rows[r][b].scales + n * 8;

                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4));
                const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4));
                const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4));
                const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4));

                const __m512i p01 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1), a01);
                const __m512i p23 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1), a23);

                const int32_t d0 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p01, 0)) - b00;
                const int32_t d1 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p01, 1)) - b01;
                const int32_t d2 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p01, 2)) - b10;
                const int32_t d3 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p01, 3)) - b11;
                const int32_t d4 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p23, 0)) - b20;
                const int32_t d5 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p23, 1)) - b21;
                const int32_t d6 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p23, 2)) - b30;
                const int32_t d7 = hsum4_i32_avx2(_mm512_extracti32x4_epi32(p23, 3)) - b31;

                blk_acc[r] += ad0 * static_cast<float>(scn[0] * d0 + scn[1] * d1)
                            + ad1 * static_cast<float>(scn[2] * d2 + scn[3] * d3)
                            + ad2 * static_cast<float>(scn[4] * d4 + scn[5] * d5)
                            + ad3 * static_cast<float>(scn[6] * d6 + scn[7] * d7);
            }
        }
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d);
        acc = _mm_fmadd_ps(vd, _mm_loadu_ps(blk_acc), acc);
    }
    _mm_storeu_ps(out, acc);
}

#endif

} // namespace

bool vec_dot_q8_1_quant_vnni(DType b_dt, const BlockQ8_1* a_q8, const void* b_row, uint32_t k, float& out) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    switch (b_dt) {
        case DType::Q8_0:  out = vec_dot_q8_0_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::Q4_0:  out = vec_dot_q4_0_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::Q4_K:  out = vec_dot_q4_k_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::Q6_K:  out = vec_dot_q6_k_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::MXFP4: out = vec_dot_mxfp4_q8_1_vnni(a_q8, b_row, k); return true;
        default: return false;
    }
#else
    (void)b_dt; (void)a_q8; (void)b_row; (void)k; (void)out;
    return false;
#endif
}

bool vec_dot_q8_1_quant_x4_vnni(DType b_dt, const BlockQ8_1* a_q8,
                                const void* row0, const void* row1,
                                const void* row2, const void* row3,
                                uint32_t k, float out[4]) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    switch (b_dt) {
        case DType::Q8_0: vec_dot_q8_0_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        case DType::Q4_0: vec_dot_q4_0_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        case DType::Q4_K: vec_dot_q4_k_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        case DType::Q6_K: vec_dot_q6_k_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        default: return false;
    }
#else
    (void)b_dt; (void)a_q8; (void)row0; (void)row1; (void)row2; (void)row3; (void)k; (void)out;
    return false;
#endif
}

float vec_dot_mxfp4_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) return vec_dot_mxfp4_q8_1_vnni(a_q8, b_row, k);
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())    return vec_dot_mxfp4_q8_1_avxvnni(a_q8, b_row, k);
#endif
    if (quant_has_avx2_fma_f16c()) return vec_dot_mxfp4_q8_1_avx2(a_q8, b_row, k);
#endif
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockMXFP4*>(b_row);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        if (a_q8[b].d == 0.0f) continue;
        int32_t dot = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t pk = blks[b].qs[j];
            dot += static_cast<int32_t>(kValuesMxfp4[pk & 0x0Fu]) * static_cast<int32_t>(a_q8[b].qs[j]);
            dot += static_cast<int32_t>(kValuesMxfp4[pk >> 4])    * static_cast<int32_t>(a_q8[b].qs[j + 16]);
        }
        total += e8m0_to_f32_half(blks[b].e) * a_q8[b].d * static_cast<float>(dot);
    }
    return total;
}



void pack_mxfp4_split(const uint8_t* src, uint32_t N, uint32_t K,
                      std::size_t src_row_bytes, uint32_t col_blk_start,
                      uint8_t* dst) noexcept {
    const uint32_t nb = K >> 5u;
    const std::size_t nib_rb = static_cast<std::size_t>(K >> 1u);
    uint8_t* dst_nib = dst;
    uint8_t* dst_sc  = dst + static_cast<std::size_t>(N) * nib_rb;
    for (uint32_t r = 0u; r < N; ++r) {
        const uint8_t* s = src + static_cast<std::size_t>(r) * src_row_bytes
                         + static_cast<std::size_t>(col_blk_start) * 17u;
        uint8_t* dn = dst_nib + static_cast<std::size_t>(r) * nib_rb;
        uint8_t* ds = dst_sc  + static_cast<std::size_t>(r) * nb;
        for (uint32_t b = 0u; b < nb; ++b) {
            ds[b] = s[b * 17u];
            std::memcpy(dn + b * 16u, s + b * 17u + 1u, 16u);
        }
    }
}

float vec_dot_nvfp4_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb64 = k >> 6;
    const auto* blks = static_cast<const BlockNVFP4*>(b_row);
    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    static constexpr int8_t kE2m1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    float total = 0.0f;
    for (uint32_t b = 0; b < nb64; ++b) {
        const float d_blk = blks[b].d;
        for (int sb = 0; sb < 4; ++sb) {
            const BlockQ8_1& aq = a_q8[b * 2u + static_cast<uint32_t>(sb >> 1)];
            if (aq.d == 0.0f) continue;
            const int8_t* aqs = aq.qs + (sb & 1) * 16;
            const uint8_t* qp = blks[b].qs + sb * 8;
            int32_t dot = 0;
            for (int j = 0; j < 8; ++j) {
                const uint8_t pk = qp[j];
                dot += static_cast<int32_t>(kE2m1x2[pk & 0x0Fu]) * static_cast<int32_t>(aqs[2 * j + 0]);
                dot += static_cast<int32_t>(kE2m1x2[pk >> 4])    * static_cast<int32_t>(aqs[2 * j + 1]);
            }
            total += static_cast<float>(dot) * (aq.d * d_blk * fp8_half[blks[b].sc[sb] & 0x7Fu]);
        }
    }
    return total;
}


#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline __m512i hsum4x4_512(__m512i dp0, __m512i dp1, __m512i dp2, __m512i dp3) noexcept {
    const __m512i t0  = _mm512_unpacklo_epi32(dp0, dp1);
    const __m512i t1  = _mm512_unpackhi_epi32(dp0, dp1);
    const __m512i t2  = _mm512_unpacklo_epi32(dp2, dp3);
    const __m512i t3  = _mm512_unpackhi_epi32(dp2, dp3);
    const __m512i s01 = _mm512_add_epi32(t0, t1);
    const __m512i s23 = _mm512_add_epi32(t2, t3);
    return _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline __m512i dec_nvfp4_w64_512(const uint8_t* ptr, __m256i lut_u8, __m256i m_lo) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    const __m256i ql  = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(raw, m_lo));
    const __m256i qh  = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo));
    // Output 128-bit lane order: [sb0, sb2, sb1, sb3] (0 cross-lane permutes!)
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi8(ql, qh)),
                              _mm256_unpackhi_epi8(ql, qh), 1);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline __m512 pack_4x128_f32(__m128 a0, __m128 a1, __m128 a2, __m128 a3) noexcept {
    __m512 v = _mm512_castps128_ps512(a0);
    v = _mm512_insertf32x4(v, a1, 1);
    v = _mm512_insertf32x4(v, a2, 2);
    v = _mm512_insertf32x4(v, a3, 3);
    return v;
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void store_acc512_to_f32x4(__m512 acc, float out[4]) noexcept {
    const __m128 a0 = _mm512_castps512_ps128(acc);
    const __m128 a1 = _mm512_extractf32x4_ps(acc, 1);
    const __m128 a2 = _mm512_extractf32x4_ps(acc, 2);
    const __m128 a3 = _mm512_extractf32x4_ps(acc, 3);
    _mm_storeu_ps(out, _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
}

template <bool IS_SPLIT, uint32_t MC>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static void vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl(
    const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t k,
    const void* r0, const void* r1, const void* r2, const void* r3, float out[][4]) noexcept {
    const uint32_t nb64 = k >> 6;
    const auto* b0 = static_cast<const BlockNVFP4*>(r0);
    const auto* b1 = static_cast<const BlockNVFP4*>(r1);
    const auto* b2 = static_cast<const BlockNVFP4*>(r2);
    const auto* b3 = static_cast<const BlockNVFP4*>(r3);
    const std::size_t qbytes = static_cast<std::size_t>(k) >> 1u;
    const auto* q0 = static_cast<const uint8_t*>(r0); const uint8_t* sp0 = q0 + qbytes;
    const auto* q1 = static_cast<const uint8_t*>(r1); const uint8_t* sp1 = q1 + qbytes;
    const auto* q2 = static_cast<const uint8_t*>(r2); const uint8_t* sp2 = q2 + qbytes;
    const auto* q3 = static_cast<const uint8_t*>(r3); const uint8_t* sp3 = q3 + qbytes;

    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    const __m256i lut_u8 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i m_lo   = _mm256_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();
    const __m512i rep4   = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const uint32_t M = (MC > 0u) ? MC : m_cnt;
    __m512 acc[MC > 0u ? MC : 16u];
    for (uint32_t m = 0u; m < M; ++m) acc[m] = _mm512_setzero_ps();

    for (uint32_t b = 0u; b < nb64; ++b) {
        __m512i w0, w1, w2, w3;
        __m512 sc512;
        if constexpr (!IS_SPLIT) {
            w0 = dec_nvfp4_w64_512(b0[b].qs, lut_u8, m_lo);
            w1 = dec_nvfp4_w64_512(b1[b].qs, lut_u8, m_lo);
            w2 = dec_nvfp4_w64_512(b2[b].qs, lut_u8, m_lo);
            w3 = dec_nvfp4_w64_512(b3[b].qs, lut_u8, m_lo);
            const __m512 vd = _mm512_broadcast_f32x4(_mm_setr_ps(b0[b].d, b1[b].d, b2[b].d, b3[b].d));
            const __m128 s0 = _mm_setr_ps(fp8_half[b0[b].sc[0] & 0x7Fu], fp8_half[b1[b].sc[0] & 0x7Fu], fp8_half[b2[b].sc[0] & 0x7Fu], fp8_half[b3[b].sc[0] & 0x7Fu]);
            const __m128 s2 = _mm_setr_ps(fp8_half[b0[b].sc[2] & 0x7Fu], fp8_half[b1[b].sc[2] & 0x7Fu], fp8_half[b2[b].sc[2] & 0x7Fu], fp8_half[b3[b].sc[2] & 0x7Fu]);
            const __m128 s1 = _mm_setr_ps(fp8_half[b0[b].sc[1] & 0x7Fu], fp8_half[b1[b].sc[1] & 0x7Fu], fp8_half[b2[b].sc[1] & 0x7Fu], fp8_half[b3[b].sc[1] & 0x7Fu]);
            const __m128 s3 = _mm_setr_ps(fp8_half[b0[b].sc[3] & 0x7Fu], fp8_half[b1[b].sc[3] & 0x7Fu], fp8_half[b2[b].sc[3] & 0x7Fu], fp8_half[b3[b].sc[3] & 0x7Fu]);
            sc512 = _mm512_mul_ps(vd, pack_4x128_f32(s0, s2, s1, s3));
        } else {
            const std::size_t qoff = static_cast<std::size_t>(b) * 32u;
            const std::size_t soff = static_cast<std::size_t>(b) * 4u;
            w0 = dec_nvfp4_w64_512(q0 + qoff, lut_u8, m_lo);
            w1 = dec_nvfp4_w64_512(q1 + qoff, lut_u8, m_lo);
            w2 = dec_nvfp4_w64_512(q2 + qoff, lut_u8, m_lo);
            w3 = dec_nvfp4_w64_512(q3 + qoff, lut_u8, m_lo);
            const __m128 s0 = _mm_setr_ps(fp8_half[sp0[soff + 0u] & 0x7Fu], fp8_half[sp1[soff + 0u] & 0x7Fu], fp8_half[sp2[soff + 0u] & 0x7Fu], fp8_half[sp3[soff + 0u] & 0x7Fu]);
            const __m128 s2 = _mm_setr_ps(fp8_half[sp0[soff + 2u] & 0x7Fu], fp8_half[sp1[soff + 2u] & 0x7Fu], fp8_half[sp2[soff + 2u] & 0x7Fu], fp8_half[sp3[soff + 2u] & 0x7Fu]);
            const __m128 s1 = _mm_setr_ps(fp8_half[sp0[soff + 1u] & 0x7Fu], fp8_half[sp1[soff + 1u] & 0x7Fu], fp8_half[sp2[soff + 1u] & 0x7Fu], fp8_half[sp3[soff + 1u] & 0x7Fu]);
            const __m128 s3 = _mm_setr_ps(fp8_half[sp0[soff + 3u] & 0x7Fu], fp8_half[sp1[soff + 3u] & 0x7Fu], fp8_half[sp2[soff + 3u] & 0x7Fu], fp8_half[sp3[soff + 3u] & 0x7Fu]);
            sc512 = pack_4x128_f32(s0, s2, s1, s3);
        }
        const uint32_t qidx = b * 2u;
        for (uint32_t m = 0u; m < M; ++m) {
            const BlockQ8_1& aq0 = a_rows[m][qidx + 0u];
            const BlockQ8_1& aq1 = a_rows[m][qidx + 1u];
            const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq0.qs));
            const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq1.qs));
            const __m512i av_lin = _mm512_inserti64x4(_mm512_castsi256_si512(av0), av1, 1);
            const __m512i av = _mm512_shuffle_i32x4(av_lin, av_lin, 0xD8); // [sb0, sb2, sb1, sb3]
            const __m512i dp0 = _mm512_dpbusd_epi32(zero, w0, av);
            const __m512i dp1 = _mm512_dpbusd_epi32(zero, w1, av);
            const __m512i dp2 = _mm512_dpbusd_epi32(zero, w2, av);
            const __m512i dp3 = _mm512_dpbusd_epi32(zero, w3, av);
            const __m512i sums = hsum4x4_512(dp0, dp1, dp2, dp3);
            const __m512  da   = _mm512_permutexvar_ps(rep4, _mm512_castps128_ps512(_mm_setr_ps(aq0.d, aq1.d, aq0.d, aq1.d)));
            const __m512i bias = _mm512_permutexvar_epi32(rep4, _mm512_castsi128_si512(_mm_setr_epi32(12 * aq0.sum_q0, 12 * aq1.sum_q0, 12 * aq0.sum_q1, 12 * aq1.sum_q1)));
            acc[m] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(sums, bias)), da), sc512, acc[m]);
        }
    }
    for (uint32_t m = 0u; m < M; ++m) store_acc512_to_f32x4(acc[m], out[m]);
}

template <bool IS_SPLIT, uint32_t MC>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static void vec_dot_nvfp4_q8_1_mx4_packed_avx512vnni_impl(
    const int8_t* a_qs, const float* a_meta, uint32_t m_stride, uint32_t m_cnt, uint32_t k,
    const void* r0, const void* r1, const void* r2, const void* r3, float out[][4]) noexcept {
    const uint32_t nb64 = k >> 6;
    const auto* b0 = static_cast<const BlockNVFP4*>(r0);
    const auto* b1 = static_cast<const BlockNVFP4*>(r1);
    const auto* b2 = static_cast<const BlockNVFP4*>(r2);
    const auto* b3 = static_cast<const BlockNVFP4*>(r3);
    const std::size_t qbytes = static_cast<std::size_t>(k) >> 1u;
    const auto* q0 = static_cast<const uint8_t*>(r0); const uint8_t* sp0 = q0 + qbytes;
    const auto* q1 = static_cast<const uint8_t*>(r1); const uint8_t* sp1 = q1 + qbytes;
    const auto* q2 = static_cast<const uint8_t*>(r2); const uint8_t* sp2 = q2 + qbytes;
    const auto* q3 = static_cast<const uint8_t*>(r3); const uint8_t* sp3 = q3 + qbytes;

    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    const __m256i lut_u8 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i m_lo   = _mm256_set1_epi8(0x0F);
    const __m512i zero   = _mm512_setzero_si512();
    const __m512i rep4   = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const uint32_t M = (MC > 0u) ? MC : m_cnt;
    __m512 acc[MC > 0u ? MC : 16u];
    for (uint32_t m = 0u; m < M; ++m) acc[m] = _mm512_setzero_ps();

    const std::size_t qs_step   = static_cast<std::size_t>(m_stride) * 64u;
    const std::size_t meta_step = static_cast<std::size_t>(m_stride) * 8u;
    const int8_t* aq_b = a_qs;
    const float*  am_b = a_meta;

    for (uint32_t b = 0u; b < nb64; ++b, aq_b += qs_step, am_b += meta_step) {
        __m512i w0, w1, w2, w3;
        __m512 sc512;
        if constexpr (!IS_SPLIT) {
            w0 = dec_nvfp4_w64_512(b0[b].qs, lut_u8, m_lo);
            w1 = dec_nvfp4_w64_512(b1[b].qs, lut_u8, m_lo);
            w2 = dec_nvfp4_w64_512(b2[b].qs, lut_u8, m_lo);
            w3 = dec_nvfp4_w64_512(b3[b].qs, lut_u8, m_lo);
            const __m512 vd = _mm512_broadcast_f32x4(_mm_setr_ps(b0[b].d, b1[b].d, b2[b].d, b3[b].d));
            const __m128 s0 = _mm_setr_ps(fp8_half[b0[b].sc[0] & 0x7Fu], fp8_half[b1[b].sc[0] & 0x7Fu], fp8_half[b2[b].sc[0] & 0x7Fu], fp8_half[b3[b].sc[0] & 0x7Fu]);
            const __m128 s2 = _mm_setr_ps(fp8_half[b0[b].sc[2] & 0x7Fu], fp8_half[b1[b].sc[2] & 0x7Fu], fp8_half[b2[b].sc[2] & 0x7Fu], fp8_half[b3[b].sc[2] & 0x7Fu]);
            const __m128 s1 = _mm_setr_ps(fp8_half[b0[b].sc[1] & 0x7Fu], fp8_half[b1[b].sc[1] & 0x7Fu], fp8_half[b2[b].sc[1] & 0x7Fu], fp8_half[b3[b].sc[1] & 0x7Fu]);
            const __m128 s3 = _mm_setr_ps(fp8_half[b0[b].sc[3] & 0x7Fu], fp8_half[b1[b].sc[3] & 0x7Fu], fp8_half[b2[b].sc[3] & 0x7Fu], fp8_half[b3[b].sc[3] & 0x7Fu]);
            sc512 = _mm512_mul_ps(vd, pack_4x128_f32(s0, s2, s1, s3));
        } else {
            const std::size_t qoff = static_cast<std::size_t>(b) * 32u;
            const std::size_t soff = static_cast<std::size_t>(b) * 4u;
            w0 = dec_nvfp4_w64_512(q0 + qoff, lut_u8, m_lo);
            w1 = dec_nvfp4_w64_512(q1 + qoff, lut_u8, m_lo);
            w2 = dec_nvfp4_w64_512(q2 + qoff, lut_u8, m_lo);
            w3 = dec_nvfp4_w64_512(q3 + qoff, lut_u8, m_lo);
            const __m128 s0 = _mm_setr_ps(fp8_half[sp0[soff + 0u] & 0x7Fu], fp8_half[sp1[soff + 0u] & 0x7Fu], fp8_half[sp2[soff + 0u] & 0x7Fu], fp8_half[sp3[soff + 0u] & 0x7Fu]);
            const __m128 s2 = _mm_setr_ps(fp8_half[sp0[soff + 2u] & 0x7Fu], fp8_half[sp1[soff + 2u] & 0x7Fu], fp8_half[sp2[soff + 2u] & 0x7Fu], fp8_half[sp3[soff + 2u] & 0x7Fu]);
            const __m128 s1 = _mm_setr_ps(fp8_half[sp0[soff + 1u] & 0x7Fu], fp8_half[sp1[soff + 1u] & 0x7Fu], fp8_half[sp2[soff + 1u] & 0x7Fu], fp8_half[sp3[soff + 1u] & 0x7Fu]);
            const __m128 s3 = _mm_setr_ps(fp8_half[sp0[soff + 3u] & 0x7Fu], fp8_half[sp1[soff + 3u] & 0x7Fu], fp8_half[sp2[soff + 3u] & 0x7Fu], fp8_half[sp3[soff + 3u] & 0x7Fu]);
            sc512 = pack_4x128_f32(s0, s2, s1, s3);
        }
        for (uint32_t m = 0u; m < M; ++m) {
            const __m512i av   = _mm512_loadu_si512(aq_b + static_cast<std::size_t>(m) * 64u);
            const __m512i dp0  = _mm512_dpbusd_epi32(zero, w0, av);
            const __m512i dp1  = _mm512_dpbusd_epi32(zero, w1, av);
            const __m512i dp2  = _mm512_dpbusd_epi32(zero, w2, av);
            const __m512i dp3  = _mm512_dpbusd_epi32(zero, w3, av);
            const __m512i sums = hsum4x4_512(dp0, dp1, dp2, dp3);
            const float*  mp   = am_b + static_cast<std::size_t>(m) * 8u;
            const __m512  da   = _mm512_permutexvar_ps(rep4, _mm512_castps128_ps512(_mm_loadu_ps(mp)));
            const __m512i bias = _mm512_permutexvar_epi32(rep4, _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mp + 4u))));
            acc[m] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(sums, bias)), da), sc512, acc[m]);
        }
    }
    for (uint32_t m = 0u; m < M; ++m) store_acc512_to_f32x4(acc[m], out[m]);
}

template <bool IS_SPLIT>
static void dispatch_nvfp4_mx4_avx512vnni(
    const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t k,
    const void* r0, const void* r1, const void* r2, const void* r3, float out[][4]) noexcept {
    switch (m_cnt) {
        case 1u:  vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<IS_SPLIT, 1u>(a_rows, 1u, k, r0, r1, r2, r3, out); return;
        case 2u:  vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<IS_SPLIT, 2u>(a_rows, 2u, k, r0, r1, r2, r3, out); return;
        case 3u:  vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<IS_SPLIT, 3u>(a_rows, 3u, k, r0, r1, r2, r3, out); return;
        case 4u:  vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<IS_SPLIT, 4u>(a_rows, 4u, k, r0, r1, r2, r3, out); return;
        case 8u:  vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<IS_SPLIT, 8u>(a_rows, 8u, k, r0, r1, r2, r3, out); return;
        case 12u: vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<IS_SPLIT, 12u>(a_rows, 12u, k, r0, r1, r2, r3, out); return;
        default:  vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<IS_SPLIT, 0u>(a_rows, m_cnt, k, r0, r1, r2, r3, out); return;
    }
}

template <bool IS_SPLIT>
static void dispatch_nvfp4_mx4_packed_avx512vnni(
    const int8_t* a_qs, const float* a_meta, uint32_t m_stride, uint32_t m_cnt, uint32_t k,
    const void* r0, const void* r1, const void* r2, const void* r3, float out[][4]) noexcept {
    switch (m_cnt) {
        case 12u: vec_dot_nvfp4_q8_1_mx4_packed_avx512vnni_impl<IS_SPLIT, 12u>(a_qs, a_meta, m_stride, 12u, k, r0, r1, r2, r3, out); return;
        case 8u:  vec_dot_nvfp4_q8_1_mx4_packed_avx512vnni_impl<IS_SPLIT, 8u>(a_qs, a_meta, m_stride, 8u, k, r0, r1, r2, r3, out); return;
        case 4u:  vec_dot_nvfp4_q8_1_mx4_packed_avx512vnni_impl<IS_SPLIT, 4u>(a_qs, a_meta, m_stride, 4u, k, r0, r1, r2, r3, out); return;
        case 3u:  vec_dot_nvfp4_q8_1_mx4_packed_avx512vnni_impl<IS_SPLIT, 3u>(a_qs, a_meta, m_stride, 3u, k, r0, r1, r2, r3, out); return;
        case 2u:  vec_dot_nvfp4_q8_1_mx4_packed_avx512vnni_impl<IS_SPLIT, 2u>(a_qs, a_meta, m_stride, 2u, k, r0, r1, r2, r3, out); return;
        default:  vec_dot_nvfp4_q8_1_mx4_packed_avx512vnni_impl<IS_SPLIT, 0u>(a_qs, a_meta, m_stride, m_cnt, k, r0, r1, r2, r3, out); return;
    }
}
#endif

void vec_dot_nvfp4_q8_1_x4(const BlockQ8_1* a_q8,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4]) noexcept {
    const uint32_t nb64 = k >> 6;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) {
        const BlockQ8_1* a1[1] = {a_q8};
        float o1[1][4];
        vec_dot_nvfp4_q8_1_mx4_avx512vnni_impl<false, 1u>(a1, 1u, k, row0, row1, row2, row3, o1);
        std::memcpy(out, o1[0], 4u * sizeof(float));
        return;
    }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_nvfp4_q8_1_x4_avxvnni(a_q8, nb64, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_nvfp4_q8_1_x4_avx2(a_q8, nb64, row0, row1, row2, row3, out); return; }
#endif
    out[0] = vec_dot_nvfp4_q8_1(a_q8, row0, k);
    out[1] = vec_dot_nvfp4_q8_1(a_q8, row1, k);
    out[2] = vec_dot_nvfp4_q8_1(a_q8, row2, k);
    out[3] = vec_dot_nvfp4_q8_1(a_q8, row3, k);
}

float vec_dot_nvfp4_split_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb32 = k >> 5;
    const auto* nibs = static_cast<const uint8_t*>(b_row);
    const uint8_t* sc = nibs + (k >> 1u);
    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    float total = 0.0f;
    for (uint32_t b = 0; b < nb32; ++b) {
        const BlockQ8_1& aq = a_q8[b];
        if (aq.d == 0.0f) continue;
        const uint8_t* qs = nibs + static_cast<std::size_t>(b) * 16u;
        int32_t s0 = 0, s1 = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t v = qs[j];
            s0 += static_cast<int32_t>(kE2M1x2[v & 0x0Fu]) * aq.qs[2u * j]
                + static_cast<int32_t>(kE2M1x2[v >> 4u])   * aq.qs[2u * j + 1u];
        }
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t v = qs[8u + j];
            s1 += static_cast<int32_t>(kE2M1x2[v & 0x0Fu]) * aq.qs[16u + 2u * j]
                + static_cast<int32_t>(kE2M1x2[v >> 4u])   * aq.qs[16u + 2u * j + 1u];
        }
        total += aq.d * (static_cast<float>(s0) * fp8_half[sc[b * 2u] & 0x7Fu] +
                         static_cast<float>(s1) * fp8_half[sc[b * 2u + 1u] & 0x7Fu]);
    }
    return total;
}

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
#define SI_DEF_NVFP4_4X4(FN_BLK, FN_SPLIT, TARGET_ATTR, DP_EXPR) \
[[maybe_unused]] __attribute__((target(TARGET_ATTR))) \
static void FN_BLK(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb64, \
                   const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const auto* b0 = static_cast<const BlockNVFP4*>(r0); \
    const auto* b1 = static_cast<const BlockNVFP4*>(r1); \
    const auto* b2 = static_cast<const BlockNVFP4*>(r2); \
    const auto* b3 = static_cast<const BlockNVFP4*>(r3); \
    const float* fp8_half = fp8_e4m3_pos_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    auto dec_w = [&](const uint8_t* ptr, __m256i& dst) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        dst = _mm256_set_m128i(_mm_unpackhi_epi8(ql, qh), _mm_unpacklo_epi8(ql, qh)); \
    }; \
    for (uint32_t b = 0; b < nb64; ++b) { \
        const __m128 vd_blk = _mm_setr_ps(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        for (int half = 0; half < 2; ++half) { \
            const int qoff = half * 16, s0i = half * 2, s1i = s0i + 1; \
            __m256i w0, w1, w2, w3; dec_w(b0[b].qs + qoff, w0); dec_w(b1[b].qs + qoff, w1); dec_w(b2[b].qs + qoff, w2); dec_w(b3[b].qs + qoff, w3); \
            const __m128 sc_lo = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s0i] & 0x7Fu], fp8_half[b1[b].sc[s0i] & 0x7Fu], fp8_half[b2[b].sc[s0i] & 0x7Fu], fp8_half[b3[b].sc[s0i] & 0x7Fu])); \
            const __m128 sc_hi = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s1i] & 0x7Fu], fp8_half[b1[b].sc[s1i] & 0x7Fu], fp8_half[b2[b].sc[s1i] & 0x7Fu], fp8_half[b3[b].sc[s1i] & 0x7Fu])); \
            const uint32_t qidx = b * 2u + static_cast<uint32_t>(half); \
            for (uint32_t m = 0; m < m_cnt; ++m) { \
                const BlockQ8_1& aq = a_rows[m][qidx]; \
                if (aq.d == 0.0f) continue; \
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
                const __m256i dp0 = DP_EXPR(w0, av), dp1 = DP_EXPR(w1, av), dp2 = DP_EXPR(w2, av), dp3 = DP_EXPR(w3, av); \
                const __m128i sum_lo = _mm_sub_epi32(hsum4x4_128(_mm256_castsi256_si128(dp0), _mm256_castsi256_si128(dp1), _mm256_castsi256_si128(dp2), _mm256_castsi256_si128(dp3)), _mm_set1_epi32(12 * aq.sum_q0)); \
                const __m128i sum_hi = _mm_sub_epi32(hsum4x4_128(_mm256_extracti128_si256(dp0, 1), _mm256_extracti128_si256(dp1, 1), _mm256_extracti128_si256(dp2, 1), _mm256_extracti128_si256(dp3, 1)), _mm_set1_epi32(12 * aq.sum_q1)); \
                acc[m] = _mm_fmadd_ps(_mm_fmadd_ps(_mm_cvtepi32_ps(sum_lo), sc_lo, _mm_mul_ps(_mm_cvtepi32_ps(sum_hi), sc_hi)), _mm_set1_ps(aq.d), acc[m]); \
            } \
        } \
    } \
    for (uint32_t m = 0; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_SPLIT(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t k, \
                     const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const uint32_t nb32 = k >> 5; \
    const std::size_t qbytes = k >> 1u; \
    const auto* q0 = static_cast<const uint8_t*>(r0); const uint8_t* s0 = q0 + qbytes; \
    const auto* q1 = static_cast<const uint8_t*>(r1); const uint8_t* s1 = q1 + qbytes; \
    const auto* q2 = static_cast<const uint8_t*>(r2); const uint8_t* s2 = q2 + qbytes; \
    const auto* q3 = static_cast<const uint8_t*>(r3); const uint8_t* s3 = q3 + qbytes; \
    const float* fp8_half = fp8_e4m3_pos_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    auto dec_w = [&](const uint8_t* ptr, __m256i& dst) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        dst = _mm256_set_m128i(_mm_unpackhi_epi8(ql, qh), _mm_unpacklo_epi8(ql, qh)); \
    }; \
    for (uint32_t b = 0; b < nb32; ++b) { \
        const std::size_t qoff = static_cast<std::size_t>(b) * 16u; \
        const uint32_t si0 = b * 2u, si1 = si0 + 1u; \
        __m256i w0, w1, w2, w3; dec_w(q0 + qoff, w0); dec_w(q1 + qoff, w1); dec_w(q2 + qoff, w2); dec_w(q3 + qoff, w3); \
        const __m128 sc_lo = _mm_setr_ps(fp8_half[s0[si0] & 0x7Fu], fp8_half[s1[si0] & 0x7Fu], fp8_half[s2[si0] & 0x7Fu], fp8_half[s3[si0] & 0x7Fu]); \
        const __m128 sc_hi = _mm_setr_ps(fp8_half[s0[si1] & 0x7Fu], fp8_half[s1[si1] & 0x7Fu], fp8_half[s2[si1] & 0x7Fu], fp8_half[s3[si1] & 0x7Fu]); \
        for (uint32_t m = 0; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_rows[m][b]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp0 = DP_EXPR(w0, av), dp1 = DP_EXPR(w1, av), dp2 = DP_EXPR(w2, av), dp3 = DP_EXPR(w3, av); \
            const __m128i sum_lo = _mm_sub_epi32(hsum4x4_128(_mm256_castsi256_si128(dp0), _mm256_castsi256_si128(dp1), _mm256_castsi256_si128(dp2), _mm256_castsi256_si128(dp3)), _mm_set1_epi32(12 * aq.sum_q0)); \
            const __m128i sum_hi = _mm_sub_epi32(hsum4x4_128(_mm256_extracti128_si256(dp0, 1), _mm256_extracti128_si256(dp1, 1), _mm256_extracti128_si256(dp2, 1), _mm256_extracti128_si256(dp3, 1)), _mm_set1_epi32(12 * aq.sum_q1)); \
            acc[m] = _mm_fmadd_ps(_mm_fmadd_ps(_mm_cvtepi32_ps(sum_lo), sc_lo, _mm_mul_ps(_mm_cvtepi32_ps(sum_hi), sc_hi)), _mm_set1_ps(aq.d), acc[m]); \
        } \
    } \
    for (uint32_t m = 0; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

#define SI_DP_VNNI256(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_AVX2(w, av)    _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_NVFP4_4X4(vec_dot_nvfp4_q8_1_4x4_avx512vnni, vec_dot_nvfp4_split_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_NVFP4_4X4(vec_dot_nvfp4_q8_1_4x4_avxvnni, vec_dot_nvfp4_split_q8_1_4x4_avxvnni, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_NVFP4_4X4(vec_dot_nvfp4_q8_1_4x4_avx2, vec_dot_nvfp4_split_q8_1_4x4_avx2, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_NVFP4_4X4
#undef SI_DP_VNNI256
#undef SI_DP_AVX2
#endif

void vec_dot_nvfp4_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                            const void* row0, const void* row1,
                            const void* row2, const void* row3,
                            uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u) {
        vec_dot_nvfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
        return;
    }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb64 = k >> 6;
    if (nb64 > 0u) {
        if (quant_has_avx512_vnni()) { dispatch_nvfp4_mx4_avx512vnni<false>(a_rows, m_cnt, k, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_nvfp4_q8_1_4x4_avxvnni(a_rows, m_cnt, nb64, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_nvfp4_q8_1_4x4_avx2(a_rows, m_cnt, nb64, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0; m < m_cnt; ++m) {
        vec_dot_nvfp4_q8_1_x4(a_rows[m], row0, row1, row2, row3, k, out[m]);
    }
}

void vec_dot_nvfp4_split_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if ((k & 31u) == 0u && k >= 32u) {
        if (quant_has_avx512_vnni()) {
            if ((k & 63u) == 0u) { dispatch_nvfp4_mx4_avx512vnni<true>(a_rows, m_cnt, k, row0, row1, row2, row3, out); return; }
            vec_dot_nvfp4_split_q8_1_4x4_avx512vnni(a_rows, m_cnt, k, row0, row1, row2, row3, out); return;
        }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())      { vec_dot_nvfp4_split_q8_1_4x4_avxvnni(a_rows, m_cnt, k, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_nvfp4_split_q8_1_4x4_avx2(a_rows, m_cnt, k, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0; m < m_cnt; ++m) {
        out[m][0] = vec_dot_nvfp4_split_q8_1(a_rows[m], row0, k);
        out[m][1] = vec_dot_nvfp4_split_q8_1(a_rows[m], row1, k);
        out[m][2] = vec_dot_nvfp4_split_q8_1(a_rows[m], row2, k);
        out[m][3] = vec_dot_nvfp4_split_q8_1(a_rows[m], row3, k);
    }
}

void vec_dot_mxfp4_q8_1_x4(const BlockQ8_1* a_q8,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni())   { vec_dot_mxfp4_q8_1_x4_avx512vnni_impl<false>(a_q8, nullptr, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_mxfp4_q8_1_x4_avxvnni_impl<false>(a_q8, nullptr, nb, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_mxfp4_q8_1_x4_avx2_impl<false>(a_q8, nullptr, nb, row0, row1, row2, row3, out); return; }
#endif
    out[0] = vec_dot_mxfp4_q8_1(a_q8, row0, k);
    out[1] = vec_dot_mxfp4_q8_1(a_q8, row1, k);
    out[2] = vec_dot_mxfp4_q8_1(a_q8, row2, k);
    out[3] = vec_dot_mxfp4_q8_1(a_q8, row3, k);
}

static void vec_dot_mxfp4_q8_1_mx4(const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                   const void* row0, const void* row1,
                                   const void* row2, const void* row3,
                                   uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u) {
        vec_dot_mxfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
        return;
    }
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni())   { vec_dot_mxfp4_q8_1_mx4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_mxfp4_q8_1_mx4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_mxfp4_q8_1_mx4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        vec_dot_mxfp4_q8_1_x4(a_rows[m], row0, row1, row2, row3, k, out[m]);
    }
}

void vec_dot_mxfp4_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                            const void* row0, const void* row1,
                            const void* row2, const void* row3,
                            uint32_t k, float out[4][4]) noexcept {
    vec_dot_mxfp4_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

void vec_dot_mxfp4_q8_1_sparse_x4(const BlockQ8_1* a_q8,
                                  const uint16_t* active_blks, uint32_t n_active,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  float out[4]) noexcept {
    if (n_active == 0u) {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni())   { vec_dot_mxfp4_q8_1_x4_avx512vnni_impl<true>(a_q8, active_blks, n_active, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_mxfp4_q8_1_x4_avxvnni_impl<true>(a_q8, active_blks, n_active, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_mxfp4_q8_1_x4_avx2_impl<true>(a_q8, active_blks, n_active, row0, row1, row2, row3, out); return; }
#endif
    static constexpr int8_t kMxfp4I8[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const void* rows[4] = {row0, row1, row2, row3};
    for (int r = 0; r < 4; ++r) {
        const auto* blks = static_cast<const BlockMXFP4*>(rows[r]);
        float total = 0.0f;
        for (uint32_t idx = 0; idx < n_active; ++idx) {
            const uint32_t b = active_blks[idx];
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t pk = blks[b].qs[j];
                dot += static_cast<int32_t>(kMxfp4I8[pk & 0x0F]) * static_cast<int32_t>(a_q8[b].qs[j]);
                dot += static_cast<int32_t>(kMxfp4I8[pk >> 4])   * static_cast<int32_t>(a_q8[b].qs[j + 16]);
            }
            total += e8m0_to_f32_half(blks[b].e) * a_q8[b].d * static_cast<float>(dot);
        }
        out[r] = total;
    }
}


#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
namespace {

__attribute__((target("avx2,fma,f16c")))
inline __m256i dot_s8_s8_avx2(__m256i w, __m256i a, __m256i ones16) noexcept {
    const __m256i aw = _mm256_sign_epi8(w, w);
    const __m256i sa = _mm256_sign_epi8(a, w);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), ones16);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i dot_u8_s8_avx2(__m256i u, __m256i a, __m256i ones16) noexcept {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, a), ones16);
}

// Unified 256-bit GGML Q8_1 1-row & 4-row micro-kernels (AVX2+FMA+F16C and AVX-VNNI VPDPBUSD).
#define SI_DEF_GGML_256_Q8_1(SFX, TARGET_ATTR, IS_VNNI, DP_U8_S8) \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q8_0_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* blks = static_cast<const BlockQ8_0*>(b_row); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    if constexpr (IS_VNNI) { \
        float total = 0.0f; \
        for (uint32_t b = 0; b < nb; ++b) { \
            if (a[b].d == 0.0f) continue; \
            const __m256i wu = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs)), v_xor); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
            const int32_t d0 = hsum8_i32_avx2(DP_U8_S8(wu, av)) - 128 * (a[b].sum_q0 + a[b].sum_q1); \
            total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0); \
        } \
        return total; \
    } else { \
        __m256 acc = _mm256_setzero_ps(); \
        for (uint32_t b = 0; b < nb; ++b) { \
            const __m256i p = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs)), \
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)), ones16); \
            acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(blks[b].d) * a[b].d), _mm256_cvtepi32_ps(p), acc); \
        } \
        return hsum256_ps_avx2(acc); \
    } \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q8_0_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* b0 = static_cast<const BlockQ8_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ8_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ8_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ8_0*>(r3); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    const __m128 v_neg128 = _mm_set1_ps(-128.0f); (void)v_neg128; \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        if constexpr (IS_VNNI) { if (a[b].d == 0.0f) continue; } \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        const __m128 vd = cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        if constexpr (IS_VNNI) { \
            const __m256i p0 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), v_xor), av); \
            const __m256i p1 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), v_xor), av); \
            const __m256i p2 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)), v_xor), av); \
            const __m256i p3 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)), v_xor), av); \
            acc = fmadd_q8_1_float_bias(acc, vd, v_neg128, hsum256_x4_epi32_avx2(p0, p1, p2, p3), a[b].d, a[b].s); \
        } else { \
            const __m256i p0 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), av, ones16); \
            const __m256i p1 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), av, ones16); \
            const __m256i p2 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)), av, ones16); \
            const __m256i p3 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)), av, ones16); \
            const __m128i d4 = hsum256_x4_epi32_avx2(p0, p1, p2, p3); \
            acc = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_set1_ps(a[b].d)), _mm_cvtepi32_ps(d4), acc); \
        } \
    } \
    _mm_storeu_ps(out, acc); \
} \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q4_0_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* blks = static_cast<const BlockQ4_0*>(b_row); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        if constexpr (IS_VNNI) { if (a[b].d == 0.0f) continue; } \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs)); \
        const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo), _mm_and_si128(raw, m_lo)); \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        const int32_t dot = hsum8_i32_avx2(DP_U8_S8(q, av)) - 8 * (a[b].sum_q0 + a[b].sum_q1); \
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(dot); \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q4_0_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* b0 = static_cast<const BlockQ4_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ4_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ4_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ4_0*>(r3); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m128 v_neg8 = _mm_set1_ps(-8.0f); \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        if constexpr (IS_VNNI) { if (a[b].d == 0.0f) continue; } \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        __m256i p4[4]; \
        const BlockQ4_0* brs[4] = {&b0[b], &b1[b], &b2[b], &b3[b]}; \
        for (int r = 0; r < 4; ++r) { \
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(brs[r]->qs)); \
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo), _mm_and_si128(raw, m_lo)); \
            p4[r] = DP_U8_S8(q, av); \
        } \
        acc = fmadd_q8_1_float_bias(acc, cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d), \
                                    v_neg8, hsum256_x4_epi32_avx2(p4[0], p4[1], p4[2], p4[3]), a[b].d, a[b].s); \
    } \
    _mm_storeu_ps(out, acc); \
} \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q4_k_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* blks = static_cast<const BlockQ4_K*>(b_row); \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        const float d = _cvtsh_ss(blks[b].d), dmin = _cvtsh_ss(blks[b].dmin); \
        const BlockQ8_1* ab = a + (b << 3); \
        float blk_acc = 0.0f, min_acc = 0.0f; \
        for (int g = 0; g < 4; ++g) { \
            const int s0 = g * 2, s1 = g * 2 + 1; \
            uint8_t sc0, m0, sc1, m1; \
            get_scale_min_k4(s0, blks[b].scales, sc0, m0); \
            get_scale_min_k4(s1, blks[b].scales, sc1, m1); \
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs + g * 32)); \
            const int32_t dot0 = hsum8_i32_avx2(DP_U8_S8(_mm256_and_si256(raw, m_lo), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs)))); \
            const int32_t dot1 = hsum8_i32_avx2(DP_U8_S8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)))); \
            blk_acc += static_cast<float>(sc0) * ab[s0].d * static_cast<float>(dot0) + \
                       static_cast<float>(sc1) * ab[s1].d * static_cast<float>(dot1); \
            min_acc += static_cast<float>(m0) * ab[s0].s + static_cast<float>(m1) * ab[s1].s; \
        } \
        total += d * blk_acc - dmin * min_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q4_k_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const BlockQ4_K* rows[4] = { \
        static_cast<const BlockQ4_K*>(r0), static_cast<const BlockQ4_K*>(r1), \
        static_cast<const BlockQ4_K*>(r2), static_cast<const BlockQ4_K*>(r3), \
    }; \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const BlockQ8_1* ab = a + (b << 3); \
        __m128 blk_acc = _mm_setzero_ps(), min_acc = _mm_setzero_ps(); \
        for (int g = 0; g < 4; ++g) { \
            const int s0 = g * 2, s1 = g * 2 + 1; \
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs)); \
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)); \
            __m256i plo[4], phi[4]; \
            for (int r = 0; r < 4; ++r) { \
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qs + g * 32)); \
                plo[r] = DP_U8_S8(_mm256_and_si256(raw, m_lo), a0); \
                phi[r] = DP_U8_S8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo), a1); \
            } \
            const __m128 d0 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(plo[0], plo[1], plo[2], plo[3])); \
            const __m128 d1 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(phi[0], phi[1], phi[2], phi[3])); \
            uint8_t sc0[4], m0[4], sc1[4], m1[4]; \
            for (int r = 0; r < 4; ++r) { \
                get_scale_min_k4(s0, rows[r][b].scales, sc0[r], m0[r]); \
                get_scale_min_k4(s1, rows[r][b].scales, sc1[r], m1[r]); \
            } \
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_setr_ps(sc0[0], sc0[1], sc0[2], sc0[3]), _mm_set1_ps(ab[s0].d)), d0, blk_acc); \
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_setr_ps(sc1[0], sc1[1], sc1[2], sc1[3]), _mm_set1_ps(ab[s1].d)), d1, blk_acc); \
            min_acc = _mm_fmadd_ps(_mm_setr_ps(m0[0], m0[1], m0[2], m0[3]), _mm_set1_ps(ab[s0].s), min_acc); \
            min_acc = _mm_fmadd_ps(_mm_setr_ps(m1[0], m1[1], m1[2], m1[3]), _mm_set1_ps(ab[s1].s), min_acc); \
        } \
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        const __m128 vm = cvt_f16x4_f16c(rows[0][b].dmin, rows[1][b].dmin, rows[2][b].dmin, rows[3][b].dmin); \
        acc = _mm_fmadd_ps(vd, blk_acc, _mm_fnmadd_ps(vm, min_acc, acc)); \
    } \
    _mm_storeu_ps(out, acc); \
} \
__attribute__((target(TARGET_ATTR))) \
inline float q6k_one_##SFX(__m256i qv, const BlockQ8_1& an, const int8_t* sc2, __m256i ones16, __m256i zero) noexcept { \
    (void)ones16; (void)zero; \
    const __m256i p = DP_U8_S8(qv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an.qs))); \
    const int32_t d0 = hsum4_i32_avx2(_mm256_castsi256_si128(p)) - 32 * an.sum_q0; \
    const int32_t d1 = hsum4_i32_avx2(_mm256_extracti128_si256(p, 1)) - 32 * an.sum_q1; \
    return an.d * static_cast<float>(sc2[0] * d0 + sc2[1] * d1); \
} \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q6_k_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* blks = static_cast<const BlockQ6_K*>(b_row); \
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F), m_hi2 = _mm256_set1_epi8(0x03); \
    const __m256i ones16 = _mm256_set1_epi16(1), zero = _mm256_setzero_si256(); \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        const float d = _cvtsh_ss(blks[b].d); \
        const BlockQ8_1* ab = a + (b << 3); \
        float blk_acc = 0.0f; \
        for (int n = 0; n < 2; ++n) { \
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].ql + n * 64)); \
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].ql + n * 64 + 32)); \
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qh + n * 32)); \
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo4), _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4)); \
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4)); \
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4)); \
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4)); \
            const BlockQ8_1* an = ab + n * 4; \
            const int8_t* scn = blks[b].scales + n * 8; \
            blk_acc += q6k_one_##SFX(q1, an[0], scn + 0, ones16, zero) + q6k_one_##SFX(q2, an[1], scn + 2, ones16, zero) \
                     + q6k_one_##SFX(q3, an[2], scn + 4, ones16, zero) + q6k_one_##SFX(q4, an[3], scn + 6, ones16, zero); \
        } \
        total += d * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q6_k_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const BlockQ6_K* rows[4] = { \
        static_cast<const BlockQ6_K*>(r0), static_cast<const BlockQ6_K*>(r1), \
        static_cast<const BlockQ6_K*>(r2), static_cast<const BlockQ6_K*>(r3), \
    }; \
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F), m_hi2 = _mm256_set1_epi8(0x03); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const BlockQ8_1* ab = a + (b << 3); \
        __m128 ba[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
        for (int n = 0; n < 2; ++n) { \
            const BlockQ8_1* an = ab + n * 4; \
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[0].qs)); \
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[1].qs)); \
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[2].qs)); \
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[3].qs)); \
            const __m128i b_lo = _mm_setr_epi32(32 * an[0].sum_q0, 32 * an[1].sum_q0, 32 * an[2].sum_q0, 32 * an[3].sum_q0); \
            const __m128i b_hi = _mm_setr_epi32(32 * an[0].sum_q1, 32 * an[1].sum_q1, 32 * an[2].sum_q1, 32 * an[3].sum_q1); \
            const __m128 ad4 = _mm_setr_ps(an[0].d, an[1].d, an[2].d, an[3].d); \
            for (int r = 0; r < 4; ++r) { \
                const uint8_t* ql = rows[r][b].ql + n * 64; \
                const uint8_t* qh = rows[r][b].qh + n * 32; \
                const int8_t* scn = rows[r][b].scales + n * 8; \
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql)); \
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32)); \
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh)); \
                const __m256i p0 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(ql0, m_lo4), _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4)), a0); \
                const __m256i p1 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(ql1, m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4)), a1); \
                const __m256i p2 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4)), a2); \
                const __m256i p3 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4)), a3); \
                const __m128i dlo = _mm_sub_epi32(hsum4x4_128(_mm256_castsi256_si128(p0), _mm256_castsi256_si128(p1), _mm256_castsi256_si128(p2), _mm256_castsi256_si128(p3)), b_lo); \
                const __m128i dhi = _mm_sub_epi32(hsum4x4_128(_mm256_extracti128_si256(p0, 1), _mm256_extracti128_si256(p1, 1), _mm256_extracti128_si256(p2, 1), _mm256_extracti128_si256(p3, 1)), b_hi); \
                const __m128i slo = _mm_setr_epi32(scn[0], scn[2], scn[4], scn[6]); \
                const __m128i shi = _mm_setr_epi32(scn[1], scn[3], scn[5], scn[7]); \
                const __m128i sum = _mm_add_epi32(_mm_mullo_epi32(slo, dlo), _mm_mullo_epi32(shi, dhi)); \
                ba[r] = _mm_fmadd_ps(ad4, _mm_cvtepi32_ps(sum), ba[r]); \
            } \
        } \
        _MM_TRANSPOSE4_PS(ba[0], ba[1], ba[2], ba[3]); \
        const __m128 ba_sum = _mm_add_ps(_mm_add_ps(ba[0], ba[1]), _mm_add_ps(ba[2], ba[3])); \
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        acc = _mm_fmadd_ps(vd, ba_sum, acc); \
    } \
    _mm_storeu_ps(out, acc); \
}

#define SI_DP256_AVX2(u, s) dot_u8_s8_avx2((u), (s), ones16)
#define SI_DP256_VNNI(u, s) _mm256_dpbusd_epi32(zero, (u), (s))
SI_DEF_GGML_256_Q8_1(avx2, "avx2,fma,f16c", false, SI_DP256_AVX2)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_GGML_256_Q8_1(avxvnni, "avx2,avxvnni,fma,f16c", true, SI_DP256_VNNI)
#endif
#undef SI_DEF_GGML_256_Q8_1
#undef SI_DP256_AVX2
#undef SI_DP256_VNNI

// Unified 4x4 multi-token Q8_0 / Q4_K / Q6_K micro-kernels (reads 4 weight rows ONCE across up to 4 tokens).
#define SI_DEF_Q8_0_4X4(FN_NAME, TARGET_ATTR, IS_VNNI) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const auto* b0 = static_cast<const BlockQ8_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ8_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ8_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ8_0*>(r3); \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 v_neg128 = _mm_set1_ps(-128.0f); (void)v_neg128; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)); \
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)); \
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)); \
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)); \
        if constexpr (IS_VNNI) { \
            w0 = _mm256_xor_si256(w0, v_xor); w1 = _mm256_xor_si256(w1, v_xor); \
            w2 = _mm256_xor_si256(w2, v_xor); w3 = _mm256_xor_si256(w3, v_xor); \
        } \
        const __m128 vd = cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_rows[m][b]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            if constexpr (IS_VNNI) { \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)); \
                acc[m] = fmadd_q8_1_float_bias(acc[m], vd, v_neg128, raw, aq.d, aq.s); \
            } else { \
                const __m128i d4 = hsum256_x4_epi32_avx2( \
                    dot_s8_s8_avx2(w0, av, ones16), dot_s8_s8_avx2(w1, av, ones16), \
                    dot_s8_s8_avx2(w2, av, ones16), dot_s8_s8_avx2(w3, av, ones16)); \
                acc[m] = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_set1_ps(aq.d)), _mm_cvtepi32_ps(d4), acc[m]); \
            } \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

SI_DEF_Q8_0_4X4(vec_dot_q8_0_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", true)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q8_0_4X4(vec_dot_q8_0_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c", true)
#endif
SI_DEF_Q8_0_4X4(vec_dot_q8_0_q8_1_4x4_avx2, "avx2,fma,f16c", false)
#undef SI_DEF_Q8_0_4X4

#define SI_DEF_Q8_0_MX4(FN_NAME, TARGET_ATTR, IS_VNNI) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* a_blk_major, uint32_t m_stride, uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[][4]) noexcept { \
    if (nb == 0u || m_cnt == 0u) { \
        for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], _mm_setzero_ps()); \
        return; \
    } \
    const auto* b0 = static_cast<const BlockQ8_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ8_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ8_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ8_0*>(r3); \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 v_neg128 = _mm_set1_ps(-128.0f); (void)v_neg128; \
    alignas(16) __m128 acc[32]; \
    { \
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[0].qs)); \
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[0].qs)); \
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[0].qs)); \
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[0].qs)); \
        if constexpr (IS_VNNI) { \
            w0 = _mm256_xor_si256(w0, v_xor); w1 = _mm256_xor_si256(w1, v_xor); \
            w2 = _mm256_xor_si256(w2, v_xor); w3 = _mm256_xor_si256(w3, v_xor); \
        } \
        const __m128 vd = cvt_f16x4_f16c(b0[0].d, b1[0].d, b2[0].d, b3[0].d); \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_blk_major[m]; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            if constexpr (IS_VNNI) { \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)); \
                acc[m] = mul_q8_1_float_bias(vd, v_neg128, raw, aq.d, aq.s); \
            } else { \
                const __m128i d4 = hsum256_x4_epi32_avx2( \
                    dot_s8_s8_avx2(w0, av, ones16), dot_s8_s8_avx2(w1, av, ones16), \
                    dot_s8_s8_avx2(w2, av, ones16), dot_s8_s8_avx2(w3, av, ones16)); \
                acc[m] = _mm_mul_ps(_mm_mul_ps(vd, _mm_set1_ps(aq.d)), _mm_cvtepi32_ps(d4)); \
            } \
        } \
    } \
    for (uint32_t b = 1u; b < nb; ++b) { \
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)); \
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)); \
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)); \
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)); \
        if constexpr (IS_VNNI) { \
            w0 = _mm256_xor_si256(w0, v_xor); w1 = _mm256_xor_si256(w1, v_xor); \
            w2 = _mm256_xor_si256(w2, v_xor); w3 = _mm256_xor_si256(w3, v_xor); \
        } \
        const __m128 vd = cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        const BlockQ8_1* a_b = a_blk_major + static_cast<std::size_t>(b) * m_stride; \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_b[m]; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            if constexpr (IS_VNNI) { \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)); \
                acc[m] = fmadd_q8_1_float_bias(acc[m], vd, v_neg128, raw, aq.d, aq.s); \
            } else { \
                const __m128i d4 = hsum256_x4_epi32_avx2( \
                    dot_s8_s8_avx2(w0, av, ones16), dot_s8_s8_avx2(w1, av, ones16), \
                    dot_s8_s8_avx2(w2, av, ones16), dot_s8_s8_avx2(w3, av, ones16)); \
                acc[m] = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_set1_ps(aq.d)), _mm_cvtepi32_ps(d4), acc[m]); \
            } \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

SI_DEF_Q8_0_MX4(vec_dot_q8_0_q8_1_mx4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", true)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q8_0_MX4(vec_dot_q8_0_q8_1_mx4_avxvnni, "avx2,avxvnni,fma,f16c", true)
#endif
SI_DEF_Q8_0_MX4(vec_dot_q8_0_q8_1_mx4_avx2, "avx2,fma,f16c", false)
#undef SI_DEF_Q8_0_MX4

#define SI_DEF_Q8_0_MX4_PACKED(FN_NAME, TARGET_ATTR, IS_VNNI) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const int8_t* a_qs, const float* a_ds, uint32_t m_stride, uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[][4]) noexcept { \
    if (nb == 0u || m_cnt == 0u) { \
        for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], _mm_setzero_ps()); \
        return; \
    } \
    const auto* b0 = static_cast<const BlockQ8_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ8_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ8_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ8_0*>(r3); \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const std::size_t q_stride = static_cast<std::size_t>(m_stride) * 32u; \
    const std::size_t d_stride = static_cast<std::size_t>(m_stride) * 2u; \
    { \
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[0].qs)); \
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[0].qs)); \
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[0].qs)); \
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[0].qs)); \
        if constexpr (IS_VNNI) { \
            w0 = _mm256_xor_si256(w0, v_xor); w1 = _mm256_xor_si256(w1, v_xor); \
            w2 = _mm256_xor_si256(w2, v_xor); w3 = _mm256_xor_si256(w3, v_xor); \
        } \
        const __m128 vd = cvt_f16x4_f16c(b0[0].d, b1[0].d, b2[0].d, b3[0].d); \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_qs + static_cast<std::size_t>(m) * 32u)); \
            const float* dsp = a_ds + static_cast<std::size_t>(m) * 2u; \
            if constexpr (IS_VNNI) { \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)); \
                const __m128 term = _mm_fmadd_ps(_mm_broadcast_ss(dsp), _mm_cvtepi32_ps(raw), _mm_broadcast_ss(dsp + 1)); \
                _mm_storeu_ps(out[m], _mm_mul_ps(vd, term)); \
            } else { \
                const __m128i d4 = hsum256_x4_epi32_avx2( \
                    dot_s8_s8_avx2(w0, av, ones16), dot_s8_s8_avx2(w1, av, ones16), \
                    dot_s8_s8_avx2(w2, av, ones16), dot_s8_s8_avx2(w3, av, ones16)); \
                _mm_storeu_ps(out[m], _mm_mul_ps(_mm_mul_ps(vd, _mm_broadcast_ss(dsp)), _mm_cvtepi32_ps(d4))); \
            } \
        } \
    } \
    for (uint32_t b = 1u; b < nb; ++b) { \
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)); \
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)); \
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)); \
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)); \
        if constexpr (IS_VNNI) { \
            w0 = _mm256_xor_si256(w0, v_xor); w1 = _mm256_xor_si256(w1, v_xor); \
            w2 = _mm256_xor_si256(w2, v_xor); w3 = _mm256_xor_si256(w3, v_xor); \
        } \
        const __m128 vd = cvt_f16x4_f16c(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        const int8_t* qs_b = a_qs + static_cast<std::size_t>(b) * q_stride; \
        const float*  ds_b = a_ds + static_cast<std::size_t>(b) * d_stride; \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_b + static_cast<std::size_t>(m) * 32u)); \
            const float* dsp = ds_b + static_cast<std::size_t>(m) * 2u; \
            const __m128 prev = _mm_loadu_ps(out[m]); \
            if constexpr (IS_VNNI) { \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)); \
                const __m128 term = _mm_fmadd_ps(_mm_broadcast_ss(dsp), _mm_cvtepi32_ps(raw), _mm_broadcast_ss(dsp + 1)); \
                _mm_storeu_ps(out[m], _mm_fmadd_ps(vd, term, prev)); \
            } else { \
                const __m128i d4 = hsum256_x4_epi32_avx2( \
                    dot_s8_s8_avx2(w0, av, ones16), dot_s8_s8_avx2(w1, av, ones16), \
                    dot_s8_s8_avx2(w2, av, ones16), dot_s8_s8_avx2(w3, av, ones16)); \
                _mm_storeu_ps(out[m], _mm_fmadd_ps(_mm_mul_ps(vd, _mm_broadcast_ss(dsp)), _mm_cvtepi32_ps(d4), prev)); \
            } \
        } \
    } \
}

SI_DEF_Q8_0_MX4_PACKED(vec_dot_q8_0_q8_1_mx4_packed_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", true)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q8_0_MX4_PACKED(vec_dot_q8_0_q8_1_mx4_packed_avxvnni, "avx2,avxvnni,fma,f16c", true)
#endif
SI_DEF_Q8_0_MX4_PACKED(vec_dot_q8_0_q8_1_mx4_packed_avx2, "avx2,fma,f16c", false)
#undef SI_DEF_Q8_0_MX4_PACKED

#define SI_DEF_Q4_K_4X4(FN_NAME, TARGET_ATTR, DP_EXPR) \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME##_mc(const BlockQ8_1* const a_rows[4], uint32_t nb, \
                         const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const BlockQ4_K* rows[4] = { \
        static_cast<const BlockQ4_K*>(r0), static_cast<const BlockQ4_K*>(r1), \
        static_cast<const BlockQ4_K*>(r2), static_cast<const BlockQ4_K*>(r3), \
    }; \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[MC]; \
    for (uint32_t m = 0u; m < MC; ++m) acc[m] = _mm_setzero_ps(); \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        const __m128 vm = cvt_f16x4_f16c(rows[0][b].dmin, rows[1][b].dmin, rows[2][b].dmin, rows[3][b].dmin); \
        /* Process one 32-elem sub-block at a time (4 YMM weights + MC XMM acc + 2 XMM scales <= 14 regs, zero spills). */ \
        for (int g = 0; g < 4; ++g) { \
            for (int half = 0; half < 2; ++half) { \
                const uint32_t s = static_cast<uint32_t>(g * 2 + half); \
                uint8_t sc[4], mn[4]; \
                __m256i q[4]; \
                for (int r = 0; r < 4; ++r) { \
                    get_scale_min_k4(static_cast<int>(s), rows[r][b].scales, sc[r], mn[r]); \
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qs + g * 32)); \
                    q[r] = _mm256_and_si256(half ? _mm256_srli_epi16(raw, 4) : raw, m_lo); \
                } \
                const __m128 v_dsc = _mm_mul_ps(vd, _mm_setr_ps(sc[0], sc[1], sc[2], sc[3])); \
                const __m128 v_dm  = _mm_mul_ps(vm, _mm_setr_ps(mn[0], mn[1], mn[2], mn[3])); \
                const uint32_t a_idx = (b << 3) + s; \
                for (uint32_t m = 0u; m < MC; ++m) { \
                    const BlockQ8_1& a = a_rows[m][a_idx]; \
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs)); \
                    const __m128 dp = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(DP_EXPR(q[0], av), DP_EXPR(q[1], av), DP_EXPR(q[2], av), DP_EXPR(q[3], av))); \
                    acc[m] = _mm_fmadd_ps(_mm_mul_ps(v_dsc, _mm_set1_ps(a.d)), dp, _mm_fnmadd_ps(v_dm, _mm_set1_ps(a.s), acc[m])); \
                } \
            } \
        } \
    } \
    for (uint32_t m = 0u; m < MC; ++m) _mm_storeu_ps(out[m], acc[m]); \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    switch (m_cnt) { \
        case 1u: FN_NAME##_mc<1u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        case 2u: FN_NAME##_mc<2u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        case 3u: FN_NAME##_mc<3u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        default: FN_NAME##_mc<4u>(a_rows, nb, r0, r1, r2, r3, out); break; \
    } \
}

#define SI_DP_VNNI256(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_AVX2(w, av)    _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_Q4_K_4X4(vec_dot_q4_k_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q4_K_4X4(vec_dot_q4_k_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_VNNI256)
#endif
SI_DEF_Q4_K_4X4(vec_dot_q4_k_q8_1_4x4_avx2, "avx2,fma,f16c", SI_DP_AVX2)
#undef SI_DEF_Q4_K_4X4

// Unified 4x4 multi-token Q6_K micro-kernel (MC-templated + vectorized hsum4x4_128, zero acc spills).
#define SI_DEF_Q6_K_4X4(FN_NAME, TARGET_ATTR, DP_EXPR) \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME##_mc(const BlockQ8_1* const a_rows[4], uint32_t nb, \
                         const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const BlockQ6_K* rows[4] = { \
        static_cast<const BlockQ6_K*>(r0), static_cast<const BlockQ6_K*>(r1), \
        static_cast<const BlockQ6_K*>(r2), static_cast<const BlockQ6_K*>(r3), \
    }; \
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F), m_hi2 = _mm256_set1_epi8(0x03); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[MC]; \
    for (uint32_t m = 0u; m < MC; ++m) acc[m] = _mm_setzero_ps(); \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        for (int n = 0; n < 2; ++n) { \
            for (int q_idx = 0; q_idx < 4; ++q_idx) { \
                __m256i q[4]; \
                const int ql_off = n * 64 + ((q_idx & 1) ? 32 : 0); \
                const int qh_off = n * 32; \
                const int qh_sh  = q_idx * 2; \
                const bool hi_nib = (q_idx >= 2); \
                const int sc_off = n * 8 + q_idx * 2; \
                for (int r = 0; r < 4; ++r) { \
                    const __m256i qlv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].ql + ql_off)); \
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qh + qh_off)); \
                    const __m256i lo4 = _mm256_and_si256(hi_nib ? _mm256_srli_epi16(qlv, 4) : qlv, m_lo4); \
                    const __m256i hi2 = _mm256_and_si256(qh_sh ? _mm256_srli_epi16(qhv, qh_sh) : qhv, m_hi2); \
                    q[r] = _mm256_or_si256(lo4, _mm256_slli_epi16(hi2, 4)); \
                } \
                const __m128 v_slo = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_setr_epi32( \
                    rows[0][b].scales[sc_off], rows[1][b].scales[sc_off], \
                    rows[2][b].scales[sc_off], rows[3][b].scales[sc_off]))); \
                const __m128 v_shi = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_setr_epi32( \
                    rows[0][b].scales[sc_off + 1], rows[1][b].scales[sc_off + 1], \
                    rows[2][b].scales[sc_off + 1], rows[3][b].scales[sc_off + 1]))); \
                const uint32_t a_idx = (b << 3) + static_cast<uint32_t>(n * 4 + q_idx); \
                for (uint32_t m = 0u; m < MC; ++m) { \
                    const BlockQ8_1& a = a_rows[m][a_idx]; \
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs)); \
                    const __m256i p0 = DP_EXPR(q[0], av); \
                    const __m256i p1 = DP_EXPR(q[1], av); \
                    const __m256i p2 = DP_EXPR(q[2], av); \
                    const __m256i p3 = DP_EXPR(q[3], av); \
                    const __m128 dlo = _mm_cvtepi32_ps(_mm_sub_epi32( \
                        hsum4x4_128(_mm256_castsi256_si128(p0), _mm256_castsi256_si128(p1), \
                                    _mm256_castsi256_si128(p2), _mm256_castsi256_si128(p3)), \
                        _mm_set1_epi32(32 * a.sum_q0))); \
                    const __m128 dhi = _mm_cvtepi32_ps(_mm_sub_epi32( \
                        hsum4x4_128(_mm256_extracti128_si256(p0, 1), _mm256_extracti128_si256(p1, 1), \
                                    _mm256_extracti128_si256(p2, 1), _mm256_extracti128_si256(p3, 1)), \
                        _mm_set1_epi32(32 * a.sum_q1))); \
                    acc[m] = _mm_fmadd_ps(_mm_set1_ps(a.d), _mm_fmadd_ps(v_slo, dlo, _mm_mul_ps(v_shi, dhi)), acc[m]); \
                } \
            } \
        } \
    } \
    for (uint32_t m = 0u; m < MC; ++m) _mm_storeu_ps(out[m], acc[m]); \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    switch (m_cnt) { \
        case 1u: FN_NAME##_mc<1u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        case 2u: FN_NAME##_mc<2u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        case 3u: FN_NAME##_mc<3u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        default: FN_NAME##_mc<4u>(a_rows, nb, r0, r1, r2, r3, out); break; \
    } \
}

SI_DEF_Q6_K_4X4(vec_dot_q6_k_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q6_K_4X4(vec_dot_q6_k_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_VNNI256)
#endif
SI_DEF_Q6_K_4X4(vec_dot_q6_k_q8_1_4x4_avx2, "avx2,fma,f16c", SI_DP_AVX2)
#undef SI_DEF_Q6_K_4X4

// True 512-bit ZMM AVX-512 VNNI Q4_K mx4 (1..16 tokens x 4 rows):
// Loads each 32B nibble slice ONCE into a 512-bit ZMM (lo nibbles in low 256b, hi nibbles in high 256b)
// and computes 64 int8 MACs per _mm512_dpbusd_epi32 across up to 16 tokens in registers (4x fewer unpacks!).
template <uint32_t MC>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void vec_dot_q4_k_q8_1_mx4_avx512vnni_mc(const BlockQ8_1* const* a_rows, uint32_t nb,
                                                const void* r0, const void* r1,
                                                const void* r2, const void* r3, float out[][4]) noexcept {
    const BlockQ4_K* rows[4] = {
        static_cast<const BlockQ4_K*>(r0), static_cast<const BlockQ4_K*>(r1),
        static_cast<const BlockQ4_K*>(r2), static_cast<const BlockQ4_K*>(r3),
    };
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    const __m512i zero512 = _mm512_setzero_si512();
    __m128 acc[MC];
    for (uint32_t m = 0u; m < MC; ++m) acc[m] = _mm_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d);
        const __m128 vm = cvt_f16x4_f16c(rows[0][b].dmin, rows[1][b].dmin, rows[2][b].dmin, rows[3][b].dmin);
        for (int g = 0; g < 4; ++g) {
            const int s0 = g * 2, s1 = s0 + 1;
            uint8_t sc0[4], mn0[4], sc1[4], mn1[4];
            __m512i q64[4];
            for (int r = 0; r < 4; ++r) {
                get_scale_min_k4(s0, rows[r][b].scales, sc0[r], mn0[r]);
                get_scale_min_k4(s1, rows[r][b].scales, sc1[r], mn1[r]);
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qs + g * 32));
                const __m256i qlo = _mm256_and_si256(raw, m_lo);
                const __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo);
                q64[r] = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            }
            const __m128 v_dsc0 = _mm_mul_ps(vd, _mm_setr_ps(sc0[0], sc0[1], sc0[2], sc0[3]));
            const __m128 v_dm0  = _mm_mul_ps(vm, _mm_setr_ps(mn0[0], mn0[1], mn0[2], mn0[3]));
            const __m128 v_dsc1 = _mm_mul_ps(vd, _mm_setr_ps(sc1[0], sc1[1], sc1[2], sc1[3]));
            const __m128 v_dm1  = _mm_mul_ps(vm, _mm_setr_ps(mn1[0], mn1[1], mn1[2], mn1[3]));
            const uint32_t a_idx = (b << 3) + static_cast<uint32_t>(s0);
            for (uint32_t m = 0u; m < MC; ++m) {
                const BlockQ8_1& a0 = a_rows[m][a_idx];
                const BlockQ8_1& a1 = a_rows[m][a_idx + 1u];
                const __m512i av64 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs))),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs)), 1);
                const __m512i p0 = _mm512_dpbusd_epi32(zero512, q64[0], av64);
                const __m512i p1 = _mm512_dpbusd_epi32(zero512, q64[1], av64);
                const __m512i p2 = _mm512_dpbusd_epi32(zero512, q64[2], av64);
                const __m512i p3 = _mm512_dpbusd_epi32(zero512, q64[3], av64);
                const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
                const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
                const __m512i u0 = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
                const __m128i dp0 = _mm_add_epi32(_mm512_castsi512_si128(u0), _mm512_extracti32x4_epi32(u0, 1));
                const __m128i dp1 = _mm_add_epi32(_mm512_extracti32x4_epi32(u0, 2), _mm512_extracti32x4_epi32(u0, 3));
                __m128 r_m = _mm_fmadd_ps(_mm_mul_ps(v_dsc0, _mm_set1_ps(a0.d)), _mm_cvtepi32_ps(dp0),
                                          _mm_fnmadd_ps(v_dm0, _mm_set1_ps(a0.s), acc[m]));
                acc[m] = _mm_fmadd_ps(_mm_mul_ps(v_dsc1, _mm_set1_ps(a1.d)), _mm_cvtepi32_ps(dp1),
                                      _mm_fnmadd_ps(v_dm1, _mm_set1_ps(a1.s), r_m));
            }
        }
    }
    for (uint32_t m = 0u; m < MC; ++m) _mm_storeu_ps(out[m], acc[m]);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void vec_dot_q4_k_q8_1_mx4_avx512vnni(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb,
                                             const void* r0, const void* r1,
                                             const void* r2, const void* r3, float out[][4]) noexcept {
    if (m_cnt == 16u) { vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<16u>(a_rows, nb, r0, r1, r2, r3, out); return; }
    if (m_cnt == 12u) { vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<12u>(a_rows, nb, r0, r1, r2, r3, out); return; }
    if (m_cnt == 8u)  { vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<8u>(a_rows, nb, r0, r1, r2, r3, out); return; }
    if (m_cnt == 4u)  { vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<4u>(a_rows, nb, r0, r1, r2, r3, out); return; }
    if (m_cnt <= 4u) {
        switch (m_cnt) {
            case 1u: vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<1u>(a_rows, nb, r0, r1, r2, r3, out); return;
            case 2u: vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<2u>(a_rows, nb, r0, r1, r2, r3, out); return;
            default: vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<3u>(a_rows, nb, r0, r1, r2, r3, out); return;
        }
    }
    const BlockQ8_1* pad[16];
    float tmp[16][4];
    for (uint32_t i = 0u; i < m_cnt; ++i) pad[i] = a_rows[i];
    if (m_cnt <= 8u) {
        for (uint32_t i = m_cnt; i < 8u; ++i) pad[i] = a_rows[m_cnt - 1u];
        vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<8u>(pad, nb, r0, r1, r2, r3, tmp);
    } else if (m_cnt <= 12u) {
        for (uint32_t i = m_cnt; i < 12u; ++i) pad[i] = a_rows[m_cnt - 1u];
        vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<12u>(pad, nb, r0, r1, r2, r3, tmp);
    } else {
        for (uint32_t i = m_cnt; i < 16u; ++i) pad[i] = a_rows[m_cnt - 1u];
        vec_dot_q4_k_q8_1_mx4_avx512vnni_mc<16u>(pad, nb, r0, r1, r2, r3, tmp);
    }
    for (uint32_t i = 0u; i < m_cnt; ++i) std::memcpy(out[i], tmp[i], 4u * sizeof(float));
}

// AVX-512 VNNI Q6_K mx4 (1..16 tokens x 4 rows): 32 ZMM/YMM regs hold acc[16] + q[4] with zero spills (4x fewer bit-merges!).
template <uint32_t MC>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void vec_dot_q6_k_q8_1_mx4_avx512vnni_mc(const BlockQ8_1* const* a_rows, uint32_t nb,
                                                const void* r0, const void* r1,
                                                const void* r2, const void* r3, float out[][4]) noexcept {
    const BlockQ6_K* rows[4] = {
        static_cast<const BlockQ6_K*>(r0), static_cast<const BlockQ6_K*>(r1),
        static_cast<const BlockQ6_K*>(r2), static_cast<const BlockQ6_K*>(r3),
    };
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F), m_hi2 = _mm256_set1_epi8(0x03);
    const __m256i zero = _mm256_setzero_si256();
    __m128 acc[MC];
    for (uint32_t m = 0u; m < MC; ++m) acc[m] = _mm_setzero_ps();
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d);
        for (int n = 0; n < 2; ++n) {
            for (int q_idx = 0; q_idx < 4; ++q_idx) {
                __m256i q[4];
                const int ql_off = n * 64 + ((q_idx & 1) ? 32 : 0);
                const int qh_off = n * 32;
                const int qh_sh  = q_idx * 2;
                const bool hi_nib = (q_idx >= 2);
                const int sc_off = n * 8 + q_idx * 2;
                for (int r = 0; r < 4; ++r) {
                    const __m256i qlv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].ql + ql_off));
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qh + qh_off));
                    const __m256i lo4 = _mm256_and_si256(hi_nib ? _mm256_srli_epi16(qlv, 4) : qlv, m_lo4);
                    const __m256i hi2 = _mm256_and_si256(qh_sh ? _mm256_srli_epi16(qhv, qh_sh) : qhv, m_hi2);
                    q[r] = _mm256_or_si256(lo4, _mm256_slli_epi16(hi2, 4));
                }
                const __m128 v_slo = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_setr_epi32(
                    rows[0][b].scales[sc_off], rows[1][b].scales[sc_off],
                    rows[2][b].scales[sc_off], rows[3][b].scales[sc_off])));
                const __m128 v_shi = _mm_mul_ps(vd, _mm_cvtepi32_ps(_mm_setr_epi32(
                    rows[0][b].scales[sc_off + 1], rows[1][b].scales[sc_off + 1],
                    rows[2][b].scales[sc_off + 1], rows[3][b].scales[sc_off + 1])));
                const uint32_t a_idx = (b << 3) + static_cast<uint32_t>(n * 4 + q_idx);
                for (uint32_t m = 0u; m < MC; ++m) {
                    const BlockQ8_1& a = a_rows[m][a_idx];
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
                    const __m256i p0 = _mm256_dpbusd_epi32(zero, q[0], av);
                    const __m256i p1 = _mm256_dpbusd_epi32(zero, q[1], av);
                    const __m256i p2 = _mm256_dpbusd_epi32(zero, q[2], av);
                    const __m256i p3 = _mm256_dpbusd_epi32(zero, q[3], av);
                    const __m128 dlo = _mm_cvtepi32_ps(_mm_sub_epi32(
                        hsum4x4_128(_mm256_castsi256_si128(p0), _mm256_castsi256_si128(p1),
                                    _mm256_castsi256_si128(p2), _mm256_castsi256_si128(p3)),
                        _mm_set1_epi32(32 * a.sum_q0)));
                    const __m128 dhi = _mm_cvtepi32_ps(_mm_sub_epi32(
                        hsum4x4_128(_mm256_extracti128_si256(p0, 1), _mm256_extracti128_si256(p1, 1),
                                    _mm256_extracti128_si256(p2, 1), _mm256_extracti128_si256(p3, 1)),
                        _mm_set1_epi32(32 * a.sum_q1)));
                    acc[m] = _mm_fmadd_ps(_mm_set1_ps(a.d), _mm_fmadd_ps(v_slo, dlo, _mm_mul_ps(v_shi, dhi)), acc[m]);
                }
            }
        }
    }
    for (uint32_t m = 0u; m < MC; ++m) _mm_storeu_ps(out[m], acc[m]);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void vec_dot_q6_k_q8_1_mx4_avx512vnni(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb,
                                             const void* r0, const void* r1,
                                             const void* r2, const void* r3, float out[][4]) noexcept {
    if (m_cnt == 16u) { vec_dot_q6_k_q8_1_mx4_avx512vnni_mc<16u>(a_rows, nb, r0, r1, r2, r3, out); return; }
    if (m_cnt == 12u) { vec_dot_q6_k_q8_1_mx4_avx512vnni_mc<12u>(a_rows, nb, r0, r1, r2, r3, out); return; }
    if (m_cnt == 8u)  { vec_dot_q6_k_q8_1_mx4_avx512vnni_mc<8u>(a_rows, nb, r0, r1, r2, r3, out); return; }
    if (m_cnt <= 4u) {
        vec_dot_q6_k_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, r0, r1, r2, r3, out);
        return;
    }
    const BlockQ8_1* pad[16];
    float tmp[16][4];
    for (uint32_t i = 0u; i < m_cnt; ++i) pad[i] = a_rows[i];
    if (m_cnt <= 8u) {
        for (uint32_t i = m_cnt; i < 8u; ++i) pad[i] = a_rows[m_cnt - 1u];
        vec_dot_q6_k_q8_1_mx4_avx512vnni_mc<8u>(pad, nb, r0, r1, r2, r3, tmp);
    } else if (m_cnt <= 12u) {
        for (uint32_t i = m_cnt; i < 12u; ++i) pad[i] = a_rows[m_cnt - 1u];
        vec_dot_q6_k_q8_1_mx4_avx512vnni_mc<12u>(pad, nb, r0, r1, r2, r3, tmp);
    } else {
        for (uint32_t i = m_cnt; i < 16u; ++i) pad[i] = a_rows[m_cnt - 1u];
        vec_dot_q6_k_q8_1_mx4_avx512vnni_mc<16u>(pad, nb, r0, r1, r2, r3, tmp);
    }
    for (uint32_t i = 0u; i < m_cnt; ++i) std::memcpy(out[i], tmp[i], 4u * sizeof(float));
}

// Unified 256-bit Q5_K Q8_1 1-row and MC-templated 4x4 multi-token kernels (AVX-512 VNNI / AVX-VNNI / AVX2).
// Loads qh/qs per sub-block directly from L1D and shifts bit S directly into bit 4 via q5k_hi_bit<S>,
// avoiding 8 live qh_b[4]+raw_g[4] YMMs and eliminating stack spills.
#define SI_Q5K_1R_STEP(G, DP_EXPR) do { \
    constexpr int S0 = (G) * 2, S1 = S0 + 1; \
    uint8_t sc0, m0, sc1, m1; \
    get_scale_min_k4(S0, blks[b].scales, sc0, m0); \
    get_scale_min_k4(S1, blks[b].scales, sc1, m1); \
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs + (G) * 32)); \
    const __m256i q0 = _mm256_or_si256(_mm256_and_si256(raw, m_lo), q5k_hi_bit<S0>(qh, v16)); \
    const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo), q5k_hi_bit<S1>(qh, v16)); \
    const int32_t dp0 = hsum8_i32_avx2(DP_EXPR(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[S0].qs)))); \
    const int32_t dp1 = hsum8_i32_avx2(DP_EXPR(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[S1].qs)))); \
    blk_acc += ab[S0].d * static_cast<float>(static_cast<int32_t>(sc0) * dp0) + \
               ab[S1].d * static_cast<float>(static_cast<int32_t>(sc1) * dp1); \
    min_acc += static_cast<float>(m0) * ab[S0].s + static_cast<float>(m1) * ab[S1].s; \
} while (0)

#define SI_Q5K_4X4_STEP(S, DP_EXPR) do { \
    constexpr int G = (S) >> 1; \
    constexpr int HALF = (S) & 1; \
    uint8_t sc[4], mn[4]; \
    __m256i q[4]; \
    for (int r = 0; r < 4; ++r) { \
        get_scale_min_k4((S), rows[r][b].scales, sc[r], mn[r]); \
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qs + G * 32)); \
        const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qh)); \
        const __m256i lo4 = _mm256_and_si256(HALF ? _mm256_srli_epi16(raw, 4) : raw, m_lo); \
        q[r] = _mm256_or_si256(lo4, q5k_hi_bit<(S)>(qhv, v16)); \
    } \
    const __m128 v_dsc = _mm_mul_ps(vd, _mm_setr_ps(sc[0], sc[1], sc[2], sc[3])); \
    const __m128 v_dm  = _mm_mul_ps(vm, _mm_setr_ps(mn[0], mn[1], mn[2], mn[3])); \
    const uint32_t a_idx = (b << 3) + static_cast<uint32_t>(S); \
    for (uint32_t m = 0u; m < MC; ++m) { \
        const BlockQ8_1& a = a_rows[m][a_idx]; \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs)); \
        const __m128 dp = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(DP_EXPR(q[0], av), DP_EXPR(q[1], av), DP_EXPR(q[2], av), DP_EXPR(q[3], av))); \
        acc[m] = _mm_fmadd_ps(_mm_mul_ps(v_dsc, _mm_set1_ps(a.d)), dp, _mm_fnmadd_ps(v_dm, _mm_set1_ps(a.s), acc[m])); \
    } \
} while (0)

#define SI_DEF_Q5_K_Q8_1(SFX, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static float vec_dot_q5_k_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* blks = static_cast<const BlockQ5_K*>(b_row); \
    const __m256i m_lo = _mm256_set1_epi8(0x0F), v16 = _mm256_set1_epi8(16); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const float d = _cvtsh_ss(blks[b].d), dmin = _cvtsh_ss(blks[b].dmin); \
        const BlockQ8_1* ab = a + (b << 3); \
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qh)); \
        float blk_acc = 0.0f, min_acc = 0.0f; \
        SI_Q5K_1R_STEP(0, DP_EXPR); SI_Q5K_1R_STEP(1, DP_EXPR); \
        SI_Q5K_1R_STEP(2, DP_EXPR); SI_Q5K_1R_STEP(3, DP_EXPR); \
        total += d * blk_acc - dmin * min_acc; \
    } \
    return total; \
} \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void vec_dot_q5_k_q8_1_4x4_##SFX##_mc(const BlockQ8_1* const a_rows[4], uint32_t nb, \
                                             const void* r0, const void* r1, const void* r2, const void* r3, \
                                             float out[4][4]) noexcept { \
    const BlockQ5_K* rows[4] = { \
        static_cast<const BlockQ5_K*>(r0), static_cast<const BlockQ5_K*>(r1), \
        static_cast<const BlockQ5_K*>(r2), static_cast<const BlockQ5_K*>(r3), \
    }; \
    const __m256i m_lo = _mm256_set1_epi8(0x0F), v16 = _mm256_set1_epi8(16); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[MC]; \
    for (uint32_t m = 0u; m < MC; ++m) acc[m] = _mm_setzero_ps(); \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const __m128 vd = cvt_f16x4_f16c(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        const __m128 vm = cvt_f16x4_f16c(rows[0][b].dmin, rows[1][b].dmin, rows[2][b].dmin, rows[3][b].dmin); \
        SI_Q5K_4X4_STEP(0, DP_EXPR); SI_Q5K_4X4_STEP(1, DP_EXPR); \
        SI_Q5K_4X4_STEP(2, DP_EXPR); SI_Q5K_4X4_STEP(3, DP_EXPR); \
        SI_Q5K_4X4_STEP(4, DP_EXPR); SI_Q5K_4X4_STEP(5, DP_EXPR); \
        SI_Q5K_4X4_STEP(6, DP_EXPR); SI_Q5K_4X4_STEP(7, DP_EXPR); \
    } \
    for (uint32_t m = 0u; m < MC; ++m) _mm_storeu_ps(out[m], acc[m]); \
} \
__attribute__((target(TARGET_ATTR))) \
static void vec_dot_q5_k_q8_1_4x4_##SFX(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                                        const void* r0, const void* r1, const void* r2, const void* r3, \
                                        float out[4][4]) noexcept { \
    switch (m_cnt) { \
        case 1u: vec_dot_q5_k_q8_1_4x4_##SFX##_mc<1u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        case 2u: vec_dot_q5_k_q8_1_4x4_##SFX##_mc<2u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        case 3u: vec_dot_q5_k_q8_1_4x4_##SFX##_mc<3u>(a_rows, nb, r0, r1, r2, r3, out); break; \
        default: vec_dot_q5_k_q8_1_4x4_##SFX##_mc<4u>(a_rows, nb, r0, r1, r2, r3, out); break; \
    } \
}

SI_DEF_Q5_K_Q8_1(avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q5_K_Q8_1(avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_VNNI256)
#endif
SI_DEF_Q5_K_Q8_1(avx2, "avx2,fma,f16c", SI_DP_AVX2)
#undef SI_DEF_Q5_K_Q8_1
#undef SI_Q5K_1R_STEP
#undef SI_Q5K_4X4_STEP
#undef SI_DP_VNNI256
#undef SI_DP_AVX2

} // namespace
#endif

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
namespace {
using rad_ggml_tbl::rad_ggml_iq3xxs_grid;

// Compile-time 1 KiB sign-byte LUT for IQ3_XXS (L1D-resident, cache-line aligned):
// entry i expands the 8 even-parity sign bits of rad_ggml_ksigns_iq2xs[i] into
// 8 signed bytes (+1 for bit 0, -1 for bit 1), enabling single-instruction _mm256_sign_epi8
// and freeing 2 live YMM constant registers (shuf_s, bit_m) plus 5 vector ops per unit.
alignas(64) static constexpr std::array<uint64_t, 128> kIq3Sign8Lut = []() consteval {
    std::array<uint64_t, 128> t{};
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint32_t ks = i | (static_cast<uint32_t>(std::popcount(i) & 1) << 7);
        uint64_t v = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint64_t sb = ((ks >> b) & 1u) ? 0xFFull : 0x01ull;
            v |= sb << (b * 8u);
        }
        t[i] = v;
    }
    return t;
}();

#define SI_IQ3_DECODE_UNIT(B_PTR, U_IDX, AUX_VAR, UGRID_VAR, SVEC_VAR) \
    uint32_t AUX_VAR; std::memcpy(&(AUX_VAR), (B_PTR) + 66u + ((U_IDX) << 2), 4); \
    const uint8_t* const _qsp = (B_PTR) + 2u + ((U_IDX) << 3); \
    const __m256i UGRID_VAR = _mm256_setr_epi32( \
        static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[0]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[1]]), \
        static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[2]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[3]]), \
        static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[4]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[5]]), \
        static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[6]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[_qsp[7]])); \
    const __m128i _slo = _mm_set_epi64x( \
        static_cast<long long>(kIq3Sign8Lut[((AUX_VAR) >> 7) & 127u]), \
        static_cast<long long>(kIq3Sign8Lut[(AUX_VAR) & 127u])); \
    const __m128i _shi = _mm_set_epi64x( \
        static_cast<long long>(kIq3Sign8Lut[((AUX_VAR) >> 21) & 127u]), \
        static_cast<long long>(kIq3Sign8Lut[((AUX_VAR) >> 14) & 127u])); \
    const __m256i SVEC_VAR = _mm256_set_m128i(_shi, _slo)

#define SI_IQ3_APPLY_SIGN(V, SVEC) _mm256_sign_epi8((V), (SVEC))

#define SI_IQ4_DECODE_W256(QP_PTR, W256_VAR) \
    const __m128i _raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QP_PTR)); \
    const __m256i _nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(_raw, 4), _raw), m_lo_256); \
    const __m256i W256_VAR = _mm256_shuffle_epi8(lut_u8_256, _nib)

#define SI_IQ4_EXTRACT_LS(B_PTR, SH_VAL, U_IDX) \
    ((((B_PTR)[4u + ((U_IDX) >> 1)] >> (4u * ((U_IDX) & 1u))) & 0x0Fu) | ((((SH_VAL) >> (2u * (U_IDX))) & 3u) << 4))

#define SI_DEF_IQ3_XXS_Q8_1(FN_1, FN_X4, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static float FN_1(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp = static_cast<const uint8_t*>(b_row); \
    const __m256i zero  = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * 98u; \
        uint16_t d16; std::memcpy(&d16, b, 2); \
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))); \
        float blk_acc = 0.0f; \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            SI_IQ3_DECODE_UNIT(b, u, aux, u_grid, svec); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp = DP_EXPR(u_grid, SI_IQ3_APPLY_SIGN(av, svec)); \
            blk_acc += (0.5f + static_cast<float>(aux >> 28)) * aq.d * static_cast<float>(hsum8_i32_avx2(dp)); \
        } \
        total += (0.5f * d) * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_X4(const BlockQ8_1* __restrict__ a, \
                  const void* __restrict__ r0, const void* __restrict__ r1, \
                  const void* __restrict__ r2, const void* __restrict__ r3, \
                  uint32_t k, float* __restrict__ out) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* b0 = static_cast<const uint8_t*>(r0); \
    const auto* b1 = static_cast<const uint8_t*>(r1); \
    const auto* b2 = static_cast<const uint8_t*>(r2); \
    const auto* b3 = static_cast<const uint8_t*>(r3); \
    const __m256i zero  = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 half_v = _mm_set1_ps(0.5f); \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_unit = [&](const uint8_t* b, uint32_t u, const __m256i& av, uint32_t& aux_out) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        SI_IQ3_DECODE_UNIT(b, u, aux, u_grid, svec); \
        aux_out = aux >> 28; \
        return DP_EXPR(u_grid, SI_IQ3_APPLY_SIGN(av, svec)); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk, b0 += 98u, b1 += 98u, b2 += 98u, b3 += 98u) { \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); \
        std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(cvt_f16x4_f16c(d0, d1, d2, d3), half_v); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            uint32_t aux0, aux1, aux2, aux3; \
            const __m256i s0 = dp_unit(b0, u, av, aux0); \
            const __m256i s1 = dp_unit(b1, u, av, aux1); \
            const __m256i s2 = dp_unit(b2, u, av, aux2); \
            const __m256i s3 = dp_unit(b3, u, av, aux3); \
            const __m128 dots4 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(s0, s1, s2, s3)); \
            const __m128 sc4 = _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32( \
                static_cast<int>(aux0), static_cast<int>(aux1), \
                static_cast<int>(aux2), static_cast<int>(aux3))), half_v); \
            const __m128 d_sc4 = _mm_mul_ps(d4, sc4); \
            acc = _mm_fmadd_ps(_mm_mul_ps(dots4, d_sc4), _mm_broadcast_ss(&aq.d), acc); \
        } \
    } \
    _mm_storeu_ps(out, acc); \
}

#define SI_DP_IQ3_VNNI(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_IQ3_AVX2(w, av) _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_IQ3_XXS_Q8_1(vec_dot_iq3_xxs_q8_1_avx512vnni, vec_dot_iq3_xxs_q8_1_x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ3_VNNI)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ3_XXS_Q8_1(vec_dot_iq3_xxs_q8_1_avxvnni, vec_dot_iq3_xxs_q8_1_x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_IQ3_VNNI)
#endif
SI_DEF_IQ3_XXS_Q8_1(vec_dot_iq3_xxs_q8_1_avx2, vec_dot_iq3_xxs_q8_1_x4_avx2, "avx2,fma,f16c", SI_DP_IQ3_AVX2)
#undef SI_DEF_IQ3_XXS_Q8_1
#undef SI_DP_IQ3_VNNI
#undef SI_DP_IQ3_AVX2

#define SI_DEF_IQ4_XS_Q8_1_VNNI(FN_1, FN_X4, TARGET_ATTR) \
__attribute__((target(TARGET_ATTR))) \
static float FN_1(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp = static_cast<const uint8_t*>(b_row); \
    const __m256i lut_u8_256 = _mm256_broadcastsi128_si256(_mm_setr_epi8( \
        1, 24, 45, 63, 79, 93, 106, 118, \
        static_cast<char>(129), static_cast<char>(141), static_cast<char>(153), static_cast<char>(166), \
        static_cast<char>(181), static_cast<char>(197), static_cast<char>(217), static_cast<char>(241))); \
    const __m256i m_lo_256 = _mm256_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); \
    float total = 0.0f; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * 136u; \
        uint16_t d16, sh; std::memcpy(&d16, b, 2); std::memcpy(&sh, b + 2, 2); \
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))); \
        const uint8_t* sl = b + 4; \
        float blk_acc = 0.0f; \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            const int ls = SI_IQ4_EXTRACT_LS(b, sh, u); (void)sl; \
            SI_IQ4_DECODE_W256(b + 8u + (u << 4), w256); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp = _mm256_dpbusd_epi32(zero, w256, av); \
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1)); \
            const __m128i s64  = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2))); \
            const int32_t dot_i = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)))) - 128 * (aq.sum_q0 + aq.sum_q1); \
            blk_acc += static_cast<float>(ls - 32) * aq.d * static_cast<float>(dot_i); \
        } \
        total += d * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_X4(const BlockQ8_1* a, \
                  const void* r0, const void* r1, const void* r2, const void* r3, \
                  uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp0 = static_cast<const uint8_t*>(r0); \
    const auto* bp1 = static_cast<const uint8_t*>(r1); \
    const auto* bp2 = static_cast<const uint8_t*>(r2); \
    const auto* bp3 = static_cast<const uint8_t*>(r3); \
    const __m256i lut_u8_256 = _mm256_broadcastsi128_si256(_mm_setr_epi8( \
        1, 24, 45, 63, 79, 93, 106, 118, \
        static_cast<char>(129), static_cast<char>(141), static_cast<char>(153), static_cast<char>(166), \
        static_cast<char>(181), static_cast<char>(197), static_cast<char>(217), static_cast<char>(241))); \
    const __m256i m_lo_256 = _mm256_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); \
    const __m128 v_neg128 = _mm_set1_ps(-128.0f); \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_unit = [&](const uint8_t* qp, const __m256i& av) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        SI_IQ4_DECODE_W256(qp, w256); \
        return _mm256_dpbusd_epi32(zero, w256, av); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const std::size_t off = static_cast<std::size_t>(blk) * 136u; \
        const uint8_t* b0 = bp0 + off; const uint8_t* b1 = bp1 + off; \
        const uint8_t* b2 = bp2 + off; const uint8_t* b3 = bp3 + off; \
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2); \
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16( \
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0)); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const uint32_t qoff = 8u + (u << 4); \
            const __m256i s0 = dp_unit(b0 + qoff, av); \
            const __m256i s1 = dp_unit(b1 + qoff, av); \
            const __m256i s2 = dp_unit(b2 + qoff, av); \
            const __m256i s3 = dp_unit(b3 + qoff, av); \
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u; \
            const int ls0 = (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32; \
            const int ls1 = (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32; \
            const int ls2 = (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32; \
            const int ls3 = (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32; \
            const __m128 d_sc4 = _mm_mul_ps(d4, _mm_cvtepi32_ps(_mm_setr_epi32(ls0, ls1, ls2, ls3))); \
            acc = fmadd_q8_1_float_bias(acc, d_sc4, v_neg128, hsum256_x4_epi32_avx2(s0, s1, s2, s3), aq.d, aq.s); \
        } \
    } \
    _mm_storeu_ps(out, acc); \
}

SI_DEF_IQ4_XS_Q8_1_VNNI(vec_dot_iq4_xs_q8_1_avx512vnni, vec_dot_iq4_xs_q8_1_x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ4_XS_Q8_1_VNNI(vec_dot_iq4_xs_q8_1_avxvnni, vec_dot_iq4_xs_q8_1_x4_avxvnni, "avx2,avxvnni,fma,f16c")
#endif
#undef SI_DEF_IQ4_XS_Q8_1_VNNI

// Overflow-free AVX2 (no VNNI) IQ4_XS: abs(kvalues) in [1..127] -> max maddubs pair = 2*127*127 = 32258 < 32767!
__attribute__((target("avx2,fma,f16c")))
static float vec_dot_iq4_xs_q8_1_avx2(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* bp = static_cast<const uint8_t*>(b_row);
    const __m256i abs_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113));
    const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1));
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * 136u;
        uint16_t d16, sh; std::memcpy(&d16, b, 2); std::memcpy(&sh, b + 2, 2);
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16)));
        const uint8_t* sl = b + 4;
        float blk_acc = 0.0f;
        for (uint32_t u = 0u; u < 8u; ++u) {
            const BlockQ8_1& aq = a[(blk << 3) + u];
            if (aq.d == 0.0f) continue;
            const int ls = ((sl[u >> 1] >> (4u * (u & 1u))) & 0x0Fu) | (((sh >> (2u * u)) & 3u) << 4);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8u + (u << 4)));
            const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m_lo);
            const __m256i abs_w = _mm256_shuffle_epi8(abs_lut, nib);
            const __m256i sgn_w = _mm256_shuffle_epi8(sgn_lut, nib);
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs));
            const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(av, sgn_w)), ones16);
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1));
            const __m128i s64  = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
            const int32_t dot_i = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1))));
            blk_acc += static_cast<float>(ls - 32) * aq.d * static_cast<float>(dot_i);
        }
        total += d * blk_acc;
    }
    return total;
}

__attribute__((target("avx2,fma,f16c")))
static void vec_dot_iq4_xs_q8_1_x4_avx2(const BlockQ8_1* a,
                                        const void* r0, const void* r1, const void* r2, const void* r3,
                                        uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 8;
    const auto* bp0 = static_cast<const uint8_t*>(r0);
    const auto* bp1 = static_cast<const uint8_t*>(r1);
    const auto* bp2 = static_cast<const uint8_t*>(r2);
    const auto* bp3 = static_cast<const uint8_t*>(r3);
    const __m256i abs_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113));
    const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1));
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();
    auto dp_unit = [&](const uint8_t* qp, const __m256i& av) __attribute__((always_inline, target("avx2,fma,f16c"))) -> __m256i {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m_lo);
        const __m256i abs_w = _mm256_shuffle_epi8(abs_lut, nib);
        const __m256i sgn_w = _mm256_shuffle_epi8(sgn_lut, nib);
        return _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(av, sgn_w)), ones16);
    };
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const std::size_t off = static_cast<std::size_t>(blk) * 136u;
        const uint8_t* b0 = bp0 + off; const uint8_t* b1 = bp1 + off;
        const uint8_t* b2 = bp2 + off; const uint8_t* b3 = bp3 + off;
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3;
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2);
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2);
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16(
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0));
        __m128 blk_acc = _mm_setzero_ps();
        for (uint32_t u = 0u; u < 8u; ++u) {
            const BlockQ8_1& aq = a[(blk << 3) + u];
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs));
            const uint32_t qoff = 8u + (u << 4);
            const __m256i s0 = dp_unit(b0 + qoff, av);
            const __m256i s1 = dp_unit(b1 + qoff, av);
            const __m256i s2 = dp_unit(b2 + qoff, av);
            const __m256i s3 = dp_unit(b3 + qoff, av);
            const __m128i dots4 = hsum256_x4_epi32_avx2(s0, s1, s2, s3);
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u;
            const int ls0 = (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32;
            const int ls1 = (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32;
            const int ls2 = (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32;
            const int ls3 = (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32;
            const __m128 sc4 = _mm_cvtepi32_ps(_mm_setr_epi32(ls0, ls1, ls2, ls3));
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(dots4), sc4), _mm_set1_ps(aq.d), blk_acc);
        }
        acc = _mm_fmadd_ps(blk_acc, d4, acc);
    }
    _mm_storeu_ps(out, acc);
}

// Unified mx4 (1 <= m_cnt <= 16) IQ3_XXS micro-kernel: decodes each 32-elem weight unit ONCE
// across all m_cnt tokens and shifts signed [-62..+62] weights by +64 -> [2..126] so the inner m loop
// runs with ZERO per-token vpsignb (100% overflow-free on both VNNI and AVX2 maddubs: 2*126*127=32004<32767).
#define SI_DEF_IQ3_XXS_MX4(FN_MX4, TARGET_ATTR, DP_EXPR) \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void FN_MX4##_impl(const BlockQ8_1* const* __restrict__ a_rows, uint32_t m_cnt, uint32_t nb, \
                          const void* __restrict__ r0, const void* __restrict__ r1, \
                          const void* __restrict__ r2, const void* __restrict__ r3, \
                          float (* __restrict__ out)[4]) noexcept { \
    const uint32_t eff_m = (MC > 0u) ? MC : m_cnt; \
    if (nb == 0u || eff_m == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], _mm_setzero_ps()); \
        return; \
    } \
    const auto* b0 = static_cast<const uint8_t*>(r0); \
    const auto* b1 = static_cast<const uint8_t*>(r1); \
    const auto* b2 = static_cast<const uint8_t*>(r2); \
    const auto* b3 = static_cast<const uint8_t*>(r3); \
    const __m256i v64    = _mm256_set1_epi8(64); \
    const __m256i zero   = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 half_v  = _mm_set1_ps(0.5f); \
    const __m128 v_neg64 = _mm_set1_ps(-64.0f); \
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps(); \
    alignas(16) __m128 acc_arr[(MC == 0u) ? 16u : 1u]; \
    if constexpr (MC == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = _mm_setzero_ps(); \
    } \
    auto dec_u = [&](const uint8_t* b, uint32_t u, uint32_t& aux_out) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        SI_IQ3_DECODE_UNIT(b, u, aux, u_grid, svec); \
        aux_out = aux >> 28; \
        return _mm256_add_epi8(SI_IQ3_APPLY_SIGN(u_grid, svec), v64); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk, b0 += 98u, b1 += 98u, b2 += 98u, b3 += 98u) { \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(cvt_f16x4_f16c(d0, d1, d2, d3), half_v); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            uint32_t a0, a1, a2, a3; \
            const __m256i w0 = dec_u(b0, u, a0), w1 = dec_u(b1, u, a1); \
            const __m256i w2 = dec_u(b2, u, a2), w3 = dec_u(b3, u, a3); \
            const __m128 sc4 = _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32( \
                static_cast<int>(a0), static_cast<int>(a1), \
                static_cast<int>(a2), static_cast<int>(a3))), half_v); \
            const __m128 d_sc4 = _mm_mul_ps(d4, sc4); \
            const uint32_t bu = (blk << 3) + u; \
            auto step_m = [&](uint32_t m, __m128 a_in) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128 { \
                const BlockQ8_1& aq = a_rows[m][bu]; \
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    DP_EXPR(w0, av), DP_EXPR(w1, av), DP_EXPR(w2, av), DP_EXPR(w3, av)); \
                return fmadd_q8_1_float_bias(a_in, d_sc4, v_neg64, raw, aq.d, aq.s); \
            }; \
            if constexpr (MC == 2u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); } \
            else if constexpr (MC == 3u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); } \
            else if constexpr (MC == 4u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); acc3 = step_m(3u, acc3); } \
            else { for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = step_m(m, acc_arr[m]); } \
        } \
    } \
    if constexpr (MC == 2u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); } \
    else if constexpr (MC == 3u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); } \
    else if constexpr (MC == 4u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); _mm_storeu_ps(out[3], acc3); } \
    else { for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], acc_arr[m]); } \
} \
static void FN_MX4(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb, \
                   const void* r0, const void* r1, const void* r2, const void* r3, \
                   float out[][4]) noexcept { \
    switch (m_cnt) { \
        case 2u: FN_MX4##_impl<2u>(a_rows, 2u, nb, r0, r1, r2, r3, out); return; \
        case 3u: FN_MX4##_impl<3u>(a_rows, 3u, nb, r0, r1, r2, r3, out); return; \
        case 4u: FN_MX4##_impl<4u>(a_rows, 4u, nb, r0, r1, r2, r3, out); return; \
        default: FN_MX4##_impl<0u>(a_rows, m_cnt, nb, r0, r1, r2, r3, out); return; \
    } \
}

#define SI_DP_IQ3_MX4_VNNI(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_IQ3_MX4_AVX2(w, av) _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_IQ3_XXS_MX4(vec_dot_iq3_xxs_q8_1_mx4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ3_MX4_VNNI)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ3_XXS_MX4(vec_dot_iq3_xxs_q8_1_mx4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_IQ3_MX4_VNNI)
#endif
SI_DEF_IQ3_XXS_MX4(vec_dot_iq3_xxs_q8_1_mx4_avx2, "avx2,fma,f16c", SI_DP_IQ3_MX4_AVX2)
#undef SI_DEF_IQ3_XXS_MX4
#undef SI_DP_IQ3_MX4_VNNI
#undef SI_DP_IQ3_MX4_AVX2

// Unified mx4 (1 <= m_cnt <= 16) IQ4_XS VNNI micro-kernel: decodes each 32-elem nibble block ONCE
// across all m_cnt tokens (<=12 live vector regs, zero transpose, cancellation-free float bias).
#define SI_DEF_IQ4_XS_MX4_VNNI(FN_MX4, TARGET_ATTR) \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void FN_MX4##_impl(const BlockQ8_1* const* __restrict__ a_rows, uint32_t m_cnt, uint32_t nb, \
                          const void* __restrict__ r0, const void* __restrict__ r1, \
                          const void* __restrict__ r2, const void* __restrict__ r3, \
                          float (* __restrict__ out)[4]) noexcept { \
    const uint32_t eff_m = (MC > 0u) ? MC : m_cnt; \
    if (nb == 0u || eff_m == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], _mm_setzero_ps()); \
        return; \
    } \
    const auto* b0 = static_cast<const uint8_t*>(r0); \
    const auto* b1 = static_cast<const uint8_t*>(r1); \
    const auto* b2 = static_cast<const uint8_t*>(r2); \
    const auto* b3 = static_cast<const uint8_t*>(r3); \
    const __m256i lut_u8_256 = _mm256_broadcastsi128_si256(_mm_setr_epi8( \
        1, 24, 45, 63, 79, 93, 106, 118, \
        static_cast<char>(129), static_cast<char>(141), static_cast<char>(153), static_cast<char>(166), \
        static_cast<char>(181), static_cast<char>(197), static_cast<char>(217), static_cast<char>(241))); \
    const __m256i m_lo_256 = _mm256_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); \
    const __m128 v_neg128 = _mm_set1_ps(-128.0f); \
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps(); \
    alignas(16) __m128 acc_arr[(MC == 0u) ? 16u : 1u]; \
    if constexpr (MC == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = _mm_setzero_ps(); \
    } \
    auto dec_w = [&](const uint8_t* qp) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        SI_IQ4_DECODE_W256(qp, w256); \
        return w256; \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk, b0 += 136u, b1 += 136u, b2 += 136u, b3 += 136u) { \
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2); \
        const __m128 d4 = cvt_f16x4_f16c(d0, d1, d2, d3); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const uint32_t qoff = 8u + (u << 4); \
            const __m256i w0 = dec_w(b0 + qoff), w1 = dec_w(b1 + qoff); \
            const __m256i w2 = dec_w(b2 + qoff), w3 = dec_w(b3 + qoff); \
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u; \
            const __m128 d_sc4 = _mm_mul_ps(d4, _mm_cvtepi32_ps(_mm_setr_epi32( \
                (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32, \
                (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32, \
                (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32, \
                (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32))); \
            const uint32_t bu = (blk << 3) + u; \
            auto step_m = [&](uint32_t m, __m128 a_in) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128 { \
                const BlockQ8_1& aq = a_rows[m][bu]; \
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)); \
                return fmadd_q8_1_float_bias(a_in, d_sc4, v_neg128, raw, aq.d, aq.s); \
            }; \
            if constexpr (MC == 2u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); } \
            else if constexpr (MC == 3u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); } \
            else if constexpr (MC == 4u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); acc3 = step_m(3u, acc3); } \
            else { for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = step_m(m, acc_arr[m]); } \
        } \
    } \
    if constexpr (MC == 2u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); } \
    else if constexpr (MC == 3u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); } \
    else if constexpr (MC == 4u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); _mm_storeu_ps(out[3], acc3); } \
    else { for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], acc_arr[m]); } \
} \
static void FN_MX4(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb, \
                   const void* r0, const void* r1, const void* r2, const void* r3, \
                   float out[][4]) noexcept { \
    switch (m_cnt) { \
        case 2u: FN_MX4##_impl<2u>(a_rows, 2u, nb, r0, r1, r2, r3, out); return; \
        case 3u: FN_MX4##_impl<3u>(a_rows, 3u, nb, r0, r1, r2, r3, out); return; \
        case 4u: FN_MX4##_impl<4u>(a_rows, 4u, nb, r0, r1, r2, r3, out); return; \
        default: FN_MX4##_impl<0u>(a_rows, m_cnt, nb, r0, r1, r2, r3, out); return; \
    } \
}

SI_DEF_IQ4_XS_MX4_VNNI(vec_dot_iq4_xs_q8_1_mx4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ4_XS_MX4_VNNI(vec_dot_iq4_xs_q8_1_mx4_avxvnni, "avx2,avxvnni,fma,f16c")
#endif
#undef SI_DEF_IQ4_XS_MX4_VNNI

__attribute__((target("avx2,fma,f16c")))
static void vec_dot_iq4_xs_q8_1_4x4_avx2(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb,
                                         const void* r0, const void* r1, const void* r2, const void* r3,
                                         float out[4][4]) noexcept {
    const BlockQ8_1* const ap0 = a_rows[0];
    const BlockQ8_1* const ap1 = (m_cnt > 1u) ? a_rows[1] : ap0;
    const BlockQ8_1* const ap2 = (m_cnt > 2u) ? a_rows[2] : ap0;
    const BlockQ8_1* const ap3 = (m_cnt > 3u) ? a_rows[3] : ap0;
    const uint8_t* const bps[4] = {
        static_cast<const uint8_t*>(r0), static_cast<const uint8_t*>(r1),
        static_cast<const uint8_t*>(r2), static_cast<const uint8_t*>(r3)
    };
    const __m256i abs_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113));
    const __m256i sgn_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1));
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    auto dot_row_u = [&](const uint8_t* qp, int ls, uint32_t bu, const __m128& ad4, __m128& ba) __attribute__((always_inline, target("avx2,fma,f16c"))) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m_lo);
        const __m256i abs_w = _mm256_shuffle_epi8(abs_lut, nib);
        const __m256i sgn_w = _mm256_shuffle_epi8(sgn_lut, nib);
        auto dp1 = [&](const BlockQ8_1& aq) __attribute__((always_inline, target("avx2,fma,f16c"))) -> __m256i {
            return _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)), sgn_w)), ones16);
        };
        const __m128 dots4 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(dp1(ap0[bu]), dp1(ap1[bu]), dp1(ap2[bu]), dp1(ap3[bu])));
        ba = _mm_fmadd_ps(dots4, _mm_mul_ps(ad4, _mm_set1_ps(static_cast<float>(ls))), ba);
    };
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const std::size_t off = static_cast<std::size_t>(blk) * 136u;
        const uint8_t* b0 = bps[0] + off; const uint8_t* b1 = bps[1] + off;
        const uint8_t* b2 = bps[2] + off; const uint8_t* b3 = bps[3] + off;
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3;
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2);
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2);
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16(
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0));
        __m128 ba0 = _mm_setzero_ps(), ba1 = _mm_setzero_ps(), ba2 = _mm_setzero_ps(), ba3 = _mm_setzero_ps();
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t bu = (blk << 3) + u;
            const uint32_t qoff = 8u + (u << 4);
            const __m128 ad4 = _mm_setr_ps(ap0[bu].d, ap1[bu].d, ap2[bu].d, ap3[bu].d);
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u;
            const int ls0 = (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32;
            const int ls1 = (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32;
            const int ls2 = (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32;
            const int ls3 = (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32;
            dot_row_u(b0 + qoff, ls0, bu, ad4, ba0);
            dot_row_u(b1 + qoff, ls1, bu, ad4, ba1);
            dot_row_u(b2 + qoff, ls2, bu, ad4, ba2);
            dot_row_u(b3 + qoff, ls3, bu, ad4, ba3);
        }
        acc0 = _mm_fmadd_ps(ba0, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(0,0,0,0)), acc0);
        acc1 = _mm_fmadd_ps(ba1, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(1,1,1,1)), acc1);
        acc2 = _mm_fmadd_ps(ba2, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(2,2,2,2)), acc2);
        acc3 = _mm_fmadd_ps(ba3, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(3,3,3,3)), acc3);
    }
    _MM_TRANSPOSE4_PS(acc0, acc1, acc2, acc3);
    _mm_storeu_ps(out[0], acc0);
    if (m_cnt > 1u) _mm_storeu_ps(out[1], acc1);
    if (m_cnt > 2u) _mm_storeu_ps(out[2], acc2);
    if (m_cnt > 3u) _mm_storeu_ps(out[3], acc3);
}

#undef SI_IQ3_DECODE_UNIT

using rad_ggml_tbl::rad_ggml_iq2xxs_grid;
using rad_ggml_tbl::rad_ggml_iq2xs_grid;
using rad_ggml_tbl::rad_ggml_iq2s_grid;

// Compile-time 2 KiB sign-byte LUT for IQ2_S (L1D-resident, cache-line aligned):
// expands any 8-bit raw sign mask into 8 signed bytes (+1 for bit 0, -1 for bit 1).
alignas(64) static constexpr std::array<uint64_t, 256> kIq2SSign8Lut = []() consteval {
    std::array<uint64_t, 256> t{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint64_t v = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint64_t sb = ((i >> b) & 1u) ? 0xFFull : 0x01ull;
            v |= sb << (b * 8u);
        }
        t[i] = v;
    }
    return t;
}();

#define SI_IQ2_XXS_DECODE_UNIT(B_PTR, U_IDX, SC_VAR, UGRID_VAR, SVEC_VAR) \
    const uint8_t* const _qp = (B_PTR) + 2u + ((U_IDX) << 3); \
    uint32_t _a0, _a1; std::memcpy(&_a0, _qp, 4); std::memcpy(&_a1, _qp + 4, 4); \
    const uint32_t SC_VAR = _a1 >> 28; \
    const __m256i UGRID_VAR = _mm256_setr_epi64x( \
        static_cast<long long>(rad_ggml_iq2xxs_grid[_a0 & 0xFFu]), \
        static_cast<long long>(rad_ggml_iq2xxs_grid[(_a0 >> 8) & 0xFFu]), \
        static_cast<long long>(rad_ggml_iq2xxs_grid[(_a0 >> 16) & 0xFFu]), \
        static_cast<long long>(rad_ggml_iq2xxs_grid[_a0 >> 24])); \
    const __m256i SVEC_VAR = _mm256_setr_epi64x( \
        static_cast<long long>(kIq3Sign8Lut[_a1 & 127u]), \
        static_cast<long long>(kIq3Sign8Lut[(_a1 >> 7) & 127u]), \
        static_cast<long long>(kIq3Sign8Lut[(_a1 >> 14) & 127u]), \
        static_cast<long long>(kIq3Sign8Lut[(_a1 >> 21) & 127u]))

#define SI_IQ2_XS_DECODE_UNIT(B_PTR, U_IDX, SC_VAR, UGRID_VAR, SVEC_VAR) \
    const uint8_t* const _qp = (B_PTR) + 2u + ((U_IDX) << 3); \
    uint16_t _q0, _q1, _q2, _q3; \
    std::memcpy(&_q0, _qp + 0, 2); std::memcpy(&_q1, _qp + 2, 2); \
    std::memcpy(&_q2, _qp + 4, 2); std::memcpy(&_q3, _qp + 6, 2); \
    const uint8_t SC_VAR = (B_PTR)[66u + (U_IDX)]; \
    const __m256i UGRID_VAR = _mm256_setr_epi64x( \
        static_cast<long long>(rad_ggml_iq2xs_grid[_q0 & 511u]), \
        static_cast<long long>(rad_ggml_iq2xs_grid[_q1 & 511u]), \
        static_cast<long long>(rad_ggml_iq2xs_grid[_q2 & 511u]), \
        static_cast<long long>(rad_ggml_iq2xs_grid[_q3 & 511u])); \
    const __m256i SVEC_VAR = _mm256_setr_epi64x( \
        static_cast<long long>(kIq3Sign8Lut[_q0 >> 9]), \
        static_cast<long long>(kIq3Sign8Lut[_q1 >> 9]), \
        static_cast<long long>(kIq3Sign8Lut[_q2 >> 9]), \
        static_cast<long long>(kIq3Sign8Lut[_q3 >> 9]))

#define SI_IQ2_S_DECODE_UNIT(B_PTR, U_IDX, SC_VAR, UGRID_VAR, SVEC_VAR) \
    const uint8_t* const _ql = (B_PTR) + 2u + ((U_IDX) << 2); \
    const uint8_t* const _sg = (B_PTR) + 34u + ((U_IDX) << 2); \
    const uint32_t _qh = (B_PTR)[66u + (U_IDX)]; \
    const uint8_t  SC_VAR = (B_PTR)[74u + (U_IDX)]; \
    const __m256i UGRID_VAR = _mm256_setr_epi64x( \
        static_cast<long long>(rad_ggml_iq2s_grid[_ql[0] | ((_qh << 8) & 0x300u)]), \
        static_cast<long long>(rad_ggml_iq2s_grid[_ql[1] | ((_qh << 6) & 0x300u)]), \
        static_cast<long long>(rad_ggml_iq2s_grid[_ql[2] | ((_qh << 4) & 0x300u)]), \
        static_cast<long long>(rad_ggml_iq2s_grid[_ql[3] | ((_qh << 2) & 0x300u)])); \
    const __m256i SVEC_VAR = _mm256_setr_epi64x( \
        static_cast<long long>(kIq2SSign8Lut[_sg[0]]), \
        static_cast<long long>(kIq2SSign8Lut[_sg[1]]), \
        static_cast<long long>(kIq2SSign8Lut[_sg[2]]), \
        static_cast<long long>(kIq2SSign8Lut[_sg[3]]))

#define SI_DEF_IQ2_XXS_Q8_1(FN_1, FN_X4, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static float FN_1(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp = static_cast<const uint8_t*>(b_row); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * 66u; \
        uint16_t d16; std::memcpy(&d16, b, 2); \
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))); \
        float blk_acc = 0.0f; \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            SI_IQ2_XXS_DECODE_UNIT(b, u, sc_i, u_grid, svec); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp = DP_EXPR(u_grid, _mm256_sign_epi8(av, svec)); \
            blk_acc += (0.5f + static_cast<float>(sc_i)) * aq.d * static_cast<float>(hsum8_i32_avx2(dp)); \
        } \
        total += (0.25f * d) * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_X4(const BlockQ8_1* a, const void* r0, const void* r1, \
                  const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* b0 = static_cast<const uint8_t*>(r0); \
    const auto* b1 = static_cast<const uint8_t*>(r1); \
    const auto* b2 = static_cast<const uint8_t*>(r2); \
    const auto* b3 = static_cast<const uint8_t*>(r3); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 half_v = _mm_set1_ps(0.5f); \
    const __m128 qtr_v  = _mm_set1_ps(0.25f); \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_u = [&](const uint8_t* b, uint32_t u, __m256i av, uint32_t& sc_out) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        SI_IQ2_XXS_DECODE_UNIT(b, u, sc_i, u_grid, svec); \
        sc_out = sc_i; \
        return DP_EXPR(u_grid, _mm256_sign_epi8(av, svec)); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk, b0 += 66u, b1 += 66u, b2 += 66u, b3 += 66u) { \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(cvt_f16x4_f16c(d0, d1, d2, d3), qtr_v); \
        __m128 blk_acc = _mm_setzero_ps(); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            uint32_t s0, s1, s2, s3; \
            const __m128i dots4 = hsum256_x4_epi32_avx2( \
                dp_u(b0, u, av, s0), dp_u(b1, u, av, s1), dp_u(b2, u, av, s2), dp_u(b3, u, av, s3)); \
            const __m128 sc4 = _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32( \
                static_cast<int>(s0), static_cast<int>(s1), static_cast<int>(s2), static_cast<int>(s3))), half_v); \
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(dots4), sc4), _mm_set1_ps(aq.d), blk_acc); \
        } \
        acc = _mm_fmadd_ps(blk_acc, d4, acc); \
    } \
    _mm_storeu_ps(out, acc); \
}

#define SI_DEF_IQ2_XXS_MX4(FN_MX4, TARGET_ATTR, DP_EXPR) \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void FN_MX4##_impl(const BlockQ8_1* const* __restrict__ a_rows, uint32_t m_cnt, uint32_t nb, \
                          const void* __restrict__ r0, const void* __restrict__ r1, \
                          const void* __restrict__ r2, const void* __restrict__ r3, \
                          float (* __restrict__ out)[4]) noexcept { \
    const uint32_t eff_m = (MC > 0u) ? MC : m_cnt; \
    if (nb == 0u || eff_m == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], _mm_setzero_ps()); \
        return; \
    } \
    const auto* b0 = static_cast<const uint8_t*>(r0); \
    const auto* b1 = static_cast<const uint8_t*>(r1); \
    const auto* b2 = static_cast<const uint8_t*>(r2); \
    const auto* b3 = static_cast<const uint8_t*>(r3); \
    const __m256i v64    = _mm256_set1_epi8(64); \
    const __m256i zero   = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 half_v  = _mm_set1_ps(0.5f); \
    const __m128 qtr_v   = _mm_set1_ps(0.25f); \
    const __m128 v_neg64 = _mm_set1_ps(-64.0f); \
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps(); \
    alignas(16) __m128 acc_arr[(MC == 0u) ? 16u : 1u]; \
    if constexpr (MC == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = _mm_setzero_ps(); \
    } \
    auto dec_u = [&](const uint8_t* b, uint32_t u, uint32_t& sc_out) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        SI_IQ2_XXS_DECODE_UNIT(b, u, sc_i, u_grid, svec); \
        sc_out = sc_i; \
        return _mm256_add_epi8(_mm256_sign_epi8(u_grid, svec), v64); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk, b0 += 66u, b1 += 66u, b2 += 66u, b3 += 66u) { \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(cvt_f16x4_f16c(d0, d1, d2, d3), qtr_v); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            uint32_t s0, s1, s2, s3; \
            const __m256i w0 = dec_u(b0, u, s0), w1 = dec_u(b1, u, s1); \
            const __m256i w2 = dec_u(b2, u, s2), w3 = dec_u(b3, u, s3); \
            const __m128 sc4 = _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32( \
                static_cast<int>(s0), static_cast<int>(s1), static_cast<int>(s2), static_cast<int>(s3))), half_v); \
            const __m128 d_sc4 = _mm_mul_ps(d4, sc4); \
            const uint32_t bu = (blk << 3) + u; \
            auto step_m = [&](uint32_t m, __m128 a_in) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128 { \
                const BlockQ8_1& aq = a_rows[m][bu]; \
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
                const __m128i raw = hsum256_x4_epi32_avx2( \
                    DP_EXPR(w0, av), DP_EXPR(w1, av), DP_EXPR(w2, av), DP_EXPR(w3, av)); \
                return fmadd_q8_1_float_bias(a_in, d_sc4, v_neg64, raw, aq.d, aq.s); \
            }; \
            if constexpr (MC == 2u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); } \
            else if constexpr (MC == 3u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); } \
            else if constexpr (MC == 4u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); acc3 = step_m(3u, acc3); } \
            else { for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = step_m(m, acc_arr[m]); } \
        } \
    } \
    if constexpr (MC == 2u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); } \
    else if constexpr (MC == 3u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); } \
    else if constexpr (MC == 4u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); _mm_storeu_ps(out[3], acc3); } \
    else { for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], acc_arr[m]); } \
} \
static void FN_MX4(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb, \
                   const void* r0, const void* r1, const void* r2, const void* r3, \
                   float out[][4]) noexcept { \
    switch (m_cnt) { \
        case 2u: FN_MX4##_impl<2u>(a_rows, 2u, nb, r0, r1, r2, r3, out); return; \
        case 3u: FN_MX4##_impl<3u>(a_rows, 3u, nb, r0, r1, r2, r3, out); return; \
        case 4u: FN_MX4##_impl<4u>(a_rows, 4u, nb, r0, r1, r2, r3, out); return; \
        default: FN_MX4##_impl<0u>(a_rows, m_cnt, nb, r0, r1, r2, r3, out); return; \
    } \
}

// Unified 1-row, x4, and mx4 (1..16 tokens) kernels for half-scaled 2-bit IQ formats (IQ2_XS = 74B, IQ2_S = 82B):
// Low 128-bit lane covers elements 0..15 (sc & 0xF), high 128-bit lane covers elements 16..31 (sc >> 4).
// mx4 uses +64 unsigned weight shift [21..107] with exact int32 per-half bias subtraction (zero vpsignb in m loop).
#define SI_DEF_IQ2_HALF_Q8_1(FN_1, FN_X4, BLK_BYTES, DEC_MACRO, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static float FN_1(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp = static_cast<const uint8_t*>(b_row); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * (BLK_BYTES); \
        uint16_t d16; std::memcpy(&d16, b, 2); \
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))); \
        float blk_acc = 0.0f; \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            DEC_MACRO(b, u, sc, u_grid, svec); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp = DP_EXPR(u_grid, _mm256_sign_epi8(av, svec)); \
            const __m256i h1 = _mm256_hadd_epi32(dp, dp); \
            const __m256i h2 = _mm256_hadd_epi32(h1, h1); \
            const int32_t s_lo = _mm256_cvtsi256_si32(h2); \
            const int32_t s_hi = _mm_cvtsi128_si32(_mm256_extracti128_si256(h2, 1)); \
            blk_acc += aq.d * ((0.5f + static_cast<float>(sc & 0x0Fu)) * static_cast<float>(s_lo) + \
                               (0.5f + static_cast<float>(sc >> 4))    * static_cast<float>(s_hi)); \
        } \
        total += (0.25f * d) * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_X4(const BlockQ8_1* a, const void* r0, const void* r1, \
                  const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* b0 = static_cast<const uint8_t*>(r0); \
    const auto* b1 = static_cast<const uint8_t*>(r1); \
    const auto* b2 = static_cast<const uint8_t*>(r2); \
    const auto* b3 = static_cast<const uint8_t*>(r3); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 half_v = _mm_set1_ps(0.5f); \
    const __m128 qtr_v  = _mm_set1_ps(0.25f); \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_u = [&](const uint8_t* b, uint32_t u, __m256i av, uint8_t& sc_out) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        DEC_MACRO(b, u, sc, u_grid, svec); \
        sc_out = sc; \
        return DP_EXPR(u_grid, _mm256_sign_epi8(av, svec)); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk, b0 += (BLK_BYTES), b1 += (BLK_BYTES), b2 += (BLK_BYTES), b3 += (BLK_BYTES)) { \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(cvt_f16x4_f16c(d0, d1, d2, d3), qtr_v); \
        __m128 blk_acc = _mm_setzero_ps(); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            uint8_t s0, s1, s2, s3; \
            const __m256i p0 = dp_u(b0, u, av, s0), p1 = dp_u(b1, u, av, s1); \
            const __m256i p2 = dp_u(b2, u, av, s2), p3 = dp_u(b3, u, av, s3); \
            const __m256i s0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)); \
            const __m128 lo4 = _mm_cvtepi32_ps(_mm256_castsi256_si128(s0123)); \
            const __m128 hi4 = _mm_cvtepi32_ps(_mm256_extracti128_si256(s0123, 1)); \
            const __m128 sc_lo = _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32(s0 & 15, s1 & 15, s2 & 15, s3 & 15)), half_v); \
            const __m128 sc_hi = _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32(s0 >> 4, s1 >> 4, s2 >> 4, s3 >> 4)), half_v); \
            const __m128 comb  = _mm_fmadd_ps(lo4, sc_lo, _mm_mul_ps(hi4, sc_hi)); \
            blk_acc = _mm_fmadd_ps(comb, _mm_set1_ps(aq.d), blk_acc); \
        } \
        acc = _mm_fmadd_ps(blk_acc, d4, acc); \
    } \
    _mm_storeu_ps(out, acc); \
}

#define SI_DEF_IQ2_HALF_MX4(FN_MX4, BLK_BYTES, DEC_MACRO, TARGET_ATTR, DP_EXPR) \
template <uint32_t MC> \
__attribute__((target(TARGET_ATTR))) \
static void FN_MX4##_impl(const BlockQ8_1* const* __restrict__ a_rows, uint32_t m_cnt, uint32_t nb, \
                          const void* __restrict__ r0, const void* __restrict__ r1, \
                          const void* __restrict__ r2, const void* __restrict__ r3, \
                          float (* __restrict__ out)[4]) noexcept { \
    const uint32_t eff_m = (MC > 0u) ? MC : m_cnt; \
    if (nb == 0u || eff_m == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], _mm_setzero_ps()); \
        return; \
    } \
    const auto* b0 = static_cast<const uint8_t*>(r0); \
    const auto* b1 = static_cast<const uint8_t*>(r1); \
    const auto* b2 = static_cast<const uint8_t*>(r2); \
    const auto* b3 = static_cast<const uint8_t*>(r3); \
    const __m256i v64    = _mm256_set1_epi8(64); \
    const __m256i ones8  = _mm256_set1_epi8(1); \
    const __m256i zero   = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 half_v  = _mm_set1_ps(0.5f); \
    const __m128 qtr_v   = _mm_set1_ps(0.25f); \
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps(); \
    alignas(16) __m128 acc_arr[(MC == 0u) ? 16u : 1u]; \
    if constexpr (MC == 0u) { \
        for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = _mm_setzero_ps(); \
    } \
    auto dec_u = [&](const uint8_t* b, uint32_t u, uint8_t& sc_out) __attribute__((always_inline, target(TARGET_ATTR))) -> __m256i { \
        DEC_MACRO(b, u, sc, u_grid, svec); \
        sc_out = sc; \
        return _mm256_add_epi8(_mm256_sign_epi8(u_grid, svec), v64); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk, b0 += (BLK_BYTES), b1 += (BLK_BYTES), b2 += (BLK_BYTES), b3 += (BLK_BYTES)) { \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(cvt_f16x4_f16c(d0, d1, d2, d3), qtr_v); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            uint8_t s0, s1, s2, s3; \
            const __m256i w0 = dec_u(b0, u, s0), w1 = dec_u(b1, u, s1); \
            const __m256i w2 = dec_u(b2, u, s2), w3 = dec_u(b3, u, s3); \
            const __m128 d_sc0 = _mm_mul_ps(d4, _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32(s0 & 15, s1 & 15, s2 & 15, s3 & 15)), half_v)); \
            const __m128 d_sc1 = _mm_mul_ps(d4, _mm_add_ps(_mm_cvtepi32_ps(_mm_setr_epi32(s0 >> 4, s1 >> 4, s2 >> 4, s3 >> 4)), half_v)); \
            const uint32_t bu = (blk << 3) + u; \
            auto step_m = [&](uint32_t m, __m128 a_in) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128 { \
                const BlockQ8_1& aq = a_rows[m][bu]; \
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
                const __m256i a_s = DP_EXPR(ones8, av); \
                const __m256i a_h = _mm256_hadd_epi32(_mm256_hadd_epi32(a_s, a_s), _mm256_hadd_epi32(a_s, a_s)); \
                const __m128i bias_lo = _mm_slli_epi32(_mm_set1_epi32(_mm256_cvtsi256_si32(a_h)), 6); \
                const __m128i bias_hi = _mm_slli_epi32(_mm_set1_epi32(_mm_cvtsi128_si32(_mm256_extracti128_si256(a_h, 1))), 6); \
                const __m256i s0123 = _mm256_hadd_epi32( \
                    _mm256_hadd_epi32(DP_EXPR(w0, av), DP_EXPR(w1, av)), \
                    _mm256_hadd_epi32(DP_EXPR(w2, av), DP_EXPR(w3, av))); \
                const __m128 lo4 = _mm_cvtepi32_ps(_mm_sub_epi32(_mm256_castsi256_si128(s0123), bias_lo)); \
                const __m128 hi4 = _mm_cvtepi32_ps(_mm_sub_epi32(_mm256_extracti128_si256(s0123, 1), bias_hi)); \
                const __m128 comb = _mm_fmadd_ps(lo4, d_sc0, _mm_mul_ps(hi4, d_sc1)); \
                return _mm_fmadd_ps(comb, _mm_set1_ps(aq.d), a_in); \
            }; \
            if constexpr (MC == 2u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); } \
            else if constexpr (MC == 3u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); } \
            else if constexpr (MC == 4u) { acc0 = step_m(0u, acc0); acc1 = step_m(1u, acc1); acc2 = step_m(2u, acc2); acc3 = step_m(3u, acc3); } \
            else { for (uint32_t m = 0u; m < eff_m; ++m) acc_arr[m] = step_m(m, acc_arr[m]); } \
        } \
    } \
    if constexpr (MC == 2u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); } \
    else if constexpr (MC == 3u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); } \
    else if constexpr (MC == 4u) { _mm_storeu_ps(out[0], acc0); _mm_storeu_ps(out[1], acc1); _mm_storeu_ps(out[2], acc2); _mm_storeu_ps(out[3], acc3); } \
    else { for (uint32_t m = 0u; m < eff_m; ++m) _mm_storeu_ps(out[m], acc_arr[m]); } \
} \
static void FN_MX4(const BlockQ8_1* const* a_rows, uint32_t m_cnt, uint32_t nb, \
                   const void* r0, const void* r1, const void* r2, const void* r3, \
                   float out[][4]) noexcept { \
    switch (m_cnt) { \
        case 2u: FN_MX4##_impl<2u>(a_rows, 2u, nb, r0, r1, r2, r3, out); return; \
        case 3u: FN_MX4##_impl<3u>(a_rows, 3u, nb, r0, r1, r2, r3, out); return; \
        case 4u: FN_MX4##_impl<4u>(a_rows, 4u, nb, r0, r1, r2, r3, out); return; \
        default: FN_MX4##_impl<0u>(a_rows, m_cnt, nb, r0, r1, r2, r3, out); return; \
    } \
}

#define SI_DP_IQ2_VNNI(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_IQ2_AVX2(w, av) _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_IQ2_XXS_Q8_1(vec_dot_iq2_xxs_q8_1_avx512vnni, vec_dot_iq2_xxs_q8_1_x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_XXS_MX4(vec_dot_iq2_xxs_q8_1_mx4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_Q8_1(vec_dot_iq2_xs_q8_1_avx512vnni, vec_dot_iq2_xs_q8_1_x4_avx512vnni, 74u, SI_IQ2_XS_DECODE_UNIT, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_MX4(vec_dot_iq2_xs_q8_1_mx4_avx512vnni, 74u, SI_IQ2_XS_DECODE_UNIT, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_Q8_1(vec_dot_iq2_s_q8_1_avx512vnni, vec_dot_iq2_s_q8_1_x4_avx512vnni, 82u, SI_IQ2_S_DECODE_UNIT, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_MX4(vec_dot_iq2_s_q8_1_mx4_avx512vnni, 82u, SI_IQ2_S_DECODE_UNIT, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ2_VNNI)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ2_XXS_Q8_1(vec_dot_iq2_xxs_q8_1_avxvnni, vec_dot_iq2_xxs_q8_1_x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_XXS_MX4(vec_dot_iq2_xxs_q8_1_mx4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_Q8_1(vec_dot_iq2_xs_q8_1_avxvnni, vec_dot_iq2_xs_q8_1_x4_avxvnni, 74u, SI_IQ2_XS_DECODE_UNIT, "avx2,avxvnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_MX4(vec_dot_iq2_xs_q8_1_mx4_avxvnni, 74u, SI_IQ2_XS_DECODE_UNIT, "avx2,avxvnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_Q8_1(vec_dot_iq2_s_q8_1_avxvnni, vec_dot_iq2_s_q8_1_x4_avxvnni, 82u, SI_IQ2_S_DECODE_UNIT, "avx2,avxvnni,fma,f16c", SI_DP_IQ2_VNNI)
SI_DEF_IQ2_HALF_MX4(vec_dot_iq2_s_q8_1_mx4_avxvnni, 82u, SI_IQ2_S_DECODE_UNIT, "avx2,avxvnni,fma,f16c", SI_DP_IQ2_VNNI)
#endif
SI_DEF_IQ2_XXS_Q8_1(vec_dot_iq2_xxs_q8_1_avx2, vec_dot_iq2_xxs_q8_1_x4_avx2, "avx2,fma,f16c", SI_DP_IQ2_AVX2)
SI_DEF_IQ2_XXS_MX4(vec_dot_iq2_xxs_q8_1_mx4_avx2, "avx2,fma,f16c", SI_DP_IQ2_AVX2)
SI_DEF_IQ2_HALF_Q8_1(vec_dot_iq2_xs_q8_1_avx2, vec_dot_iq2_xs_q8_1_x4_avx2, 74u, SI_IQ2_XS_DECODE_UNIT, "avx2,fma,f16c", SI_DP_IQ2_AVX2)
SI_DEF_IQ2_HALF_MX4(vec_dot_iq2_xs_q8_1_mx4_avx2, 74u, SI_IQ2_XS_DECODE_UNIT, "avx2,fma,f16c", SI_DP_IQ2_AVX2)
SI_DEF_IQ2_HALF_Q8_1(vec_dot_iq2_s_q8_1_avx2, vec_dot_iq2_s_q8_1_x4_avx2, 82u, SI_IQ2_S_DECODE_UNIT, "avx2,fma,f16c", SI_DP_IQ2_AVX2)
SI_DEF_IQ2_HALF_MX4(vec_dot_iq2_s_q8_1_mx4_avx2, 82u, SI_IQ2_S_DECODE_UNIT, "avx2,fma,f16c", SI_DP_IQ2_AVX2)
#undef SI_DEF_IQ2_XXS_Q8_1
#undef SI_DEF_IQ2_XXS_MX4
#undef SI_DEF_IQ2_HALF_Q8_1
#undef SI_DEF_IQ2_HALF_MX4
#undef SI_IQ2_XXS_DECODE_UNIT
#undef SI_IQ2_XS_DECODE_UNIT
#undef SI_IQ2_S_DECODE_UNIT
#undef SI_DP_IQ2_VNNI
#undef SI_DP_IQ2_AVX2

#undef SI_IQ3_APPLY_SIGN
#undef SI_IQ4_DECODE_W256
#undef SI_IQ4_EXTRACT_LS

} // namespace
#endif

bool vec_dot_q8_1_quant_simd(DType b_dt, const BlockQ8_1* a_q8, const void* b_row, uint32_t k, float& out) noexcept {
    if (b_dt == DType::MXFP4)       { out = vec_dot_mxfp4_q8_1(a_q8, b_row, k); return true; }
    if (b_dt == DType::NVFP4)       { out = vec_dot_nvfp4_q8_1(a_q8, b_row, k); return true; }
    if (b_dt == DType::NVFP4_SPLIT) { out = vec_dot_nvfp4_split_q8_1(a_q8, b_row, k); return true; }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) {
        if (b_dt == DType::Q5_K)    { out = vec_dot_q5_k_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        if (b_dt == DType::IQ2_XXS) { out = vec_dot_iq2_xxs_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        if (b_dt == DType::IQ2_XS)  { out = vec_dot_iq2_xs_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        if (b_dt == DType::IQ2_S)   { out = vec_dot_iq2_s_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        if (b_dt == DType::IQ3_XXS) { out = vec_dot_iq3_xxs_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        if (b_dt == DType::IQ4_XS)  { out = vec_dot_iq4_xs_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        return vec_dot_q8_1_quant_vnni(b_dt, a_q8, b_row, k, out);
    }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni()) {
        switch (b_dt) {
            case DType::Q8_0:    out = vec_dot_q8_0_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q4_0:    out = vec_dot_q4_0_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q4_K:    out = vec_dot_q4_k_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q5_K:    out = vec_dot_q5_k_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q6_K:    out = vec_dot_q6_k_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::IQ2_XXS: out = vec_dot_iq2_xxs_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::IQ2_XS:  out = vec_dot_iq2_xs_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::IQ2_S:   out = vec_dot_iq2_s_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::IQ3_XXS: out = vec_dot_iq3_xxs_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::IQ4_XS:  out = vec_dot_iq4_xs_q8_1_avxvnni(a_q8, b_row, k); return true;
            default: return false;
        }
    }
#endif
    if (quant_has_avx2_fma_f16c()) {
        switch (b_dt) {
            case DType::Q8_0:    out = vec_dot_q8_0_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q4_0:    out = vec_dot_q4_0_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q4_K:    out = vec_dot_q4_k_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q5_K:    out = vec_dot_q5_k_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q6_K:    out = vec_dot_q6_k_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::IQ2_XXS: out = vec_dot_iq2_xxs_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::IQ2_XS:  out = vec_dot_iq2_xs_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::IQ2_S:   out = vec_dot_iq2_s_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::IQ3_XXS: out = vec_dot_iq3_xxs_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::IQ4_XS:  out = vec_dot_iq4_xs_q8_1_avx2(a_q8, b_row, k); return true;
            default: return false;
        }
    }
#endif
    (void)b_dt; (void)a_q8; (void)b_row; (void)k; (void)out;
    return false;
}

bool vec_dot_q8_1_quant_x4_simd(DType b_dt, const BlockQ8_1* a_q8,
                                const void* row0, const void* row1,
                                const void* row2, const void* row3,
                                uint32_t k, float out[4]) noexcept {
    if (b_dt == DType::MXFP4) { vec_dot_mxfp4_q8_1_x4(a_q8, row0, row1, row2, row3, k, out); return true; }
    if (b_dt == DType::NVFP4) { vec_dot_nvfp4_q8_1_x4(a_q8, row0, row1, row2, row3, k, out); return true; }
    if (b_dt == DType::NVFP4_SPLIT) {
        const BlockQ8_1* a_ptrs[4] = {a_q8, a_q8, a_q8, a_q8};
        float tmp[4][4];
        vec_dot_nvfp4_split_q8_1_4x4(a_ptrs, 1u, row0, row1, row2, row3, k, tmp);
        std::memcpy(out, tmp[0], 4u * sizeof(float));
        return true;
    }
    if (b_dt == DType::Q5_K) {
        const BlockQ8_1* a_ptrs[4] = {a_q8, a_q8, a_q8, a_q8};
        float tmp[4][4];
        vec_dot_q5_k_q8_1_4x4(a_ptrs, 1u, row0, row1, row2, row3, k, tmp);
        std::memcpy(out, tmp[0], 4u * sizeof(float));
        return true;
    }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) {
        if (b_dt == DType::IQ2_XXS) { vec_dot_iq2_xxs_q8_1_x4_avx512vnni(a_q8, row0, row1, row2, row3, k, out); return true; }
        if (b_dt == DType::IQ2_XS)  { vec_dot_iq2_xs_q8_1_x4_avx512vnni(a_q8, row0, row1, row2, row3, k, out); return true; }
        if (b_dt == DType::IQ2_S)   { vec_dot_iq2_s_q8_1_x4_avx512vnni(a_q8, row0, row1, row2, row3, k, out); return true; }
        if (b_dt == DType::IQ3_XXS) { vec_dot_iq3_xxs_q8_1_x4_avx512vnni(a_q8, row0, row1, row2, row3, k, out); return true; }
        if (b_dt == DType::IQ4_XS)  { vec_dot_iq4_xs_q8_1_x4_avx512vnni(a_q8, row0, row1, row2, row3, k, out); return true; }
        return vec_dot_q8_1_quant_x4_vnni(b_dt, a_q8, row0, row1, row2, row3, k, out);
    }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni()) {
        switch (b_dt) {
            case DType::Q8_0:    vec_dot_q8_0_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_0:    vec_dot_q4_0_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_K:    vec_dot_q4_k_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q6_K:    vec_dot_q6_k_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ2_XXS: vec_dot_iq2_xxs_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ2_XS:  vec_dot_iq2_xs_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ2_S:   vec_dot_iq2_s_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ3_XXS: vec_dot_iq3_xxs_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ4_XS:  vec_dot_iq4_xs_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            default: return false;
        }
    }
#endif
    if (quant_has_avx2_fma_f16c()) {
        switch (b_dt) {
            case DType::Q8_0:    vec_dot_q8_0_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_0:    vec_dot_q4_0_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_K:    vec_dot_q4_k_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q6_K:    vec_dot_q6_k_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ2_XXS: vec_dot_iq2_xxs_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ2_XS:  vec_dot_iq2_xs_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ2_S:   vec_dot_iq2_s_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ3_XXS: vec_dot_iq3_xxs_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ4_XS:  vec_dot_iq4_xs_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            default: return false;
        }
    }
#endif
    (void)b_dt; (void)a_q8; (void)row0; (void)row1; (void)row2; (void)row3; (void)k; (void)out;
    return false;
}

void vec_dot_q4_0_q8_1_x4(const BlockQ8_1* a_q8,
                          const void* row0, const void* row1,
                          const void* row2, const void* row3,
                          uint32_t k, float out[4]) noexcept {
    if (vec_dot_q8_1_quant_x4_simd(DType::Q4_0, a_q8, row0, row1, row2, row3, k, out)) return;
    const uint32_t nb = k >> 5;
    const BlockQ4_0* rows[4] = {
        static_cast<const BlockQ4_0*>(row0), static_cast<const BlockQ4_0*>(row1),
        static_cast<const BlockQ4_0*>(row2), static_cast<const BlockQ4_0*>(row3)
    };
    for (int i = 0; i < 4; ++i) {
        float tot = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            if (a_q8[b].d == 0.0f) continue;
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t pk = rows[i][b].qs[j];
                dot += (static_cast<int32_t>(pk & 0x0Fu) - 8) * static_cast<int32_t>(a_q8[b].qs[j]);
                dot += (static_cast<int32_t>(pk >> 4)    - 8) * static_cast<int32_t>(a_q8[b].qs[j + 16]);
            }
            tot += f16_to_f32(rows[i][b].d) * a_q8[b].d * static_cast<float>(dot);
        }
        out[i] = tot;
    }
}

void vec_dot_q8_0_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::Q8_0, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q8_0_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q8_0_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q8_0_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    const void* rows[4] = {row0, row1, row2, row3};
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        for (int r = 0; r < 4; ++r) {
            const auto* blks = static_cast<const BlockQ8_0*>(rows[r]);
            float tot = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                int32_t dot = 0;
                for (int j = 0; j < 32; ++j) dot += static_cast<int32_t>(blks[b].qs[j]) * static_cast<int32_t>(a_rows[m][b].qs[j]);
                tot += f16_to_f32(blks[b].d) * a_rows[m][b].d * static_cast<float>(dot);
            }
            out[m][r] = tot;
        }
    }
}

void vec_dot_q8_0_q8_1_mx4(const BlockQ8_1* a_blk_major, uint32_t m_stride, uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u || m_cnt > 32u || (k & 31u) != 0u) return;
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) { vec_dot_q8_0_q8_1_mx4_avx512vnni(a_blk_major, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())    { vec_dot_q8_0_q8_1_mx4_avxvnni(a_blk_major, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_q8_0_q8_1_mx4_avx2(a_blk_major, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    const void* rows[4] = {row0, row1, row2, row3};
    std::vector<BlockQ8_1> tmp_a(nb);
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        for (uint32_t b = 0u; b < nb; ++b) tmp_a[b] = a_blk_major[static_cast<std::size_t>(b) * m_stride + m];
        for (int r = 0; r < 4; ++r) {
            float v = 0.0f;
            if (!vec_dot_q8_1_quant_simd(DType::Q8_0, tmp_a.data(), rows[r], k, v)) {
                const auto* rb = static_cast<const BlockQ8_0*>(rows[r]);
                for (uint32_t b = 0u; b < nb; ++b) {
                    const float d = f16_to_f32(rb[b].d) * tmp_a[b].d;
                    int32_t isum = 0;
                    for (int q = 0; q < 32; ++q) isum += static_cast<int32_t>(rb[b].qs[q]) * static_cast<int32_t>(tmp_a[b].qs[q]);
                    v += d * static_cast<float>(isum);
                }
            }
            out[m][r] = v;
        }
    }
}

void vec_dot_q8_0_q8_1_mx4_packed(const int8_t* a_qs, const float* a_ds, uint32_t m_stride, uint32_t m_cnt,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u || m_cnt > 32u || (k & 31u) != 0u) return;
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) { vec_dot_q8_0_q8_1_mx4_packed_avx512vnni(a_qs, a_ds, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())    { vec_dot_q8_0_q8_1_mx4_packed_avxvnni(a_qs, a_ds, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_q8_0_q8_1_mx4_packed_avx2(a_qs, a_ds, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    const void* rows[4] = {row0, row1, row2, row3};
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        for (int r = 0; r < 4; ++r) {
            const auto* rb = static_cast<const BlockQ8_0*>(rows[r]);
            float v = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const std::size_t idx = static_cast<std::size_t>(b) * m_stride + m;
                const int8_t* qs = a_qs + idx * 32u;
                const float d = f16_to_f32(rb[b].d) * a_ds[idx * 2u];
                int32_t isum = 0;
                for (int q = 0; q < 32; ++q) isum += static_cast<int32_t>(rb[b].qs[q]) * static_cast<int32_t>(qs[q]);
                v += d * static_cast<float>(isum);
            }
            out[m][r] = v;
        }
    }
}

void vec_dot_q4_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::Q4_K, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q4_k_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q4_k_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q4_k_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        if (!vec_dot_q8_1_quant_x4_simd(DType::Q4_K, a_rows[m], row0, row1, row2, row3, k, out[m])) {
            const void* rows[4] = {row0, row1, row2, row3};
            std::vector<float> tmp(k);
            for (int r = 0; r < 4; ++r) {
                dequantize_row(DType::Q4_K, rows[r], tmp.data(), k);
                float tot = 0.0f;
                for (uint32_t b = 0u; b < (k >> 5); ++b) {
                    const float d = a_rows[m][b].d;
                    for (uint32_t j = 0u; j < 32u; ++j) tot += tmp[b * 32u + j] * (d * static_cast<float>(a_rows[m][b].qs[j]));
                }
                out[m][r] = tot;
            }
        }
    }
}

void vec_dot_q5_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q5_k_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q5_k_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q5_k_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    const void* rows[4] = {row0, row1, row2, row3};
    std::vector<float> tmp(k);
    for (int r = 0; r < 4; ++r) {
        dequantize_row(DType::Q5_K, rows[r], tmp.data(), k);
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float tot = 0.0f;
            for (uint32_t b = 0u; b < (k >> 5); ++b) {
                const float d = a_rows[m][b].d;
                for (uint32_t j = 0u; j < 32u; ++j) tot += tmp[b * 32u + j] * (d * static_cast<float>(a_rows[m][b].qs[j]));
            }
            out[m][r] = tot;
        }
    }
}

void vec_dot_q6_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::Q6_K, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q6_k_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q6_k_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q6_k_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        if (!vec_dot_q8_1_quant_x4_simd(DType::Q6_K, a_rows[m], row0, row1, row2, row3, k, out[m])) {
            const void* rows[4] = {row0, row1, row2, row3};
            std::vector<float> tmp(k);
            for (int r = 0; r < 4; ++r) {
                dequantize_row(DType::Q6_K, rows[r], tmp.data(), k);
                float tot = 0.0f;
                for (uint32_t b = 0u; b < (k >> 5); ++b) {
                    const float ad = a_rows[m][b].d;
                    for (int j = 0; j < 32; ++j) tot += tmp[b * 32u + j] * (ad * static_cast<float>(a_rows[m][b].qs[j]));
                }
                out[m][r] = tot;
            }
        }
    }
}

static void vec_dot_iq_q8_1_mx4_scalar(DType dt, const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                       const void* row0, const void* row1,
                                       const void* row2, const void* row3,
                                       uint32_t k, float out[][4]) noexcept {
    const void* rows[4] = {row0, row1, row2, row3};
    std::vector<float> tmp(k);
    for (int r = 0; r < 4; ++r) {
        dequantize_row(dt, rows[r], tmp.data(), k);
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float tot = 0.0f;
            for (uint32_t b = 0u; b < (k >> 5); ++b) {
                const float ad = a_rows[m][b].d;
                for (int j = 0; j < 32; ++j) tot += tmp[b * 32u + j] * (ad * static_cast<float>(a_rows[m][b].qs[j]));
            }
            out[m][r] = tot;
        }
    }
}


static void vec_dot_iq2_xxs_q8_1_mx4(const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                     const void* row0, const void* row1,
                                     const void* row2, const void* row3,
                                     uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::IQ2_XXS, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_iq2_xxs_q8_1_mx4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_iq2_xxs_q8_1_mx4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_iq2_xxs_q8_1_mx4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    vec_dot_iq_q8_1_mx4_scalar(DType::IQ2_XXS, a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

static void vec_dot_iq2_xs_q8_1_mx4(const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                    const void* row0, const void* row1,
                                    const void* row2, const void* row3,
                                    uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::IQ2_XS, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_iq2_xs_q8_1_mx4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_iq2_xs_q8_1_mx4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_iq2_xs_q8_1_mx4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    vec_dot_iq_q8_1_mx4_scalar(DType::IQ2_XS, a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

static void vec_dot_iq2_s_q8_1_mx4(const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                   const void* row0, const void* row1,
                                   const void* row2, const void* row3,
                                   uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::IQ2_S, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_iq2_s_q8_1_mx4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_iq2_s_q8_1_mx4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_iq2_s_q8_1_mx4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    vec_dot_iq_q8_1_mx4_scalar(DType::IQ2_S, a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

static void vec_dot_iq3_xxs_q8_1_mx4(const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                     const void* row0, const void* row1,
                                     const void* row2, const void* row3,
                                     uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::IQ3_XXS, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_iq3_xxs_q8_1_mx4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_iq3_xxs_q8_1_mx4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_iq3_xxs_q8_1_mx4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    vec_dot_iq_q8_1_mx4_scalar(DType::IQ3_XXS, a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

static void vec_dot_iq4_xs_q8_1_mx4(const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                    const void* row0, const void* row1,
                                    const void* row2, const void* row3,
                                    uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::IQ4_XS, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_iq4_xs_q8_1_mx4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_iq4_xs_q8_1_mx4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) {
            for (uint32_t m0 = 0u; m0 < m_cnt; m0 += 4u) {
                const uint32_t sub = std::min<uint32_t>(4u, m_cnt - m0);
                vec_dot_iq4_xs_q8_1_4x4_avx2(a_rows + m0, sub, nb, row0, row1, row2, row3,
                                             reinterpret_cast<float (*)[4]>(out + m0));
            }
            return;
        }
    }
#endif
    vec_dot_iq_q8_1_mx4_scalar(DType::IQ4_XS, a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

void vec_dot_iq3_xxs_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                              const void* row0, const void* row1,
                              const void* row2, const void* row3,
                              uint32_t k, float out[4][4]) noexcept {
    vec_dot_iq3_xxs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

void vec_dot_iq4_xs_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                             const void* row0, const void* row1,
                             const void* row2, const void* row3,
                             uint32_t k, float out[4][4]) noexcept {
    vec_dot_iq4_xs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

bool dtype_supports_q8_1_4x4(DType b_dt, uint32_t k) noexcept {
    switch (b_dt) {
        case DType::Q8_0:
        case DType::MXFP4:       return (k & 31u) == 0u;
        case DType::NVFP4:
        case DType::NVFP4_SPLIT: return (k & 63u) == 0u;
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::IQ3_XXS:
        case DType::IQ4_XS:      return (k & 255u) == 0u;
        default:                 return false;
    }
}

void vec_dot_nvfp4_q8_1_mx4_packed(const int8_t* a_qs, const float* a_meta,
                                   uint32_t m_stride, uint32_t m_cnt, bool is_split,
                                   const void* row0, const void* row1,
                                   const void* row2, const void* row3,
                                   uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni() && (k & 63u) == 0u) {
        if (is_split) dispatch_nvfp4_mx4_packed_avx512vnni<true>(a_qs, a_meta, m_stride, m_cnt, k, row0, row1, row2, row3, out);
        else          dispatch_nvfp4_mx4_packed_avx512vnni<false>(a_qs, a_meta, m_stride, m_cnt, k, row0, row1, row2, row3, out);
        return;
    }
#endif
    (void)a_qs; (void)a_meta; (void)m_stride; (void)is_split;
    (void)row0; (void)row1; (void)row2; (void)row3; (void)k; (void)out;
}

uint32_t q8_1_mx4_max_m(DType b_dt, uint32_t k) noexcept {
    if (!dtype_supports_q8_1_4x4(b_dt, k)) return 0u;
    switch (b_dt) {
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::IQ3_XXS:
        case DType::IQ4_XS:
        case DType::MXFP4: return 16u;
        case DType::Q4_K:
        case DType::Q6_K:
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_vnni()) return 16u;
#endif
            return 4u;
        case DType::NVFP4:
        case DType::NVFP4_SPLIT:
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_vnni()) return 12u;
#endif
            return 4u;
        default:           return 4u;
    }
}

bool vec_dot_q8_1_quant_mx4_simd(DType b_dt, const BlockQ8_1* const* a_rows, uint32_t m_cnt,
                                 const void* row0, const void* row1,
                                 const void* row2, const void* row3,
                                 uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u || m_cnt > 16u || !dtype_supports_q8_1_4x4(b_dt, k)) return false;
    if (m_cnt == 1u) {
        if (b_dt == DType::MXFP4) {
            vec_dot_mxfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
            return true;
        }
        if (b_dt == DType::NVFP4) {
            vec_dot_nvfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
            return true;
        }
        if (b_dt != DType::NVFP4_SPLIT &&
            vec_dot_q8_1_quant_x4_simd(b_dt, a_rows[0], row0, row1, row2, row3, k, out[0])) {
            return true;
        }
    }
    switch (b_dt) {
        case DType::MXFP4:   vec_dot_mxfp4_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ2_XXS: vec_dot_iq2_xxs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ2_XS:  vec_dot_iq2_xs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ2_S:   vec_dot_iq2_s_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ3_XXS: vec_dot_iq3_xxs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ4_XS:  vec_dot_iq4_xs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
        case DType::Q4_K:
            if (quant_has_avx512_vnni()) { vec_dot_q4_k_q8_1_mx4_avx512vnni(a_rows, m_cnt, k >> 8u, row0, row1, row2, row3, out); return true; }
            break;
        case DType::Q6_K:
            if (quant_has_avx512_vnni()) { vec_dot_q6_k_q8_1_mx4_avx512vnni(a_rows, m_cnt, k >> 8u, row0, row1, row2, row3, out); return true; }
            break;
        case DType::NVFP4:
            if (quant_has_avx512_vnni()) { dispatch_nvfp4_mx4_avx512vnni<false>(a_rows, m_cnt, k, row0, row1, row2, row3, out); return true; }
            break;
        case DType::NVFP4_SPLIT:
            if (quant_has_avx512_vnni() && (k & 63u) == 0u) { dispatch_nvfp4_mx4_avx512vnni<true>(a_rows, m_cnt, k, row0, row1, row2, row3, out); return true; }
            break;
#endif
        default: break;
    }
    for (uint32_t m0 = 0u; m0 < m_cnt; m0 += 4u) {
        const uint32_t sub = std::min<uint32_t>(4u, m_cnt - m0);
        const BlockQ8_1* a4[4] = {
            a_rows[m0 + 0u],
            a_rows[m0 + (sub > 1u ? 1u : 0u)],
            a_rows[m0 + (sub > 2u ? 2u : 0u)],
            a_rows[m0 + (sub > 3u ? 3u : 0u)],
        };
        float o4[4][4];
        if (!vec_dot_q8_1_quant_4x4_simd(b_dt, a4, sub, row0, row1, row2, row3, k, o4)) return false;
        for (uint32_t i = 0u; i < sub; ++i) std::memcpy(out[m0 + i], o4[i], 4u * sizeof(float));
    }
    return true;
}

bool vec_dot_q8_1_quant_4x4_simd(DType b_dt, const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                                 const void* row0, const void* row1,
                                 const void* row2, const void* row3,
                                 uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u || !dtype_supports_q8_1_4x4(b_dt, k)) return false;
    if (m_cnt == 1u) {
        if (b_dt == DType::MXFP4) {
            vec_dot_mxfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
            return true;
        }
        if (b_dt == DType::NVFP4) {
            vec_dot_nvfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
            return true;
        }
        if (b_dt != DType::NVFP4_SPLIT &&
            vec_dot_q8_1_quant_x4_simd(b_dt, a_rows[0], row0, row1, row2, row3, k, out[0])) {
            return true;
        }
    }
    switch (b_dt) {
        case DType::MXFP4:       vec_dot_mxfp4_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::NVFP4_SPLIT: vec_dot_nvfp4_split_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::NVFP4:       vec_dot_nvfp4_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q8_0:        vec_dot_q8_0_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q4_K:        vec_dot_q4_k_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q5_K:        vec_dot_q5_k_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q6_K:        vec_dot_q6_k_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ2_XXS:     vec_dot_iq2_xxs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ2_XS:      vec_dot_iq2_xs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ2_S:       vec_dot_iq2_s_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ3_XXS:     vec_dot_iq3_xxs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ4_XS:      vec_dot_iq4_xs_q8_1_mx4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        default:                 return false;
    }
}

} // namespace si
